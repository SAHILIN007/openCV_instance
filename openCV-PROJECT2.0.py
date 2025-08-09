import time
import cv2
import mediapipe as mp
import boto3
from botocore.exceptions import ClientError

# === AWS EC2 Configuration ===
AWS_REGION = "ap-south-1"
AMI_ID = "ami-0144277607031eca2"   # change if needed
INSTANCE_TYPE = "t2.micro"
MAX_ALLOWABLE_LAUNCH = 4  # limit to 4 fingers

# AWS setup (use default credential chain)
ec2 = boto3.resource("ec2", region_name="ap-south-1")

ec2_client = boto3.client("ec2", region_name="ap-south-1")


# === MediaPipe Setup ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
mp_draw = mp.solutions.drawing_utils

FINGER_TIPS = [8, 12, 16, 20]
THUMB_TIP = 4

last_finger_action = -1

def launch_instances(count):
    """Launch EC2 instances."""
    try:
        to_launch = min(count, MAX_ALLOWABLE_LAUNCH)
        print(f"Launching {to_launch} EC2 instance(s)...")
        instances = ec2.create_instances(
            ImageId=AMI_ID,
            InstanceType=INSTANCE_TYPE,
            MinCount=to_launch,
            MaxCount=to_launch
        )
        ids = [inst.id for inst in instances]
        print("Launched Instances:", ids)
    except ClientError as e:
        print("AWS ClientError during launch:", e)
    except Exception as e:
        print("Error launching instances:", e)

def terminate_instances():
    """Terminate all running EC2 instances."""
    try:
        running_instances = ec2.instances.filter(
            Filters=[{"Name": "instance-state-name", "Values": ["running", "pending"]}]
        )
        ids = [inst.id for inst in running_instances]
        if ids:
            print("Terminating Instances:", ids)
            ec2.instances.filter(InstanceIds=ids).terminate()
        else:
            print("No running instances to terminate.")
    except ClientError as e:
        print("AWS ClientError during terminate:", e)
    except Exception as e:
        print("Error terminating instances:", e)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

try:
    while True:
        success, img = cap.read()
        if not success:
            break

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        finger_count = 0

        if results.multi_hand_landmarks:
            handedness_list = results.multi_handedness or []
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                label = "Right"
                if idx < len(handedness_list):
                    try:
                        label = handedness_list[idx].classification[0].label
                    except:
                        pass

                lm_list = []
                h, w, _ = img.shape
                for lm in hand_landmarks.landmark:
                    lm_list.append((int(lm.x * w), int(lm.y * h)))

                if lm_list:
                    # Thumb
                    if label.lower() == "right":
                        if lm_list[THUMB_TIP][0] > lm_list[THUMB_TIP - 1][0]:
                            finger_count += 1
                    else:
                        if lm_list[THUMB_TIP][0] < lm_list[THUMB_TIP - 1][0]:
                            finger_count += 1

                    # Other fingers
                    for tip in FINGER_TIPS:
                        if lm_list[tip][1] < lm_list[tip - 2][1]:
                            finger_count += 1

                mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        finger_count = max(0, min(5, finger_count))
        cv2.putText(img, f"Fingers: {finger_count}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # === Gesture Actions ===
        if finger_count != last_finger_action:
            if 1 <= finger_count <= 4:
                launch_instances(finger_count)
            elif finger_count == 5:
                terminate_instances()

            last_finger_action = finger_count
            time.sleep(2)  # debounce

        cv2.imshow("Hand Detection", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("Stopped by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
