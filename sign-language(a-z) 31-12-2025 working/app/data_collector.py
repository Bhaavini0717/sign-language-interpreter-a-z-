import cv2
import mediapipe as mp
import pandas as pd
import os

# Setup MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Folder to save dataset
os.makedirs("data", exist_ok=True)
CSV_FILE = "data/labels.csv"

# Load existing dataset or create new
if os.path.exists(CSV_FILE):
    data = pd.read_csv(CSV_FILE)
else:
    data = pd.DataFrame()

# Initialize camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Camera not accessible")

print("Press the key corresponding to the label of the gesture (A-Z)")
print("Press ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw hand skeleton
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract 63 landmarks (x,y,z)
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            # Show instructions on screen
            cv2.putText(
                frame,
                "Press A-Z to label gesture",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Landmarks captured: {len(landmarks)}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )

    cv2.imshow("Data Collector", frame)
    key = cv2.waitKey(1) & 0xFF

    # ESC key to exit
    if key == 27:
        break

    # Record label if key A-Z pressed
    if key >= 97 and key <= 122:  # lowercase a-z
        label = chr(key).upper()
    elif key >= 65 and key <= 90:  # uppercase A-Z
        label = chr(key)
    else:
        label = None

    if label and result.multi_hand_landmarks:
        # Append to DataFrame
        row = pd.DataFrame([landmarks + [label]])
        if data.empty:
            data = pd.DataFrame(row)
        else:
            data = pd.concat([data, row], ignore_index=True)
        print(f"Saved gesture: {label}")

        # Optional: save after every capture
        data.to_csv(CSV_FILE, index=False)

cap.release()
cv2.destroyAllWindows()
