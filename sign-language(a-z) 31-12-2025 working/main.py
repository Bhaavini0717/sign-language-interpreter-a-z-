import cv2
from app.camera import get_camera
from app.utils import hands, mp_draw
from app.predictor import predict_sign
from app.speech import speak_text

cap = get_camera()
output_text = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            output_text = predict_sign(landmarks)
            speak_text(output_text)
            mp_draw.draw_landmarks(frame, hand_landmarks)

    cv2.putText(
        frame,
        f"Text: {output_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Sign Language Translator", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
