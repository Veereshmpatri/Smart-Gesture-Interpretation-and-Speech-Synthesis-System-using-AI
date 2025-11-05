import cv2
import mediapipe as mp
import joblib
from speak import speak

model = joblib.load("models/gesture_model.pkl")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
last_prediction = ""

while True:
    ret, frame = cap.read()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            x = [lm.x for lm in handLms.landmark]
            y = [lm.y for lm in handLms.landmark]
            features = x + y

            prediction = model.predict([features])[0]
            if prediction != last_prediction:
                speak(prediction)
                last_prediction = prediction

            cv2.putText(frame, prediction, (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Hand Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()