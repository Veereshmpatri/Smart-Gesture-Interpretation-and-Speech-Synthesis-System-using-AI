import cv2
import mediapipe as mp
import csv
import os

label = input("Enter gesture label: ")
filename = f"data/{label}.csv"
os.makedirs("data", exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with open(filename, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([f'x{i}' for i in range(21)] + [f'y{i}' for i in range(21)] + ['label'])

    while True:
        ret, frame = cap.read()
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                # Extract coordinates
                x_list = [lm.x for lm in handLms.landmark]
                y_list = [lm.y for lm in handLms.landmark]
                writer.writerow(x_list + y_list + [label])

        cv2.imshow("Collecting Data", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
