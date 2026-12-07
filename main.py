import cv2
import mediapipe as mp
import time

MINT, VIOLET, WHITE, DARK = (185, 255, 65), (255, 160, 210), (245, 247, 250), (25, 20, 18)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

def main():
    with mp_hands.Hands(
        max_num_hands = 2,
        min_detection_confidence = 0.7,
        min_tracking_confidence = 0.7,
    ) as hands:
        while True:
            attempt = 0
            success, img = cap.read()
            while not success and attempt < 5:
                 time.sleep(0.2)
                 success, img = cap.read()
                 attempt += 1
            if not success:
                print("Failed to read frame")
                break

            img = cv2.flip(img, 1)
            h, w, _ = img.shape
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks, hand_info in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                ):
                    handedness = hand_info.classification[0].label
                    color = MINT if handedness == "Left" else VIOLET

                    xs = [int(point.x * w) for point in hand_landmarks.landmark]
                    ys = [int(point.y * h) for point in hand_landmarks.landmark]

                    margin = 40
                    x1 = max(0, min(xs) - margin)
                    y1 = max(0, min(ys) - margin)
                    x2 = min(w - 1, max(xs) + margin)
                    y2 = min(h - 1, max(ys) + margin)

                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                    text = handedness
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scale = 0.7
                    thickness = 1

                    (text_w, text_h), baseline = cv2.getTextSize(
                        text, font, scale, thickness
                    )
                    cv2.rectangle(
                        img,
                        (x1, max(0, y1 - text_h - baseline - 8)),
                        (x1 + text_w + 8, y1 - 4),
                        DARK,
                        cv2.FILLED
                    )
                    cv2.putText(
                        img,
                        text,
                        (x1+ 4, y1 - baseline - 4),
                        font,
                        scale,
                        color,
                        thickness
                    )

                    point_style = mp_draw.DrawingSpec(
                        color = DARK,
                        thickness = -1
                    )

                    mp_draw.draw_landmarks(
                        img,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec = point_style,
                        connection_drawing_spec = mp_draw.DrawingSpec(
                            color = DARK,
                            thickness = 3
                        )
                    )

                    mp_draw.draw_landmarks(
                        img,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=point_style,
                        connection_drawing_spec=mp_draw.DrawingSpec(
                            color = color,
                            thickness = 2
                        )
                    )

                    finger_tips = {
                        "Thumb": hand_landmarks.landmark[4],
                        "Index": hand_landmarks.landmark[8],
                        "Middle": hand_landmarks.landmark[12],
                        "Ring": hand_landmarks.landmark[16],
                        "Pinky": hand_landmarks.landmark[20]
                    }

                    for name, landmark in finger_tips.items():
                        x, y = int(landmark.x * w), int(landmark.y * h)
                        cv2.putText(
                            img,
                            name,
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            WHITE,
                            1
                        )

                        cv2.circle(img,
                                   (x, y),
                                   5,
                                   color,
                                   -1
                                   )

            cv2.imshow("Image", img)

            key = cv2.waitKey(1) & 0xFF
            window_open = cv2.getWindowProperty("Image", cv2.WND_PROP_VISIBLE) >= 1
            if key in (ord("q"), 27) or not window_open:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
