import cv2
import mediapipe as mp
import time

MINT, VIOLET, WHITE, DARK = (185, 255, 65), (255, 160, 210), (245, 247, 250), (25, 20, 18)

FINGER_TPS = {
    "Thumb": 4,
    "Index": 8,
    "Middle": 12,
    "Ring": 16,
    "Pinky": 20
}

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

''' Function to get the color based on handedness '''
def get_hand_color(handedness):
    return MINT if handedness == "Left" else VIOLET


''' Function to draw a bounding box around the hand '''
def draw_hand_box(img, landmarks, handedness, w, h):
    xs = [int(point.x * w) for point in landmarks.landmark]
    ys = [int(point.y * h) for point in landmarks.landmark]

    margin = 40
    x1 = max(0, min(xs) - margin)
    y1 = max(0, min(ys) - margin)
    x2 = min(w - 1, max(xs) + margin)
    y2 = min(h - 1, max(ys) + margin)

    color = get_hand_color(handedness)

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
        (x1 + 4, y1 - baseline - 4),
        font,
        scale,
        color,
        thickness
    )

''' Function to draw hand landmarks and connections '''
def draw_hand_landmarks(img, landmarks, handedness, w, h):
    color = get_hand_color(handedness)

    point_style = mp_draw.DrawingSpec(
        color=DARK,
        thickness=-1
    )

    mp_draw.draw_landmarks(
        img,
        landmarks,
        mp_hands.HAND_CONNECTIONS,
        landmark_drawing_spec=point_style,
        connection_drawing_spec=mp_draw.DrawingSpec(
            color=DARK,
            thickness=3
        )
    )

    mp_draw.draw_landmarks(
        img,
        landmarks,
        mp_hands.HAND_CONNECTIONS,
        landmark_drawing_spec=point_style,
        connection_drawing_spec=mp_draw.DrawingSpec(
            color=color,
            thickness=2
        )
    )

''' Function to draw finger tip labels and circles '''
def draw_finger_tips(img, landmarks, handedness, w, h):
    color = get_hand_color(handedness)

    for name, landmark_idx in FINGER_TPS.items():
        point = landmarks.landmark[landmark_idx]
        x, y = int(point.x * w), int(point.y * h)
        cv2.putText(
            img,
            name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            WHITE,
            1
        )

        cv2.circle(
            img,
            (x, y),
            5,
            color,
            -1
        )

''' Function to process each frame and draw hand landmarks '''
def process_frame(img, hands):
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

            draw_hand_box(img, hand_landmarks, handedness, w, h)

            draw_hand_landmarks(img, hand_landmarks, handedness, w, h)

            draw_finger_tips(img, hand_landmarks, handedness, w, h)

    return img


''' Main function to capture video and process frames '''
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open camera")
        cap.release()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    try:
        with mp_hands.Hands(
            max_num_hands = 2,
            min_detection_confidence = 0.7,
            min_tracking_confidence = 0.7
        )as hands:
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

                img = process_frame(img, hands)
                cv2.imshow("Image", img)

                key = cv2.waitKey(1) & 0xFF
                window_open = cv2.getWindowProperty("Image", cv2.WND_PROP_VISIBLE) >= 1

                if key in (ord("q"), 27) or not window_open:
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
