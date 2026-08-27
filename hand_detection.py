import cv2
import mediapipe as mp


# --------------------------------------------------
# MediaPipe setup
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


MODEL_PATH = "models/hand_landmarker.task"


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# --------------------------------------------------
# Helper function
# --------------------------------------------------

def draw_hand(frame, hand_landmarks, handedness):

    h, w, _ = frame.shape

    points = []

    # Get the 21 landmarks
    for landmark in hand_landmarks:

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        points.append((x, y))

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    # Hand connections
    connections = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),

        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),

        (0, 9),
        (9, 10),
        (10, 11),
        (11, 12),

        (0, 13),
        (13, 14),
        (14, 15),
        (15, 16),

        (0, 17),
        (17, 18),
        (18, 19),
        (19, 20),

        (5, 9),
        (9, 13),
        (13, 17)
    ]

    for start, end in connections:

        cv2.line(
            frame,
            points[start],
            points[end],
            (255, 0, 0),
            2
        )

    # Display left/right
    label = handedness

    cv2.putText(
        frame,
        label,
        (points[0][0], points[0][1] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )


# --------------------------------------------------
# Webcam
# --------------------------------------------------

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    exit()


# --------------------------------------------------
# Hand Landmarker
# --------------------------------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    timestamp = 0

    while True:

        success, frame = cap.read()

        if not success:

            print("ERROR: Could not read frame.")

            break


        # Mirror webcam
        frame = cv2.flip(frame, 1)


        # Convert BGR -> RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # Convert to MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        # Timestamp must increase
        timestamp += 1


        # Detect hands
        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )


        # Number of detected hands
        number_of_hands = len(
            result.hand_landmarks
        )


        cv2.putText(
            frame,
            f"Hands detected: {number_of_hands}/2",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )


        # Process every detected hand
        for i, hand in enumerate(
            result.hand_landmarks
        ):

            # Get handedness
            handedness = result.handedness[i][0].category_name

            draw_hand(
                frame,
                hand,
                handedness
            )


        # Show webcam
        cv2.imshow(
            "Two Hand Detection",
            frame
        )


        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


cap.release()

cv2.destroyAllWindows()