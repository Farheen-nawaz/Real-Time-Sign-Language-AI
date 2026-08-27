import cv2
import mediapipe as mp
import numpy as np
import joblib


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/hand_landmarker.task"
CLASSIFIER_PATH = "asl_two_hand_model.pkl"


# ============================================================
# LOAD TRAINED CLASSIFIER
# ============================================================

model = joblib.load(CLASSIFIER_PATH)

print("A-Z classifier loaded successfully!")


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

VisionRunningMode = (
    mp.tasks.vision.RunningMode
)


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


# ============================================================
# GET 126 FEATURES
# ============================================================

def get_two_hand_features(result):

    left_hand = None
    right_hand = None


    # Find left and right
    for i, hand in enumerate(result.hand_landmarks):

        handedness = (
            result.handedness[i][0].category_name
        )


        if handedness.lower() == "left":

            left_hand = hand


        elif handedness.lower() == "right":

            right_hand = hand


    # We require BOTH hands
    if left_hand is None or right_hand is None:

        return None


    features = []


    # --------------------------------------------------------
    # LEFT HAND
    # --------------------------------------------------------

    for landmark in left_hand:

        features.append(landmark.x)
        features.append(landmark.y)
        features.append(landmark.z)


    # --------------------------------------------------------
    # RIGHT HAND
    # --------------------------------------------------------

    for landmark in right_hand:

        features.append(landmark.x)
        features.append(landmark.y)
        features.append(landmark.z)


    if len(features) != 126:

        return None


    return np.array(
        features,
        dtype=np.float32
    ).reshape(1, -1)


# ============================================================
# DRAW HANDS
# ============================================================

def draw_hands(frame, result):

    h, w, _ = frame.shape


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


    for hand in result.hand_landmarks:

        points = []


        for landmark in hand:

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


        for start, end in connections:

            cv2.line(
                frame,
                points[start],
                points[end],
                (255, 0, 0),
                2
            )


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("ERROR: Cannot open webcam.")

    exit()


# ============================================================
# MEDIAPIPE
# ============================================================

with HandLandmarker.create_from_options(options) as landmarker:

    timestamp = 0


    while True:

        success, frame = cap.read()


        if not success:

            print("ERROR: Cannot read webcam.")

            break


        # Mirror
        frame = cv2.flip(frame, 1)


        # BGR -> RGB
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )


        timestamp += 1


        # Detect hands
        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )


        # Number of hands
        number_of_hands = len(
            result.hand_landmarks
        )


        # Draw hands
        draw_hands(
            frame,
            result
        )


        # ====================================================
        # DISPLAY HAND COUNT
        # ====================================================

        cv2.putText(
            frame,
            f"Hands: {number_of_hands}/2",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )


        # ====================================================
        # PREDICTION
        # ====================================================

        features = get_two_hand_features(
            result
        )


        if features is not None:

            # Predict letter
            prediction = model.predict(
                features
            )[0]


            # Probability
            probabilities = (
                model.predict_proba(features)[0]
            )


            confidence = (
                np.max(probabilities) * 100
            )


            # Display prediction
            cv2.putText(
                frame,
                f"LETTER: {prediction}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 255, 0),
                3
            )


            cv2.putText(
                frame,
                f"CONFIDENCE: {confidence:.1f}%",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )


        else:

            cv2.putText(
                frame,
                "SHOW BOTH HANDS",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )


        # ====================================================
        # SHOW CAMERA
        # ====================================================

        cv2.imshow(
            "Two Hand A-Z Classifier",
            frame
        )


        # ====================================================
        # QUIT
        # ====================================================

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


cap.release()

cv2.destroyAllWindows()