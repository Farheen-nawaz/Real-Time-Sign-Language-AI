import cv2
import mediapipe as mp
import os
import csv
import time


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/hand_landmarker.task"

DATASET_DIR = "dataset"

SAMPLES_PER_LETTER = 300


# ============================================================
# CREATE DATASET FOLDERS
# ============================================================

letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

os.makedirs(DATASET_DIR, exist_ok=True)

for letter in letters:
    os.makedirs(
        os.path.join(DATASET_DIR, letter),
        exist_ok=True
    )


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = (
    mp.tasks.vision.HandLandmarker
)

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
# FUNCTION: GET 126 FEATURES
# ============================================================

def get_two_hand_features(result):

    left_hand = None
    right_hand = None

    # Find LEFT and RIGHT hands
    for i, hand in enumerate(result.hand_landmarks):

        handedness = (
            result.handedness[i][0].category_name
        )

        if handedness.lower() == "left":
            left_hand = hand

        elif handedness.lower() == "right":
            right_hand = hand


    # We need BOTH hands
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


    # Should contain exactly 126 values
    if len(features) != 126:
        return None


    return features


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


    for i, hand in enumerate(result.hand_landmarks):

        points = []

        for landmark in hand:

            x = int(landmark.x * w)
            y = int(landmark.y * h)

            points.append((x, y))

            cv2.circle(
                frame,
                (x, y),
                4,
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
# START MEDIAPIPE
# ============================================================

with HandLandmarker.create_from_options(options) as landmarker:

    timestamp = 0

    # Start with A
    letter_index = 4

    collecting = False

    sample_count = 0

    last_save_time = 0


    while True:

        success, frame = cap.read()

        if not success:

            print("ERROR: Cannot read webcam.")

            break


        # Mirror camera
        frame = cv2.flip(frame, 1)


        # Convert BGR -> RGB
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


        # Current letter
        current_letter = letters[letter_index]


        # Get features
        features = get_two_hand_features(result)


        # Number of hands
        number_of_hands = len(
            result.hand_landmarks
        )


        # ====================================================
        # DISPLAY
        # ====================================================

        cv2.putText(
            frame,
            f"LETTER: {current_letter}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )


        cv2.putText(
            frame,
            f"HANDS: {number_of_hands}/2",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


        cv2.putText(
            frame,
            f"SAMPLES: {sample_count}/{SAMPLES_PER_LETTER}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


        if collecting:

            cv2.putText(
                frame,
                "COLLECTING...",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "Press SPACE to start",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


        # Draw hands
        draw_hands(
            frame,
            result
        )


        # ====================================================
        # COLLECT DATA
        # ====================================================

        if collecting and features is not None:

            current_time = time.time()


            # Save roughly every 0.05 seconds
            if current_time - last_save_time > 0.05:

                letter_folder = os.path.join(
                    DATASET_DIR,
                    current_letter
                )


                filename = os.path.join(
                    letter_folder,
                    f"{sample_count:04d}.csv"
                )


                with open(
                    filename,
                    "w",
                    newline=""
                ) as file:

                    writer = csv.writer(file)

                    writer.writerow(features)


                sample_count += 1

                last_save_time = current_time


        # ====================================================
        # LETTER COMPLETE
        # ====================================================

        if sample_count >= SAMPLES_PER_LETTER:

            collecting = False

            print(
                f"Finished collecting {current_letter}"
            )


        # ====================================================
        # SHOW WINDOW
        # ====================================================

        cv2.imshow(
            "Two Hand A-Z Data Collection",
            frame
        )


        # ====================================================
        # KEYBOARD
        # ====================================================

        key = cv2.waitKey(1) & 0xFF


        # Q = Quit
        if key == ord("q"):

            break


        # SPACE = Start collecting
        elif key == 32:

            if sample_count < SAMPLES_PER_LETTER:

                collecting = True

                print(
                    f"Collecting {current_letter}..."
                )


        # N = Next letter
        elif key == ord("n"):

            if sample_count >= SAMPLES_PER_LETTER:

                if letter_index < 25:

                    letter_index += 1

                    sample_count = 0

                    collecting = False

                    print(
                        f"Next letter: {letters[letter_index]}"
                    )

                else:

                    print(
                        "ALL A-Z DATA COLLECTED!"
                    )

                    break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

print()
print("===================================")
print("DATA COLLECTION FINISHED")
print("===================================")