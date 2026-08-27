import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import textwrap

from descriptions import descriptions


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/hand_landmarker.task"
CLASSIFIER_PATH = "asl_two_hand_model.pkl"

WINDOW_NAME = "Sign Language AI"

# Window size
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(CLASSIFIER_PATH)

print("A-Z classifier loaded successfully!")


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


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

    for i, hand in enumerate(result.hand_landmarks):

        handedness = result.handedness[i][0].category_name

        if handedness.lower() == "left":
            left_hand = hand

        elif handedness.lower() == "right":
            right_hand = hand

    if left_hand is None or right_hand is None:
        return None

    features = []

    for landmark in left_hand:
        features.append(landmark.x)
        features.append(landmark.y)
        features.append(landmark.z)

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
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17)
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
                4,
                (0, 230, 120),
                -1
            )

        for start, end in connections:

            cv2.line(
                frame,
                points[start],
                points[end],
                (70, 150, 255),
                2
            )


# ============================================================
# TEXT
# ============================================================

def put_text(
    frame,
    text,
    position,
    size=0.6,
    color=(235, 235, 235),
    thickness=1
):

    cv2.putText(
        frame,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# ROUNDED BOX
# ============================================================

def rounded_box(
    frame,
    x1,
    y1,
    x2,
    y2,
    fill=(20, 25, 34),
    border=(65, 75, 90),
    radius=12
):

    cv2.rectangle(
        frame,
        (x1 + radius, y1),
        (x2 - radius, y2),
        fill,
        -1
    )

    cv2.rectangle(
        frame,
        (x1, y1 + radius),
        (x2, y2 - radius),
        fill,
        -1
    )

    cv2.circle(
        frame,
        (x1 + radius, y1 + radius),
        radius,
        fill,
        -1
    )

    cv2.circle(
        frame,
        (x2 - radius, y1 + radius),
        radius,
        fill,
        -1
    )

    cv2.circle(
        frame,
        (x1 + radius, y2 - radius),
        radius,
        fill,
        -1
    )

    cv2.circle(
        frame,
        (x2 - radius, y2 - radius),
        radius,
        fill,
        -1
    )

    # Border only
    cv2.rectangle(
        frame,
        (x1 + radius, y1),
        (x2 - radius, y2),
        border,
        1
    )

    cv2.rectangle(
        frame,
        (x1, y1 + radius),
        (x2, y2 - radius),
        border,
        1
    )


# ============================================================
# DESCRIPTION
# ============================================================

def draw_description(
    frame,
    description,
    x,
    y,
    width,
    height
):

    padding = 15

    font_size = 0.52
    line_height = 25

    chars_per_line = max(
        18,
        int(width / 9)
    )

    lines = textwrap.wrap(
        str(description),
        width=chars_per_line
    )

    max_lines = max(
        1,
        int((height - 2 * padding) / line_height)
    )

    lines = lines[:max_lines]

    text_y = y + padding + 18

    for line in lines:

        put_text(
            frame,
            line,
            (x + padding, text_y),
            font_size,
            (225, 228, 235),
            1
        )

        text_y += line_height


# ============================================================
# UI
# ============================================================

def draw_ui(
    frame,
    prediction,
    confidence,
    word,
    description,
    number_of_hands,
    fps
):

    height, width, _ = frame.shape

    # ========================================================
    # HEADER
    # ========================================================

    cv2.rectangle(
        frame,
        (0, 0),
        (width, 72),
        (15, 20, 29),
        -1
    )

    put_text(
        frame,
        "SIGN LANGUAGE AI",
        (28, 46),
        0.85,
        (245, 245, 248),
        2
    )

    put_text(
        frame,
        "Real-Time Recognition",
        (width - 260, 43),
        0.50,
        (90, 190, 240),
        1
    )


    # ========================================================
    # LAYOUT
    # ========================================================

    margin = 22
    gap = 18

    top = 90
    bottom = height - 62

    panel_x1 = int(width * 0.70)

    camera_x1 = margin
    camera_x2 = panel_x1 - gap

    panel_x2 = width - margin


    # ========================================================
    # CAMERA BORDER ONLY
    #
    # IMPORTANT:
    # NO BLACK FILL HERE.
    # The actual webcam frame remains visible.
    # ========================================================

    cv2.rectangle(
        frame,
        (camera_x1, top),
        (camera_x2, bottom),
        (75, 85, 100),
        2
    )


    # ========================================================
    # CAMERA STATUS BADGE
    # ========================================================

    if number_of_hands == 2:

        status = "TWO HANDS DETECTED"
        status_color = (70, 220, 120)

    elif number_of_hands == 1:

        status = "ONE HAND DETECTED"
        status_color = (230, 180, 70)

    else:

        status = "SHOW BOTH HANDS"
        status_color = (120, 125, 135)


    # Badge background

    badge_x1 = camera_x1 + 18
    badge_y1 = top + 18
    badge_x2 = badge_x1 + 235
    badge_y2 = badge_y1 + 40

    cv2.rectangle(
        frame,
        (badge_x1, badge_y1),
        (badge_x2, badge_y2),
        (15, 22, 32),
        -1
    )

    cv2.circle(
        frame,
        (badge_x1 + 20, badge_y1 + 20),
        7,
        status_color,
        -1
    )

    put_text(
        frame,
        status,
        (badge_x1 + 35, badge_y1 + 27),
        0.48,
        (240, 240, 245),
        1
    )


    # ========================================================
    # RIGHT PANEL
    # ========================================================

    px = panel_x1
    pw = panel_x2 - panel_x1

    # --------------------------------------------------------
    # DETECTED LETTER
    # --------------------------------------------------------

    letter_y = top
    letter_h = 100

    rounded_box(
        frame,
        px,
        letter_y,
        panel_x2,
        letter_y + letter_h
    )

    put_text(
        frame,
        "DETECTED LETTER",
        (px + 18, letter_y + 28),
        0.46,
        (155, 165, 180),
        1
    )

    letter = (
        str(prediction)
        if prediction
        else "-"
    )

    put_text(
        frame,
        letter,
        (px + 18, letter_y + 82),
        1.55,
        (100, 230, 120),
        3
    )


    # --------------------------------------------------------
    # WORD
    # --------------------------------------------------------

    word_y = letter_y + letter_h + 14
    word_h = 82

    rounded_box(
        frame,
        px,
        word_y,
        panel_x2,
        word_y + word_h
    )

    put_text(
        frame,
        "WORD",
        (px + 18, word_y + 27),
        0.46,
        (155, 165, 180),
        1
    )

    display_word = word if word else "—"

    if len(display_word) > 20:
        display_word = display_word[-20:]

    put_text(
        frame,
        display_word,
        (px + 18, word_y + 63),
        0.72,
        (245, 245, 248),
        2
    )


    # --------------------------------------------------------
    # DESCRIPTION
    # --------------------------------------------------------

    desc_y = word_y + word_h + 14
    desc_h = 205

    rounded_box(
        frame,
        px,
        desc_y,
        panel_x2,
        desc_y + desc_h
    )

    put_text(
        frame,
        "DESCRIPTION",
        (px + 18, desc_y + 28),
        0.46,
        (155, 165, 180),
        1
    )

    if description:

        desc = description

    else:

        desc = "Make a sign to see its description."

    draw_description(
        frame,
        desc,
        px,
        desc_y + 35,
        pw,
        desc_h - 35
    )


    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    conf_y = desc_y + desc_h + 14
    conf_h = 82

    rounded_box(
        frame,
        px,
        conf_y,
        panel_x2,
        conf_y + conf_h
    )

    put_text(
        frame,
        "CONFIDENCE",
        (px + 18, conf_y + 27),
        0.46,
        (155, 165, 180),
        1
    )

    put_text(
        frame,
        f"{confidence:.1f}%",
        (panel_x2 - 80, conf_y + 27),
        0.46,
        (100, 230, 120),
        1
    )

    # Progress bar

    bar_x1 = px + 18
    bar_x2 = panel_x2 - 18

    bar_y1 = conf_y + 45
    bar_y2 = conf_y + 58

    cv2.rectangle(
        frame,
        (bar_x1, bar_y1),
        (bar_x2, bar_y2),
        (45, 52, 65),
        -1
    )

    progress = max(
        0,
        min(1, confidence / 100)
    )

    filled = int(
        bar_x1 +
        (bar_x2 - bar_x1) * progress
    )

    if filled > bar_x1:

        cv2.rectangle(
            frame,
            (bar_x1, bar_y1),
            (filled, bar_y2),
            (100, 225, 100),
            -1
        )


    # ========================================================
    # BOTTOM BAR
    # ========================================================

    cv2.rectangle(
        frame,
        (0, height - 48),
        (width, height),
        (15, 20, 29),
        -1
    )

    put_text(
        frame,
        f"HANDS  {number_of_hands}/2",
        (22, height - 17),
        0.43,
        (215, 220, 230),
        1
    )

    put_text(
        frame,
        f"FPS  {fps:.0f}",
        (145, height - 17),
        0.43,
        (215, 220, 230),
        1
    )

    put_text(
        frame,
        "MODEL  A-Z",
        (240, height - 17),
        0.43,
        (215, 220, 230),
        1
    )

    put_text(
        frame,
        "SPACE: ADD",
        (350, height - 17),
        0.43,
        (240, 190, 60),
        1
    )

    put_text(
        frame,
        "ENTER: SPACE",
        (470, height - 17),
        0.43,
        (100, 180, 240),
        1
    )

    put_text(
        frame,
        "BACKSPACE: DELETE",
        (615, height - 17),
        0.43,
        (235, 100, 100),
        1
    )

    put_text(
        frame,
        "C: CLEAR",
        (800, height - 17),
        0.43,
        (180, 185, 195),
        1
    )

    put_text(
        frame,
        "Q: EXIT",
        (900, height - 17),
        0.43,
        (180, 185, 195),
        1
    )


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Cannot open webcam.")
    exit()


# Try to make camera match the UI size
cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    WINDOW_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    WINDOW_HEIGHT
)


# ============================================================
# VARIABLES
# ============================================================

word = ""

prediction = None
confidence = 0

fps = 0
previous_time = time.time()


# ============================================================
# WINDOW
# ============================================================

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    WINDOW_WIDTH,
    WINDOW_HEIGHT
)


# ============================================================
# MEDIAPIPE LOOP
# ============================================================

with HandLandmarker.create_from_options(options) as landmarker:

    timestamp = 0

    while True:

        success, frame = cap.read()

        if not success:

            print("ERROR: Cannot read webcam.")
            break


        # ----------------------------------------------------
        # MIRROR
        # ----------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )


        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        current_time = time.time()

        delta = current_time - previous_time

        if delta > 0:
            fps = 1 / delta

        previous_time = current_time


        # ----------------------------------------------------
        # RGB
        # ----------------------------------------------------

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # MEDIAPIPE IMAGE
        # ----------------------------------------------------

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )


        timestamp += 1


        # ----------------------------------------------------
        # DETECT
        # ----------------------------------------------------

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )


        number_of_hands = len(
            result.hand_landmarks
        )


        # ----------------------------------------------------
        # DRAW HANDS
        # ----------------------------------------------------

        draw_hands(
            frame,
            result
        )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        features = get_two_hand_features(
            result
        )

        prediction = None
        confidence = 0


        if features is not None:

            prediction = model.predict(
                features
            )[0]

            probabilities = model.predict_proba(
                features
            )[0]

            confidence = (
                np.max(probabilities) * 100
            )


        # ----------------------------------------------------
        # DESCRIPTION
        # ----------------------------------------------------

        description = ""

        if word.strip():

            description = descriptions.get(
                word.strip().upper(),
                ""
            )

        elif prediction:

            description = descriptions.get(
                str(prediction).upper(),
                ""
            )


        # ----------------------------------------------------
        # UI
        # ----------------------------------------------------

        draw_ui(
            frame,
            prediction,
            confidence,
            word,
            description,
            number_of_hands,
            fps
        )


        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        cv2.imshow(
            WINDOW_NAME,
            frame
        )


        # ----------------------------------------------------
        # KEYBOARD
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF


        # Q = EXIT
        if key == ord("q"):

            break


        # SPACE = ADD LETTER
        elif key == ord(" "):

            if prediction is not None:

                word += str(prediction)

                print(
                    "Added letter:",
                    prediction
                )

                print(
                    "Current word:",
                    word
                )


        # ENTER = SPACE
        elif key == 13:

            if word and not word.endswith(" "):

                word += " "


        # BACKSPACE
        elif key == 8 or key == 127:

            word = word[:-1]


        # C = CLEAR
        elif key == ord("c"):

            word = ""

            print("Word cleared.")


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

print("Detector stopped.")
print("Final word:", word)