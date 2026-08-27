import os
import csv
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = "dataset"

MODEL_OUTPUT = "asl_two_hand_model.pkl"

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# ============================================================
# LOAD DATASET
# ============================================================

X = []
y = []

print("Loading dataset...")
print()


for letter in LETTERS:

    letter_folder = os.path.join(
        DATASET_DIR,
        letter
    )

    if not os.path.exists(letter_folder):

        print(
            f"WARNING: Folder missing: {letter}"
        )

        continue


    files = [
        f for f in os.listdir(letter_folder)
        if f.endswith(".csv")
    ]


    print(
        f"{letter}: {len(files)} samples"
    )


    for filename in files:

        filepath = os.path.join(
            letter_folder,
            filename
        )


        try:

            with open(
                filepath,
                "r",
                newline=""
            ) as file:

                reader = csv.reader(file)

                features = next(reader)


            # Convert to numbers
            features = [
                float(value)
                for value in features
            ]


            # We expect 126 features
            if len(features) != 126:

                print(
                    f"Skipping {filepath}: "
                    f"{len(features)} features"
                )

                continue


            X.append(features)

            y.append(letter)


        except Exception as e:

            print(
                f"Error reading {filepath}: {e}"
            )


# ============================================================
# CONVERT TO NUMPY
# ============================================================

X = np.array(X, dtype=np.float32)

y = np.array(y)


print()
print("==============================")
print("DATASET INFORMATION")
print("==============================")

print(
    "Total samples:",
    len(X)
)

print(
    "Features per sample:",
    X.shape[1]
)

print(
    "Number of classes:",
    len(np.unique(y))
)

print(
    "Classes:",
    sorted(np.unique(y))
)


# ============================================================
# CHECK DATASET
# ============================================================

if len(X) == 0:

    print()
    print("ERROR: No training data found.")

    exit()


if X.shape[1] != 126:

    print()
    print(
        "ERROR: Expected 126 features."
    )

    print(
        "Found:",
        X.shape[1]
    )

    exit()


# ============================================================
# SPLIT DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print()
print("==============================")
print("TRAIN / TEST")
print("==============================")

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ============================================================
# CREATE CLASSIFIER
# ============================================================

print()
print("Training model...")
print()


model = RandomForestClassifier(

    n_estimators=300,

    max_depth=None,

    random_state=42,

    n_jobs=-1
)


# ============================================================
# TRAIN
# ============================================================

model.fit(
    X_train,
    y_train
)


print("Training complete!")


# ============================================================
# TEST
# ============================================================

y_pred = model.predict(
    X_test
)


accuracy = accuracy_score(
    y_test,
    y_pred
)


print()
print("==============================")
print("MODEL ACCURACY")
print("==============================")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# DETAILED REPORT
# ============================================================

print()
print("==============================")
print("CLASSIFICATION REPORT")
print("==============================")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_OUTPUT
)


print()
print("==============================")
print("MODEL SAVED")
print("==============================")

print(
    f"File: {MODEL_OUTPUT}"
)

print()
print("Training finished successfully!")