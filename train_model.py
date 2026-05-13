"""
train_model.py
==============
Run this script SECOND, after collect_data.py has gathered enough samples.

HOW IT WORKS:
1. Loads the .npy sequence files from data/gestures/
2. Converts gesture names → integer labels (one-hot encoded)
3. Builds an LSTM neural network with Keras
4. Trains the model on the gesture sequences
5. Saves the trained model + gesture label mapping

WHAT IS AN LSTM?
LSTM (Long Short-Term Memory) is a type of recurrent neural network that
is great at learning patterns from sequences over time — perfect for
gestures, since a gesture is a sequence of hand positions.

HOW TO USE:
    python train_model.py

After training, the model/ folder will contain:
    model/sign_language_model.keras  ← Trained model
    model/gesture_labels.npy         ← Maps index → gesture name
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
import json

# ── Configuration (must match collect_data.py) ─────────────────────────────────
GESTURES     = ["hello", "thanks","yes", "no", "iloveyou"]
SEQUENCE_LEN = 30    # Frames per sample
FEATURE_DIM  = 63    # 21 landmarks × 3 (x, y, z)
DATA_DIR     = "data/gestures"
MODEL_DIR    = "model"
# ───────────────────────────────────────────────────────────────────────────────

os.makedirs(MODEL_DIR, exist_ok=True)

# ── Step 1: Load Data ───────────────────────────────────────────────────────────
print("\n[1/4] Loading gesture data...")

X = []   # Input sequences  shape: (samples, 30, 63)
y = []   # Labels           shape: (samples,)

gesture_to_idx = {g: i for i, g in enumerate(GESTURES)}

for gesture in GESTURES:
    gesture_dir = os.path.join(DATA_DIR, gesture)
    if not os.path.exists(gesture_dir):
        print(f"  [WARN] No data folder found for '{gesture}'. Skipping.")
        continue

    files = sorted([f for f in os.listdir(gesture_dir) if f.endswith(".npy")])
    print(f"  Loading '{gesture}': {len(files)} samples")

    for fname in files:
        seq = np.load(os.path.join(gesture_dir, fname))
        if seq.shape == (SEQUENCE_LEN, FEATURE_DIM):
            X.append(seq)
            y.append(gesture_to_idx[gesture])
        else:
            print(f"    [SKIP] {fname} has unexpected shape {seq.shape}")

X = np.array(X)   # Shape: (total_samples, 30, 63)
y = np.array(y)

print(f"\n  Dataset: {X.shape[0]} total samples across {len(GESTURES)} gestures")

if X.shape[0] == 0:
    print("\n[ERROR] No data found. Run collect_data.py first!")
    exit(1)

# ── Step 2: Prepare Labels ──────────────────────────────────────────────────────
print("\n[2/4] Encoding labels...")

num_classes  = len(GESTURES)
y_onehot     = to_categorical(y, num_classes=num_classes)  # One-hot encode

# Split into training (80%) and validation (20%) sets
X_train, X_val, y_train, y_val = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train samples: {X_train.shape[0]}")
print(f"  Val   samples: {X_val.shape[0]}")

# ── Step 3: Build the LSTM Model ────────────────────────────────────────────────
print("\n[3/4] Building LSTM model...")

model = Sequential([
    # First LSTM layer — learns short-term patterns in the sequence
    LSTM(128, return_sequences=True, input_shape=(SEQUENCE_LEN, FEATURE_DIM)),
    BatchNormalization(),
    Dropout(0.3),

    # Second LSTM layer — learns longer-term gesture patterns
    LSTM(64, return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),

    # Fully connected layers for classification
    Dense(64, activation="relu"),
    Dropout(0.2),

    # Output layer: one neuron per gesture, softmax gives probabilities
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ── Step 4: Train ───────────────────────────────────────────────────────────────
print("\n[4/4] Training...")

checkpoint_path = os.path.join(MODEL_DIR, "sign_language_model.keras")

checkpoint_path = os.path.join(MODEL_DIR, "sign_language_model.h5")

callbacks = [
    EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),

    ModelCheckpoint(
        checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, verbose=1)
]
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    callbacks=callbacks
)

# ── Save Gesture Labels ──────────────────────────────────────────────────────────
labels_path = os.path.join(MODEL_DIR, "gesture_labels.npy")
np.save(labels_path, np.array(GESTURES))
print(f"\n[SAVED] Gesture labels → {labels_path}")

# Also save as JSON for easy reading
json_path = os.path.join(MODEL_DIR, "gesture_labels.json")
with open(json_path, "w") as f:
    json.dump({"gestures": GESTURES, "gesture_to_idx": gesture_to_idx}, f, indent=2)
print(f"[SAVED] Labels JSON   → {json_path}")

# ── Final Report ─────────────────────────────────────────────────────────────────
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"\n{'='*50}")
print(f"  Training complete!")
print(f"  Final Validation Accuracy : {val_acc*100:.1f}%")
print(f"  Final Validation Loss     : {val_loss:.4f}")
print(f"  Model saved to            : {checkpoint_path}")
print(f"{'='*50}")