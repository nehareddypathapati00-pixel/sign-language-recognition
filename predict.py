import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque
from feature_extractor import FeatureExtractor

MODEL_PATH = "model/sign_language_model.h5"
LABELS_PATH = "model/gesture_labels.npy"

SEQUENCE_LEN = 30

model = load_model(MODEL_PATH)
labels = np.load(LABELS_PATH)

extractor = FeatureExtractor()
sequence = deque(maxlen=SEQUENCE_LEN)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    landmarks, hand_lms = extractor.extract(frame)

    if hand_lms is not None:
        sequence.append(landmarks)
    else:
        sequence.clear()

    if len(sequence) == SEQUENCE_LEN:
        input_data = np.expand_dims(np.array(sequence), axis=0)
        probs = model.predict(input_data, verbose=0)[0]
        pred_idx = np.argmax(probs)
        gesture = labels[pred_idx]
        confidence = probs[pred_idx]

        cv2.putText(frame, f"{gesture} ({confidence:.2f})",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 3)

    cv2.imshow("Prediction", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()