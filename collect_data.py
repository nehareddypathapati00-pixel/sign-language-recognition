
import cv2
import numpy as np
import mediapipe as mp
import os
import time

# ── Configuration ──────────────────────────────────────────────────────────────
GESTURES      = ["hello", "thanks", "yes", "no", "iloveyou"]  # Add your own!
SEQUENCE_LEN  = 30          # Number of frames per sample (the "window")
SAMPLES_EACH  = 40          # How many samples to collect per gesture
DATA_DIR      = "data/gestures"   # Where to save the numpy files
# ───────────────────────────────────────────────────────────────────────────────

# Set up MediaPipe Hands
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
hands_model = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def extract_landmarks(frame):
    """
    Run MediaPipe on a BGR frame and return a flat array of 63 values
    (21 landmarks × 3 coordinates: x, y, z).
    Returns zeros if no hand is detected.
    """
    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results  = hands_model.process(rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        # Flatten all (x, y, z) into one list of 63 numbers
        landmarks = []
        for lm in hand.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])
        return np.array(landmarks), results.multi_hand_landmarks[0]
    else:
        return np.zeros(63), None   # No hand → zero vector

def create_dirs():
    """Create a folder for every gesture."""
    for gesture in GESTURES:
        path = os.path.join(DATA_DIR, gesture)
        os.makedirs(path, exist_ok=True)
    print(f"[INFO] Data directories created inside '{DATA_DIR}/'")

def count_existing_samples(gesture):
    """Return how many .npy files already exist for this gesture."""
    path = os.path.join(DATA_DIR, gesture)
    return len([f for f in os.listdir(path) if f.endswith(".npy")])

def collect():
    create_dirs()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check your camera index.")
        return

    print("\n[INFO] Webcam opened. Instructions will appear on screen.")
    print("[INFO] Press 'q' at any time to quit.\n")

    for gesture in GESTURES:
        start_sample = count_existing_samples(gesture)
        target       = start_sample + SAMPLES_EACH
        sample_idx   = start_sample

        print(f"\n──────────────────────────────────────────")
        print(f"  Gesture : {gesture.upper()}")
        print(f"  Collecting samples {start_sample+1} → {target}")
        print(f"  Get ready! Recording starts in 3 seconds…")
        print(f"──────────────────────────────────────────")

        # ── Countdown before recording ──────────────────────────────────────
        countdown_start = time.time()
        while time.time() - countdown_start < 3:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)          # Mirror so it feels natural

            remaining = 3 - int(time.time() - countdown_start)
            cv2.putText(frame, f"GET READY: {gesture.upper()}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 0), 3)
            cv2.putText(frame, f"Starting in {remaining}s", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            cv2.imshow("Data Collection", frame)
            cv2.waitKey(1)

        # ── Recording loop ───────────────────────────────────────────────────
        while sample_idx < target:
            sequence = []   # Will hold SEQUENCE_LEN landmark vectors

            for frame_num in range(SEQUENCE_LEN):
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)

                landmarks, hand_lms = extract_landmarks(frame)
                sequence.append(landmarks)

                # Draw hand skeleton if detected
                if hand_lms:
                    mp_drawing.draw_landmarks(frame, hand_lms,
                                              mp_hands.HAND_CONNECTIONS)

                # HUD overlay
                progress = int((frame_num / SEQUENCE_LEN) * 200)
                cv2.rectangle(frame, (20, 420), (20 + progress, 440),
                              (0, 255, 0), -1)
                cv2.rectangle(frame, (20, 420), (220, 440), (255,255,255), 2)

                cv2.putText(frame, f"Gesture: {gesture.upper()}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.putText(frame,
                            f"Sample {sample_idx+1}/{target}  Frame {frame_num+1}/{SEQUENCE_LEN}",
                            (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (200, 200, 200), 2)
                cv2.putText(frame, "Press 'q' to quit", (20, 460),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 2)

                cv2.imshow("Data Collection", frame)
                key = cv2.waitKey(10) & 0xFF
                if key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    print("\n[INFO] Collection stopped by user.")
                    return

            # Save the 30-frame sequence as a .npy file
            if len(sequence) == SEQUENCE_LEN:
                save_path = os.path.join(DATA_DIR, gesture,
                                         f"{sample_idx}.npy")
                np.save(save_path, np.array(sequence))
                print(f"  [SAVED] Sample {sample_idx+1} → {save_path}")
                sample_idx += 1

            # Short pause between samples so user can reposition
            time.sleep(0.2)

    cap.release()
    cv2.destroyAllWindows()
    print("\n[DONE] Data collection complete!")
    print(f"       Files saved in '{DATA_DIR}/'")
    print("       Run train_model.py next.\n")

if __name__ == "__main__":
    collect()
