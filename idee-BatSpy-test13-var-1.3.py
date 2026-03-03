import cv2
import numpy as np
import time
import os
from datetime import datetime

# ---------------------------
# Configurare BatSpy
# ---------------------------
DOWNSCALE = 4
GHOST_SHOTS = 30
DRAW_ALPHA = 0.7
BRIGHT_THRESH = 150
MIN_CONTOUR_AREA = 500
GHOST_BAR_HEIGHT = 200
GHOST_SAVE_THRESHOLD = 0.15
GHOST_SAVE_INTERVAL = 5.0
ANOMALY_STRUCTURAL_THRESHOLD = 0.04
ANOMALY_ACCUM_FRAMES = 2
PROCESS_EVERY_N_FRAMES = 5

SAVE_FOLDER = "ghost_images"
os.makedirs(SAVE_FOLDER, exist_ok=True)
BELL_STATE = 1

# ---------------------------
# Funcții ghost imaging
# ---------------------------
def simulate_pixel_prob_model_vec(pixel_vals, shots=GHOST_SHOTS):
    theta = pixel_vals * np.pi
    p_obj_1 = np.sin(theta / 2.0) ** 2 if BELL_STATE == 1 else np.cos(theta / 2.0) ** 2
    p_cam_obj1, p_cam_obj0 = 0.9, 0.15

    n_pixels = pixel_vals.size
    p_obj_1_flat = p_obj_1.flatten()
    coinc_11_counts = np.random.rand(shots, n_pixels) < p_obj_1_flat
    d_cam = np.random.rand(shots, n_pixels) < np.where(coinc_11_counts, p_cam_obj1, p_cam_obj0)
    coinc_11_counts = np.sum(coinc_11_counts & d_cam, axis=0)
    return (coinc_11_counts / shots).reshape(pixel_vals.shape)

def compute_ghost_from_mask(mask_small):
    return simulate_pixel_prob_model_vec(mask_small, shots=GHOST_SHOTS)

def overlay_ghost_full_frame(frame, ghost_small, bbox=None, alpha=DRAW_ALPHA):
    """
    Suprapunere full-frame, ghost apare pe toate zonele luminoase.
    bbox nu mai este folosit pentru încadrări.
    """
    ghost_overlay = cv2.resize(cv2.cvtColor((ghost_small * 225).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                               (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    combined = cv2.addWeighted(frame, 1.0, ghost_overlay, alpha, 0)
    return combined

def render_ghost_bar(frame, ghost_small):
    if ghost_small is None: return frame
    h, w, _ = frame.shape
    bar_h = GHOST_BAR_HEIGHT
    bar = np.zeros((bar_h, w, 3), dtype=np.uint8)
    gh_up = cv2.resize(cv2.cvtColor((ghost_small * 225).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                        (w, bar_h - 50), interpolation=cv2.INTER_NEAREST)
    bar[50:50 + gh_up.shape[0], 0:gh_up.shape[1]] = gh_up
    cv2.putText(bar, f"BatSpy - Ghost Imaging Bell State {BELL_STATE}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return np.vstack((bar, frame))

def save_ghost_image_full_frame(frame_shape, ghost_small, anomaly_detected=False):
    h_frame, w_frame = frame_shape[:2]
    canvas = np.zeros((h_frame, w_frame, 3), dtype=np.uint8)
    gh_up = cv2.resize(cv2.cvtColor((ghost_small * 225).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                        (w_frame, h_frame), interpolation=cv2.INTER_NEAREST)
    canvas = gh_up
    if anomaly_detected:
        cv2.putText(canvas, "Anomalie detectata", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = os.path.join(SAVE_FOLDER, f"ghost_{timestamp}.png")
    cv2.imwrite(filename, canvas)
    print(f"[INFO] Ghost image saved: {filename}")

def detect_motion(prev_ghost, current_ghost, threshold=ANOMALY_STRUCTURAL_THRESHOLD):
    if prev_ghost is None:
        return True
    prev_resized = cv2.resize(prev_ghost, (current_ghost.shape[1], current_ghost.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.mean(np.abs(current_ghost - prev_resized)) > threshold

# ---------------------------
# Loop principal
# ---------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened(): exit("Cannot open camera")

last_ghost_small = None
last_ghost_save_time = 0.0
last_time = time.time()
frame_count = 0
anomaly_accumulator = 0

print(f"Starting BatSpy Light - Bell State {BELL_STATE}")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame_disp = cv2.resize(frame, None, fx=1.5, fy=1.5)
    gray = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2GRAY)

    # Mask cu toti pixelii luminoși
    _, bright_mask = cv2.threshold(gray, BRIGHT_THRESH, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3,3), np.uint8)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)

    # Reduce dimensiunea pentru ghost
    small_h = max(4, bright_mask.shape[0] // DOWNSCALE)
    small_w = max(4, bright_mask.shape[1] // DOWNSCALE)
    mask_small = cv2.resize(bright_mask.astype(float)/255.0, (small_w, small_h), interpolation=cv2.INTER_AREA)

    ghost_small = None
    if frame_count % PROCESS_EVERY_N_FRAMES == 0:
        ghost_small = compute_ghost_from_mask(mask_small)
        anomaly_detected = detect_motion(last_ghost_small, ghost_small)

        if anomaly_detected:
            anomaly_accumulator += 1
        else:
            anomaly_accumulator = 0

        confirmed_anomaly = anomaly_accumulator >= ANOMALY_ACCUM_FRAMES

        if confirmed_anomaly and (time.time() - last_ghost_save_time) > GHOST_SAVE_INTERVAL:
            save_ghost_image_full_frame(frame_disp.shape, ghost_small, anomaly_detected=True)
            last_ghost_save_time = time.time()
            anomaly_accumulator = 0

        last_ghost_small = ghost_small.copy()
    else:
        ghost_small = last_ghost_small

    # Overlay ghost full-frame live
    if ghost_small is not None:
        frame_disp = overlay_ghost_full_frame(frame_disp, ghost_small)

    # FPS display
    frame_count += 1
    fps = 1.0 / max(time.time() - last_time, 1e-6)
    last_time = time.time()
    cv2.putText(frame_disp, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Ghost bar vizualizare
    frame_with_ghost_bar = render_ghost_bar(frame_disp, last_ghost_small)
    cv2.imshow("BatSpy Light - Ghost Imaging Alb-Negru", frame_with_ghost_bar)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
