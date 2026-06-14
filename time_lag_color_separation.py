import cv2
from collections import deque
import numpy as np

# ================= SETTINGS =================
video_path = r"Downloads/IMG_1205.mov"

window_name = "Time-Lag Color Separation"
fullscreen = False

display_height = 1080   # increase/decrease depending on screen size

red_delay = 0
green_delay = 8
blue_delay = 16

glow_blur = 4
glow_strength = 0.20
# ============================================

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open video. Check the file path.")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30

buffer_size = max(red_delay, green_delay, blue_delay) + 1
frame_buffer = deque(maxlen=buffer_size)

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)


def resize_keep_aspect(frame, target_height):
    h, w = frame.shape[:2]
    scale = target_height / h
    new_w = int(w * scale)
    return cv2.resize(frame, (new_w, target_height), interpolation=cv2.INTER_LANCZOS4)


def get_delayed_frame(delay):
    idx = len(frame_buffer) - 1 - delay
    if idx < 0:
        idx = 0
    return frame_buffer[idx]


def put_text_with_outline(img, text, pos, scale=1.2):
    x, y = pos
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), 3, cv2.LINE_AA)

    return img


if fullscreen:
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_buffer.append(frame.copy())

    original = frame.copy()

    if len(frame_buffer) < buffer_size:
        rgb_time_lag = frame.copy()
    else:
        frame_r = get_delayed_frame(red_delay)
        frame_g = get_delayed_frame(green_delay)
        frame_b = get_delayed_frame(blue_delay)

        _, _, r = cv2.split(frame_r)
        _, g, _ = cv2.split(frame_g)
        b, _, _ = cv2.split(frame_b)

        rgb_time_lag = cv2.merge([b, g, r])

        glow = cv2.GaussianBlur(rgb_time_lag, (0, 0), glow_blur)
        rgb_time_lag = cv2.addWeighted(rgb_time_lag, 1.0, glow, glow_strength, 0)

    original = resize_keep_aspect(original, display_height)
    rgb_time_lag = resize_keep_aspect(rgb_time_lag, display_height)

    original = put_text_with_outline(original, "Original", (40, 70), scale=1.4)
    rgb_time_lag = put_text_with_outline(rgb_time_lag, "Time-Lag RGB", (40, 70), scale=1.4)

    combined = np.hstack([original, rgb_time_lag])

    cv2.imshow(window_name, combined)

    key = cv2.waitKey(int(1000 / fps)) & 0xFF
    if key in [27, ord("q")]:
        break

cap.release()
cv2.destroyAllWindows()