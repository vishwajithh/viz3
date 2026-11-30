"""
Subway Surfers webcam controller (MediaPipe Pose + OpenCV + PyAutoGUI)
======================================================================

Install:
    pip install opencv-python mediapipe pyautogui

(Tested against mediapipe 0.10.x, which still ships the `mp.solutions` API.
 Python 3.9 - 3.12 recommended.)

How to use:
    1. Run:  python subway_surfers_pose_control.py
    2. Stand back so your head and both shoulders are visible, and stand still
       for ~1 second while the baseline is captured.
    3. CLICK THE GAME'S BROWSER WINDOW so it has keyboard focus. PyAutoGUI
       sends keystrokes to whichever window is focused. Keep the HUD window
       visible (e.g. side by side) but not focused.
    4. To use 'c' / 'q', the HUD window must be focused. Click it, press the
       key, then click back on the game.

Controls (HUD window focused):
    c = recalibrate standing posture
    q = quit
"""

import time
from statistics import median

import cv2
import mediapipe as mp
import pyautogui

# --------------------------------------------------------------------------
# PyAutoGUI setup: no delay between calls, no corner failsafe.
# --------------------------------------------------------------------------
pyautogui.FAILSAFE = False   # moving the mouse to a corner will NOT abort
pyautogui.PAUSE = 0.0        # no built-in delay after each pyautogui call

# --------------------------------------------------------------------------
# TUNABLE SETTINGS
# --------------------------------------------------------------------------
CAMERA_INDEX = 0

# --- Speed / latency -------------------------------------------------------
# Lower resolution = faster processing = less lag. 640x480 is plenty for pose.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
# MediaPipe model: 0 = lite (fastest), 1 = full, 2 = heavy (slowest).
MODEL_COMPLEXITY = 0

# --- Horizontal lanes ------------------------------------------------------
# Fraction of frame width for the LEFT and RIGHT zones. Nose X < 0.38 -> LEFT,
# nose X > 1 - 0.38 -> RIGHT, otherwise CENTER.
# Smaller value = you must lean further to switch lanes. Larger = more sensitive.
SIDE_ZONE_FRACTION = 0.38

# "lane_sync": the script tracks which lane the game character is in and presses
#              left/right until it matches your body zone (LEFT / CENTER / RIGHT
#              map to lanes -1 / 0 / +1). Feels most natural, but if the game
#              and script drift apart (e.g. after a crash), press 'c' to reset.
# "edge":      presses a key only when you step from CENTER into LEFT/RIGHT.
#              Returning to CENTER sends nothing.
HORIZONTAL_MODE = "lane_sync"

# --- Vertical actions ------------------------------------------------------
# Thresholds are fractions of the FRAME HEIGHT, measured against the calibrated
# standing shoulder height. (Image Y grows downward.)
JUMP_THRESHOLD = 0.08     # shoulders rise  >= 8%  of frame height -> 'up'
CROUCH_THRESHOLD = 0.10   # shoulders drop  >= 10% of frame height -> 'down'

# Hysteresis: after a jump/crouch you must return to within this fraction of
# the threshold before another one can fire (prevents re-triggering while you
# are still holding the pose). 0.5 = come back halfway.
RELEASE_RATIO = 0.5

# --- Debouncing ------------------------------------------------------------
COOLDOWN_SECONDS = 0.15   # minimum time between presses on the same axis
                          # (was 0.25; raise it if keys double-fire)

# --- Calibration -----------------------------------------------------------
CALIBRATION_FRAMES = 30   # frames of valid pose averaged for the baseline

# --- Detection -------------------------------------------------------------
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7
MIN_LANDMARK_VISIBILITY = 0.5  # ignore nose/shoulders below this visibility

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

LANDMARK = mp_pose.PoseLandmark
FONT = cv2.FONT_HERSHEY_SIMPLEX

GREEN = (0, 220, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)
CYAN = (255, 200, 0)


class Controller:
    """Holds calibration, state latches and cooldown timers."""

    def __init__(self):
        self.baseline_y = None          # standing shoulder Y (normalized 0..1)
        self.samples = []               # calibration samples
        self.h_zone = "CENTER"          # current body zone
        self.prev_zone = "CENTER"       # previous zone (for edge mode)
        self.game_lane = 0              # assumed lane in game (-1, 0, +1)
        self.v_state = "STANDING"       # latched vertical state
        self.last_press = {"h": 0.0, "v": 0.0}

    def recalibrate(self):
        self.baseline_y = None
        self.samples.clear()
        self.v_state = "STANDING"
        self.game_lane = 0
        self.prev_zone = "CENTER"

    @property
    def calibrating(self):
        return self.baseline_y is None

    def add_calibration_sample(self, shoulder_y):
        self.samples.append(shoulder_y)
        if len(self.samples) >= CALIBRATION_FRAMES:
            self.baseline_y = median(self.samples)   # median resists outliers
            self.samples.clear()

    def try_press(self, axis, key):
        """Press `key` if this axis' cooldown has elapsed. Returns True if sent."""
        now = time.monotonic()
        if now - self.last_press[axis] < COOLDOWN_SECONDS:
            return False
        pyautogui.press(key)
        self.last_press[axis] = now
        return True

    # ---------------- horizontal ----------------
    def update_horizontal(self, nose_x):
        if nose_x < SIDE_ZONE_FRACTION:
            zone = "LEFT"
        elif nose_x > 1.0 - SIDE_ZONE_FRACTION:
            zone = "RIGHT"
        else:
            zone = "CENTER"
        self.h_zone = zone

        if HORIZONTAL_MODE == "edge":
            if zone != self.prev_zone and self.prev_zone == "CENTER":
                if self.try_press("h", zone.lower()):
                    self.prev_zone = zone
            elif zone != self.prev_zone:
                self.prev_zone = zone    # leaving a side: no key, just re-arm
        else:  # lane_sync
            target = {"LEFT": -1, "CENTER": 0, "RIGHT": 1}[zone]
            if target != self.game_lane:
                step = -1 if target < self.game_lane else 1
                key = "left" if step < 0 else "right"
                if self.try_press("h", key):
                    self.game_lane += step

    # ---------------- vertical ----------------
    def update_vertical(self, shoulder_y):
        # delta < 0 -> shoulders above baseline (jump); delta > 0 -> below (crouch)
        delta = shoulder_y - self.baseline_y

        if self.v_state == "STANDING":
            if delta <= -JUMP_THRESHOLD:
                if self.try_press("v", "up"):
                    self.v_state = "JUMP"
            elif delta >= CROUCH_THRESHOLD:
                if self.try_press("v", "down"):
                    self.v_state = "CROUCH"
        elif self.v_state == "JUMP":
            if delta > -JUMP_THRESHOLD * RELEASE_RATIO:
                self.v_state = "STANDING"
        elif self.v_state == "CROUCH":
            if delta < CROUCH_THRESHOLD * RELEASE_RATIO:
                self.v_state = "STANDING"


def put_text(img, text, org, color=WHITE, scale=0.7, thickness=2):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def get_visible(landmarks, idx):
    lm = landmarks[idx]
    return lm if lm.visibility >= MIN_LANDMARK_VISIBILITY else None


def draw_hud(frame, ctrl, pose_ok, w, h):
    # Zone boundary lines
    left_x = int(w * SIDE_ZONE_FRACTION)
    right_x = int(w * (1.0 - SIDE_ZONE_FRACTION))
    cv2.line(frame, (left_x, 0), (left_x, h), YELLOW, 2)
    cv2.line(frame, (right_x, 0), (right_x, h), YELLOW, 2)

    # Baseline + jump/crouch threshold lines
    if not ctrl.calibrating:
        by = int(ctrl.baseline_y * h)
        jy = int((ctrl.baseline_y - JUMP_THRESHOLD) * h)
        cy = int((ctrl.baseline_y + CROUCH_THRESHOLD) * h)
        cv2.line(frame, (0, by), (w, by), WHITE, 1)
        cv2.line(frame, (0, jy), (w, jy), GREEN, 1)
        cv2.line(frame, (0, cy), (w, cy), RED, 1)
        put_text(frame, "jump line", (8, jy - 6), GREEN, 0.5, 1)
        put_text(frame, "crouch line", (8, cy - 6), RED, 0.5, 1)

    # Status text
    if ctrl.calibrating:
        pct = int(100 * len(ctrl.samples) / CALIBRATION_FRAMES)
        put_text(frame, f"CALIBRATING... stand still ({pct}%)", (10, 30), YELLOW, 0.8)
    elif not pose_ok:
        put_text(frame, "NO POSE - show head and shoulders", (10, 30), RED, 0.8)
    else:
        put_text(frame, f"Horizontal: {ctrl.h_zone}", (10, 30), CYAN, 0.8)
        v_color = {"JUMP": GREEN, "CROUCH": RED}.get(ctrl.v_state, WHITE)
        put_text(frame, f"Vertical:   {ctrl.v_state}", (10, 62), v_color, 0.8)

    put_text(frame, "[c] recalibrate   [q] quit", (10, h - 12), WHITE, 0.6, 1)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {CAMERA_INDEX}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep only the newest frame (less lag)

    ctrl = Controller()
    window = "Subway Surfers Pose Control"

    with mp_pose.Pose(
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        model_complexity=MODEL_COMPLEXITY,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Webcam frame read failed; exiting.")
                break

            frame = cv2.flip(frame, 1)  # mirror view
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)

            pose_ok = False
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
                )

                lms = results.pose_landmarks.landmark
                nose = get_visible(lms, LANDMARK.NOSE)
                l_sh = get_visible(lms, LANDMARK.LEFT_SHOULDER)
                r_sh = get_visible(lms, LANDMARK.RIGHT_SHOULDER)

                if nose and l_sh and r_sh:
                    pose_ok = True
                    shoulder_y = (l_sh.y + r_sh.y) / 2.0

                    if ctrl.calibrating:
                        ctrl.add_calibration_sample(shoulder_y)
                    else:
                        ctrl.update_horizontal(nose.x)
                        ctrl.update_vertical(shoulder_y)

            draw_hud(frame, ctrl, pose_ok, w, h)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                ctrl.recalibrate()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
