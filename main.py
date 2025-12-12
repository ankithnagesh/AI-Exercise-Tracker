import argparse
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# -------------------------- Utilities -------------------------------------
def angle_3pt(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Angle ABC in degrees."""
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    dot = ab[0] * cb[0] + ab[1] * cb[1]
    mag_ab = math.hypot(*ab)
    mag_cb = math.hypot(*cb)
    if mag_ab == 0 or mag_cb == 0:
        return 0.0
    cosang = max(min(dot / (mag_ab * mag_cb), 1.0), -1.0)
    return math.degrees(math.acos(cosang))


def ema_filter(prev: Optional[np.ndarray], current: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Exponential smoothing to reduce jitter in keypoints."""
    if prev is None:
        return current
    return alpha * current + (1 - alpha) * prev


# ---------------------- Config -------------------------------------------
EXERCISES = [
    "Biceps Curl",
    "Shoulder Press",
    "Squat",
    "Lateral Arm Raise",
    "Standing Knee Raise",
]

MET_VALUES = {
    "Biceps Curl": 6.0,
    "Shoulder Press": 6.0,
    "Squat": 5.5,
    "Lateral Arm Raise": 5.0,
    "Standing Knee Raise": 4.5,
}

# YOLO COCO keypoint indices (17 kp)
KP = {
    "nose": 0,
    "l_eye": 1,
    "r_eye": 2,
    "l_ear": 3,
    "r_ear": 4,
    "l_shoulder": 5,
    "r_shoulder": 6,
    "l_elbow": 7,
    "r_elbow": 8,
    "l_wrist": 9,
    "r_wrist": 10,
    "l_hip": 11,
    "r_hip": 12,
    "l_knee": 13,
    "r_knee": 14,
    "l_ankle": 15,
    "r_ankle": 16,
}

SKELETON = [
    (KP["l_shoulder"], KP["r_shoulder"]),
    (KP["l_shoulder"], KP["l_elbow"]),
    (KP["l_elbow"], KP["l_wrist"]),
    (KP["r_shoulder"], KP["r_elbow"]),
    (KP["r_elbow"], KP["r_wrist"]),
    (KP["l_shoulder"], KP["l_hip"]),
    (KP["r_shoulder"], KP["r_hip"]),
    (KP["l_hip"], KP["r_hip"]),
    (KP["l_hip"], KP["l_knee"]),
    (KP["r_hip"], KP["r_knee"]),
    (KP["l_knee"], KP["l_ankle"]),
    (KP["r_knee"], KP["r_ankle"]),
]


@dataclass
class ExerciseState:
    reps: int = 0
    stage: Optional[str] = None
    start_time: Optional[float] = None
    calories: float = 0.0
    last_feedback: str = ""
    last_feedback_ts: float = 0.0
    dwell_frames: int = 0  # for debounce
    last_calculated_reps: int = 0


class PoseAnalyzer:
    def __init__(self, weight_kg: float = 70.0):
        self.weight_kg = max(weight_kg, 1.0)
        self.state: Dict[str, ExerciseState] = {name: ExerciseState() for name in EXERCISES}
        self.model = YOLO("yolov8n-pose.pt")
        self.prev_landmarks: Optional[np.ndarray] = None

    def reset(self, exercise: str):
        self.state[exercise] = ExerciseState()

    def _extract_landmarks(self, frame: np.ndarray) -> Optional[np.ndarray]:
        results = self.model.predict(frame, verbose=False, conf=0.4, imgsz=640)
        if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
            return None
        xy = results[0].keypoints.xy[0].cpu().numpy()
        return xy  # shape (17,2)

    def _cooldown_feedback(self, exercise: str, msg: str, cooldown: float = 0.5) -> Optional[str]:
        now = time.time()
        st = self.state[exercise]
        if now - st.last_feedback_ts >= cooldown:
            st.last_feedback = msg
            st.last_feedback_ts = now
            return msg
        return None

    def _calc_calories(self, exercise: str, elapsed_sec: float) -> float:
        met = MET_VALUES.get(exercise, 5.0)
        return met * self.weight_kg * (max(elapsed_sec, 0) / 3600.0)

    def process_frame(self, frame: np.ndarray, exercise: str) -> Tuple[np.ndarray, ExerciseState, str]:
        h, w, _ = frame.shape
        landmarks = self._extract_landmarks(frame)
        if landmarks is None:
            cv2.putText(frame, "No person detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame, self.state[exercise], "No person detected"

        landmarks = ema_filter(self.prev_landmarks, landmarks, alpha=0.35)
        self.prev_landmarks = landmarks.copy()
        lm_list = [(float(x), float(y)) for x, y in landmarks]

        st = self.state[exercise]
        if st.start_time is None:
            st.start_time = time.time()

        feedback = ""
        if exercise == "Biceps Curl":
            feedback = self._biceps_curl(lm_list, st)
        elif exercise == "Shoulder Press":
            feedback = self._shoulder_press(lm_list, st)
        elif exercise == "Squat":
            feedback = self._squat(lm_list, st)
        elif exercise == "Lateral Arm Raise":
            feedback = self._lateral_raise(lm_list, st)
        elif exercise == "Standing Knee Raise":
            feedback = self._knee_raise(lm_list, st)

        # Calories: only increment on new reps (assume ~2.5s per rep)
        if st.reps > st.last_calculated_reps:
            delta_reps = st.reps - st.last_calculated_reps
            seconds_per_rep = 2.5
            cal_inc = self._calc_calories(exercise, delta_reps * seconds_per_rep)
            st.calories += cal_inc
            st.last_calculated_reps = st.reps

        if feedback:
            self._cooldown_feedback(exercise, feedback, cooldown=0.6)
        feedback = st.last_feedback

        self._draw_skeleton(frame, lm_list, feedback)
        self._draw_hud(frame, exercise, st)

        cv2.putText(frame, "Keys: 1-Curl 2-Press 3-Squat 4-Lateral 5-Knee | r-reset | q-quit",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        if feedback:
            cv2.putText(frame, feedback, (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return frame, st, feedback

    # ------------------- Drawing helpers ---------------------------------
    def _draw_skeleton(self, frame: np.ndarray, lm: List[Tuple[float, float]], feedback: str):
        is_error = feedback not in ("", "Good rep!")
        color = (0, 255, 0) if not is_error else (0, 165, 255)
        for a, b in SKELETON:
            pa, pb = lm[a], lm[b]
            cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, 3)
        for x, y in lm:
            cv2.circle(frame, (int(x), int(y)), 4, color, -1)

    def _draw_hud(self, frame: np.ndarray, exercise: str, st: ExerciseState):
        cv2.rectangle(frame, (10, 10), (280, 140), (0, 0, 0), -1)
        cv2.putText(frame, f"Exercise: {exercise}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Reps: {st.reps}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Cal: {st.calories:.2f}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # ------------------- Exercise logic ----------------------------------
    def _biceps_curl(self, lm, st: ExerciseState) -> str:
        r_elbow = angle_3pt(lm[KP["r_shoulder"]], lm[KP["r_elbow"]], lm[KP["r_wrist"]])
        l_elbow = angle_3pt(lm[KP["l_shoulder"]], lm[KP["l_elbow"]], lm[KP["l_wrist"]])
        elbow = min(r_elbow, l_elbow)

        feedback = ""
        if elbow < 60:
            st.dwell_frames += 1
            if st.dwell_frames > 2:
                st.stage = "up"
        elif elbow > 155 and st.stage == "up":
            st.dwell_frames += 1
            if st.dwell_frames > 2:
                st.stage = "down"
                st.reps += 1
                feedback = "Good rep!"
        else:
            st.dwell_frames = 0

        shoulder_y = (lm[KP["l_shoulder"]][1] + lm[KP["r_shoulder"]][1]) / 2
        wrist_y = (lm[KP["l_wrist"]][1] + lm[KP["r_wrist"]][1]) / 2
        if wrist_y < shoulder_y - 20:
            feedback = "Keep elbows pinned"
        return feedback

    def _shoulder_press(self, lm, st: ExerciseState) -> str:
        shoulder_y = (lm[KP["l_shoulder"]][1] + lm[KP["r_shoulder"]][1]) / 2
        wrist_y = (lm[KP["l_wrist"]][1] + lm[KP["r_wrist"]][1]) / 2
        elbow_angle = (
            angle_3pt(lm[KP["r_shoulder"]], lm[KP["r_elbow"]], lm[KP["r_wrist"]])
            + angle_3pt(lm[KP["l_shoulder"]], lm[KP["l_elbow"]], lm[KP["l_wrist"]])
        ) / 2

        feedback = ""
        if wrist_y > shoulder_y + 35:
            st.stage = "down"
        if wrist_y < shoulder_y - 40 and st.stage == "down":
            st.stage = "up"
            st.reps += 1
            feedback = "Good rep!"
        if elbow_angle < 150:
            feedback = "Extend elbows fully"
        return feedback

    def _squat(self, lm, st: ExerciseState) -> str:
        r_angle = angle_3pt(lm[KP["r_hip"]], lm[KP["r_knee"]], lm[KP["r_ankle"]])
        l_angle = angle_3pt(lm[KP["l_hip"]], lm[KP["l_knee"]], lm[KP["l_ankle"]])
        knee_angle = (r_angle + l_angle) / 2

        back_r = angle_3pt(lm[KP["r_shoulder"]], lm[KP["r_hip"]], lm[KP["r_knee"]])
        back_l = angle_3pt(lm[KP["l_shoulder"]], lm[KP["l_hip"]], lm[KP["l_knee"]])
        back_angle = (back_r + back_l) / 2

        knee_forward = (lm[KP["l_knee"]][0] > lm[KP["l_ankle"]][0] + 12) or (
            lm[KP["r_knee"]][0] > lm[KP["r_ankle"]][0] + 12
        )

        feedback = ""
        if knee_angle < 110:
            st.dwell_frames += 1
            if st.dwell_frames >= 2:
                st.stage = "down"
        elif knee_angle > 155 and st.stage == "down":
            st.dwell_frames += 1
            if st.dwell_frames >= 2:
                st.reps += 1
                st.stage = "up"
                st.dwell_frames = 0
                feedback = "Good rep!"
        else:
            st.dwell_frames = 0

        if back_angle < 150:
            feedback = "Straighten your back"
        elif knee_forward:
            feedback = "Keep knees behind toes"
        return feedback

    def _lateral_raise(self, lm, st: ExerciseState) -> str:
        shoulder_y = (lm[KP["l_shoulder"]][1] + lm[KP["r_shoulder"]][1]) / 2
        wrist_y_l, wrist_y_r = lm[KP["l_wrist"]][1], lm[KP["r_wrist"]][1]
        elbow_angle = (
            angle_3pt(lm[KP["r_shoulder"]], lm[KP["r_elbow"]], lm[KP["r_wrist"]])
            + angle_3pt(lm[KP["l_shoulder"]], lm[KP["l_elbow"]], lm[KP["l_wrist"]])
        ) / 2

        arms_up = wrist_y_l < shoulder_y - 25 and wrist_y_r < shoulder_y - 25
        arms_down = wrist_y_l > shoulder_y + 35 and wrist_y_r > shoulder_y + 35

        feedback = ""
        if arms_up:
            st.stage = "up"
        if arms_down and st.stage == "up":
            st.reps += 1
            st.stage = "down"
            feedback = "Good rep!"
        if elbow_angle < 150:
            feedback = "Keep arms straighter"
        return feedback

    def _knee_raise(self, lm, st: ExerciseState) -> str:
        hip_y = (lm[KP["l_hip"]][1] + lm[KP["r_hip"]][1]) / 2
        knee_y_l, knee_y_r = lm[KP["l_knee"]][1], lm[KP["r_knee"]][1]

        knee_up = knee_y_l < hip_y - 25 or knee_y_r < hip_y - 25
        knee_down = knee_y_l > hip_y + 25 and knee_y_r > hip_y + 25

        feedback = ""
        if knee_up:
            st.stage = "up"
        if knee_down and st.stage == "up":
            st.stage = "down"
            st.reps += 1
            feedback = "Good rep!"
        return feedback


# ---------------------- Camera helpers -----------------------------------
def open_capture(camera_index: int) -> Optional[cv2.VideoCapture]:
    backends = []
    if hasattr(cv2, "CAP_AVFOUNDATION"):
        backends.append(cv2.CAP_AVFOUNDATION)
    backends.append(0)
    for backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def run_camera(weight: float, camera: int, start_exercise: str):
    analyzer = PoseAnalyzer(weight_kg=weight)
    current_ex = start_exercise
    cap = open_capture(camera)
    if not cap or not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try --camera 1 or ensure permissions are granted.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame grab failed")
            break
        frame = cv2.flip(frame, 1)
        processed, st, feedback = analyzer.process_frame(frame, current_ex)

        cv2.imshow("AI Exercise Tracker (YOLO Pose)", processed)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("1"):
            current_ex = "Biceps Curl"
            analyzer.reset(current_ex)
        elif key == ord("2"):
            current_ex = "Shoulder Press"
            analyzer.reset(current_ex)
        elif key == ord("3"):
            current_ex = "Squat"
            analyzer.reset(current_ex)
        elif key == ord("4"):
            current_ex = "Lateral Arm Raise"
            analyzer.reset(current_ex)
        elif key == ord("5"):
            current_ex = "Standing Knee Raise"
            analyzer.reset(current_ex)
        elif key == ord("r"):
            analyzer.reset(current_ex)
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="YOLO-based Exercise Tracker (no Tkinter, no Mediapipe)")
    parser.add_argument("--weight", type=float, default=70.0, help="Body weight in kg for calorie calc")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (try 1/2 if needed)")
    parser.add_argument(
        "--exercise",
        type=str,
        default="Biceps Curl",
        choices=EXERCISES,
        help="Starting exercise",
    )
    args = parser.parse_args()
    run_camera(weight=args.weight, camera=args.camera, start_exercise=args.exercise)


if __name__ == "__main__":
    main()

