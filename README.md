# AI Exercise Tracker (YOLO Pose + OpenCV)

YOLO-only desktop tracker with live posture feedback, debounced rep counting, and MET-based calories for five exercises:
1) Biceps Curl  
2) Shoulder Press  
3) Squat  
4) Lateral Arm Raise  
5) Standing Knee Raise  

## What’s inside
- YOLOv8 pose (no Tkinter, no MediaPipe): 17-keypoint COCO skeleton.
- Real-time form cues: “Straighten your back”, “Keep knees behind toes”, “Extend elbows fully”, “Keep elbows pinned”.
- Rep accuracy: exponential smoothing on keypoints + dwell-frame debounce to avoid double counts.
- Calories: only increase when reps increase (per-rep MET increment).
- Hotkey exercise switching without restarting.
- HUD: exercise name, reps, calories; overlay skeleton tinted for errors/warnings.

## Requirements
- Python 3.9+ recommended.
- Install deps in your venv:
  ```
  pip install -r requirements.txt
  ```
- Weights: `yolov8n-pose.pt` auto-fetched by ultralytics; keep it in project root if you download manually.

## Run
```
python main.py --weight 70 --camera 0
```
Runtime keys:
- `1` Biceps Curl
- `2` Shoulder Press
- `3` Squat
- `4` Lateral Arm Raise
- `5` Standing Knee Raise
- `r` reset current exercise counters
- `q` quit

Camera tips (macOS):
- If camera 0 fails, try `--camera 1` (AVFoundation is attempted first).
- Ensure camera permission is granted to your terminal app.

## How reps are detected (per move)
- Biceps Curl: elbow flexion < ~60° marks “up”; extension > ~155° from “up” adds a rep. Cue if wrists drift high (“Keep elbows pinned”).
- Shoulder Press: wrists above shoulder with extended elbows counts the top; returning below shoulder line from a set “up” completes a rep. Cue to “Extend elbows fully”.
- Squat: knee angle < ~110° sets “down”; > ~155° from “down” adds a rep. Form cues: “Straighten your back”, “Keep knees behind toes”.
- Lateral Arm Raise: wrists above shoulder line sets “up”; both arms below shoulder line from “up” adds a rep. Cue to “Keep arms straighter”.
- Standing Knee Raise: knee above hip line sets “up”; both knees down from “up” adds a rep.
All stages use dwell frames to prevent flicker-based miscounts; keypoints are EMA-smoothed to reduce jitter.

## Calories (per-rep increment)
- METs: Curl 6.0, Press 6.0, Squat 5.5, Lateral Raise 5.0, Knee Raise 4.5.
- Only when reps increase: assumes ~2.5 s per rep.
- Formula per rep:
  ```
  calories += MET * weight_kg * (rep_seconds / 3600)
  ```

## Practical accuracy tips
- Keep full body in frame; good lighting; avoid heavy occlusion.
- Angle: side view best for squats/curls; front or 45° works for raises/knee lifts.
- Distance: keep enough space so joints are clearly visible; avoid clipping feet/hands.
- Stable background helps the detector; avoid strong backlight.
python /Users/akash/Projects/Excersise/main.py --camera 1 --weight 70
