# Datasets Directory

This directory is reserved for publicly available, properly licensed datasets used to train and evaluate eye-state, gaze, or head-pose models in `models/train.py`.

## Folder Structure

- `raw/` — Place downloaded public datasets here (not committed to Git).
- `processed/` — Preprocessed feature CSVs or NumPy arrays generated from `raw/`.

## Recommended Public Datasets (Check License Before Use)

1. **MRL Eye Dataset** (Eye open/closed classification)
   - Labels: Open vs. Closed eyes, glasses, reflections, lighting.
   - Use case: Training eye-state classifier or validating EAR thresholds.

2. **CEW (Closed Eyes in the Wild)**
   - Labels: Open vs. Closed eye patches.
   - Use case: Eye closure detection benchmarking.

3. **MPIIGaze / GazeCapture**
   - Labels: Gaze vectors / screen target coordinates.
   - Note: Requires accepting dataset academic usage terms.

4. **BIWI Kinect Head Pose / AFLW2000**
   - Labels: 3D head orientation (Yaw, Pitch, Roll).
   - Use case: Validating `solvePnP` head pose estimation accuracy.

## Important Academic Integrity Note

- Do **not** fabricate training datasets or accuracy metrics.
- If no external labelled dataset is present in `raw/` or `processed/`, the system uses its documented **rule-based visual attention prototype** and explicitly displays its status as *Prototype (Rule-Based) — Not Trained on Labelled Attention Dataset* in the dashboard and reports.
- You can train a real Random Forest model on your own collected landmark-feature CSV (or a public dataset) by placing a CSV with columns:
  `ear_avg, ear_left, ear_right, gaze_h_ratio, gaze_v_ratio, head_yaw, head_pitch, head_roll, label`
  into `datasets/processed/attention_features.csv` and running `python -m models.train`.
