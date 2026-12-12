"""Webcam capture management and MediaPipe Face Landmarker wrapper."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from config.settings import (
    CAMERA_DISCONNECT_GRACE_SEC,
    CAMERA_INDEX,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    FACE_LANDMARKER_TASK_PATH,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LEFT_EYE_CONTOUR_INDICES,
    LEFT_IRIS_INDICES,
    LOW_LIGHT_LUMA_THRESHOLD,
    MAX_NUM_FACES,
    MIN_FACE_DETECTION_CONFIDENCE,
    MIN_FACE_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    RIGHT_EYE_CONTOUR_INDICES,
    RIGHT_IRIS_INDICES,
)

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


@dataclass
class FaceDetectionResult:
    """Structured output for single-frame face landmark detection."""

    face_detected: bool
    face_count: int
    multiple_faces: bool
    landmarks_px: Optional[np.ndarray] = None  # shape (N, 3) pixel coordinates
    landmarks_norm: Optional[np.ndarray] = None  # shape (N, 3) normalized [0..1]
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
    status_text: str = "Face Not Detected"
    low_light_enhanced: bool = False


def apply_low_light_enhancement(
    frame_bgr: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    luma_threshold: float = LOW_LIGHT_LUMA_THRESHOLD,
) -> Tuple[np.ndarray, bool]:
    """Apply adaptive LAB-space CLAHE luminance enhancement when frame brightness is low."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr, False
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    mean_luma = float(np.mean(l_channel))
    if mean_luma >= luma_threshold:
        return frame_bgr, False
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=CLAHE_TILE_GRID_SIZE)
    l_eq = clahe.apply(l_channel)
    merged = cv2.merge((l_eq, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True


def ensure_face_landmarker_model(model_path: Path = FACE_LANDMARKER_TASK_PATH) -> Path:
    """Ensure the MediaPipe FaceLandmarker .task asset exists locally."""
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(model_path))
    return model_path


class WebcamManager:
    """Manages OpenCV VideoCapture with permission error and disconnect detection."""

    def __init__(
        self,
        camera_index: int = CAMERA_INDEX,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        disconnect_grace_sec: float = CAMERA_DISCONNECT_GRACE_SEC,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.disconnect_grace_sec = disconnect_grace_sec
        self._cap: Optional[cv2.VideoCapture] = None
        self._last_frame_time: Optional[float] = None
        self.status_message: str = "Stopped"
        self.is_available: bool = False

    def open(self) -> Tuple[bool, str]:
        """Attempt to open the webcam and verify a frame can be read."""
        self.release()
        try:
            cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                cap.release()
                self.is_available = False
                self.status_message = (
                    "Camera unavailable or permission denied. Check OS camera privacy settings."
                )
                return False, self.status_message

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                self.is_available = False
                self.status_message = (
                    "Camera opened but returned no frames (disconnected or blocked by OS)."
                )
                return False, self.status_message

            self._cap = cap
            self._last_frame_time = time.monotonic()
            self.is_available = True
            self.status_message = "Camera Connected"
            return True, self.status_message
        except Exception as exc:  # pragma: no cover - hardware/OS dependent
            self.is_available = False
            self.status_message = f"Camera error: {exc}"
            return False, self.status_message

    def read_frame(self, mirror: bool = True) -> Tuple[bool, Optional[np.ndarray], str]:
        """Read a frame and detect camera disconnection."""
        if self._cap is None or not self._cap.isOpened():
            self.is_available = False
            self.status_message = "Camera Unavailable"
            return False, None, self.status_message

        ok, frame = self._cap.read()
        now = time.monotonic()
        if not ok or frame is None:
            if (
                self._last_frame_time is not None
                and (now - self._last_frame_time) > self.disconnect_grace_sec
            ):
                self.is_available = False
                self.status_message = "Camera Disconnected"
            else:
                self.status_message = "Waiting for camera frame..."
            return False, None, self.status_message

        self._last_frame_time = now
        self.is_available = True
        self.status_message = "Camera Connected"
        if mirror:
            frame = cv2.flip(frame, 1)
        return True, frame, self.status_message

    def release(self) -> None:
        """Release camera resources safely."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.is_available = False
        self._last_frame_time = None
        self.status_message = "Stopped"


class FaceDetector:
    """Detects facial landmarks using MediaPipe Tasks FaceLandmarker."""

    def __init__(
        self,
        model_path: Path = FACE_LANDMARKER_TASK_PATH,
        max_num_faces: int = MAX_NUM_FACES,
        min_detection_confidence: float = MIN_FACE_DETECTION_CONFIDENCE,
        min_presence_confidence: float = MIN_FACE_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
    ) -> None:
        resolved_path = ensure_face_landmarker_model(model_path)
        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, enhance_low_light: bool = False) -> FaceDetectionResult:
        """Detect face landmarks on a BGR image frame with optional low-light CLAHE."""
        if frame_bgr is None or frame_bgr.size == 0:
            return FaceDetectionResult(
                face_detected=False,
                face_count=0,
                multiple_faces=False,
                status_text="Invalid Frame",
            )

        low_light_applied = False
        work_bgr = frame_bgr
        if enhance_low_light:
            work_bgr, low_light_applied = apply_low_light_enhancement(frame_bgr)

        height, width = work_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = self._landmarker.detect(mp_image)

        face_list = detection_result.face_landmarks
        face_count = len(face_list)
        if face_count == 0:
            return FaceDetectionResult(
                face_detected=False,
                face_count=0,
                multiple_faces=False,
                status_text="Face Not Detected",
                low_light_enhanced=low_light_applied,
            )

        # Conservative handling: select the largest face by bounding box area
        best_landmarks_norm = None
        best_bbox = None
        best_area = -1

        for lm_seq in face_list:
            norm_arr = np.array([[lm.x, lm.y, lm.z] for lm in lm_seq], dtype=np.float64)
            xs = norm_arr[:, 0] * width
            ys = norm_arr[:, 1] * height
            x1 = max(0, int(np.min(xs)))
            y1 = max(0, int(np.min(ys)))
            x2 = min(width - 1, int(np.max(xs)))
            y2 = min(height - 1, int(np.max(ys)))
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area > best_area:
                best_area = area
                best_landmarks_norm = norm_arr
                best_bbox = (x1, y1, x2, y2)

        landmarks_px = best_landmarks_norm.copy()
        landmarks_px[:, 0] *= width
        landmarks_px[:, 1] *= height
        landmarks_px[:, 2] *= width

        multiple_faces = face_count > 1
        status_text = (
            f"Multiple Faces ({face_count})" if multiple_faces else "Face Detected"
        )
        return FaceDetectionResult(
            face_detected=True,
            face_count=face_count,
            multiple_faces=multiple_faces,
            landmarks_px=landmarks_px,
            landmarks_norm=best_landmarks_norm,
            bbox=best_bbox,
            status_text=status_text,
            low_light_enhanced=low_light_applied,
        )

    @staticmethod
    def draw_landmarks(
        frame_bgr: np.ndarray,
        result: FaceDetectionResult,
        draw_mesh_points: bool = True,
    ) -> np.ndarray:
        """Draw face bounding box, sparse facial landmarks, eye contours, and iris centers."""
        annotated = frame_bgr.copy()
        if not result.face_detected or result.landmarks_px is None:
            return annotated

        pts = result.landmarks_px
        if result.bbox is not None:
            x1, y1, x2, y2 = result.bbox
            box_color = (0, 165, 255) if result.multiple_faces else (16, 185, 129)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

        if draw_mesh_points:
            for idx in range(0, min(468, len(pts)), 3):
                px, py = int(pts[idx, 0]), int(pts[idx, 1])
                cv2.circle(annotated, (px, py), 1, (180, 220, 255), -1)

        # Eye contours
        for eye_indices in (LEFT_EYE_CONTOUR_INDICES, RIGHT_EYE_CONTOUR_INDICES):
            contour = np.array(
                [[int(pts[i, 0]), int(pts[i, 1])] for i in eye_indices if i < len(pts)],
                dtype=np.int32,
            )
            if len(contour) > 2:
                cv2.polylines(annotated, [contour], True, (0, 255, 180), 1)

        # Iris centers (if 478 landmarks available)
        if len(pts) >= 478:
            for iris_idx in (LEFT_IRIS_INDICES[0], RIGHT_IRIS_INDICES[0]):
                ix, iy = int(pts[iris_idx, 0]), int(pts[iris_idx, 1])
                cv2.circle(annotated, (ix, iy), 3, (0, 255, 255), -1)

        return annotated

    def close(self) -> None:
        """Close the MediaPipe FaceLandmarker instance."""
        if hasattr(self, "_landmarker") and self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
