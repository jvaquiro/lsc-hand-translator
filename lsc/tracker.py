"""Detector de mano: envoltorio sobre MediaPipe HandLandmarker (Tasks API)."""
from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import HAND_MODEL_PATH, HAND_MODEL_URL


def ensure_model(path: Path = HAND_MODEL_PATH) -> Path:
    """Descarga el modelo .task de MediaPipe si no existe."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Descargando modelo de mano en {path} ...")
        urllib.request.urlretrieve(HAND_MODEL_URL, path)
    return path


@dataclass
class HandObservation:
    landmarks: np.ndarray        # (21, 3) normalizados: x, y en [0,1], z relativo
    world: np.ndarray            # (21, 3) en metros, origen ~centro de la mano
    handedness: str              # "Right" | "Left" (asumiendo imagen espejada)
    score: float


class HandTracker:
    """Modo VIDEO (por defecto): timestamps crecientes, frames RGB ya espejados.
    Modo imagen (static_images=True): cada imagen es independiente (datasets de fotos).
    """

    def __init__(self, num_hands: int = 1, min_conf: float = 0.5, static_images: bool = False):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._static = static_images
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.IMAGE if static_images else vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, rgb: np.ndarray) -> list[HandObservation]:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._static:
            res = self._landmarker.detect(image)
        else:
            ts = int(time.monotonic() * 1000)
            if ts <= self._last_ts:
                ts = self._last_ts + 1
            self._last_ts = ts
            res = self._landmarker.detect_for_video(image, ts)

        hands = []
        for lms, wlms, handed in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            hands.append(HandObservation(
                landmarks=np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32),
                world=np.array([[p.x, p.y, p.z] for p in wlms], dtype=np.float32),
                handedness=handed[0].category_name,
                score=float(handed[0].score),
            ))
        return hands

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
