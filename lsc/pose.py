"""Salidas de "pose completa" que pide el curso, a partir de los 21 keypoints.

- Centro (x, y) y desplazamiento (dx, dy) respecto al centro del frame.
- Ángulos de articulaciones de cada dedo.
- Pose 3D de la mano: R (3x3), t (3x1) vía solvePnP + ángulos de Euler.
- Vector de movimiento (vx, vy, vz) por diferencia entre frames, suavizado.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Índices MediaPipe: 0 muñeca; luego 4 por dedo (base -> punta).
FINGER_CHAINS = {
    "pulgar":  [0, 1, 2, 3, 4],
    "indice":  [0, 5, 6, 7, 8],
    "medio":   [0, 9, 10, 11, 12],
    "anular":  [0, 13, 14, 15, 16],
    "menique": [0, 17, 18, 19, 20],
}
HAND_CONNECTIONS = [
    (c[i], c[i + 1]) for c in FINGER_CHAINS.values() for i in range(len(c) - 1)
] + [(5, 9), (9, 13), (13, 17)]

WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17


def camera_matrix(w: int, h: int) -> np.ndarray:
    """Intrínsecos aproximados (f ≈ ancho). Mejor: calibrar con tablero de ajedrez."""
    f = float(w)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


def to_pixels(landmarks: np.ndarray, w: int, h: int) -> np.ndarray:
    return landmarks[:, :2] * np.array([w, h], dtype=np.float32)


def bounding_box(px: np.ndarray, w: int, h: int, margin: int = 20) -> tuple[int, int, int, int]:
    x0, y0 = px.min(axis=0) - margin
    x1, y1 = px.max(axis=0) + margin
    return int(max(x0, 0)), int(max(y0, 0)), int(min(x1, w - 1)), int(min(y1, h - 1))


def center_and_displacement(bbox, w: int, h: int):
    """Centro del bbox y (dx, dy) = centro_mano - centro_frame (px). Para control servovisual."""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx, cy), (cx - w / 2, cy - h / 2)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Ángulo en b (grados) entre los segmentos b->a y b->c. 180 = dedo recto."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def joint_angles(world: np.ndarray) -> dict[str, list[float]]:
    """3 ángulos por dedo (MCP, PIP, DIP; en el pulgar CMC, MCP, IP)."""
    out = {}
    for name, chain in FINGER_CHAINS.items():
        out[name] = [_angle(world[chain[i - 1]], world[chain[i]], world[chain[i + 1]])
                     for i in range(1, len(chain) - 1)]
    return out


def joint_angles_flat(world: np.ndarray) -> np.ndarray:
    return np.array([a for v in joint_angles(world).values() for a in v], dtype=np.float32)


def hand_frame(world: np.ndarray) -> np.ndarray:
    """Marco local de la mano (columnas = ejes x, y, z), origen en la muñeca.

    y: muñeca -> nudillo del medio. z: normal a la palma. x = y × z (marco derecho).
    """
    y = world[MIDDLE_MCP] - world[WRIST]
    y /= np.linalg.norm(y) + 1e-9
    across = world[INDEX_MCP] - world[PINKY_MCP]
    z = np.cross(across, y)
    z /= np.linalg.norm(z) + 1e-9
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def rotation_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) en grados. pitch: eje x, yaw: eje y, roll: eje z."""
    sy = np.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        pitch = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(-R[2, 0], sy)
        roll = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        pitch = np.arctan2(-R[1, 2], R[1, 1])
        yaw = np.arctan2(-R[2, 0], sy)
        roll = 0.0
    return tuple(float(np.degrees(v)) for v in (yaw, pitch, roll))


@dataclass
class HandPose:
    rvec: np.ndarray   # (3,1) Rodrigues
    tvec: np.ndarray   # (3,1) metros, posición de la muñeca respecto a la cámara
    R: np.ndarray      # (3,3)
    euler: tuple[float, float, float]


def estimate_pose(world: np.ndarray, px: np.ndarray, K: np.ndarray) -> HandPose | None:
    """solvePnP entre keypoints 3D (marco local de la mano, metros) y sus píxeles."""
    Rh = hand_frame(world.astype(np.float64))
    local = (world.astype(np.float64) - world[WRIST]) @ Rh   # coordenadas en el marco de la mano
    ok, rvec, tvec = cv2.solvePnP(local, px.astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return HandPose(rvec=rvec, tvec=tvec, R=R, euler=rotation_to_euler(R))


class MotionEstimator:
    """Velocidad suavizada (EMA): v2d en px/s del centro, v3d en m/s de t."""

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self._prev = None
        self.v2d = np.zeros(2)
        self.v3d = np.zeros(3)

    def update(self, center: tuple[float, float], t: np.ndarray | None, now: float):
        c = np.asarray(center, dtype=np.float64)
        t = None if t is None else np.asarray(t, dtype=np.float64).ravel()
        if self._prev is not None:
            pc, pt, pnow = self._prev
            dt = max(now - pnow, 1e-3)
            self.v2d = self.alpha * (c - pc) / dt + (1 - self.alpha) * self.v2d
            if t is not None and pt is not None:
                self.v3d = self.alpha * (t - pt) / dt + (1 - self.alpha) * self.v3d
        self._prev = (c, t, now)
        return self.v2d, self.v3d

    def reset(self):
        self._prev = None
        self.v2d[:] = 0
        self.v3d[:] = 0
