"""Normalización de keypoints -> vector de features para el clasificador.

Vector (78): 21 puntos normalizados (63) + 15 ángulos de articulaciones / 180.
- Origen en la muñeca, escala = distancia muñeca -> nudillo del medio.
- Mano izquierda se espeja (x -> -x) para que todo parezca mano derecha.
- No se normaliza la rotación: la orientación distingue letras (p. ej. U vs N).
"""
from __future__ import annotations

import numpy as np

from .pose import MIDDLE_MCP, WRIST, joint_angles_flat

N_POINTS = 21
N_ANGLES = 15
N_FEATURES = N_POINTS * 3 + N_ANGLES


def normalize_landmarks(landmarks: np.ndarray, w: int, h: int, handedness: str) -> np.ndarray:
    pts = landmarks.astype(np.float32).copy()
    pts[:, 0] *= w          # a píxeles para corregir la relación de aspecto
    pts[:, 1] *= h
    pts[:, 2] *= w          # MediaPipe: z está en la misma escala que x
    if handedness == "Left":
        pts[:, 0] = -pts[:, 0]
    pts -= pts[WRIST]
    scale = np.linalg.norm(pts[MIDDLE_MCP, :2])
    return pts / max(scale, 1e-6)


def build_features(landmarks: np.ndarray, world: np.ndarray, w: int, h: int, handedness: str) -> np.ndarray:
    pts = normalize_landmarks(landmarks, w, h, handedness)
    angles = joint_angles_flat(world) / 180.0
    return np.concatenate([pts.ravel(), angles]).astype(np.float32)


def augment(X: np.ndarray, n_copies: int, rng: np.random.Generator,
            max_rot_deg: float = 15.0, noise: float = 0.02, scale: float = 0.08) -> np.ndarray:
    """Data augmentation sobre features: rotación en el plano, escala y ruido."""
    if n_copies <= 0:
        return X[:0]
    out = []
    for _ in range(n_copies):
        pts = X[:, :N_POINTS * 3].reshape(-1, N_POINTS, 3).copy()
        ang = X[:, N_POINTS * 3:].copy()
        theta = np.radians(rng.uniform(-max_rot_deg, max_rot_deg, size=len(X)))
        c, s = np.cos(theta), np.sin(theta)
        x, y = pts[..., 0].copy(), pts[..., 1].copy()
        pts[..., 0] = c[:, None] * x - s[:, None] * y
        pts[..., 1] = s[:, None] * x + c[:, None] * y
        pts *= rng.uniform(1 - scale, 1 + scale, size=(len(X), 1, 1))
        pts += rng.normal(0, noise, size=pts.shape)
        ang += rng.normal(0, 2.0 / 180.0, size=ang.shape)
        out.append(np.concatenate([pts.reshape(len(X), -1), ang], axis=1))
    return np.concatenate(out).astype(np.float32)
