"""Dibujo sobre el frame: keypoints, bbox, centro, ejes 3D y panel de datos."""
from __future__ import annotations

import cv2
import numpy as np

from .pose import HAND_CONNECTIONS, HandPose

GREEN, RED, BLUE, WHITE, YELLOW, BLACK = (0, 255, 0), (0, 0, 255), (255, 0, 0), (255, 255, 255), (0, 255, 255), (0, 0, 0)


def draw_landmarks(frame, px: np.ndarray):
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(px[a].astype(int)), tuple(px[b].astype(int)), WHITE, 2)
    for p in px.astype(int):
        cv2.circle(frame, tuple(p), 4, RED, -1)


def draw_bbox_and_center(frame, bbox, center):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, bbox[:2], bbox[2:], GREEN, 2)
    c = (int(center[0]), int(center[1]))
    cv2.drawMarker(frame, (w // 2, h // 2), YELLOW, cv2.MARKER_CROSS, 20, 1)
    cv2.arrowedLine(frame, (w // 2, h // 2), c, YELLOW, 1, tipLength=0.05)   # (dx, dy)
    cv2.circle(frame, c, 6, GREEN, -1)


def draw_axes(frame, pose: HandPose, K: np.ndarray, length: float = 0.06):
    """Ejes XYZ (rojo, verde, azul) del marco de la mano proyectados en la imagen."""
    cv2.drawFrameAxes(frame, K, None, pose.rvec, pose.tvec, length, 3)


def draw_panel(frame, lines: list[str], origin=(10, 10)):
    x, y = origin
    lh = 20
    width = max((len(s) for s in lines), default=0) * 9 + 16
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + lh * len(lines) + 10), BLACK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (x + 8, y + 22 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


def draw_big_text(frame, text: str, sub: str = ""):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 70), (w, h), BLACK, -1)
    cv2.putText(frame, text[-28:], (15, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.2, WHITE, 2, cv2.LINE_AA)
    if sub:
        cv2.putText(frame, sub, (w - 160, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.2, YELLOW, 2, cv2.LINE_AA)
