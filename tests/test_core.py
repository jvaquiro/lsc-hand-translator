"""Pruebas sin cámara: pose, features y entrenamiento con datos sintéticos."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lsc.features import N_FEATURES, augment, build_features, normalize_landmarks  # noqa: E402
from lsc.pose import (camera_matrix, estimate_pose, hand_frame, joint_angles,  # noqa: E402
                      rotation_to_euler)


def synthetic_hand():
    """Mano abierta plana en el plano XY (metros), dedos rectos hacia +y."""
    pts = [[0, 0, 0]]
    for x0 in (-0.03, -0.015, 0.0, 0.015, 0.03):
        for k in range(1, 5):
            pts.append([x0 * (1 + 0.1 * k), 0.03 + 0.02 * k, 0.0])
    world = np.array(pts, dtype=np.float32)
    world[1:5, 0] -= 0.02     # pulgar hacia un lado
    world[1:5, 2] += 0.005    # un poco fuera del plano para evitar degeneración
    return world - world.mean(axis=0)


def test_straight_fingers_angles_near_180():
    angles = joint_angles(synthetic_hand())
    for name in ("indice", "medio", "anular", "menique"):
        assert all(a > 160 for a in angles[name][1:]), (name, angles[name])


def test_hand_frame_is_rotation():
    R = hand_frame(synthetic_hand().astype(np.float64))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)


def test_pose_recovers_known_rotation():
    world = synthetic_hand().astype(np.float64)
    w, h = 640, 480
    K = camera_matrix(w, h)
    Rh = hand_frame(world)
    local = (world - world[0]) @ Rh
    rvec_true = np.array([[0.2], [-0.3], [0.1]])
    tvec_true = np.array([[0.05], [-0.02], [0.5]])
    px, _ = cv2.projectPoints(local, rvec_true, tvec_true, K, None)
    pose = estimate_pose(world.astype(np.float32), px.reshape(-1, 2), K)
    assert pose is not None
    assert np.allclose(pose.tvec, tvec_true, atol=1e-3)
    R_true, _ = cv2.Rodrigues(rvec_true)
    assert np.allclose(pose.R, R_true, atol=1e-3)


def test_euler_identity():
    assert np.allclose(rotation_to_euler(np.eye(3)), (0, 0, 0))


def test_left_hand_mirrors_to_right():
    world = synthetic_hand()
    lm = np.random.default_rng(0).uniform(0.3, 0.7, size=(21, 3)).astype(np.float32)
    mirrored = lm.copy()
    mirrored[:, 0] = 1 - mirrored[:, 0]
    a = normalize_landmarks(lm, 640, 480, "Right")
    b = normalize_landmarks(mirrored, 640, 480, "Left")
    assert np.allclose(a, b, atol=1e-5)
    assert build_features(lm, world, 640, 480, "Right").shape == (N_FEATURES,)


def test_augment_shape():
    X = np.random.default_rng(0).normal(size=(10, N_FEATURES)).astype(np.float32)
    assert augment(X, 3, np.random.default_rng(1)).shape == (30, N_FEATURES)
