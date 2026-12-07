"""Demo en vivo: seguimiento de mano con pose completa + traducción de letras LSC.

Uso:
    python scripts/run_live.py                       # usa models/static_letters.joblib si existe
    python scripts/run_live.py --no-model            # solo seguimiento / pose
    python scripts/run_live.py --serial COM3         # envía dx,dy al Arduino (pan-tilt)
    python scripts/run_live.py --video demo.mp4      # desde archivo

Teclas: Q salir | C borrar texto | ESPACIO agregar espacio | BACKSPACE borrar letra
"""
import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lsc.config import CLASSIFIER_PATH, FEATURE_VERSION  # noqa: E402
from lsc.features import build_features  # noqa: E402
from lsc.pose import (MotionEstimator, bounding_box, camera_matrix,  # noqa: E402
                      center_and_displacement, estimate_pose, joint_angles, to_pixels)
from lsc.tracker import HandTracker  # noqa: E402
from lsc.viz import draw_axes, draw_bbox_and_center, draw_big_text, draw_landmarks, draw_panel  # noqa: E402


class LetterDecoder:
    """Votación en los últimos N frames + umbral de confianza + 'mantener' para escribir."""

    def __init__(self, vote: int, min_conf: float, hold: int):
        self.window = deque(maxlen=vote)
        self.min_conf, self.hold = min_conf, hold
        self.stable, self.stable_count, self.last_written = None, 0, None
        self.text = ""

    def update(self, label: str | None, conf: float):
        self.window.append(label if label is not None and conf >= self.min_conf else None)
        top, n = Counter(self.window).most_common(1)[0]
        current = top if n > len(self.window) // 2 else None
        if current == self.stable:
            self.stable_count += 1
        else:
            self.stable, self.stable_count = current, 1
        if current in (None, "NADA"):
            self.last_written = None          # permite repetir letra tras una pausa
        elif self.stable_count == self.hold and current != self.last_written:
            self.text += current
            self.last_written = current
        return current


def open_serial(port):
    if not port:
        return None
    import serial  # pyserial
    return serial.Serial(port, 115200, timeout=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--model", type=Path, default=CLASSIFIER_PATH)
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--vote", type=int, default=10)
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--hold", type=int, default=15, help="Frames estables para escribir la letra")
    ap.add_argument("--serial", type=str, default=None, help="Puerto del Arduino, p. ej. COM3")
    args = ap.parse_args()

    clf = None
    if not args.no_model and args.model.exists():
        import joblib
        bundle = joblib.load(args.model)
        if bundle.get("feature_version") != FEATURE_VERSION:
            sys.exit("El modelo usa otra versión de features: reentrena con scripts/train.py")
        clf = bundle["model"]
        print(f"Modelo cargado: {bundle['name']} ({len(bundle['labels'])} clases)")
    elif not args.no_model:
        print(f"No hay modelo en {args.model}: solo seguimiento. Entrena con scripts/train.py")

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        sys.exit("No se pudo abrir la fuente de video")
    ser = open_serial(args.serial)
    decoder = LetterDecoder(args.vote, args.min_conf, args.hold)
    motion = MotionEstimator()
    K = None
    fps, t_prev = 0.0, time.monotonic()

    with HandTracker() as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.video:
                frame = cv2.flip(frame, 1)   # vista espejo (handedness de MediaPipe lo asume)
            h, w = frame.shape[:2]
            if K is None:
                K = camera_matrix(w, h)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now

            hands = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            lines = [f"FPS: {fps:.0f}"]
            label, conf = None, 0.0
            if hands:
                hand = hands[0]
                px = to_pixels(hand.landmarks, w, h)
                bbox = bounding_box(px, w, h)
                center, (dx, dy) = center_and_displacement(bbox, w, h)
                pose = estimate_pose(hand.world, px, K)
                v2d, v3d = motion.update(center, None if pose is None else pose.tvec, now)
                angles = joint_angles(hand.world)

                draw_landmarks(frame, px)
                draw_bbox_and_center(frame, bbox, center)
                lines += [f"Mano: {hand.handedness} ({hand.score:.2f})",
                          f"Centro (x,y): ({center[0]:.0f}, {center[1]:.0f}) px",
                          f"Desplaz. (dx,dy): ({dx:+.0f}, {dy:+.0f}) px",
                          f"v2d: ({v2d[0]:+.0f}, {v2d[1]:+.0f}) px/s"]
                if pose is not None:
                    draw_axes(frame, pose, K)
                    t = pose.tvec.ravel()
                    yaw, pitch, roll = pose.euler
                    lines += [f"t (m): ({t[0]:+.2f}, {t[1]:+.2f}, {t[2]:+.2f})",
                              f"yaw/pitch/roll: {yaw:+.0f} / {pitch:+.0f} / {roll:+.0f}",
                              f"v3d (m/s): ({v3d[0]:+.2f}, {v3d[1]:+.2f}, {v3d[2]:+.2f})"]
                lines += [f"{k[:3]}: " + " ".join(f"{a:.0f}" for a in v) for k, v in angles.items()]

                if clf is not None:
                    feats = build_features(hand.landmarks, hand.world, w, h, hand.handedness)
                    proba = clf.predict_proba(feats[None])[0]
                    j = int(np.argmax(proba))
                    label, conf = str(clf.classes_[j]), float(proba[j])
                    lines.append(f"Pred: {label} ({conf:.2f})")
                if ser is not None:
                    ser.write(f"{dx:.0f},{dy:.0f}\n".encode())
            else:
                motion.reset()

            if clf is not None:
                current = decoder.update(label, conf)
                draw_big_text(frame, decoder.text or "_", current or "")
            draw_panel(frame, lines)
            cv2.imshow("LSC - IA & Mini Robots", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                decoder.text = ""
            elif key == ord(" "):
                decoder.text += " "
            elif key == 8:
                decoder.text = decoder.text[:-1]

    cap.release()
    if ser is not None:
        ser.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
