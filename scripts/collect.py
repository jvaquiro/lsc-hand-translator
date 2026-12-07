"""Graba el dataset de keypoints con la webcam.

Uso:
    python scripts/collect.py --person andres
    python scripts/collect.py --person maria --labels A,B,C --samples 200

Controles: ESPACIO grabar la seña mostrada | S saltar | Q salir.
Guarda en data/raw/<persona>.csv (se agrega si ya existe).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from lsc.config import DATA_RAW, STATIC_LABELS  # noqa: E402
from lsc.dataset import SampleWriter  # noqa: E402
from lsc.pose import to_pixels  # noqa: E402
from lsc.tracker import HandTracker  # noqa: E402
from lsc.viz import draw_landmarks, draw_panel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="Id de quien graba (sin espacios)")
    ap.add_argument("--labels", default=",".join(STATIC_LABELS))
    ap.add_argument("--samples", type=int, default=150, help="Frames con mano por seña")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    writer = SampleWriter(DATA_RAW / f"{args.person}.csv")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"No se pudo abrir la cámara {args.camera}")

    with HandTracker() as tracker:
        i = 0
        while i < len(labels):
            label = labels[i]
            recording, count, countdown_end = False, 0, 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    sys.exit("Fallo leyendo la cámara")
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                hands = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if hands:
                    draw_landmarks(frame, to_pixels(hands[0].landmarks, w, h))

                now = time.monotonic()
                if recording and now >= countdown_end and hands:
                    writer.write(args.person, label, hands[0], w, h)
                    count += 1
                status = ("GRABANDO" if now >= countdown_end else f"en {countdown_end - now:.1f}s") if recording \
                    else "ESPACIO=grabar  S=saltar  Q=salir"
                draw_panel(frame, [f"Sena: {label}   ({i + 1}/{len(labels)})",
                                   f"Muestras: {count}/{args.samples}",
                                   status,
                                   "Varia un poco angulo y distancia mientras graba"])
                cv2.imshow("Recoleccion LSC", frame)
                key = cv2.waitKey(1) & 0xFF

                if count >= args.samples:
                    i += 1
                    break
                if key == ord(" ") and not recording:
                    recording, countdown_end = True, now + 2.0
                elif key == ord("s"):
                    i += 1
                    break
                elif key == ord("q"):
                    i = len(labels)
                    break

    writer.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Listo. Datos en {DATA_RAW / (args.person + '.csv')}")


if __name__ == "__main__":
    main()
