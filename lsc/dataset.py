"""Lectura/escritura del dataset de keypoints (un CSV por persona en data/raw/)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .features import build_features
from .tracker import HandObservation

META_COLS = ["person", "label", "handedness", "width", "height"]
LM_COLS = [f"lm{i}_{a}" for i in range(21) for a in "xyz"]
WL_COLS = [f"wl{i}_{a}" for i in range(21) for a in "xyz"]
COLUMNS = META_COLS + LM_COLS + WL_COLS + ["frame"]   # frame: índice en la secuencia (-1 si no aplica)


class SampleWriter:
    """Guarda keypoints crudos (no features) para poder recalcular features luego."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        self._f = open(path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        if new:
            self._w.writerow(COLUMNS)

    def write(self, person: str, label: str, hand: HandObservation, w: int, h: int, frame: int = -1):
        self._w.writerow([person, label, hand.handedness, w, h,
                          *np.round(hand.landmarks.ravel(), 6),
                          *np.round(hand.world.ravel(), 6), frame])

    def close(self):
        self._f.close()


def load_raw(data_dirs):
    """Carga todos los CSV de una carpeta o de una lista de carpetas."""
    import pandas as pd
    if isinstance(data_dirs, (str, Path)):
        data_dirs = [data_dirs]
    files = sorted(f for d in data_dirs for f in Path(d).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No hay CSV en {data_dirs}. Graba datos con scripts/collect.py")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "frame" not in df:
        df["frame"] = -1
    df["frame"] = df["frame"].fillna(-1).astype(int)
    return df


def filter_frames(df, min_frame: int):
    """Quita los primeros frames de cada secuencia (transición hacia la seña). -1 = sin secuencia, se conserva."""
    if min_frame <= 0:
        return df
    return df[(df["frame"] < 0) | (df["frame"] >= min_frame)].reset_index(drop=True)


def to_features(df) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> X (n, 78), y (labels), groups (persona) para validar por persona."""
    lm = df[LM_COLS].to_numpy(np.float32).reshape(-1, 21, 3)
    wl = df[WL_COLS].to_numpy(np.float32).reshape(-1, 21, 3)
    X = np.stack([
        build_features(lm[i], wl[i], int(r.width), int(r.height), r.handedness)
        for i, r in enumerate(df.itertuples(index=False))
    ])
    return X, df["label"].astype(str).to_numpy(), df["person"].astype(str).to_numpy()
