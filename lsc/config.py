"""Configuración global del proyecto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# Modelo preentrenado de MediaPipe (Tasks API)
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

CLASSIFIER_PATH = MODELS_DIR / "static_letters.joblib"

# Nivel 1: letras estáticas del alfabeto LSC.
# TODO(equipo): verificar con el diccionario INSOR qué letras llevan movimiento
# (p. ej. J, Ñ, Z, LL, RR) y sacarlas de esta lista o tratarlas en el nivel 2.
# "NADA" = mano relajada / sin seña; ayuda a no escribir letras basura.
STATIC_LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N",
    "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "NADA",
]

FEATURE_VERSION = 1
