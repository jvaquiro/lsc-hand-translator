# Traductor de alfabeto LSC con seguimiento de mano

Proyecto final de **Inteligencia Artificial & Mini Robots**. Base: proyecto 2 del profesor
(*seguimiento de mano*, pose completa) + una capa de clasificación que traduce el
**alfabeto dactilológico de la Lengua de Señas Colombiana (LSC)** a texto.

## Qué entrega

| Lo que pide el curso | Cómo se calcula | Código |
|---|---|---|
| Centro de la mano (x, y) | Centro del bounding box de los 21 keypoints | `lsc/pose.py: center_and_displacement` |
| Desplazamiento (dx, dy) | Centro de la mano − centro del frame | ídem |
| Keypoints | 21 puntos de MediaPipe HandLandmarker | `lsc/tracker.py` |
| Ángulos de articulaciones | Ángulo entre segmentos de cada dedo (15 en total) | `lsc/pose.py: joint_angles` |
| Reconstrucción 3D (x, y, z) | *World landmarks* de MediaPipe (metros) | `lsc/tracker.py` |
| Pose 3D: R, t, yaw/pitch/roll | Marco local (muñeca, nudillos) + `cv2.solvePnP` | `lsc/pose.py: estimate_pose` |
| Ejes 3D sobre la mano | `cv2.drawFrameAxes` | `lsc/viz.py` |
| Vector de movimiento (vx, vy, vz) | Diferencia de t entre frames, suavizada (EMA) | `lsc/pose.py: MotionEstimator` |
| **Extra: traducción** | Random Forest / MLP sobre 78 features + votación temporal | `scripts/train.py`, `scripts/run_live.py` |

## Pipeline

```
Webcam → MediaPipe (21 keypoints 2D + 3D)
       → pose: centro, dx/dy, ángulos, R/t (solvePnP), velocidad
       → features: muñeca como origen, escala por palma, zurdos espejados (63 + 15 ángulos)
       → clasificador (RF vs MLP) → votación en N frames → texto
```

## Instalación

Usar **Python 3.11 o 3.12** (MediaPipe no siempre tiene wheels para la versión más nueva).

```bash
# con uv (recomendado)
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt

# o con venv normal
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

El modelo de MediaPipe (`models/hand_landmarker.task`) se descarga solo la primera vez.

## Uso

```bash
# 1. Grabar datos (cada persona; ESPACIO graba, S salta, Q sale)
python scripts/collect.py --person andres
python scripts/collect.py --person companero --labels A,B,C --samples 200

# 1b. Alternativa: grabar con el celular (un video por letra: A.mp4, B.mp4, ..., NADA.mp4)
python scripts/extract_videos.py videos/<persona> --person <persona>

# 2. Entrenar (valida dejando una persona fuera si hay >= 2 personas)
python scripts/train.py --augment 5
#   -> models/static_letters.joblib, reports/confusion_matrix.png, reports/metrics.json

# 2b. (Opcional) Datos públicos LSC70: descargar a mano LSC70.zip desde
#     https://data.mendeley.com/datasets/9ssyn8tff5/2 (CC BY 4.0), descomprimir en data/external/lsc70/
#     (ya procesado: data/processed/ trae los keypoints de LSC70AN, no hace falta descargar)
python scripts/extract_images.py data/external/lsc70/LSC70AN --prefix lsc70
#   -> data/processed/lsc70_<persona>.csv

# 2c. Tabla de resultados para el informe (RF vs MLP x augment x propio/público/combinado)
python scripts/experiments.py
#   -> reports/experiments.md

# 2d. Análisis extra para el informe
python scripts/learning_curve.py   # accuracy vs número de personas
python scripts/analyze_frames.py   # accuracy por frame de la transición LSC70
python scripts/unseen_person.py    # accuracy con una persona propia nueva (deja fuera una a la vez)

# 3. Demo en vivo
python scripts/run_live.py                 # pose + traducción
python scripts/run_live.py --no-model      # solo seguimiento

# Pruebas (sin cámara)
python -m pytest -q
```

## Estructura

```
lsc/            config, tracker (MediaPipe), pose, features, dataset, training, viz
scripts/        collect.py, train.py, run_live.py, extract_images.py, experiments.py
tests/          pruebas de pose y features con datos sintéticos
data/raw/       un CSV de keypoints por persona (sí se versiona, pesa poco)
reports/        matriz de confusión y métricas para el informe
data/processed/ keypoints extraídos de datasets públicos
docs/informe.md borrador del informe
docs/plan.md    alcance, cronograma y reparto de tareas
```

## Alcance

Solo software: captura con webcam y procesamiento. **Sin hardware** (no Arduino ni servos).

- **Nivel 1 (entregable):** letras estáticas del alfabeto LSC.
- **Nivel 2 (si alcanza):** letras con movimiento / pocas palabras → secuencias de ~30 frames + LSTM/GRU.
- **Nivel 3 (trabajo futuro):** frases, dos manos, gestos faciales (MediaPipe Holistic).

Traducir LSC completa es un problema de investigación abierto (gramática propia, uso del espacio,
canales no manuales, coarticulación, pocos datos). El nivel 1 es un problema acotado y resuelto con
keypoints + transfer learning (MediaPipe ya aprendió a ver manos; nosotros solo aprendemos 78 números → letra).

## Referencias de datos

- LSC70 (U. del Cauca), subconjunto LSC70ANH: alfabeto y números.
- LSC-54 (U. de La Sabana): keypoints 3D, colores, frases y números.
- Diccionario INSOR / LeSiCo: referencia de cómo se hace cada seña.

Revisar licencias y citarlos en el informe.
