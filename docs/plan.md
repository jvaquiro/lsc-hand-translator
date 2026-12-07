# Plan de trabajo — entrega 9 de diciembre de 2026

Equipo de 2. Base de código ya lista (tracker, pose, features, recolección, entrenamiento, demo). Alcance: solo captura con webcam, sin hardware.
Quedan **2 días**: priorizar que la demo funcione y que haya resultados medibles.

- **Persona A — Visión / pose / demo**
- **Persona B — Datos / modelo / informe**

## Día 1 — lunes 7 dic (hoy)

| # | Persona A | Persona B |
|---|---|---|
| 1 | Instalar entorno (`README`), correr `pytest` y `run_live.py --no-model` | Instalar entorno, correr `pytest` |
| 2 | Revisar en vivo cada salida: centro, dx/dy, ejes 3D, yaw/pitch/roll, v3d. Corregir signos/ejes raros | Definir la lista final de letras estáticas con diccionario INSOR → editar `STATIC_LABELS` en `lsc/config.py` |
| 3 | Grabar su dataset: `collect.py --person <nombre>` (150 muestras/letra, variar ángulo y distancia) | Grabar su dataset igual |
| 4 | Conseguir 1–2 personas más que graben (familia/compañeros) — **mínimo 3 personas en total** | Primer `train.py`, revisar `reports/confusion_matrix.png`, anotar letras confundidas |
| 5 | Probar la demo con distintas luces, fondos y distancias; anotar fallos de detección | Opcional: extraer keypoints de LSC70ANH (alfabeto) para comparar público vs propio |

**Fin del día 1:** dataset de ≥3 personas commiteado en `data/raw/`, primer modelo entrenado.

## Día 2 — martes 8 dic

| # | Persona A | Persona B |
|---|---|---|
| 1 | Ajustar demo en vivo: `--vote`, `--min-conf`, `--hold` para que escriba palabras sin basura | Regrabar letras con más confusión; probar `--augment` 0/5/10 y comparar |
| 2 | Grabar video de la demo (respaldo por si falla la cámara en la sustentación) | Tabla de resultados: RF vs MLP, leave-one-person-out, con/sin augmentation |
| 3 | Capturas para el informe: ejes 3D, bbox, panel de datos | Informe: introducción, por qué traducir LSC es problema abierto, metodología, pipeline |
| 4 | Sección del informe: pose (solvePnP, marco de la mano, Euler), velocidad, dx/dy | Sección de resultados: matriz de confusión, letras confusas y por qué |
| 5 | Diapositivas de la parte técnica de visión/pose | Diapositivas de datos/modelo/resultados + conclusiones y trabajo futuro (nivel 2/3) |

**Fin del día 2:** informe y diapositivas listos, demo ensayada **2 veces** juntos.

## Día 3 — miércoles 9 dic (entrega)

- Mañana: ensayo final, revisar que el equipo de la sustentación abre cámara y corre `run_live.py`.
- Llevar el video de respaldo y el modelo `.joblib` ya entrenado.

## Reglas del repo

- Una rama por tarea si se tocan los mismos archivos; commits pequeños.
- Los CSV de `data/raw/` sí se suben (pesan poco). Los modelos no: se regeneran con `train.py`.
- Validar **siempre** con personas que no están en el entrenamiento (lo hace `train.py` solo).
