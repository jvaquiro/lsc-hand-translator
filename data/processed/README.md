# Datos derivados de LSC70

Los CSV `lsc70_PerXX.csv` contienen **keypoints de mano** (no imágenes) extraídos con MediaPipe
HandLandmarker del subconjunto **LSC70AN** del dataset:

> Universidad del Cauca. *Speak in Colombian Sign Language: A Dynamic LSC70 Database*. Mendeley Data, V2.
> DOI: [10.17632/9ssyn8tff5.2](https://doi.org/10.17632/9ssyn8tff5.2).
> Licencia: [CC BY 4.0](http://creativecommons.org/licenses/by/4.0).

**Cambios realizados:** solo se conservaron las letras de `STATIC_LABELS` (`lsc/config.py`). Las imágenes se
espejaron horizontalmente y se pasaron por MediaPipe, y se guardaron los 21 keypoints normalizados y 3D de la
primera mano detectada. Las imágenes sin mano detectada se descartaron.
Se generan con: `python scripts/extract_images.py data/external/lsc70/LSC70AN --prefix lsc70`.

Este trabajo no está respaldado por los autores del dataset.
