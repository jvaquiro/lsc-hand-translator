# Traducción del alfabeto dactilológico de la Lengua de Señas Colombiana mediante seguimiento de mano y aprendizaje automático

*Inteligencia Artificial & Mini Robots — Proyecto final — diciembre de 2026*

> Borrador. Las partes marcadas con **[COMPLETAR]** dependen de los datos y resultados reales.
> La sección 4 (pose de la mano) la escribe la Persona A.

## 1. Introducción

En Colombia la comunidad sorda usa la Lengua de Señas Colombiana (LSC), reconocida por la Ley 324 de 1996.
La mayoría de las personas oyentes no la conoce, y eso crea una barrera de comunicación en la vida diaria.
Los sistemas de visión por computador permiten estudiar herramientas que ayuden a reducir esa barrera.

Este proyecto parte del proyecto 2 del curso, *seguimiento de mano con pose completa*, y le agrega una capa de
clasificación. A partir del video de una webcam, el sistema estima la pose de la mano (keypoints, ángulos de las
articulaciones, orientación 3D y movimiento) y traduce a texto las letras del **alfabeto dactilológico de la LSC**.

**Objetivo general.** Construir un sistema que, en tiempo real, siga una mano con webcam y traduzca a texto
las letras estáticas del alfabeto dactilológico de la LSC.

**Objetivos específicos.**
1. Obtener las salidas de pose que pide el curso: centro (x, y), desplazamiento (dx, dy), keypoints,
   ángulos de articulaciones, pose 3D (R, t, yaw/pitch/roll) y vector de movimiento (vx, vy, vz).
2. Construir un dataset de keypoints de varias personas.
3. Entrenar y comparar clasificadores (Random Forest y perceptrón multicapa) y evaluarlos con personas
   que no participaron en el entrenamiento.
4. Integrar el clasificador en una demo en vivo que escriba palabras deletreadas.

## 2. El problema: por qué traducir lengua de señas es difícil

Traducir una lengua de señas completa es un **problema de investigación abierto**. Las razones son:

- **Es un idioma propio.** La LSC tiene gramática, orden de palabras y expresiones propias. No es español hecho con
  las manos, así que reconocer señas no basta: después hay que traducir, como entre dos idiomas.
- **Usa varios canales a la vez.** El significado depende de la forma, la orientación, la ubicación y el movimiento
  de la mano, y también de la expresión facial, las cejas, la boca y la postura. Por ejemplo, las cejas pueden
  convertir una afirmación en pregunta.
- **Usa el espacio como gramática.** Se ubican personas u objetos en puntos del espacio para referirse a ellos después.
  Los verbos se mueven entre esos puntos, y hay clasificadores, que son formas de mano que representan objetos.
- **Hay coarticulación.** En el habla continua una seña se deforma según la anterior y la siguiente, y no hay pausas
  claras entre señas.
- **Hay pocos datos.** Comparado con la voz o el texto existen muy pocos corpus etiquetados, y para la LSC aún menos.
  Etiquetar requiere intérpretes o personas sordas expertas, y no existe una forma escrita estándar.
- **Hay mucha variación.** Cambia entre personas (velocidad, mano dominante), entre regiones y entre contextos.
- **Hay límites técnicos.** Con una sola cámara se pierde la profundidad, y los dedos se tapan entre sí.

**Alcance de este trabajo.** Por eso el proyecto se limita a un subproblema acotado: **letras estáticas del
alfabeto dactilológico, con una mano y una persona frente a la cámara**. Basta con clasificar un frame,
y con keypoints este problema se puede resolver con buena precisión.

| Nivel | Contenido | Estado |
|---|---|---|
| 1 | Letras estáticas del alfabeto | **Implementado** |
| 2 | Letras con movimiento y palabras frecuentes (secuencias + LSTM/GRU) | Trabajo futuro |
| 3 | Frases, dos manos y gestos faciales (MediaPipe Holistic) | Trabajo futuro |

## 3. Metodología

### 3.1 Pipeline

```
Webcam → MediaPipe HandLandmarker (21 keypoints 2D + 3D)
       → Pose: centro, dx/dy, ángulos, R/t (solvePnP), velocidad
       → Normalización → vector de 78 features
       → Clasificador (Random Forest / MLP)
       → Votación temporal en los últimos N frames → texto
```

### 3.2 Transfer learning con MediaPipe

Entrenar una red que reconozca señas directamente desde los píxeles necesitaría miles de videos etiquetados.
En lugar de eso se usa **MediaPipe HandLandmarker**, un modelo de Google ya entrenado con grandes cantidades de imágenes
de manos, como extractor de características. Para cada mano devuelve 21 keypoints en coordenadas de imagen y
21 keypoints 3D en metros (*world landmarks*). Nuestro modelo solo aprende a pasar de 78 números a una letra.
Es un problema pequeño que se resuelve con cientos de muestras por clase y no con millones.
Esto es transfer learning: reutilizamos la representación aprendida por MediaPipe.

### 3.3 Features (78 valores)

1. **Coordenadas normalizadas (63).** Las coordenadas se pasan a píxeles para corregir la relación de aspecto.
   La muñeca se toma como origen, y la escala se divide por la distancia muñeca → nudillo del dedo medio.
   Así el vector no depende de dónde está la mano en la imagen ni de su distancia a la cámara.
   **La rotación no se normaliza**, porque la orientación distingue algunas letras.
2. **Mano izquierda espejada.** Si MediaPipe detecta la mano izquierda, se invierte el eje x, así una persona
   zurda produce el mismo vector que una diestra.
3. **Ángulos de articulaciones (15).** Hay tres ángulos por dedo, calculados con los keypoints 3D.
   Cada uno es el ángulo entre los dos segmentos que se unen en la articulación (180° = dedo recto),
   dividido por 180.

### 3.4 Datos

**Dataset propio.** El script `collect.py` muestra la letra que hay que hacer y graba 150 frames con mano detectada
por letra. Durante la grabación la persona varía un poco el ángulo y la distancia. Se guardan los keypoints crudos
en CSV, no el video, así que el dataset pesa poco y protege la privacidad de los participantes.

- Participantes: **[COMPLETAR: número de personas, mano dominante de cada una]**
- Muestras: **[COMPLETAR: total y por clase]**
- Clases: **[COMPLETAR: lista final de letras]** + `NADA` (mano relajada, sin seña), que sirve para no escribir
  letras basura durante las transiciones.
- Condiciones: **[COMPLETAR: luz, fondos, distancias]**

**Dataset público (opcional): LSC70.** Dataset de la Universidad del Cauca (Mendeley Data, licencia CC BY 4.0):
70 voluntarios, 47 señas y 35 208 imágenes. El subconjunto LSC70ANH contiene el alfabeto y los números con la
mano dominante (120×120 px). Las imágenes se pasan por MediaPipe con `extract_images.py` para obtener keypoints
en el mismo formato. Las imágenes pequeñas se amplían y se les agrega borde, porque el detector de palma falla
cuando la mano llena toda la imagen. **[COMPLETAR: tasa de detección y letras disponibles]**

**Data augmentation.** Sobre el vector de features se generan copias con rotación en el plano (±15°),
escala (±8 %) y ruido gaussiano en las coordenadas y los ángulos. El ruido simula el temblor del detector.

### 3.5 Modelos

| Modelo | Configuración |
|---|---|
| Random Forest | 300 árboles |
| MLP | Estandarización + capas ocultas (128, 64), ReLU, Adam, early stopping |

### 3.6 Evaluación

La precisión se mide siempre con **personas que no estaban en el entrenamiento**: leave-one-person-out con 2 a 5
personas y GroupKFold(5) con más. Si una misma persona aparece en el entrenamiento y en la prueba, el modelo puede
memorizar su forma de hacer las señas, y la precisión sale inflada. Las métricas son la accuracy y el F1 macro,
que pesa igual todas las clases.

### 3.7 Inferencia en vivo

El clasificador da una predicción por frame, y esa predicción oscila entre letras. Para estabilizarla:
1. Se descartan las predicciones con confianza menor a 0.6.
2. Se toma la letra mayoritaria de los últimos 10 frames.
3. La letra se escribe solo si se mantiene estable durante 15 frames (~0.5 s). Para repetir una letra
   hay que pasar antes por `NADA`.

## 4. Seguimiento y pose de la mano

**[Persona A]** Explicar el centro y (dx, dy), los ángulos de las articulaciones, el marco local de la mano
(muñeca y nudillos), solvePnP para obtener R y t, los ángulos de Euler, el vector de movimiento con EMA,
la visualización, y las capturas.

## 5. Resultados

### 5.1 Comparación de modelos

Tabla generada con `python scripts/experiments.py` (archivo `reports/experiments.md`):

**[COMPLETAR: pegar la tabla]**

### 5.2 Matriz de confusión

![Matriz de confusión](../reports/confusion_matrix.png)

**[COMPLETAR]** Letras que más se confunden (salida de `train.py`, "Confusiones más frecuentes") y por qué.
Hipótesis a verificar:
- Letras con la **misma forma de mano y distinta orientación** (pueden quedar muy cerca en las features).
- Letras con un **dedo oculto** detrás de otros, donde MediaPipe estima mal los keypoints.
- Diferencias **entre personas** en cómo hacen la seña.

### 5.3 Efecto de la data augmentation y de los datos públicos

**[COMPLETAR]** Comparar augment 0 / 5 / 10. Comparar datos propios, públicos y combinados, y el caso
"entrenar con público → probar con propio". Si este último sale bajo, indica un cambio de dominio
(otra cámara, resolución, iluminación y forma de hacer la seña).

### 5.4 Demo en vivo

**[COMPLETAR]** Palabras deletreadas de prueba, cuántas salieron bien y la latencia aproximada (FPS).

## 6. Conclusiones

**[COMPLETAR con los números.]** Ideas base:
- Usar keypoints de un modelo preentrenado reduce el problema a clasificar vectores pequeños, y con pocos datos
  se logra **[X] %** de accuracy en personas no vistas.
- La validación por persona es indispensable. **[Comparar contra el split aleatorio si se midió.]**
- Las letras confundidas muestran los límites de usar una sola cámara y solo la mano.

## 7. Trabajo futuro

- **Nivel 2:** secuencias de ~30 frames con LSTM/GRU o CNN 1D para las letras con movimiento y palabras.
- **Nivel 3:** MediaPipe Holistic (dos manos, cara y torso) para incluir los rasgos no manuales.
- Calibrar la cámara (tablero de ajedrez) para mejorar la estimación de t.
- Validar con personas sordas o intérpretes de LSC.

## Referencias

1. Universidad de La Sabana. Dataset LSC-54 (keypoints 3D de LSC). **[COMPLETAR cita exacta si se menciona;
   si no se usa, borrar]**
2. Universidad del Cauca. *Speak in Colombian Sign Language: A Dynamic LSC70 Database*. Mendeley Data, V2.
   DOI: 10.17632/9ssyn8tff5.2. Licencia CC BY 4.0. Artículo: *Data in Brief* 58 (2025) 111213.
3. Lugaresi, C. et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.
4. Zhang, F. et al. (2020). MediaPipe Hands: On-device Real-time Hand Tracking. arXiv:2006.10214.
5. INSOR. *Diccionario básico de la Lengua de Señas Colombiana*.
6. Congreso de Colombia. Ley 324 de 1996.
7. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825-2830.
