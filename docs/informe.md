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

**Dataset propio.** Hay dos formas de grabar. `collect.py` usa la webcam: muestra la letra y graba 150 frames
con mano detectada. `extract_videos.py` procesa videos grabados con el celular, uno por letra (`A.mp4`, `B.mp4`…):
descarta los primeros y últimos 0,7 s, toma 1 de cada 2 frames y avisa cuando la detección es baja. Solo se guardan
los keypoints en CSV, no los videos, así que el dataset pesa poco y protege la privacidad de los participantes.

- Participantes: 3, con 5 343 muestras en total.
  - `julian`: Julián, diestro, grabado por el equipo (detalles abajo).
  - `kathleen`: 982 muestras, de un video público de enseñanza del abecedario LSC en YouTube. Se cortó por letra
    y se recortó a la región de la mano (384×384), sin la cara. La N casi no se detecta (32 % de los frames).
  - `other`: 1 742 muestras, de un video de celular (478×850) cortado por letra, con la mano sobre fondo negro.
  - Solo Julián grabó `NADA`.
- Grabación de Julián: celular en vertical (478×850, 30 fps), fondo de pared y puerta, luz natural de interior,
  un video de 4 a 20 s por letra, moviendo un poco la mano durante la toma.
- Muestras: 2 619 de 24 letras + `NADA`.
  - `NADA` se tuvo que regrabar: la primera toma duraba 2,5 s y la mano formaba una A, lo que habría enseñado
    al modelo que "A = nada". La nueva toma es la mano abierta y relajada (palma y dorso), con 144 muestras.
  - `C` casi no se detecta (7 % de los frames, aun regrabada con la mano completa en el cuadro). Vista de perfil,
    la C deja los dedos tapados unos con otros y MediaPipe no encuentra la mano. Con un umbral de confianza más bajo
    sube solo al ~20 %. En el modelo, la C depende casi solo de LSC70, donde la mano se ve más de frente.
  - `J` está fuera del alcance (lleva movimiento).
- Clases objetivo: las 24 letras estáticas + `NADA` (mano relajada, sin seña), que sirve para no escribir letras
  basura durante las transiciones.

**Dataset público: LSC70.** Dataset de la Universidad del Cauca (Mendeley Data, licencia CC BY 4.0):
70 voluntarios, 47 señas y 35 208 imágenes tomadas con celular, sin controlar la luz ni la ropa. Cada seña tiene
6 frames. Se usó el subconjunto **LSC70AN** (640×480, escena completa), porque se parece más a una webcam que los
recortes de 120×120 de LSC70ANH. En una prueba con 2 personas, los dos subconjuntos dieron ~100 % de detección.
Las imágenes se pasan por MediaPipe con `extract_images.py` para obtener keypoints en el mismo formato del
dataset propio. Se tomaron solo las 24 letras estáticas.

- Imágenes procesadas: 10 080 (70 personas × 24 letras × 6 frames).
- **Mano detectada en 9 968 (98,9 %).** La peor letra fue B (96 %).
- Los voluntarios no eran expertos en LSC, así que algunas señas pueden estar mal hechas (los autores lo advierten).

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

De cada frame, MediaPipe HandLandmarker entrega los 21 keypoints en dos formas: coordenadas de imagen
normalizadas (x, y en [0, 1], z relativo) y *world landmarks* 3D en metros con el origen cerca del centro
de la mano. A partir de esos keypoints se calculan las salidas de pose que pide el curso. El código está en
`lsc/pose.py` y se dibuja en vivo en `scripts/run_live.py`.

### 4.1 Centro y desplazamiento (dx, dy)

Primero se pasan los 21 keypoints de coordenadas normalizadas a píxeles multiplicando por el ancho y el alto
del frame. Con esos puntos se calcula una caja (*bounding box*) que encierra la mano, con un margen de 20 px.
El **centro** es el punto medio de esa caja, (cx, cy).

El **desplazamiento** mide dónde está la mano respecto al centro de la imagen:

```
(dx, dy) = (cx − w/2, cy − h/2)
```

Es decir, dx y dy son cero cuando la mano está centrada, positivos hacia la derecha y hacia abajo. Dan una
idea rápida de la ubicación de la mano en el cuadro, en píxeles. En la visualización se dibujan la caja (verde),
una cruz amarilla en el centro del frame y una flecha amarilla desde esa cruz hasta el centro de la mano, que
representa el vector (dx, dy).

### 4.2 Ángulos de las articulaciones

Cada dedo es una cadena de keypoints que va de la muñeca a la punta. El pulgar es `[0, 1, 2, 3, 4]`, el índice
`[0, 5, 6, 7, 8]`, y así los cinco. Por cada dedo se calculan **tres ángulos**, uno en cada articulación interna
de la cadena (MCP, PIP y DIP en los dedos largos; CMC, MCP e IP en el pulgar). En total son 15 ángulos.

El ángulo en una articulación `b`, con vecinos `a` y `c`, es el ángulo entre los segmentos `b→a` y `b→c`:

```
ángulo(a, b, c) = arccos( (b→a) · (b→c) / (|b→a| · |b→c|) )
```

Un dedo estirado da un ángulo cercano a **180°** y un dedo doblado da un ángulo menor. Estos ángulos se calculan
con los keypoints 3D (*world landmarks*), no con los de imagen, para que no dependan de la perspectiva de la cámara.
Describen la forma de la mano, que es lo que más distingue a unas letras de otras, y por eso entran también en el
vector de features (sección 3.3), divididos por 180.

### 4.3 Marco local de la mano

Para hablar de la orientación de la mano se construye un sistema de coordenadas propio, pegado a la mano, con
origen en la **muñeca** (keypoint 0). Sus tres ejes se arman con tres keypoints estables:

- **Eje y:** de la muñeca al nudillo del dedo medio (keypoint 9). Apunta "hacia los dedos".
- **Eje z:** normal a la palma. Se obtiene con el producto cruz entre el vector que une el nudillo del índice
  (keypoint 5) con el del meñique (keypoint 17) y el eje y.
- **Eje x:** el producto cruz y × z, que completa un marco derecho (ortonormal).

Usar la muñeca y los nudillos del índice, el medio y el meñique, que casi no se mueven al doblar los dedos, hace
que el marco dependa de cómo está colocada la mano y no de qué letra forma. Este marco cumple dos papeles: es la
referencia para medir la orientación 3D (sección 4.4) y, al expresar los keypoints en él, da una forma de la mano
invariante a la rotación (la feature extra que se probó en la sección 5.3).

### 4.4 Pose 3D con solvePnP y ángulos de Euler

La rotación y la traslación de la mano respecto a la cámara se estiman con `cv2.solvePnP`, el método clásico de
*Perspective-n-Point*: dados puntos 3D de un objeto y sus proyecciones 2D en la imagen, encuentra la pose de la
cámara que mejor explica esas proyecciones. Aquí:

- Los **puntos 3D** son los 21 keypoints expresados en el marco local de la mano (sección 4.3), en metros.
- Los **puntos 2D** son esos mismos keypoints en píxeles.
- La **matriz de la cámara** K se arma con una aproximación de la distancia focal igual al ancho de la imagen
  (f ≈ w) y el centro óptico en la mitad del frame. Es una aproximación: calibrar la cámara con un tablero de
  ajedrez mejoraría sobre todo la traslación t (queda como trabajo futuro, sección 7).

solvePnP (variante `SOLVEPNP_SQPNP`) devuelve un vector de rotación de Rodrigues, que con `cv2.Rodrigues` se
convierte en la matriz de rotación **R** (3×3), y el vector de traslación **t** (3×1, en metros), que es la
posición de la muñeca respecto a la cámara.

La matriz R es exacta pero poco legible, así que se traduce a tres **ángulos de Euler** más intuitivos:

- **yaw** (giro alrededor del eje y): la mano apunta a izquierda o derecha.
- **pitch** (giro alrededor del eje x): la mano se inclina arriba o abajo.
- **roll** (giro alrededor del eje z): la mano gira sobre sí misma, palma o dorso.

Se obtienen de las entradas de R con `arctan2`, con el caso especial de *gimbal lock* (cuando pitch se acerca a
±90° y yaw y roll dejan de ser independientes). Importante: la orientación **no se normaliza** en el vector de
features, porque distingue algunas letras (sección 3.3). En la visualización, `cv2.drawFrameAxes` proyecta los
tres ejes del marco de la mano sobre la imagen (rojo = x, verde = y, azul = z).

### 4.5 Vector de movimiento suavizado (EMA)

El movimiento se estima por diferencia entre frames, dividida por el tiempo transcurrido: la velocidad 2D (v2d)
del centro en píxeles por segundo, y la velocidad 3D (v3d) de la traslación t en metros por segundo. La diferencia
cruda entre dos frames es ruidosa (el detector tiembla unos píxeles de un frame al siguiente), así que se suaviza
con una **media móvil exponencial** (EMA), con α = 0,3:

```
v ← α · (medición nueva) + (1 − α) · v
```

Un α bajo da más peso al historial y produce una velocidad más estable pero con algo de retraso; α = 0,3 es un
compromiso entre estabilidad y respuesta. Cuando la mano desaparece del cuadro, el estimador se reinicia para no
arrastrar una velocidad vieja. Este vector de movimiento sirve de base para el nivel 2 (letras con movimiento),
donde la trayectoria, y no un solo frame, define la seña.

### 4.6 Visualización

`scripts/run_live.py` dibuja todo sobre el video en tiempo real: los 21 keypoints y sus conexiones, la caja y el
centro de la mano, la flecha de (dx, dy), los ejes 3D del marco de la mano, y un panel con los números (FPS,
mano detectada y confianza, centro, dx/dy, t, yaw/pitch/roll, velocidades y los 15 ángulos). Cuando hay un modelo
cargado, abajo se muestra la letra predicha y el texto que se va deletreando.

Captura de la demo mostrando los ejes 3D, la caja y el panel de datos:

![Pose de la mano en la demo en vivo](../reports/pose_demo.png)

## 5. Resultados

### 5.1 Comparación de modelos

Evaluación sobre LSC70 con GroupKFold(5) por persona: cada fold prueba con 14 personas que el modelo no vio.
Hay 24 clases, así que el azar daría 4,2 %. Tabla generada con `python scripts/experiments.py`:

| Modelo | Augmentation | Accuracy | F1 macro |
|---|---|---|---|
| Random Forest | 0 | 0,653 | 0,661 |
| Random Forest | ×5 | 0,661 | 0,667 |
| **Random Forest** | **×10** | **0,664** | **0,670** |
| MLP (128, 64) | 0 | 0,642 | 0,647 |
| MLP (128, 64) | ×5 | 0,640 | 0,644 |
| MLP (128, 64) | ×10 | 0,642 | 0,647 |

- El **Random Forest supera al MLP** por ~2 puntos y es más rápido de entrenar.
- La **data augmentation aporta poco** (+1,1 puntos en RF, nada en MLP). Con 70 personas, la variación real
  entre personas ya es mucho mayor que la que simulan la rotación y el ruido.

Los resultados con datos propios (cambio de dominio y personalización) están en la sección 5.3.

### 5.2 Matriz de confusión

![Matriz de confusión](../reports/confusion_matrix.png)

Pares que más se confunden (Random Forest, LSC70, personas no vistas):

| Real → Predicha | Errores | Interpretación probable |
|---|---|---|
| E → C, C → E | 41, 38 | Dedos curvados en ambas; solo cambia cuánto se cierra la mano |
| N → M, S → M | 39, 30 | Puño con dedos sobre el pulgar; se diferencian por cuántos dedos tapan el pulgar, que queda oculto |
| H → A, H → S, H → G | 32, 28, 28 | Formas de puño parecidas que dependen de la orientación |
| F → L | 32 | Pulgar e índice protagonistas en ambas |
| V → R | 28 | Índice y medio extendidos; en R se cruzan, y el cruce casi no se ve de frente |

Por clase, las mejores son D, L, T y K (F1 ≈ 0,80) y las peores S (0,40), H (0,44), Q (0,54), M y G (0,57).
Los errores se concentran en **puños con el pulgar oculto** y en letras que se distinguen por **detalles finos de un
dedo**. Es justo donde una sola cámara RGB y MediaPipe estiman peor los keypoints.

Además, al revisar las imágenes de LSC70, **G, H y S salen borrosas por movimiento** en varios voluntarios.
Eso sugiere que en la LSC estas letras llevan movimiento, así que un solo frame no basta para reconocerlas.
**[VERIFICAR con el diccionario INSOR.]** Si se confirma, deberían pasar al nivel 2 (secuencias),
igual que J, Ñ y Z.

### 5.3 Efecto de la data augmentation y de los datos públicos

**¿Los frames de transición son ruido?** Cada seña de LSC70 tiene 6 frames, y se sospechaba que los primeros
correspondían al movimiento hacia la seña. No es así: la accuracy es igual en todos los frames (0,645 a 0,664),
y descartar los primeros frames no mejora nada (`scripts/analyze_frames.py`, `reports/accuracy_por_frame.png`).
Los 6 frames muestran prácticamente la misma pose.

**¿Ayudan features más ricas?** Se probó agregar la forma 3D de la mano expresada en su propio marco local
(invariante a la rotación) y las distancias entre las puntas de los dedos. La accuracy pasó de 0,653 a 0,667:
una mejora marginal, así que **el cuello de botella no son las features**.

**¿Ayudan más personas?** Curva de aprendizaje (`scripts/learning_curve.py`, `reports/curva_aprendizaje.png`),
probando con 14 personas fijas no vistas y promediando 3 repeticiones:

| Personas en entrenamiento | 2 | 5 | 10 | 20 | 30 | 40 | 56 |
|---|---|---|---|---|---|---|---|
| Accuracy | 0,39 | 0,53 | 0,60 | 0,62 | 0,62 | 0,62 | 0,63 |

- Con **2 personas** (lo que tendría un grupo que solo graba a sus integrantes) el modelo apenas llega al 39 %
  con gente nueva. Por eso fue importante usar un dataset público.
- La curva **se estanca en ~62 % desde 20 personas**. Agregar más personas del mismo tipo ya casi no ayuda.
  El límite viene de la variación entre personas, de señas hechas por voluntarios no expertos y de
  formas de mano que una sola cámara no logra distinguir.

**¿Funciona el modelo con nuestras manos? Personalización.** Para la demo lo que importa es que funcione con la
persona que hace las señas. Los videos propios se dividieron en el tiempo: la **primera mitad de cada video
entrena y la segunda mitad prueba**. Si se mezclaran frames al azar, frames casi idénticos quedarían en
entrenamiento y en prueba, y la precisión saldría inflada (eso pasa con el split aleatorio: 98 %).
Random Forest, sin augmentation general:

| Entrenamiento | Accuracy en la 2ª mitad de los videos propios |
|---|---|
| Solo LSC70 (70 personas, nunca vio a Julián) | 0,42 |
| Solo datos propios (1ª mitad) | 0,79 |
| LSC70 + propios, mismo peso | 0,71 |
| **LSC70 + propios reforzados ×9** (8 copias aumentadas de los propios) | **0,83** |

- **Hay un cambio de dominio grande.** El modelo entrenado solo con LSC70 baja de 66 % (personas de LSC70) a 42 %
  con Julián: otra cámara, otra orientación del celular, otra forma de hacer las señas.
- **Mezclar sin más empeora.** Los 10 000 ejemplos de LSC70 "ahogan" a los ~1 200 propios (71 % vs 79 %).
- **Reforzar los datos propios da el mejor resultado (83 %).** El modelo conserva la variedad de 70 personas
  y aprende la forma de señar del usuario. Es una forma simple de *fine-tuning* o personalización, y es el modelo
  usado en la demo (`train.py --public data/processed --own-boost 8`).
- Letras que siguen fallando con Julián (en una corrida con 84 %): H (16 %, se confunde con N), O (38 %, con E
  y Q), M (58 %, con W), X (60 %) y N (74 %). El resultado varía ±2 puntos según la augmentation aleatoria.

Tabla completa: `reports/experiments.md`.

**¿Y con una persona nueva? Más personas grabadas con celular.** Con las 3 personas de video se dejó fuera una
persona a la vez y se entrenó sin ella; la prueba son todos sus frames (`scripts/unseen_person.py`, Random Forest):

| Persona de prueba | Solo LSC70 | Solo las otras 2 personas de video | LSC70 + otras 2 reforzadas ×9 |
|---|---|---|---|
| julian | 0,40 | 0,76 | 0,77 |
| kathleen | 0,85 | 0,41 | 0,80 |
| other | 0,45 | 0,90 | 0,90 |
| **Promedio** | **0,57** | **0,69** | **0,83** |

- **Combinar las dos fuentes es lo más robusto: 83 % con personas que el modelo nunca vio**, frente a 57 % solo
  con LSC70. Cada fuente cubre lo que le falta a la otra: kathleen se parece a LSC70 (85 %), mientras que julian
  y other se parecen entre sí (90 % y 76 %) y no a LSC70.
- Con Julián fuera del entrenamiento se obtiene 77 %, casi lo mismo que personalizando con sus propios videos
  (83 %). Pocas personas grabadas en condiciones parecidas a la demo valen más que muchas en otras condiciones.
- Con 3 personas de video el resultado depende mucho de quién queda fuera; hacen falta más personas para una cifra
  estable.
- El modelo de demo se entrena con LSC70 + las 3 personas reforzadas ×9 (73 personas, 15 311 muestras base).

### 5.4 Demo en vivo

**[COMPLETAR]** Palabras deletreadas de prueba, cuántas salieron bien y la latencia aproximada (FPS).

## 6. Conclusiones

- Usar keypoints de un modelo preentrenado reduce el problema a clasificar vectores pequeños. Con 70 personas de
  LSC70 se logra **66 % de accuracy en personas nunca vistas** con 24 clases (azar: 4 %), y el Random Forest
  es el mejor modelo.
- Más datos de personas distintas ayuda hasta ~20 personas y luego se estanca. Las letras confundidas (puños
  con el pulgar oculto: M/N/S, E/C, H) marcan el límite de una sola cámara RGB.
- **La validación por persona es indispensable.** Con frames aleatorios de una misma persona se obtiene 98 %,
  pero el mismo modelo LSC70 solo logra 42 % con una persona nueva grabada con otra cámara.
- **La personalización funciona.** Agregar los datos de quien hará la demo, con más peso, sube la precisión
  para esa persona de 42 % a 83 %, conservando lo aprendido de las 70 personas de LSC70.
- **Unas pocas personas grabadas con celular también generalizan.** Con LSC70 + 2 personas de video, el modelo
  logra 83 % en promedio con una tercera persona que no vio, frente a 57 % solo con LSC70.

## 7. Trabajo futuro

- **Nivel 2:** secuencias de ~30 frames con LSTM/GRU o CNN 1D para las letras con movimiento y palabras.
- **Nivel 3:** MediaPipe Holistic (dos manos, cara y torso) para incluir los rasgos no manuales.
- Calibrar la cámara (tablero de ajedrez) para mejorar la estimación de t.
- Validar con personas sordas o intérpretes de LSC.

## Referencias

1. Universidad del Cauca. *Speak in Colombian Sign Language: A Dynamic LSC70 Database*. Mendeley Data, V2.
   DOI: 10.17632/9ssyn8tff5.2. Licencia CC BY 4.0. Artículo: *Data in Brief* 58 (2025) 111213.
2. Lugaresi, C. et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.
3. Zhang, F. et al. (2020). MediaPipe Hands: On-device Real-time Hand Tracking. arXiv:2006.10214.
4. INSOR. *Diccionario básico de la Lengua de Señas Colombiana*.
5. Congreso de Colombia. Ley 324 de 1996.
6. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825-2830.
