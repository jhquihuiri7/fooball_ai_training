"""Constantes del entrenamiento con la arquitectura B (ADR 0002).

Cada una lleva sus unidades y de dónde sale. Las que existen también en el repo de
detección tienen que valer lo mismo en los dos: una diferencia no da error, solo mueve las
detecciones.
"""

from __future__ import annotations

import math
from typing import Final

DISTANCE_BANDS_M: Final = (0.0, 20.0, 40.0, 60.0, 80.0, math.inf)
"""Bordes de las bandas de distancia a la cámara, en metros: 0-20, 20-40, 40-60, 60-80 y
más de 80. Todo se evalúa por banda (el recall, la puerta fp16, las cuotas del muestreo),
porque un jugador a 80 m ocupa pocos píxeles y la media del campo entero lo esconde."""

SPARSE_SAMPLE_INTERVAL_S: Final = 2.0
"""Segundos entre dos frames de la extracción dispersa. Dos frames más cercanos son casi la
misma imagen para el detector de jugadores; la extracción densa, a 30 fps, es para las
pistas del balón."""

PLAYER_CLASSES: Final = ("goalkeeper", "player", "referee")
"""Clases del detector de jugadores, en el orden del export: el índice es la columna de
`logits` (ADR 0020 §1 del repo de detección). Cambiar el orden no da error, cambia qué es
cada caja."""

MASTER_CLASSES: Final = ("ball", "distractor_ball", "goalkeeper", "player", "referee")
"""Clases de las semillas y del maestro de autoanotación (RF-DETR-M, ML-29), en su orden.
`distractor_ball` es un balón que no es el del partido (en la grada, en el calentamiento, uno
de repuesto): se anota aparte para que el modelo aprenda a distinguirlo (BLUEPRINT §40.4)."""

PLAYER_INPUT_W: Final = 1920
"""Ancho de la entrada del detector de jugadores, en píxeles: los 3840 de una cámara 4K por
`BAND_SCALE`."""

PLAYER_INPUT_H: Final = 576
"""Alto de la entrada del detector de jugadores, en píxeles. Una franja jugable de hasta
1152 filas nativas entra entera por `BAND_SCALE`; una más alta entra en mosaico por
distancia (ADR 0020 §1)."""

BAND_SCALE: Final = 0.5
"""Escala de la franja jugable al entrar al detector de jugadores, adimensional. Es la misma
en x y en y, para no deformar al jugador."""

BALL_ROI_SIDES_PX: Final = (256,)
"""Lados de las ROIs nativas del balón, en píxeles. La de 320 solo entra si la aprueba
SPK-52 (ADR 0020 §2)."""

BALL_TEMPORAL_FRAMES: Final = 3
"""Frames en gris apilados a la entrada del modelo del balón: t-2, t-1 y t, consecutivos a
30 fps. El movimiento es lo que separa un balón de 3-5 px de una cabeza o de una línea."""

BALL_HEATMAP_STRIDE: Final = 2
"""Píxeles de entrada por celda del heatmap del balón. Tiene que valer lo mismo que
`BALL_HEATMAP_STRIDE` en `libs/vision/constants.py` del repo de detección, que decodifica
los picos: si no, las posiciones salen escaladas."""

PIXEL_SCALE: Final = 1.0 / 255.0
"""Escala del píxel dentro del modelo: la entrada llega en 0-255, tal como la deja Metal, y
el propio grafo la lleva a 0-1 (ADR 0020 §3). Adimensional."""

ANE_CHANNEL_QUANTUM: Final = 16
"""Los canales internos de un modelo para el ANE son múltiplos de este número (ML-14):
así la capa no paga relleno. Se exceptúan la entrada y las cabezas."""

BALL_GAUSS_D_PX: Final = 2.5
"""Tamaño del gaussiano del objetivo del heatmap del balón, en píxeles de entrada. El plan
no dice si es la sigma o el diámetro: lo fija ML-38 al construir el objetivo."""

FP16_MAX_RECALL_DROP_PP: Final = 2.0
"""Caída máxima del recall de fp32 a fp16, en puntos porcentuales, en cada banda de
distancia. Es la puerta del export a Core ML (ADR 0002): en el ANE ninguna capa puede
quedarse en fp32, así que si no pasa, el export falla."""

CENTER_SHIFT_MAX_PX: Final = 1.0
"""Desplazamiento máximo de fp32 a fp16, en píxeles de entrada y en mediana: el del centro
de la caja en los jugadores y el del pico en el balón."""

ONNX_VERIFY_TOL: Final = 1e-3
"""Diferencia absoluta máxima entre las salidas de torch y de onnxruntime sobre la misma
entrada (CLAUDE.md §1). Con T-DEED, T6 midió 9,54e-06."""


# --------------------------------------------------------------------------- #
# Verificación de grabaciones (ML-07)
# --------------------------------------------------------------------------- #

RECORDING_WIDTH: Final = 3840
"""Píxeles. Ancho que graba el soporte: 4K, la verdad del partido (ADR 0012)."""

RECORDING_HEIGHT: Final = 2160
"""Píxeles. Alto de la grabación del soporte."""

RECORDING_FPS: Final = 30.0
"""Hz. Cadencia de la grabación."""

RECORDING_FPS_TOL_HZ: Final = 0.1
"""Hz de margen sobre la cadencia declarada: 30±0,1. Más desvío es un modo de
cámara mal puesto, no jitter."""

RECORDING_MIN_BITRATE_BPS: Final = 40_000_000
"""Bits por segundo mínimos. La app graba HEVC a 45 Mbit/s; por debajo de 40 algo
recomprimió el fichero por el camino y ya no sirve de dataset."""

RECORDING_SAMPLE_INTERVAL_S: Final = 1.0
"""Segundos entre fotogramas muestreados al leer el código de tiempo: uno por
segundo basta para legibilidad y monotonía sin decodificar el partido entero."""

RECORDING_MIN_TIMECODE_READABLE: Final = 0.99
"""Fracción mínima de la muestra con rigMs legible. Un código ilegible es un
fotograma que el emparejado no puede usar."""

RECORDING_MIN_RIG_OVERLAP: Final = 0.95
"""Fracción mínima del partido en la que los rigMs de las dos cámaras se solapan:
por debajo, una de las dos arrancó tarde o murió pronto."""

# --------------------------------------------------------------------------- #
# Trayectorias del balón para etiquetar (ML-36)
# --------------------------------------------------------------------------- #

BALL_GATE_PX_PER_FRAME: Final = 70.0
"""Píxeles nativos 4K por fotograma a 30 fps: la puerta de asociación. Lo más que se aleja
una detección de la predicción de su pista. Sale de los 58,5 px que recorre en un fotograma
un balón a 25 m/s visto a 20 m, con un 20 % de margen. No crece con los huecos: la
predicción de velocidad constante ya sigue al balón, y una puerta que crece deja entrar
fantasmas (con 2 por fotograma, 14 pistas en vez de 1)."""

BALL_OUTLIER_PX: Final = 12.0
"""Píxeles nativos. Una detección que queda más lejos que esto de lo que extrapolan
las de antes Y de lo que extrapolan las de después no es el balón: se quita y su
fotograma pasa a hueco. Un bote cae cerca de las dos extrapolaciones; un fantasma, no."""

BALL_TRACK_MAX_COAST_FRAMES: Final = 15
"""Fotogramas (0,5 s a 30 fps) que una pista sigue viva sin detecciones. Más es un corte:
lo que aparezca después empieza otra pista."""

BALL_INTERP_MAX_GAP_FRAMES: Final = 8
"""Fotogramas. Los huecos de hasta este largo se rellenan con la cuadrática; los más largos
quedan sin rellenar y marcan la pista con `long_gap` para que la mire una persona."""

BALL_INTERP_CONTEXT_POINTS: Final = 3
"""Detecciones a cada lado de un hueco con las que se ajusta la cuadrática. Tres y tres
sobran para una parábola y no arrastran el ajuste a un rebote lejano."""

BALL_RIVAL_RADIUS_PX: Final = 120.0
"""Píxeles nativos. Dos pistas que en el mismo fotograma pasan a menos de esto (dos
desplazamientos de un balón rápido) son ambiguas: cuál es el balón lo decide una persona."""

BALL_LOW_MEAN_SCORE: Final = 0.35
"""Confianza media de las detecciones de una pista por debajo de la cual se marca
`low_confidence`. Adimensional, 0-1."""

BALL_TRACK_MIN_DETECTIONS: Final = 5
"""Detecciones mínimas para que una pista salga. Las más cortas son fantasmas: un balón real
se ve al menos un sexto de segundo seguido."""

BALL_KF_ACCEL_STD_PX: Final = 8.0
"""Ruido de proceso del Kalman de velocidad constante: desviación de la aceleración, en
píxeles por fotograma al cuadrado (la gravedad vista de lejos, los efectos y los botes)."""

BALL_KF_MEAS_STD_PX: Final = 2.0
"""Ruido de medida del Kalman: desviación del centro detectado, en píxeles nativos."""

BALL_REFINE_CONTEXT_POINTS: Final = 12
"""Detecciones vecinas (las más cercanas en el tiempo) con las que el repaso offline
ajusta la cuadrática robusta de cada fotograma: unos seis fotogramas a cada lado."""

BALL_REFINE_PASSES: Final = 3
"""Vueltas máximas del repaso offline de una pista; para antes si una vuelta no cambia
nada."""

LABEL_TILE_MIN_VISIBLE: Final = 0.5
"""Fracción del área de una caja que tiene que verse en una tesela para entrar en el COCO
de RF-DETR (ML-22). Menos es una caja cortada que enseña al maestro a detectar medio
jugador; el solape de las teselas (ML-24) garantiza que la entera está en otra."""

# --------------------------------------------------------------------------- #
# Evaluación por bandas (ML-26)
# --------------------------------------------------------------------------- #

EVAL_IOU_MATCH: Final = 0.5
"""IoU mínimo para que una predicción empareje con una caja de verdad (AP50)."""

EVAL_SMALL_BOX_PX: Final = 8.0
"""Píxeles de ancho por debajo de los cuales una caja de verdad se empareja por
distancia de centros y no por IoU: a 8 px, un píxel de error ya hunde el IoU por
debajo de 0,5 aunque la detección sea buena (el balón lejano)."""

EVAL_SMALL_CENTER_PX: Final = 4.0
"""Distancia máxima entre centros, en píxeles, para emparejar una caja pequeña: medio
ancho de la mayor de ellas."""

EVAL_SCORE_THRESHOLD: Final = 0.5
"""Confianza a partir de la cual una predicción cuenta para el recall y la precisión.
El AP50 barre todas."""

EVAL_BOOTSTRAP_ROUNDS: Final = 1000
"""Remuestreos por partido para los intervalos de confianza."""

EVAL_CONFIDENCE: Final = 0.95
"""Nivel de los intervalos por bootstrap: percentiles 2,5 y 97,5."""

EVAL_BOOTSTRAP_SEED: Final = 2026
"""Semilla del bootstrap: el informe tiene que ser reproducible."""

# --------------------------------------------------------------------------- #
# Las puertas del export de jugadores (ML-35, ADR 0020)
# --------------------------------------------------------------------------- #

GATE_SCORE: Final = 0.25
"""Confianza desde la que la app usa una detección: el `PLAYER_CONF_THRESHOLD` de football-ai."""

GATE_BANDS_PX: Final = (32.0, 64.0, 128.0)
"""Píxeles de alto, en la entrada del modelo, que separan las bandas. Hacen de distancia mientras
no haya partidos propios anotados: a 1x, una persona mide 32 px a unos 75 m, 64 a 37 y 128 a 19."""

GATE_FAR_PX: Final = 64.0
"""Píxeles de alto por debajo de los que una persona cuenta como lejana en el informe."""

GATE_SCORES: Final = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
"""Confianzas a las que el informe dice cuánto acierta, para poder elegir la de la app."""

GATE_RECALL_DROP: Final = 0.02
"""Lo más que puede bajar el recall de una banda al pasar de fp32 a fp16."""

GATE_CENTER_SHIFT_PX: Final = 1.0
"""Píxeles que se puede mover el centro de una caja, en mediana, al pasar de fp32 a fp16."""

GATE_MIN_BOXES: Final = 50
"""Cajas anotadas con las que una banda cuenta para la puerta: con menos, una sola detección ya
son más de los 2 puntos."""

# --------------------------------------------------------------------------- #
# Eventos aprendidos N3 (ML-48, ADR 0004)
# --------------------------------------------------------------------------- #

PITCH_LENGTH_M: Final = 105.0
"""Metros. El campo de referencia al que se normalizan las posiciones (el mismo valor por
defecto que `PITCH_LENGTH_M` de la referencia). Origen en el centro, x a lo largo e y a lo
ancho, como `PitchModel`."""

PITCH_WIDTH_M: Final = 68.0
"""Metros. El ancho del campo de referencia."""

EVENTS_HZ: Final = 7.5
"""Hz. La cadencia de la serie de N0 que ven N3 y N4 (ADR 0021 §1)."""

SKILLCORNER_HZ: Final = 10.0
"""Hz. La cadencia del tracking de SkillCorner."""

N3_GRID_W: Final = 16
"""Celdas de la rejilla de N3 a lo largo del campo (6,6 m cada una)."""

N3_GRID_H: Final = 10
"""Celdas de la rejilla de N3 a lo ancho del campo (6,8 m cada una)."""

N3_CHANNELS: Final = ("players", "vx", "vy", "goalkeeper", "referee", "ball", "whistle")
"""Canales de la rejilla de N3, en su orden: jugadores por celda, su velocidad media en
m/s (x e y), porteros, árbitros, el balón (1 en su celda) y el silbato de N2 (1 en toda la
rejilla mientras suena). En SkillCorner no hay árbitros ni audio: esos canales van a 0."""

N3_CLASSES: Final = ("corner", "throw_in", "goal_kick", "kickoff", "free_kick", "goal")
"""Clases de N3 en el orden de la salida; el índice 0 de la salida es «nada» y la clase k
va en k + 1 (ADR 0004 §1)."""

EVENT_LABEL_DILATION_STEPS: Final = 1
"""Pasos a cada lado del instante de un evento que llevan su etiqueta (±133 ms a 7,5 Hz),
como E2E-Spot (ADR 0004 §1)."""

EVENT_DEDUP_S: Final = 2.0
"""Segundos. Dos etiquetas de la misma clase más juntas que esto son el mismo evento (las
filas de SkillCorner repiten la reanudación en varias posesiones)."""

N3_WIDTH: Final = 48
"""Canales internos de la TCN de N3: múltiplo de 16 (ANE_CHANNEL_QUANTUM) y lo justo para
quedar por debajo de los 100.000 parámetros del ADR 0021 §1."""

N3_TEMPORAL_KERNEL: Final = 3
"""Ancho del kernel temporal de cada bloque de la TCN."""

N3_DILATIONS: Final = (1, 2, 4, 8, 16, 32)
"""Dilataciones de los bloques temporales: campo receptivo de 1 + 2·63 = 127 pasos, unos
17 s a 7,5 Hz (el contexto de 16 s del ADR 0004)."""

N3_MAX_PARAMS: Final = 100_000
"""Tope de parámetros de N3 (ADR 0021 §1): corre en CPU en el VPS junto a N1."""

N3_TOLERANCE_S: Final = 2.0
"""Segundos. Tolerancia de un acierto de N3 contra la etiqueta (ADR 0004 §4), y la ventana
de supresión de la decodificación por clase."""

N3_DROPOUT: Final = 0.2
"""Fracción de canales que apaga el dropout de cada bloque temporal de N3 al entrenar."""

# --------------------------------------------------------------------------- #
# N4: el spotter de píxeles por cámara (ML-51, ADR 0004 §2)
# --------------------------------------------------------------------------- #

N4_CLASSES: Final = ("shot", "goal")
"""Clases de N4 en el orden de la salida, detrás de la columna 0 (fondo)."""

N4_INPUT_W: Final = 448
"""Píxeles. Ancho del recorte del área de juego que ve N4 (ADR 0021 §1)."""

N4_INPUT_H: Final = 256
"""Píxeles. Alto del recorte de N4."""

N4_BACKBONE: Final = "mobilenetv4_conv_small"
"""El backbone de timm (Apache-2.0); los pesos llegan destilados de DINOv2-S (ML-52)."""

N4_TSM_STAGES: Final = (1, 2, 3)
"""Etapas del backbone en cuya entrada se desplaza en el tiempo una parte de los canales."""

N4_TSM_FRACTION: Final = 8
"""Se desplaza 1/8 de los canales: lo que propone TSM y la tarjeta de ML-51."""

N4_HIDDEN: Final = 64
"""Canales del estado de la GRU de N4: múltiplo de 16 (ANE_CHANNEL_QUANTUM)."""

N4_STATE_ROW: Final = 32
"""Elementos fp16 por fila de cada tensor de estado del modo paso en Core ML (SPK-53).
Con el estado en su forma nativa (filas de 112, 56 o 28 del mapa) Core ML no construye el
plan del ANE para el modelo con MLState (error -14, medido en un M4 con macOS 26.3); con
filas de 32 sí. El estado viaja empaquetado en (1, C, n/32, 32) y se desempaqueta dentro
del grafo con un reshape, igual en las dos variantes para que solo cambie el mecanismo."""

N4_STEP_COREML_ATOL: Final = {"logits": 2e-2, "h": 5e-2}
"""Tolerancia absoluta del modo paso de N4 en Core ML fp16 contra torch fp32, por salida
y por paso: los logits y el estado h de la GRU (en [-1, 1]). Medido en el Mac M4 con los
100 pasos (SPK-53): en el ANE, 1,6e-3 y 1,4e-2; en la CPU fp16, 6,8e-3 y 4,8e-2. Una
fuga de estado mueve los logits 0,1-0,3 y h hasta 0,99 en casi todos los pasos, así que
estas tolerancias la ven de sobra."""

N4_GOLDEN_STEPS: Final = 100
"""Pasos de la secuencia dorada del modo paso (la tarjeta de SPK-53)."""

# --------------------------------------------------------------------------- #
# CenterNet-MNv4 de jugadores: objetivo, pérdida y decodificación (plan B, ADR 0020)
# --------------------------------------------------------------------------- #

CENTERNET_STRIDE: Final = 4
"""Píxeles de entrada por celda del heatmap de CenterNet-MNv4: el cuello acaba en el paso 4
de MobileNetV4 (`plan_b.CENTERNET_STAGES`). A 1920x576 son 480x144 celdas."""

CENTERNET_GAUSS_ALPHA: Final = 0.54
"""Ancho del gaussiano del objetivo, adimensional: sigma = alpha * lado / 6 en cada eje, en
celdas (el de TTFNet). Elíptico, porque una persona es tres veces más alta que ancha y un
radio redondo se lo marcaría todo por su lado corto."""

CENTERNET_MIN_SIGMA_CELLS: Final = 0.1
"""Sigma mínima del gaussiano, en celdas: evita dividir por cero con cajas de 1-2 px. Por
debajo de 0,3 celdas el gaussiano ya solo marca su celda central."""

CENTERNET_MIN_BOX_PX: Final = 2.0
"""Lado mínimo, en píxeles de entrada, de una caja que entra al objetivo tras escalar y
recortar. Más pequeña no se ve: si se marcara, el modelo aprendería ruido."""

CENTERNET_MIN_VISIBLE: Final = 0.5
"""Fracción del área de la caja que tiene que quedar dentro del lienzo tras recortar para
que cuente; si queda menos, se ignora (ni positivo ni negativo). Es el criterio de las
teselas (`LABEL_TILE_MIN_VISIBLE`)."""

CENTERNET_FOCAL_ALPHA: Final = 2.0
"""Exponente de la pérdida focal sobre la probabilidad (CenterNet, Zhou 2019)."""

CENTERNET_FOCAL_BETA: Final = 4.0
"""Exponente que rebaja la penalización de los negativos cerca de un centro (CenterNet)."""

CENTERNET_PROB_EPS: Final = 1e-4
"""Recorte de la probabilidad del heatmap a [eps, 1-eps] en la pérdida: sin él, log(0)."""

CENTERNET_SIZE_WEIGHT: Final = 0.1
"""Peso de la pérdida L1 del tamaño (en celdas) frente a la focal: el de CenterNet."""

CENTERNET_OFFSET_WEIGHT: Final = 1.0
"""Peso de la pérdida L1 del desplazamiento dentro de la celda: el de CenterNet."""

CENTERNET_PRIOR: Final = 0.1
"""Probabilidad inicial del heatmap: el sesgo de su última conv arranca en log(p/(1-p)).
Con sesgo 0 la focal empieza con miles de negativos al 50 % y diverge."""

CENTERNET_TOPK: Final = 100
"""Picos que devuelve la decodificación por imagen. Una franja tiene 22 jugadores, 3
árbitros y algún suplente: 100 sobra, y es el máximo del protocolo COCO."""

CENTERNET_PEAK_KERNEL: Final = 3
"""Lado, en celdas, del máximo local que hace de supresión: un pico es una celda que vale
lo mismo que el máximo de su vecindad de 3x3 (CenterNet, sin NMS)."""

LETTERBOX_FILL: Final = 114
"""Gris del relleno (0-255) del letterbox y del lienzo del mosaico: el de DEIM/YOLO, el
mismo de `tools/dfine_dap.py` (ML-16)."""

# --------------------------------------------------------------------------- #
# players-v0: pseudoetiquetas de rfdetr-small (ML-60, ADR 0037 del repo de detección)
# --------------------------------------------------------------------------- #

RFDETR_SMALL_SHA256: Final = "2433b187794122bd26087d41e475a1f0a984a9a54ef0049919e96a196d159a2c"
"""sha256 de `rfdetr-small.onnx`, el de su ficha en `models/registry.yaml` del repo de
detección. Ata a ESE fichero los valores de abajo: con otro, `tools/pseudolabel.py` se niega."""

RFDETR_SMALL_CLASSES: Final = ("ball", "goalkeeper", "player", "referee", "unused")
"""Las columnas de sus logits, en el orden MEDIDO de su ficha: Roboflow exporta en orden
alfabético y la quinta no se activa nunca."""

RFDETR_SMALL_INPUT_PX: Final = 512
"""Lado de su entrada (1x3x512x512), en píxeles: es el lado de la tesela."""

RFDETR_SMALL_MEAN: Final = (0.485, 0.456, 0.406)
"""Media de ImageNet por canal RGB, sobre la imagen escalada a 0-1 (su ficha)."""

RFDETR_SMALL_STD: Final = (0.229, 0.224, 0.225)
"""Desviación de ImageNet por canal RGB, sobre la imagen escalada a 0-1 (su ficha)."""

PSEUDO_MIN_SCORE: Final = 0.25
"""Confianza mínima de una pseudoetiqueta, 0-1: por debajo no se guarda. Es la de
`PlayerDetector` en el repo de detección (`PLAYER_CONF_THRESHOLD`)."""

PSEUDO_ACCEPT_SCORE: Final = 0.5
"""Confianza, 0-1, desde la que una pseudoetiqueta es un objetivo. Entre `PSEUDO_MIN_SCORE` y
esta va a la zona ignorada: ni se aprende como jugador ni se castiga como fondo (ADR 0037 §2).
Es `EVAL_SCORE_THRESHOLD`. Las dos son de partida: se recalibran con el primer test a mano."""

PSEUDO_SCALES: Final = (1.0, 0.5, 0.25)
"""Escalas, adimensionales, a las que se tesela cada frame. rfdetr-small aprendió jugadores
de 45-109 px de alto; en el 4K nativo uno cercano pasa de 300 px y en una tesela de 512 no se
parece a nada de lo que vio. A 1 se ven los lejanos y a 0,5 y 0,25 los cercanos. Cuesta
1 + 1/4 + 1/16 de la pasada nativa."""

PSEUDO_CONFIDENCE_DECIMALS: Final = 4
"""Decimales de la confianza que se guarda con cada pseudoetiqueta: más es ruido en el JSON."""

PSEUDO_EDGE_PX: Final = 2.0
"""Distancia, en píxeles de la tesela, a un borde INTERIOR de la tesela por debajo de la cual
una caja está cortada y se descarta: el solape (`TILE_OVERLAP_PX`) o una escala menor la ven
entera. Los bordes que son borde del frame no cuentan."""
