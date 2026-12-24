# DEPENDENCIES

Qué usa este repo y con qué licencia. Aquí la tabla importa **más** que en el repo de
detección, no menos: este es el sitio donde entran las cosas que no se pueden vender.

**Política.** Igual que en el repo de detección: permisivas (MIT, BSD, Apache-2.0, ISC,
PSF, MPL-2.0) entran sin más; AGPL y GPL enlazado, no. La diferencia es que aquí hay una
tercera categoría: **herramientas que se ejecutan pero no se distribuyen**, que sí se
admiten y van con su aviso.

## `core` — herramientas, siempre instalado

| Paquete | Licencia | Notas |
|---|---|---|
| numpy | BSD-3 | |
| pyyaml | MIT | Escribir la ficha del modelo |
| typer | MIT | CLI de las herramientas |
| onnx | Apache-2.0 | Leer y comprobar el `.onnx` exportado |
| onnxruntime | MIT | La mitad onnx de la verificación numérica |
| onnxsim | MIT AND (Apache-2.0 OR BSD-2-Clause) | Simplifica el grafo exportado (§42.1). No es cosmético: sin él, el `.onnx` de T-DEED lleva 978 MB de ceros y `onnxruntime` no puede ni abrirlo |

## `train` — opt-in, varios GB, quiere GPU

| Paquete | Licencia | Notas |
|---|---|---|
| torch, torchvision | BSD-3 | Solo aquí. En el repo de detección está prohibido y lo verifica `.importlinter` |
| onnxscript | MIT | Desde torch 2.6, `torch.onnx.export` lo importa siempre, use o no el exportador nuevo. Sin él, exportar muere con un `ModuleNotFoundError` |
| SoccerNet | MIT (el paquete) | El **paquete** es MIT; los **datos** que descarga, no: ver abajo |
| timm | Apache-2.0 | Backbones preentrenados. Cada checkpoint tiene su propia licencia, que hay que mirar una por una |
| opencv-python-headless | Apache-2.0 | |
| tensorboard | Apache-2.0 | |
| faster-coco-eval | Apache-2.0 | Lo importa DEIM para cargar y evaluar COCO (ML-15). Licencia leída en su repositorio: PyPI no la declara |
| scipy | BSD-3 | Lo importa DEIM (`linear_sum_assignment` del emparejado) |
| calflops | MIT | Lo importa DEIM al arrancar (`engine/misc`). Arrastra accelerate y huggingface-hub, Apache-2.0 los dos |
| transformers | Apache-2.0 | No lo importa DEIM, pero sí calflops **al importarse** (`flops_counter_hf`): sin él, `engine.misc` ni carga (ML-16). Arrastra tokenizers y regex, Apache-2.0 los dos |
| safetensors | Apache-2.0 | Llega con timm. `ftrain/players/centernet_train.py` lo importa para leer los pesos de ImageNet del tronco de CenterNet-MNv4 sin pasar por el hub |

## `apple` — opt-in, Linux y macOS (ML-05)

| Paquete | Licencia | Notas |
|---|---|---|
| coremltools | BSD-3 | Convierte a `.mlpackage`: en Linux convierte, y en el Mac además predice. No tiene ruedas para Windows, así que el marcador lo deja fuera ahí. Arrastra attrs y cattrs (MIT) y pyaml (WTFPL). Ninguno viaja dentro del `.mlpackage` |

## `ref` — opt-in, la referencia de football-ai (ML-03)

| Paquete | Licencia | Notas |
|---|---|---|
| football-ai | Propio | La referencia Python (`libs.vision`) del repo de detección, por git y fijada por sha en `[tool.uv.sources]`. Solo se usa a través de `ftrain/ref.py` |
| scipy | BSD-3 | La importa el postproceso de la referencia (`maximum_filter`, en los picos del heatmap) |
| opencv-python-headless | Apache-2.0 | La importan la homografía del campo y la franja de la referencia |

## `data` — opt-in, verificación de grabaciones (ML-07)

| Paquete | Licencia | Notas |
|---|---|---|
| av (PyAV) | BSD-3 | Abre los `.mov` del soporte. La rueda empaqueta un FFmpeg con partes GPL: aquí solo DECODIFICA y la herramienta es interna; no se distribuye con ningún artefacto |

## Receta y pesos de los jugadores — se clonan y se bajan, fijados (ML-15)

`uv run python tools/fetch_deim.py` los deja en `third_party/DEIM` y `models/pretrained/`,
que git ignora.

| Qué | Licencia | Notas |
|---|---|---|
| **DEIM v1** | Apache-2.0 | Commit `09d35d5`, con su LICENSE copiada en `licenses/DEIM-LICENSE-09d35d5.txt`. Desde el 2025-07-21 lleva delante el copyright de Intellindust, el mismo titular que relicenció DEIMv2 como no comercial. Por eso el fetch **se para si la LICENSE cambia en una sola línea**. Se clona, no se vendoriza |
| HGNetv2 | Apache-2.0 | El backbone de D-FINE-N. Va dentro de DEIM, que lo porta de PaddleDetection |
| Pesos `dfine_n_coco.pth` | Apache-2.0 | D-FINE-N entrenado en COCO, de las releases de D-FINE, con el sha256 fijado en el fetch. Las imágenes de COCO tienen términos mixtos: es el riesgo residual que acepta el ADR 0002. **Vetados** los `*_obj365` y `*_obj2coco`, porque Objects365 no admite uso comercial |

## Las fotos de players-v0 (ML-61, ADR 0039 del repo de detección)

El modelo que va en la app aprende solo de estas. `tools/cloudrun.sh datos` las baja y las guarda en
`datos/v1` del bucket; ninguna está en git.

| Qué | Licencia | Notas |
|---|---|---|
| Open Images: 30.000 fotos, 3.870 con un balón de fútbol | Las fotos, listadas como CC BY 2.0; las anotaciones, CC BY 4.0 | Solo entran las que declaran esa licencia. **Google avisa de que no comprueba la de cada foto.** CC BY pide citar: `ATRIBUCION.csv` guarda autor, título, página y licencia |
| COCO 2017, solo `person`, 10.704 fotos | Ids 4, 7 y 8: CC BY 2.0, sin restricciones conocidas y del gobierno de EE. UU. Las anotaciones, CC BY 4.0 | Fuera las no comerciales (1 a 3), las SA (5) y las ND (6). `fetch_coco_person.py --licencias 4,7,8` ni las baja |
| Tronco `mobilenetv4_conv_small.e2400_r224_in1k` | Apache-2.0, según su ficha | El de abajo. Aprendió de ImageNet-1k: el riesgo que ya acepta el ADR 0002 |

**Nada de `rfdetr-small`, SoccerNet ni T-DEED entra aquí,** ni sus etiquetas. Esto no es una opinión legal:
antes de vender conviene que un abogado mire las tres filas.

## Preentreno de CenterNet-MNv4, el plan B de jugadores (ADR 0020, para REF-33)

Se bajan, no se vendorizan: `tools/fetch_coco_person.py` deja COCO en `datasets/coco2017/` y
`tools/train_centernet.py` los pesos en `models/pretrained/`, los dos ignorados por git.

| Qué | Licencia | Notas |
|---|---|---|
| Pesos `mobilenetv4_conv_small.e2400_r224_in1k` (timm) | Apache-2.0 | Lo dice su ficha en Hugging Face, en el commit fijado `331fb80`; sha256 fijado en `train_centernet.py`. Son el tronco de CenterNet-MNv4. ImageNet-1k es el riesgo residual que acepta el ADR 0002 |
| COCO 2017, solo `person` | Anotaciones CC BY 4.0; cada imagen, su licencia Flickr | 64.115 imágenes con personas, y el 69 % son NC (ids 1-3). El preentreno COCO es el riesgo residual que acepta el ADR 0002, el mismo de `dfine_n_coco.pth`. El índice guarda la licencia de cada imagen: `--licencias 4,5,6,7,8` entrena solo con las 19.746 comerciales si el propietario lo pide. Lo pidió para players-v0, y sin las SA ni las ND (ML-61): ver arriba |

## Referencias de diseño de N3 y N4 — se leen, no se vendorizan (ADR 0004)

| Qué | Licencia | Notas |
|---|---|---|
| E2E-Spot (`jhong93/spot` y su paper) | BSD-3 | Diseño del spotter de N3 y N4: etiqueta dilatada, decodificación por máximo local. Se reimplementa en `ftrain/events/`; ni se clona ni se copia. Si se copiara una función, iría con su aviso BSD-3. Nunca una línea de T-DEED (guardia de ML-02) |
| MobileNetV4-Conv-S (checkpoint de timm) | La de cada checkpoint | El backbone de N4. Se comprueba que el checkpoint elegido sea Apache-2.0 antes de usarlo (ML-52) |
| DINOv2-S | Apache-2.0 | Solo el maestro de la destilación de N4 (ML-52); no va en ningún artefacto |
| SkillCorner opendata | Repositorio MIT; los datos, sin licencia aparte | Preentreno de N3 (ML-48). No se vende un N3 preentrenado con ellos hasta aclararla (ADR 0021, punto abierto) |

## Herramientas externas — se ejecutan, no se distribuyen

| Herramienta | Licencia | Para qué |
|---|---|---|
| **T-DEED** | **GPL-3.0** | Action spotting. Se clona en `third_party/`, que está en `.gitignore`: **no se vendoriza ni se redistribuye** |
| FFmpeg (CLI) | GPL (con x264) | Extraer frames y recortar clips. Proceso aparte |

## Las dos cosas que hay que resolver antes de vender

### 1. T-DEED es GPL-3.0

Ejecutar un programa GPL es libre y no contagia nada: entrenar y medir con T-DEED no tiene
ningún problema, igual que el repo de detección usa OBS (GPLv2) y FFmpeg sin que eso afecte
a su código.

Lo que **no está resuelto** es si un `.onnx` exportado desde la definición de modelo de
T-DEED es obra derivada de ese código. Los pesos en sí difícilmente lo son —salen de los
datos—, pero el grafo exportado se genera a partir de las clases del modelo. Es territorio
discutido, y este proyecto se quiere vender.

**Cómo se trabaja mientras tanto**: T-DEED sirve para medir la línea base y para saber si
el problema es abordable. Si la respuesta es que sí, el camino limpio es una arquitectura
de licencia permisiva —X3D de PyTorchVideo (Apache-2.0), VideoMAE de Hugging Face
(Apache-2.0 o CC-BY-NC según el checkpoint: **hay que mirarlo**)— entrenada con datos
propios. No es un rodeo: es lo mismo que ya dice el roadmap del blueprint sobre usar datos
propios por la restricción de licencia.

### 2. SoccerNet exige un NDA y sus datos no son para vender

Los vídeos se descargan tras firmar un formulario NDA, que da una contraseña por correo.
Las anotaciones se bajan con el paquete `SoccerNet`. Los términos están en el propio NDA y
son de investigación: **nada de lo que salga de ahí entra en el producto**, ni los datos ni
un modelo entrenado sobre ellos.

Sirven para una cosa concreta y valiosa: saber cuánto recall se puede esperar antes de
gastar un céntimo en etiquetar partidos propios.

La contraseña va por variable de entorno (`SOCCERNET_PASSWORD`), nunca en un fichero.
