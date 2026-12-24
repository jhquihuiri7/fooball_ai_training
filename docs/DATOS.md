# Los datos de la campaña: GCS (ML-04, ML-59, ADR 0002 §3)

Todo lo que pesa vive en un bucket de GCS. El nombre llega por `FAI_GCS_BUCKET` y las
credenciales por `GOOGLE_APPLICATION_CREDENTIALS`; ninguno de los dos se escribe en un
log, un fichero del repo ni un commit. En un trabajo de Vertex AI no hay clave: manda la
cuenta de servicio del trabajo. La envoltura es `ftrain/storage.py` (con `dry_run` para
ensayar sin gastar), y el arranque de un trabajo o de un pod, `tools/runpod_bootstrap.sh`.

## El árbol del bucket

```
gs://$FAI_GCS_BUCKET/
  raw/<partido>/<lado>/        # las grabaciones 4K tal cual salen del iPhone
  nv12/<partido>/<lado>/       # los volcados crudos de IOS-15, para ML-18
  frames/<version>/            # fotogramas extraídos (ML-07), una versión por corte
  labels/<version>/            # anotaciones exportadas de CVAT (ML-08)
  datasets/<nombre>/<version>/ # datasets armados: lo que baja un trabajo para entrenar
  models/<nombre>/<version>/   # los cuatro artefactos de cada export (ADR 0002)
  golden/<nombre>/<version>/   # bundles dorados de paridad
  runs/<fecha>-<nombre>/       # salidas de entrenamientos: logs, curvas, checkpoints
    codigo/                    #   los dos `git bundle` con los que corrió (ML-59)
```

`<partido>` es el `match_id` del manifiesto de grabación (ML-06): `m_20260703_2030_a1b2`.

## La política: versiones inmutables, sha256 por fichero

- **Una versión no se toca jamás.** Corregir es publicar `<version+1>`; quien entrene
  contra `datasets/jugadores/v3` tiene que poder reproducirlo dentro de un año.
- **Cada fichero sube con su sidecar `<fichero>.sha256`.** Es lo que hace idempotente
  la subida (mismo sha → no se resube) y lo que permite verificar una bajada sin
  volver a bajar: `ftrain.storage.Storage.upload/remote_sha` lo gestionan solos.
- **Nada de URLs firmadas en documentos**: el acceso es por cuenta de servicio, y la
  clave solo existe en la variable de entorno de quien la usa.

## Entrenar en Cloud Run (ML-61, la vía de players-v0)

Desde [Cloud Shell](https://shell.cloud.google.com/?project=zero101), con este repo clonado y el commit hecho.
Sin Vertex AI, sin cuota que pedir y sin claves: el trabajo usa una cuenta que solo abre su bucket.

```bash
export FAI_PROYECTO=zero101
bash tools/cloudrun.sh datos v1                  # una vez por versión: baja las fotos, sin GPU
bash tools/cloudrun.sh medir v1                  # aparta las de medir en datos/v1/medir.tar
bash tools/cloudrun.sh entrenar players-v0 v1 3  # tres tandas de una hora como mucho
bash tools/cloudrun.sh gasto
```

- **Se entrena por tandas** porque Cloud Run corta a la hora cualquier tarea con GPU. Cada una deja
  `last.pt` en el bucket y la siguiente sigue desde ahí.
- **El tope de gasto** (`FAI_TOPE_USD`, 5 por defecto) se mira antes de lanzar, sumando por lo alto todo lo
  gastado. Si lo nuevo puede pasarlo, no lanza nada.
- `preparar` y `github` se hacen una sola vez, y ya están hechos en `zero101`.

El bucket, `gs://zero101-entrenamiento`, es aparte del de la campaña:

```
datos/<version>/    # fotos.tar.*, SHA256SUMS y medir.tar. Una versión no se pisa
salida/<nombre>/    # best.pt, last.pt, metrics.jsonl y ORIGEN.txt (commit y datos)
codigo/<commit>.tar.gz
```

## Un trabajo de Vertex AI (ML-59, la vía para los datos de la campaña)

Un solo comando, desde tu máquina y en la raíz de este repo (en Windows, desde Git Bash):

```bash
gcloud auth login                                    # una vez
export FAI_GCS_BUCKET=<bucket>
export FAI_VERTEX_REGION=<la región del bucket>      # p. ej. us-central1
export FAI_VERTEX_SA=<cuenta>@<proyecto>.iam.gserviceaccount.com
bash tools/vertex.sh [--gpu l4|a100] <nombre> [datasets/<nombre>/<version>] -- '<orden>'
```

`tools/vertex.sh` sube los dos repos como `git bundle`, igual que el pod, a
`runs/<fecha>-<nombre>/codigo/`, y crea un trabajo personalizado con una GPU: L4
(`g2-standard-8`) por defecto, o A100 de 40 GB (`a2-highgpu-1g`) si no cabe. El trabajo corre
`tools/runpod_bootstrap.sh`, que baja los bundles, monta el entorno y el dataset, y después
la orden. La orden va entre comillas simples porque se expande en el trabajo: ahí existen
`$FAI_RUN_DIR` y `$FAI_DATASET_DIR`. Al terminar, salga bien o mal, `FAI_RUN_DIR` sube a
`runs/<fecha>-<nombre>/` con el log de la orden. El trabajo se apaga solo, y como mucho a las
`FAI_VERTEX_HORAS` (24 por defecto).

Lo que hay que preparar una vez, en el proyecto de GCP:
- **La cuota.** En la consola, IAM y administración → Cuotas, se buscan las de entrenamiento
  personalizado de Vertex AI para la GPU (se llaman como «Custom model training Nvidia L4 GPUs
  per region», y su par de A100) y se pide al menos 1 en la región del bucket. Es aparte de la de Compute Engine
  y de partida suele ser 0: hasta que llegue, se entrena en RunPod.
- **La cuenta de servicio del trabajo** (`FAI_VERTEX_SA`), con `roles/storage.objectAdmin`
  solo sobre el bucket. No tiene clave: el trabajo la usa por dentro, y el arranque se lo dice
  a `ftrain.storage` con `FAI_GCS_AMBIENT_CREDENTIALS=1`.
- **Quien lanza**, con `roles/aiplatform.user` en el proyecto y `roles/iam.serviceAccountUser`
  sobre esa cuenta, y permiso de escritura en `runs/` del bucket.

Si el bucket está en otra región que el trabajo, `vertex.sh` avisa: cada dataset pagaría la
salida entre regiones.

## El arranque de un pod (RunPod, la alternativa)

Un solo comando, desde tu máquina y en la raíz de este repo (en Windows, desde Git Bash):

```bash
export RUNPOD_API_KEY=...                       # runpod.io -> Settings -> API Keys
export FAI_GCS_BUCKET=<bucket>
export GOOGLE_APPLICATION_CREDENTIALS=<ruta del json de la cuenta de servicio>
bash tools/runpod.sh datasets/jugadores/v1      # PRUEBA=1 delante: lo borra al acabar
```

`tools/runpod.sh` pide el pod a la API de RunPod, espera al ssh y sube los dos repos como
`git bundle` desde las copias locales: este al último commit de la rama en la que estés, y
football-ai (`FAI_REF_REPO`, por defecto `../football-ai`) al commit que fija
`pyproject.toml`. football-ai es privado, así que el pod no lo baja de GitHub y no hace falta
ningún token. Después mete por la tubería de ssh la clave y `tools/runpod_bootstrap.sh`:
la clave no pasa por argv ni se guarda en RunPod.

Dentro del pod, el arranque deja este repo AL COMMIT pedido, y uv toma football-ai del
bundle, que git sirve en lugar de GitHub con una regla `insteadOf`. Hace
`uv sync --group train --group ref` e instala `gcloud` si la imagen no lo trae. Autentica
escribiendo la clave a un fichero 600 dentro del pod, sin pasarla jamás por argv ni
enseñarla, y comprueba que llega al bucket. Por último baja la versión del dataset a
`/workspace/datasets/`, con caché en el volumen de red (`/workspace/cache/`): una versión es
inmutable, así que lo cacheado no caduca y el segundo pod del día arranca en segundos.

En un pod que ya tengas, el arranque se puede lanzar a mano; su cabecera dice cómo.
