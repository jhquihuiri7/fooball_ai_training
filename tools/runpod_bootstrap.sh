#!/usr/bin/env bash
# Arranca una máquina para entrenar: repo al commit, entorno, dataset y, si se pide, una orden.
# Sirve al trabajo de Vertex AI (ML-59, ADR 0002 §3) y al pod de RunPod (ML-04).
#
# Lo normal es no lanzarlo a mano: `tools/vertex.sh` o `tools/runpod.sh`, desde tu máquina,
# suben los dos repos y lo corren dentro con todo puesto. A mano, en un pod que ya tengas:
#
#   export GOOGLE_APPLICATION_CREDENTIALS_JSON='<contenido del json de la cuenta>'
#   export FAI_GCS_BUCKET=<bucket>            # sin gs://
#   bash tools/runpod_bootstrap.sh <commit> [datasets/<nombre>/<version>] [-- '<orden>']
#
# De dónde sale el código (lo pone el lanzador; a mano, por defecto, de GitHub):
#   FAI_TRAINING_SRC   este repo: una URL o un `git bundle`, local o en gs://.
#   FAI_REF_SRC        football-ai en un `git bundle`, local o en gs://, con FAI_REF_URL y
#                      FAI_REF_REV: la URL y el commit que fija pyproject.toml. Ese repo es
#                      privado y la máquina no lo puede bajar de GitHub; git lo sirve desde el
#                      bundle cuando uv lo pide.
#
# Las credenciales de GCS:
#   - en el pod llega la clave POR VARIABLE DE ENTORNO (GOOGLE_APPLICATION_CREDENTIALS_JSON) y se
#     escribe a un fichero 600: nunca por argv, nunca en la imagen y nunca por la salida;
#   - en el trabajo de Vertex no hay clave: gcloud usa la cuenta de servicio del trabajo, y una
#     vez comprobado el acceso al bucket se exporta FAI_GCS_AMBIENT_CREDENTIALS=1 para
#     ftrain.storage.
#
# La orden, si la hay, corre dentro del repo con `bash -c`, así que sus variables se expanden
# aquí: FAI_RUN_DIR (lo que deje ahí es la salida) y FAI_DATASET_DIR. Su log va a
# FAI_RUN_DIR/orden.log, y con FAI_RUN_URI todo FAI_RUN_DIR sube ahí al terminar, salga bien o
# mal.
#
# FAI_WORKDIR es la carpeta de trabajo, por defecto /workspace (el volumen del pod). El dataset
# se baja con caché en FAI_WORKDIR/cache: las versiones son inmutables (docs/DATOS.md), así que
# lo cacheado no caduca. En el pod es el volumen de red; en Vertex, el disco del trabajo.

set -euo pipefail

COMMIT="${1:?falta el commit de fooball_ai_training a clonar}"
shift
DATASET=""
if [ $# -gt 0 ] && [ "$1" != -- ]; then
    DATASET=$1
    shift
fi
ORDEN=""
if [ $# -gt 0 ]; then
    if [ "$1" != -- ]; then
        echo "ERROR: sobra «$1»: la orden va detrás de --" >&2
        exit 2
    fi
    shift
    ORDEN="$*"
fi

: "${FAI_GCS_BUCKET:?falta FAI_GCS_BUCKET (el bucket, sin gs://)}"

TRABAJO="${FAI_WORKDIR:-/workspace}"
REPO="${TRABAJO}/fooball_ai_training"
CACHE="${TRABAJO}/cache"
SUBIDA="${TRABAJO}/subida"            # donde caen los bundles que llegan por gs://
FUENTE="${FAI_TRAINING_SRC:-https://github.com/jhquihuiri7/fooball_ai_training}"
REFERENCIA="${TRABAJO}/referencia"   # football-ai servido desde el bundle, sin `.git` al final
GCLOUD_DIR=/opt                       # donde se instala el SDK de Google si la imagen no lo trae

bajar() {
    # Una fuente gs:// se baja a SUBIDA y se devuelve su ruta local; cualquier otra, tal cual.
    local fuente=$1
    case $fuente in
        gs://*)
            mkdir -p "${SUBIDA}"
            gcloud storage cp "${fuente}" "${SUBIDA}/" >&2
            printf '%s\n' "${SUBIDA}/${fuente##*/}"
            ;;
        *) printf '%s\n' "${fuente}" ;;
    esac
}

echo "== 1/5 · credenciales de GCS ================================================="
if ! command -v gcloud >/dev/null; then
    # Las imágenes de runpod/pytorch no lo traen. El instalador oficial, sin preguntas.
    curl -sSL https://sdk.cloud.google.com |
        bash -s -- --disable-prompts --install-dir="${GCLOUD_DIR}" >/dev/null
    export PATH="${GCLOUD_DIR}/google-cloud-sdk/bin:${PATH}"
fi
if [ -n "${GOOGLE_APPLICATION_CREDENTIALS_JSON:-}" ]; then
    CLAVE="${HOME}/.config/gcloud/fai-key.json"
    mkdir -p "$(dirname "${CLAVE}")"
    (umask 077 && printf '%s' "${GOOGLE_APPLICATION_CREDENTIALS_JSON}" >"${CLAVE}")
    export GOOGLE_APPLICATION_CREDENTIALS="${CLAVE}"
    # La salida normal no, los errores sí: gcloud no escribe la clave en ninguno de los dos.
    gcloud auth activate-service-account --key-file="${CLAVE}" --quiet >/dev/null
    MODO="con la clave, en un fichero 600 de esta máquina"
else
    MODO="sin clave, con la cuenta de servicio del entorno"
fi
gcloud storage ls "gs://${FAI_GCS_BUCKET}" >/dev/null
if [ -z "${GOOGLE_APPLICATION_CREDENTIALS_JSON:-}" ]; then
    export FAI_GCS_AMBIENT_CREDENTIALS=1
fi
echo "gcloud   : ${MODO}, y con acceso al bucket"

echo "== 2/5 · repo al commit ======================================================"
if ! command -v git >/dev/null && command -v apt-get >/dev/null; then
    apt-get update -qq && apt-get install -y -qq git >/dev/null
fi
FUENTE=$(bajar "${FUENTE}")
if [ ! -d "${REPO}/.git" ]; then
    # El bundle se hace desde HEAD: el clon queda en una HEAD suelta, y eso no es un aviso.
    git -c advice.detachedHead=false clone -q "${FUENTE}" "${REPO}"
fi
# Todas las ramas y la HEAD de la fuente: el commit puede no estar en la rama por defecto,
# y un bundle hecho desde una HEAD suelta solo trae esa referencia.
git -C "${REPO}" fetch -q "${FUENTE}" '+refs/heads/*:refs/remotes/fuente/*' HEAD
git -C "${REPO}" checkout -q "${COMMIT}"
echo "training : $(git -C "${REPO}" rev-parse --short HEAD)"

if [ -n "${FAI_REF_SRC:-}" ]; then
    : "${FAI_REF_URL:?con FAI_REF_SRC hace falta FAI_REF_URL, la URL de football-ai en pyproject.toml}"
    : "${FAI_REF_REV:?con FAI_REF_SRC hace falta FAI_REF_REV, el commit que fija pyproject.toml}"
    BUNDLE_REF=$(bajar "${FAI_REF_SRC}")
    # Un repo desnudo con todo lo del bundle y una etiqueta en el commit fijado: la punta de
    # una referencia se puede pedir siempre por su sha, que es como la pide uv.
    rm -rf "${REFERENCIA}.git"
    git init -q --bare "${REFERENCIA}.git"
    git -C "${REFERENCIA}.git" fetch -q "${BUNDLE_REF}" '+refs/*:refs/*'
    git -C "${REFERENCIA}.git" tag -f fijada "${FAI_REF_REV}" >/dev/null
    # uv baja las dependencias de git con el `git` del sistema, así que esta regla lo desvía
    # al bundle sin tocar pyproject.toml ni uv.lock. Sin `.git` en la regla: git prueba ese
    # sufijo solo, y así vale tanto si uv pide la URL con `.git` como sin él.
    git config --global "url.${REFERENCIA}.insteadOf" "${FAI_REF_URL}"
    echo "football-ai : ${FAI_REF_REV:0:7}, desde el bundle subido"
fi

echo "== 3/5 · entorno (uv sync --group train --group ref) ========================="
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
    export PATH="${HOME}/.local/bin:${PATH}"
fi
# -q y no >/dev/null: un fallo de la instalación tiene que verse, no cortar el script en blanco.
(cd "${REPO}" && uv sync -q --group train --group ref && uv run -q python -c \
    "import torch; print('torch', torch.__version__, '· cuda', torch.cuda.is_available())")

echo "== 4/5 · dataset ============================================================="
if [ -n "${DATASET}" ]; then
    DESTINO_CACHE="${CACHE}/${DATASET}"
    DESTINO="${TRABAJO}/${DATASET}"
    mkdir -p "${DESTINO_CACHE}" "$(dirname "${DESTINO}")"
    # rsync sobre la caché: una versión inmutable solo baja una vez.
    gcloud storage rsync --recursive "gs://${FAI_GCS_BUCKET}/${DATASET}" "${DESTINO_CACHE}"
    ln -sfn "${DESTINO_CACHE}" "${DESTINO}"
    export FAI_DATASET_DIR="${DESTINO}"
    echo "dataset  : ${DATASET} → ${DESTINO} ($(find -L "${DESTINO}" -type f | wc -l) ficheros)"
else
    echo "dataset  : ninguno pedido (pasa datasets/<nombre>/<version> como 2º argumento)"
fi

echo "== 5/5 · orden ==============================================================="
if [ -z "${ORDEN}" ]; then
    echo "orden    : ninguna (va detrás de --)"
    echo "listo: cd ${REPO} && uv run …"
    exit 0
fi
export FAI_RUN_DIR="${FAI_RUN_DIR:-${TRABAJO}/run}"
mkdir -p "${FAI_RUN_DIR}"
subir_salida() {
    local estado=$?
    if [ -n "${FAI_RUN_URI:-}" ]; then
        if gcloud storage rsync --recursive "${FAI_RUN_DIR}" "${FAI_RUN_URI}"; then
            echo "salida   : ${FAI_RUN_URI} (la orden acabó con ${estado})"
        else
            echo "AVISO: no se pudo subir ${FAI_RUN_DIR} a ${FAI_RUN_URI}" >&2
        fi
    fi
    exit "${estado}"
}
trap subir_salida EXIT
echo "orden    : ${ORDEN}"
(cd "${REPO}" && bash -c "${ORDEN}") 2>&1 | tee -a "${FAI_RUN_DIR}/orden.log"
