#!/usr/bin/env bash
# Lanza un entrenamiento en Vertex AI, con GPU, desde esta máquina (ML-59, ADR 0002 §3).
#
#   gcloud auth login                               # una vez: quien lanza es tu sesión de gcloud
#   export FAI_GCS_BUCKET=<bucket>                  # sin gs://
#   export FAI_VERTEX_REGION=<región del bucket>    # p. ej. us-central1
#   export FAI_VERTEX_SA=<cuenta>@<proyecto>.iam.gserviceaccount.com
#   bash tools/vertex.sh [--gpu l4|a100] <nombre> [datasets/<nombre>/<version>] -- '<orden>'
#
# Por ejemplo, la prueba de ML-59:
#   bash tools/vertex.sh prueba -- 'uv run python -c "import torch; assert torch.cuda.is_available()"'
#
# Hace lo mismo que runpod.sh, pero sin ssh: sube los dos repos en `git bundle` a
# gs://$FAI_GCS_BUCKET/runs/<fecha>-<nombre>/codigo/ y crea un trabajo que corre
# `tools/runpod_bootstrap.sh` y después la orden, y se apaga solo al acabar.
#
# La orden va entre comillas simples: se ejecuta en el trabajo, dentro del repo, así que
# $FAI_RUN_DIR y $FAI_DATASET_DIR se expanden allí, no aquí. Lo que deje en $FAI_RUN_DIR, con el
# log de la orden, sube a runs/<fecha>-<nombre>/ al terminar, salga bien o mal.
#
# **No hay clave en ningún sitio**: el trabajo corre con la cuenta FAI_VERTEX_SA, y aquí manda
# tu sesión de gcloud. Los permisos y la cuota están en docs/DATOS.md.
#
# Opcionales:
#   FAI_VERTEX_PROJECT   el proyecto (por defecto, el de `gcloud config`)
#   FAI_VERTEX_HORAS     tope del trabajo, en horas (24 por defecto; Vertex admite hasta 168)
#   DISK_GB, FAI_VERTEX_IMAGE: ver tools/vertex_job.py
#   FAI_REF_REPO         la copia local de football-ai (por defecto ../football-ai)
set -euo pipefail

aviso() { printf '%s\n' "$*" >&2; }
morir() {
    aviso "ERROR: $*"
    exit 1
}

USO="uso: bash tools/vertex.sh [--gpu l4|a100] <nombre> [datasets/<nombre>/<version>] -- '<orden>'"
GPU=l4
if [ "${1:-}" = --gpu ]; then
    [ $# -ge 2 ] || morir "--gpu lleva l4 o a100. $USO"
    GPU=$2
    shift 2
fi
[ $# -ge 1 ] && [ "$1" != -- ] || morir "falta el nombre de la ejecución. $USO"
NOMBRE=$1
shift
DATASET=""
if [ $# -gt 0 ] && [ "$1" != -- ]; then
    DATASET=$1
    shift
fi
[ "${1:-}" = -- ] || morir "falta la orden, detrás de --. $USO"
shift
ORDEN="$*"
[ -n "$ORDEN" ] || morir "la orden está vacía. $USO"

for orden in gcloud git; do
    command -v "$orden" >/dev/null || morir "hace falta $orden"
done
PYTHON=$(command -v python || command -v python3) || morir "hace falta python 3.11 o más"
[ -f pyproject.toml ] && [ -f tools/vertex_job.py ] ||
    morir "lanza esto desde la raíz de football-ai-training"
RAIZ=$(pwd)
for variable in FAI_GCS_BUCKET FAI_VERTEX_REGION FAI_VERTEX_SA; do
    [ -n "${!variable:-}" ] || morir "falta $variable. Ver la cabecera de este fichero."
done
PROYECTO=()
if [ -n "${FAI_VERTEX_PROJECT:-}" ]; then
    PROYECTO=(--project "$FAI_VERTEX_PROJECT")
fi
DATASET_ARG=()
if [ -n "$DATASET" ]; then
    DATASET_ARG=(--dataset "$DATASET")
fi

job_py() { "$PYTHON" "$RAIZ/tools/vertex_job.py" "$@"; }
# shellcheck source=tools/_repos.sh
source "$RAIZ/tools/_repos.sh"

EJECUCION=$(job_py ejecucion "$NOMBRE") || morir "el nombre no vale"
URI="gs://$FAI_GCS_BUCKET/runs/$EJECUCION"

TEMPORAL=$(mktemp -d)
trap 'rm -rf "$TEMPORAL"' EXIT
empaquetar_repos "$TEMPORAL"

# El pedido se valida antes de subir nada.
job_py trabajo --gpu "$GPU" --ejecucion "$EJECUCION" --commit "$COMMIT" \
    --ref-url "$URL_REF" --ref-rev "$REV_REF" ${DATASET_ARG[@]+"${DATASET_ARG[@]}"} \
    --orden "$ORDEN" >"$TEMPORAL/trabajo.json" || morir "el pedido del trabajo no vale"

# En la región del bucket bajar un dataset no paga salida (ADR 0002 §3, enmienda).
UBICACION=$(gcloud storage buckets describe "gs://$FAI_GCS_BUCKET" ${PROYECTO[@]+"${PROYECTO[@]}"} \
    --format='value(location)' 2>/dev/null | tr '[:upper:]' '[:lower:]') || UBICACION=""
case $UBICACION in
    "$FAI_VERTEX_REGION") ;;
    "") aviso "   AVISO: no se pudo leer la ubicación del bucket" ;;
    *-*) aviso "   AVISO: el bucket está en $UBICACION y el trabajo en $FAI_VERTEX_REGION: cada dataset paga la salida entre regiones" ;;
    *) aviso "   bucket multirregión ($UBICACION); el trabajo, en $FAI_VERTEX_REGION" ;;
esac

aviso "== subiendo training (${COMMIT:0:7}) y football-ai (${REV_REF:0:7}) a $URI/codigo/ =="
gcloud storage cp "$TEMPORAL/training.bundle" "$TEMPORAL/football-ai.bundle" "$URI/codigo/" \
    ${PROYECTO[@]+"${PROYECTO[@]}"}

aviso "== creando el trabajo: una $GPU en $FAI_VERTEX_REGION =="
TRABAJO=$(gcloud ai custom-jobs create ${PROYECTO[@]+"${PROYECTO[@]}"} \
    --region "$FAI_VERTEX_REGION" --display-name "fai-$EJECUCION" \
    --config "$TEMPORAL/trabajo.json" --format 'value(name)') ||
    morir "Vertex no aceptó el trabajo. Lo más habitual es la cuota de GPU de entrenamiento
personalizado en $FAI_VERTEX_REGION (docs/DATOS.md). El pedido, con el arranque dentro:
$(head -c 2000 "$TEMPORAL/trabajo.json")"
[ -n "$TRABAJO" ] || TRABAJO="(Vertex no devolvió su nombre: búscalo como fai-$EJECUCION en la consola)"

cat <<RESUMEN

--------------------------------------------------------------------------
 TRABAJO   $TRABAJO
 LOGS      gcloud ai custom-jobs stream-logs $TRABAJO --region $FAI_VERTEX_REGION
 SALIDA    $URI/
 CANCELAR  gcloud ai custom-jobs cancel $TRABAJO --region $FAI_VERTEX_REGION
--------------------------------------------------------------------------
 Se apaga solo al acabar, o a las ${FAI_VERTEX_HORAS:-24} h como mucho.

RESUMEN
