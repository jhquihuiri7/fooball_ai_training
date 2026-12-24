#!/usr/bin/env bash
# Entrena en Cloud Run con una GPU L4: sin Vertex AI, sin pedir cuota y con tope de gasto (ML-61).
#
#   export FAI_PROYECTO=zero101                        # el proyecto de Google Cloud
#   bash tools/cloudrun.sh preparar                    # una vez: el bucket y la cuenta del trabajo
#   bash tools/cloudrun.sh datos v1                    # baja las fotos a datos/v1, sin GPU
#   bash tools/cloudrun.sh medir v1                    # aparta las de medir en datos/v1/medir.tar
#   bash tools/cloudrun.sh entrenar players-v0 v1 3    # tres tandas seguidas de una hora como mucho
#   bash tools/cloudrun.sh gasto                       # lo gastado, por lo alto
#   bash tools/cloudrun.sh github                      # una vez: GitHub lee el bucket, sin claves
#
# Se lanza desde Cloud Shell, o desde donde tengas la sesión de `gcloud auth login`, con el
# repo clonado y el commit hecho: lo que corre allí es `git archive HEAD`. No hay claves: el
# trabajo usa una cuenta que solo puede leer y escribir en su bucket.
#
# Cloud Run corta a la hora cualquier tarea con GPU. Por eso se entrena por tandas: cada una
# deja su `last.pt` en el bucket y la siguiente sigue desde ahí. Es también el tope: antes de
# lanzar se suma lo ya gastado y, si con las tandas nuevas puede pasar de FAI_TOPE_USD (5), se para.
#
# Detrás de las tandas se pueden pasar opciones de tools/train_centernet.py. Una prueba corta:
#   bash tools/cloudrun.sh entrenar prueba v1 1 --max-steps 300
# Para seguir uno a medias con código nuevo: las tandas que faltan y --hours con las horas de todas,
# que son las que marcan cómo baja el lr. De tres tandas de 48 min, las dos últimas:
#   bash tools/cloudrun.sh entrenar players-v0 v1 2 --hours 2.4
set -euo pipefail

aviso() { printf '%s\n' "$*" >&2; }
morir() {
    aviso "ERROR: $*"
    exit 1
}

USO="uso: bash tools/cloudrun.sh preparar | github | datos <versión> | medir <versión> | entrenar <nombre> <versión> <tandas> [opciones] | gasto"
[ $# -ge 1 ] || morir "$USO"
ORDEN=$1
shift
[ -n "${FAI_PROYECTO:-}" ] || morir "falta FAI_PROYECTO. Ver la cabecera de este fichero."
[ -f tools/cloudrun_trabajo.sh ] || morir "lanza esto desde la raíz de football-ai-training"
for orden in gcloud git python3; do
    command -v "$orden" >/dev/null || morir "hace falta $orden"
done

REGION=${FAI_REGION:-us-central1} # tiene L4, y el bucket al lado: leer las fotos no paga salida
CUBO=${FAI_BUCKET:-$FAI_PROYECTO-entrenamiento}
CUENTA=entrenamiento
CORREO=$CUENTA@$FAI_PROYECTO.iam.gserviceaccount.com
TOPE_USD=${FAI_TOPE_USD:-5}
IMAGEN=docker.io/library/python:3.12-slim-bookworm
TANDA_MIN=48 # minutos de entrenamiento por tanda; arrancar y medir se llevan otros 6-8 de la hora
# Precios de Cloud Run en us-central1 (2026-12-23), sin contar la parte gratis del mes. Con GPU:
# L4 0,0001867 + 8 vCPU x 0,000018 + 32 GiB x 0,000002 USD por segundo. Sin GPU: 8 vCPU y 24 GiB.
USD_HORA_GPU=1.43
USD_HORA_CPU=0.70
REPO_ID=1377931320 # football-ai-training en GitHub: el número no cambia aunque cambie el nombre

nombre_valido() { [[ $1 =~ ^[a-z][a-z0-9-]{0,30}$ ]] || morir "«$1» no vale: minúsculas, números y guiones"; }

# Lo gastado como mucho en las dos clases de trabajo, más lo que se va a lanzar ($1 USD).
comprobar_gasto() {
    local trabajo tarifa filas=""
    for trabajo in "entrenar-datos $USD_HORA_CPU" "entrenar-gpu $USD_HORA_GPU"; do
        tarifa=${trabajo#* }
        filas+=$(gcloud run jobs executions list --job "${trabajo% *}" --project "$FAI_PROYECTO" \
            --region "$REGION" --format "csv[no-heading](status.startTime,status.completionTime)" \
            2>/dev/null | sed "s/\$/,$tarifa/" || true)$'\n'
    done
    printf '%s' "$filas" | python3 tools/cloudrun_gasto.py --nuevo "$1" --tope "$TOPE_USD"
}

lanzar() { # <trabajo> <argumentos de cloudrun_trabajo.sh…>; las opciones de máquina van en MAQUINA
    local trabajo=$1 commit argumentos
    shift
    [ -z "$(git status --porcelain --untracked-files=no)" ] || morir "hay cambios sin commit: no llegarían al trabajo"
    commit=$(git rev-parse HEAD)
    aviso "== subiendo el código (${commit:0:7}) =="
    git archive --format=tar.gz HEAD | gcloud storage cp - "gs://$CUBO/codigo/$commit.tar.gz" --project "$FAI_PROYECTO"
    argumentos=$(printf '|%s' "$@") # ^|^ dice a gcloud que separe por «|»: el guion lleva "$@" y comas
    aviso "== lanzando $trabajo =="
    gcloud run jobs deploy "$trabajo" --project "$FAI_PROYECTO" --region "$REGION" \
        --image "$IMAGEN" --service-account "$CORREO" --max-retries 0 --parallelism 1 \
        --add-volume "name=cubo,type=cloud-storage,bucket=$CUBO" \
        --add-volume-mount "volume=cubo,mount-path=/cubo" \
        --set-env-vars "COMMIT=$commit,TANDA_MIN=$TANDA_MIN,PYTHONUNBUFFERED=1" \
        --command bash \
        --args "^|^-ceu|mkdir -p /w; tar -xzf /cubo/codigo/\$COMMIT.tar.gz -C /w; cd /w; exec bash tools/cloudrun_trabajo.sh \"\$@\"|trabajo$argumentos" \
        "${MAQUINA[@]}"
    gcloud run jobs execute "$trabajo" --project "$FAI_PROYECTO" --region "$REGION" --async
}

case $ORDEN in
preparar)
    gcloud storage buckets create "gs://$CUBO" --project "$FAI_PROYECTO" --location "$REGION" \
        --uniform-bucket-level-access --public-access-prevention
    gcloud iam service-accounts create "$CUENTA" --project "$FAI_PROYECTO" \
        --display-name "Entrenamiento de los detectores"
    gcloud storage buckets add-iam-policy-binding "gs://$CUBO" --project "$FAI_PROYECTO" \
        --member "serviceAccount:$CORREO" --role roles/storage.objectUser >/dev/null
    aviso "listo: gs://$CUBO y $CORREO, que solo puede usar ese bucket"
    ;;
github)
    # GitHub Actions se identifica con su propia firma y solo desde una rama de este repo: ni
    # claves ni una copia ajena. Puede leer el bucket del entrenamiento, y nada más.
    gcloud iam workload-identity-pools providers create-oidc entrenamiento --project "$FAI_PROYECTO" \
        --location global --workload-identity-pool github \
        --issuer-uri https://token.actions.githubusercontent.com \
        --attribute-mapping "google.subject=assertion.sub,attribute.repository_id=assertion.repository_id" \
        --attribute-condition "assertion.repository_id=='$REPO_ID' && assertion.ref.startsWith('refs/heads/')"
    NUMERO=$(gcloud projects describe "$FAI_PROYECTO" --format "value(projectNumber)")
    gcloud storage buckets add-iam-policy-binding "gs://$CUBO" --project "$FAI_PROYECTO" \
        --role roles/storage.objectViewer \
        --member "principalSet://iam.googleapis.com/projects/$NUMERO/locations/global/workloadIdentityPools/github/attribute.repository_id/$REPO_ID" >/dev/null
    aviso "listo: las ramas del repo $REPO_ID leen gs://$CUBO"
    ;;
datos | medir)
    [ $# -eq 1 ] || morir "$USO"
    nombre_valido "$1"
    comprobar_gasto "$USD_HORA_CPU"
    MAQUINA=(--cpu 8 --memory 24Gi --tasks 1 --task-timeout 3600s)
    lanzar entrenar-datos "$ORDEN" "$1"
    ;;
entrenar)
    [ $# -ge 3 ] || morir "$USO"
    nombre_valido "$1"
    nombre_valido "$2"
    [[ $3 =~ ^[1-9][0-9]*$ ]] || morir "las tandas son un número, no «$3»"
    comprobar_gasto "$(python3 -c "print($3 * $USD_HORA_GPU)")"
    MAQUINA=(--gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy --cpu 8 --memory 32Gi
        --tasks "$3" --task-timeout 3600s)
    HORAS=$(python3 -c "print($3 * $TANDA_MIN / 60)")
    lanzar entrenar-gpu entrenar "$1" "$2" "$HORAS" "${@:4}"
    ;;
gasto) comprobar_gasto 0 ;;
*) morir "$USO" ;;
esac
