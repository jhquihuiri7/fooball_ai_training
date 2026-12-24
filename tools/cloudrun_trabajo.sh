#!/usr/bin/env bash
# Lo que corre dentro de Cloud Run (ML-61). Lo lanza tools/cloudrun.sh, con el bucket en /cubo.
#
#   datos <versión>                              baja las fotos y las deja en datos/<versión>
#   medir <versión>                              aparta las fotos de medir en datos/<versión>/medir.tar
#   entrenar <nombre> <versión> <horas> [...]    una tanda; sigue desde salida/<nombre>/last.pt
#
# El disco de Cloud Run es memoria: las fotos y el entorno cuentan en los GiB del trabajo.
set -euo pipefail

CUBO=${CUBO:-/cubo}
LICENCIAS=4,7,8 # COCO: CC BY, sin restricciones conocidas y obras del gobierno de EE. UU.
UV="uv==0.11.32"

pip install -q --disable-pip-version-check --root-user-action=ignore "$UV"
case $1 in
datos)
    DESTINO=$CUBO/datos/$2
    [ ! -e "$DESTINO/SHA256SUMS" ] || {
        echo "datos/$2 ya existe: las versiones no se pisan" >&2
        exit 1
    }
    df -h /dev/shm
    uv export -q --frozen --no-hashes --only-group train |
        grep -E '^(numpy|opencv-python-headless)==' >/tmp/requisitos.txt
    uv pip install -q --system -r /tmp/requisitos.txt
    for intento in 1 2 3; do # lo ya bajado no se repite
        ! python tools/fetch_coco_person.py --licencias "$LICENCIAS" || break
        [ "$intento" -lt 3 ] || exit 1
    done
    python tools/fetch_openimages.py
    mkdir -p "$DESTINO"
    tar -C datasets -cf - openimages coco2017/{PROCEDENCIA.txt,person_train2017.json,train2017,val2017} \
        coco2017/annotations/instances_val2017.json | split -b 400M -d - "$DESTINO/fotos.tar."
    (cd "$DESTINO" && sha256sum fotos.tar.* >/tmp/SHA256SUMS && cp /tmp/SHA256SUMS .)
    du -sh "$DESTINO" datasets/*
    ;;
medir)
    [ ! -e "$CUBO/datos/$2/medir.tar" ] || {
        echo "datos/$2/medir.tar ya existe" >&2
        exit 1
    }
    pip install -q --disable-pip-version-check --root-user-action=ignore numpy
    mkdir -p datasets
    cat "$CUBO/datos/$2"/fotos.tar.* | tar -C datasets -xf -
    python tools/pack_eval.py --licencias "$LICENCIAS" --out medir
    tar -cf /tmp/medir.tar medir
    cp /tmp/medir.tar "$CUBO/datos/$2/medir.tar"
    sha256sum /tmp/medir.tar
    ;;
entrenar)
    NOMBRE=$2 VERSION=$3 HORAS=$4
    shift 4
    nvidia-smi
    uv sync -q --frozen --no-default-groups --group train
    .venv/bin/python -c "import torch; assert torch.cuda.is_available(), torch.version.cuda"
    mkdir -p datasets "runs/$NOMBRE" "$CUBO/salida/$NOMBRE"
    cat "$CUBO/datos/$VERSION"/fotos.tar.* | tar -C datasets -xf -
    cp "$CUBO/salida/$NOMBRE"/* "runs/$NOMBRE/" 2>/dev/null || echo "salida/$NOMBRE está vacía: empieza de cero"
    guardar() { cp "runs/$NOMBRE"/* "$CUBO/salida/$NOMBRE/"; }
    trap guardar EXIT
    echo "$COMMIT datos/$VERSION" >>"runs/$NOMBRE/ORIGEN.txt"
    .venv/bin/python tools/train_centernet.py --data datasets/coco2017 --extra datasets/openimages \
        --licencias "$LICENCIAS" --out "runs/$NOMBRE" --hours "$HORAS" --tanda-min "$TANDA_MIN" \
        --batch 48 --lr 1.5e-3 --workers 8 --eval-every 4000 "$@"
    ;;
*)
    echo "orden desconocida: $1" >&2
    exit 1
    ;;
esac
