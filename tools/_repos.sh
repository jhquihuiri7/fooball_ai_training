# Los dos repos en `git bundle`, desde las copias locales (ML-04, ML-59). Lo cargan con
# `source` tools/runpod.sh y tools/vertex.sh, que definen antes RAIZ, PYTHON, aviso y morir.
#
# football-ai es privado: ni el pod ni el trabajo de Vertex lo pueden bajar de GitHub, así que
# viaja desde aquí, al commit que fija pyproject.toml. Este repo va al ÚLTIMO COMMIT de la rama
# en la que estés, no con lo que haya sin commitear: un entrenamiento tiene que poder repetirse
# desde su commit.

# empaquetar_repos <directorio>
#   Deja ahí training.bundle y football-ai.bundle, y fija COMMIT (este repo), URL_REF y REV_REF
#   (football-ai, tal como los fija pyproject.toml). FAI_REF_REPO es la copia local de
#   football-ai, por defecto ../football-ai.
empaquetar_repos() {
    local destino=$1 referencia rama_ref sin_commit
    COMMIT=$(git -C "$RAIZ" rev-parse HEAD)
    aviso "== training: $(git -C "$RAIZ" rev-parse --abbrev-ref HEAD) $(git -C "$RAIZ" log -1 --format='%h %s' | cut -c1-60) =="
    sin_commit=$(git -C "$RAIZ" status --porcelain | wc -l | tr -d ' ')
    if [ "$sin_commit" -gt 0 ]; then
        aviso "   AVISO: $sin_commit ficheros sin commitear NO se suben: va el último commit"
    fi

    referencia=$("$PYTHON" "$RAIZ/tools/runpod_pod.py" referencia "$RAIZ/pyproject.toml") ||
        morir "no se pudo leer la referencia de pyproject.toml"
    URL_REF=${referencia% *}
    REV_REF=${referencia#* }
    FAI_REF_REPO=${FAI_REF_REPO:-$RAIZ/../football-ai}
    git -C "$FAI_REF_REPO" cat-file -e "${REV_REF}^{commit}" 2>/dev/null ||
        morir "$FAI_REF_REPO no tiene el commit ${REV_REF:0:7} que fija pyproject.toml: haz git fetch ahí"
    # Una rama que lo contenga: un bundle se hace de referencias, no de un sha suelto.
    rama_ref=$(git -C "$FAI_REF_REPO" for-each-ref --count=1 --contains "$REV_REF" \
        --format='%(refname)' refs/heads refs/remotes)
    [ -n "$rama_ref" ] || morir "ninguna rama de $FAI_REF_REPO contiene ${REV_REF:0:7}"

    git -C "$RAIZ" bundle create -q "$destino/training.bundle" HEAD
    git -C "$FAI_REF_REPO" bundle create -q "$destino/football-ai.bundle" "$rama_ref"
}
