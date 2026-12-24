"""Aparta en un fichero pequeño las fotos con las que se mide un modelo de jugadores (ML-35).

    python tools/pack_eval.py --licencias 4,7,8 --out medir

Son parte de las que mide `train_centernet.py`: las primeras de COCO val con licencia y todas las
de fútbol apartadas, que nunca entrenan. Con ellas el export compara torch con Core ML en un Mac
sin bajar los 5 GB del entrenamiento. Deja `img/` y dos ficheros en formato COCO, `coco.json` y
`futbol.json`, solo con las personas.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.fetch_openimages import HELD_OUT, split_extra

COCO_PHOTOS = 200
PERSON_CATEGORY = 1


def coco_subset(instances: dict[str, Any], admitted: set[int], n: int) -> dict[str, Any]:
    """Las `n` primeras fotos de COCO val, por id, con una licencia admitida (vacío: todas)."""
    fotos = sorted(instances["images"], key=lambda i: i["id"])
    fotos = [i for i in fotos if not admitted or i["license"] in admitted][:n]
    ids = {i["id"] for i in fotos}
    return {
        "images": fotos,
        "annotations": [
            a
            for a in instances["annotations"]
            if a["image_id"] in ids and a["category_id"] == PERSON_CATEGORY
        ],
        "categories": [{"id": PERSON_CATEGORY, "name": "person"}],
    }


def pack(subset: dict[str, Any], images: Path, out: Path, name: str) -> int:
    """Copia las fotos a `out/img/<name>-<id>.jpg` y escribe `out/<name>.json`."""
    (out / "img").mkdir(parents=True, exist_ok=True)
    fotos = []
    for i in subset["images"]:
        destino = f"img/{name}-{i['id']}.jpg"
        shutil.copyfile(images / i["file_name"], out / destino)
        fotos.append({**i, "file_name": destino})
    (out / f"{name}.json").write_text(json.dumps({**subset, "images": fotos}))
    return len(fotos)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("datasets/coco2017"))
    p.add_argument("--extra", type=Path, default=Path("datasets/openimages"))
    p.add_argument("--licencias", default="", help="ids Flickr admitidos de COCO")
    p.add_argument("--coco", type=int, default=COCO_PHOTOS)
    p.add_argument("--out", type=Path, required=True)
    o = p.parse_args(argv)
    instancias = json.loads((o.data / "annotations" / "instances_val2017.json").read_text())
    admitidas = {int(v) for v in o.licencias.split(",") if v}
    n = pack(coco_subset(instancias, admitidas, o.coco), o.data / "val2017", o.out, "coco")
    _, futbol = split_extra(o.extra, HELD_OUT)
    m = pack(futbol, o.extra, o.out, "futbol")
    print(f"{n} fotos de COCO y {m} de fútbol en {o.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
