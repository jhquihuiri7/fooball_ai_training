"""Baja de Open Images fotos con personas que admiten uso comercial (players-v0, ML-61).

    uv run python tools/fetch_openimages.py                # datasets/openimages, 30.000 fotos
    uv run python tools/fetch_openimages.py --max 200      # una prueba

Por qué Open Images: sus fotos figuran como CC BY 2.0 y sus anotaciones son CC BY 4.0, y las
dos admiten uso comercial. En COCO, el 69 % de las fotos con personas no lo admite. Además
marca los balones de fútbol, y con eso se eligen primero las fotos de partidos.

Qué se baja:

- de `validation` y `test`, que son los conjuntos con las cajas más completas, las fotos con
  personas; y de `train`, solo las que tienen un balón de fútbol;
- solo las que figuran con `LICENSE` y no están giradas;
- primero todas las de fútbol y, hasta `--max`, un sorteo con semilla entre las demás. Las de
  fútbol de `validation` se apartan para medir y no se entrena con ellas.

Deja en `--out`:

- `img/`: las fotos, reducidas a `MAX_HEIGHT` píxeles de alto como mucho;
- `person_train.json`: el mismo índice que `fetch_coco_person.py`, con `futbol` en cada foto;
- `futbol_val.json`: las apartadas, en formato COCO, para el AP sobre fotos de fútbol;
- `ATRIBUCION.csv`: autor, título, página y licencia de cada foto usada. CC BY pide citarlos.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.fetch_coco_person import RETRIES, SEED, TIMEOUT_S, WORKERS

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ROOT = Path(__file__).resolve().parent.parent / "datasets" / "openimages"
_CSV = "https://storage.googleapis.com/openimages"
CLASSES_URL = f"{_CSV}/v7/oidv7-class-descriptions-boxable.csv"
BOXES_URL = {
    "validation": f"{_CSV}/v5/validation-annotations-bbox.csv",
    "test": f"{_CSV}/v5/test-annotations-bbox.csv",
    "train": f"{_CSV}/v6/oidv6-train-annotations-bbox.csv",
}
META_URL = {
    "validation": f"{_CSV}/2018_04/validation/validation-images-with-rotation.csv",
    "test": f"{_CSV}/2018_04/test/test-images-with-rotation.csv",
    "train": f"{_CSV}/2018_04/train/train-images-boxable-with-rotation.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"

PERSON_NAMES = ("Person", "Man", "Woman", "Boy", "Girl")
"""Las clases que son una persona entera. Las partes del cuerpo y la ropa no cuentan."""
SOCCER_NAME = "Football"
"""La clase del balón de fútbol: marca las fotos que más se parecen a un partido."""
LICENSE = "https://creativecommons.org/licenses/by/2.0/"
"""La única licencia que se acepta, tal como la escribe el fichero de metadatos."""
MAX_HEIGHT = 640
"""Píxeles. El mosaico del entrenamiento usa cada foto a 576 de alto como mucho."""
JPEG_QUALITY = 90
HELD_OUT = 250
"""Fotos de fútbol de `train` que se apartan para medir, además de las de `validation`."""
DUPLICATE_IOU = 0.8
"""Dos cajas de persona que se solapan más que esto son la misma, anotada con dos clases."""


def lines(url: str) -> Iterator[str]:
    """Las líneas de un CSV remoto, sin guardarlo: el de `train` pesa más de 2 GB."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r:  # noqa: S310 - URL fija de Open Images
        yield from io.TextIOWrapper(r, encoding="utf-8", newline="")


def class_ids(rows: Iterable[str]) -> tuple[set[str], str]:
    """Los identificadores de las clases de persona y el del balón de fútbol."""
    nombres = {f[1]: f[0] for f in csv.reader(rows) if len(f) > 1}
    faltan = [n for n in (*PERSON_NAMES, SOCCER_NAME) if n not in nombres]
    if faltan:
        msg = f"Open Images ya no tiene estas clases: {faltan}"
        raise ValueError(msg)
    return {nombres[n] for n in PERSON_NAMES}, nombres[SOCCER_NAME]


def _iou(a: list[float], b: list[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / area if area > 0 else 0.0


def person_boxes(
    rows: Iterable[str], persons: set[str], soccer: str, *, only_soccer: bool
) -> dict[str, dict[str, Any]]:
    """Por foto con alguna persona suelta: sus cajas xyxy en [0,1], los grupos y si hay balón.

    Los grupos (`IsGroupOf`) y los dibujos (`IsDepiction`) van a `crowd`: ni se aprenden como
    persona ni se castigan como fondo. Las filas de una foto vienen seguidas.
    """
    lector = csv.reader(rows)
    col = {n: i for i, n in enumerate(next(lector))}
    c_id, c_clase = col["ImageID"], col["LabelName"]
    lados = [col[n] for n in ("XMin", "YMin", "XMax", "YMax")]
    aparte = [col["IsGroupOf"], col["IsDepiction"]]
    fotos: dict[str, dict[str, Any]] = {}
    for foto, grupo in groupby(lector, key=lambda f: f[c_id]):
        filas = list(grupo)
        hay_balon = any(f[c_clase] == soccer for f in filas)
        if only_soccer and not hay_balon:
            continue
        cajas: list[list[float]] = []
        multitud: list[list[float]] = []
        for f in filas:
            if f[c_clase] not in persons:
                continue
            caja = [float(f[i]) for i in lados]
            if any(f[i] == "1" for i in aparte):
                multitud.append(caja)
            elif all(_iou(caja, otra) <= DUPLICATE_IOU for otra in cajas):
                cajas.append(caja)
        if cajas:
            fotos[foto] = {"boxes": cajas, "crowd": multitud, "futbol": hay_balon}
    return fotos


def usable(rows: Iterable[str], wanted: set[str]) -> dict[str, dict[str, str]]:
    """De `wanted`, las que figuran con `LICENSE` y sin giro, con los datos para citarlas."""
    salen: dict[str, dict[str, str]] = {}
    for f in csv.DictReader(rows):
        if f["ImageID"] not in wanted or f["License"] != LICENSE:
            continue
        if float(f.get("Rotation") or 0) != 0:
            continue
        salen[f["ImageID"]] = {
            "autor": f["Author"],
            "titulo": f["Title"],
            "pagina": f["OriginalLandingURL"],
            "licencia": f["License"],
        }
    return salen


def choose(photos: list[dict[str, Any]], top: int, seed: int) -> list[dict[str, Any]]:
    """Todas las de fútbol y, hasta `top`, un sorteo con semilla entre las demás."""
    futbol = [f for f in photos if f["futbol"]]
    otras = sorted((f for f in photos if not f["futbol"]), key=lambda f: f["id"])
    random.Random(seed).shuffle(otras)  # noqa: S311 - un sorteo de fotos, no cripto
    return futbol + otras[: max(0, top - len(futbol))]


def to_pixels(boxes: list[list[float]], width: int, height: int) -> list[list[float]]:
    """De xyxy en [0,1] a xywh en píxeles, que es lo que lee el entrenamiento."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4).clip(0, 1) * [width, height, width, height]
    b[:, 2:] -= b[:, :2]
    return np.round(b, 2).tolist()


def fetch(photo: dict[str, Any], out: Path) -> dict[str, Any] | None:
    """Baja una foto, la reduce y devuelve su entrada del índice, o `None` si falla."""
    import cv2  # noqa: PLC0415 - grupo train

    url = IMAGE_URL.format(split=photo["split"], id=photo["id"])
    crudo = b""
    for _ in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r:  # noqa: S310 - URL fija
                crudo = r.read()
            break
        except OSError:
            continue
    img = cv2.imdecode(np.frombuffer(crudo, np.uint8), cv2.IMREAD_COLOR) if crudo else None
    if img is None:
        return None
    alto, ancho = img.shape[:2]
    if alto > MAX_HEIGHT:
        ancho, alto = round(ancho * MAX_HEIGHT / alto), MAX_HEIGHT
        img = cv2.resize(img, (ancho, alto), interpolation=cv2.INTER_AREA)
    nombre = f"img/{photo['id']}.jpg"
    if not cv2.imwrite(str(out / nombre), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        return None
    return {
        "id": photo["id"],
        "file": nombre,
        "width": ancho,
        "height": alto,
        "license": LICENSE,
        "boxes": to_pixels(photo["boxes"], ancho, alto),
        "crowd": to_pixels(photo["crowd"], ancho, alto),
        "futbol": photo["futbol"],
    }


def coco_format(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Las fotos apartadas como anotaciones COCO de `person`; los grupos, `iscrowd`."""
    imagenes, anotaciones = [], []
    for n, e in enumerate(entries, start=1):
        imagenes.append(
            {"id": n, "file_name": e["file"], "width": e["width"], "height": e["height"]}
        )
        for caja, multitud in [(c, 0) for c in e["boxes"]] + [(c, 1) for c in e["crowd"]]:
            anotaciones.append(
                {
                    "id": len(anotaciones) + 1,
                    "image_id": n,
                    "category_id": 1,
                    "bbox": caja,
                    "area": caja[2] * caja[3],
                    "iscrowd": multitud,
                }
            )
    return {
        "images": imagenes,
        "annotations": anotaciones,
        "categories": [{"id": 1, "name": "person"}],
    }


def split_extra(extra: Path, held_out: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lo de `--extra` para entrenar y las fotos de fútbol para medir, en formato COCO.

    A las de `futbol_val.json`, que son pocas, se suman `held_out` de las de entrenar. Se eligen
    por el hash de su id: siempre las mismas, también al reanudar.
    """
    entradas = json.loads((extra / "person_train.json").read_text())
    futbol = [e for e in entradas if e["futbol"]]
    futbol.sort(key=lambda e: hashlib.sha256(str(e["id"]).encode()).hexdigest())
    apartadas = futbol[:held_out]
    fuera = {e["id"] for e in apartadas}
    medir = coco_format(apartadas)
    fijas = json.loads((extra / "futbol_val.json").read_text())
    i0, a0 = len(medir["images"]), len(medir["annotations"])
    medir["images"] += [{**i, "id": i["id"] + i0} for i in fijas["images"]]
    medir["annotations"] += [
        {**a, "id": a["id"] + a0, "image_id": a["image_id"] + i0} for a in fijas["annotations"]
    ]
    return [e for e in entradas if e["id"] not in fuera], medir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--max", type=int, default=30_000, help="tope de fotos para entrenar")
    p.add_argument("--splits", default="validation,test,train")
    o = p.parse_args(argv)
    (o.out / "img").mkdir(parents=True, exist_ok=True)

    personas, balon = class_ids(lines(CLASSES_URL))
    fotos: list[dict[str, Any]] = []
    citas: dict[str, dict[str, str]] = {}
    for split in o.splits.split(","):
        cajas = person_boxes(lines(BOXES_URL[split]), personas, balon, only_soccer=split == "train")
        datos = usable(lines(META_URL[split]), set(cajas))
        citas |= datos
        fotos += [{"id": i, "split": split, **cajas[i]} for i in cajas if i in datos]
        print(f"{split}: {len(cajas)} con personas, {len(datos)} con licencia", flush=True)

    medir = [f for f in fotos if f["split"] == "validation" and f["futbol"]]
    apartadas = {f["id"] for f in medir}
    entrenar = choose([f for f in fotos if f["id"] not in apartadas], o.max, SEED)
    with ThreadPoolExecutor(WORKERS) as ex:
        bajadas = list(ex.map(lambda f: fetch(f, o.out), entrenar + medir))
    indice = [e for e in bajadas if e and e["id"] not in apartadas]
    val = [e for e in bajadas if e and e["id"] in apartadas]
    (o.out / "person_train.json").write_text(json.dumps(indice))
    (o.out / "futbol_val.json").write_text(json.dumps(coco_format(val)))
    with (o.out / "ATRIBUCION.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "autor", "titulo", "pagina", "licencia"])
        w.writerows([e["id"], *citas[e["id"]].values()] for e in indice + val)
    fallidas = len(bajadas) - len(indice) - len(val)
    print(
        f"{len(indice)} para entrenar ({sum(e['futbol'] for e in indice)} de fútbol), "
        f"{len(val)} para medir, {fallidas} fallidas",
        flush=True,
    )
    return 1 if fallidas > len(bajadas) // 100 else 0


if __name__ == "__main__":
    sys.exit(main())
