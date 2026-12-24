"""Las fotos que se apartan para medir un modelo de jugadores (ML-35)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from tools.fetch_openimages import coco_format
from tools.pack_eval import main

if TYPE_CHECKING:
    from pathlib import Path


def _foto(raiz: Path, nombre: str) -> None:
    ruta = raiz / nombre
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(nombre.encode())


def test_aparta_las_de_coco_con_licencia_y_las_de_futbol(tmp_path):
    coco, extra = tmp_path / "coco", tmp_path / "oi"
    fotos = [
        {"id": i, "file_name": f"{i}.jpg", "license": lic} for i, lic in ((3, 4), (1, 1), (2, 7))
    ]
    cajas = [
        {"id": 1, "image_id": 2, "category_id": 1, "bbox": [0, 0, 5, 9]},
        {"id": 2, "image_id": 2, "category_id": 18, "bbox": [0, 0, 5, 9]},  # un perro
        {"id": 3, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 9]},  # sin licencia
    ]
    (coco / "annotations").mkdir(parents=True)
    (coco / "annotations" / "instances_val2017.json").write_text(
        json.dumps({"images": fotos, "annotations": cajas, "categories": []})
    )
    for f in fotos:
        _foto(coco / "val2017", f["file_name"])
    comun = {"width": 10, "height": 10, "boxes": [[1, 1, 3, 8]], "crowd": []}
    entradas = [
        {"id": n, "file": f"img/{n}.jpg", "futbol": futbol, **comun}
        for n, futbol in (("a", True), ("b", False), ("c", True))
    ]
    for e in entradas:
        _foto(extra, e["file"])
    (extra / "person_train.json").write_text(json.dumps(entradas[:2]))
    (extra / "futbol_val.json").write_text(json.dumps(coco_format(entradas[2:])))

    salida = tmp_path / "medir"
    orden = ["--data", str(coco), "--extra", str(extra), "--out", str(salida)]
    assert main([*orden, "--licencias", "4,7,8"]) == 0

    de_coco = json.loads((salida / "coco.json").read_text())
    assert [i["file_name"] for i in de_coco["images"]] == ["img/coco-2.jpg", "img/coco-3.jpg"]
    assert [a["id"] for a in de_coco["annotations"]] == [1]
    futbol = json.loads((salida / "futbol.json").read_text())
    copiadas = {(salida / i["file_name"]).read_bytes() for i in futbol["images"]}
    assert copiadas == {b"img/a.jpg", b"img/c.jpg"}  # la «b» no es de fútbol
    assert len(futbol["annotations"]) == 2
