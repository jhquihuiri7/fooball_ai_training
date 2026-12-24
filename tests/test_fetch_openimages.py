"""Open Images para players-v0 (ML-61): qué fotos entran, con qué cajas y con qué licencia."""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tools import fetch_openimages as oi
from tools.fetch_coco_person import only_licensed

if TYPE_CHECKING:
    from pathlib import Path

PERSONAS = {"/m/persona", "/m/hombre"}
BALON = "/m/balon"
CABECERA = (
    "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,"
    "IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n"
)


def _fila(foto: str, clase: str, xyxy: tuple[float, ...], **marcas: int) -> str:
    x1, y1, x2, y2 = xyxy
    g, d = marcas.get("grupo", 0), marcas.get("dibujo", 0)
    return f"{foto},xclick,{clase},1,{x1},{x2},{y1},{y2},0,0,{g},{d},0\n"


FILAS = [
    CABECERA,
    _fila("partido", "/m/hombre", (0.1, 0.2, 0.2, 0.6)),
    _fila("partido", "/m/persona", (0.1, 0.2, 0.2, 0.61)),  # el mismo, con la clase general
    _fila("partido", "/m/hombre", (0.5, 0.2, 0.6, 0.6)),
    _fila("partido", "/m/persona", (0.0, 0.0, 1.0, 0.2), grupo=1),
    _fila("partido", BALON, (0.4, 0.5, 0.42, 0.52)),
    _fila("calle", "/m/persona", (0.3, 0.3, 0.4, 0.9)),
    _fila("cuadro", "/m/persona", (0.3, 0.3, 0.4, 0.9), dibujo=1),
    _fila("coche", "/m/coche", (0.1, 0.1, 0.9, 0.9)),
]


def test_las_cajas_son_las_de_personas_sueltas_y_sin_repetir():
    fotos = oi.person_boxes(FILAS, PERSONAS, BALON, only_soccer=False)
    assert set(fotos) == {"partido", "calle"}  # ni el coche ni la que solo tiene un dibujo
    assert fotos["partido"]["boxes"] == [[0.1, 0.2, 0.2, 0.6], [0.5, 0.2, 0.6, 0.6]]
    assert fotos["partido"]["crowd"] == [[0.0, 0.0, 1.0, 0.2]]
    assert fotos["partido"]["futbol"]
    assert not fotos["calle"]["futbol"]
    assert set(oi.person_boxes(FILAS, PERSONAS, BALON, only_soccer=True)) == {"partido"}


def test_solo_entran_las_cc_by_sin_giro():
    cab = "ImageID,Subset,OriginalLandingURL,License,Author,Title,Rotation\n"
    filas = [cab]
    for foto, licencia, giro in (
        ("si", oi.LICENSE, "0.0"),
        ("sin_dato", oi.LICENSE, ""),
        ("girada", oi.LICENSE, "90.0"),
        ("nc", "https://creativecommons.org/licenses/by-nc/2.0/", "0.0"),
        ("no_pedida", oi.LICENSE, "0.0"),
    ):
        filas.append(f'{foto},test,https://flic.kr/{foto},{licencia},Ana,"Gol, y fiesta",{giro}\n')
    salen = oi.usable(filas, {"si", "sin_dato", "girada", "nc"})
    assert set(salen) == {"si", "sin_dato"}
    assert salen["si"] == {
        "autor": "Ana",
        "titulo": "Gol, y fiesta",
        "pagina": "https://flic.kr/si",
        "licencia": oi.LICENSE,
    }


def test_las_de_futbol_entran_todas_y_el_sorteo_se_repite():
    fotos = [{"id": f"{i:03d}", "futbol": i % 10 == 0} for i in range(100)]
    elegidas = oi.choose(fotos, 30, seed=1)
    assert len(elegidas) == 30
    assert sum(f["futbol"] for f in elegidas) == 10
    del_reves = oi.choose(fotos[::-1], 30, seed=1)  # el orden en que llegan no cambia el sorteo
    assert {f["id"] for f in elegidas} == {f["id"] for f in del_reves}
    assert len(oi.choose(fotos, 5, seed=1)) == 10  # el tope no recorta las de fútbol


def test_sin_una_clase_se_para():
    filas = ["LabelName,DisplayName\n", *(f"/m/{n},{n}\n" for n in oi.PERSON_NAMES)]
    with pytest.raises(ValueError, match="Football"):
        oi.class_ids(filas)
    assert oi.class_ids([*filas, "/m/balon,Football\n"])[1] == BALON


def test_la_bajada_reduce_la_foto_escala_las_cajas_y_deja_las_citas(tmp_path: Path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    jpg = cv2.imencode(".jpg", np.zeros((1280, 960, 3), np.uint8))[1].tobytes()
    clases = ["LabelName,DisplayName\n", *(f"/m/{n},{n}\n" for n in oi.PERSON_NAMES)]
    clases.append(f"{BALON},Football\n")
    cajas = [
        CABECERA,
        _fila("partido", "/m/Man", (0.5, 0.25, 0.75, 0.5)),
        _fila("partido", BALON, (0.4, 0.5, 0.42, 0.52)),
        _fila("calle", "/m/Person", (0.3, 0.3, 0.4, 0.9)),
        _fila("rota", "/m/Person", (0.3, 0.3, 0.4, 0.9)),
    ]
    meta = ["ImageID,Subset,OriginalLandingURL,License,Author,Title,Rotation\n"]
    meta += [
        f"{i},x,https://flic.kr/{i},{oi.LICENSE},Ana,T,0\n" for i in ("partido", "calle", "rota")
    ]

    def falso(url: str, timeout: float) -> io.BytesIO:  # noqa: ARG001 - la firma de urlopen
        if url.endswith(".jpg"):
            if "rota" in url:
                raise OSError
            return io.BytesIO(jpg)
        filas = clases if "class-descriptions" in url else cajas if "bbox" in url else meta
        return io.BytesIO("".join(filas).encode())

    monkeypatch.setattr(oi.urllib.request, "urlopen", falso)
    assert oi.main(["--out", str(tmp_path), "--splits", "validation"]) == 1  # falla una de tres
    (entrada,) = json.loads((tmp_path / "person_train.json").read_text())
    assert (entrada["id"], entrada["width"], entrada["height"]) == ("calle", 480, 640)
    assert cv2.imread(str(tmp_path / entrada["file"])).shape == (640, 480, 3)
    val = json.loads((tmp_path / "futbol_val.json").read_text())
    assert [i["file_name"] for i in val["images"]] == ["img/partido.jpg"]  # apartada para medir
    assert val["annotations"][0]["bbox"] == [240.0, 160.0, 120.0, 160.0]
    citas = (tmp_path / "ATRIBUCION.csv").read_text().splitlines()
    assert len(citas) == 1 + 2


def test_de_coco_solo_las_licencias_pedidas():
    imagenes = [{"id": i, "license": i} for i in range(1, 9)]
    assert [i["id"] for i in only_licensed(imagenes, {4, 7, 8})] == [4, 7, 8]
    assert only_licensed(imagenes, set()) == imagenes
