"""Las pseudoetiquetas de players-v0 (ML-60, ADR 0037 del repo de detección).

El detector falso «ve» los rectángulos blancos de la tesela que recibe y devuelve una caja que
los encierra. Así, un fallo del teselado, de la escala, del volteo o de la vuelta a nativo
mueve la caja o la duplica, y los tests lo ven.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("libs.vision.postprocess", reason="la decodificación es la de la referencia")

from ftrain.constants import (
    PLAYER_CLASSES,
    PSEUDO_ACCEPT_SCORE,
    RFDETR_SMALL_CLASSES,
    RFDETR_SMALL_INPUT_PX,
    RFDETR_SMALL_MEAN,
    RFDETR_SMALL_SHA256,
    RFDETR_SMALL_STD,
)
from ftrain.labels import Box, FrameRef, LabelSet, Source, from_coco, to_coco
from ftrain.players.pseudolabel import (
    decode,
    detect_frame,
    is_target,
    match_of,
    pseudolabel,
    report,
)
from tools.pseudolabel import comprobar_modelo, frames_de, main

REGISTRO = Path(__file__).resolve().parents[2] / "football-ai" / "models" / "registry.yaml"
TOLERANCIA_PX = 4.0
"""Lo que puede moverse una caja vista a escala 0,25: un píxel de la escala son cuatro nativos."""


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class DetectorFalso:
    """Encierra los píxeles blancos de la tesela en una caja, con la clase y la confianza que
    se le pidan. El relleno gris de las teselas de borde no cuenta. La segunda query va vacía."""

    def __init__(self, clase: str = "player", confianza: float = 0.9) -> None:
        self.columna = RFDETR_SMALL_CLASSES.index(clase)
        self.logit = _logit(confianza)

    def __call__(self, tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lado = RFDETR_SMALL_INPUT_PX
        assert tile.shape == (lado, lado, 3)
        assert tile.dtype == np.uint8
        cajas = np.zeros((2, 4), np.float32)
        logits = np.full((2, len(RFDETR_SMALL_CLASSES)), -9.0, np.float32)
        ys, xs = np.nonzero(tile.min(axis=2) > 200)
        if len(xs):
            x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            cajas[0] = [
                (x1 + x2) / 2 / lado,
                (y1 + y2) / 2 / lado,
                (x2 - x1) / lado,
                (y2 - y1) / lado,
            ]
            logits[0, self.columna] = self.logit
        return cajas, logits


def _frame(ancho: int, alto: int, *rectangulos: tuple[int, int, int, int]) -> np.ndarray:
    imagen = np.zeros((alto, ancho, 3), np.uint8)
    for x1, y1, x2, y2 in rectangulos:
        imagen[y1:y2, x1:x2] = 255
    return imagen


def test_decode_es_el_de_la_referencia():
    logits = np.full((1, 5), -9.0, np.float32)
    logits[0, RFDETR_SMALL_CLASSES.index("player")] = _logit(0.8)

    xyxy, confianza, columna = decode(np.array([[0.5, 0.5, 0.25, 0.5]], np.float32), logits)

    np.testing.assert_allclose(xyxy, [[192, 128, 320, 384]])
    assert confianza[0] == pytest.approx(0.8, abs=1e-5)
    assert RFDETR_SMALL_CLASSES[columna[0]] == "player"


def test_una_caja_partida_por_teselas_sale_entera_y_una_sola_vez():
    """El rectángulo cruza el borde x=512 de la primera tesela: ahí está cortado y se descarta;
    la tesela solapada lo ve entero, y las tres escalas y los volteos se funden en una caja."""
    verdad = (480, 100, 560, 260)
    cajas, confianzas, clases = detect_frame(_frame(1600, 700, verdad), DetectorFalso())

    assert len(cajas) == 1
    np.testing.assert_allclose(cajas[0], verdad, atol=TOLERANCIA_PX)
    assert PLAYER_CLASSES[clases[0]] == "player"
    assert confianzas[0] == pytest.approx(0.9, abs=1e-5)


def test_un_jugador_cercano_mas_alto_que_la_tesela_lo_ven_las_escalas_menores():
    verdad = (600, 200, 900, 800)  # 300x600: no cabe entero en ninguna tesela nativa de 512
    cajas, _, _ = detect_frame(_frame(1600, 1100, verdad), DetectorFalso())

    assert len(cajas) == 1
    np.testing.assert_allclose(cajas[0], verdad, atol=TOLERANCIA_PX)
    solo_nativa, _, _ = detect_frame(_frame(1600, 1100, verdad), DetectorFalso(), scales=(1.0,))
    assert len(solo_nativa) == 0


@pytest.mark.parametrize("clase", ["ball", "unused"])
def test_el_balon_y_la_quinta_clase_se_descartan(clase):
    cajas, _, _ = detect_frame(_frame(1600, 700, (480, 100, 560, 260)), DetectorFalso(clase))

    assert len(cajas) == 0


def test_los_umbrales_reparten_entre_objetivo_ignorada_y_descartada():
    imagen = _frame(1200, 600, (300, 100, 360, 220))
    cajas = {
        p: pseudolabel("m1/right/0001.jpg", imagen, DetectorFalso(confianza=p))[1]
        for p in (0.9, 0.4, 0.1)
    }

    assert [is_target(b) for b in cajas[0.9]] == [True]
    assert [is_target(b) for b in cajas[0.4]] == [False]
    assert cajas[0.1] == []
    assert cajas[0.9][0].source is Source.AUTO
    assert cajas[0.4][0].confidence == pytest.approx(0.4, abs=1e-4)
    humana = Box("m1/right/0001.jpg", "player", 0, 0, 10, 20)
    assert is_target(humana)
    assert not is_target(Box("f", "player", 0, 0, 1, 1, source=Source.AUTO, confidence=None))
    assert PSEUDO_ACCEPT_SCORE == 0.5


def test_el_coco_canonico_conserva_fuente_y_confianza():
    frame, cajas = pseudolabel(
        "m1/left/0007.jpg", _frame(1200, 600, (300, 100, 360, 220)), DetectorFalso(), sha256="ab"
    )
    vuelta = from_coco(json.loads(json.dumps(to_coco(LabelSet([frame], cajas)))))

    assert vuelta.frames == [frame]
    assert vuelta.boxes == cajas
    assert (frame.width, frame.height) == (1200, 600)


def test_el_informe_cuenta_por_partido_clase_y_banda():
    def caja(fichero: str, clase: str, confianza: float) -> Box:
        return Box(fichero, clase, 0, 0, 10, 20, source=Source.AUTO, confidence=confianza)

    etiquetas = LabelSet(
        [FrameRef("m1/left/1.jpg", 600, 600), FrameRef("m2/right/1.jpg", 600, 600)],
        [
            caja("m1/left/1.jpg", "player", 0.9),
            caja("m1/left/1.jpg", "referee", 0.3),
            caja("m2/right/1.jpg", "goalkeeper", 0.7),
        ],
    )

    informe = report(etiquetas, banda=lambda b: 0 if b.cls == "player" else 1)

    assert match_of("m1/left/1.jpg") == "m1"
    assert informe["m1"]["frames"] == 1
    assert informe["m1"]["accepted"] == {"player": 1}
    assert informe["m1"]["ignored"] == {"referee": 1}
    assert informe["m1"]["by_band"] == {
        "0": {"accepted": 1, "ignored": 0},
        "1": {"accepted": 0, "ignored": 1},
    }
    assert informe["m2"]["accepted"] == {"goalkeeper": 1}


@pytest.mark.skipif(not REGISTRO.is_file(), reason="sin la copia de football-ai al lado")
def test_las_constantes_son_las_de_la_ficha_de_rfdetr_small():
    yaml = pytest.importorskip("yaml")
    ficha = yaml.safe_load(REGISTRO.read_text(encoding="utf-8"))["models"]["rfdetr-small"]

    assert ficha["artifacts"]["onnx"]["sha256"] == RFDETR_SMALL_SHA256
    assert tuple(ficha["classes"]) == RFDETR_SMALL_CLASSES
    assert ficha["input"]["shape"] == [1, 3, RFDETR_SMALL_INPUT_PX, RFDETR_SMALL_INPUT_PX]
    assert ficha["input"]["color"] == "RGB"
    assert tuple(ficha["input"]["mean"]) == RFDETR_SMALL_MEAN
    assert tuple(ficha["input"]["std"]) == RFDETR_SMALL_STD
    assert [s["name"] for s in ficha["outputs"]] == ["dets", "labels"]


def test_la_herramienta_se_niega_con_otro_modelo(tmp_path, capsys):
    otro = tmp_path / "otro.onnx"
    otro.write_bytes(b"no es rfdetr-small")
    (tmp_path / "frames").mkdir()

    assert "no es el rfdetr-small" in (comprobar_modelo(otro) or "")
    assert "no existe" in (comprobar_modelo(tmp_path / "nada.onnx") or "")
    argumentos = ["--frames", str(tmp_path / "frames"), "--model", str(otro)]
    assert main([*argumentos, "--out", str(tmp_path / "out")]) == 1
    assert "no es el rfdetr-small" in capsys.readouterr().err


def test_los_frames_se_leen_en_orden_estable_y_con_limite(tmp_path):
    for ruta in ("m2/left/0002.jpg", "m1/right/0001.png", "m1/left/0003.JPG", "m1/notas.txt"):
        (tmp_path / ruta).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / ruta).write_bytes(b"")

    nombres = [p.relative_to(tmp_path).as_posix() for p in frames_de(tmp_path, None)]

    assert nombres == ["m1/left/0003.JPG", "m1/right/0001.png", "m2/left/0002.jpg"]
    assert len(frames_de(tmp_path, 2)) == 2
