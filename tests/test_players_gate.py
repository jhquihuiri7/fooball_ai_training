"""Las puertas del export de jugadores, sin modelo: solo cajas (ML-35)."""

from __future__ import annotations

from ftrain.eval.detection import Detection
from ftrain.players.gate import ByScore, Gate, band_label, band_of, truths_of


def _vista(foto: str, caja: tuple[float, ...], score: float = 0.9) -> Detection:
    return Detection(foto, "player", caja, score)


def test_las_bandas_van_de_los_lejanos_a_los_cercanos():
    assert [band_of(h) for h in (10, 32, 63, 64, 500)] == [0, 1, 1, 2, 3]
    assert [band_label(b) for b in range(4)] == ["0-32 px", "32-64 px", "64-128 px", "desde 128 px"]


def _puerta(perdidas: int, corrido: float = 0.0, n: int = 100) -> Gate:
    """`n` personas lejanas que torch ve todas y el otro motor, todas menos `perdidas`."""
    puerta = Gate()
    for i in range(n):
        foto = f"{i}.jpg"
        verdad = truths_of(foto, [[100, 100, 20, 28]], 1.0)
        otra = [_vista(foto, (100 + corrido, 100, 120 + corrido, 128))] if i >= perdidas else []
        puerta.add(verdad, [_vista(foto, (100, 100, 120, 128))], otra)
    return puerta


def test_perder_tres_puntos_en_una_banda_no_pasa_y_dos_si():
    assert _puerta(2).violations() == []
    (fallo,) = _puerta(3).violations()
    assert "0-32 px" in fallo
    assert "3.0 puntos" in fallo


def test_con_pocas_cajas_una_banda_no_decide():
    assert _puerta(1, n=20).violations() == []


def test_un_centro_que_se_mueve_no_pasa():
    assert _puerta(0, corrido=0.8).violations() == []
    (fallo,) = _puerta(0, corrido=1.5).violations()
    assert "1.50 px" in fallo


def test_lo_que_la_app_no_usaria_no_cuenta_y_no_ver_nada_no_pasa():
    puerta = Gate()
    flojas = [_vista("a", (0, 0, 20, 28), score=0.2)]
    puerta.add(truths_of("a", [[0, 0, 20, 28]], 1.0), flojas, flojas)
    assert puerta.report()["bandas"]["0-32 px"]["recall"] == 0
    assert puerta.violations() == ["no hay ninguna caja que comparar"]


def test_pedir_mas_confianza_quita_inventos_y_tambien_gente():
    # Una persona lejana vista a 0,22, una cercana a 0,9 y un invento a 0,28.
    cuenta = ByScore()
    verdad = truths_of("a", [[0, 0, 20, 40], [300, 0, 60, 200]], 1.0)
    vistas = [((0, 0, 20, 40), 0.22), ((300, 0, 360, 200), 0.9), ((600, 0, 640, 90), 0.28)]
    cuenta.add(verdad, [_vista("a", caja, score) for caja, score in vistas])
    dicho = cuenta.report()
    assert dicho["0.20"] == {"recall": 1.0, "recall_lejos": 1.0, "precision": 0.6667}
    assert dicho["0.25"] == {"recall": 0.5, "recall_lejos": 0.0, "precision": 0.5}
    assert dicho["0.30"] == {"recall": 0.5, "recall_lejos": 0.0, "precision": 1.0}
