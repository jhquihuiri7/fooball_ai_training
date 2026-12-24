"""La entrega del detector de jugadores y sus puertas (ML-35)."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from ftrain.constants import CENTERNET_STRIDE, PLAYER_INPUT_H, PLAYER_INPUT_W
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


def _mapas(cajas: list[tuple[int, int, int, int]]) -> dict[str, np.ndarray]:
    """Lo que daría el modelo si viera estas cajas (xywh, en píxeles de la entrada)."""
    h, w = PLAYER_INPUT_H // CENTERNET_STRIDE, PLAYER_INPUT_W // CENTERNET_STRIDE
    mapas = {
        k: np.zeros((1, c, h, w), np.float32)
        for k, c in (("heatmap", 3), ("size", 2), ("offset", 2))
    }
    for x, y, ancho, alto in cajas:
        cx, cy = (x + ancho / 2) / CENTERNET_STRIDE, (y + alto / 2) / CENTERNET_STRIDE
        celda = (0, slice(None), int(cy), int(cx))
        mapas["heatmap"][0, 1, int(cy), int(cx)] = 0.9
        mapas["size"][celda] = (ancho / CENTERNET_STRIDE, alto / CENTERNET_STRIDE)
        mapas["offset"][celda] = (cx - int(cx), cy - int(cy))
    return mapas


@pytest.fixture
def medir(tmp_path):
    """Fotos de 960x288, que entran al doble, con una persona de 20x50 en cada una."""
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("faster_coco_eval")
    (tmp_path / "medir" / "img").mkdir(parents=True)
    for nombre, n in (("coco", 60), ("futbol", 2)):
        imagenes, cajas = [], []
        for i in range(1, n + 1):
            fichero = f"img/{nombre}-{i}.jpg"
            cv2.imwrite(str(tmp_path / "medir" / fichero), np.full((288, 960, 3), i, np.uint8))
            imagenes.append({"id": i, "file_name": fichero, "width": 960, "height": 288})
            caja = {"bbox": [100, 100, 20, 50], "area": 1000, "iscrowd": 0, "category_id": 1}
            cajas.append({"id": i, "image_id": i, **caja})
        categorias = [{"id": 1, "name": "person"}]
        (tmp_path / "medir" / f"{nombre}.json").write_text(
            json.dumps({"images": imagenes, "annotations": cajas, "categories": categorias})
        )
    return tmp_path / "medir"


def test_se_mide_sobre_las_fotos_y_un_motor_que_ve_menos_no_pasa(medir):
    from tools.deliver_players import measure  # noqa: PLC0415

    bien, nada = _mapas([(200, 200, 40, 100)]), _mapas([])
    vistas = {"n": 0}

    def ciego(_muestra):
        vistas["n"] += 1
        return nada if vistas["n"] <= 3 else bien

    motores = {"torch": lambda _: bien, "onnx": lambda _: bien, "coreml_cpu_only": lambda _: bien}
    informe, fallos = measure(medir, motores, "image")
    assert fallos == []
    assert informe["fotos"] == 62
    assert informe["ap"]["coco"]["torch"]["ap"] == pytest.approx(1.0)
    assert informe["umbrales"]["futbol"]["0.50"]["recall"] == 1.0
    assert informe["fp16"]["coreml_cpu_only"]["bandas"] == {
        "64-128 px": {"cajas": 62, "recall": 1.0, "baja": 0.0}
    }

    _, fallos = measure(medir, {**motores, "coreml_cpu_only": ciego}, "image")
    assert len(fallos) == 1
    assert "64-128 px: el recall baja 4.8 puntos" in fallos[0]

    # La persona mide 10 celdas de ancho: ahí 0,005 celdas no es nada, y en una vacía sí.
    lleno = {**bien, "size": np.where(bien["size"] > 0, bien["size"] + 0.005, 0)}
    assert measure(medir, {**motores, "onnx": lambda _: lleno}, "image")[1] == []
    corrido = {**bien, "size": bien["size"] + 0.005}
    (fallo,) = measure(medir, {**motores, "onnx": lambda _: corrido}, "image")[1]
    assert "torch y ONNX difieren en `size`" in fallo


def test_el_caso_para_la_app_lleva_su_foto_su_cita_y_lo_que_se_ve_en_ella(medir, tmp_path):
    from tools.deliver_players import write_case  # noqa: PLC0415

    # Solo en la segunda foto (gris 2) hay alguien.
    def ve(muestra):
        gris = int(muestra["image"][0, 0, 0])
        return _mapas([(200, 200, 40, 100)] if gris == 2 else [])

    pedido = {"foto": "futbol-2", "autor": "Ana Núñez", "pagina": "https://fotos.example/2"}
    write_case(medir, ve, tmp_path, pedido)
    caso = json.loads((tmp_path / "caso.json").read_text(encoding="utf-8"))
    assert caso == {**pedido, "cajas": [[200.0, 200.0, 240.0, 300.0, 0.9]]}
    assert (tmp_path / "caso.jpg").stat().st_size > 0
    with pytest.raises(ValueError, match="unpack"):
        write_case(medir, ve, tmp_path, {"foto": "futbol-9"})


@pytest.mark.skipif(sys.platform == "darwin", reason="en el Mac sí se mide Core ML")
def test_sin_mac_exporta_y_mide_pero_no_deja_ficha(medir, tmp_path):
    pytest.importorskip("coremltools")
    torch = pytest.importorskip("torch")
    from ftrain.players.plan_b import CenterNetMnv4  # noqa: PLC0415
    from tools.deliver_players import main  # noqa: PLC0415

    for nombre in ("coco", "futbol"):  # con una foto de cada basta: aquí la red va de verdad
        coco = json.loads((medir / f"{nombre}.json").read_text())
        recorte = {**coco, "images": coco["images"][:1], "annotations": coco["annotations"][:1]}
        (medir / f"{nombre}.json").write_text(json.dumps(recorte))
    torch.manual_seed(0)
    torch.save(CenterNetMnv4().state_dict(), tmp_path / "best.pt")
    salida = tmp_path / "dist"
    orden = ["--checkpoint", str(tmp_path / "best.pt"), "--medir", str(medir), "--out", str(salida)]
    orden += ["--caso", '{"foto": "futbol-1"}']
    assert main([*orden, "--version", "0.0.1", "--dataset", "v1"]) == 1
    informe = json.loads((salida / "informe.json").read_text())
    assert informe["no_pasa"] == ["sin un Mac no se mide Core ML"]
    assert set(informe["torch_onnx_max"]) == {"heatmap", "size", "offset"}
    assert (salida / "players-centernet-mnv4.onnx").exists()
    assert (salida / "players-centernet-mnv4.mlpackage.zip").exists()
    assert (salida / "vista.jpg").stat().st_size > 0
    assert not (salida / "registry.yaml").exists()
