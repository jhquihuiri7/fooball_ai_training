"""La descarga del modelo que se entrega: comprobada y sin enseñar el token (ML-35)."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile

import pytest

from tools import fetch_delivery


@pytest.fixture
def bucket(monkeypatch, tmp_path):
    foto = b"una foto"
    bulto = io.BytesIO()
    with tarfile.open(fileobj=bulto, mode="w") as t:
        info = tarfile.TarInfo("medir/img/a.jpg")
        info.size = len(foto)
        t.addfile(info, io.BytesIO(foto))
    objetos = {"salida%2Fv0%2Fbest.pt": b"pesos", "datos%2Fv1%2Fmedir.tar": bulto.getvalue()}
    pedidos = []

    def abrir(pedido, timeout):
        pedidos.append((pedido.full_url, pedido.get_header("Authorization"), timeout))
        return io.BytesIO(next(v for k, v in objetos.items() if f"/{k}?" in pedido.full_url))

    monkeypatch.setattr(fetch_delivery.urllib.request, "urlopen", abrir)
    monkeypatch.setenv("GOOGLE_TOKEN", "el-token")
    entrega = {
        "corrida": "v0",
        "datos": "v1",
        "best_sha256": hashlib.sha256(b"pesos").hexdigest(),
        "medir_sha256": hashlib.sha256(objetos["datos%2Fv1%2Fmedir.tar"]).hexdigest(),
    }
    ruta = tmp_path / "entrega.json"
    ruta.write_text(json.dumps(entrega))
    return ruta, entrega, pedidos


def test_baja_los_dos_ficheros_con_el_token_y_abre_las_fotos(bucket, tmp_path, capsys):
    ruta, _, pedidos = bucket
    assert fetch_delivery.main([str(ruta), str(tmp_path / "d")]) == 0
    assert (tmp_path / "d" / "best.pt").read_bytes() == b"pesos"
    assert (tmp_path / "d" / "medir" / "img" / "a.jpg").read_bytes() == b"una foto"
    assert all(u.startswith("https://storage.googleapis.com/") for u, _, _ in pedidos)
    assert {a for _, a, _ in pedidos} == {"Bearer el-token"}
    assert "el-token" not in capsys.readouterr().out


def test_un_fichero_que_no_cuadra_no_se_queda(bucket, tmp_path):
    ruta, entrega, _ = bucket
    ruta.write_text(json.dumps({**entrega, "best_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="la entrega dice 0000") as fallo:
        fetch_delivery.main([str(ruta), str(tmp_path / "d")])
    assert "el-token" not in str(fallo.value)
    assert not (tmp_path / "d" / "best.pt").exists()
