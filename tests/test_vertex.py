"""Tests de `tools/vertex_job.py` y de los scripts del trabajo de Vertex AI (ML-59).

Sin red ni Vertex: el `CustomJobSpec` que se pide por GPU, sus validaciones, el id de la
ejecución y que ninguna clave entre en el pedido. De los scripts de shell, que bash los lea,
que el arranque acepte la orden detrás de `--` y que vertex.sh no toque la clave de GCS.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from tools.vertex_job import (
    ARRANQUE,
    GPU_POR_DEFECTO,
    HORAS,
    IMAGEN,
    Pedido,
    ejecucion,
    main,
    maquina,
    trabajo,
    uri_de_ejecucion,
)

RAIZ = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
ARRANQUE_FALSO = "echo arranque\r\necho fin\r\n"
SA = "fai-entreno@proyecto.iam.gserviceaccount.com"


def _pedido(**cambios: object) -> Pedido:
    base: dict[str, object] = {
        "bucket": "fai-campania",
        "cuenta": SA,
        "ejecucion": "20261104-153000-prueba",
        "commit": "a" * 40,
        "ref_url": "https://github.com/jhquihuiri7/fooball_ai_streaming",
        "ref_rev": "b" * 40,
        "orden": "uv run python -c 'import torch'",
    }
    base.update(cambios)
    return Pedido(**base)  # type: ignore[arg-type]


def _contenedor(spec: dict[str, object]) -> dict[str, object]:
    return spec["workerPoolSpecs"][0]["containerSpec"]  # type: ignore[index,return-value]


def test_por_defecto_una_l4_en_g2_standard_8():
    spec = trabajo(_pedido(), ARRANQUE_FALSO)
    maquina_pedida = spec["workerPoolSpecs"][0]["machineSpec"]  # type: ignore[index]

    assert GPU_POR_DEFECTO == "l4"
    assert maquina_pedida == {
        "machineType": "g2-standard-8",
        "acceleratorType": "NVIDIA_L4",
        "acceleratorCount": 1,
    }
    assert spec["workerPoolSpecs"][0]["replicaCount"] == 1  # type: ignore[index]
    assert spec["serviceAccount"] == SA
    assert spec["scheduling"] == {"timeout": f"{HORAS * 3600}s"}


def test_la_a100_para_lo_que_no_cabe_y_una_gpu_desconocida_falla():
    assert maquina("a100") == ("a2-highgpu-1g", "NVIDIA_TESLA_A100")
    with pytest.raises(ValueError, match="l4 o a100"):
        maquina("h100")
    with pytest.raises(ValueError, match="l4 o a100"):
        trabajo(_pedido(gpu="4090"), ARRANQUE_FALSO)


def test_la_imagen_va_fijada_por_digest():
    assert "@sha256:" in IMAGEN
    assert _contenedor(trabajo(_pedido(), ARRANQUE_FALSO))["imageUri"] == IMAGEN


def test_el_arranque_va_dentro_sin_cr_y_los_argumentos_detras():
    contenedor = _contenedor(trabajo(_pedido(dataset="datasets/jugadores/v1"), ARRANQUE_FALSO))

    assert contenedor["command"] == ["bash", "-c", "echo arranque\necho fin\n", "arranque"]
    assert contenedor["args"] == [
        "a" * 40,
        "datasets/jugadores/v1",
        "--",
        "uv run python -c 'import torch'",
    ]
    sin_dataset = _contenedor(trabajo(_pedido(), ARRANQUE_FALSO))
    assert sin_dataset["args"] == ["a" * 40, "--", "uv run python -c 'import torch'"]


def test_el_codigo_llega_por_gcs_y_la_salida_vuelve_a_runs():
    entorno = {
        variable["name"]: variable["value"]
        for variable in _contenedor(trabajo(_pedido(), ARRANQUE_FALSO))["env"]  # type: ignore[attr-defined]
    }
    uri = "gs://fai-campania/runs/20261104-153000-prueba"

    assert uri_de_ejecucion("fai-campania", "20261104-153000-prueba") == uri
    assert entorno["FAI_TRAINING_SRC"] == f"{uri}/codigo/training.bundle"
    assert entorno["FAI_REF_SRC"] == f"{uri}/codigo/football-ai.bundle"
    assert entorno["FAI_RUN_URI"] == uri
    assert entorno["FAI_REF_REV"] == "b" * 40
    assert entorno["FAI_GCS_BUCKET"] == "fai-campania"


def test_ninguna_clave_entra_en_el_pedido():
    """El trabajo usa su cuenta de servicio: ni la variable de la clave ni su contenido."""
    spec = trabajo(_pedido(), ARRANQUE_FALSO)
    nombres = [variable["name"] for variable in _contenedor(spec)["env"]]  # type: ignore[attr-defined]

    assert not [nombre for nombre in nombres if nombre.startswith("GOOGLE_APPLICATION")]
    assert "private_key" not in json.dumps(spec)


@pytest.mark.parametrize(
    ("cambio", "mensaje"),
    [
        ({"bucket": "gs://fai-campania"}, "FAI_GCS_BUCKET"),
        ({"bucket": ""}, "FAI_GCS_BUCKET"),
        ({"cuenta": ""}, "FAI_VERTEX_SA"),
        ({"dataset": "datasets/x; rm -rf /"}, "dataset"),
        ({"orden": "  "}, "orden"),
        ({"horas": 0}, "FAI_VERTEX_HORAS"),
        ({"horas": 169}, "FAI_VERTEX_HORAS"),
        ({"disco_gb": 0}, "DISK_GB"),
    ],
)
def test_lo_que_no_vale_falla_nombrando_que(cambio, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        trabajo(_pedido(**cambio), ARRANQUE_FALSO)


def test_la_ejecucion_es_fecha_utc_y_nombre():
    hora_local = datetime(2026, 11, 4, 9, 30, 0, tzinfo=timezone(timedelta(hours=-6)))

    assert ejecucion("maestro-v1", hora_local) == "20261104-153000-maestro-v1"
    for malo in ("Maestro", "-x", "con espacio", "a" * 41, ""):
        with pytest.raises(ValueError, match="minúsculas"):
            ejecucion(malo, datetime.now(UTC))


def test_main_imprime_el_pedido_desde_el_entorno(monkeypatch, capsys):
    monkeypatch.setenv("FAI_GCS_BUCKET", "fai-campania")
    monkeypatch.setenv("FAI_VERTEX_SA", SA)
    monkeypatch.setenv("FAI_VERTEX_HORAS", "6")
    argumentos = ["trabajo", "--gpu", "a100", "--ejecucion", "20261104-153000-maestro"]
    argumentos += ["--commit", "c" * 40, "--ref-url", "https://x", "--ref-rev", "d" * 40]
    argumentos += ["--orden", "uv run python tools/train_master.py"]

    assert main(argumentos) == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["workerPoolSpecs"][0]["machineSpec"]["machineType"] == "a2-highgpu-1g"
    assert spec["scheduling"] == {"timeout": "21600s"}
    assert spec["workerPoolSpecs"][0]["containerSpec"]["command"][2] == ARRANQUE.read_text(
        encoding="utf-8"
    ).replace("\r\n", "\n")

    monkeypatch.setenv("FAI_VERTEX_HORAS", "muchas")
    assert main(argumentos) == 1
    assert "FAI_VERTEX_HORAS" in capsys.readouterr().err
    assert main(["ejecucion", "Mal Nombre"]) == 1


def test_vertex_sh_no_lee_la_clave_de_gcs():
    texto = (RAIZ / "tools" / "vertex.sh").read_text(encoding="utf-8")

    assert "$GOOGLE_APPLICATION_CREDENTIALS" not in texto
    assert "GOOGLE_APPLICATION_CREDENTIALS_JSON" not in texto


@pytest.mark.skipif(BASH is None, reason="sin bash en el PATH")
@pytest.mark.parametrize("script", ["vertex.sh", "_repos.sh"])
def test_bash_lee_los_scripts(script):
    # En bytes: en modo texto, Windows convertiría los saltos de línea en CRLF por el camino.
    texto = (RAIZ / "tools" / script).read_bytes()
    resultado = subprocess.run([BASH, "-n"], input=texto, capture_output=True, check=False)

    assert resultado.returncode == 0, resultado.stderr.decode("utf-8", "replace")


@pytest.mark.skipif(BASH is None, reason="sin bash en el PATH")
def test_el_arranque_rechaza_lo_que_sobra_antes_de_tocar_nada():
    """`<commit> <dataset> <otra cosa>` sin `--` es un error, antes de gcloud o del repo."""
    texto = (RAIZ / "tools" / "runpod_bootstrap.sh").read_bytes().replace(b"\r\n", b"\n")
    resultado = subprocess.run(
        [BASH, "-s", "--", "abc123", "datasets/x/v1", "sobra"],
        input=texto,
        capture_output=True,
        check=False,
        env={"PATH": "", "FAI_GCS_BUCKET": "fai-campania"},
    )

    assert resultado.returncode == 2
    assert "detrás de --" in resultado.stderr.decode("utf-8", "replace")
