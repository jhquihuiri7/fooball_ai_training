"""Lo que `tools/vertex.sh` le pide a Vertex AI (ML-59, ADR 0002 §3).

    python tools/vertex_job.py ejecucion <nombre>     # «20261104-153000-<nombre>», en UTC
    python tools/vertex_job.py trabajo --ejecucion … --commit … --ref-url … --ref-rev … \
        [--gpu l4|a100] [--dataset datasets/<nombre>/<version>] --orden '<orden>'

`trabajo` imprime el `CustomJobSpec` en JSON, que también es YAML, para
`gcloud ai custom-jobs create --config`. El bucket y la cuenta de servicio salen de
FAI_GCS_BUCKET y FAI_VERTEX_SA, y los opcionales de FAI_VERTEX_HORAS, DISK_GB y
FAI_VERTEX_IMAGE. Está aparte del shell por lo mismo que `runpod_pod.py`: se prueba sin red,
y si Vertex rechaza el pedido se ve de un vistazo qué se le pidió. Solo usa la biblioteca
estándar, así que `vertex.sh` lo lanza con el `python` que haya en la máquina.

El trabajo corre `tools/runpod_bootstrap.sh`, que va dentro del pedido: la imagen no trae el
repo, y el arranque es el que lo baja. No hay clave en ningún sitio: el trabajo usa la cuenta de
servicio, y el arranque lo detecta por la ausencia de GOOGLE_APPLICATION_CREDENTIALS_JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Mapping

MAQUINAS: Final = {
    "l4": ("g2-standard-8", "NVIDIA_L4"),
    "a100": ("a2-highgpu-1g", "NVIDIA_TESLA_A100"),
}
"""GPU → (tipo de máquina, acelerador), con una GPU por trabajo. L4 tiene 24 GB, como la RTX
4090 del pod; la A100 tiene 40 GB y es para lo que no quepa, previsiblemente el maestro sobre
teselas de 1280 (ADR 0002 §3, enmienda). Cada una pide su cuota de entrenamiento
personalizado en la región."""

GPU_POR_DEFECTO: Final = "l4"
"""La de la enmienda del ADR 0002 §3."""

IMAGEN: Final = (
    "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310"
    "@sha256:db53e742b58d126fae7ca6fdb62997d71acdb1e0d13df5e267fa633f9c2fc40f"
)
"""La imagen de entrenamiento de PyTorch con GPU de Vertex, fijada por digest: la de la
etiqueta `latest` el 2026-11-04, leída del registro. Solo aporta el sistema, CUDA para el
controlador y las herramientas: su torch no se usa, porque `uv sync` pone el del lock y su
propio Python, igual que en el pod."""

DISCO_GB: Final = 200
"""Disco de arranque, en GB. Sin volumen de red, ahí caben la caché de uv con torch (pasa de
10 GB), el dataset y la salida."""

HORAS: Final = 24
"""Tope del trabajo, en horas: si algo se cuelga, Vertex lo para y deja de cobrar."""

HORAS_MAXIMAS: Final = 168
"""Tope que admite Vertex en un trabajo personalizado: 7 días."""

SEGUNDOS_POR_HORA: Final = 3600
"""Para pasar el tope a la duración que pide `scheduling.timeout`."""

RUNS: Final = "runs"
"""Carpeta del bucket con las salidas de los entrenamientos (docs/DATOS.md)."""

CODIGO: Final = "codigo"
"""Subcarpeta de la ejecución con los dos `git bundle`."""

NOMBRE_VALIDO: Final = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
"""El nombre de una ejecución: va en una ruta del bucket y en el nombre visible del trabajo."""

RUTA_VALIDA: Final = re.compile(r"[A-Za-z0-9._/-]+")
"""Una ruta del bucket, como la acepta `runpod.sh`."""

ARRANQUE: Final = Path(__file__).with_name("runpod_bootstrap.sh")
"""El arranque que corre el trabajo."""


@dataclass(frozen=True)
class Pedido:
    """Lo que hace falta para pedir un trabajo."""

    bucket: str
    cuenta: str
    ejecucion: str
    commit: str
    ref_url: str
    ref_rev: str
    orden: str
    gpu: str = GPU_POR_DEFECTO
    dataset: str = ""
    horas: int = HORAS
    disco_gb: int = DISCO_GB
    imagen: str = IMAGEN


def maquina(gpu: str) -> tuple[str, str]:
    """El tipo de máquina y el acelerador de una GPU."""
    if gpu not in MAQUINAS:
        msg = f"la GPU es {' o '.join(MAQUINAS)}, no «{gpu}»"
        raise ValueError(msg)
    return MAQUINAS[gpu]


def ejecucion(nombre: str, ahora: datetime) -> str:
    """El id de una ejecución, `<fecha>-<nombre>` en UTC: su carpeta en `runs/`."""
    if not NOMBRE_VALIDO.fullmatch(nombre):
        msg = f"el nombre va en minúsculas, cifras y guiones, hasta 40, no «{nombre}»"
        raise ValueError(msg)
    return f"{ahora.astimezone(UTC):%Y%m%d-%H%M%S}-{nombre}"


def uri_de_ejecucion(bucket: str, id_ejecucion: str) -> str:
    """Donde quedan el código y la salida de una ejecución."""
    return f"gs://{bucket}/{RUNS}/{id_ejecucion}"


def _validar(p: Pedido) -> None:
    if not p.bucket or p.bucket.startswith("gs://"):
        msg = f"FAI_GCS_BUCKET es el nombre del bucket, sin gs://, no «{p.bucket}»"
        raise ValueError(msg)
    if "@" not in p.cuenta:
        msg = f"FAI_VERTEX_SA es el correo de la cuenta de servicio, no «{p.cuenta}»"
        raise ValueError(msg)
    if p.dataset and not RUTA_VALIDA.fullmatch(p.dataset):
        msg = f"el dataset es una ruta del bucket, p. ej. datasets/jugadores/v1, no «{p.dataset}»"
        raise ValueError(msg)
    if not p.orden.strip():
        msg = "la orden está vacía: un trabajo sin orden solo arrancaría y se apagaría"
        raise ValueError(msg)
    if not 0 < p.horas <= HORAS_MAXIMAS:
        msg = f"FAI_VERTEX_HORAS va de 1 a {HORAS_MAXIMAS}, no {p.horas}"
        raise ValueError(msg)
    if p.disco_gb <= 0:
        msg = f"DISK_GB tiene que ser mayor que cero, no {p.disco_gb}"
        raise ValueError(msg)


def trabajo(p: Pedido, arranque: str) -> dict[str, object]:
    """El `CustomJobSpec` de un pedido, con el texto del arranque dentro."""
    _validar(p)
    tipo, acelerador = maquina(p.gpu)
    uri = uri_de_ejecucion(p.bucket, p.ejecucion)
    entorno = {
        "FAI_GCS_BUCKET": p.bucket,
        "FAI_TRAINING_SRC": f"{uri}/{CODIGO}/training.bundle",
        "FAI_REF_SRC": f"{uri}/{CODIGO}/football-ai.bundle",
        "FAI_REF_URL": p.ref_url,
        "FAI_REF_REV": p.ref_rev,
        "FAI_RUN_URI": uri,
    }
    argumentos = [p.commit, *([p.dataset] if p.dataset else []), "--", p.orden]
    return {
        "workerPoolSpecs": [
            {
                "machineSpec": {
                    "machineType": tipo,
                    "acceleratorType": acelerador,
                    "acceleratorCount": 1,
                },
                "replicaCount": 1,
                "diskSpec": {"bootDiskSizeGb": p.disco_gb},
                "containerSpec": {
                    "imageUri": p.imagen,
                    # `bash -c <texto> <$0> <$1…>`: el arranque va entero, sin CR de Windows,
                    # y los argumentos de Vertex le llegan como los de la línea de órdenes.
                    "command": ["bash", "-c", arranque.replace("\r\n", "\n"), "arranque"],
                    "args": argumentos,
                    "env": [{"name": nombre, "value": valor} for nombre, valor in entorno.items()],
                },
            }
        ],
        "serviceAccount": p.cuenta,
        "scheduling": {"timeout": f"{p.horas * SEGUNDOS_POR_HORA}s"},
    }


def _entero(entorno: Mapping[str, str], variable: str, defecto: int) -> int:
    texto = entorno.get(variable, str(defecto))
    if not texto.isdigit():
        msg = f"{variable} tiene que ser un número entero, no «{texto}»"
        raise ValueError(msg)
    return int(texto)


def pedido_desde(argumentos: argparse.Namespace, entorno: Mapping[str, str]) -> Pedido:
    """El pedido con lo que llega por la línea de órdenes y por el entorno."""
    return Pedido(
        bucket=entorno.get("FAI_GCS_BUCKET", ""),
        cuenta=entorno.get("FAI_VERTEX_SA", ""),
        ejecucion=argumentos.ejecucion,
        commit=argumentos.commit,
        ref_url=argumentos.ref_url,
        ref_rev=argumentos.ref_rev,
        orden=argumentos.orden,
        gpu=argumentos.gpu,
        dataset=argumentos.dataset,
        horas=_entero(entorno, "FAI_VERTEX_HORAS", HORAS),
        disco_gb=_entero(entorno, "DISK_GB", DISCO_GB),
        imagen=entorno.get("FAI_VERTEX_IMAGE", IMAGEN),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vertex_job.py")
    ordenes = parser.add_subparsers(dest="orden_cli", required=True)
    uno = ordenes.add_parser("ejecucion")
    uno.add_argument("nombre")
    otro = ordenes.add_parser("trabajo")
    otro.add_argument("--ejecucion", required=True)
    otro.add_argument("--commit", required=True)
    otro.add_argument("--ref-url", required=True)
    otro.add_argument("--ref-rev", required=True)
    otro.add_argument("--orden", required=True)
    otro.add_argument("--gpu", default=GPU_POR_DEFECTO)
    otro.add_argument("--dataset", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    argumentos = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if argumentos.orden_cli == "ejecucion":
            print(ejecucion(argumentos.nombre, datetime.now(UTC)))
        else:
            pedido = pedido_desde(argumentos, os.environ)
            print(json.dumps(trabajo(pedido, ARRANQUE.read_text(encoding="utf-8")), indent=2))
    except ValueError as error:
        sys.stderr.write(f"{error}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
