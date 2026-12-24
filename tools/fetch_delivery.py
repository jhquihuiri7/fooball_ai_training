"""Baja del bucket el modelo que se entrega y las fotos con las que se mide (ML-35).

    GOOGLE_TOKEN=… python tools/fetch_delivery.py entregas/players-v0.json descarga

La entrega dice qué entrenamiento es (`corrida`), con qué datos (`datos`) y el sha256 de los dos
ficheros: si no cuadra, falla. El token sale de la variable de entorno y nunca se escribe. Deja
`descarga/best.pt` y `descarga/medir/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = os.environ.get("FAI_BUCKET", "zero101-entrenamiento")
TIMEOUT_S = 60
CHUNK = 1 << 20


def download(name: str, sha256: str, destination: Path, token: str) -> None:
    """Un objeto del bucket, comprobado. Uno que no cuadra no se queda en el disco."""
    objeto = urllib.parse.quote(name, safe="")
    pedido = urllib.request.Request(  # noqa: S310 - la dirección es fija y https
        f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{objeto}?alt=media",
        headers={"Authorization": f"Bearer {token}"},
    )
    resumen = hashlib.sha256()
    with (
        urllib.request.urlopen(pedido, timeout=TIMEOUT_S) as r,  # noqa: S310
        destination.open("wb") as f,
    ):
        while trozo := r.read(CHUNK):
            resumen.update(trozo)
            f.write(trozo)
    if resumen.hexdigest() != sha256:
        destination.unlink()
        msg = f"{name}: el sha256 es {resumen.hexdigest()} y la entrega dice {sha256}"
        raise SystemExit(msg)


def main(argv: list[str]) -> int:
    entrega, destino = json.loads(Path(argv[0]).read_text()), Path(argv[1])
    token = os.environ["GOOGLE_TOKEN"]
    destino.mkdir(parents=True, exist_ok=True)
    corrida, datos = entrega["corrida"], entrega["datos"]
    download(f"salida/{corrida}/best.pt", entrega["best_sha256"], destino / "best.pt", token)
    fotos = destino / "medir.tar"
    download(f"datos/{datos}/medir.tar", entrega["medir_sha256"], fotos, token)
    with tarfile.open(fotos) as t:
        t.extractall(destino, filter="data")
    fotos.unlink()
    print(f"listo: {corrida} y las fotos de {datos}, comprobados")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
