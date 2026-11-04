"""Las pseudoetiquetas de players-v0 con rfdetr-small (ML-60, ADR 0037 del repo de detección).

    uv run python tools/pseudolabel.py --frames frames/v1 --model rfdetr-small.onnx \\
        --out labels/players-v0/v1 [--limit 50]

`--frames` son los frames dispersos de ML-20, con la ruta `<partido>/<lado>/<frame>.jpg`. El
modelo es `rfdetr-small.onnx` y se comprueba su sha256 contra el de su ficha: con otro
fichero, la herramienta se niega. Escribe en `--out`:
- `labels.json`, el COCO extendido canónico (ML-22), con fuente `auto` y la confianza de cada
  caja;
- `informe.json`, con los frames y las cajas aceptadas e ignoradas por partido y clase.

Lo que va a GCS (`labels/players-v0/<versión>/`) se sube aparte, como versión inmutable
(`docs/DATOS.md`). En un trabajo de Vertex, `--out "$FAI_RUN_DIR"` lo deja en `runs/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ftrain.constants import (
    RFDETR_SMALL_INPUT_PX,
    RFDETR_SMALL_MEAN,
    RFDETR_SMALL_SHA256,
    RFDETR_SMALL_STD,
)
from ftrain.labels import LabelSet, to_coco
from ftrain.players.pseudolabel import pseudolabel, report
from ftrain.storage import sha256_of

EXTENSIONES = (".jpg", ".jpeg", ".png")
"""Los frames que se leen: los JPEG de ML-20, y PNG para pruebas."""

CADA = 50
"""Cada cuántos frames se imprime el avance."""

SALIDAS = ("dets", "labels")
"""Los nombres de sus salidas en su ficha: las cajas cxcywh normalizadas y los logits."""


class OnnxDetector:
    """rfdetr-small en onnxruntime, con el preproceso de su ficha: RGB, 0-1, media y desviación
    de ImageNet, NCHW de 1x3x512x512. En GPU si onnxruntime la tiene; si no, en CPU."""

    def __init__(self, ruta: Path) -> None:
        import onnxruntime as ort  # noqa: PLC0415 — solo la herramienta lo necesita

        disponibles = ort.get_available_providers()
        proveedores = [p for p in ("CUDAExecutionProvider",) if p in disponibles]
        self._sesion = ort.InferenceSession(
            str(ruta), providers=[*proveedores, "CPUExecutionProvider"]
        )
        self._entrada = self._sesion.get_inputs()[0].name
        self._media = np.array(RFDETR_SMALL_MEAN, dtype=np.float32)
        self._desviacion = np.array(RFDETR_SMALL_STD, dtype=np.float32)
        print(f"onnxruntime: {self._sesion.get_providers()[0]}")

    def __call__(self, tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        normalizada = (tile.astype(np.float32) / 255.0 - self._media) / self._desviacion
        entrada = normalizada.transpose(2, 0, 1)[np.newaxis]
        cajas, logits = self._sesion.run(list(SALIDAS), {self._entrada: entrada})
        return cajas[0], logits[0]


def frames_de(raiz: Path, limite: int | None) -> list[Path]:
    """Los frames bajo `raiz`, en orden estable, hasta `limite`."""
    rutas = sorted(p for p in raiz.rglob("*") if p.suffix.lower() in EXTENSIONES)
    return rutas[:limite] if limite else rutas


def comprobar_modelo(ruta: Path) -> str | None:
    """Un error si el modelo no es el rfdetr-small de la ficha; None si lo es."""
    if not ruta.is_file():
        return f"no existe el modelo {ruta}"
    sha = sha256_of(ruta)
    if sha != RFDETR_SMALL_SHA256:
        return (
            f"{ruta.name} no es el rfdetr-small de la ficha (sha {sha[:12]}…, se esperaba "
            f"{RFDETR_SMALL_SHA256[:12]}…): sus clases y su preproceso no se pueden suponer"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="solo los N primeros frames")
    args = parser.parse_args(argv)

    error = comprobar_modelo(args.model)
    if error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    rutas = frames_de(args.frames, args.limit)
    if not rutas:
        print(f"ERROR: no hay frames en {args.frames}", file=sys.stderr)
        return 1

    detector = OnnxDetector(args.model)
    etiquetas = LabelSet()
    for n, ruta in enumerate(rutas, 1):
        bgr = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"ERROR: no se pudo leer {ruta}", file=sys.stderr)
            return 1
        nombre = ruta.relative_to(args.frames).as_posix()
        frame, cajas = pseudolabel(
            nombre, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), detector, sha256=sha256_of(ruta)
        )
        etiquetas.frames.append(frame)
        etiquetas.boxes.extend(cajas)
        if n % CADA == 0 or n == len(rutas):
            print(f"{n}/{len(rutas)} frames · {len(etiquetas.boxes)} cajas")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "labels.json").write_text(json.dumps(to_coco(etiquetas)), encoding="utf-8")
    informe = report(etiquetas)
    (args.out / "informe.json").write_text(
        json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(informe, indent=2, ensure_ascii=False))
    print(f"listo: {args.out / 'labels.json'} (tamaño de tesela {RFDETR_SMALL_INPUT_PX})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
