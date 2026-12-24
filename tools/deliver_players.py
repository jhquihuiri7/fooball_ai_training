"""De un `best.pt` a la entrega del detector de jugadores, con sus puertas (ML-35).

    uv sync --group train --group apple
    uv run python tools/deliver_players.py --checkpoint best.pt --medir medir \\
        --version 0.1.0 --dataset v1 --out dist

`--medir` es lo que deja tools/pack_eval.py. Deja en `--out` los cuatro artefactos del ADR 0002:
`.onnx`, `.mlpackage.zip`, el bundle dorado y la ficha v2, más `informe.json`, `vista.jpg`, unas
fotos de fútbol con lo que detecta, para mirarlo, y `caso.jpg` con `caso.json`, una foto y las cajas
que hay que ver en ella, para la prueba de la app. Las puertas:

- ane_lint sin avisos;
- torch y ONNX, a menos de 1e-3 en todas las fotos; donde el valor pasa de 1, relativa: `size` va
  en celdas y llega a 144;
- torch y Core ML fp16: el recall de cada banda baja 2 puntos como mucho, y el centro de las
  cajas se mueve 1 px como mucho, en mediana.

Si una no pasa, termina con 1 y no hay ficha. La de Core ML solo se mide en un Mac: en Linux lo
dice y tampoco deja ficha. El ANE de verdad es el del iPhone (ML-43).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ftrain.constants import (
    CENTERNET_STRIDE,
    GATE_SCORE,
    PLAYER_CLASSES,
    PLAYER_INPUT_H,
    PLAYER_INPUT_W,
)
from ftrain.eval.detection import match_image
from ftrain.export.ane_rules import lint, load_config, ops_from_package
from ftrain.export.coreml import (
    build_metadata,
    convert,
    deterministic_zip,
    load_spec,
    normalize_manifest,
    sha256_of,
)
from ftrain.export.ficha import (
    CoremlArtifact,
    Ficha,
    InputBlock,
    OnnxArtifact,
    OutputBlock,
    ParityBlock,
    coreml_facts,
    onnx_facts,
    render_registry,
)
from ftrain.export.parity import (
    TORCH_ORT_ATOL,
    coreml_predictor,
    ort_predictor,
    torch_predictor,
)
from ftrain.players.gate import ByScore, Gate, detections_of, truths_of
from tools import golden

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import numpy as np

    from ftrain.eval.detection import Detection
    from ftrain.export.coreml import ExportSpec

ROOT = Path(__file__).resolve().parent.parent
MODEL = "players-centernet-mnv4"
SPEC = ROOT / "configs" / "export" / f"{MODEL}.yaml"
LINT = ROOT / "configs" / "ane_lint" / f"{MODEL}.yaml"
BUILDER = "ftrain.players.plan_b:build_centernet"
SETS = ("coco", "futbol")

ANE_COST_PCT = 83.12
OPS_OFF_ANE = 370
"""Medidas en el iPhone 17 con esta misma red sin entrenar (SPK-51, 2026-10-05; docs/PROGRESS.md).
Los pesos no cambian el grafo; si cambia la red, se vuelven a medir."""

COREML_ATOL = 5e-2
"""Diferencia por celda que admiten los dorados entre torch y Core ML fp16."""

LICENSE = (
    "Pesos propios (Logiciel AppLab), aptos para uso comercial. Tronco MobileNetV4-Conv-S de timm "
    "(Apache-2.0) con ImageNet. Entrenado con fotos de COCO con licencia CC BY, sin restricciones "
    "conocidas o del gobierno de EE. UU., y con fotos de Open Images listadas como CC BY 2.0, con "
    "sus anotaciones CC BY 4.0. Sin rfdetr-small, SoccerNet ni T-DEED."
)
MEANINGS = {"heatmap": "heatmap", "size": "size", "offset": "offset"}
SHEET_PHOTOS = 12
SHEET_COLUMNS = 3


def photos(
    folder: Path, name: str, only_fullest: int = 0
) -> Iterator[tuple[str, int, np.ndarray, float, list[list[float]]]]:
    """Cada foto de `<name>.json` en el lienzo de la entrada: fichero, id, RGB, escala y cajas.
    Con `only_fullest`, solo esas, las de más gente."""
    import cv2  # noqa: PLC0415 - grupo train

    from ftrain.players.centernet_data import letterbox  # noqa: PLC0415

    coco = json.loads((folder / f"{name}.json").read_text())
    cajas: dict[int, list[list[float]]] = {i["id"]: [] for i in coco["images"]}
    for a in coco["annotations"]:
        if not a["iscrowd"]:
            cajas[a["image_id"]].append(a["bbox"])
    fotos = coco["images"]
    if only_fullest:
        fotos = sorted(fotos, key=lambda i: -len(cajas[i["id"]]))[:only_fullest]
    for i in fotos:
        rgb = cv2.cvtColor(cv2.imread(str(folder / i["file_name"])), cv2.COLOR_BGR2RGB)
        lienzo, escala = letterbox(rgb, PLAYER_INPUT_H, PLAYER_INPUT_W)
        yield i["file_name"], i["id"], lienzo, escala, cajas[i["id"]]


def average_precision(folder: Path, name: str, results: list[dict[str, Any]]) -> dict[str, float]:
    """AP y AP50 de COCO de `person`, como al entrenar."""
    from faster_coco_eval import COCO, COCOeval_faster  # noqa: PLC0415 - grupo train

    gt = COCO(str(folder / f"{name}.json"))
    if not results:
        return {"ap": 0.0, "ap50": 0.0}
    ev = COCOeval_faster(gt, gt.loadRes(results), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"ap": round(float(ev.stats[0]), 4), "ap50": round(float(ev.stats[1]), 4)}


def _as_results(dets: list[Detection], image_id: int, scale: float) -> list[dict[str, Any]]:
    """Las cajas en los píxeles de la foto, como las pide COCO."""
    return [
        {
            "image_id": image_id,
            "category_id": 1,
            "bbox": [x1 / scale, y1 / scale, (x2 - x1) / scale, (y2 - y1) / scale],
            "score": d.score,
        }
        for d in dets
        for x1, y1, x2, y2 in [d.box]
    ]


def largest_gap(
    ref: dict[str, np.ndarray], other: dict[str, np.ndarray], before: dict[str, float]
) -> dict[str, float]:
    """La mayor diferencia por salida, contando las fotos de antes. Por encima de 1, relativa."""
    import numpy as np  # noqa: PLC0415

    return {
        k: max(before.get(k, 0.0), float((np.abs(v - other[k]) / np.maximum(1.0, np.abs(v))).max()))
        for k, v in ref.items()
    }


def measure(
    folder: Path, engines: dict[str, Callable[..., dict[str, np.ndarray]]], input_name: str
) -> tuple[dict[str, Any], list[str]]:
    """Pasa todas las fotos por cada motor. `torch` es la referencia. Devuelve el informe y lo
    que no pasa."""
    puertas = {m: Gate() for m in engines if m.startswith("coreml")}
    huecos: dict[str, float] = {}
    informe: dict[str, Any] = {"fotos": 0, "ap": {}, "umbrales": {}}
    for conjunto in SETS:
        resultados: dict[str, list[dict[str, Any]]] = {m: [] for m in engines if m != "onnx"}
        umbrales = ByScore()
        for nombre, ident, lienzo, escala, cajas in photos(folder, conjunto):
            salidas = {m: predecir({input_name: lienzo}) for m, predecir in engines.items()}
            huecos = largest_gap(salidas["torch"], salidas["onnx"], huecos)
            vistas = {m: detections_of(nombre, salidas[m]) for m in resultados}
            anotadas = truths_of(nombre, cajas, escala)
            umbrales.add(anotadas, vistas["torch"])
            for m, puerta in puertas.items():
                puerta.add(anotadas, vistas["torch"], vistas[m])
            for m, dets in vistas.items():
                resultados[m] += _as_results(dets, ident, escala)
            informe["fotos"] += 1
        informe["ap"][conjunto] = {
            m: average_precision(folder, conjunto, r) for m, r in resultados.items()
        }
        informe["umbrales"][conjunto] = umbrales.report()
    informe["torch_onnx_max"] = huecos
    informe["fp16"] = {m: p.report() for m, p in puertas.items()}
    fallos = [f"{m}: {f}" for m, p in puertas.items() for f in p.violations()]
    fallos += [
        f"torch y ONNX difieren en `{k}`: {v:.1e}, más de {TORCH_ORT_ATOL:.0e}"
        for k, v in huecos.items()
        if v > TORCH_ORT_ATOL
    ]
    return informe, fallos


def draw_sheet(folder: Path, predict: Callable[..., dict[str, np.ndarray]], out: Path) -> None:
    """Las `SHEET_PHOTOS` fotos de fútbol con más gente, con las cajas que usaría la app."""
    import cv2  # noqa: PLC0415 - grupo train
    import numpy as np  # noqa: PLC0415

    ancho = round(PLAYER_INPUT_H * 16 / 9)
    celdas = []
    for nombre, _, lienzo, _, _ in photos(folder, "futbol", SHEET_PHOTOS):
        vista = cv2.cvtColor(lienzo[:, :ancho], cv2.COLOR_RGB2BGR)
        for d in detections_of(nombre, predict({"image": lienzo})):
            if d.score >= GATE_SCORE:
                x1, y1, x2, y2 = (round(v) for v in d.box)
                cv2.rectangle(vista, (x1, y1), (x2, y2), (60, 220, 60), 2)
        cv2.putText(
            vista, Path(nombre).stem, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
        )
        celdas.append(vista)
    vacia = np.zeros_like(celdas[0])
    celdas += [vacia] * (-len(celdas) % SHEET_COLUMNS)
    filas = [np.hstack(celdas[i : i + SHEET_COLUMNS]) for i in range(0, len(celdas), SHEET_COLUMNS)]
    cv2.imwrite(str(out), np.vstack(filas), [cv2.IMWRITE_JPEG_QUALITY, 85])


def write_case(folder: Path, predict: Callable[..., dict[str, np.ndarray]], out: Path) -> None:
    """La foto de fútbol donde más acierta, como lienzo entero en JPEG, y las cajas que torch ve en
    ese JPEG. Es CC BY: quien la copie a otro repo lleva su cita, que está en `ATRIBUCION.csv`."""
    import cv2  # noqa: PLC0415 - grupo train

    def vistas(nombre: str, rgb: np.ndarray) -> list[Detection]:
        return [d for d in detections_of(nombre, predict({"image": rgb})) if d.score >= GATE_SCORE]

    mejor: tuple[str, np.ndarray] | None = None
    puntos = 0
    for nombre, _, lienzo, escala, cajas in photos(folder, "futbol"):
        dets = vistas(nombre, lienzo)
        casadas = match_image(truths_of(nombre, cajas, escala), dets, by_class=False)
        nota = 2 * sum(t is not None for _, t in casadas) - len(dets)  # aciertos menos inventadas
        if nota > puntos:
            mejor, puntos = (nombre, lienzo), nota
    if mejor is None:
        return
    nombre, lienzo = mejor
    foto = str(out / "caso.jpg")
    cv2.imwrite(foto, cv2.cvtColor(lienzo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    leida = cv2.cvtColor(cv2.imread(foto), cv2.COLOR_BGR2RGB)
    cajas = [[*(round(v, 1) for v in d.box), round(d.score, 3)] for d in vistas(nombre, leida)]
    caso = {"foto": Path(nombre).stem, "cajas": cajas}
    (out / "caso.json").write_text(json.dumps(caso, indent=2) + "\n")


def _commit() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)  # noqa: PLW1510
    return r.stdout.strip() or "sin-git"


def _ficha(
    o: argparse.Namespace, spec: ExportSpec, paths: dict[str, Path], report: dict[str, Any]
) -> Ficha:
    """La ficha v2, con las formas leídas de los ficheros."""
    onnx, paquete = onnx_facts(paths["onnx"]), coreml_facts(paths["package"])
    formas = dict(onnx.outputs)
    dorado = paths["golden"]
    return Ficha(
        name=MODEL,
        version=o.version,
        postprocess="heatmap",
        box_format="heatmap_stride",
        heatmap_stride=CENTERNET_STRIDE,
        input=InputBlock(spec.inputs[0].name, onnx.input_shape, region="playable_band"),
        outputs=tuple(OutputBlock(n, formas[n], MEANINGS[n]) for n in spec.output_names),
        classes=PLAYER_CLASSES,
        license=LICENSE,
        onnx=OnnxArtifact(f"onnx/{paths['onnx'].name}", onnx.sha256, onnx.opset),
        precision=paquete.precision,
        coreml=CoremlArtifact(
            path=f"coreml/{paths['zip'].name}",
            sha256=sha256_of(paths["zip"]),
            min_ios=paquete.min_ios,
            ane_cost_pct=ANE_COST_PCT,
            ops_off_ane=OPS_OFF_ANE,
        ),
        parity=ParityBlock(f"golden/{dorado.name}", COREML_ATOL, sha256_of(dorado)),
        dataset=f"players-v0 (fotos de uso comercial, {o.dataset})",
        commit=_commit(),
        metrics=report,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--medir", type=Path, required=True, help="lo que deja tools/pack_eval.py")
    p.add_argument("--version", required=True)
    p.add_argument("--dataset", required=True, help="la versión de los datos en el bucket")
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    o = build_parser().parse_args(argv)
    from ftrain.players.dfine import export_onnx  # noqa: PLC0415 - arrastra torch
    from ftrain.players.plan_b import build_centernet  # noqa: PLC0415 - arrastra torch

    spec = load_spec(SPEC)
    red = build_centernet(o.checkpoint)
    o.out.mkdir(parents=True, exist_ok=True)
    rutas = {"onnx": o.out / f"{MODEL}.onnx", "zip": o.out / f"{MODEL}.mlpackage.zip"}
    export_onnx(red, (PLAYER_INPUT_H, PLAYER_INPUT_W), rutas["onnx"], spec.output_names)
    metadatos = build_metadata(
        spec,
        classes=PLAYER_CLASSES,
        dataset_version=o.dataset,
        commit=_commit(),
        region="playable_band",
        frames=1,
    )
    with tempfile.TemporaryDirectory() as temporal:
        rutas["package"] = Path(temporal) / f"{MODEL}.mlpackage"
        convert(red, spec, {**metadatos, "version": o.version}).save(str(rutas["package"]))
        normalize_manifest(rutas["package"])
        deterministic_zip(rutas["package"], rutas["zip"])
        ops, cabezas, entradas = ops_from_package(rutas["package"])
        fallos = [
            f"ane_lint: {v.op}, {v.detail}" for v in lint(ops, load_config(LINT), cabezas, entradas)
        ]

        motores = {"torch": torch_predictor(red, spec), "onnx": ort_predictor(rutas["onnx"], spec)}
        if platform.system() == "Darwin":
            for unidades in ("cpu_and_ne", "cpu_only"):
                motores[f"coreml_{unidades}"] = coreml_predictor(rutas["package"], spec, unidades)
        else:
            fallos.append("sin un Mac no se mide Core ML")
        informe, malas = measure(o.medir, motores, spec.inputs[0].name)
        informe["no_pasa"] = fallos + malas
        (o.out / "informe.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2))
        draw_sheet(o.medir, motores["torch"], o.out / "vista.jpg")
        write_case(o.medir, motores["torch"], o.out)
        print(json.dumps(informe, ensure_ascii=False, indent=2))
        if informe["no_pasa"]:
            return 1
        comunes = ["--spec", str(SPEC), "--builder", BUILDER, "--checkpoint", str(o.checkpoint)]
        ficheros = ["--onnx", str(rutas["onnx"]), "--package", str(rutas["package"])]
        dorados = ["--version", o.version, "--out", str(o.out), "--atol-coreml", str(COREML_ATOL)]
        golden.main([*comunes, *ficheros, *dorados])
        rutas["golden"] = o.out / f"{MODEL}-{o.version}.golden.zip"
        ficha = _ficha(o, spec, rutas, {k: v for k, v in informe.items() if k != "no_pasa"})
        (o.out / "registry.yaml").write_text(render_registry({MODEL: ficha}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
