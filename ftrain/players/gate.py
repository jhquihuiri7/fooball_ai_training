"""Las puertas del export de jugadores: qué se pierde al pasar a fp16 (ML-35, ADR 0020).

Un export que se degrada no da error, solo detecta peor. Aquí se comparan las cajas de torch en
fp32 con las de otro motor sobre las mismas fotos anotadas, a la confianza que usa la app: el
recall por banda y cuánto se mueve el centro de cada caja. Sin clases: v0 solo sabe `player`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ftrain.constants import (
    GATE_BANDS_PX,
    GATE_CENTER_SHIFT_PX,
    GATE_FAR_PX,
    GATE_MIN_BOXES,
    GATE_RECALL_DROP,
    GATE_SCORE,
    GATE_SCORES,
)
from ftrain.eval.detection import Detection, Truth, match_image

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

__all__ = ["ByScore", "Gate", "band_label", "band_of", "detections_of", "truths_of"]

PERSON = "player"


def band_of(height_px: float) -> int:
    """La banda de una persona por su alto en la entrada: 0 es la de los más lejanos."""
    return int(np.searchsorted(GATE_BANDS_PX, height_px, side="right"))


def band_label(band: int) -> str:
    topes = (0.0, *GATE_BANDS_PX)
    return (
        f"desde {topes[band]:.0f} px"
        if band == len(GATE_BANDS_PX)
        else (f"{topes[band]:.0f}-{topes[band + 1]:.0f} px")
    )


def truths_of(image: str, boxes_xywh: Iterable[Iterable[float]], scale: float) -> list[Truth]:
    """Las cajas anotadas de una foto, en los píxeles de la entrada (la foto por `scale`)."""
    salida = []
    for x, y, w, h in boxes_xywh:
        caja = (x * scale, y * scale, (x + w) * scale, (y + h) * scale)
        salida.append(Truth(image, image, PERSON, caja, band_of(h * scale)))
    return salida


def detections_of(image: str, outputs: Mapping[str, np.ndarray]) -> list[Detection]:
    """Las cajas que salen de `heatmap`, `size` y `offset`, de cualquier motor y sin umbral."""
    import torch  # noqa: PLC0415 - grupo train

    from ftrain.players.centernet_train import decode  # noqa: PLC0415 - arrastra torch

    mapas = (
        torch.from_numpy(np.asarray(outputs[k], np.float32)) for k in ("heatmap", "size", "offset")
    )
    cajas, scores, _ = decode(*mapas)
    return [
        Detection(image, PERSON, (c[0], c[1], c[2], c[3]), s)
        for c, s in zip(cajas[0].tolist(), scores[0].tolist(), strict=True)
        if c[2] > c[0] and c[3] > c[1]
    ]


@dataclass
class ByScore:
    """Cuánto acierta en unas fotos según la confianza que se pida."""

    boxes: list[bool] = field(default_factory=list)
    """Una por persona anotada: si es de las lejanas."""
    seen: list[tuple[float, bool | None]] = field(default_factory=list)
    """Una por detección: su confianza y, si acierta, si esa persona es de las lejanas."""

    def add(self, truths: list[Truth], detections: list[Detection]) -> None:
        self.boxes += [_far(t) for t in truths]
        for d, t in match_image(truths, detections, by_class=False):
            self.seen.append((d.score, None if t is None else _far(t)))

    def report(self) -> dict[str, dict[str, float]]:
        salida = {}
        for umbral in GATE_SCORES:
            vistas = [lejos for score, lejos in self.seen if score >= umbral]
            aciertos = [lejos for lejos in vistas if lejos is not None]
            salida[f"{umbral:.2f}"] = {
                "recall": round(len(aciertos) / max(1, len(self.boxes)), 4),
                "recall_lejos": round(sum(aciertos) / max(1, sum(self.boxes)), 4),
                "precision": round(len(aciertos) / max(1, len(vistas)), 4),
            }
        return salida


def _far(truth: Truth) -> bool:
    return truth.box[3] - truth.box[1] < GATE_FAR_PX


def _center(box: tuple[float, float, float, float]) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


@dataclass
class Gate:
    """Va sumando fotos y al final dice qué puertas no pasan."""

    boxes: dict[int, int] = field(default_factory=dict)
    found_ref: dict[int, int] = field(default_factory=dict)
    found_other: dict[int, int] = field(default_factory=dict)
    shifts_px: list[float] = field(default_factory=list)
    seen_ref: int = 0
    right_ref: int = 0

    def add(self, truths: list[Truth], ref: list[Detection], other: list[Detection]) -> None:
        """Una foto: lo anotado, lo que ve torch y lo que ve el otro motor."""
        ref = [d for d in ref if d.score >= GATE_SCORE]
        other = [d for d in other if d.score >= GATE_SCORE]
        for t in truths:
            self.boxes[t.band] = self.boxes.get(t.band, 0) + 1
        for cuenta, vistas in ((self.found_ref, ref), (self.found_other, other)):
            for _, t in match_image(truths, vistas, by_class=False):
                if t is not None:
                    cuenta[t.band] = cuenta.get(t.band, 0) + 1
                    self.right_ref += cuenta is self.found_ref
        self.seen_ref += len(ref)
        como_verdad = [Truth(d.image, d.image, PERSON, d.box, 0) for d in ref]
        for d, t in match_image(como_verdad, other, by_class=False):
            if t is not None:
                self.shifts_px.append(float(np.linalg.norm(_center(d.box) - _center(t.box))))

    def recall(self, found: Mapping[int, int], band: int) -> float:
        return found.get(band, 0) / self.boxes[band]

    def report(self) -> dict[str, Any]:
        bandas = {
            band_label(b): {
                "cajas": self.boxes[b],
                "recall": round(self.recall(self.found_ref, b), 4),
                "baja": round(self.recall(self.found_ref, b) - self.recall(self.found_other, b), 4),
            }
            for b in sorted(self.boxes)
        }
        return {
            "bandas": bandas,
            "centro_px": round(float(np.median(self.shifts_px)), 4) if self.shifts_px else None,
            "casadas": round(len(self.shifts_px) / self.seen_ref, 4) if self.seen_ref else None,
            # Pesimista: quien está dentro de un grupo anotado como uno solo cuenta como fallo.
            "precision": round(self.right_ref / self.seen_ref, 4) if self.seen_ref else None,
        }

    def violations(self) -> list[str]:
        """Lo que no pasa, en una frase cada cosa. Sin nada que comparar tampoco pasa."""
        fallos = []
        for nombre, b in self.report()["bandas"].items():
            if b["cajas"] >= GATE_MIN_BOXES and b["baja"] > GATE_RECALL_DROP:
                fallos.append(f"{nombre}: el recall baja {100 * b['baja']:.1f} puntos")
        if not self.shifts_px:
            fallos.append("no hay ninguna caja que comparar")
        elif float(np.median(self.shifts_px)) > GATE_CENTER_SHIFT_PX:
            fallos.append(f"el centro se mueve {np.median(self.shifts_px):.2f} px en mediana")
        return fallos
