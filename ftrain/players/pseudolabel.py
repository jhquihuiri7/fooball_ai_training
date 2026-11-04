"""players-v0: las pseudoetiquetas de rfdetr-small (ML-60, ADR 0037 del repo de detección).

Por frame:
1. Se tesela a cada escala de `PSEUDO_SCALES`, con teselas de 512 y el solape de ML-24.
2. El detector mira cada tesela y su volteo horizontal (la TTA).
3. Las cajas vuelven a la tesela; las cortadas por un borde interior se descartan, porque el
   solape o una escala menor las ven enteras; el resto pasa a píxeles nativos.
4. Se quedan portero, jugador y árbitro con confianza ≥ `PSEUDO_MIN_SCORE`, y se funden por
   clase con `fuse`. El balón no sale de aquí: tiene su propio plan (ML-36 a ML-42).

El detector va detrás de `TileDetector`: recibe una tesela RGB uint8 de 512x512 y devuelve las
salidas DETR sin tocar, las cajas cxcywh normalizadas [Q,4] y los logits [Q,C] en el orden de
`RFDETR_SMALL_CLASSES`. El de onnxruntime está en `tools/pseudolabel.py`, y los tests usan uno
falso. La decodificación es la de `PlayerDetector` en el pod (sigmoid, argmax y umbral, sin
NMS), con las funciones de la referencia.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from ftrain.constants import (
    LETTERBOX_FILL,
    PLAYER_CLASSES,
    PSEUDO_ACCEPT_SCORE,
    PSEUDO_CONFIDENCE_DECIMALS,
    PSEUDO_EDGE_PX,
    PSEUDO_MIN_SCORE,
    PSEUDO_SCALES,
    RFDETR_SMALL_CLASSES,
    RFDETR_SMALL_INPUT_PX,
)
from ftrain.labels import Box, FrameRef, LabelSet, Source
from ftrain.tiling import Tile, crop, flip_boxes, flip_image, fuse, tile_grid, to_native

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = [
    "TileDetector",
    "decode",
    "detect_frame",
    "is_target",
    "match_of",
    "pseudolabel",
    "report",
]

_A_JUGADOR = np.array(
    [PLAYER_CLASSES.index(c) if c in PLAYER_CLASSES else -1 for c in RFDETR_SMALL_CLASSES],
    dtype=np.int64,
)
"""Columna de rfdetr-small → índice en `PLAYER_CLASSES`, o -1 si se descarta (ball, unused)."""


class TileDetector(Protocol):
    def __call__(self, tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Una tesela RGB uint8 (512, 512, 3) → (cajas cxcywh normalizadas [Q,4], logits [Q,C])."""
        ...


def decode(
    boxes: np.ndarray, logits: np.ndarray, side: int = RFDETR_SMALL_INPUT_PX
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Salidas DETR de una tesela → (xyxy en píxeles de la tesela, confianza, columna)."""
    from ftrain.ref import decode_boxes_to_corners, sigmoid  # noqa: PLC0415 — grupo ref

    probabilidades = sigmoid(np.asarray(logits, dtype=np.float32))
    columnas = np.argmax(probabilidades, axis=1)
    confianzas = probabilidades[np.arange(len(columnas)), columnas]
    x1, y1, x2, y2 = decode_boxes_to_corners(
        np.asarray(boxes, dtype=np.float32), width=side, height=side
    )
    xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float64)
    return xyxy, confianzas.astype(np.float64), columnas.astype(np.int64)


def _rellenar(recorte: np.ndarray, side: int) -> np.ndarray:
    """Una tesela de borde, más pequeña que la entrada, rellena abajo y a la derecha."""
    alto, ancho = recorte.shape[:2]
    if alto == side and ancho == side:
        return np.ascontiguousarray(recorte)
    lleno = np.full((side, side, 3), LETTERBOX_FILL, dtype=np.uint8)
    lleno[:alto, :ancho] = recorte
    return lleno


def _enteras(xyxy: np.ndarray, tile: Tile, ancho: int, alto: int) -> np.ndarray:
    """Las cajas que no tocan un borde interior de la tesela (en sus píxeles)."""
    margen = PSEUDO_EDGE_PX
    quedan = np.ones(len(xyxy), dtype=bool)
    if tile.x0 > 0:
        quedan &= xyxy[:, 0] > margen
    if tile.y0 > 0:
        quedan &= xyxy[:, 1] > margen
    if tile.x0 + tile.width < ancho:
        quedan &= xyxy[:, 2] < tile.width - margen
    if tile.y0 + tile.height < alto:
        quedan &= xyxy[:, 3] < tile.height - margen
    return quedan


def detect_frame(
    image: np.ndarray,
    detector: TileDetector,
    *,
    scales: Sequence[float] = PSEUDO_SCALES,
    min_score: float = PSEUDO_MIN_SCORE,
    side: int = RFDETR_SMALL_INPUT_PX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Un frame RGB uint8 → (xyxy nativas, confianza, índice en `PLAYER_CLASSES`), fundidas."""
    alto_nativo, ancho_nativo = image.shape[:2]
    cajas: list[np.ndarray] = []
    confianzas: list[np.ndarray] = []
    clases: list[np.ndarray] = []
    for escala in scales:
        if escala == 1.0:
            imagen = image
        else:
            tamano = (round(ancho_nativo * escala), round(alto_nativo * escala))
            imagen = cv2.resize(image, tamano, interpolation=cv2.INTER_AREA)
        alto, ancho = imagen.shape[:2]
        for tile in tile_grid(ancho, alto, side, side):
            recorte = _rellenar(crop(imagen, tile), side)
            for volteada in (False, True):
                entrada = np.ascontiguousarray(flip_image(recorte)) if volteada else recorte
                xyxy, confianza, columna = decode(*detector(entrada), side=side)
                if volteada:
                    xyxy = flip_boxes(xyxy, side)
                clase = _A_JUGADOR[columna]
                quedan = (confianza >= min_score) & (clase >= 0) & _enteras(xyxy, tile, ancho, alto)
                cajas.append(to_native(xyxy[quedan], tile) / escala)
                confianzas.append(confianza[quedan])
                clases.append(clase[quedan])

    todas = np.concatenate(cajas) if cajas else np.zeros((0, 4))
    todas[:, [0, 2]] = np.clip(todas[:, [0, 2]], 0, ancho_nativo)
    todas[:, [1, 3]] = np.clip(todas[:, [1, 3]], 0, alto_nativo)
    validas = (todas[:, 2] > todas[:, 0]) & (todas[:, 3] > todas[:, 1])
    return fuse(
        todas[validas],
        np.concatenate(confianzas)[validas],
        np.concatenate(clases)[validas],
    )


def pseudolabel(
    file: str, image: np.ndarray, detector: TileDetector, *, sha256: str = ""
) -> tuple[FrameRef, list[Box]]:
    """Las pseudoetiquetas de un frame, en el formato canónico (ML-22): fuente `auto`."""
    cajas, confianzas, clases = detect_frame(image, detector)
    alto, ancho = image.shape[:2]
    frame = FrameRef(file=file, width=ancho, height=alto, sha256=sha256)
    return frame, [
        Box(
            file=file,
            cls=PLAYER_CLASSES[int(c)],
            x1=float(x1),
            y1=float(y1),
            x2=float(x2),
            y2=float(y2),
            source=Source.AUTO,
            confidence=round(float(s), PSEUDO_CONFIDENCE_DECIMALS),
        )
        for (x1, y1, x2, y2), s, c in zip(cajas, confianzas, clases, strict=True)
    ]


def is_target(box: Box, accept: float = PSEUDO_ACCEPT_SCORE) -> bool:
    """Si la caja es un objetivo del entrenamiento o va a la zona ignorada (ADR 0037 §2).

    Las humanas y las del maestro son siempre objetivo; las `auto`, desde `accept`."""
    if box.source is not Source.AUTO:
        return True
    return box.confidence is not None and box.confidence >= accept


def match_of(file: str) -> str:
    """El partido de un frame: el primer tramo de su ruta en `frames/<versión>/`
    (`<partido>/<lado>/<frame>.jpg`)."""
    return file.split("/", 1)[0]


def report(
    labels: LabelSet,
    *,
    partido: Callable[[str], str] = match_of,
    banda: Callable[[Box], int | None] | None = None,
) -> dict[str, dict[str, object]]:
    """Por partido: frames, y cajas aceptadas e ignoradas por clase. Con `banda`, también
    por banda de distancia (la que dé ML-19 sobre el spec del frame)."""
    frames = Counter(partido(f.file) for f in labels.frames)
    informe: dict[str, dict[str, object]] = {}
    for nombre in sorted(frames):
        informe[nombre] = {"frames": frames[nombre], "accepted": {}, "ignored": {}}
        if banda is not None:
            informe[nombre]["by_band"] = {}
    for caja in labels.boxes:
        fila = informe[partido(caja.file)]
        cubo = "accepted" if is_target(caja) else "ignored"
        cuenta: dict[str, int] = fila[cubo]  # type: ignore[assignment]
        cuenta[caja.cls] = cuenta.get(caja.cls, 0) + 1
        if banda is not None:
            por_banda: dict[str, dict[str, int]] = fila["by_band"]  # type: ignore[assignment]
            celda = por_banda.setdefault(str(banda(caja)), {"accepted": 0, "ignored": 0})
            celda[cubo] += 1
    return informe
