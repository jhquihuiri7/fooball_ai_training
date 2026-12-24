"""Lo gastado como mucho en Cloud Run, y si cabe lo que se va a lanzar (ML-61).

Lee de la entrada `inicio,fin,usd_por_hora`, una línea por ejecución, como las deja
`gcloud run jobs executions list`. Una ejecución sin fin sigue en marcha y cuenta hasta ahora.
Las tandas de una ejecución van seguidas, así que su reloj es lo que se paga. No descuenta la
parte gratis de cada mes: el gasto real es menor o igual. Sale con 1 si se pasa del tope.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def spent_usd(rows: Iterable[str], now: datetime) -> float:
    """La suma, en dólares, de las ejecuciones que llegaron a empezar."""
    total = 0.0
    for fila in rows:
        inicio, fin, tarifa = (
            (v.strip() for v in fila.rsplit(",", 2)) if fila.strip() else ("",) * 3
        )
        if not inicio:
            continue
        hasta = datetime.fromisoformat(fin) if fin else now
        horas = (hasta - datetime.fromisoformat(inicio)).total_seconds() / 3600
        total += max(horas, 0.0) * float(tarifa)
    return total


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nuevo", type=float, required=True, help="USD de lo que se va a lanzar")
    p.add_argument("--tope", type=float, required=True, help="USD que no se pueden pasar")
    o = p.parse_args(argv)
    gastado = spent_usd(sys.stdin, datetime.now(UTC))
    print(
        f"gastado hasta {gastado:.2f} USD; esto puede sumar {o.nuevo:.2f}; tope {o.tope:.2f}",
        file=sys.stderr,
    )
    if gastado + o.nuevo > o.tope:
        print("ERROR: puede pasar del tope. No se lanza nada.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
