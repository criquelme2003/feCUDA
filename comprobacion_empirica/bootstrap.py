"""Bootstrap de los contrastes ventana-valle Δ_M(n), Δ_N(n) (sección 4.2.2).

Metodología (igual a la usada en tablas_profundidad.py / cuadro 4.3): para
cada tamaño n, se remuestrean con reemplazo las 20 réplicas dentro de cada
celda (n, c), se recalculan las medias por celda, la media de cada régimen
(promedio de las medias de sus celdas) y los contrastes

    Δ_M(n) = L̄_M(n) - L̄_I(n)
    Δ_N(n) = L̄_N(n) - L̄_I(n)

Se usan B = 10.000 remuestreos, intervalos percentil 2,5-97,5 y semilla fija.

Uso como módulo:
    from bootstrap import regimen, bootstrap_contrastes
    punto, lo, hi = bootstrap_contrastes(celdas_L)  # celdas_L: {c: array de L}

Uso como script (reproduce el cuadro 4.3 standalone):
    python3 bootstrap.py [sweep_n_block_merged_order.csv]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = 10_000
SEED = 20261123

CLAVES = {"M": "Ventana M", "I": "Interumbral", "N": "Ventana N"}


def regimen(c):
    if c < 1:
        return "Baja conect."
    if c <= 5 / 4:
        return "Ventana M"
    if c < 2:
        return "Interumbral"
    if c <= 3:
        return "Ventana N"
    return "Atajos"


def _contrastes(medias):
    reg = {k: np.mean([v for c, v in medias.items() if regimen(c) == nombre])
           for k, nombre in CLAVES.items()}
    return reg["M"] - reg["I"], reg["N"] - reg["I"]


def bootstrap_contrastes(celdas, b=B, rng=None):
    """celdas: {c: np.ndarray} con las L de las réplicas de cada celda (n, c)
    de los regímenes Ventana M, Interumbral y Ventana N para un n fijo.

    rng: np.random.Generator ya inicializado. Si se omite, se crea uno nuevo
    con la semilla por defecto del módulo (reproducible en uso aislado). Para
    reproducir exactamente una secuencia de llamadas (p. ej. una por cada n
    del barrido), pasa el mismo rng a todas para que avance consecutivamente,
    igual que si fuera una sola corrida de bootstrap sobre todo el dataset.

    Devuelve (punto, lo, hi): cada uno es (Δ_M, Δ_N). punto es el contraste
    sobre las medias observadas; lo/hi son el intervalo percentil 95% sobre
    B remuestreos bootstrap por celda.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    punto = _contrastes({c: v.mean() for c, v in celdas.items()})
    boot = np.array([
        _contrastes({c: rng.choice(v, len(v)).mean() for c, v in celdas.items()})
        for _ in range(b)
    ])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return punto, lo, hi


def _coma(x, dec=1):
    s = f"{x:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sweep_n_block_merged_order.csv")
    d = pd.read_csv(csv_path).assign(L=lambda x: x["orden_efectivo"] + 1)
    d = d.assign(r=d["c"].map(regimen))

    rng = np.random.default_rng(SEED)
    print(f"% Tabla: contrastes ventana-valle (bootstrap percentil 95%, B = {B}, semilla {SEED})")
    for n, dn in d.groupby("n"):
        celdas = {c: g["L"].to_numpy() for c, g in dn.groupby("c")
                  if regimen(c) in CLAVES.values()}
        punto, lo, hi = bootstrap_contrastes(celdas, rng=rng)
        celda = lambda i: f"{_coma(punto[i])} [{_coma(lo[i])}; {_coma(hi[i])}]"
        print(f"{_coma(n, 0):<6}  Δ_M: {celda(0):<28}  Δ_N: {celda(1)}")


if __name__ == "__main__":
    main()
