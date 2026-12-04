#!/usr/bin/env python3
"""Gráfico comparativo de tiempo por orden entre los kernels v1, v2 y v4.

Toma el CSV generado por bench_etapa3.py (columnas: dimension, c, kernel,
repeticion, tiempo_s, eta0, tiempo_por_orden_s) y grafica, en escala
log-log, la media de tiempo por orden vs dimensión de la matriz, una serie
por kernel.

Uso:
    python3 plot_kernel_comparison.py [ruta_csv] [ruta_salida_png]

Por defecto lee kernel_comparison_v1v2v4.csv y escribe
kernel_comparison_v1v2v4.png, ambos en esta misma carpeta.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "kernel_comparison_v1v2v4.csv"
DEFAULT_OUT = HERE / "kernel_comparison_v1v2v4.png"

# kernel -> (etiqueta, marcador); mismo estilo monocromático que las figuras
# de la tesis (identidad por forma de marcador, no por color).
KERNELS = {
    1: ("v1 — naive", "o"),
    2: ("v2 — tiled 32×32", "s"),
    4: ("v4 — blocktiling 2D (producción)", "^"),
}


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT

    df = pd.read_csv(csv_path)
    required = {"dimension", "kernel", "tiempo_por_orden_s"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en el CSV: {missing}")

    grouped = (
        df.groupby(["kernel", "dimension"])["tiempo_por_orden_s"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )
    grouped["ms"] = grouped["mean"] * 1000
    grouped["sem_ms"] = (grouped["std"] / np.sqrt(grouped["count"])).fillna(0) * 1000

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for kernel, (label, marker) in KERNELS.items():
        sub = grouped[grouped["kernel"] == kernel].sort_values("dimension")
        if sub.empty:
            continue
        ax.errorbar(
            sub["dimension"], sub["ms"], yerr=sub["sem_ms"],
            marker=marker, markersize=6, linewidth=1.0, capsize=3,
            color="black", markerfacecolor="black" if kernel != 4 else "white",
            markeredgecolor="black", label=label,
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("dimensión de la matriz (n)")
    ax.set_ylabel("tiempo por orden (ms)")
    ax.set_title("Tiempo por orden de composición max-mín, por versión de kernel")

    dims = sorted(grouped["dimension"].unique())
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax.grid(True, which="major", color="0.85", linewidth=0.5)
    ax.grid(True, which="minor", color="0.93", linewidth=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Guardado: {out_path}")


if __name__ == "__main__":
    main()
