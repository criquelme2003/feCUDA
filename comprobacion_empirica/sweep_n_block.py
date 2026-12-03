"""Barrido principal de orden de detención (sección 3.3.1 de la tesis).

Recorre n en {100,250,500,1000,2500,5000,10000} y c en el conjunto de 19
valores alrededor de c=1 y c=2, con 20 repeticiones por celda, thr=0.5 y
ORDER=200. La celda (n=100, c=50) se excluye por inadmisible (c >= n/2).
Semilla por repetición: s = 1000*rep + n. CSV reanudable.

Uso:
    python sweep_n_block.py
    python sweep_n_block.py --out otro.csv --order 200 --kernel 4
"""

import argparse
import csv
import os

import cupy as cp
import numpy as np

import forgethreads as ft
from matrix_construction import sparse_supercritical_block_matrix2

NS = [100, 250, 500, 1000, 2500, 5000, 10000]
CS = [
    1 / 8, 1 / 4, 1 / 2,
    1, 9 / 8, 5 / 4, 3 / 2, 7 / 4,
    2, 9 / 4, 5 / 2, 11 / 4,
    3, 4, 6, 8, 10, 25, 50,
]
REPEATS = 20
THR = 0.5


def run_once(n, c, seed, order, kernel):
    half = n // 2
    E, _, _ = sparse_supercritical_block_matrix2(half, half, c, seed=seed)
    m1 = E.reshape(1, n, n).astype(np.float16)
    m2 = m1.copy()
    eff_order, _ = ft.maxmin(m1, m2, THR, order, kernel=kernel)
    return eff_order


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="sweep_n_block_order.csv")
    p.add_argument("--order", type=int, default=200)
    p.add_argument("--kernel", type=int, default=4, choices=[1, 2, 4])
    args = p.parse_args()

    ft.set_verbose(False)

    done = set()
    new_file = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
    if not new_file:
        with open(args.out) as f:
            for r in csv.DictReader(f):
                done.add((float(r["c"]), int(r["n"]), int(r["repeticion"])))

    # warmup: inicializa el contexto CUDA y carga los kernels
    run_once(200, 4, 0, args.order, args.kernel)

    with open(args.out, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["c", "n", "repeticion", "orden_efectivo"])

        for n in NS:
            half = n // 2
            for c in CS:
                if c >= half:
                    continue  # celda inadmisible: p_M = c / (half - 1) > 1

                orders = []
                for rep in range(REPEATS):
                    if (float(c), n, rep) in done:
                        continue
                    cp.get_default_memory_pool().free_all_blocks()
                    seed = rep * 1000 + n
                    eff_order = run_once(n, c, seed, args.order, args.kernel)
                    orders.append(eff_order)
                    writer.writerow([c, n, rep, eff_order])
                    f.flush()

                if orders:
                    print(
                        f"c={c:g} n={n} reps_nuevas={len(orders)} "
                        f"mean={np.mean(orders):.2f} min={int(np.min(orders))} "
                        f"max={int(np.max(orders))}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
