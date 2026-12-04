#!/bin/bash -l
#SBATCH -n 1
#SBATCH --job-name=profile_v1
#SBATCH --cpus-per-task=8
#SBATCH --no-requeue
#SBATCH --output=logs.%x.%j

# Perfilado con Nsight Compute (ncu) de una sola composición max-min, kernel
# v1 (naive), sobre una matriz aleatoria densa de n = 10.000 nodos, igual
# metodología que la sección 3.1.2 de la tesis.
#
# Requiere editar temporalmente main() en src/main.cu para que llame a
# run_and_validate(1, 10000, 0.5f, 1, /*skip_cpu_ref=*/true) en vez del
# smoke-test habitual (skip_cpu_ref evita la referencia CPU O(n^3), que para
# n=10000 tarda mucho más que el propio kernel GPU) y cambiar la llamada
# interna de run_and_validate de maxminv4(...) a maxmin(...) para perfilar
# kernel v1 en vez de v4. Recompilar fecuda_main antes de lanzar.
#
# Lanzar desde comparativa/: sbatch profile_kernel_v1.sh

cd ../build
/usr/local/cuda-13.3/bin/ncu --set full -k maxmin_threshold_kernel \
  -o ../comparativa/ncu_report_v1_n10000 -f ./fecuda_main
