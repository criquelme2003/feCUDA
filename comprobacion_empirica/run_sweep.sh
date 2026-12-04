#!/bin/bash -l
#SBATCH -n 1
#SBATCH --job-name=sweep
#SBATCH --cpus-per-task=8
#SBATCH --no-requeue
#SBATCH --output=logs.%x.%j

source /home/criquelme/miniconda3/bin/activate
conda activate fecuda

# El .so de forgethreads queda en la raíz del repo (LIBRARY_OUTPUT_DIRECTORY).
export PYTHONPATH="$(cd .. && pwd):$PYTHONPATH"
python sweep_n_block.py "$@"
