#!/bin/bash
#SBATCH --job-name=reshard-test
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=outputs/slurm/%x-%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
.venv-trust/bin/python -u resume/test_reshard.py
