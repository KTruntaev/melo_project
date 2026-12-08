#!/bin/bash
#SBATCH --job-name=mobi_zi_test
#SBATCH --partition=standard
#SBATCH --time=10:00:00           # 10 h should finish a tiny pilot run
#SBATCH --nodes=1
#SBATCH --cpus-per-task=36         # reps are multiprocessed across these cores
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=4g
#SBATCH --account=wellman98

# GPU not needed: the simulation is CPU-bound (parallel reps).
##SBATCH --gres=gpu:1

HP=20   # single holding-period value to profile (on the paper grid)

echo "Pilot EGTA run (holding_period=$HP)"

echo "Job Id              : $SLURM_JOB_ID"
echo "Node list           : $SLURM_NODELIST"
echo "CPUs per task       : $SLURM_CPUS_PER_TASK"

module load gcc

# Activate your Python environment
# EDIT THIS to point at your Great Lakes virtualenv (the repo's local ./env is
# this laptop's venv and will not exist on the cluster).
source $HOME/venv/bin/activate

# Write output to a scratch sub-folder so prod results stay clean
OUT_DIR="results/pilot_egta_$SLURM_JOB_ID"

python3 -u examples/run_mobi_zi_role_symmetric_analysis.py \
        --holding-period $HP \
        --output-root $OUT_DIR

# BASIC RESOURCE USAGE SUMMARY
seff $SLURM_JOB_ID || true 