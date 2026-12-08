#!/bin/bash
#SBATCH --job-name=mobi_zi_egta
#SBATCH --partition=standard
#SBATCH --time=10-00:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=36          # reps are multiprocessed across these cores
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=5g
##SBATCH --gres=gpu:1               # NOT needed: sim is CPU-bound (parallel reps)
#SBATCH --account=wellman98

# ---------- job array: one holding-period per task ----------
# Paper sweep (ICAIF '25, Sec 5.1): HP = 0, 20, 40, ..., 380  -> 20 tasks.
HOLDING_PERIODS=(0 20 40 60 80 100 120 140 160 180 200 220 240 260 280 300 320 340 360 380)
# To launch, run:  sbatch --array=0-$(( ${#HOLDING_PERIODS[@]} - 1 )) $0
#   (i.e. --array=0-19)

HP=${HOLDING_PERIODS[$SLURM_ARRAY_TASK_ID]}

echo "Running EGTA for holding_period=$HP  (task $SLURM_ARRAY_TASK_ID / $SLURM_ARRAY_TASK_COUNT)"

echo "Job Id              : $SLURM_JOB_ID"
echo "Node list           : $SLURM_NODELIST"
echo "CPUs per task       : $SLURM_CPUS_PER_TASK"

module load gcc           # Great Lakes provides GCC via modules

# --------- Python environment ---------
# EDIT THIS to point at your Great Lakes virtualenv (the repo's local ./env is
# this laptop's venv and will not exist on the cluster).
source $HOME/venv/bin/activate

# --------- Run experiment ---------
# Paper config (28 MOBI + 40 background, reps=50000) is baked into the driver.
python3 -u examples/run_mobi_zi_role_symmetric_analysis.py \
        --holding-period "$HP" \
        --output-root results/rsg_mobi_zi_egta_batch
