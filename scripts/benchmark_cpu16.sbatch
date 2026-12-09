#!/usr/bin/env bash
# Submit only when the user explicitly requests a new benchmark allocation.
#SBATCH --job-name=nuclr-embed-cpu16
#SBATCH --account=dyer1-lab
#SBATCH --partition=genoa-std-mem
#SBATCH --qos=genoa-std
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/.working/cpu16-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Must run as a Slurm batch job}"
project_root=$PWD
checkpoint=runs/allen-ibl-parcc-30epochs-compiled-20261123/checkpoints/gz0dvh7u/epoch_30.pt
checkpoint=$(PYTHONPATH="$project_root" .venv/bin/python -c 'from src.artifacts.lifecycle import resolve_path; import sys; print(resolve_path(sys.argv[1]))' "$checkpoint")
output="artifacts/.working/benchmark/cpu-extraction-16-${SLURM_JOB_ID}"
[[ ${SLURM_CPUS_PER_TASK:?} -eq 16 && -f "$checkpoint" && ! -e "$output" ]]

run_step() {
    local step_cpus=$1
    shift
    srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$step_cpus" --cpu-bind=cores \
        /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$project_root" \
        "$project_root/.venv/bin/python" -u scripts/benchmark_cpu_extraction.py \
        "$@" --output "$output"
}

# 96 windows, stratified across all three datasets and probe population sizes.
# Keep the first result even if the one-hour limit prevents completing repeats.
run_step 1 prepare --checkpoint "$checkpoint" --tasks-per-stratum 4 --windows-per-task 2
for setting in '4 1' '2 1' '2 2' '4 2'; do
    read -r threads repeat <<< "$setting"
    run_step 16 pass --cpus 16 --threads "$threads" --repeat "$repeat"
done
run_step 1 summarize --cpu-budgets 16
echo "Benchmark complete: $output/summary.json"
