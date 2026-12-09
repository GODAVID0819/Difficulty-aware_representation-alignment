#!/usr/bin/env bash
#SBATCH --job-name=spatial-monitor
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
worker=${1:?}
attempt=${2:?}
# afterany also covers failures before the first Python process starts.
for _ in {1..30}; do
    state=$(sacct -X -nP -j "$worker" -o JobIDRaw,State | awk -F'|' -v job="$worker" '$1==job {print $2}')
    case "$state" in
        COMPLETED) test -s "$SPATIAL_OUT/main/summary.json" && exit 0; break ;;
        CANCELLED*|PREEMPTED|TIMEOUT|NODE_FAIL|BOOT_FAIL|FAILED|OUT_OF_MEMORY|DEADLINE|REVOKED) break ;;
        *) sleep 5 ;;
    esac
done
echo "Worker $worker ended in state '$state', attempt $attempt"
[[ -n "$state" && "$state" != RUNNING && "$state" != PENDING && "$state" != COMPLETING ]]
[[ -z $(squeue -h -j "$worker" --states=running,pending,completing 2>/dev/null || true) ]]
# Bound retries for deterministic runtime failures; interruptions resume by shard.
if [[ "$state" == FAILED || "$state" == OUT_OF_MEMORY || "$state" == COMPLETED ]]; then
    [[ "$attempt" -lt 4 ]] || exit 1
fi
bash hpc/torch/spatial/submit.sh "$((attempt+1))"
