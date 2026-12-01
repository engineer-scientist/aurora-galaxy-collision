#!/bin/bash
#PBS -N gal-long1
#PBS -A DD_plasma_physics
#PBS -q debug-scaling
#PBS -l select=16
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -j oe
#PBS -o out/long1.log

# First half of a longer encounter, from the same initial conditions the
# corrected run used. Writes a full restart state so the second job continues
# rather than starting over - the previous run could not be continued because
# its encounter stage never wrote one, and snapshots hold positions only.
#
# 11016 steps = 324 snapshots at snap-every 34. Measured cost is 247 ms/step
# at this size and node count, so ~45 min; MAX_SECONDS stops it cleanly at a
# snapshot boundary if it runs long.

cd "$PBS_O_WORKDIR" || exit 1
module load frameworks >/dev/null 2>&1
mkdir -p snaps_l1 out
rm -f state_l1.bin

echo "=== gal-long1 start $(date) ==="
mpiexec -n 192 -ppn 12 ./nbody --ic ic_encounter.bin --out snaps_l1 \
    --dt 0.015 --steps 11016 --snap-every 34 --eps 0.05 --snap-stride 1 \
    --max-seconds 2880 --final-state state_l1.bin 2>&1 | tee out/sim_l1.log
echo "=== rc=${PIPESTATUS[0]} $(date) ==="
ls -la state_l1.bin
echo "snapshots: $(ls snaps_l1/snap_*.bin | wc -l)"

# Chain the second half ourselves. Two jobs cannot both sit in the queue
# (one queued job per user here), so the follow-up is submitted from inside
# this one once the restart state exists. That also means the pair completes
# without anyone being logged in to push it along.
if [ -s state_l1.bin ]; then
    echo "=== submitting gal-long2 $(date) ==="
    cd "$PBS_O_WORKDIR" || exit 0
    QSUB=$(command -v qsub || echo /opt/pbs/bin/qsub)
    "$QSUB" run_long2.sh || echo "FOLLOW-UP SUBMIT FAILED - submit run_long2.sh by hand"
else
    echo "no restart state written; not chaining"
fi
