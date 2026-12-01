#!/bin/bash
#PBS -N gal-tierb
#PBS -A DD_plasma_physics
#PBS -q prod
#PBS -l select=256
#PBS -l walltime=10:00:00
#PBS -l filesystems=home:flare
#PBS -j oe
#PBS -o out/tierb.log

# Tier B: 20M particles on 256 Aurora nodes, all 12 GPU tiles per node.
#
# Self-contained on purpose. Simulation, rendering, encoding and the report
# all happen inside this one job, so nothing has to resubmit on anyone's
# behalf and the whole pipeline completes whether or not a laptop somewhere
# is switched on.
#
# The integration carries its own time budget (MAX_SECONDS_B). If the run is
# slower than projected it stops cleanly at a snapshot boundary and the
# post-processing still runs over whatever was produced, rather than the
# scheduler killing everything at the wall with no video and no report.

cd "$PBS_O_WORKDIR" || exit 1
source ./config_b.sh
mkdir -p snaps_b frames_b out artifacts_b

rm -f artifacts_b/PIPELINE_DONE artifacts_b/PIPELINE_FAILED
echo "=== gal-tierb start $(date) ==="
echo "N=$NPART_B steps=$STEPS_B dt=$DT_B eps=$EPS_B stride=$SNAP_STRIDE_B budget=${MAX_SECONDS_B}s"

module load frameworks >/dev/null 2>&1

mpiexec -n 3072 -ppn 12 ./nbody \
    --ic ic_20m.bin --out snaps_b \
    --dt "$DT_B" --steps "$STEPS_B" --snap-every "$SNAP_EVERY_B" \
    --eps "$EPS_B" --snap-stride "$SNAP_STRIDE_B" \
    --max-seconds "$MAX_SECONDS_B" 2>&1 | tee out/sim_b.log
SIM_RC=${PIPESTATUS[0]}
echo "=== sim rc=$SIM_RC  $(date) ==="

NSNAP=$(ls snaps_b/snap_*.bin 2>/dev/null | wc -l)
echo "snapshots produced: $NSNAP"
if [ "$NSNAP" -lt 2 ]; then
    echo "too few snapshots to post-process" | tee artifacts_b/PIPELINE_FAILED
    exit 1
fi

# Each stage runs even if an earlier one failed, so one broken tool does not
# cost us the rest of the output.
echo "=== render $(date) ==="
./venv/bin/python render.py --snaps snaps_b --ic ic_20m.bin --out frames_b \
    --px 1080 --half "$HALF_B" --dt "$DT_B" --snap-every "$SNAP_EVERY_B" \
    --stride "$SNAP_STRIDE_B" --workers 64 || echo "RENDER FAILED"

echo "=== encode $(date) ==="
module load ffmpeg >/dev/null 2>&1
ffmpeg -y -loglevel warning -framerate 30 -i frames_b/frame_%05d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
    artifacts_b/collision_20M.mp4 || echo "ENCODE FAILED"

echo "=== report $(date) ==="
./venv/bin/python report.py --snaps snaps_b --ic ic_20m.bin --simlog out/sim_b.log \
    --out artifacts_b/galaxy_collision_report_20M.pdf \
    --dt "$DT_B" --snap-every "$SNAP_EVERY_B" --half "$HALF_B" \
    --stride "$SNAP_STRIDE_B" || echo "REPORT FAILED"

cp -f nbody.cpp make_ic.py render.py report.py config_b.sh Makefile run_tierb.sh \
      artifacts_b/ 2>/dev/null
cp -f out/sim_b.log artifacts_b/ 2>/dev/null

echo "=== artifacts ==="; ls -la artifacts_b/
date > artifacts_b/PIPELINE_DONE
echo "=== gal-tierb done $(date) ==="
