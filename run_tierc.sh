#!/bin/bash
#PBS -N gal-tierc
#PBS -A DD_plasma_physics
#PBS -q debug-scaling
#PBS -l select=16
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -j oe
#PBS -o out/tierc.log

# The corrected galaxy collision, end to end in one job so it needs nobody
# watching: relax the galaxies, place them on a bound orbit, run the
# encounter, render, encode, report.
#
# If a relaxed state already exists from an earlier job, that step is skipped
# rather than repeated - this job may be queued behind the relaxation run that
# produces it.

cd "$PBS_O_WORKDIR" || exit 1
source ./config_c.sh
mkdir -p snaps_c frames_c out artifacts_c relax_snaps
rm -f artifacts_c/PIPELINE_DONE artifacts_c/PIPELINE_FAILED

echo "=== gal-tierc start $(date) ==="
module load frameworks >/dev/null 2>&1

# ---- 1. settle each galaxy in isolation -------------------------------
if [ -s relaxed_state.bin ]; then
    echo "=== relaxed state already present, skipping relaxation ==="
else
    echo "=== relax $(date) ==="
    [ -s ic_relax.bin ] || ./venv/bin/python make_ic_v2.py \
        --n "$NPART_C" --sep 100000 --out ic_relax.bin || exit 1
    mpiexec -n 192 -ppn 12 ./nbody --ic ic_relax.bin --out relax_snaps \
        --dt "$DT_C" --steps "$RELAX_STEPS" --snap-every 3000 --eps "$EPS_C" \
        --snap-stride 8 --final-state relaxed_state.bin 2>&1 | tail -20
    [ -s relaxed_state.bin ] || { echo "relaxation produced no state" \
        | tee artifacts_c/PIPELINE_FAILED; exit 1; }
fi

# ---- 2. put the settled galaxies on the encounter orbit ---------------
echo "=== place on orbit $(date) ==="
./venv/bin/python place_orbit.py --state relaxed_state.bin \
    --out ic_encounter.bin --sep 60 --rperi 12 --vfrac "$VFRAC" || exit 1

# ---- 3. the encounter --------------------------------------------------
echo "=== encounter $(date) ==="
mpiexec -n 192 -ppn 12 ./nbody --ic ic_encounter.bin --out snaps_c \
    --dt "$DT_C" --steps "$STEPS_C" --snap-every "$SNAP_EVERY_C" \
    --eps "$EPS_C" --snap-stride "$SNAP_STRIDE_C" \
    --max-seconds "$MAX_SECONDS_C" 2>&1 | tee out/sim_c.log
echo "=== sim rc=${PIPESTATUS[0]}  $(date) ==="

NSNAP=$(ls snaps_c/snap_*.bin 2>/dev/null | wc -l)
echo "snapshots: $NSNAP"
[ "$NSNAP" -ge 2 ] || { echo "too few snapshots" | tee artifacts_c/PIPELINE_FAILED; exit 1; }

# ---- 4. pictures and prose --------------------------------------------
echo "=== render $(date) ==="
./venv/bin/python render.py --snaps snaps_c --ic ic_encounter.bin --out frames_c \
    --px 1080 --half "$HALF_C" --dt "$DT_C" --snap-every "$SNAP_EVERY_C" \
    --stride "$SNAP_STRIDE_C" --workers 64 || echo "RENDER FAILED"

echo "=== encode $(date) ==="
module load ffmpeg >/dev/null 2>&1
ffmpeg -y -loglevel warning -framerate 30 -i frames_c/frame_%05d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
    artifacts_c/collision_corrected.mp4 || echo "ENCODE FAILED"

echo "=== report $(date) ==="
./venv/bin/python report.py --snaps snaps_c --ic ic_encounter.bin \
    --simlog out/sim_c.log --out artifacts_c/galaxy_collision_report_corrected.pdf \
    --dt "$DT_C" --snap-every "$SNAP_EVERY_C" --half "$HALF_C" \
    --stride "$SNAP_STRIDE_C" || echo "REPORT FAILED"

cp -f nbody.cpp make_ic_v2.py place_orbit.py render.py report.py config_c.sh \
      run_tierc.sh Makefile artifacts_c/ 2>/dev/null
cp -f out/sim_c.log artifacts_c/ 2>/dev/null
echo "=== artifacts ==="; ls -la artifacts_c/
date > artifacts_c/PIPELINE_DONE
echo "=== gal-tierc done $(date) ==="
