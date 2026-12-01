#!/bin/bash
#PBS -N gal-long2
#PBS -A DD_plasma_physics
#PBS -q debug-scaling
#PBS -l select=16
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -j oe
#PBS -o out/long2.log

# Second half, continuing from the restart written by gal-long1, then all the
# post-processing over both halves together.
#
# Both halves use the same --snap-every, and the restart resumes exactly at a
# snapshot boundary, so concatenating them gives a uniformly sampled sequence:
# frame index * snap_every * dt is the true elapsed time throughout.

cd "$PBS_O_WORKDIR" || exit 1
module load frameworks >/dev/null 2>&1
mkdir -p snaps_l2 out artifacts_l frames_l
rm -f artifacts_l/PIPELINE_DONE artifacts_l/PIPELINE_FAILED

if [ ! -s state_l1.bin ]; then
    echo "no restart state from gal-long1" | tee artifacts_l/PIPELINE_FAILED
    exit 1
fi

echo "=== gal-long2 start $(date) ==="
mpiexec -n 192 -ppn 12 ./nbody --ic state_l1.bin --out snaps_l2 \
    --dt 0.015 --steps 8500 --snap-every 34 --eps 0.05 --snap-stride 1 \
    --max-seconds 2100 --final-state state_l2.bin 2>&1 | tee out/sim_l2.log
echo "=== sim rc=${PIPESTATUS[0]} $(date) ==="

# ---- stitch the two halves into one sequence --------------------------
echo "=== stitch $(date) ==="
rm -rf snaps_long && mkdir -p snaps_long
i=0
for f in $(ls snaps_l1/snap_*.bin | sort); do
    ln -sf "$PWD/$f" "$(printf 'snaps_long/snap_%05d.bin' $i)"; i=$((i+1))
done
# drop the first snapshot of the second half: it is the same state as the
# last snapshot of the first, just written again at restart
for f in $(ls snaps_l2/snap_*.bin | sort | tail -n +2); do
    ln -sf "$PWD/$f" "$(printf 'snaps_long/snap_%05d.bin' $i)"; i=$((i+1))
done
echo "combined snapshots: $i"
[ "$i" -ge 10 ] || { echo "too few snapshots" | tee artifacts_l/PIPELINE_FAILED; exit 1; }

echo "=== render $(date) ==="
./venv/bin/python render.py --snaps snaps_long --ic ic_encounter.bin --out frames_l \
    --px 1080 --half 90 --dt 0.015 --snap-every 34 --stride 1 --workers 64 \
    || echo "RENDER FAILED"

echo "=== encode mp4 $(date) ==="
module load ffmpeg >/dev/null 2>&1
ffmpeg -y -loglevel warning -framerate 30 -i frames_l/frame_%05d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
    artifacts_l/collision_long.mp4 || echo "ENCODE FAILED"

echo "=== encode gif $(date) ==="
# two passes: build an optimised palette, then map onto it. A GIF is limited
# to 256 colours, so a generated palette matters far more than resolution.
ffmpeg -y -loglevel warning -i artifacts_l/collision_long.mp4 \
    -vf "fps=12,scale=420:-1:flags=lanczos,palettegen=stats_mode=diff" \
    /tmp/gifpal.png || echo "PALETTE FAILED"
ffmpeg -y -loglevel warning -i artifacts_l/collision_long.mp4 -i /tmp/gifpal.png \
    -lavfi "fps=12,scale=420:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3" \
    artifacts_l/collision_long.gif || echo "GIF FAILED"

echo "=== report $(date) ==="
cat out/sim_l1.log out/sim_l2.log > out/sim_long.log 2>/dev/null
./venv/bin/python report.py --snaps snaps_long --ic ic_encounter.bin \
    --simlog out/sim_l1.log --out artifacts_l/galaxy_collision_report_long.pdf \
    --dt 0.015 --snap-every 34 --half 90 --stride 1 || echo "REPORT FAILED"

cp -f nbody.cpp make_ic_v2.py place_orbit.py render.py report.py \
      run_long1.sh run_long2.sh Makefile artifacts_l/ 2>/dev/null
cp -f out/sim_l1.log out/sim_l2.log artifacts_l/ 2>/dev/null
echo "=== artifacts ==="; ls -la artifacts_l/
date > artifacts_l/PIPELINE_DONE
echo "=== gal-long2 done $(date) ==="
