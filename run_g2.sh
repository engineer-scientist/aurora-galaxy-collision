#!/bin/bash
#PBS -N gal-g2
#PBS -A DD_plasma_physics
#PBS -q debug-scaling
#PBS -l select=16
#PBS -l walltime=01:00:00
#PBS -l filesystems=home
#PBS -j oe
#PBS -o /home/sarthaksharma/galaxies-run/g2.log

# Second half, continuing from gal-g1's restart, then post-processing over
# both halves. Same --snap-every in both, and the restart resumes exactly at a
# snapshot boundary, so the stitched sequence is evenly sampled throughout.

date > /home/sarthaksharma/galaxies-run/G2_STARTED
W=/home/sarthaksharma/galaxies-run
VENV=$W/venv/bin/python
export MPLCONFIGDIR=/home/sarthaksharma/.mplcache

cd "$W" || exit 1
module load frameworks
mkdir -p snaps2 frames_all artifacts

[ -s state1.bin ] || { echo "no restart state"; exit 1; }

echo "=== gal-g2 start $(date) ==="
mpiexec -n 192 -ppn 12 ./nbody --ic state1.bin --out snaps2 \
    --dt 0.015 --steps 11730 --snap-every 34 --eps 0.05 --snap-stride 1 \
    --max-seconds 2500 --final-state state2.bin 2>&1 | tee sim2.log
echo "=== sim rc=${PIPESTATUS[0]} $(date) ==="

echo "=== stitch $(date) ==="
rm -rf snaps_all && mkdir -p snaps_all
i=0
for f in $(ls snaps1/snap_*.bin | sort); do
    ln -sf "$W/$f" "$(printf 'snaps_all/snap_%05d.bin' $i)"; i=$((i+1))
done
for f in $(ls snaps2/snap_*.bin | sort | tail -n +2); do
    ln -sf "$W/$f" "$(printf 'snaps_all/snap_%05d.bin' $i)"; i=$((i+1))
done
echo "combined snapshots: $i"

echo "=== render $(date) ==="
"$VENV" render.py --snaps snaps_all --ic ic_encounter.bin --out frames_all \
    --px 1080 --half 90 --dt 0.015 --snap-every 34 --stride 1 --workers 64 \
    || echo "RENDER FAILED"

module load ffmpeg
echo "=== encode $(date) ==="
ffmpeg -y -loglevel warning -framerate 30 -i frames_all/frame_%05d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
    artifacts/collision_long.mp4 || echo "ENCODE FAILED"

echo "=== gif $(date) ==="
ffmpeg -y -loglevel warning -i artifacts/collision_long.mp4 \
    -vf "fps=12,scale=420:-1:flags=lanczos,palettegen=stats_mode=diff" gifpal2.png \
    || echo "PALETTE FAILED"
ffmpeg -y -loglevel warning -i artifacts/collision_long.mp4 -i gifpal2.png \
    -lavfi "fps=12,scale=420:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3" \
    artifacts/collision_long.gif || echo "GIF FAILED"

echo "=== report $(date) ==="
"$VENV" report.py --snaps snaps_all --ic ic_encounter.bin --simlog sim1.log \
    --out artifacts/galaxy_collision_report_long.pdf \
    --dt 0.015 --snap-every 34 --half 90 --stride 1 || echo "REPORT FAILED"

cp -f nbody.cpp render.py report.py run_g1.sh run_g2.sh sim1.log sim2.log artifacts/ 2>/dev/null
echo "=== artifacts ==="; ls -la artifacts/
date > artifacts/PIPELINE_DONE
echo "=== gal-g2 done $(date) ==="
