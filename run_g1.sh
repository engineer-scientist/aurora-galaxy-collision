#!/bin/bash
#PBS -N gal-g1
#PBS -A DD_plasma_physics
#PBS -q debug-scaling
#PBS -l select=16
#PBS -l walltime=01:00:00
#PBS -l filesystems=home
#PBS -j oe
#PBS -o /home/sarthaksharma/galaxies-run/g1.log

# Runs entirely out of /home: the Flare project quota is 1 MB, and an earlier
# attempt requesting filesystems=home:flare was failed by PBS before the
# script ever ran. Nothing here touches Flare - the venv is a local copy.
#
# Self-sufficient by design: renders its own video, GIF and report before
# chaining the second half, so a deliverable exists even if the follow-up
# never gets scheduled.

date > /home/sarthaksharma/galaxies-run/G1_STARTED    # did the script run at all?
W=/home/sarthaksharma/galaxies-run
VENV=$W/venv/bin/python
export MPLCONFIGDIR=/home/sarthaksharma/.mplcache

cd "$W" || exit 1
module load frameworks
mkdir -p snaps1 frames artifacts

echo "=== gal-g1 start $(date) ==="
mpiexec -n 192 -ppn 12 ./nbody --ic ic_encounter.bin --out snaps1 \
    --dt 0.015 --steps 11730 --snap-every 34 --eps 0.05 --snap-stride 1 \
    --max-seconds 2700 --final-state state1.bin 2>&1 | tee sim1.log
echo "=== sim rc=${PIPESTATUS[0]} $(date) ==="
echo "snapshots: $(ls snaps1/snap_*.bin 2>/dev/null | wc -l)"

echo "=== render $(date) ==="
"$VENV" render.py --snaps snaps1 --ic ic_encounter.bin --out frames \
    --px 1080 --half 90 --dt 0.015 --snap-every 34 --stride 1 --workers 64 \
    || echo "RENDER FAILED"

module load ffmpeg
echo "=== encode $(date) ==="
ffmpeg -y -loglevel warning -framerate 30 -i frames/frame_%05d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
    artifacts/collision_part1.mp4 || echo "ENCODE FAILED"

echo "=== gif $(date) ==="
ffmpeg -y -loglevel warning -i artifacts/collision_part1.mp4 \
    -vf "fps=12,scale=420:-1:flags=lanczos,palettegen=stats_mode=diff" gifpal.png \
    || echo "PALETTE FAILED"
ffmpeg -y -loglevel warning -i artifacts/collision_part1.mp4 -i gifpal.png \
    -lavfi "fps=12,scale=420:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3" \
    artifacts/collision_part1.gif || echo "GIF FAILED"

echo "=== report $(date) ==="
"$VENV" report.py --snaps snaps1 --ic ic_encounter.bin --simlog sim1.log \
    --out artifacts/report_part1.pdf --dt 0.015 --snap-every 34 --half 90 --stride 1 \
    || echo "REPORT FAILED"

ls -la artifacts/
date > artifacts/PART1_DONE

if [ -s state1.bin ]; then
    echo "=== submitting gal-g2 $(date) ==="
    QSUB=$(command -v qsub || echo /opt/pbs/bin/qsub)
    "$QSUB" "$W/run_g2.sh" || echo "FOLLOW-UP SUBMIT FAILED - run: qsub $W/run_g2.sh"
fi
echo "=== gal-g1 done $(date) ==="
