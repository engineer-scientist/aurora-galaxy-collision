# Corrected run ("Tier C") parameters.
#
# Measured throughput: 5.42e11 interactions/s per GPU tile. 16 nodes x 12
# tiles = 192 tiles, so N=2M costs roughly 0.055 s/step.
NPART_C=2000000
DT_C=0.015
STEPS_C=28000        # 28000 * 0.015 * 4.715 = 1980 Myr of encounter
SNAP_EVERY_C=62      # -> ~452 snapshots
SNAP_STRIDE_C=1      # 2M particles per snapshot; storage is not the constraint
EPS_C=0.05
RELAX_STEPS=9000     # ~640 Myr of isolation before the encounter
MAX_SECONDS_C=2100   # stop the encounter cleanly after 35 min, leave time for post
HALF_C=90
VFRAC=0.55           # bound orbit: E < 0, semi-major axis ~52 kpc
