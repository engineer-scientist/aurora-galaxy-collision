# Tier B run parameters.
#
# Sized from measurement: 5.42e11 interactions/s/tile across 2 nodes (job
# 8972089, 89% of the single-node figure). At 256 nodes x 12 tiles = 3072
# tiles that projects to ~1.7e15 interactions/s, so N=20M should cost about
# 0.24 s/step. The unknown is how MPI_Allgatherv of the 320 MB position array
# behaves at 3072 ranks; MAX_SECONDS below makes a pessimistic answer
# survivable rather than fatal.
NPART_B=20000000
DT_B=0.015           # -> 26000*0.015*4.715 = 1839 Myr = 1.84 Gyr
STEPS_B=26000
SNAP_EVERY_B=58      # -> ~449 snapshots
SNAP_STRIDE_B=10     # write 2M of 20M particles per snapshot (24 MB each)
EPS_B=0.04           # finer softening than Tier A, matching the higher resolution
MAX_SECONDS_B=28800  # stop the integration after 8 h, leaving the wall for post
HALF_B=90
