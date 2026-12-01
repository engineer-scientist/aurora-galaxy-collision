# Simulation of Two Galaxies Colliding on Aurora Supercomputer

A direct-summation N-body simulation of two disk galaxies merging, written in
SYCL + MPI and run on [Aurora](https://www.alcf.anl.gov/aurora), the exascale
system at Argonne National Laboratory.

No tree code, no particle mesh, no multipole approximation: every pair of
particles interacts with every other pair at every timestep. The only sources
of error are the softening length and the timestep, both easy to reason about.

## Start here

**[`results/2m-corrected/`](results/2m-corrected/)** — 2 million particles on a
genuinely bound orbit, with galaxies that were relaxed to equilibrium before
they collided. This is the one to trust.

The other two directories are kept because the comparison is instructive, not
because their physics is right. Both used initial conditions with a hyperbolic
orbit; see *What was wrong* below.

| run | particles | orbit | outcome |
|---|---|---|---|
| [`results/600k-hyperbolic/`](results/600k-hyperbolic/) | 600 k | unbound (E > 0) | *appears* to merge — a low-resolution artifact |
| [`results/20m-hyperbolic/`](results/20m-hyperbolic/) | 20 M | unbound (E > 0) | flyby, never returns — the correct outcome for those ICs |
| [`results/2m-corrected/`](results/2m-corrected/) | 2 M | **bound** (E = −20.5) | merges at 0.57 Gyr |

## The instructive part

The 600 k and 20 M runs used *identical* initial conditions and reached nearly
identical first pericentres — 16.4 and 16.8 kpc — then did opposite things.
The low-resolution run merged; the high-resolution one flew apart.

The high-resolution run is right. The orbital energy was positive, so the pair
was never bound. At 600 k particles, two-body relaxation between individual
particles adds a spurious drag on top of real dynamical friction, and that
numerical friction was enough to drag an unbound pair together.

**A merger that disappears when you add particles was never physics.**

## What was wrong, and what fixed it

| | early runs | corrected run |
|---|---|---|
| Orbit | hyperbolic — escape speed taken from the point-mass formula, so the pair launched at 110% of escape | bound: escape speed from the exact Plummer–Plummer energy `−GM₁M₂/√(d²+(a₁+a₂)²)` |
| Disk rotation | from spherical `M(<R)/R` — **3.3× too fast at 0.3 kpc** | measured by direct summation of the real in-plane force |
| Galaxy centres | **blown empty within 34 Myr**, refilling as a ring | hold steady |
| Toomre Q | 0.31 — the disk fragments | 1.4–1.7, stable |
| Rotation curve | ~122 km/s at 3 kpc | ~210 km/s, flat, Milky-Way-like |
| Central mass | no real bulge | compact 10¹⁰ M☉ bulge at 0.8 kpc |
| Halo sampling | untruncated — outermost particle at **54 Mpc** | truncated at 20 scale radii |
| Dispersions | arbitrary `0.15 v_c` | σ_R from Toomre Q, σ_z from vertical equilibrium, asymmetric drift from the radial Jeans equation |
| Disk equilibrium | still ringing at first pericentre | relaxed 640 Myr in isolation first |

The spherical-rotation bug was the most visible: inner stars were launched with
up to three times the orbital speed they should have had, flew outward, hollowed
out the centre of each galaxy, and fell back as an expanding ring.

## Units

G = 1 internally:

| quantity | 1 unit |
|---|---|
| length | 1 kpc |
| mass | 10¹⁰ M☉ |
| velocity | 207.4 km/s |
| time | 4.715 Myr |

## Performance, and the scaling wall

| run | nodes | ms/step | interactions/s |
|---|---|---|---|
| 600 k | 1 (6 of 12 tiles) | 98.9 | 3.64 × 10¹² |
| 20 M | 256 | 2513 | 1.59 × 10¹⁴ |
| 2 M corrected | 16 | 247 | 1.62 × 10¹³ |

Every rank keeps a full copy of all particle positions and `MPI_Allgatherv`s
them each step. The volume each *node* must receive therefore grows with
particle count no matter how many nodes share the work, so past a few nodes the
run is communication-bound: **16 nodes ran only 1.25× faster than 2**. Replacing
that replicated decomposition is the prerequisite for scaling further.

Cost tells the same story: the 20 M run consumed **~2,056 node-hours** and never
merged; the corrected 2 M run cost **~15** and did.

## Aurora notes worth knowing

- Each Max 1550 is two tiles. With the `frameworks` module loaded the runtime
  presents **12 devices per node** — launch with `-ppn 12` or half the GPUs idle.
- `debug` caps at 2 nodes / 1 hour; `debug-scaling` allows 1–256 nodes / 1 hour;
  production queues have a **256-node minimum**. There is no queue for a long
  small job.
- Only **one queued job per user**, so `qsub -W depend=` chains are rejected.
  Either fold stages into one job, or have a job submit its own successor
  (`run_long1.sh` does the latter).
- Compute nodes have no outbound network; login nodes do.

## Running it

```bash
make                                              # mpicxx -fsycl
python3 -m venv venv && ./venv/bin/pip install numpy matplotlib
./venv/bin/python make_ic.py --n 2000000 --sep 100000 --out ic_relax.bin
qsub run_tierc.sh        # relax, place on orbit, collide, render, encode, report
```

`--vfrac` selects the orbit: `<1` bound, `1.0` parabolic, `>1` hyperbolic flyby.

## Layout

```
nbody.cpp        SYCL + MPI solver; --snap-stride, --max-seconds, --final-state
make_ic.py       galaxies and orbit: measured rotation curve, Toomre Q, Jeans drift
place_orbit.py   puts two relaxed galaxies onto an encounter orbit
render.py        snapshots -> PNG frames (parallel)
report.py        generates the PDF; all claims derived from the data
run_tierc.sh     the corrected pipeline, end to end in one job
run_long1/2.sh   a longer run, split across two jobs via restart state
examples/        a minimal SYCL device-enumeration + SAXPY benchmark
```

## What this model leaves out

No gas, so no star formation, shocks or feedback. Real colliding galaxies light
up with newborn stars exactly where these images show the densest tidal
features. Treat them as a map of where the mass goes, not a picture of what a
telescope would see.

The disk is also warmer than a real spiral (σ_R ≈ 0.4 v_c mid-disk). Stability
at this surface density demands it, because the Plummer halo has a 20 kpc core
and puts little mass centrally; an NFW-like halo would allow a colder disk with
crisper spiral structure.
