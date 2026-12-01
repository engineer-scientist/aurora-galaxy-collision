#!/usr/bin/env python3
"""Put two relaxed galaxies onto an encounter orbit.

Takes a restart state from a run where the two galaxies sat far apart and
evolved in isolation, re-centres each one on its own disk, and offsets them
onto the chosen two-body orbit. Starting the encounter from settled galaxies
avoids the transient each one goes through while finding its own equilibrium -
a ring wave that would otherwise still be crossing the disk at first
pericentre.
"""
import argparse
import numpy as np

HALO_A = 20.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="relaxed restart state")
    ap.add_argument("--out", default="ic_encounter.bin")
    ap.add_argument("--sep", type=float, default=60.0)
    ap.add_argument("--rperi", type=float, default=12.0)
    ap.add_argument("--vfrac", type=float, default=0.55)
    args = ap.parse_args()

    with open(args.state, "rb") as f:
        n = int(np.fromfile(f, np.int64, 1)[0])
        pos = np.fromfile(f, np.float32, 3 * n).reshape(n, 3).astype(np.float64)
        vel = np.fromfile(f, np.float32, 3 * n).reshape(n, 3).astype(np.float64)
        mass = np.fromfile(f, np.float32, n).astype(np.float64)
        kind = np.fromfile(f, np.int32, n)

    A, B = kind < 3, kind >= 3
    dA, dB = kind == 2, kind == 5           # disks, for a robust centre

    # Medians, not means: the haloes have long tails and a mean centroid is
    # dragged around by a handful of distant particles.
    for sel, dsel in ((A, dA), (B, dB)):
        pos[sel] -= np.median(pos[dsel], axis=0)
        vel[sel] -= np.median(vel[dsel], axis=0)

    MA, MB = mass[A].sum(), mass[B].sum()
    Mgal = 0.5 * (MA + MB)
    Mtot = MA + MB
    d = args.sep
    mu = MA * MB / Mtot
    W = -MA * MB / np.sqrt(d * d + (2.0 * HALO_A) ** 2)
    v_esc = np.sqrt(-2.0 * W / mu)
    v_mag = args.vfrac * v_esc

    v_t = np.sqrt(2.0 * Mtot * args.rperi) / d
    if v_t > 0.95 * v_mag:
        v_t = 0.95 * v_mag
    v_r = -np.sqrt(max(0.0, v_mag * v_mag - v_t * v_t))
    E = 0.5 * mu * v_mag * v_mag + W
    a_orb = -MA * MB / (2.0 * E) if E < 0 else np.inf

    pos[A] += np.array([-d / 2, 0.0, 0.0]); vel[A] += np.array([-v_r / 2, -v_t / 2, 0.0])
    pos[B] += np.array([+d / 2, 0.0, 0.0]); vel[B] += np.array([+v_r / 2, +v_t / 2, 0.0])

    pos32, vel32 = pos.astype(np.float32), vel.astype(np.float32)
    mass32 = mass.astype(np.float32)
    vel32 -= ((vel32 * mass32[:, None]).sum(0) / mass32.sum()).astype(np.float32)

    with open(args.out, "wb") as f:
        np.array([n], dtype=np.int64).tofile(f)
        pos32.tofile(f); vel32.tofile(f); mass32.tofile(f); kind.astype(np.int32).tofile(f)

    print(f"wrote {args.out}: N={n}")
    print(f"  M_A={MA:.2f}  M_B={MB:.2f}  (1e10 Msun each galaxy ~ {Mgal:.1f})")
    print(f"  sep={d} kpc  v_esc={v_esc:.4f}  vfrac={args.vfrac}  v_mag={v_mag:.4f}")
    print(f"  v_r={v_r:.4f}  v_t={v_t:.4f}")
    print(f"  orbital energy E={E:+.3f} -> {'BOUND' if E < 0 else 'UNBOUND'}"
          + (f", semi-major axis {a_orb:.0f} kpc" if E < 0 else ""))


if __name__ == "__main__":
    main()
