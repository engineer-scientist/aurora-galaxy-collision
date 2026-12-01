#!/usr/bin/env python3
"""Initial conditions for a two-galaxy encounter.

Internal units set G = 1:
    [L] = 1 kpc      [M] = 1e10 Msun      [V] = 207.4 km/s      [T] = 4.715 Myr

Each galaxy has three components:

    halo    Plummer sphere, 4e11 Msun, 20 kpc  - most of the mass
    bulge   Plummer sphere, 1e10 Msun, 0.8 kpc - the central concentration
    disk    exponential, 5e10 Msun, Rd 3.5 kpc, thickness 0.3 kpc

The bulge is not decoration. Without a centrally concentrated component the
epicyclic frequency in the inner disk is far too low, Toomre Q falls to ~0.3,
and the disk fragments within a few tens of Myr.

Disk kinematics are derived, not guessed:

  * the circular speed is *measured* from the sampled particles by direct
    summation of the in-plane force, so it automatically includes the halo,
    the bulge, the disk's own flattening and the softening. Using the
    spherical enclosed mass M(<R)/R instead overestimates the speed in the
    inner disk by up to 3x - exterior disk mass pulls a star outward, which a
    spherical shell would not - and that error blows a hole in the centre of
    the galaxy within 30 Myr.
  * the radial dispersion is set from a target Toomre Q.
  * the mean rotation is reduced below the circular speed by the asymmetric
    drift implied by the radial Jeans equation.
  * the vertical dispersion is set for equilibrium of an isothermal sheet.

Output (flat binary):
    int64   N
    float32 pos[N][3]
    float32 vel[N][3]
    float32 mass[N]
    int32   type[N]      0,1,2 = halo,bulge,disk of galaxy A;  3,4,5 = galaxy B
"""
import argparse
import numpy as np

HALO_M, HALO_A = 40.0, 20.0
BULGE_M, BULGE_A = 1.0, 0.8
DISK_M, DISK_RD, DISK_ZD = 5.0, 3.5, 0.3
TOOMRE_Q = 1.5
SOFTENING = 0.05


def _directions(k, rng):
    u = rng.uniform(-1.0, 1.0, k)
    phi = rng.uniform(0.0, 2.0 * np.pi, k)
    s = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    return np.stack([s * np.cos(phi), s * np.sin(phi), u], axis=1)


def sample_plummer(n, M, a, rng, rmax_factor=20.0):
    """Exact isotropic Plummer sampling, truncated at rmax_factor scale radii.

    The untruncated profile extends to infinity; sampling the enclosed-mass
    fraction right up to 1 strands a few particles tens of megaparsecs out,
    which contributes nothing and poisons any mass-weighted centroid."""
    m_max = (1.0 + rmax_factor ** -2) ** -1.5
    m = rng.uniform(1e-10, m_max, n)
    r = a / np.sqrt(m ** (-2.0 / 3.0) - 1.0)
    pos = r[:, None] * _directions(n, rng)

    q = np.empty(n)
    todo = np.arange(n)
    while todo.size:                      # rejection on g(q) = q^2 (1-q^2)^{7/2}
        x = rng.uniform(0.0, 1.0, todo.size)
        y = rng.uniform(0.0, 0.1, todo.size)
        ok = y < x * x * (1.0 - x * x) ** 3.5
        q[todo[ok]] = x[ok]
        todo = todo[~ok]

    v_esc = np.sqrt(2.0 * M / a) * (1.0 + r * r / (a * a)) ** -0.25
    return pos, (q * v_esc)[:, None] * _directions(n, rng)


def sample_disk_positions(n, Rd, zd, rng):
    R = rng.gamma(2.0, Rd, n)                     # p(R) ~ R exp(-R/Rd)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    z = zd * np.arctanh(rng.uniform(-0.999, 0.999, n))   # sech^2 profile
    return np.stack([R * np.cos(phi), R * np.sin(phi), z], axis=1)


def measure_vc(pos, mass, radii, eps, n_azimuth=4):
    """Circular speed in the disk plane, by direct summation over the actual
    particles. Averaged over a few azimuths to beat down sampling noise."""
    eps2 = eps * eps
    vc = np.empty(len(radii))
    for i, R in enumerate(radii):
        inward = 0.0
        for phi in np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False):
            probe = np.array([R * np.cos(phi), R * np.sin(phi), 0.0])
            d = pos - probe
            inv3 = ((d * d).sum(1) + eps2) ** -1.5
            # component of the acceleration pointing back at the axis
            acc = (mass * inv3)[:, None] * d
            inward += -(acc[:, 0] * np.cos(phi) + acc[:, 1] * np.sin(phi)).sum()
        vc[i] = np.sqrt(max(0.0, R * inward / n_azimuth))
    return vc


def disk_velocities(pos, radii, vc, rng):
    """Rotation and dispersions for the disk, from the measured curve.

    Everything is built on the measured grid first and interpolated to
    particles afterwards, because the asymmetric drift needs radial
    derivatives of the profile and those cannot be taken particle by particle.
    """
    R = np.hypot(pos[:, 0], pos[:, 1])
    phi = np.arctan2(pos[:, 1], pos[:, 0])

    Om_g = vc / np.maximum(radii, 1e-6)
    slope_g = np.gradient(vc, radii)
    kap_g = np.sqrt(np.maximum(1e-12, 2.0 * Om_g * (Om_g + slope_g)))
    Sig_g = DISK_M / (2.0 * np.pi * DISK_RD ** 2) * np.exp(-radii / DISK_RD)

    # Radial dispersion: the observed form, sigma_R proportional to
    # exp(-R / 2Rd), normalised so the *minimum* Toomre Q over the disk hits
    # the target. Setting sigma_R directly from Q instead gives a profile that
    # peaks near 3 kpc, and a dispersion that falls steeply outward of its peak
    # carries a large asymmetric drift - that annulus then under-rotates, sinks,
    # and launches a ring wave through the outer disk.
    shape = np.exp(-radii / (2.0 * DISK_RD))
    q_per_sigma = shape * kap_g / (3.36 * np.maximum(Sig_g, 1e-30))
    band = (radii > 0.3) & (radii < 6.0 * DISK_RD)
    sigma0 = TOOMRE_Q / np.min(q_per_sigma[band])
    sigR_g = np.minimum(sigma0 * shape, 0.6 * np.maximum(vc, 1e-6))

    # Asymmetric drift, radial Jeans equation:
    #   v_c^2 - <v_phi>^2 = sigma_R^2 [ kappa^2/(4 Omega^2) - 1
    #                                   - dln(Sigma sigma_R^2)/dlnR ]
    # With Sigma ~ exp(-R/Rd) and sigma_R^2 ~ exp(-R/Rd), that derivative is
    # exactly -2R/Rd, so no numerical differentiation is needed.
    drift_g = sigR_g ** 2 * (kap_g ** 2 / (4.0 * np.maximum(Om_g, 1e-9) ** 2)
                             - 1.0 + 2.0 * radii / DISK_RD)
    vmean_g = np.sqrt(np.maximum(0.0, vc ** 2 - drift_g))

    v_mean = np.interp(R, radii, vmean_g)
    sig_R = np.interp(R, radii, sigR_g)
    kappa = np.interp(R, radii, kap_g)
    Omega = np.interp(R, radii, Om_g)
    sig_phi = sig_R * kappa / (2.0 * np.maximum(Omega, 1e-9))

    Sigma = DISK_M / (2.0 * np.pi * DISK_RD ** 2) * np.exp(-R / DISK_RD)
    sig_z = np.sqrt(np.maximum(1e-12, np.pi * Sigma * DISK_ZD))

    v_phi = v_mean + sig_phi * rng.standard_normal(len(R))
    v_R = sig_R * rng.standard_normal(len(R))
    return np.stack([
        v_R * np.cos(phi) - v_phi * np.sin(phi),
        v_R * np.sin(phi) + v_phi * np.cos(phi),
        sig_z * rng.standard_normal(len(R)),
    ], axis=1)


def rotation(inc_deg, pa_deg):
    i, p = np.radians(inc_deg), np.radians(pa_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(i), -np.sin(i)], [0, np.sin(i), np.cos(i)]])
    Rz = np.array([[np.cos(p), -np.sin(p), 0], [np.sin(p), np.cos(p), 0], [0, 0, 1]])
    return Rz @ Rx


def build_galaxy(n_halo, n_bulge, n_disk, inc, pa, rng, verbose=False):
    ph, vh = sample_plummer(n_halo, HALO_M, HALO_A, rng)
    pb, vb = sample_plummer(n_bulge, BULGE_M, BULGE_A, rng)
    pd = sample_disk_positions(n_disk, DISK_RD, DISK_ZD, rng)

    mass = np.concatenate([np.full(n_halo, HALO_M / n_halo),
                           np.full(n_bulge, BULGE_M / n_bulge),
                           np.full(n_disk, DISK_M / n_disk)])
    pos = np.vstack([ph, pb, pd])

    # the curve has to be measured once the whole galaxy exists
    radii = np.concatenate([np.linspace(0.05, 2.0, 14),
                            np.linspace(2.4, 30.0, 26)])
    vc = measure_vc(pos, mass, radii, SOFTENING)
    vd = disk_velocities(pd, radii, vc, rng)

    if verbose:
        print("   R [kpc]   v_c [207 km/s]")
        for R in (0.5, 1.0, 2.0, 3.5, 6.0, 10.0, 20.0):
            print(f"   {R:7.1f}   {np.interp(R, radii, vc):10.3f}")

    Rm = rotation(inc, pa)
    pos = np.vstack([ph, pb, pd @ Rm.T])
    vel = np.vstack([vh, vb, vd @ Rm.T])
    kind = np.concatenate([np.zeros(n_halo, np.int32),
                           np.ones(n_bulge, np.int32),
                           np.full(n_disk, 2, np.int32)])
    return pos, vel, mass, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000000)
    ap.add_argument("--disk-frac", type=float, default=0.45)
    ap.add_argument("--bulge-frac", type=float, default=0.05)
    ap.add_argument("--sep", type=float, default=60.0)
    ap.add_argument("--rperi", type=float, default=12.0)
    ap.add_argument("--vfrac", type=float, default=0.55,
                    help="encounter speed as a fraction of the true escape "
                         "speed; <1 bound, 1 parabolic, >1 hyperbolic flyby")
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--out", default="ic.bin")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    per_gal = args.n // 2
    n_disk = int(per_gal * args.disk_frac)
    n_bulge = int(per_gal * args.bulge_frac)
    n_halo = per_gal - n_disk - n_bulge

    print(f"per galaxy: {n_halo} halo + {n_bulge} bulge + {n_disk} disk")
    print("measuring rotation curve for galaxy A:")
    pA, vA, mA, kA = build_galaxy(n_halo, n_bulge, n_disk, 20.0, 0.0, rng, True)
    pB, vB, mB, kB = build_galaxy(n_halo, n_bulge, n_disk, 70.0, 45.0, rng)

    # Encounter orbit. The escape speed must come from the real mass
    # distribution: two Plummer spheres have exact mutual potential energy
    # W = -G M1 M2 / sqrt(d^2 + (a1+a2)^2), shallower than the point-mass
    # -G M1 M2 / d, so sqrt(2 G Mtot / d) is *faster* than escape.
    Mgal = HALO_M + BULGE_M + DISK_M
    Mtot = 2.0 * Mgal
    d = args.sep
    mu = Mgal * Mgal / Mtot
    W = -Mgal * Mgal / np.sqrt(d * d + (2.0 * HALO_A) ** 2)
    v_esc = np.sqrt(-2.0 * W / mu)
    v_mag = args.vfrac * v_esc

    v_t = np.sqrt(2.0 * Mtot * args.rperi) / d
    if v_t > 0.95 * v_mag:
        v_t = 0.95 * v_mag
    v_r = -np.sqrt(max(0.0, v_mag * v_mag - v_t * v_t))
    E = 0.5 * mu * v_mag * v_mag + W
    a_orb = -Mgal * Mgal / (2.0 * E) if E < 0 else np.inf

    pA += np.array([-d / 2, 0.0, 0.0]); vA += np.array([-v_r / 2, -v_t / 2, 0.0])
    pB += np.array([+d / 2, 0.0, 0.0]); vB += np.array([+v_r / 2, +v_t / 2, 0.0])

    pos = np.vstack([pA, pB]).astype(np.float32)
    vel = np.vstack([vA, vB]).astype(np.float32)
    mass = np.concatenate([mA, mB]).astype(np.float32)
    kind = np.concatenate([kA, kB + 3]).astype(np.int32)
    vel -= ((vel * mass[:, None]).sum(0) / mass.sum()).astype(np.float32)

    n = pos.shape[0]
    with open(args.out, "wb") as f:
        np.array([n], dtype=np.int64).tofile(f)
        pos.tofile(f); vel.tofile(f); mass.tofile(f); kind.tofile(f)

    print(f"wrote {args.out}: N={n}")
    print(f"  Mgal={Mgal:.1f}e10 Msun  sep={d} kpc")
    print(f"  v_esc={v_esc:.4f}  vfrac={args.vfrac}  v_mag={v_mag:.4f}")
    print(f"  v_r={v_r:.4f}  v_t={v_t:.4f}")
    print(f"  orbital energy E={E:+.3f} -> {'BOUND' if E < 0 else 'UNBOUND'}"
          + (f", semi-major axis {a_orb:.0f} kpc" if E < 0 else ""))


if __name__ == "__main__":
    main()
