#!/usr/bin/env python3
"""Build the PDF report from the finished run.

Aimed at an undergraduate who has had introductory mechanics: it assumes
Newton's law of gravitation and not much else.
"""
import argparse
import glob
import os
import re
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

TIME_UNIT_MYR = 4.715
VEL_UNIT_KMS = 207.4

# Images come from render.py so the report and the animation cannot drift
# apart in colour or stretch.
from render import calibrate, component_masks, render as frame_rgb


def text_page(pdf, title, blocks):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.93, title, fontsize=19, weight="bold", va="top")
    y = 0.87
    for kind, body in blocks:
        if kind == "h":
            y -= 0.018
            fig.text(0.08, y, body, fontsize=12.5, weight="bold", va="top")
            y -= 0.030
        elif kind == "p":
            wrapped = textwrap.fill(body, 92)
            fig.text(0.08, y, wrapped, fontsize=10, va="top", linespacing=1.55)
            y -= 0.026 + 0.0205 * wrapped.count("\n")
        elif kind == "eq":
            fig.text(0.5, y - 0.012, body, fontsize=15, va="top", ha="center")
            y -= 0.070
        elif kind == "mono":
            fig.text(0.10, y, body, fontsize=8.6, va="top", family="monospace",
                     linespacing=1.5)
            y -= 0.022 + 0.0165 * body.count("\n")
    pdf.savefig(fig); plt.close(fig)


HALO_A_KPC = 20.0   # Plummer scale radius used by make_ic.py


def orbit_energy(ic_path):
    """Relative orbital energy of the two galaxies, straight from the IC file.

    Two Plummer spheres have the exact mutual potential energy
    W = -G M1 M2 / sqrt(d^2 + (a1+a2)^2), which is shallower than the
    point-mass -G M1 M2 / d. Sign of E decides whether the pair can ever
    separate for good.
    """
    with open(ic_path, "rb") as f:
        n = int(np.fromfile(f, np.int64, 1)[0])
        pos = np.fromfile(f, np.float32, 3 * n).reshape(n, 3)
        vel = np.fromfile(f, np.float32, 3 * n).reshape(n, 3)
        mass = np.fromfile(f, np.float32, n)
        kind = np.fromfile(f, np.int32, n)
    if int(kind.max()) >= 4:
        A, B = kind < 3, kind >= 3
        dA, dB = kind == 2, kind == 5
    else:
        A, B = kind < 2, kind >= 2
        dA, dB = kind == 1, kind == 3
    MA, MB = float(mass[A].sum()), float(mass[B].sum())
    # Centres and bulk velocities come from the *disks* via the median. A
    # Plummer sphere has an extremely long tail, so a mass-weighted mean over
    # all particles is dragged around by a handful of objects at megaparsec
    # radii and would misreport both the separation and the orbital energy.
    rA, rB = np.median(pos[dA], axis=0), np.median(pos[dB], axis=0)
    vA, vB = np.median(vel[dA], axis=0), np.median(vel[dB], axis=0)
    d = float(np.linalg.norm(rA - rB))
    v = float(np.linalg.norm(vA - vB))
    mu = MA * MB / (MA + MB)
    W = -MA * MB / np.sqrt(d * d + (2.0 * HALO_A_KPC) ** 2)
    E = 0.5 * mu * v * v + W
    v_esc = float(np.sqrt(-2.0 * W / mu))
    # How far the spheroid actually reaches, so the caveats can state the truth
    # rather than assume the old untruncated profile.
    sph = A & ~dA
    rmax = float(np.linalg.norm(pos[sph] - rA, axis=1).max()) if sph.any() else 0.0
    return dict(d=d, v=v, v_esc=v_esc, E=float(E), bound=E < 0,
                halo_rmax=rmax, halo_truncated=rmax < 25.0 * HALO_A_KPC)


def classify(sep):
    """merged | escaping | ongoing, judged from the separation history."""
    if sep[-1] < 5.0:
        return "merged"
    tail = sep[len(sep) * 2 // 3:]
    if sep[-1] > sep[0] and np.all(np.diff(tail) > -1.0):
        return "escaping"
    return "ongoing"


def measured_rate(simlogs):
    """Recover ms/step and interaction rate from the snapshot trace.

    Accepts one log or several. A run split across chained jobs has one log per
    job, each restarting its step counter and clock from zero, so steps and
    elapsed time are summed per log rather than read off the last line of the
    last one. The solver's own summary line is not trusted: older builds divided
    elapsed time by the steps *requested* rather than completed.
    """
    if isinstance(simlogs, str):
        simlogs = [q for q in simlogs.split(",") if q]
    N, steps, el = None, 0, 0.0
    for path in simlogs:
        if not os.path.exists(path):
            continue
        txt = open(path, errors="ignore").read()
        n = re.search(r"^N=(\d+)", txt, re.M)
        marks = re.findall(r"step (\d+)/\d+.*?elapsed=([\d.]+)s", txt)
        if not n or not marks:
            continue
        N = N or int(n.group(1))
        steps += int(marks[-1][0]); el += float(marks[-1][1])
    if not N or steps == 0 or el == 0:
        return None
    return dict(N=N, steps=steps, elapsed=el,
                ms=1e3 * el / steps, rate=float(N) * N * steps / el)


def load_kinds(ic_path, stride=1):
    from render import load_kinds as _lk
    return _lk(ic_path, stride)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snaps", default="snaps")
    ap.add_argument("--ic", default="ic.bin")
    ap.add_argument("--simlog", default="")
    ap.add_argument("--out", default="galaxy_collision_report.pdf")
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--snap-every", type=int, default=100)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--half", type=float, default=90.0)
    args = ap.parse_args()

    n, kind = load_kinds(args.ic, args.stride)
    masks = component_masks(kind)
    files = sorted(glob.glob(os.path.join(args.snaps, "snap_*.bin")))
    if not files:
        raise SystemExit("no snapshots")

    times = np.arange(len(files)) * args.snap_every * args.dt * TIME_UNIT_MYR / 1000.0  # Gyr

    # Separation between the two stellar disks, and how bound each stays.
    sep = np.empty(len(files))
    for i, p in enumerate(files):
        xyz = np.fromfile(p, np.float32).reshape(-1, 3)
        a = np.median(xyz[masks["diskA"]], axis=0)
        b = np.median(xyz[masks["diskB"]], axis=0)
        sep[i] = np.linalg.norm(a - b)

    # First close passage, not the global minimum: once a pair merges the
    # separation sits near zero for the rest of the run, so argmin would point
    # at the remnant rather than the first close pass. Needed before the
    # narrative text below, which quotes it.
    peak = int(np.argmin(sep))
    for _i in range(2, len(sep) - 2):
        if sep[_i] < sep[_i - 1] and sep[_i] <= sep[_i + 1] and sep[_i] < 0.6 * sep[0]:
            peak = _i
            break

    _logs = [q for q in args.simlog.split(",") if q and os.path.exists(q)]
    _texts = [open(q, errors="ignore").read() for q in _logs]
    _hdr = _texts[0] if _texts else ""
    STEPS_REQUESTED = sum(int(m.group(1)) for m in
                          (re.search(r"steps=(\d+)", t) for t in _texts) if m)
    orb = orbit_energy(args.ic)
    outcome = classify(sep)
    rate = measured_rate(_logs)
    if rate:
        perf = (f"  {rate['steps']:,} steps in {rate['elapsed']:,.0f} s\n"
                f"  {rate['ms']:.0f} ms/step\n"
                f"  {rate['rate']:.3g} pair interactions / s")
    else:
        perf = "(see sim.log)"

    ORBIT_BLOCK = (
        f"  initial separation     d = {orb['d']:.1f} kpc\n"
        f"  relative speed         v = {orb['v']:.3f}\n"
        f"  true escape speed  v_esc = {orb['v_esc']:.3f}   "
        f"(v is {orb['v'] / orb['v_esc']:.1%} of it)\n"
        f"  orbital energy         E = {orb['E']:+.2f}   ->  "
        f"{'BOUND' if orb['bound'] else 'UNBOUND'}")

    if orb["bound"]:
        ORBIT_COMMENT = (
            "The energy is negative, so the pair is genuinely bound. They cannot "
            "escape one another, and a merger is only a matter of time.")
    else:
        ORBIT_COMMENT = (
            f"The energy is positive. These two galaxies were launched at "
            f"{orb['v'] / orb['v_esc']:.0%} of the speed needed to escape, so "
            f"formally they are not bound to each other at all. That was not the "
            f"intention when these initial conditions were written - the escape "
            f"speed had been taken from the point-mass formula, which overestimates "
            f"it for extended galaxies - but it is what the simulation integrates, "
            f"and the rest of this report describes the orbit as it actually is.")

    _ranks = rate and re.search(r"ranks=(\d+)", _hdr)
    _nranks = int(_ranks.group(1)) if _ranks else 0
    _nodes = _nranks // 12 if _nranks else 0
    MACHINE_TEXT = (
        "Aurora is an exascale supercomputer at Argonne National Laboratory. Each "
        "node carries six Intel Data Center GPU Max 1550 accelerators, and each of "
        "those is built from two tiles, which the runtime presents as twelve "
        "independent devices per node. "
        + (f"This run used {_nranks:,} MPI ranks across roughly {_nodes:,} "
           f"{'node' if _nodes == 1 else 'nodes'}, one rank per tile. "
           if _nranks else "")
        + "Each rank holds a full copy of all particle positions and computes the "
          "forces on its own contiguous slice. After every step the slices are "
          "stitched back together with an MPI_Allgatherv, so the forces are always "
          "evaluated against the complete system. That collective is also this "
          "code's scaling limit: the volume each rank must receive grows with the "
          "particle count no matter how many ranks share the work, so beyond a few "
          "thousand ranks communication, not arithmetic, sets the pace.")

    _chain_note = (f"(summed over {len(_logs)} chained jobs, each resuming from the "
                   f"previous one's restart state) " if len(_logs) > 1 else "")
    if rate and rate["steps"] < STEPS_REQUESTED:
        PERF_COMMENT = (
            f"This run completed {rate['steps']:,} of the {STEPS_REQUESTED:,} steps {_chain_note}"
            f"requested before reaching its wall-clock budget and stopping cleanly "
            f"at a snapshot boundary, so it covers "
            f"{rate['steps'] * 100.0 / STEPS_REQUESTED:.0f}% of the intended "
            f"interval. Everything in this report describes the portion that ran. "
            f"The rates above are per step actually taken.")
    else:
        PERF_COMMENT = ("Rates are per step actually taken, measured from the "
                        "snapshot trace rather than from a requested step count.")

    SEC4_TITLE = {
        "merged": "4.  Reading the merger from one number",
        "escaping": "4.  Reading the encounter from one number",
        "ongoing": "4.  Reading the encounter from one number",
    }[outcome]

    _res_caveat = (
        " One caution about that: the strength of dynamical friction in a "
        "simulation depends on how many particles carry the mass. With too few, "
        "close two-body encounters between individual particles add a spurious "
        "drag on top of the real effect, and that numerical friction can drive a "
        "merger which a better-resolved run would not produce."
        + (" Here the orbit is genuinely bound, so the pair is destined to merge "
           "whatever the resolution; particle number affects how quickly that "
           "happens, not whether it does."
           if orb["bound"] else
           " Since the orbital energy here is positive, any merging seen in this "
           "run is driven entirely by friction rather than by the initial orbit, "
           "and should be treated as a resolution-dependent result rather than a "
           "robust prediction."))

    if outcome == "escaping":
        SEC4_TEXT = (
            f"The distance between the centres of the two stellar disks tells most "
            f"of the story. The galaxies fall together from {sep[0]:.0f} kpc, reach "
            f"{sep[peak]:.0f} kpc at closest approach around t = {times[peak]:.2f} "
            f"Gyr - close enough to tear long tidal tails out of both disks - and "
            f"then draw apart again. By the end of the run they are {sep[-1]:.0f} "
            f"kpc apart and still separating, with no sign of turning over. "
            f"This is a flyby, not a merger. Each passage does drain some orbital "
            f"energy into the tails and into the random motions of stars, which is "
            f"the mechanism (dynamical friction) that would eventually bring a bound "
            f"pair together. Here it is not enough: the orbit started with more "
            f"energy than the pair can shed, so the two galaxies leave the encounter "
            f"permanently damaged but permanently separated." + _res_caveat)
    elif outcome == "merged":
        SEC4_TEXT = (
            f"The distance between the centres of the two stellar disks tells most "
            f"of the story. The galaxies fall together from {sep[0]:.0f} kpc, reach "
            f"{sep[peak]:.0f} kpc at first pericentre around t = {times[peak]:.2f} "
            f"Gyr, and swing apart again - but not as far as they started. Each "
            f"close passage converts orbital energy into the random motions of "
            f"individual stars and into the tidal tails, and because that drain is "
            f"one-way the pair spirals in until it merges. The end state, a single "
            f"centrally concentrated remnant surrounded by faint ring-like arcs, is "
            f"the kind of object mergers are thought to produce. This run does not "
            f"measure whether the remnant has lost its ordered rotation, so it should "
            f"not be read as a finished elliptical galaxy." + _res_caveat)
    else:
        SEC4_TEXT = (
            f"The galaxies fall together from {sep[0]:.0f} kpc and reach "
            f"{sep[peak]:.0f} kpc at closest approach around t = "
            f"{times[peak]:.2f} Gyr. At the end of the run they are {sep[-1]:.0f} "
            f"kpc apart, still interacting, with the outcome not yet settled - the "
            f"simulation stops before the question is answered." + _res_caveat)

    # Counts scale with pixel area, so each render size needs its own stretch.
    sc_hero = calibrate(files[0], masks, 900, args.half)
    sc_tile = calibrate(files[0], masks, 500, args.half)

    with PdfPages(args.out) as pdf:
        # ---- cover ----
        hero = frame_rgb(np.fromfile(files[min(peak + 2, len(files) - 1)],
                                     np.float32).reshape(-1, 3),
                         masks, 900, args.half, sc_hero)
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")
        fig.text(0.5, 0.955, "When Two Galaxies Collide",
                 fontsize=25, weight="bold", ha="center")
        fig.text(0.5, 0.925,
                 "A direct N-body simulation on the Aurora exascale supercomputer",
                 fontsize=12, ha="center", color="0.3")
        ax = fig.add_axes([0.08, 0.34, 0.84, 0.55])
        ax.imshow(hero, origin="lower", extent=[-args.half, args.half] * 2)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("0.7")
        peri_label = ("Just after first pericentre" if outcome != "escaping"
                      else "Just after closest approach")
        fig.text(0.5, 0.305,
                 f"{peri_label}, t = {times[peak]:.2f} Gyr",
                 fontsize=9.5, ha="center", color="0.4", style="italic")
        ending = {
            "merged": "fall together, swing past each other, and merge into a single "
                      "remnant",
            "escaping": "fall together, tear each other apart in a single close "
                        "passage, and then separate for good",
            "ongoing": "fall together and swing past each other",
        }[outcome]
        body = (
            f"This report follows {n:,} gravitating particles as two disk galaxies "
            f"{ending}. Nothing in the simulation knows what a spiral arm or a tidal "
            f"tail is. The only rule is Newton's law of gravitation, applied between "
            f"every pair of particles at every step. The structures you see emerge "
            f"from that rule alone."
        )
        fig.text(0.08, 0.24, textwrap.fill(body, 95), fontsize=10.5, va="top",
                 linespacing=1.6)
        fig.text(0.08, 0.08, "Argonne Leadership Computing Facility  |  Aurora\n"
                             "Allocation: DD_plasma_physics",
                 fontsize=8.5, color="0.45", va="bottom", family="monospace")
        pdf.savefig(fig); plt.close(fig)

        # ---- the physics ----
        text_page(pdf, "1.  What the computer is actually doing", [
            ("h", "One rule, applied a great many times"),
            ("p", "Every particle feels a pull from every other particle. For particle i, "
                  "the acceleration is the sum of the pulls from all the others:"),
            ("eq", r"$\mathbf{a}_i \;=\; G \sum_j m_j \, "
                   r"\frac{\mathbf{r}_j - \mathbf{r}_i}"
                   r"{|\mathbf{r}_j - \mathbf{r}_i|^{3}}$"),
            ("p", "That is the whole physical model. There is no fluid, no magnetic field, "
                  "no chemistry - just gravity. The difficulty is purely one of counting: "
                  f"with N = {n:,} particles, each step requires N² ≈ "
                  f"{n*n/1e12:.2g} trillion pair interactions, and the simulation takes "
                  "tens of thousands of steps."),
            ("h", "Why the particles are not stars"),
            ("p", "A real galaxy holds something like 10¹¹ stars, far more than we "
                  "can track. Each particle here stands in for roughly a million stars' "
                  "worth of mass. This is fine for studying the shape of a galaxy, because "
                  "the large-scale gravitational field depends on where the mass is, not on "
                  "how finely it is chopped up."),
            ("h", "Softening: blurring the point masses"),
            ("p", "If two particles pass very close, the 1/r² force diverges and the "
                  "simulation blows up. Since our particles are stand-ins for large clouds "
                  "of stars rather than true points, we blur each one slightly, replacing "
                  "r² with r² + ε²:"),
            ("eq", r"$\mathbf{a}_i \;=\; G \sum_j m_j \, "
                   r"\frac{\mathbf{r}_j - \mathbf{r}_i}"
                   r"{\left(|\mathbf{r}_j - \mathbf{r}_i|^{2} "
                   r"+ \varepsilon^{2}\right)^{3/2}}$"),
            ("p", "Here ε = 0.08 kpc, about 260 light years. Below that scale the "
                  "simulation deliberately does not resolve structure. A pleasant side "
                  "effect: when j = i the numerator is zero, so a particle exerts no force "
                  "on itself and no special case is needed in the code."),
            ("h", "Stepping forward in time"),
            ("p", "We use the leapfrog (kick-drift-kick) scheme: nudge the velocities by "
                  "half a step, move the positions a full step, recompute the forces, then "
                  "nudge the velocities again. Leapfrog is symplectic - it respects the "
                  "geometric structure of mechanics - so the total energy wanders slightly "
                  "but never drifts steadily away, even over tens of thousands of steps. A "
                  "naive Euler scheme would slowly inflate the galaxies into nonsense."),
        ])

        # ---- setup ----
        text_page(pdf, "2.  How the two galaxies were built", [
            ("h", "Each galaxy: a halo and a disk"),
            ("p", "Every galaxy is assembled from two pieces. A Plummer sphere of "
                  "4×10¹⁰ solar masses with a 20 kpc scale radius plays the "
                  "part of the dark matter halo and central bulge; it is sampled exactly "
                  "from its own distribution function, so it would sit still forever if "
                  "left alone. On top sits an exponential stellar disk of 5×10¹⁰ "
                  "solar masses with a 3.5 kpc scale length and 0.3 kpc thickness, with "
                  "stars placed on near-circular orbits set by the mass enclosed inside "
                  "them."),
            ("p", "The disk is the part you can see. The halo is invisible in real "
                  "observations and nearly invisible in the images here, but it carries "
                  "most of the mass and therefore controls the encounter."),
            ("h", "The orbit"),
            ("p", "The two galaxies start 60 kpc apart, heading towards each other "
                  "with a sideways component that sets how close they will pass. "
                  "Whether they can ever escape one another is decided by a single "
                  "number, the orbital energy: kinetic plus potential. Negative means "
                  "bound and an eventual merger; positive means they fly apart no "
                  "matter how dramatic the encounter looks."),
            ("p", "Computing that number requires care. It is tempting to treat each "
                  "galaxy as a point mass, but a galaxy's mass is spread over tens of "
                  "kiloparsecs, and a spread-out mass makes a shallower gravitational "
                  "well than a point. For two Plummer spheres the exact mutual "
                  "potential energy is"),
            ("eq", r"$W \;=\; -\,\frac{G M_1 M_2}"
                   r"{\sqrt{d^{2} + (a_1 + a_2)^{2}}}$"),
            ("p", "which is weaker than the point-mass "
                  "\u2212GM\u2081M\u2082/d. Use the point-mass formula to pick an "
                  "escape speed and you overshoot, launching a pair that only looks "
                  "marginally bound. For this run:"),
            ("mono", ORBIT_BLOCK),
            ("p", ORBIT_COMMENT),
            ("h", "Units"),
            ("p", "The code works in units where G = 1, which keeps the numbers near one "
                  "and avoids wasting floating-point precision. Converting back:"),
            ("mono",
             "  length    1 unit  =  1 kpc           =  3.26 thousand light years\n"
             "  mass      1 unit  =  10^10 M_sun     =  10 billion suns\n"
             f"  velocity  1 unit  =  {VEL_UNIT_KMS} km/s\n"
             f"  time      1 unit  =  {TIME_UNIT_MYR} Myr        =  4.7 million years"),
            ("p", "For scale, the Sun orbits the Milky Way once every ~230 million years, "
                  "so the whole simulation below covers only a handful of galactic years."),
        ])

        # ---- montage ----
        picks = np.linspace(0, len(files) - 1, 6).astype(int)
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.08, 0.955, "3.  The encounter, start to finish", fontsize=19,
                 weight="bold", va="top")
        for k, idx in enumerate(picks):
            ax = fig.add_axes([0.08 + 0.29 * (k % 3), 0.60 - 0.28 * (k // 3), 0.27, 0.26])
            rgb = frame_rgb(np.fromfile(files[idx], np.float32).reshape(-1, 3),
                            masks, 500, args.half, sc_tile)
            ax.imshow(rgb, origin="lower", extent=[-args.half, args.half] * 2)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"t = {times[idx]:.2f} Gyr", fontsize=9)
        cap = ("Orange marks stars that began in the first galaxy, blue the second; "
               "the faint violet haze is dark matter. Watch for the bridge of material "
               "that forms between the two disks at closest approach, and the long tails "
               "flung outward on the opposite sides. Both are made of stars that were "
               "merely orbiting quietly beforehand - the companion's gravity pulls harder "
               "on the near side of a disk than on the far side, and that difference "
               "across the galaxy, the tidal force, is what tears the material out.")
        fig.text(0.08, 0.30, textwrap.fill(cap, 95), fontsize=10, va="top",
                 linespacing=1.6)
        pdf.savefig(fig); plt.close(fig)

        # ---- diagnostics ----
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.08, 0.955, SEC4_TITLE, fontsize=19,
                 weight="bold", va="top")
        ax = fig.add_axes([0.13, 0.63, 0.78, 0.27])
        ax.plot(times, sep, color="#c2410c", lw=2)
        ax.set_xlabel("time  [Gyr]"); ax.set_ylabel("separation of the two disks  [kpc]")
        ax.grid(alpha=0.3)
        ax.axvline(times[peak], color="0.5", ls="--", lw=1)
        ax.annotate(f"{'first pericentre' if outcome != 'escaping' else 'closest approach'}"
                    f"\n{sep[peak]:.1f} kpc", (times[peak], sep[peak]),
                    textcoords="offset points", xytext=(16, 26), fontsize=9, color="0.3")
        txt = SEC4_TEXT
        # Flow the remaining blocks instead of pinning them: the narrative
        # length varies with the outcome, and fixed offsets let a long one
        # collide with the heading below it.
        LINE = 0.0202                      # 10 pt at linespacing 1.6, on an 11 in page
        _w = textwrap.fill(txt, 95)
        y = 0.555
        fig.text(0.08, y, _w, fontsize=10, va="top", linespacing=1.6)
        y -= LINE * (_w.count("\n") + 1) + 0.030
        fig.text(0.08, y, "A caution about what this model leaves out", fontsize=12.5,
                 weight="bold", va="top")
        y -= 0.035
        cav = ("There is no gas here, and therefore no star formation, no shocks and no "
               "feedback. Real colliding galaxies light up with newborn stars exactly "
               "where this simulation shows the densest tidal features, which is why the "
               "Antennae galaxies glow blue along their bridge. Treat these images as a "
               "map of where the mass goes, not a picture of what a telescope would "
               "see."
               + ("" if orb["halo_truncated"] else
                  " The haloes here were also sampled from an untruncated Plummer "
                  "profile, which strands a few thousand particles at megaparsec "
                  "distances; they carry negligible mass and do not affect the "
                  "encounter, but they are why every centre in this report is "
                  "measured with a median rather than a mean."))
        _wc = textwrap.fill(cav, 95)
        fig.text(0.08, y, _wc, fontsize=10, va="top", linespacing=1.6)
        pdf.savefig(fig); plt.close(fig)

        # ---- methods ----
        text_page(pdf, "5.  How it was computed", [
            ("h", "The machine"),
            ("p", MACHINE_TEXT),
            ("h", "Why direct summation"),
            ("p", "Most production N-body codes use a tree or a particle-mesh method to "
                  "avoid the N² cost, approximating distant groups of particles by "
                  "their combined mass. This code does not: it computes every pair "
                  "exactly. That is affordable on GPUs at this particle count, and it means "
                  "the only sources of error are the softening length and the timestep, "
                  "both of which are easy to reason about. The inner loop stages particles "
                  "through GPU local memory in tiles of 256 so that each one is fetched "
                  "once and reused across the whole tile."),
            ("h", "Measured performance"),
            ("mono", perf),
            ("p", PERF_COMMENT),
            ("h", "Reproducing this"),
            ("mono",
             "  make                                    # mpicxx -fsycl\n"
             f"  python make_ic.py --n {n} --sep 100000 --out ic_relax.bin\n"
             "  mpiexec -n 96 -ppn 12 ./nbody --ic ic_relax.bin --out relax \\\n"
             "      --dt 0.015 --steps 9000 --snap-every 1000 --eps 0.05 \\\n"
             "      --snap-stride 4 --final-state relaxed_state.bin\n"
             "  python place_orbit.py --state relaxed_state.bin \\\n"
             "      --out ic_encounter.bin --sep 60 --rperi 12 --vfrac 0.55\n"
             "  qsub run_g1.sh          # encounter; submits run_g2.sh itself"),
        ])

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
