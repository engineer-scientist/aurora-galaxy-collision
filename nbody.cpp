// Direct-summation N-body for a two-galaxy collision, SYCL + MPI.
//
// Every rank holds a replicated copy of all positions and computes forces for
// a contiguous slice of particles on its own GPU. After each drift the slices
// are stitched back together with an Allgatherv, so the force evaluation is
// always against the full system. Integration is kick-drift-kick leapfrog with
// Plummer softening, which is time-reversible and conserves energy well at
// fixed step size.
//
// Cost is O(N^2 / nranks) per step. That is the point: no tree, no multipole
// approximation, so the only error terms are the softening and the timestep.

#include <sycl/sycl.hpp>
#include <mpi.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

namespace {

constexpr int kTile = 256;

// stdio reports a short count rather than throwing, and nothing here used to
// look. On Lustre a quota rejection surfaces exactly that way, so an unchecked
// fwrite leaves a truncated file that stays plausible until the frames come out
// wrong hours later. Reads get the same treatment: a truncated initial-
// conditions file would otherwise load as silent garbage.
namespace io {

[[noreturn]] inline void die(const char *what, const char *path) {
  std::fprintf(stderr, "\nFATAL: %s %s: %s\n", what, path,
               errno ? std::strerror(errno) : "short count");
  std::fprintf(stderr,
               "  A Lustre quota rejection looks like this. Check `myquota`.\n");
  std::fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, 3);
  std::abort();                     // unreachable; keeps the compiler quiet
}

inline FILE *open_or_die(const char *path, const char *mode, const char *what) {
  FILE *f = std::fopen(path, mode);
  if (!f) die(what, path);
  return f;
}

inline void write_or_die(FILE *f, const void *buf, size_t elem, size_t count,
                         const char *path) {
  if (std::fwrite(buf, elem, count, f) != count) die("writing", path);
}

inline void read_or_die(FILE *f, void *buf, size_t elem, size_t count,
                        const char *path) {
  if (std::fread(buf, elem, count, f) != count) die("reading", path);
}

// Closing is part of writing: the last buffered block is flushed here, so a
// quota failure on the tail of a file shows up at close and nowhere else.
inline void close_or_die(FILE *f, const char *path) {
  if (std::fclose(f) != 0) die("closing", path);
}

}  // namespace io

struct Args {
  std::string ic = "ic.bin";
  std::string outdir = "snaps";
  std::string final_state;
  double dt = 0.02;
  int64_t steps = 20000;
  int64_t snap_every = 100;
  int64_t snap_stride = 1;
  double max_seconds = 0.0;      // 0 = run all steps
  float eps = 0.08f;
};

Args parse(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (k == "--ic") a.ic = next();
    else if (k == "--out") a.outdir = next();
    else if (k == "--final-state") a.final_state = next();
    else if (k == "--dt") a.dt = std::stod(next());
    else if (k == "--steps") a.steps = std::stoll(next());
    else if (k == "--snap-every") a.snap_every = std::stoll(next());
    else if (k == "--snap-stride") a.snap_stride = std::stoll(next());
    else if (k == "--max-seconds") a.max_seconds = std::stod(next());
    else if (k == "--eps") a.eps = std::stof(next());
  }
  return a;
}

// a_i = sum_j m_j (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^{3/2}
//
// The j == i term vanishes because its numerator is the zero vector, so no
// branch is needed to skip self-interaction.
sycl::event compute_accel(sycl::queue &q, const sycl::float4 *pos,
                          sycl::float4 *acc, int64_t N, int64_t i0,
                          int64_t my_n, float eps2) {
  const int64_t groups = (my_n + kTile - 1) / kTile;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<sycl::float4, 1> sh(sycl::range<1>(kTile), h);
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(groups * kTile), sycl::range<1>(kTile)),
        [=](sycl::nd_item<1> it) {
          const int64_t li = it.get_global_id(0);
          const int lid = static_cast<int>(it.get_local_id(0));
          const bool active = li < my_n;

          const sycl::float4 p = active ? pos[i0 + li] : sycl::float4{0, 0, 0, 0};
          float ax = 0.f, ay = 0.f, az = 0.f;

          for (int64_t base = 0; base < N; base += kTile) {
            const int64_t idx = base + lid;
            sh[lid] = (idx < N) ? pos[idx] : sycl::float4{0, 0, 0, 0};
            sycl::group_barrier(it.get_group());

            const int lim = static_cast<int>(sycl::min<int64_t>(kTile, N - base));
            for (int j = 0; j < lim; ++j) {
              const sycl::float4 s = sh[j];
              const float dx = s.x() - p.x();
              const float dy = s.y() - p.y();
              const float dz = s.z() - p.z();
              const float r2 = dx * dx + dy * dy + dz * dz + eps2;
              const float inv = sycl::rsqrt(r2);
              const float f = s.w() * inv * inv * inv;
              ax += f * dx; ay += f * dy; az += f * dz;
            }
            sycl::group_barrier(it.get_group());
          }
          if (active) acc[li] = sycl::float4{ax, ay, az, 0.f};
        });
  });
}

}  // namespace

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  const Args args = parse(argc, argv);

  // ---- read initial conditions on rank 0, then broadcast ----
  //
  // Every rank reading the same file works fine on one node, but at a few
  // thousand ranks it turns into a stampede against a single Lustre object.
  // One reader plus a broadcast costs the same wall time and spares the
  // filesystem.
  int64_t N = 0;
  std::vector<sycl::float4> h_pos;
  std::vector<float> h_vel;
  std::vector<int32_t> kindbuf;
  {
    std::vector<float> p, v, m;
    if (!rank) {
      const char *path = args.ic.c_str();
      FILE *f = io::open_or_die(path, "rb", "cannot open");
      io::read_or_die(f, &N, sizeof(int64_t), 1, path);
      if (N <= 0) { std::fprintf(stderr, "bad particle count %lld in %s\n",
                                 (long long)N, path); MPI_Abort(MPI_COMM_WORLD, 1); }
      p.resize(3 * N); v.resize(3 * N); m.resize(N); kindbuf.resize(N);
      io::read_or_die(f, p.data(), sizeof(float), 3 * N, path);
      io::read_or_die(f, v.data(), sizeof(float), 3 * N, path);
      io::read_or_die(f, m.data(), sizeof(float), N, path);
      io::read_or_die(f, kindbuf.data(), sizeof(int32_t), N, path);
      std::fclose(f);
    }
    MPI_Bcast(&N, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
    if (rank) { p.resize(3 * N); v.resize(3 * N); m.resize(N); kindbuf.resize(N); }

    // MPI counts are int, so send in chunks that cannot overflow.
    auto bcast_floats = [](float *buf, int64_t n) {
      const int64_t kChunk = 256 * 1024 * 1024;
      for (int64_t off = 0; off < n; off += kChunk)
        MPI_Bcast(buf + off, static_cast<int>(std::min(kChunk, n - off)),
                  MPI_FLOAT, 0, MPI_COMM_WORLD);
    };
    bcast_floats(p.data(), 3 * N);
    bcast_floats(v.data(), 3 * N);
    bcast_floats(m.data(), N);
    MPI_Bcast(kindbuf.data(), static_cast<int>(N), MPI_INT32_T, 0, MPI_COMM_WORLD);

    h_pos.resize(N);
    for (int64_t i = 0; i < N; ++i)
      h_pos[i] = sycl::float4{p[3*i], p[3*i+1], p[3*i+2], m[i]};
    h_vel.swap(v);
  }

  // ---- contiguous slice per rank ----
  const int64_t base = N / nranks, rem = N % nranks;
  std::vector<int> counts(nranks), displs(nranks);
  int64_t off = 0;
  for (int r = 0; r < nranks; ++r) {
    const int64_t c = base + (r < rem ? 1 : 0);
    counts[r] = static_cast<int>(c * 4);        // in floats
    displs[r] = static_cast<int>(off * 4);
    off += c;
  }
  const int64_t my_n = counts[rank] / 4;
  const int64_t i0 = displs[rank] / 4;

  // ---- one GPU per rank ----
  auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (gpus.empty()) { std::fprintf(stderr, "rank %d: no GPU\n", rank); MPI_Abort(MPI_COMM_WORLD, 2); }
  sycl::queue q{gpus[rank % gpus.size()], sycl::property::queue::in_order{}};

  if (!rank) {
    std::printf("N=%lld  ranks=%d  gpus/node=%zu  dt=%g  steps=%lld  eps=%g  snap_stride=%lld\n",
                (long long)N, nranks, gpus.size(), args.dt, (long long)args.steps, args.eps,
                (long long)args.snap_stride);
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::fflush(stdout);
  }

  sycl::float4 *d_pos = sycl::malloc_device<sycl::float4>(N, q);
  sycl::float4 *d_acc = sycl::malloc_device<sycl::float4>(my_n, q);
  std::vector<sycl::float4> h_acc(my_n);
  q.memcpy(d_pos, h_pos.data(), N * sizeof(sycl::float4)).wait();

  const float eps2 = args.eps * args.eps;
  const float dt = static_cast<float>(args.dt);

  // Priming force evaluation so the loop below is a clean one-eval-per-step.
  compute_accel(q, d_pos, d_acc, N, i0, my_n, eps2).wait();
  q.memcpy(h_acc.data(), d_acc, my_n * sizeof(sycl::float4)).wait();

  int64_t snap = 0;
  int64_t completed = 0;
  const auto t_start = std::chrono::steady_clock::now();

  for (int64_t step = 0; step <= args.steps; ++step) {
    if (step % args.snap_every == 0) {
      if (!rank) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/snap_%05lld.bin", args.outdir.c_str(), (long long)snap);
        {
          FILE *f = io::open_or_die(path, "wb", "cannot create");
          // Write every snap_stride-th particle. The initial conditions are
          // laid out in contiguous component blocks, so a fixed stride samples
          // halo and disk of both galaxies in the right proportion - enough for
          // the imagery, at a fraction of the bytes.
          const int64_t ns = (N + args.snap_stride - 1) / args.snap_stride;
          std::vector<float> xyz(3 * ns);
          int64_t k = 0;
          for (int64_t i = 0; i < N; i += args.snap_stride, ++k) {
            xyz[3*k] = h_pos[i].x(); xyz[3*k+1] = h_pos[i].y(); xyz[3*k+2] = h_pos[i].z();
          }
          io::write_or_die(f, xyz.data(), sizeof(float), 3 * ns, path);
          io::close_or_die(f, path);
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("snap %05lld  step %lld/%lld  t=%.2f  elapsed=%.1fs\n",
                    (long long)snap, (long long)step, (long long)args.steps,
                    step * args.dt, el);
        std::fflush(stdout);
      }
      ++snap;

      // Stop cleanly inside our time budget rather than being killed at the
      // wall. Rank 0 decides and broadcasts, so every rank leaves the loop
      // together - a rank-local decision would hang the next Allgatherv.
      if (args.max_seconds > 0.0) {
        int stop = 0;
        if (!rank) {
          const double el = std::chrono::duration<double>(
              std::chrono::steady_clock::now() - t_start).count();
          stop = (el > args.max_seconds) ? 1 : 0;
          if (stop)
            std::printf("time budget %.0f s reached at step %lld; stopping cleanly\n",
                        args.max_seconds, (long long)step);
        }
        MPI_Bcast(&stop, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (stop) { completed = step; break; }
      }
    }
    if (step == args.steps) { completed = step; break; }

    // kick(dt/2) -> drift(dt) -> sync -> accel -> kick(dt/2)
    for (int64_t i = 0; i < my_n; ++i) {
      const int64_t g = i0 + i;
      h_vel[3*g+0] += 0.5f * dt * h_acc[i].x();
      h_vel[3*g+1] += 0.5f * dt * h_acc[i].y();
      h_vel[3*g+2] += 0.5f * dt * h_acc[i].z();
      h_pos[g].x() += dt * h_vel[3*g+0];
      h_pos[g].y() += dt * h_vel[3*g+1];
      h_pos[g].z() += dt * h_vel[3*g+2];
    }

    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                   reinterpret_cast<float *>(h_pos.data()),
                   counts.data(), displs.data(), MPI_FLOAT, MPI_COMM_WORLD);

    q.memcpy(d_pos, h_pos.data(), N * sizeof(sycl::float4)).wait();
    compute_accel(q, d_pos, d_acc, N, i0, my_n, eps2).wait();
    q.memcpy(h_acc.data(), d_acc, my_n * sizeof(sycl::float4)).wait();

    for (int64_t i = 0; i < my_n; ++i) {
      const int64_t g = i0 + i;
      h_vel[3*g+0] += 0.5f * dt * h_acc[i].x();
      h_vel[3*g+1] += 0.5f * dt * h_acc[i].y();
      h_vel[3*g+2] += 0.5f * dt * h_acc[i].z();
    }
  }

  if (!rank) {
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    // Rates must divide by the steps actually taken. Dividing by the steps
    // *requested* silently flatters any run that stopped early.
    const double pairs = double(N) * double(N) * double(completed);
    std::printf("done: %lld of %lld steps in %.1f s  (%.2f ms/step, %.3g interactions/s)\n",
                (long long)completed, (long long)args.steps, el,
                1e3 * el / double(completed ? completed : 1), pairs / el);
  }

  // Optional full restart: positions, velocities, masses and types in the
  // same layout make_ic.py writes, so a relaxed galaxy can be fed straight
  // back in as initial conditions.
  if (!args.final_state.empty()) {
    std::vector<int> vcounts(nranks), vdispls(nranks);
    for (int r = 0; r < nranks; ++r) {
      vcounts[r] = counts[r] / 4 * 3;
      vdispls[r] = displs[r] / 4 * 3;
    }
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, h_vel.data(),
                   vcounts.data(), vdispls.data(), MPI_FLOAT, MPI_COMM_WORLD);
    if (!rank) {
      const char *fspath = args.final_state.c_str();
      {
        FILE *f = io::open_or_die(fspath, "wb", "cannot create");
        std::vector<float> xyz(3 * N), mm(N);
        for (int64_t i = 0; i < N; ++i) {
          xyz[3*i] = h_pos[i].x(); xyz[3*i+1] = h_pos[i].y(); xyz[3*i+2] = h_pos[i].z();
          mm[i] = h_pos[i].w();
        }
        io::write_or_die(f, &N, sizeof(int64_t), 1, fspath);
        io::write_or_die(f, xyz.data(), sizeof(float), 3 * N, fspath);
        io::write_or_die(f, h_vel.data(), sizeof(float), 3 * N, fspath);
        io::write_or_die(f, mm.data(), sizeof(float), N, fspath);
        io::write_or_die(f, kindbuf.data(), sizeof(int32_t), N, fspath);
        io::close_or_die(f, fspath);
        std::printf("wrote restart state to %s\n", fspath);
      }
    }
  }

  sycl::free(d_pos, q);
  sycl::free(d_acc, q);
  MPI_Finalize();
  return 0;
}
