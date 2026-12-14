// Unit test of the block ILU(0) of a coarse operator (include/coarse_ilu0.h, lib/coarse_ilu0.{cpp,cu}) on
// synthetic, well-conditioned coarse operators built from seeded random coarse link fields:
//   1. operator extraction: the assembled block CSR matrix against DiracCoarse::M on the GPU, for seeded
//      random vectors and unit vectors on the corner sites (periodic wraparound; extent 2 makes the forward
//      and backward neighbours coincide, so their contributions must add up);
//   2. factorization and application: against an independent reference, a scalar (point) ILU(0) of the same
//      matrix in its block pattern and site order, in double, on a dense matrix (in exact arithmetic it
//      equals the block ILU(0)); the pattern of the factors (no fill); the ILU(0) property (L U)_ij = A_ij on
//      the pattern; the GPU application in single precision, z and |b - L U z| / |b|;
//   3. edge cases: zero right-hand side (exact zero), several right-hand sides through the same workspace,
//      missing / singular / non-finite diagonal blocks, a fresh setup of the same operator; a batch of eight
//      right-hand sides in one call (one of them zero) against eight single calls, bitwise, and repeated.
// Even-odd (Schur) coarse solve, for every DiracCoarsePC matpc type, Ncolor 24 and 32 (blocks 48 and 64):
//   4. the Schur matvec: DiracCoarsePC::M against X_p^{-1} S (symmetric) or S (asymmetric) built on the host from
//      the assembled full A, with this test's own parity embedding (site i of parity p at x_cb = i / 2);
//   5. the preconditioner: B_p X_p, B_p and X_p B_p on the GPU against the host point-ILU reference, B_p the
//      parity block of (L U)^{-1} of the full A;
//   6. the multiplication order on a manufactured problem whose ILU(0) is the exact LU (only x links, extent 2 in
//      x: the sites pair up, no fill), with diagonal blocks far from a multiple of the identity: K P = I for the
//      order of each normalization (left X_p^{-1} S: B_p X_p; none S: B_p; right S X_p^{-1}: X_p B_p) and not for
//      the other orders;
//   7. a full solve through PreconditionedSolver (prepare, GCR on the Schur system with and without the ILU,
//      reconstruct) of eight right-hand sides at once: true residual |b - A x| / |b| in double on the host, the
//      iteration counts, and the number of right-hand sides in every ILU call.
// Several ranks (--gridsize; also run on one rank), links from a counter-based generator of the global site, so that
// every rank can build the whole operator on the host:
//   8. local scope (block-Jacobi ILU over the ranks): the matrix of every rank against the global operator with its
//      halo exchange (rank by rank) and against this rank's diagonal block of the reference; global scope: the
//      gathered matrix against the reference; full and even-odd applications against the host factors of the
//      reference (global: the whole operator, local: the block); eight right-hand sides through the solver; batches.
//      Checksums of the global-scope outputs, to be compared between runs on 1, 4 and 16 ranks (bitwise equal).
// --ilu-bench N: only time the application on a coarsest operator of 4^3 x 8 sites (that of a 32^3 x 64 lattice with
// blocks 4^4 and 2^4), blocks 64 x 64, even-odd symmetric: N calls of 1 and of 8 right-hand sides with each
// application kernel (one sweep per right-hand side, batched, split batched, tensor-core sweeps), on the same factors
// (outputs compared), both scopes on several ranks; for profiles (nsys) and the A/B.
// --ilu-bench-pzdrive N: time the full (not even-odd) application on the matrix of SuperLU_DIST's pzdrive3d_qcd
// (8 x 8 x 8 x 16 sites, blocks 64 x 64, real: diagonal blocks 1 on the diagonal and 1e-5 off it, the 8 neighbour
// blocks 1e-5 and 1e-10, periodic), N calls of 1, 8, 16 and 32 right-hand sides with the tensor-core sweeps, both
// scopes on several ranks; QUDA_COARSE_ILU0_FACTOR_PRECISION picks single or half factors.
// Exit code: the number of failed checks.
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <quda.h>
#include <host_utils.h>
#include <command_line_params.h>
#include <quda_api.h>
#include <gauge_field.h>
#include <color_spinor_field.h>
#include <dirac_quda.h>
#include <multigrid.h>
#include <blas_quda.h>
#include <coarse_ilu0.h>
#include <comm_quda.h>
#include <timer.h>
#include <limits>
#include <map>

using namespace quda;
using cd = std::complex<double>;

static int failures = 0;

// the links of pzdrive3d_qcd instead of random ones (Fixture::y_entry, x_entry); with kappa = -1 the hops are +Y
static bool pzdrive_links = false;

static void check(bool ok, const std::string &what, double value, double bound)
{
  printfQuda("%s  %-78s %.3e (bound %.1e)\n", ok ? "PASS" : "FAIL", what.c_str(), value, bound);
  if (!ok) failures++;
}

static void check(bool ok, const std::string &what)
{
  printfQuda("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) failures++;
}

static double norm2(const std::vector<cd> &v)
{
  double s = 0;
  for (auto &z : v) s += std::norm(z);
  return s;
}

static double rel(const std::vector<cd> &a, const std::vector<cd> &b)
{
  double s = 0;
  for (size_t i = 0; i < a.size(); i++) s += std::norm(a[i] - b[i]);
  return std::sqrt(s / norm2(b));
}

static double maxdiff(const std::vector<cd> &a, const std::vector<cd> &b)
{
  double d = 0;
  for (size_t i = 0; i < a.size(); i++) d = std::max(d, std::abs(a[i] - b[i]));
  return d;
}

static uint64_t mix64(uint64_t z)
{
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

/** A normal number that depends on the key only (Box-Muller of two keyed uniforms): the same on every rank */
static double keyed_normal(uint64_t key)
{
  const double u1 = (static_cast<double>(mix64(2 * key) >> 11) + 0.5) * 0x1.0p-53;
  const double u2 = (static_cast<double>(mix64(2 * key + 1) >> 11) + 0.5) * 0x1.0p-53;
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

/** Key of entry e (real ri = 0, imaginary 1) of field d of global site g (d = 0..7 the links, 8 the clover) */
static uint64_t field_key(unsigned long seed, int g, int d, int e, int ri)
{
  return (((static_cast<uint64_t>(seed) * 1000003u + g) * 16 + d) * 8192 + e) * 2 + ri;
}

/** Order-independent checksum of the values of the sites of this rank (global index gidx), xor over the ranks */
static uint64_t checksum(const std::vector<cd> &v, const std::vector<int> &gidx, int bs)
{
  uint64_t h = 0;
  for (size_t l = 0; l < gidx.size(); l++)
    for (int a = 0; a < bs; a++) {
      const cd z = v[l * bs + a];
      uint64_t re, im;
      const double zr = z.real(), zi = z.imag();
      std::memcpy(&re, &zr, 8);
      std::memcpy(&im, &zi, 8);
      h ^= mix64(mix64(static_cast<uint64_t>(gidx[l]) * bs + a) ^ re ^ mix64(im));
    }
  comm_allreduce_xor(h);
  return h;
}

/** Solve M x = b in place (b becomes x), Gaussian elimination with partial pivoting, M n x n row-major */
static void gauss(std::vector<cd> M, std::vector<cd> &b, int n)
{
  for (int k = 0; k < n; k++) {
    int piv = k;
    for (int i = k + 1; i < n; i++)
      if (std::abs(M[i * n + k]) > std::abs(M[piv * n + k])) piv = i;
    if (piv != k) {
      for (int j = 0; j < n; j++) std::swap(M[k * n + j], M[piv * n + j]);
      std::swap(b[k], b[piv]);
    }
    for (int i = k + 1; i < n; i++) {
      const cd l = M[i * n + k] / M[k * n + k];
      for (int j = k; j < n; j++) M[i * n + j] -= l * M[k * n + j];
      b[i] -= l * b[k];
    }
  }
  for (int i = n - 1; i >= 0; i--) {
    for (int j = i + 1; j < n; j++) b[i] -= M[i * n + j] * b[j];
    b[i] /= M[i * n + i];
  }
}

// ---------------------------------------------------------------------------------------------------------------
// The reference: scalar ILU(0) in the block pattern, dense storage, double precision
// ---------------------------------------------------------------------------------------------------------------
struct PointILU {
  int N = 0;
  std::vector<cd> M;                  // L (unit, below the diagonal) and U (on and above), row-major
  std::vector<std::vector<int>> cols; // allowed columns of every row (block pattern), sorted
  std::vector<char> mask;             // N x N

  PointILU(const ilu0::BlockCSR &A)
  {
    const int bs = A.bs;
    N = A.n * bs;
    M.assign(static_cast<size_t>(N) * N, 0.0);
    mask.assign(static_cast<size_t>(N) * N, 0);
    cols.resize(N);
    for (int i = 0; i < A.n; i++)
      for (int q = A.ptr[i]; q < A.ptr[i + 1]; q++)
        for (int a = 0; a < bs; a++)
          for (int b = 0; b < bs; b++) {
            const size_t I = static_cast<size_t>(i) * bs + a, J = static_cast<size_t>(A.col[q]) * bs + b;
            M[I * N + J] = A.block(q)[a * bs + b];
            mask[I * N + J] = 1;
          }
    for (int I = 0; I < N; I++)
      for (int J = 0; J < N; J++)
        if (mask[static_cast<size_t>(I) * N + J]) cols[I].push_back(J);

    // IKJ: for k < i with (i,k) allowed, m_ik /= m_kk; m_ij -= m_ik m_kj for j > k with (i,j) and (k,j) allowed
    for (int I = 0; I < N; I++) {
      cd *mi = M.data() + static_cast<size_t>(I) * N;
      for (int K : cols[I]) {
        if (K >= I) break;
        mi[K] /= M[static_cast<size_t>(K) * N + K];
        const cd l = mi[K];
        const cd *mk = M.data() + static_cast<size_t>(K) * N;
        const char *maskk = mask.data() + static_cast<size_t>(K) * N;
        for (int J : cols[I])
          if (J > K && maskk[J]) mi[J] -= l * mk[J];
      }
    }
  }

  void solve(const std::vector<cd> &b, std::vector<cd> &z) const
  {
    std::vector<cd> y(b);
    for (int I = 0; I < N; I++)
      for (int J : cols[I]) {
        if (J >= I) break;
        y[I] -= M[static_cast<size_t>(I) * N + J] * y[J];
      }
    z = y;
    for (int I = N - 1; I >= 0; I--) {
      for (int J : cols[I])
        if (J > I) z[I] -= M[static_cast<size_t>(I) * N + J] * z[J];
      z[I] /= M[static_cast<size_t>(I) * N + I];
    }
  }

  void lu(const std::vector<cd> &z, std::vector<cd> &b) const
  {
    std::vector<cd> u(N, 0.0);
    for (int I = 0; I < N; I++)
      for (int J : cols[I])
        if (J >= I) u[I] += M[static_cast<size_t>(I) * N + J] * z[J];
    b = u;
    for (int I = 0; I < N; I++)
      for (int J : cols[I]) {
        if (J >= I) break;
        b[I] += M[static_cast<size_t>(I) * N + J] * u[J];
      }
  }

  /** max over the allowed (i,j) of |(L U)_ij - A_ij|, relative to max |A_ij| */
  double property(const ilu0::BlockCSR &A) const
  {
    const int bs = A.bs;
    double amax = 0, emax = 0;
    for (int i = 0; i < A.n; i++)
      for (int q = A.ptr[i]; q < A.ptr[i + 1]; q++)
        for (int a = 0; a < bs; a++)
          for (int b = 0; b < bs; b++) {
            const int I = i * bs + a, J = A.col[q] * bs + b;
            const int kmax = std::min(I, J);
            cd s = 0.0;
            for (int K : cols[I]) {
              if (K > kmax) break;
              const cd l = (K == I) ? cd(1.0) : M[static_cast<size_t>(I) * N + K];
              if (K <= J) s += l * M[static_cast<size_t>(K) * N + J];
            }
            amax = std::max(amax, std::abs(A.block(q)[a * bs + b]));
            emax = std::max(emax, std::abs(s - A.block(q)[a * bs + b]));
          }
    return emax / amax;
  }
};

// ---------------------------------------------------------------------------------------------------------------
// The even-odd reference: host algebra in double on full-length lexicographic vectors that are zero off parity p,
// from the assembled full A (verified against DiracCoarse::M); nearest neighbours always have the other parity,
// so A_pp is the diagonal X_p
// ---------------------------------------------------------------------------------------------------------------
struct EOHost {
  const ilu0::BlockCSR &A;
  const std::vector<int> &parity;
  int bs;

  std::vector<cd> keep(const std::vector<cd> &v, int p) const
  {
    std::vector<cd> y(v.size(), 0.0);
    for (int i = 0; i < A.n; i++)
      if (parity[i] == p)
        std::copy_n(v.begin() + static_cast<size_t>(i) * bs, bs, y.begin() + static_cast<size_t>(i) * bs);
    return y;
  }

  /** X_p v, or X_p^{-1} v */
  std::vector<cd> X(const std::vector<cd> &v, int p, bool inverse) const
  {
    std::vector<cd> y(v.size(), 0.0);
    for (int i = 0; i < A.n; i++) {
      if (parity[i] != p) continue;
      const cd *D = A.block(A.find(i, i));
      const cd *vi = v.data() + static_cast<size_t>(i) * bs;
      cd *yi = y.data() + static_cast<size_t>(i) * bs;
      if (inverse) {
        std::vector<cd> b(vi, vi + bs);
        gauss(std::vector<cd>(D, D + static_cast<size_t>(bs) * bs), b, bs);
        std::copy(b.begin(), b.end(), yi);
      } else {
        for (int a = 0; a < bs; a++) {
          cd s = 0.0;
          for (int c = 0; c < bs; c++) s += D[a * bs + c] * vi[c];
          yi[a] = s;
        }
      }
    }
    return y;
  }

  /** S v = A_pp v - A_pq X_q^{-1} A_qp v */
  std::vector<cd> S(const std::vector<cd> &v, int p) const
  {
    std::vector<cd> y, t;
    ilu0::apply(A, keep(v, p), y); // y_p = X_p v, y_q = A_qp v
    const auto w = X(keep(y, 1 - p), 1 - p, true);
    ilu0::apply(A, w, t); // t_p = A_pq X_q^{-1} A_qp v
    auto out = keep(y, p);
    const auto tp = keep(t, p);
    for (size_t k = 0; k < out.size(); k++) out[k] -= tp[k];
    return out;
  }

  /** the Schur system of each normalization: X_p^{-1} S, S, S X_p^{-1} */
  std::vector<cd> K(const std::vector<cd> &v, int p, ilu0::Normalization nrm) const
  {
    if (nrm == ilu0::Normalization::left) return X(S(v, p), p, true);
    if (nrm == ilu0::Normalization::right) return S(X(v, p, true), p);
    return S(v, p);
  }

  /** B_p X_p r, B_p r, X_p B_p r, with B_p the parity block of (L U)^{-1}, solve(b, z): z = (L U)^{-1} b */
  template <typename Solve>
  std::vector<cd> P(Solve solve, const std::vector<cd> &r, int p, ilu0::Normalization nrm) const
  {
    std::vector<cd> z;
    solve(nrm == ilu0::Normalization::left ? X(r, p, false) : keep(r, p), z);
    z = keep(z, p);
    return nrm == ilu0::Normalization::right ? X(z, p, false) : z;
  }

  /** the same with the point-ILU reference */
  std::vector<cd> P(const PointILU &ref, const std::vector<cd> &r, int p, ilu0::Normalization nrm) const
  {
    return P([&](const std::vector<cd> &b, std::vector<cd> &z) { ref.solve(b, z); }, r, p, nrm);
  }
};

// ---------------------------------------------------------------------------------------------------------------
// A synthetic coarse operator: X = 4 + noise, Y = noise, seeded, single-precision links as in QUDA's MG.
// sy, sx: noise of Y and X per entry, times 1 / sqrt(bs); only_x: Y is zero in the y, z and t directions.
// Yhat and Xinv are made as DiracCoarse does, so that DiracCoarsePC copies can apply the Schur system.
// keyed: the lattice is the global one (split over the ranks of --gridsize) and every entry comes from the
// counter-based generator of its global site (field_key), so that the operator does not depend on the ranks;
// otherwise one rank and a sequential generator.
// ---------------------------------------------------------------------------------------------------------------
template <int nColor> struct Fixture {
  static constexpr int bs = 2 * nColor;
  lat_dim_t dims = {};
  int n = 0;
  std::shared_ptr<GaugeField> Y_h, X_h, Y_d, X_d, Yhat_d, Xinv_d;
  double kappa = 0.0;
  unsigned long seed = 0;
  double sy = 0.0, sx = 0.0;
  lat_dim_t G = {}; // the global lattice
  int ng = 0;
  std::vector<int> gidx; // global lexicographic index of every local site
  std::unique_ptr<DiracCoarse> dirac;
  std::unique_ptr<DiracM> mat;
  std::unique_ptr<ColorSpinorField> meta;
  std::vector<int> parity;

  std::complex<float> y_entry(int g, int d, int e) const
  {
    if (pzdrive_links) return std::complex<float>(e / bs == e % bs ? 1e-5f : 1e-10f, 0.0f);
    return std::complex<float>(sy * keyed_normal(field_key(seed, g, d, e, 0)),
                               sy * keyed_normal(field_key(seed, g, d, e, 1)));
  }

  std::complex<float> x_entry(int g, int e) const
  {
    if (pzdrive_links) return std::complex<float>(e / bs == e % bs ? 1.0f : 1e-5f, 0.0f);
    return std::complex<float>((e / bs == e % bs ? 4.0 : 0.0) + sx * keyed_normal(field_key(seed, g, 8, e, 0)),
                               sx * keyed_normal(field_key(seed, g, 8, e, 1)));
  }

  Fixture(const std::array<int, 4> &Lg, double kappa, unsigned long seed, double sy_scale = 0.05, double sx_scale = 0.1,
          bool only_x = false, bool keyed = false) :
    kappa(kappa), seed(seed)
  {
    if (!keyed && comm_size() > 1) errorQuda("the sequential fixture is for one rank");
    std::array<int, 4> L;
    for (int d = 0; d < 4; d++) {
      G[d] = Lg[d];
      L[d] = Lg[d] / comm_dim(d);
      if (L[d] * comm_dim(d) != Lg[d] || L[d] % 2)
        errorQuda("lattice %d not split into even parts over %d ranks", Lg[d], comm_dim(d));
      dims[d] = L[d];
    }
    n = L[0] * L[1] * L[2] * L[3];
    ng = G[0] * G[1] * G[2] * G[3];
    gidx.resize(n);
    for (int i = 0; i < n; i++) {
      int x[4], r = i;
      for (int d = 0; d < 4; d++) {
        x[d] = r % L[d] + comm_coord(d) * L[d];
        r /= L[d];
      }
      gidx[i] = ilu0::lexIndex(x, G);
    }

    GaugeFieldParam gp;
    gp.x = dims;
    gp.nColor = bs;
    gp.reconstruct = QUDA_RECONSTRUCT_NO;
    gp.link_type = QUDA_COARSE_LINKS;
    gp.t_boundary = QUDA_PERIODIC_T;
    gp.create = QUDA_ZERO_FIELD_CREATE;
    gp.nDim = 4;
    gp.siteSubset = QUDA_FULL_SITE_SUBSET;

    auto make = [&](QudaFieldLocation loc, QudaFieldGeometry geom) {
      GaugeFieldParam p = gp;
      p.location = loc;
      p.order = loc == QUDA_CUDA_FIELD_LOCATION ? QUDA_NATIVE_GAUGE_ORDER : QUDA_QDP_GAUGE_ORDER;
      p.setPrecision(QUDA_SINGLE_PRECISION);
      p.geometry = geom;
      // ghost zone on the device only (nFace 1 on both, GaugeField::copy checks it): in a multi-GPU build,
      // GaugeField::copy between two padded coarse fields also copies the ghost zone, which an unpadded host field
      // does not have (the device ghosts are exchanged after the copy)
      if (geom == QUDA_COARSE_GEOMETRY) {
        p.nFace = 1;
        const int pad = std::max(
          {(L[0] * L[1] * L[2]) / 2, (L[1] * L[2] * L[3]) / 2, (L[0] * L[2] * L[3]) / 2, (L[0] * L[1] * L[3]) / 2});
        p.ghostExchange = loc == QUDA_CUDA_FIELD_LOCATION ? QUDA_GHOST_EXCHANGE_PAD : QUDA_GHOST_EXCHANGE_NO;
        p.pad = loc == QUDA_CUDA_FIELD_LOCATION ? 2 * pad : 0;
      } else {
        p.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
        p.nFace = 0;
        p.pad = 0;
      }
      return std::make_shared<GaugeField>(p);
    };
    Y_h = make(QUDA_CPU_FIELD_LOCATION, QUDA_COARSE_GEOMETRY);
    X_h = make(QUDA_CPU_FIELD_LOCATION, QUDA_SCALAR_GEOMETRY);

    // fill the host fields through their raw QDP layout, u[d][(parity * volumeCB + x_cb) * bs * bs + row * bs + col]
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    sy = sy_scale / std::sqrt(static_cast<double>(bs));
    sx = sx_scale / std::sqrt(static_cast<double>(bs));
    const size_t site = static_cast<size_t>(bs) * bs;
    if (keyed) {
      for (int i = 0; i < n; i++) {
        int x[4], r = i;
        for (int d = 0; d < 4; d++) {
          x[d] = r % L[d];
          r /= L[d];
        }
        const size_t off = (static_cast<size_t>((x[0] + x[1] + x[2] + x[3]) & 1) * (n / 2) + (i >> 1)) * site;
        for (int d = 0; d < 8; d++) {
          auto *u = static_cast<std::complex<float> *>(Y_h->data(d));
          for (size_t e = 0; e < site; e++) u[off + e] = y_entry(gidx[i], d, static_cast<int>(e));
        }
        auto *u = static_cast<std::complex<float> *>(X_h->data(0));
        for (size_t e = 0; e < site; e++) u[off + e] = x_entry(gidx[i], static_cast<int>(e));
      }
    } else {
      for (int d = 0; d < 8; d++) {
        auto *u = static_cast<std::complex<float> *>(Y_h->data(d));
        const bool zero = only_x && d % 4 != 0;
        for (size_t e = 0; e < n * site; e++) {
          const std::complex<float> z(sy * g(gen), sy * g(gen)); // keep this expression: it fixes the links
          u[e] = zero ? std::complex<float>(0.0f, 0.0f) : z;
        }
      }
    }
    if (!keyed) {
      auto *u = static_cast<std::complex<float> *>(X_h->data(0));
      for (size_t e = 0; e < n * site; e++) {
        const size_t k = e % site;
        u[e] = std::complex<float>((k / bs == k % bs ? 4.0 : 0.0) + sx * g(gen), sx * g(gen));
      }
    }

    Y_d = make(QUDA_CUDA_FIELD_LOCATION, QUDA_COARSE_GEOMETRY);
    X_d = make(QUDA_CUDA_FIELD_LOCATION, QUDA_SCALAR_GEOMETRY);
    // Y: through a device field in the host's (QDP) order with a (zero) ghost zone, then a device-to-device copy, the
    // path MG's own copies take. In a multi-GPU build of this QUDA revision, GaugeField::copy of a coarse-geometry field
    // from the host to the device fails in its bi-directional ghost copy (copy type 3): a segfault with host
    // reordering (a host kernel writes the device ghost), an illegal address with device reordering.
    // X (no ghost zone): reorder on the host
    {
      GaugeFieldParam q(*Y_h);
      q.location = QUDA_CUDA_FIELD_LOCATION;
      q.order = QUDA_QDP_GAUGE_ORDER;
      q.ghostExchange = QUDA_GHOST_EXCHANGE_PAD;
      q.nFace = 1;
      q.pad = 0;
      q.create = QUDA_ZERO_FIELD_CREATE;
      GaugeField Yq(q);
      const size_t dir_bytes = static_cast<size_t>(n) * 2 * bs * bs * sizeof(float);
      for (int d = 0; d < 8; d++) qudaMemcpy(Yq.data(d), Y_h->data(d), dir_bytes, qudaMemcpyHostToDevice);
      Y_d->copy(Yq);
    }
    const QudaFieldLocation reorder = reorder_location();
    reorder_location_set(QUDA_CPU_FIELD_LOCATION);
    X_d->copy(*X_h);
    reorder_location_set(reorder);

    // the even-odd preconditioned links, as in DiracCoarse::initializeCoarse
    {
      GaugeFieldParam p(*Y_d);
      p.create = QUDA_ZERO_FIELD_CREATE;
      Yhat_d = std::make_shared<GaugeField>(p);
      GaugeFieldParam q(*X_d);
      q.create = QUDA_ZERO_FIELD_CREATE;
      Xinv_d = std::make_shared<GaugeField>(q);
      calculateYhat(*Yhat_d, *Xinv_d, *Y_d, *X_d, false);
    }

    DiracParam dp;
    dp.type = QUDA_COARSE_DIRAC;
    dp.kappa = kappa;
    dp.dagger = QUDA_DAG_NO;
    dp.matpcType = QUDA_MATPC_EVEN_EVEN;
    dp.setup_use_mma = false;
    dp.dslash_use_mma = false;
    dirac = std::make_unique<DiracCoarse>(dp, Y_h, X_h, nullptr, nullptr, Y_d, X_d, Xinv_d, Yhat_d);
    mat = std::make_unique<DiracM>(*dirac);

    ColorSpinorParam cp;
    cp.nColor = nColor;
    cp.nSpin = 2;
    cp.nDim = 4;
    cp.x = dims;
    cp.siteSubset = QUDA_FULL_SITE_SUBSET;
    cp.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
    cp.location = QUDA_CUDA_FIELD_LOCATION;
    cp.setPrecision(QUDA_SINGLE_PRECISION, QUDA_INVALID_PRECISION, true);
    cp.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
    cp.twistFlavor = QUDA_TWIST_NO;
    cp.pc_type = QUDA_4D_PC;
    cp.create = QUDA_ZERO_FIELD_CREATE;
    meta = std::make_unique<ColorSpinorField>(cp);

    parity.resize(n);
    for (int i = 0; i < n; i++) {
      int x[4], r = i;
      for (int d = 0; d < 4; d++) {
        x[d] = r % L[d];
        r /= L[d];
      }
      parity[i] = (x[0] + x[1] + x[2] + x[3]) & 1;
    }
  }

  ColorSpinorField host_field() const
  {
    ColorSpinorParam p(*meta);
    p.location = QUDA_CPU_FIELD_LOCATION;
    p.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    p.setPrecision(QUDA_DOUBLE_PRECISION);
    p.create = QUDA_ZERO_FIELD_CREATE;
    return ColorSpinorField(p);
  }

  // host field raw layout (space-spin-color, even-odd site order): parity * volumeCB * bs + x_cb * bs + s * nColor + c
  void put(ColorSpinorField &dev, const std::vector<cd> &v) const
  {
    ColorSpinorField h = host_field();
    auto *p = static_cast<cd *>(h.data());
    for (int i = 0; i < n; i++)
      for (int k = 0; k < bs; k++)
        p[(static_cast<size_t>(parity[i]) * (n / 2) + (i >> 1)) * bs + k] = v[static_cast<size_t>(i) * bs + k];
    dev.copy(h);
  }

  void get(const ColorSpinorField &dev, std::vector<cd> &v) const
  {
    ColorSpinorField h = host_field();
    h.copy(dev);
    const auto *p = static_cast<const cd *>(h.data());
    v.resize(static_cast<size_t>(n) * bs);
    for (int i = 0; i < n; i++)
      for (int k = 0; k < bs; k++)
        v[static_cast<size_t>(i) * bs + k] = p[(static_cast<size_t>(parity[i]) * (n / 2) + (i >> 1)) * bs + k];
  }

  ColorSpinorParam parity_param() const
  {
    ColorSpinorParam p(*meta);
    p.siteSubset = QUDA_PARITY_SITE_SUBSET;
    p.x[0] /= 2;
    p.create = QUDA_ZERO_FIELD_CREATE;
    return p;
  }

  // single-parity fields: v is a full-length lexicographic vector, of which the sites of parity p are used
  // (put) or set, the others zero (get); the host layout of a parity field is x_cb * bs + s * nColor + c
  void put_parity(ColorSpinorField &dev, const std::vector<cd> &v, int p) const
  {
    ColorSpinorParam hp = parity_param();
    hp.location = QUDA_CPU_FIELD_LOCATION;
    hp.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    hp.setPrecision(QUDA_DOUBLE_PRECISION);
    ColorSpinorField h(hp);
    auto *raw = static_cast<cd *>(h.data());
    for (int i = 0; i < n; i++)
      if (parity[i] == p)
        for (int k = 0; k < bs; k++) raw[static_cast<size_t>(i >> 1) * bs + k] = v[static_cast<size_t>(i) * bs + k];
    dev.copy(h);
  }

  void get_parity(const ColorSpinorField &dev, std::vector<cd> &v, int p) const
  {
    ColorSpinorParam hp = parity_param();
    hp.location = QUDA_CPU_FIELD_LOCATION;
    hp.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    hp.setPrecision(QUDA_DOUBLE_PRECISION);
    ColorSpinorField h(hp);
    h.copy(dev);
    const auto *raw = static_cast<const cd *>(h.data());
    v.assign(static_cast<size_t>(n) * bs, 0.0);
    for (int i = 0; i < n; i++)
      if (parity[i] == p)
        for (int k = 0; k < bs; k++) v[static_cast<size_t>(i) * bs + k] = raw[static_cast<size_t>(i >> 1) * bs + k];
  }

  /** keyed: the links of every global site, as ilu0::build reads them (X, Y_{d+4}, Y_d), in single precision */
  std::vector<cd> raw_global() const
  {
    const size_t bb = static_cast<size_t>(bs) * bs;
    std::vector<cd> raw(static_cast<size_t>(ng) * 9 * bb);
    for (int g = 0; g < ng; g++) {
      cd *r = raw.data() + static_cast<size_t>(g) * 9 * bb;
      for (size_t e = 0; e < bb; e++) {
        r[e] = cd(x_entry(g, static_cast<int>(e)));
        for (int d = 0; d < 4; d++) {
          r[(1 + d) * bb + e] = cd(y_entry(g, d + 4, static_cast<int>(e)));
          r[(5 + d) * bb + e] = cd(y_entry(g, d, static_cast<int>(e)));
        }
      }
    }
    return raw;
  }

  /** A DiracCoarsePC sharing the links of the full operator, as MG::createCoarseDirac makes it */
  std::unique_ptr<DiracCoarsePC> make_pc(QudaMatPCType matpc) const
  {
    DiracParam dp;
    dp.type = QUDA_COARSEPC_DIRAC;
    dp.kappa = kappa;
    dp.dagger = QUDA_DAG_NO;
    dp.matpcType = matpc;
    dp.setup_use_mma = false;
    dp.dslash_use_mma = false;
    return std::make_unique<DiracCoarsePC>(*dirac, dp);
  }
};

// Eight right-hand sides in one call (number 3 is zero; the outputs hold older values) against eight single calls,
// bitwise; the batch again, bitwise; the call counters. With X_p (left normalization) the X_p product is QUDA's coarse
// clover kernel, whose autotuned multi-RHS launch need not round like the single-RHS one: then batch vs single calls
// is compared to a relative tolerance (max |diff| / max |z|), and the triangular solves are covered by the other
// normalizations
template <typename Put, typename Get, typename Rnd>
static void batch_check(CoarseILU0 &ilu, const ColorSpinorParam &cp, Put put, Get get, Rnd rnd, const std::string &tag)
{
  const bool clover = ilu.pcParity() >= 0 && ilu.normalization() == ilu0::Normalization::left;
  constexpr int nb = 8;
  std::vector<std::vector<cd>> in(nb);
  for (auto &v : in) v = rnd();
  std::fill(in[3].begin(), in[3].end(), cd(0.0));
  std::vector<ColorSpinorField> din, dout;
  resize(din, nb, cp);
  resize(dout, nb, cp);
  for (int j = 0; j < nb; j++) {
    put(din[j], in[j]);
    put(dout[j], rnd());
  }
  const long calls0 = ilu.calls(), applies0 = ilu.applies();
  const auto hist0 = ilu.rhsPerCall();

  std::vector<std::vector<cd>> zb(nb), z1(nb), z2(nb);
  ilu(dout, din);
  for (int j = 0; j < nb; j++) get(dout[j], zb[j]);
  ColorSpinorField d1(cp);
  for (int j = 0; j < nb; j++) {
    ilu(d1, din[j]);
    get(d1, z1[j]);
  }
  ilu(dout, din);
  for (int j = 0; j < nb; j++) get(dout[j], z2[j]);

  double d_single = 0, d_repeat = 0, zmax = 0, amax = 0;
  for (int j = 0; j < nb; j++) {
    d_single = std::max(d_single, maxdiff(zb[j], z1[j]));
    d_repeat = std::max(d_repeat, maxdiff(zb[j], z2[j]));
    for (auto &z : zb[j]) amax = std::max(amax, std::abs(z));
  }
  for (auto &z : zb[3]) zmax = std::max(zmax, std::abs(z));
  comm_allreduce_max(d_single);
  comm_allreduce_max(d_repeat);
  comm_allreduce_max(zmax);
  comm_allreduce_max(amax);
  if (clover)
    check(d_single <= 1e-5 * amax,
          tag + " batch of 8 in one call vs 8 single calls (X_p by QUDA's clover kernel): max |diff| / max |z|",
          d_single / amax, 1e-5);
  else
    check(d_single == 0.0, tag + " batch of 8 in one call vs 8 single calls: bitwise (max diff)", d_single, 0.0);
  check(zmax == 0.0, tag + " batch: the zero input gives exactly zero (max |z|)", zmax, 0.0);
  check(d_repeat == 0.0, tag + " batch repeated through the same workspace: bitwise (max diff)", d_repeat, 0.0);
  auto hist = ilu.rhsPerCall();
  const long c8 = hist[8] - (hist0.count(8) ? hist0.at(8) : 0);
  check(ilu.calls() - calls0 == 10 && ilu.applies() - applies0 == 24 && c8 == 2,
        tag + " counters: 10 calls, 24 right-hand sides, 2 calls with 8");
}

// The full system through PreconditionedSolver: prepare, GCR(16) on the Schur system of pcd (with the ILU as its
// preconditioner, or none), reconstruct. All right-hand sides in one solve. Returns the GCR iterations.
template <int nColor>
static int eo_solve(const Fixture<nColor> &f, const DiracCoarsePC &pcd, const DiracM &K, CoarseILU0 *ilu,
                    const std::vector<std::vector<cd>> &b, double tol, std::vector<std::vector<cd>> &x,
                    double *dev_res = nullptr)
{
  SolverParam sp;
  sp.inv_type = QUDA_GCR_INVERTER;
  sp.inv_type_precondition = QUDA_INVALID_INVERTER;
  sp.residual_type = QUDA_L2_RELATIVE_RESIDUAL;
  sp.tol = tol;
  sp.maxiter = 2000;
  sp.Nkrylov = 16;
  sp.delta = 1e-8; // as MG's coarsest solver
  sp.pipeline = 8;
  sp.precision = f.meta->Precision();
  sp.precision_sloppy = f.meta->Precision();
  sp.precision_precondition = f.meta->Precision();
  sp.use_init_guess = QUDA_USE_INIT_GUESS_NO;
  sp.compute_true_res = false;
  sp.max_res_increase = 1;
  sp.max_res_increase_total = 10;
  sp.iter = 0;
  Solver *gcr = ilu ? static_cast<Solver *>(new GCR(K, *ilu, K, K, K, sp)) : Solver::create(sp, K, K, K, K);
  PreconditionedSolver solver(*gcr, pcd, sp, ""); // owns gcr

  ColorSpinorParam cp(*f.meta);
  cp.create = QUDA_ZERO_FIELD_CREATE;
  std::vector<ColorSpinorField> bd, xd;
  resize(bd, b.size(), cp);
  resize(xd, b.size(), cp);
  for (auto j = 0u; j < b.size(); j++) f.put(bd[j], b[j]);
  solver(xd, bd);
  x.resize(b.size());
  for (auto j = 0u; j < b.size(); j++) f.get(xd[j], x[j]);
  if (dev_res) { // max over the right-hand sides of |b - A x| / |b| with DiracCoarse::M (halo exchange included)
    DiracM fullM(*f.dirac);
    std::vector<ColorSpinorField> rd;
    resize(rd, b.size(), cp);
    *dev_res = 0.0;
    for (auto j = 0u; j < b.size(); j++) {
      fullM(rd[j], xd[j]);
      *dev_res = std::max(*dev_res, std::sqrt(blas::xmyNorm(bd[j], rd[j]) / blas::norm2(bd[j])));
    }
  }
  return sp.iter;
}

template <int nColor> void run(const std::array<int, 4> &L, unsigned long seed)
{
  constexpr int bs = 2 * nColor;
  char name[96];
  snprintf(name, sizeof(name), "[%dx%dx%dx%d, Ncolor %d]", L[0], L[1], L[2], L[3], nColor);
  printfQuda("\n==== fixture %s, seed %lu ====\n", name, seed);
  const std::string tag(name);

  Fixture<nColor> f(L, 0.9, seed);
  SolverParam sp;
  CoarseILU0 ilu(*f.mat, *f.dirac, *f.meta, sp, true);
  const ilu0::BlockCSR &A = ilu.assembled();
  const ilu0::Factors &F = ilu.factors();

  // 1. operator extraction
  {
    const double e = ilu.verifyOperator(*f.meta, 4, seed + 1);
    check(e <= 1e-5, tag + " assembled A v vs DiracCoarse::M v (4 random, 32 corner unit vectors)", e, 1e-5);
    int expect = 0; // distinct neighbours per site: 1 + 2 per direction of extent > 2, 1 per direction of extent 2
    for (int d = 0; d < 4; d++) expect += L[d] > 2 ? 2 : (L[d] == 2 ? 1 : 0);
    bool rows_ok = true;
    for (int i = 0; i < A.n; i++) rows_ok = rows_ok && (A.ptr[i + 1] - A.ptr[i] == 1 + expect);
    check(rows_ok, tag + " every block row has 1 + " + std::to_string(expect) + " blocks (coinciding neighbours summed)");
  }

  // 2. factorization: pattern, ILU(0) property, application against the point reference
  check(F.ok, tag + " factorization succeeded" + (F.ok ? "" : ": " + F.error));
  check(F.LU.ptr == A.ptr && F.LU.col == A.col, tag + " factors keep exactly the blocks of A (no fill)");

  PointILU ref(A);
  {
    const double e = ref.property(A);
    check(e <= 1e-12, tag + " reference: (L U)_ij = A_ij on the pattern", e, 1e-12);
  }

  std::mt19937_64 gen(seed + 7);
  std::normal_distribution<double> g(0.0, 1.0);
  auto random_vector = [&]() {
    std::vector<cd> v(static_cast<size_t>(f.n) * bs);
    for (auto &z : v) z = cd(g(gen), g(gen));
    return v;
  };

  ColorSpinorParam cp(*f.meta);
  cp.create = QUDA_ZERO_FIELD_CREATE;
  ColorSpinorField db(cp), dz(cp);
  std::vector<std::vector<cd>> bs_list, z_first;
  for (int k = 0; k < 3; k++) {
    std::vector<cd> b = random_vector(), z_gpu, z_ref, luz;
    f.put(db, b);
    ilu(dz, db);
    f.get(dz, z_gpu);
    ref.solve(b, z_ref);
    ref.lu(z_gpu, luz);
    const double ez = rel(z_gpu, z_ref);
    std::vector<cd> r(b.size());
    for (size_t i = 0; i < b.size(); i++) r[i] = b[i] - luz[i];
    const double er = std::sqrt(norm2(r) / norm2(b));
    check(ez <= 1e-4, tag + " rhs " + std::to_string(k) + ": |z_gpu - z_ref| / |z_ref|", ez, 1e-4);
    check(er <= 1e-4, tag + " rhs " + std::to_string(k) + ": |b - L U z_gpu| / |b|", er, 1e-4);
    bs_list.push_back(b);
    z_first.push_back(z_gpu);
  }

  // 3. edge cases
  {
    // zero right-hand side, into an output that holds the previous solution
    std::vector<cd> zero(static_cast<size_t>(f.n) * bs, 0.0), z;
    f.put(db, zero);
    ilu(dz, db);
    f.get(dz, z);
    double amax = 0;
    for (auto &v : z) amax = std::max(amax, std::abs(v));
    check(amax == 0.0, tag + " zero rhs gives exactly zero (max |z|)", amax, 0.0);

    // the first right-hand side again, after the others went through the same workspace
    f.put(db, bs_list[0]);
    ilu(dz, db);
    f.get(dz, z);
    double dmax = 0;
    for (size_t i = 0; i < z.size(); i++) dmax = std::max(dmax, std::abs(z[i] - z_first[0][i]));
    check(dmax == 0.0, tag + " rhs 0 again after rhs 1, 2 and zero: bitwise the same (max diff)", dmax, 0.0);

    // a fresh setup of the same operator gives the same factors and the same result
    CoarseILU0 ilu2(*f.mat, *f.dirac, *f.meta, sp, true);
    double fdiff = 0;
    for (size_t i = 0; i < F.LU.val.size(); i++)
      fdiff = std::max(fdiff, std::abs(F.LU.val[i] - ilu2.factors().LU.val[i]));
    check(fdiff == 0.0 && ilu2.factors().LU.col == F.LU.col, tag + " fresh setup: same factors (max diff)", fdiff, 0.0);
    ilu2(dz, db);
    f.get(dz, z);
    dmax = 0;
    for (size_t i = 0; i < z.size(); i++) dmax = std::max(dmax, std::abs(z[i] - z_first[0][i]));
    check(dmax == 0.0, tag + " fresh setup: bitwise the same application (max diff)", dmax, 0.0);
    check(ilu.applies() == 5 && ilu2.applies() == 1, tag + " application counters (5 and 1)");

    // bad diagonal blocks, through the same factorization the preconditioner uses
    {
      ilu0::BlockCSR B = A;
      const int q = B.find(0, 0);
      std::fill(B.block(q), B.block(q) + bs * bs, cd(0.0));
      const auto G = ilu0::factorize(B);
      check(!G.ok && G.error.find("singular") != std::string::npos && G.error.find("site 0") != std::string::npos,
            tag + " zero diagonal block at site 0 is reported: \"" + G.error + "\"");
    }
    {
      ilu0::BlockCSR B = A;
      B.block(B.find(5, 5))[3] = cd(std::nan(""), 0.0);
      const auto G = ilu0::factorize(B);
      check(!G.ok && G.error.find("not finite") != std::string::npos,
            tag + " NaN in the diagonal block of site 5 is reported: \"" + G.error + "\"");
    }
    {
      // site 2 without its diagonal block
      ilu0::BlockCSR B;
      B.n = A.n;
      B.bs = bs;
      B.ptr.assign(A.n + 1, 0);
      for (int i = 0; i < A.n; i++) {
        for (int q = A.ptr[i]; q < A.ptr[i + 1]; q++) {
          if (i == 2 && A.col[q] == 2) continue;
          B.col.push_back(A.col[q]);
          B.val.insert(B.val.end(), A.block(q), A.block(q) + bs * bs);
        }
        B.ptr[i + 1] = static_cast<int>(B.col.size());
      }
      const auto G = ilu0::factorize(B);
      check(!G.ok && G.error.find("no diagonal block") != std::string::npos,
            tag + " missing diagonal block of site 2 is reported: \"" + G.error + "\"");
    }

    batch_check(
      ilu, cp, [&](ColorSpinorField &d, const std::vector<cd> &v) { f.put(d, v); },
      [&](const ColorSpinorField &d, std::vector<cd> &v) { f.get(d, v); }, random_vector, tag);
  }
}

template <int nColor> void run_eo(const std::array<int, 4> &L, unsigned long seed, bool manufactured)
{
  constexpr int bs = 2 * nColor;
  char name[128];
  snprintf(name, sizeof(name), "[EO %dx%dx%dx%d, Ncolor %d, %s]", L[0], L[1], L[2], L[3], nColor,
           manufactured ? "exact LU" : "random");
  printfQuda("\n==== even-odd fixture %s, seed %lu ====\n", name, seed);
  const std::string tag(name);

  // exact LU: only x links, extent 2 in x (the sites pair up); diagonal noise 1 / sqrt(bs) per entry. Random: links
  // strong enough that GCR alone needs several iterations on the Schur system (with 0.05, as in run(), it needs 2)
  Fixture<nColor> f(L, 0.9, seed, manufactured ? 0.5 : 0.2, manufactured ? 1.0 : 0.5, manufactured);
  SolverParam sp;
  CoarseILU0 full_ilu(*f.mat, *f.dirac, *f.meta, sp, true);
  {
    const double e = full_ilu.verifyOperator(*f.meta, 4, seed + 1);
    check(e <= 1e-5, tag + " assembled A v vs DiracCoarse::M v", e, 1e-5);
  }
  const ilu0::BlockCSR &A = full_ilu.assembled();
  PointILU ref(A);
  const EOHost eo {A, f.parity, bs};

  std::mt19937_64 gen(seed + 17);
  std::normal_distribution<double> g(0.0, 1.0);
  auto random_full = [&]() {
    std::vector<cd> v(static_cast<size_t>(f.n) * bs);
    for (auto &z : v) z = cd(g(gen), g(gen));
    return v;
  };
  auto random_parity = [&](int p) { return eo.keep(random_full(), p); };

  if (manufactured) {
    double e = 0;
    for (int k = 0; k < 2; k++) {
      const auto z = random_full();
      std::vector<cd> az, w;
      ilu0::apply(A, z, az);
      ref.solve(az, w);
      e = std::max(e, rel(w, z));
    }
    check(e <= 1e-10, tag + " the ILU(0) is the exact LU: |(L U)^-1 A z - z| / |z|", e, 1e-10);
    // how far the diagonal blocks are from a multiple of the identity: min over sites of |D - (tr D / bs) 1| / |D|
    double dev = 1e30;
    for (int i = 0; i < A.n; i++) {
      const cd *D = A.block(A.find(i, i));
      cd tr = 0.0;
      for (int a = 0; a < bs; a++) tr += D[a * bs + a];
      double num = 0, den = 0;
      for (int a = 0; a < bs; a++)
        for (int c = 0; c < bs; c++) {
          num += std::norm(D[a * bs + c] - (a == c ? tr / static_cast<double>(bs) : cd(0.0)));
          den += std::norm(D[a * bs + c]);
        }
      dev = std::min(dev, std::sqrt(num / den));
    }
    check(dev >= 0.1, tag + " diagonal blocks are not multiples of 1: min |X - (tr X / bs) 1| / |X|", dev, 0.1);
  }

  struct Case {
    QudaMatPCType matpc;
    int parity;
    ilu0::Normalization nrm;
    const char *name;
  };
  const Case cases[] = {{QUDA_MATPC_EVEN_EVEN, 0, ilu0::Normalization::left, "EVEN_EVEN (X_e^-1 S)"},
                        {QUDA_MATPC_ODD_ODD, 1, ilu0::Normalization::left, "ODD_ODD (X_o^-1 S)"},
                        {QUDA_MATPC_EVEN_EVEN_ASYMMETRIC, 0, ilu0::Normalization::none, "EVEN_EVEN_ASYMMETRIC (S)"},
                        {QUDA_MATPC_ODD_ODD_ASYMMETRIC, 1, ilu0::Normalization::none, "ODD_ODD_ASYMMETRIC (S)"}};
  const ilu0::Normalization all[3] = {ilu0::Normalization::left, ilu0::Normalization::none, ilu0::Normalization::right};
  const char *pname[3] = {"B_p X_p", "B_p", "X_p B_p"};

  for (const Case &c : cases) {
    const std::string t = tag + " " + c.name + ":";
    const int p = c.parity;
    const int m0 = static_cast<int>(c.nrm);
    auto pcd = f.make_pc(c.matpc);
    DiracM K(*pcd);
    CoarseILU0 ilu(K, *f.dirac, *f.meta, sp, true);
    check(ilu.pcParity() == p && ilu.normalization() == c.nrm, t + " parity and normalization from the matpc type");

    const ColorSpinorParam pp = f.parity_param();
    ColorSpinorField dx(pp), dy(pp), dz(pp);

    // 4. the Schur matvec
    {
      double e = 0;
      for (int k = 0; k < 3; k++) {
        const auto v = random_parity(p);
        std::vector<cd> y;
        f.put_parity(dx, v, p);
        K(dy, dx);
        f.get_parity(dy, y, p);
        e = std::max(e, rel(y, eo.K(v, p, c.nrm)));
      }
      check(e <= 1e-5, t + " DiracCoarsePC::M vs the host Schur system (3 random)", e, 1e-5);
      const double el = ilu.verifySchur(*f.meta, 3, seed + 3);
      check(el <= 1e-5, t + " the same through CoarseILU0::verifySchur", el, 1e-5);
    }

    // 5. the preconditioner in all three orders against the host reference
    for (int m = 0; m < 3; m++) {
      double e = 0;
      for (int k = 0; k < 3; k++) {
        const auto r = random_parity(p);
        std::vector<cd> z;
        f.put_parity(dx, r, p);
        ilu.applyPC(dz, dx, p, all[m]);
        f.get_parity(dz, z, p);
        e = std::max(e, rel(z, eo.P(ref, r, p, all[m])));
      }
      check(e <= 1e-4, t + " P = " + pname[m] + " on the GPU vs the host point-ILU reference", e, 1e-4);
    }
    {
      const auto r = random_parity(p);
      std::vector<cd> z1, z2;
      f.put_parity(dx, r, p);
      ilu(dz, dx);
      f.get_parity(dz, z1, p);
      ilu.applyPC(dy, dx, p, c.nrm);
      f.get_parity(dy, z2, p);
      const double d = maxdiff(z1, z2);
      check(d == 0.0, t + " the solver's application is P = " + pname[m0] + " (bitwise)", d, 0.0);
      const auto ea = ilu.verifyApply(*f.meta, 2, seed + 5);
      check(ea[0] <= 1e-4, t + " CoarseILU0::verifyApply", ea[0], 1e-4);
    }

    // 6. the multiplication order: |r - K P r| / |r| with K = DiracCoarsePC::M on the GPU
    {
      const auto e3 = ilu.verifyOrder(*f.meta, 2, seed + 6);
      if (manufactured) {
        check(e3[m0] <= 1e-4, t + " exact LU: |r - K P r| / |r| for P = " + pname[m0], e3[m0], 1e-4);
        for (int m = 0; m < 3; m++)
          if (m != m0)
            check(e3[m] >= 1e-2, t + " exact LU: the order P = " + pname[m] + " is not K^-1 (|r - K P r| / |r|)", e3[m],
                  1e-2);
      } else {
        // not exact: the orders differ by commutators of the same size as the ILU error, so only reported
        printfQuda("INFO  %s |r - K P r| / |r|: B_p X_p %.3e, B_p %.3e, X_p B_p %.3e (this solve: %s)\n", t.c_str(),
                   e3[0], e3[1], e3[2], pname[m0]);
      }
    }
    if (manufactured && c.nrm == ilu0::Normalization::left) {
      // the right-normalized system S X_p^{-1} (not a QUDA operator): host K, GPU P
      for (int m = 0; m < 3; m++) {
        double e = 0;
        for (int k = 0; k < 2; k++) {
          const auto r = random_parity(p);
          std::vector<cd> z;
          f.put_parity(dx, r, p);
          ilu.applyPC(dz, dx, p, all[m]);
          f.get_parity(dz, z, p);
          e = std::max(e, rel(eo.K(z, p, ilu0::Normalization::right), r));
        }
        if (m == 2)
          check(e <= 1e-4, t + " exact LU, K = S X_p^-1 (host): |r - K P r| / |r| for P = X_p B_p", e, 1e-4);
        else
          check(e >= 1e-2, t + " exact LU, K = S X_p^-1 (host): the order P = " + pname[m] + " is not K^-1", e, 1e-2);
      }
    }

    // 7. eight right-hand sides through prepare, GCR on the Schur system, reconstruct; true residual on the host
    {
      std::vector<std::vector<cd>> b(8), x_ilu, x_plain;
      for (auto &v : b) v = random_full();
      SolverParam sp_s;
      CoarseILU0 ilu_s(K, *f.dirac, *f.meta, sp_s, false);
      const double tol = 1e-5;
      const int it_ilu = eo_solve(f, *pcd, K, &ilu_s, b, tol, x_ilu);
      const int it_plain = eo_solve(f, *pcd, K, nullptr, b, tol, x_plain);
      double r_ilu = 0, r_plain = 0;
      for (int j = 0; j < 8; j++) {
        std::vector<cd> ax;
        ilu0::apply(A, x_ilu[j], ax);
        r_ilu = std::max(r_ilu, rel(ax, b[j]));
        ilu0::apply(A, x_plain[j], ax);
        r_plain = std::max(r_plain, rel(ax, b[j]));
      }
      check(r_ilu <= 10 * tol, t + " 8 rhs, GCR + ILU: max |b - A x| / |b| of the full solution (FP64)", r_ilu, 10 * tol);
      check(r_plain <= 10 * tol, t + " 8 rhs, GCR alone: max |b - A x| / |b| of the full solution (FP64)", r_plain,
            10 * tol);
      const auto &hist = ilu_s.rhsPerCall();
      check(hist.size() == 1 && hist.count(8) && hist.at(8) == ilu_s.calls() && ilu_s.calls() == it_ilu,
            t + " one ILU call with 8 rhs per GCR iteration (" + std::to_string(ilu_s.calls()) + " calls)");
      check(it_ilu < it_plain,
            t + " GCR iterations with / without ILU: " + std::to_string(it_ilu) + " / " + std::to_string(it_plain));
      if (manufactured)
        check(it_ilu <= 2, t + " exact LU: GCR + ILU converges in " + std::to_string(it_ilu) + " iteration(s)");
    }

    batch_check(
      ilu, pp, [&](ColorSpinorField &d, const std::vector<cd> &v) { f.put_parity(d, v, p); },
      [&](const ColorSpinorField &d, std::vector<cd> &v) { f.get_parity(d, v, p); }, [&]() { return random_parity(p); },
      t);
  }
}

/** The block of the rows and columns of this rank's sites (global indices gidx), in local order */
static ilu0::BlockCSR restrict_block(const ilu0::BlockCSR &Ag, const std::vector<int> &gidx)
{
  const int nl = static_cast<int>(gidx.size()), bs = Ag.bs;
  const size_t bb = static_cast<size_t>(bs) * bs;
  std::vector<int> local(Ag.n, -1);
  for (int l = 0; l < nl; l++) local[gidx[l]] = l;
  ilu0::BlockCSR A;
  A.n = nl;
  A.bs = bs;
  A.ptr.assign(nl + 1, 0);
  for (int l = 0; l < nl; l++) {
    std::map<int, int> row; // local column -> block of Ag
    for (int q = Ag.ptr[gidx[l]]; q < Ag.ptr[gidx[l] + 1]; q++)
      if (local[Ag.col[q]] >= 0) row[local[Ag.col[q]]] = q;
    for (auto &kv : row) {
      A.col.push_back(kv.first);
      A.val.insert(A.val.end(), Ag.block(kv.second), Ag.block(kv.second) + bb);
    }
    A.ptr[l + 1] = static_cast<int>(A.col.size());
  }
  return A;
}

/** max |A - B| / max |B| over the blocks; infinity if the patterns differ (max over the ranks) */
static double csr_diff(const ilu0::BlockCSR &A, const ilu0::BlockCSR &B)
{
  double d = 0.0;
  if (A.n != B.n || A.bs != B.bs || A.ptr != B.ptr || A.col != B.col) {
    d = std::numeric_limits<double>::infinity();
  } else {
    double bmax = 0.0;
    for (size_t k = 0; k < B.val.size(); k++) {
      d = std::max(d, std::abs(A.val[k] - B.val[k]));
      bmax = std::max(bmax, std::abs(B.val[k]));
    }
    d /= bmax;
  }
  comm_allreduce_max(d);
  return d;
}

template <int nColor> void run_mr(const std::array<int, 4> &Lg, unsigned long seed)
{
  constexpr int bs = 2 * nColor;
  char name[160];
  snprintf(name, sizeof(name), "[MR %dx%dx%dx%d on %d ranks (grid %d %d %d %d), Ncolor %d]", Lg[0], Lg[1], Lg[2], Lg[3],
           comm_size(), comm_dim(0), comm_dim(1), comm_dim(2), comm_dim(3), nColor);
  printfQuda("\n==== multi-rank fixture %s, seed %lu ====\n", name, seed);
  const std::string tag(name);

  Fixture<nColor> f(Lg, 0.9, seed, 0.2, 0.5, false, true);
  const int nl = f.n;

  // the references: the global operator from the keyed links (every rank builds it), and this rank's block of it
  const ilu0::BlockCSR Ag
    = ilu0::build(f.raw_global(), {{0, 0, 0, 0}}, f.G, f.G, {false, false, false, false}, bs, f.kappa);
  const ilu0::BlockCSR Ar = restrict_block(Ag, f.gidx);
  const ilu0::Factors Fg = ilu0::factorize(Ag), Fr = ilu0::factorize(Ar);
  check(Fg.ok && Fr.ok, tag + " reference factorizations (global and this rank's block)");
  std::vector<int> pg(f.ng);
  for (int g = 0; g < f.ng; g++) {
    int x[4];
    ilu0::lexCoords(g, f.G, x);
    pg[g] = (x[0] + x[1] + x[2] + x[3]) & 1;
  }
  const EOHost eog {Ag, pg, bs}, eor {Ar, f.parity, bs};
  auto solve_g = [&](const std::vector<cd> &b, std::vector<cd> &z) { ilu0::solveHost(Fg, b, z); };
  auto solve_r = [&](const std::vector<cd> &b, std::vector<cd> &z) { ilu0::solveHost(Fr, b, z); };

  // keyed global vectors (the same on every rank), and the part of this rank
  auto gvec = [&](int k, int p) {
    std::vector<cd> v(static_cast<size_t>(f.ng) * bs, 0.0);
    for (int g = 0; g < f.ng; g++)
      if (p < 0 || pg[g] == p)
        for (int a = 0; a < bs; a++)
          v[static_cast<size_t>(g) * bs + a] = cd(keyed_normal(field_key(seed + 100 + k, g, 9, a, 0)),
                                                  keyed_normal(field_key(seed + 100 + k, g, 9, a, 1)));
    return v;
  };
  auto local_of = [&](const std::vector<cd> &vg) {
    std::vector<cd> v(static_cast<size_t>(nl) * bs);
    for (int l = 0; l < nl; l++)
      std::copy_n(vg.begin() + static_cast<size_t>(f.gidx[l]) * bs, bs, v.begin() + static_cast<size_t>(l) * bs);
    return v;
  };
  std::mt19937_64 gen(seed + 7919ul * comm_rank());
  std::normal_distribution<double> gn(0.0, 1.0);
  auto random_local = [&](int p) {
    std::vector<cd> v(static_cast<size_t>(nl) * bs, 0.0);
    for (int l = 0; l < nl; l++)
      if (p < 0 || f.parity[l] == p)
        for (int a = 0; a < bs; a++) v[static_cast<size_t>(l) * bs + a] = cd(gn(gen), gn(gen));
    return v;
  };
  auto max_ranks = [](double e) {
    comm_allreduce_max(e);
    return e;
  };

  const ilu0::Scope scopes[2] = {ilu0::Scope::local, ilu0::Scope::global};
  ColorSpinorParam cp(*f.meta);
  cp.create = QUDA_ZERO_FIELD_CREATE;
  ColorSpinorField db(cp), dz(cp);

  // full coarse solve
  for (auto scope : scopes) {
    const bool global = scope == ilu0::Scope::global;
    const std::string t = tag + (global ? " global:" : " local:");
    SolverParam sp;
    CoarseILU0 ilu(*f.mat, *f.dirac, *f.meta, sp, true, scope);
    const double e = ilu.verifyOperator(*f.meta, 2, seed + 1);
    check(e <= 1e-5,
          t + " assembled matrix vs DiracCoarse::M with its halo exchange"
            + (!global && comm_size() > 1 ? " (rank by rank: the rows of a rank vs its block)" : ""),
          e, 1e-5);
    const double d = csr_diff(ilu.assembled(), global ? Ag : Ar);
    check(d <= 1e-14,
          t + " assembled matrix vs the reference from the keyed links ("
            + (global ? "whole operator" : "this rank's block") + "): max |diff| / max |A|",
          d, 1e-14);
    double err = 0.0;
    uint64_t sum = 0;
    for (int k = 0; k < 2; k++) {
      const auto bg = gvec(k, -1);
      const auto b = local_of(bg);
      std::vector<cd> z, zr;
      f.put(db, b);
      ilu(dz, db);
      f.get(dz, z);
      if (global) {
        std::vector<cd> zg;
        solve_g(bg, zg);
        zr = local_of(zg);
      } else {
        solve_r(b, zr);
      }
      err = std::max(err, max_ranks(rel(z, zr)));
      sum ^= checksum(z, f.gidx, bs);
    }
    check(err <= 1e-4, t + " full (L U)^-1 on the GPU vs the host factors of the reference", err, 1e-4);
    printfQuda("INFO  %s full apply checksum %016llx (global scope: the same on any number of ranks)\n", t.c_str(),
               static_cast<unsigned long long>(sum));
    batch_check(
      ilu, cp, [&](ColorSpinorField &dd, const std::vector<cd> &v) { f.put(dd, v); },
      [&](const ColorSpinorField &dd, std::vector<cd> &v) { f.get(dd, v); }, [&]() { return random_local(-1); }, t);
  }

  // even-odd coarse solve
  const std::pair<QudaMatPCType, ilu0::Normalization> pcs[2]
    = {{QUDA_MATPC_EVEN_EVEN, ilu0::Normalization::left}, {QUDA_MATPC_EVEN_EVEN_ASYMMETRIC, ilu0::Normalization::none}};
  for (const auto &pc : pcs) {
    auto pcd = f.make_pc(pc.first);
    DiracM K(*pcd);
    const std::string tp = tag + (pc.first == QUDA_MATPC_EVEN_EVEN ? " EVEN_EVEN" : " EVEN_EVEN_ASYMMETRIC");
    std::vector<std::vector<cd>> b(8), x;
    for (auto &v : b) v = random_local(-1);
    const double tol = 1e-5;
    double res = 0.0;
    const int it_plain = eo_solve(f, *pcd, K, nullptr, b, tol, x, &res);
    check(res <= 10 * tol, tp + ": 8 rhs, GCR alone: max true residual (DiracCoarse::M)", res, 10 * tol);
    int it[2] = {0, 0};
    for (int s = 0; s < 2; s++) {
      const bool global = scopes[s] == ilu0::Scope::global;
      const std::string t = tp + (global ? " global:" : " local:");
      SolverParam sp;
      CoarseILU0 ilu(K, *f.dirac, *f.meta, sp, true, scopes[s]);
      if (global || comm_size() == 1) {
        const double es = ilu.verifySchur(*f.meta, 2, seed + 3);
        check(es <= 1e-5, t + " DiracCoarsePC::M vs the host Schur complement (gathered vectors)", es, 1e-5);
      }
      ilu.verifyOrder(*f.meta, 2, seed + 6);
      const auto ea = ilu.verifyApply(*f.meta, 2, seed + 5);
      check(ea[0] <= 1e-4, t + " CoarseILU0::verifyApply", ea[0], 1e-4);

      const ColorSpinorParam pp = f.parity_param();
      ColorSpinorField dx(pp), dy(pp);
      double err = 0.0;
      uint64_t sum = 0;
      for (int k = 0; k < 2; k++) {
        const auto rg = gvec(k, 0);
        const auto r = local_of(rg);
        std::vector<cd> z, zr;
        f.put_parity(dx, r, 0);
        ilu(dy, dx);
        f.get_parity(dy, z, 0);
        zr = global ? local_of(eog.P(solve_g, rg, 0, pc.second)) : eor.P(solve_r, r, 0, pc.second);
        err = std::max(err, max_ranks(rel(z, zr)));
        sum ^= checksum(z, f.gidx, bs);
      }
      check(err <= 1e-4, t + " P on the GPU vs the host factors of the reference", err, 1e-4);
      printfQuda("INFO  %s even-odd apply checksum %016llx (global scope: the same on any number of ranks)\n",
                 t.c_str(), static_cast<unsigned long long>(sum));

      SolverParam sp_s;
      CoarseILU0 ilu_s(K, *f.dirac, *f.meta, sp_s, false, scopes[s]);
      it[s] = eo_solve(f, *pcd, K, &ilu_s, b, tol, x, &res);
      check(res <= 10 * tol, t + " 8 rhs, GCR + ILU: max true residual after reconstruction (DiracCoarse::M)", res,
            10 * tol);
      const auto &hist = ilu_s.rhsPerCall();
      check(hist.size() == 1 && hist.count(8) && hist.at(8) == ilu_s.calls() && ilu_s.calls() == it[s],
            t + " one ILU call with 8 rhs per GCR iteration (" + std::to_string(ilu_s.calls()) + " calls)");
      batch_check(
        ilu, pp, [&](ColorSpinorField &dd, const std::vector<cd> &v) { f.put_parity(dd, v, 0); },
        [&](const ColorSpinorField &dd, std::vector<cd> &v) { f.get_parity(dd, v, 0); },
        [&]() { return random_local(0); }, t);
    }
    printfQuda("INFO  %s: GCR iterations, 8 rhs: alone %d, block-Jacobi ILU %d, global ILU %d\n", tp.c_str(), it_plain,
               it[0], it[1]);
    // block Jacobi over many ranks keeps little of a small lattice (16 ranks: 2^4 sites each), so it need not beat
    // GCR alone on these well-conditioned fixtures; the global ILU must
    check(it[1] < it_plain && it[0] <= it_plain,
          tp + ": global ILU fewer GCR iterations than GCR alone, block-Jacobi ILU not more");
    check(it[1] <= it[0] || comm_size() == 1,
          tp + ": the global ILU needs at most the iterations of the block-Jacobi ILU");
    check(comm_size() > 1 || it[1] == it[0], tp + ": on one rank both scopes are the same preconditioner");
  }
}

template <int nColor> void bench(const std::array<int, 4> &Lg, int ncalls)
{
  Fixture<nColor> f(Lg, 0.9, 41, 0.2, 0.5, false, true);
  auto pcd = f.make_pc(QUDA_MATPC_EVEN_EVEN);
  DiracM K(*pcd);
  const ColorSpinorParam pp = f.parity_param();
  constexpr int nb = 8;
  std::vector<ColorSpinorField> in, out_a, out_b;
  resize(in, nb, pp);
  resize(out_a, nb, pp);
  resize(out_b, nb, pp);
  std::mt19937_64 gen(41 + 7919ul * comm_rank());
  std::normal_distribution<double> gn(0.0, 1.0);
  for (auto &x : in) {
    std::vector<cd> v(static_cast<size_t>(f.n) * 2 * nColor, 0.0);
    for (int l = 0; l < f.n; l++)
      if (f.parity[l] == 0)
        for (int a = 0; a < 2 * nColor; a++) v[static_cast<size_t>(l) * 2 * nColor + a] = cd(gn(gen), gn(gen));
    f.put_parity(x, v, 0);
  }
  printfQuda("\n==== bench: %dx%dx%dx%d, Ncolor %d, even-odd symmetric (B_e X_e), %d ranks, %d calls per case ====\n",
             Lg[0], Lg[1], Lg[2], Lg[3], nColor, comm_size(), ncalls);
  std::vector<ilu0::Scope> scopes = {ilu0::Scope::local};
  if (comm_size() > 1) scopes.push_back(ilu0::Scope::global);
  for (auto scope : scopes) {
    SolverParam sp;
    CoarseILU0 ilu(K, *f.dirac, *f.meta, sp, false, scope);
    const char *sname = scope == ilu0::Scope::global ? "global" : (comm_size() > 1 ? "local (block Jacobi)" : "local");
    for (int nrhs : {1, nb}) {
      vector_ref<const ColorSpinorField> i(in.begin(), in.begin() + nrhs);
      vector_ref<ColorSpinorField> oa(out_a.begin(), out_a.begin() + nrhs), ob(out_b.begin(), out_b.begin() + nrhs);
      const std::pair<ilu0::Kernel, const char *> kernels[4] = {{ilu0::Kernel::perrhs, "one sweep per rhs"},
                                                                {ilu0::Kernel::batch, "batched sweeps"},
                                                                {ilu0::Kernel::split, "split batched sweeps"},
                                                                {ilu0::Kernel::tc, "tensor-core sweeps"}};
      std::vector<std::vector<cd>> ref(nrhs);
      for (const auto &kn : kernels) {
        ilu.setKernel(kn.first);
        vector_ref<ColorSpinorField> &o = kn.first == ilu0::Kernel::perrhs ? oa : ob;
        for (int c = 0; c < 3; c++) ilu(o, i); // tuning and warm-up
        qudaDeviceSynchronize();
        comm_barrier();
        host_timer_t timer;
        timer.start();
        for (int c = 0; c < ncalls; c++) ilu(o, i);
        qudaDeviceSynchronize();
        timer.stop();
        double ms = 1e3 * timer.last() / ncalls;
        comm_allreduce_max(ms);
        printfQuda("BENCH scope %-20s nrhs %d %-24s %.4f ms per call, %.4f ms per right-hand side\n", sname, nrhs,
                   kn.second, ms, ms / nrhs);
        // the A/B on the same factors and inputs, against the one-sweep-per-rhs application
        double d = 0.0, zmax = 0.0;
        for (int k = 0; k < nrhs; k++) {
          std::vector<cd> z;
          f.get_parity(o[k], z, 0);
          if (kn.first == ilu0::Kernel::perrhs) {
            ref[k] = z;
            continue;
          }
          d = std::max(d, maxdiff(z, ref[k]));
          for (auto &v : ref[k]) zmax = std::max(zmax, std::abs(v));
        }
        if (kn.first == ilu0::Kernel::perrhs) continue;
        comm_allreduce_max(d);
        comm_allreduce_max(zmax);
        if (kn.first == ilu0::Kernel::batch)
          check(d == 0.0,
                std::string("bench ") + sname + ", " + std::to_string(nrhs)
                  + " rhs: batched vs per-rhs sweeps on the same factors, bitwise (max |diff|)",
                d, 0.0);
        else // split: the columns in another order; tc: FP64 sums. Single-precision results, each ~6e-7 from FP64
          check(d <= 1e-5 * zmax,
                std::string("bench ") + sname + ", " + std::to_string(nrhs)
                  + " rhs: " + (kn.first == ilu0::Kernel::tc ? "tensor-core" : "split")
                  + " vs per-rhs sweeps on the same factors (max |diff| / max |z|)",
                d / zmax, 1e-5);
      }
    }
    ilu.printStats();
  }
}

/** The full application (L U)^{-1} r on the pzdrive3d_qcd matrix, as SuperLU_DIST and lupanar_cuda_qcd solve it */
template <int nColor> void bench_pzdrive(const std::array<int, 4> &Lg, int ncalls)
{
  pzdrive_links = true;
  Fixture<nColor> f(Lg, -1.0, 51, 0.0, 0.0, false, true);
  ColorSpinorParam fp(*f.meta);
  fp.create = QUDA_ZERO_FIELD_CREATE;
  constexpr int nmax = 32;
  std::vector<ColorSpinorField> in, out;
  resize(in, nmax, fp);
  resize(out, nmax, fp);
  std::mt19937_64 gen(51 + 7919ul * comm_rank());
  std::normal_distribution<double> gn(0.0, 1.0);
  for (auto &x : in) {
    std::vector<cd> v(static_cast<size_t>(f.n) * 2 * nColor);
    for (auto &z : v) z = cd(gn(gen), gn(gen));
    f.put(x, v);
  }
  printfQuda("\n==== bench pzdrive3d_qcd: %dx%dx%dx%d, blocks %d, full application, %d ranks, %d calls per case ====\n",
             Lg[0], Lg[1], Lg[2], Lg[3], 2 * nColor, comm_size(), ncalls);
  std::vector<ilu0::Scope> scopes = {ilu0::Scope::local};
  if (comm_size() > 1) scopes.push_back(ilu0::Scope::global);
  for (auto scope : scopes) {
    SolverParam sp;
    CoarseILU0 ilu(*f.mat, *f.dirac, *f.meta, sp, false, scope);
    ilu.setKernel(ilu0::Kernel::tc);
    const char *sname = scope == ilu0::Scope::global ? "global" : (comm_size() > 1 ? "local (block Jacobi)" : "local");
    for (int nrhs : {1, 8, 16, 32}) {
      vector_ref<const ColorSpinorField> i(in.begin(), in.begin() + nrhs);
      vector_ref<ColorSpinorField> o(out.begin(), out.begin() + nrhs);
      for (int c = 0; c < 3; c++) ilu(o, i); // tuning and warm-up
      qudaDeviceSynchronize();
      comm_barrier();
      host_timer_t timer;
      timer.start();
      for (int c = 0; c < ncalls; c++) ilu(o, i);
      qudaDeviceSynchronize();
      timer.stop();
      double ms = 1e3 * timer.last() / ncalls;
      comm_allreduce_max(ms);
      printfQuda("BENCH pzdrive scope %-20s factors %-6s nrhs %2d tensor-core sweeps %.4f ms per call, %.4f ms per right-hand side\n",
                 sname, ilu.factorPrecision() == ilu0::FactorPrecision::half ? "half" : "single", nrhs, ms, ms / nrhs);
      // no host factors are kept here: only check that the output is finite and nonzero
      std::vector<cd> z;
      f.get(o[0], z);
      double zmax = 0.0;
      bool finite = true;
      for (auto &v : z) {
        finite = finite && std::isfinite(v.real()) && std::isfinite(v.imag());
        zmax = std::max(zmax, std::abs(v));
      }
      check(finite && zmax > 0.0, std::string("bench pzdrive ") + sname + ", " + std::to_string(nrhs) + " rhs: finite, nonzero output");
      double zsum = 0.0; // the same on every run of the same factors: compares the host and GPU-aware gathers
      for (auto &v : z) zsum += std::abs(v);
      comm_allreduce_sum(zsum);
      printfQuda("BENCH pzdrive scope %-20s nrhs %2d checksum %.17g\n", sname, nrhs, zsum);
    }
    ilu.printStats();
  }
}

int main(int argc, char **argv)
{
  auto app = make_app();
  int ilu_bench = 0, ilu_bench_pzdrive = 0;
  app->add_option("--ilu-bench", ilu_bench,
                  "Only time the coarse ILU(0) application: this many calls per case (default 0: run the tests)");
  app->add_option("--ilu-bench-pzdrive", ilu_bench_pzdrive,
                  "Only time the ILU(0) application on the pzdrive3d_qcd matrix: this many calls per case");
  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }
  initComms(argc, argv, gridsize_from_cmdline);
  initQuda(device_ordinal);
  setVerbosity(QUDA_SUMMARIZE);

  if (ilu_bench_pzdrive > 0) {
    bench_pzdrive<32>({8, 8, 8, 16}, ilu_bench_pzdrive);
    printfQuda("\ncoarse_ilu0_test: %d failed checks\n", failures);
    endQuda();
    finalizeComms();
    return failures;
  }
  if (ilu_bench > 0) {
    bench<32>({4, 4, 4, 8}, ilu_bench);
    printfQuda("\ncoarse_ilu0_test: %d failed checks\n", failures);
    endQuda();
    finalizeComms();
    return failures;
  }

  if (comm_size() == 1) {
    run<24>({2, 2, 2, 2}, 11); // every direction of extent 2: forward and backward neighbour coincide
    run<24>({4, 2, 2, 2}, 12); // extent 4 in x: distinct neighbours and wraparound
    run<24>({4, 4, 2, 2}, 13); // larger, more levels
    // 32 null-space vectors (blocks of 64) need 32 in QUDA_MULTIGRID_NVEC_LIST
    run<32>({2, 2, 2, 2}, 14);
    run<32>({4, 2, 2, 2}, 15);

    // even-odd (Schur) coarse solve
    run_eo<24>({2, 2, 2, 2}, 21, true);
    run_eo<24>({4, 4, 2, 2}, 22, false);
    run_eo<32>({2, 2, 2, 2}, 23, true);
    run_eo<32>({4, 2, 2, 2}, 24, false);
  }

  // several ranks (the global lattice split over --gridsize); also on one rank, for the checksums
  run_mr<24>({4, 4, 4, 4}, 31);
  run_mr<32>({4, 4, 4, 8}, 32); // the coarsest lattice of 32^3 x 64 with blocks 4^4 and 2^4

  printfQuda("\ncoarse_ilu0_test: %d failed checks\n", failures);
  endQuda();
  finalizeComms();
  return failures;
}
