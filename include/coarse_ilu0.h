#pragma once

#include <array>
#include <complex>
#include <map>
#include <string>
#include <vector>

#include <quda_define.h>
#include <invert_quda.h>
#include <device_vector.h>

/**
   @file coarse_ilu0.h

   Block ILU(0) of a coarse multigrid operator, applied as the preconditioner of the coarsest-level GCR
   (QudaMultigridParam::coarse_solver_ilu0, coarse_solver_ilu0_global) and of the smoother and the near-null setup
   solver of a coarse level (smoother_ilu0, setup_ilu0).

   The coarse operator applied by DiracCoarse::M is, for every coarse site x,

     (A v)(x) = X(x) v(x) - kappa sum_mu [ Y_{mu+4}(x) v(x+mu) + Y_mu(x-mu)^dagger v(x-mu) ]

   (see include/kernels/dslash_coarse.cuh), with one dense block of Nspin x Ncolor complex values per
   site. Its blocks are read from the coarse GaugeFields Y and X through the QUDA accessor and assembled
   into a block CSR matrix on the host: one block row per site in lexicographic order (x fastest),
   neighbours that coincide (extent 1 or 2 in a direction) summed into one block. ILU(0) is computed in
   that order and in that pattern, in double precision:

     A = L U + R,   L unit lower, U upper, (L U)_ij = A_ij for every block (i, j) of A, no fill.

   With U = D Ut (D the diagonal blocks of U, Ut unit upper), z = (L U)^{-1} r is applied on the GPU in
   three steps: the level-scheduled lower solve L y = r, w = D^{-1} y, and the level-scheduled upper
   solve Ut z = w (a row is one level after the last row it depends on; each level is one launch). The
   factors are stored in complex single precision, or, as the links of a half-precision multigrid, in complex half
   precision (16-bit fixed point, one scale per block; ilu0::FactorPrecision); the fields are single or double.

   Even-odd coarse solves (DiracCoarsePC, QUDA_MATPC_SOLUTION): the factors are those of the full A, and the
   preconditioner of the Schur system on parity p is built from B_p, the parity-p block of (L U)^{-1} (see
   ilu0::Normalization). Several ranks: either every rank factors its own diagonal block of A (block Jacobi over the
   ranks), or every rank factors the whole A and the right-hand sides are gathered at every application
   (ilu0::Scope).
 */

namespace quda
{

  class DiracCoarse;
  class GaugeField;

  namespace ilu0
  {

    using cdouble = std::complex<double>;

    /**
       @brief Block-sparse matrix in block CSR form: block row i is lattice site i in lexicographic
       order, the columns of a row are sorted and unique, every block is bs x bs values stored row-major
       (row = output component s * Ncolor + c).
     */
    struct BlockCSR {
      int n = 0;                ///< block rows (sites)
      int bs = 0;               ///< block size, Nspin * Ncolor
      std::vector<int> ptr;     ///< n + 1 row offsets
      std::vector<int> col;     ///< block column of every block
      std::vector<cdouble> val; ///< ptr[n] * bs * bs values

      cdouble *block(int q) { return val.data() + static_cast<size_t>(q) * bs * bs; }
      const cdouble *block(int q) const { return val.data() + static_cast<size_t>(q) * bs * bs; }

      /** @return index of block (i, j), or -1 if (i, j) is not in the pattern */
      int find(int i, int j) const;
    };

    /** @return lexicographic index (x fastest) of the site with coordinates x */
    inline int lexIndex(const int x[4], const lat_dim_t &L)
    {
      return ((x[3] * L[2] + x[2]) * L[1] + x[1]) * L[0] + x[0];
    }

    /** @brief coordinates of the site with lexicographic index i */
    inline void lexCoords(int i, const lat_dim_t &L, int x[4])
    {
      for (int d = 0; d < 4; d++) {
        x[d] = i % L[d];
        i /= L[d];
      }
    }

    /**
       @brief Copy a host vector (sites in lexicographic order, then the Nspin * Ncolor components) into a
       host field (double precision, space-spin-color order) through the QUDA accessor
       @param[in] parity Parity of every site
       @param[in] field_parity -1 for a full field; 0 or 1 for a single-parity field, whose vector holds the
       sites of that parity in checkerboard order (site i at i / 2)
     */
    void hostPut(ColorSpinorField &f, const std::vector<cdouble> &v, const std::vector<int> &parity,
                 int field_parity = -1);

    /** @brief The inverse of hostPut */
    void hostGet(const ColorSpinorField &f, std::vector<cdouble> &v, const std::vector<int> &parity,
                 int field_parity = -1);

    /**
       @brief y = A x on the host; x and y hold n * bs values, site after site
     */
    void apply(const BlockCSR &A, const std::vector<cdouble> &x, std::vector<cdouble> &y);

    /**
       @brief Which matrix the factors are of, on several ranks. local: this rank's diagonal block A_rr of the
       operator (block Jacobi over the ranks); global: the operator of all ranks, on every GPU
     */
    enum class Scope { local, global };

    /** Right-hand sides per launch of the batched application */
    constexpr int max_batch = 8;

    /** Threads per (row, component) of the split application */
    constexpr int split = 8;

    /**
       The application kernels: one sweep per right-hand side, batched sweeps, batched split sweeps, and batched
       sweeps on the tensor cores (FP64 mma.sync m8n8k4 on the single-precision factors, one warp per row and 8
       components; sm_80 and later, emulated with warp shuffles before)
     */
    enum class Kernel { perrhs, batch, split, tc };

    /**
       The storage of the factors on the GPU (the factorization is in double on the host either way): complex single,
       or complex half as QUDA's half-precision coarse links (16-bit fixed point), block-float: every bs x bs block
       has its own scale, its largest |Re| or |Im| maps to 32767. Default: half when the coarse links are half
       (a half-precision multigrid), single otherwise; QUDA_COARSE_ILU0_FACTOR_PRECISION=single|half overrides it.
       Half factors are read by the tensor-core kernel (tc) only.
     */
    enum class FactorPrecision { single, half };

    /**
       The default kernel: tc where the build targets the tensor cores (CUDA, sm_80 or later; QUDA does not run on a GPU
       older than the build's), split otherwise
     */
#if defined(QUDA_TARGET_CUDA) && (__COMPUTE_CAPABILITY__ >= 800)
    constexpr Kernel default_kernel = Kernel::tc;
#else
    constexpr Kernel default_kernel = Kernel::split;
#endif

    /**
       @brief Assemble the operator that DiracCoarse::M applies to a single right-hand side
       @param[in] Y Coarse link field (QUDA_COARSE_GEOMETRY, 2 * nDim directions), any location and precision
       @param[in] X Coarse clover field (site-diagonal blocks, with the kappa factor and the diagonal included)
       @param[in] kappa The kappa of the coarse Dirac operator
       @param[in] scope local: this rank's block, sites in local lexicographic order; a hop past the edge of the local
       lattice wraps around where this rank holds the whole extent (comm_dim = 1) and is dropped (it couples to
       another rank) otherwise. global: the operator of all ranks, gathered to every rank (collective), sites in
       global lexicographic order
     */
    BlockCSR assemble(const GaugeField &Y, const GaugeField &X, double kappa, Scope scope = Scope::local);

    /**
       @brief The matrix from the links of P ranks (used by assemble, and by the tests with their own links)
       @param[in] raw For every rank, then every local site (local lexicographic order), 9 row-major blocks as stored:
       X(x), Y_{d+4}(x) for d = 0..3 (the forward hops of row x), Y_d(x) for d = 0..3 (their daggers are the backward
       hops of rows x + d)
       @param[in] coords The grid coordinates of every rank
       @param[in] L The local lattice
       @param[in] G The lattice of the matrix (sites in its lexicographic order); hops wrap around modulo G
       @param[in] drop Directions in which a hop past the edge of the local lattice is dropped
     */
    BlockCSR build(const std::vector<cdouble> &raw, const std::vector<std::array<int, 4>> &coords, const lat_dim_t &L,
                   const lat_dim_t &G, const std::array<bool, 4> &drop, int bs, double kappa);

    /** @return the global lexicographic index of local site i (local lattice L) of this rank */
    int globalIndex(int i, const lat_dim_t &L);

    /**
       @brief The result of the factorization
     */
    struct Factors {
      BlockCSR LU;               ///< in the pattern of A: L below the diagonal (unit diagonal implied), U on and above
      std::vector<int> diag;     ///< index of the diagonal block of every row
      std::vector<cdouble> dinv; ///< D^{-1}, the inverse diagonal blocks of U, n * bs * bs values (row-major)
      bool ok = false;           ///< false if some diagonal block is missing, singular or not finite
      std::string error;         ///< what went wrong, and at which site
      double min_pivot = 0.0;    ///< smallest |pivot| / max |entry| over the LU of the diagonal blocks
    };

    /**
       @brief Block ILU(0) of A in its own pattern and row order, in double precision
       @param[in] A The matrix
       @param[in] coords Optional: coordinates of the sites, used to name the site in error messages
     */
    Factors factorize(const BlockCSR &A, const std::vector<std::array<int, 4>> *coords = nullptr);

    /**
       @brief z = (L U)^{-1} b with the double-precision factors on the host (the reference of the GPU application)
     */
    void solveHost(const Factors &F, const std::vector<cdouble> &b, std::vector<cdouble> &z);

    /**
       @brief The factors and the schedule on the device, as the kernels of lib/coarse_ilu0.cu read them
     */
    struct Device {
      int n = 0;                                    ///< sites
      const int *parity = nullptr;                  ///< parity of every site
      const int *l_ptr = nullptr, *l_col = nullptr; ///< strictly lower blocks of L, block CSR
      const int *l_rows = nullptr;                  ///< rows of the lower solve, level after level
      const int *u_ptr = nullptr, *u_col = nullptr; ///< strictly upper blocks of Ut, block CSR
      const int *u_rows = nullptr;                  ///< rows of the upper solve, level after level
      const complex<float> *l_val = nullptr, *u_val = nullptr, *dinv = nullptr; ///< single factors
      bool half = false; ///< the factors are half: l_val_h, u_val_h, dinv_h and their block scales
      const complex<short> *l_val_h = nullptr, *u_val_h = nullptr, *dinv_h = nullptr;
      const float *l_scale = nullptr, *u_scale = nullptr, *dinv_scale = nullptr; ///< one per block
      complex<float> *y = nullptr, *w = nullptr;                             ///< workspace, n * bs values each
      const std::vector<int> *l_level_ptr = nullptr, *u_level_ptr = nullptr; ///< host: level offsets in l_rows, u_rows
      // global factors on several ranks (otherwise all nullptr)
      const complex<float> *recv = nullptr; ///< gathered right-hand sides: rank, right-hand side, site, component
      const int *src = nullptr;             ///< for every site: its position rank * n_send + slot in recv, or -1
      const int *dst = nullptr;             ///< for every site: its local index on this rank, or -1
      int n_send = 0;                       ///< sites per rank and right-hand side in recv
      int nrhs = 0;                         ///< right-hand sides in recv
      const int *pack_sites = nullptr,
                *pack_parity = nullptr; ///< the n_send local sites this rank sends, their parities
    };

    /**
       @brief out = Ut^{-1} D^{-1} L^{-1} in on the device, on QUDA's default stream
       @param[in] field_parity -1 for full fields; 0 or 1 for single-parity fields of that parity: the input
       is taken as zero on the other parity, and the output is the restriction of the result to its parity
       @param[in] rhs With d.recv: the right-hand side in the gathered buffer (the input field is not read), and
       the output holds the sites of this rank
     */
    void applyDevice(ColorSpinorField &out, const ColorSpinorField &in, const Device &d, int field_parity = -1,
                     int rhs = 0);

    /**
       @brief The same as applyDevice for a batch of up to max_batch (8) right-hand sides in one launch per level
       (the factors are read once per batch); d.y and d.w hold max_batch * n * bs values
       @param[in] rhs0 With d.recv: the first right-hand side of the batch in the gathered buffer
       @param[in] kernel batch (one thread per component), split (every block product split over ilu0::split
       threads) or tc (tensor cores); not perrhs
     */
    void applyDeviceBatch(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const Device &d,
                          int field_parity, int rhs0 = 0, Kernel kernel = Kernel::split);

    /**
       @brief send[(j * d.n_send + k) * bs + a] = in[j](site d.pack_sites[k]), component a, for the d.n_send sites
       this rank sends and every right-hand side j, in one launch per max_batch right-hand sides
     */
    void packDevice(complex<float> *send, cvector_ref<const ColorSpinorField> &in, const Device &d, int field_parity);

    /**
       @brief The even-odd system that GCR solves on parity p, with S = A_pp - A_pq A_qq^{-1} A_qp:
       left = X_p^{-1} S (QUDA's symmetric DiracCoarsePC), none = S (asymmetric), right = S X_p^{-1}.
       The preconditioner built from B_p = [(L U)^{-1}]_pp, the parity-p block of the ILU(0) inverse of the full A,
       is B_p X_p, B_p and X_p B_p respectively.
     */
    enum class Normalization { left, none, right };

  } // namespace ilu0

  /**
     @brief Block ILU(0) preconditioner of a coarse operator, to be wrapped by GCR through its typed
     preconditioner constructor. The factors are those of the full coarse operator A (both parities),
     computed at construction (host, double precision), uploaded once and reused by every application; a
     new instance has to be made when the coarse operator changes (MG::createCoarseSolver does).

     Full solve (GCR on DiracCoarse, QUDA_MAT_SOLUTION): z = (L U)^{-1} r.
     Even-odd solve (GCR on DiracCoarsePC, QUDA_MATPC_SOLUTION, parity p): z = B_p X_p r for the symmetric
     operator X_p^{-1} S and z = B_p r for the asymmetric S, with B_p = [(L U)^{-1}]_pp (see ilu0::Normalization).
   */
  class CoarseILU0 : public Solver
  {
    const DiracCoarse &full; ///< the full coarse operator: its Y and X are factorized, its X multiplies
    const int nSpin;
    const int nColor;
    const int bs;
    const ilu0::Scope scope;
    int n = 0;            ///< sites of the factors: nl (local scope) or the global volume
    int nl = 0;           ///< sites of this rank
    lat_dim_t dims = {};  ///< local lattice
    lat_dim_t mdims = {}; ///< lattice of the factors: dims (local scope) or the global lattice
    int pc_parity = -1;   ///< -1: full solve; 0 or 1: even-odd solve on that parity
    ilu0::Normalization norm = ilu0::Normalization::none;

    // host copies, kept only when requested (for the checks)
    ilu0::BlockCSR A;
    ilu0::Factors F;
    std::vector<int> parity_h; ///< parity of every site of the factors (their lexicographic order)
    std::vector<int> lparity;  ///< parity of every local site
    std::vector<int> g_of_l;   ///< index in the factors of every local site (the identity in the local scope)
    std::vector<int> g_all;    ///< global scope: g_of_l of every rank, rank after rank

    // device factors and schedule
    device_vector<int> parity; ///< parity of every site (lexicographic order)
    device_vector<int> l_ptr, l_col, l_rows;
    device_vector<int> u_ptr, u_col, u_rows;
    device_vector<complex<float>> l_val;     ///< strictly lower blocks of L, column-major
    device_vector<complex<float>> u_val;     ///< strictly upper blocks of Ut = D^{-1} U, column-major
    device_vector<complex<float>> dinv;      ///< D^{-1}, column-major
    ilu0::FactorPrecision factor_prec = ilu0::FactorPrecision::single;
    device_vector<complex<short>> l_val_h, u_val_h, dinv_h; ///< half factors (instead of l_val, u_val, dinv)
    device_vector<float> l_scale, u_scale, dinv_scale;      ///< half factors: the scale of every block
    mutable device_vector<complex<float>> y; ///< workspace: y = L^{-1} r, then z
    mutable device_vector<complex<float>> w; ///< workspace: w = D^{-1} y
    std::vector<int> l_level_ptr, u_level_ptr;
    int l_width = 0, u_width = 0;

    // global scope: the gather of the right-hand sides (a host allgather per call)
    int n_send = 0; ///< sites this rank sends per right-hand side (those of the field subset)
    device_vector<int> pack_sites, pack_parity, src, dst;
    mutable device_vector<complex<float>> send_d, recv_d;
    mutable void *send_h = nullptr, *recv_h = nullptr; ///< pinned host buffers
    mutable size_t send_h_bytes = 0, recv_h_bytes = 0;

    // statistics; the device timing (events around every application, read at the next one) is opt-in
    // with QUDA_COARSE_ILU0_TIMING=1, so that the default path adds no synchronization
    long n_apply = 0;
    long n_call = 0;
    std::map<int, long> rhs_per_call; ///< number of calls by number of right-hand sides
    const bool timing;
    std::string trace_role = "ilu0"; ///< mg_trace role of the applications
    ilu0::Kernel kernel; ///< the application kernels (QUDA_COARSE_ILU0_KERNEL=perrhs|batch|split|tc, default tc on sm_80+)
    mutable double t_apply = 0.0;
    mutable double t_pack = 0.0, t_comm = 0.0, t_h2d = 0.0; ///< global scope, timing only: host time of the gather
    double t_factor = 0.0;
    double t_setup = 0.0;
    double min_pivot = 0.0;
    size_t factor_bytes = 0;
    qudaEvent_t start_event, stop_event;
    mutable bool pending = false;

    ilu0::Device device() const;
    void collect() const;

    /** out[j] = (L U)^{-1} in[j] (restricted to the field subset of parity p, or full for p < 0) for a batch */
    void solve(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int p) const;

    /** A vector of this rank (full: nl sites; parity p: nl / 2, site l at l / 2) in the order of the factors (all ranks) */
    std::vector<ilu0::cdouble> gatherVector(const std::vector<ilu0::cdouble> &v, int p) const;
    /** The inverse: the sites of this rank of a vector of the factors */
    std::vector<ilu0::cdouble> localPart(const std::vector<ilu0::cdouble> &v, int p) const;
    /** Whether the host matrix is the whole operator: one rank, or the global scope */
    bool hostGlobal() const { return scope == ilu0::Scope::global || comm_size() == 1; }

  public:
    /**
       @param[in] mat The coarse operator that GCR applies: a DiracM of a DiracCoarse (full solve) or of a
       DiracCoarsePC (even-odd solve; parity and normalization from its matpc type)
       @param[in] full The full coarse operator with the same Y and X (MG's diracCoarseResidual)
       @param[in] meta A full field of the coarse grid (location, precision)
       @param[in] param The parameters of the wrapping GCR (verbosity)
       @param[in] keep_host Keep the assembled matrix and the double-precision factors on the host
       @param[in] scope On several ranks: the block of this rank (block Jacobi over the ranks), or the operator of all
       ranks on every GPU, with the right-hand sides gathered at every application (see ilu0::Scope)
     */
    CoarseILU0(const DiracMatrix &mat, const DiracCoarse &full, const ColorSpinorField &meta, SolverParam &param,
               bool keep_host = false, ilu0::Scope scope = ilu0::Scope::local);

    ~CoarseILU0();

    /**
       @brief out[i] = P in[i] for every right-hand side, P the preconditioner of the solve (see the class)
     */
    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @brief The even-odd preconditioner for any normalization: out = B_p X_p in (left), B_p in (none) or
       X_p B_p in (right), with single-parity fields of parity p (the parity of this solve in the global scope);
       for p < 0, the full (L U)^{-1}
     */
    void applyPC(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int p,
                 ilu0::Normalization nrm) const;

    bool hermitian() const override { return false; }

    QudaInverterType getInverterType() const final { return QUDA_INVALID_INVERTER; }

    int pcParity() const { return pc_parity; }
    ilu0::Normalization normalization() const { return norm; }
    ilu0::Scope matrixScope() const { return scope; }
    /** The application kernels: one sweep per right-hand side, batched sweeps, batched split sweeps, tensor cores */
    void setKernel(ilu0::Kernel k) { kernel = k; }
    /** The mg_trace role of the applications (default "ilu0"), e.g. c1_ilu0, s1_ilu0 */
    void setTraceRole(const std::string &role) { trace_role = role; }
    ilu0::Kernel applyKernel() const { return kernel; }
    /** The storage of the factors on the GPU */
    ilu0::FactorPrecision factorPrecision() const { return factor_prec; }
    /** @return sites of the factors */
    int sites() const { return n; }

    /**
       @brief Compare the assembled matrix with the native coarse operator: max over the test vectors of
       |A v - M v| / |M v|, with M v from DiracCoarse::M on the device (its halo exchange included) and A v in
       double on the host. Test vectors: n_random seeded complex random vectors and unit vectors on the sites at the
       corners of the lattice (which see every wraparound). Local scope on several ranks: rank after rank, the
       vectors live on that rank only (zero elsewhere), and that rank compares the rows of its sites with its block
       A_rr: the diagonal block of the global operator. Requires keep_host. Collective.
     */
    double verifyOperator(const ColorSpinorField &meta, int n_random = 4, unsigned long seed = 1234) const;

    /**
       @brief Even-odd solve only: compare the operator that GCR applies (DiracCoarsePC::M) with the Schur
       complement built on the host from the assembled A (left: X_p^{-1} S, none: S), for n_random seeded
       random single-parity vectors. Requires keep_host. @return max relative error
     */
    double verifySchur(const ColorSpinorField &meta, int n_random = 4, unsigned long seed = 2345) const;

    /**
       @brief Even-odd solve only: max over n_random seeded random single-parity r of |r - K P r| / |r|, with K
       the operator that GCR applies and P = B_p X_p, B_p and X_p B_p (indexed by ilu0::Normalization). On the
       device; does not need keep_host. With an exact LU, the P of the solve's normalization gives 0.
     */
    std::array<double, 3> verifyOrder(const ColorSpinorField &meta, int n_random = 3, unsigned long seed = 3456) const;

    /**
       @brief Compare the device application with the same factors applied in double on the host, for
       n_random seeded random right-hand sides (single-parity ones for an even-odd solve, with the
       normalization of the solve). Requires keep_host.
       @return {max |z_gpu - z_host| / |z_host|, max |b - L U z_gpu| / |b|}; the second is for full solves only (0 otherwise)
     */
    std::array<double, 2> verifyApply(const ColorSpinorField &meta, int n_random = 3, unsigned long seed = 4321) const;

    /**
       @brief A tight solve of the full coarse system through a solver wrapping this preconditioner (MG's
       coarsest solver: PreconditionedSolver, so prepare / GCR + ILU / reconstruct for an even-odd solve), with
       tolerance tol and at most maxiter iterations (param is the solver's parameter set; tol, maxiter and iter
       are restored), for a seeded random full right-hand side. Requires keep_host. The call counters are
       restored too, so that they count the solver's own calls only.
       @return {|b - A x| / |b| in double on the host with the assembled A, GCR iterations}
     */
    std::array<double, 2> verifySolve(Solver &solver, SolverParam &param, const ColorSpinorField &meta, double tol,
                                      int maxiter = 1000, unsigned long seed = 5678);

    const ilu0::BlockCSR &assembled() const { return A; }
    const ilu0::Factors &factors() const { return F; }
    const lat_dim_t &latticeDims() const { return dims; }
    const std::vector<int> &siteParity() const { return parity_h; }

    long applies() const { return n_apply; }
    long calls() const { return n_call; }
    /** @return number of calls by number of right-hand sides in the call */
    const std::map<int, long> &rhsPerCall() const { return rhs_per_call; }

    /** @return seconds of device time spent in the applications so far (QUDA_COARSE_ILU0_TIMING=1 only, else 0) */
    double applyTime() const
    {
      collect();
      return t_apply;
    }

    /** @brief Print the setup and apply statistics */
    void printStats() const;

    /**
       @brief Write the assembled matrix, nvec seeded random vectors b, (L U)^{-1} b with the FP64 host factors and with
       the GPU kernels, for a replay of the same matrix with another ILU(0) implementation (one rank, keep_host).
       Binary, little endian: "ILU0DUMP", int32 n, bs, nnzb, nvec, dims[4]; int32 ptr[n + 1], col[nnzb]; complex<double>
       val[nnzb][bs][bs] (row-major blocks); then complex<double> b, z_host, z_gpu, each [nvec][n][bs]. Sites in
       lexicographic order (x fastest), which is also the elimination order. Set QUDA_COARSE_ILU0_DUMP=<prefix> to
       write <prefix>_n<n>_bs<bs>.bin at setup.
     */
    void dumpReplay(const ColorSpinorField &meta, const std::string &path, int nvec = 8) const;
  };

} // namespace quda
