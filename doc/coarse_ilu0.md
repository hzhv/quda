# Block ILU(0) preconditioning for QUDA's coarse multigrid levels

This branch adds an optional block ILU(0) preconditioner for the coarse levels of QUDA's Wilson-clover multigrid. It is off by default; with every new option off, QUDA's solves are bitwise unchanged.

Stock QUDA has no ILU; this branch implements one inside QUDA, on QUDA's own fields and kernel framework. It does not call SuperLU_DIST or LUPANAR and needs no dependency beyond Eigen, which QUDA already uses.
- The factorization runs in double precision on the host (Eigen).
- The triangular solves are QUDA CUDA kernels, level scheduled: a row is processed one level after the last row it depends on.

## Against SuperLU_DIST and Lupanar: the pzdrive3d_qcd matrix

`coarse_ilu0_test --ilu-bench-pzdrive N` builds the matrix of SuperLU_DIST's `pzdrive3d_qcd` example and times N applications of both triangular solves (full operator, `tc` kernel) with 1, 8, 16 and 32 right-hand sides, in both scopes on several ranks:

- 8×8×8×16 sites, 64×64 real blocks (Nvec 32): n = 524,288, 301,989,888 nonzeros, the size of the level-1 operator of a 32³×64 lattice with 4⁴ blocking;
- the diagonal block has 1 on its diagonal and 1e-5 off it, the 8 periodic neighbour blocks 1e-5 and 1e-10;
- in this test, X and Y carry those blocks and κ = −1.

**Same matrix.** The matrix this test assembles was written out with `QUDA_COARSE_ILU0_DUMP` (one rank) and checked entry by entry against the generator of `pzdrive3d_qcd` (`tests/coarse_ilu0_check_pzdrive.py`): the same pattern (every row its diagonal block and its 8 periodic neighbours, lexicographic order), the same values up to the single-precision storage of the links (at most 2.5e-8 relative), no imaginary parts. The dependency levels are those of SuperLU_DIST's solve on this matrix: 37 per triangle.

**Results** (A100 80 GB, CUDA 12.9, one node; ms per call; QUDA: 20 calls, one allocation; SuperLU_DIST, after its nine solve commits, and Lupanar: the numbers of their comparison page):

| right-hand sides | QUDA 1 GPU, single / half factors | SuperLU_DIST 1 GPU | Lupanar 1 GPU | QUDA 4 GPUs, global, GPU-direct gather, single / half | SuperLU_DIST 4 GPUs (4×1×1) | Lupanar 4 GPUs (1×1×2×2) |
|---|---|---|---|---|---|---|
| 1 | 2.90 / 2.43 | 6.37 | 13.26 | 3.01 / 2.54 | 5.88 | 20.52 |
| 8 | 3.39 / 2.68 | 7.86 | 14.02 | 3.64 / 2.96 | 7.38 | 21.48 |
| 16 | 6.78 / 5.36 | 13.83 | 24.38 | 7.16 / 5.85 | 12.09 | 38.91 |
| 32 | 13.54 / 10.72 | 25.13 | 44.52 | 14.27 / 11.63 | 21.03 | 70.78 |

Charts: https://claude.ai/artifact/Q9d8cNK1nnH1REgswkCiAr

- **Redundant, not distributed.** On 4 GPUs, QUDA's global scope gathers the right-hand sides and then every GPU solves the whole system with its own copy of the factors (2.3 GB in FP32). SuperLU_DIST and Lupanar distribute the factors and the solve over the GPUs. On one node the redundant solve wins because the matrix fits on each GPU and no level waits for another GPU; it does not scale in memory.
- **What differs.** SuperLU_DIST and Lupanar take the matrix itself as the L and U factors (`-solveonly=1`); QUDA computes its ILU(0) and solves with those factors. The pattern and the levels are the same, so the solve costs compare; the solutions do not. SuperLU_DIST works in FP64 throughout; QUDA stores the factors in FP32 or half and sums in FP64. SuperLU_DIST's time is the whole `pzgssvx3d` call, including the redistribution of B and the permutations.
- **The gather.** With the default host gather, 4 GPUs take 10.3 ms at 8 right-hand sides. With `QUDA_COARSE_ILU0_GDR=1` (this run: cray-mpich 9.1.0 with the GTL of 9.0.1, whose CUDA runtime matches CUDA 12.9), 3.6 ms. Both gathers give bitwise-identical results; the unit tests pass with both.
- **In a multigrid solve (chroma, 1 node)** the device gather saves about 0.25 ms per application of the global coarsest ILU (512 sites). But `MPICH_GPU_SUPPORT_ENABLED=1`, which the device gather needs, slowed the rest of QUDA by about 6% on that node, which cancels the gain.

To reproduce, on one node:
```bash
coarse_ilu0_test --ilu-bench-pzdrive 20                                    # 1 GPU
srun -n 4 coarse_ilu0_test --ilu-bench-pzdrive 20 --gridsize 1 1 2 2      # 4 GPUs, host gather
QUDA_COARSE_ILU0_GDR=1 MPICH_GPU_SUPPORT_ENABLED=1 srun -n 4 ...           # 4 GPUs, device gather (GTL linked)
QUDA_COARSE_ILU0_FACTOR_PRECISION=half ...                                  # half factors
QUDA_COARSE_ILU0_DUMP=pz coarse_ilu0_test --ilu-bench-pzdrive 1 && python3 tests/coarse_ilu0_check_pzdrive.py pz_n8192_bs64.bin
```

## What it does

| use | option | what happens |
|---|---|---|
| coarsest-level solver | `--mg-coarse-solver-ilu0 L true` (`QudaMultigridParam::coarse_solver_ilu0[L]`) | the coarsest GCR (level L) is preconditioned by the block ILU(0) of the coarse operator |
| ... global on several ranks | `--mg-coarse-solver-ilu0-global L true` (`coarse_solver_ilu0_global[L]`) | every GPU holds the factors of the whole coarsest operator; the right-hand sides are gathered at every application. Default: each rank factors its own diagonal block (block Jacobi over the ranks) |
| smoother of a coarse level | `--mg-smoother-ilu0 L true` (`smoother_ilu0[L]`) | the smoother of level L becomes GCR (`nu_pre` / `nu_post` iterations) preconditioned by the rank-local block ILU(0) of that level's operator |
| near-null setup of a coarse level | `--mg-setup-ilu0 L true` (`setup_ilu0[L]`) | the null-space solver of level L becomes GCR(8) with the same preconditioner |

Details:
- The coarse operator is QUDA's `DiracCoarse` stencil, `(A v)(x) = X(x) v(x) − κ Σ_μ [Y_{μ+4}(x) v(x+μ) + Y_μ(x−μ)† v(x−μ)]`, with dense blocks of 2·Nvec × 2·Nvec per site.
- It is read directly from QUDA's coarse fields `Y` and `X`, and factored in its own sparsity pattern, in lexicographic site order, with no fill.
- **Full and even-odd coarse solves.** For an even-odd coarse solve (`--mg-coarse-solve-type L direct-pc`, i.e. `DiracCoarsePC`) the factors are those of the full operator. The preconditioner of the Schur system on parity p is built from B_p, the parity-p block of (LU)⁻¹:
  - `B_p X_p` for QUDA's symmetric operator X_p⁻¹S (matpc even-even / odd-odd);
  - `B_p` for the asymmetric S.
- **Several right-hand sides at once.** The right-hand sides of a multi-RHS solve (for example 8, as with MGProton's `<max_rhs>8</max_rhs>`) are solved together, not one after the other:
  - one call of the preconditioner takes all of them;
  - every level of the triangular solves is one launch for up to 8 right-hand sides, so the factors are read once per 8;
  - in the global scope, the gather is done once per call for all of them: one pack launch per 8 right-hand sides, then one allgather (through the host by default, see below).
- **Factor precision.** The factorization is FP64 on the host. On the GPU the factors are stored in complex single precision, or, with half-precision coarse links (a half-precision multigrid), in complex half precision: 16-bit fixed point as QUDA's half-precision links, with one scale per block, since the blocks of L, U and D⁻¹ span many orders of magnitude. `QUDA_COARSE_ILU0_FACTOR_PRECISION=single|half` overrides the default. Half factors are read by the `tc` kernel only. Half-precision coarse fields are converted to single around each application.
- **Gather of the global scope.** By default: device-to-host copy, host allgather, upload. With `QUDA_COARSE_ILU0_GDR=1` the allgather moves the device buffers directly; this needs a GPU-aware MPI (cray-mpich: linked with its GTL library, `MPICH_GPU_SUPPORT_ENABLED=1`). Unset, it follows `QUDA_ENABLE_GDR`. `QUDA_ENABLE_GDR=1` also moves QUDA's own halo exchange to GPU-aware MPI, which is why the ILU has its own switch.
- **Kernels** (`QUDA_COARSE_ILU0_KERNEL`), all on the same factors:
  - `tc` (default when QUDA is built for sm_80 or later): the block products on the tensor cores, FP64 `mma.sync.m8n8k4` as in LUPANAR, one warp per row and 8 components; FP32 (or half) factors, FP32 vectors, FP64 sums;
  - `split` (default for older builds): every block product split over 8 threads per component, with a warp reduction; FP32 arithmetic;
  - `batch` and `perrhs`: one thread per component, batched or one right-hand side per launch, kept for comparison.
- **Lifetime.** The factors are rebuilt whenever the multigrid rebuilds the coarse operators (setup, `updateMultigridQuda`).
- **Checks.** `--verify true` (`run_verify`) adds checks at setup:
  - the assembled matrix against `DiracCoarse::M`, rank by rank for the local scope;
  - `DiracCoarsePC::M` against the host Schur complement;
  - the three possible preconditioner orders;
  - the GPU application against the host factors;
  - a tight coarse solve, with its true residual after reconstruction.
- **Timing.** `QUDA_COARSE_ILU0_TIMING=1` times every application with events. This synchronizes, so it is off by default.

The log confirms what ran:
```
MG level 1 (GPU): Coarsest solver on level 2: inverter 2 (GCR), operator DiracCoarsePC (Schur complement, QUDA_MATPC_SOLUTION), ..., coarse ILU(0) on (global: the operator of all ranks on every GPU), 16 ranks
MG level 2 (GPU): coarse ILU(0): 512 sites (4 x 4 x 4 x 8), blocks 64 x 64, 4608 blocks (2048 lower, 2048 upper), lexicographic order, no fill
MG level 2 (GPU): coarse ILU(0): even-odd solve on the even sites (DiracCoarsePC, matpc 0): normalization left, X_p^-1 S: preconditioner B_p X_p, ...
MG level 1 (GPU): coarse ILU(0): 5416 applications on the GPU in 677 calls (calls x right-hand sides: 677 x 8); ... scope global
```

## Build

The patch is against QUDA develop `7b0449d2c`. It was tested with CUDA 12.9, GCC 12.3, cray-mpich 9.1.0, on A100 (sm_80). A minimal Wilson-clover multigrid build:

```bash
cmake ../quda -DCMAKE_BUILD_TYPE=RELEASE -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_80 \
  -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_WILSON=ON -DQUDA_DIRAC_CLOVER=ON -DQUDA_MULTIGRID=ON \
  -DQUDA_MULTIGRID_NVEC_LIST=24,32 -DQUDA_MPI=ON
make -j invert_test coarse_ilu0_test
```

- `QUDA_MULTIGRID_NVEC_LIST` must contain 24 and/or 32, the coarse block sizes the ILU supports. The default, 6,24,32, also works.
- `QUDA_MPI=ON` is optional; it is needed for several GPUs. Both configurations were tested.

The ILU is instantiated for Nvec 24 and 32, that is coarse blocks of 48 and 64; other Nvec values stop with a clear error.

## Run

**Unit test.** It uses synthetic coarse operators. The exit code is the number of failed checks.

```bash
tests/coarse_ilu0_test                                       # 1 GPU: about 540 checks
mpirun -n 4  tests/coarse_ilu0_test --gridsize 1 1 2 2       # several ranks: local and global scope (about 110 checks)
mpirun -n 16 tests/coarse_ilu0_test --gridsize 2 2 2 2
```

It checks:
- the assembled matrix against `DiracCoarse::M`;
- the factors against an independent dense point-ILU reference;
- the even-odd Schur system and all three preconditioner orders;
- an exact-LU problem, where the right order makes GCR converge in one iteration;
- eight-RHS solves through prepare / GCR / reconstruct with the FP64 true residual;
- batches against single calls, bitwise, including a zero input and repeated batches;
- on several ranks, each rank's block against the global operator, and the gathered matrix against a reference built independently;
- bad diagonal blocks.

`--ilu-bench N` only times the application kernels on a 4³×8, Nvec-32 coarsest operator.

**Two-level MG, random gauge field, full coarsest operator:**

```bash
A="--dim 16 16 16 16 --dslash-type clover --compute-clover true --clover-csw 1.0 --mass -1.0 \
   --prec double --prec-sloppy single --prec-precondition single --prec-null single \
   --inv-type gcr --inv-multigrid true --ngcrkrylov 16 --niter 400 --tol 1e-10 \
   --solve-type direct --solution-type mat --nsrc 4 --verify true \
   --mg-levels 2 --mg-block-size 0 4 4 4 4 --mg-nvec 0 24 \
   --mg-coarse-solve-type 0 direct --mg-smoother-solve-type 0 direct-pc \
   --mg-coarse-solve-type 1 direct --mg-smoother-solve-type 1 direct-pc \
   --mg-coarse-solver 1 gcr --mg-coarse-solver-tol 1 0.25 --mg-coarse-solver-maxiter 1 200"
tests/invert_test $A                                  # ILU off
tests/invert_test $A --mg-coarse-solver-ilu0 1 true   # ILU on
```

**Three-level even-odd MG, ILU on the coarsest level** (several GPUs):

```bash
... --mg-levels 3 --mg-block-size 0 4 4 4 4 --mg-block-size 1 2 2 2 2 --mg-nvec 0 24 --mg-nvec 1 32 \
    --mg-coarse-solve-type 2 direct-pc --mg-smoother-solve-type 2 direct-pc \
    --mg-coarse-solver 2 gcr --mg-coarse-solver-tol 2 0.25 --mg-coarse-solver-maxiter 2 100 \
    --mg-coarse-solver-ilu0 2 true [--mg-coarse-solver-ilu0-global 2 true]
```

## Role labels and timing of the multigrid solvers

Every solver of a multigrid solve prints its lines with a role label, named as in MGProton:
- `l0`: the outer solver;
- `s<l>`: the smoother of level l;
- `c<l>`: the solve of level l+1, made from level l;
- `nv<l>`: the near-null vector solves of level l.

For example: `c1 MG level 2 (GPU): GCR: 5 iterations, ...`. The labels cost nothing.

**`QUDA_MG_TIMING=1`.** Every call of a role records two events on the default stream, without synchronizing. After
the setup and after every outer solve, QUDA prints one line per role:

```
l0 QUDA MG timing (solve) #calls: 1 #its.: 8 time: 0.4280 s
c1 QUDA MG timing (solve) #calls: 21 #its.: 61 time: 0.1024 s
c1_ilu0 QUDA MG timing (solve) #calls: 61 #its.: 0 time: 0.0675 s
```

- **Inclusive times.** The time of `c0` contains those of `s1` and `c1`.
- **ILU(0) applications** are roles of their own: `c<l>_ilu0` (coarsest solver) and `s<l>_ilu0` (level-l smoother;
  at setup also the `nv<l>` solves). Host work inside a call is included. For example, the gather of the global
  scope: the stop event is recorded after it returns.
- **Cost and checks.** About 2% (16 A100). With the labels stripped, residual histories are bitwise unchanged. The
  `l0` time agrees with the host-timed solve within 3%.

**`QUDA_MG_KERNEL_PROFILE=1`.** After the setup and after every outer solve, QUDA saves its kernel profile (calls ×
tuned time per kernel) of that phase alone, then resets the counts.
- **Files.** `$QUDA_RESOURCE_PATH/<QUDA_PROFILE_OUTPUT_BASE>_<n>.tsv`, with n = 0 for the setup and 1, 2, ... for the
  solves.
- **Separate paths.** Give every run its own `QUDA_RESOURCE_PATH`, or the runs overwrite each other's files.
- **Check.** On 1 A100, the per-solve kernel totals agree with Nsight Systems within 3%.

## Reproducing the results

**Two-level MG** (the invert_test command above, 1 A100). The same seeds and the same MG setup in both runs; the iteration counts are reproducible.

| mass | coarse GCR its per RHS, ILU off → on | outer GCR its per RHS, ILU off → on |
|---|---|---|
| −0.5 | 34 → 11 | 9 → 9 |
| −0.9 | ~1950 → ~66 | 19 → 17 |
| −1.0 | ~7900 → ~104 (off: most coarse solves hit the 200 cap) | ~40 → 19 |

With the option off and `QUDA_ENABLE_TUNING=0`, the residual history is bitwise that of stock QUDA.

**A 32³×64 Wilson-clover configuration** (1 stout step of ρ 0.125, csw 1.20536588031793, m −0.235). The problem was solved with a 3-level even-odd hierarchy (32³×64 → 8³×16 → 4³×8, Nvec 24 / 32) on 16 A100s (4 nodes, grid 2 2 2 2), with the gauge field and right-hand sides exported by chroma.

The 80 right-hand sides were solved in 10 batches of 8 with one setup. The runs used a driver that reads chroma's export (links, right-hand sides, probe vectors to check the operator) and is not part of this branch.

The comparison of the coarsest solver with and without the ILU kept everything else fixed, using one process and one multigrid setup:
- the coarse ILU was switched off / on / off between phases with `updateMultigridQuda`;
- `setup_maxiter_refresh` was 0, so the near-null vectors are kept;
- the hierarchy, the null-space basis and the right-hand sides are therefore identical in all phases.

Results on 16 A100s (4 nodes, grid 2 2 2 2): wall time of the whole solve, in seconds per batch of 8 RHS (divide by 8 for seconds per RHS). QUDA tol 1e-7, true residuals ≤ 7.5e-8, batches 2–10, each kernel run twice in one allocation, SD 0.010–0.023 s.

| configuration | `split` kernel | `tc` kernel (default) | tc vs split | coarsest GCR its per batch |
|---|---|---|---|---|
| coarsest ILU off | 0.513 (0.064 / RHS) | 0.510 (0.064 / RHS) | — (no ILU call) | 124.8 |
| global coarsest ILU, same setup | 0.599 (+16.5% vs off) | 0.553 (+8.4% vs off) | −7.7% | 67.7 |
| block-Jacobi coarsest ILU, same setup | 0.531 (+3.7% vs off) | 0.518 (+1.4% vs off) | −2.4% | 106.8 |

The "off" row runs no ILU, so the kernel makes no difference there. The "vs off" percentages are against the off phases of the same run.

The same A/Bs on 4 GPUs (1 node, grid 1 1 2 2) and 8 GPUs (2 nodes, grid 1 2 2 2), seconds per batch of 8 RHS. The 16-GPU numbers are from the table above, and the MGProton-scope row is the configuration with the global L2 ILU and the ILU-preconditioned L1 smoother and setup.

| configuration | 4 GPUs `split` | 4 GPUs `tc` | 8 GPUs `split` | 8 GPUs `tc` | 16 GPUs `split` | 16 GPUs `tc` |
|---|---|---|---|---|---|---|
| coarsest ILU off | 0.699 | 0.698 | 0.568 | 0.568 | 0.513 | 0.510 |
| global coarsest ILU | 0.767 (+9.7%) | 0.730 (+4.6%) | 0.629 (+10.8%) | 0.593 (+4.4%) | 0.599 (+16.5%) | 0.553 (+8.4%) |
| block-Jacobi coarsest ILU | 0.733 (+4.9%) | 0.710 (+1.9%) | 0.588 (+3.5%) | 0.570 (+0.6%) | 0.531 (+3.7%) | 0.518 (+1.4%) |
| MGProton scope | 0.798 | 0.732 | 0.652 | 0.591 | 0.589 | 0.536 |

- On no GPU count does the ILU make the solve faster.
- The share of the global ILU grows with the GPU count. The solve without ILU scales poorly (1.37× from 4 to 16 GPUs), while every application of the global ILU still sweeps all 512 sites and gathers the right-hand sides.
- `tc` is faster than `split` on every GPU count: by 5–8% for the whole solve with the global ILU, and by 8–9% in the MGProton scope. The two kernels give the same true residuals to the printed digits; the iteration counts are those of the `split` kernel.

On this problem the global ILU halves the coarsest iterations, but the solve gets slower. The coarsest lattice has 4³×8 = 512 sites, that is 32 sites per GPU on 16 GPUs, and 16 per GPU on the parity of the even-odd coarsest solve. A coarsest matvec is then very cheap. An ILU application costs more than the matvecs it saves: it has 34 sequential levels over all 512 sites, plus a gather for the global scope.

The tensor-core kernel halves what the global ILU adds to the solve. That is the time with the ILU minus the time without it, in the same run: 0.085 s per batch with `split`, 0.043 s with `tc`.

The block-Jacobi ILU is cheap but weak:
- each GPU factors only its own 2⁴ block of 32 sites, with no gather;
- it drops every coupling between GPUs, about half of the couplings at 2 sites per direction per GPU;
- so it removes few iterations (124.8 → 106.8).

**Application kernels** (`coarse_ilu0_test --ilu-bench`: the 4³×8 coarsest operator of this problem, Nvec 32, even-odd, all kernels on the same factors). Times are in milliseconds per call. One call is one application of the preconditioner, z = (LU)⁻¹ r, on 1 or on 8 right-hand sides at once: the lower, diagonal and upper sweeps, plus the gather for the global scope.

| case | `perrhs` | `batch` | `split` | `tc` |
|---|---|---|---|---|
| 1 GPU, 1 RHS per call | 2.64 | 7.61 | 1.05 | 0.82 |
| 1 GPU, 8 RHS per call | 21.1 | 10.4 | 1.42 | 0.88 |
| 16 GPUs, global, 8 RHS per call (with the gather) | 21.6 | 10.7 | 1.63 | 1.07 |
| 16 GPUs, block Jacobi, 8 RHS per call | 2.04 | 1.50 | 0.233 | 0.143 |

`batch` reproduces `perrhs` bitwise; `split` and `tc` differ from it by at most 1.8e-6 relative (other summation order; FP64 sums for `tc`). Against the FP64 host factors, the `tc` application is closer than the `split` one (about 5.5e-8 vs 8.5e-8 relative in the unit test), because only the storage of the factors is FP32.

The ILU pays off when the coarsest solve is hard and the coarsest lattice per GPU is not tiny. In the two-level case above, at m −1.0, it cut the coarse iterations about 75×.

**Same matrix through LUPANAR.** To check the factorization against an independent ILU(0), the L2 operator of this problem (512 sites, 64×64 blocks) was written out with `QUDA_COARSE_ILU0_DUMP=<prefix>` and given to LUPANAR's block ILU(0) in the same elimination order. Over 8 random vectors:

| comparison | max relative difference |
|---|---|
| LUPANAR (FP64, SIMT and tensor-core kernels) vs this branch's FP64 host factors | 1.7e-15 |
| this branch's FP32 GPU application vs LUPANAR | 6.1e-7 |

Both also have the same level structure: 17 + 17 levels, widest 62 rows.


## Limitations and known issues

- **Backends and sizes.**
  - CUDA only; HIP and SYCL were not built or tested.
  - Coarse blocks of 48 and 64 only (Nvec 24, 32).
  - Coarse fields in double, single or half precision (half fields are converted to single around each application).
- **Arithmetic and ordering.** Lexicographic site order only. The factorization is FP64; the factors are stored in FP32, or half for half-precision links (`tc` only); the sweeps sum in FP32 (`split`, `batch`, `perrhs`) or FP64 (`tc`).
- **Tensor-core kernel.** CUDA only, warps of 32 threads. It uses FP64 `mma.sync`, which needs sm_80 or later. Builds for older GPUs default to `split`; there `tc` falls back to a warp-shuffle emulation, which was neither compiled nor run.
- **Where it applies.**
  - Not on the fine level.
  - Not combined with coarsest-level deflation or with a Schwarz smoother on the same level.
  - GCR is required as the coarsest solver.
- **Global scope.**
  - Every GPU stores the factors of the whole coarsest operator: 144 MB for 512 sites with 64×64 blocks, growing linearly with the global coarse volume.
  - Every application gathers the right-hand sides of all ranks: through the host by default, or directly between the GPUs with `QUDA_COARSE_ILU0_GDR=1` and a GPU-aware MPI.
  - It is meant for small coarsest grids.
- **Setup.** The host factorization takes about 1.4 s for 512 sites with 64×64 blocks, and is redone at every multigrid update.
- **Tested configurations.** CUDA 12.9 on A100, with and without MPI; 1, 4 and 16 GPUs. The QMP communicator backend got `comm_allgather` but was not tested.
- **QUDA issues met (this revision, multi-GPU builds), all worked around in this code.**
  - `GaugeField::copy` of coarse-geometry fields between host and device also copies the ghost zone. Device → host works when the host field has no ghost zone, which is what the assembly uses. Host → device fails in the bi-directional ghost copy with either reorder location; the unit test uploads through a device field in QDP order instead.
  - An `errorQuda` may hang during the abort.
- **Test defaults.** The test utilities set `setup_maxiter_refresh` to 20, so a plain `updateMultigridQuda` also refines the near-null vectors. Set it to 0 to compare solvers on one fixed hierarchy.

## Next steps (performance, not done yet)

1. **Fewer sequential levels.** The lexicographic order gives 17 + 17 levels on a 4³×8 lattice, and each level is one launch. A parallel ordering (multi-color or nested dissection) would cut that, at the price of a different, possibly weaker, ILU(0).
2. **Fewer launches per call.** Tried and dropped: the whole application as one cooperative kernel with a grid-wide synchronization between levels, as LUPANAR does, was 5% slower than one launch per level at its best grid size (1 node, 8 right-hand sides). The gaps between launches are about 1 µs, 4% of an application, and a grid-wide synchronization costs more. A CUDA graph would remove at most those 4%.
3. **More parallelism per level in the `tc` kernel.**
   - A level of the 4³×8 operator has about 30 rows. That is about 240 warps for 108 SMs, each walking the blocks of its row one after the other.
   - A call streams the 144 MB of factors at about a tenth of the A100's memory bandwidth.
   - Splitting the blocks of a row over several warps, with a shared-memory reduction, would add memory-level parallelism.
4. **Gather on the device.** Done with GPU-aware MPI (`QUDA_COARSE_ILU0_GDR=1`). A gather by CUDA IPC within a node, as QUDA's halo exchange does, would avoid the cost of `MPICH_GPU_SUPPORT_ENABLED=1`; an owner-computes distributed triangular solve would avoid the gather.
5. **A cheaper setup.** Factor on the GPU, or keep the factors when the coarse operator has not changed.
6. **Better fits for the coarse problem.**
   - Domain blocks smaller than a rank for the block-Jacobi scope.
   - Combine it with the existing coarsest-level options (deflation, Schwarz).
   - Measure where the trade becomes favourable: larger coarsest lattices per GPU, and lighter masses.
