# Resource and deployment accounting

The append-only ledger includes all charged scientific processes, tests, failed reconstruction, analysis and notebook execution, plus 120 CPU seconds of declared routine allowance for setup, file operations, source reading support, packaging and Git work. Wall time and measured process user+system CPU are separate. API/model inference and human reading time are not local scientific CPU. No GPU, paid service or cloud compute was used.

All scientific commands use scripts/charge.py: a cooperative workspace lock, one child process, single-thread numerical environment, remaining CPU RLIMIT, and per-attempt logs. Other portfolio workers were not observable (system process listing was sandbox-denied), so there is no claim that a global aggregate monitor was established. This project's scientific jobs were strictly serialized. No other project's data or code was imported.

The preflight bound was 614.607127 CPU seconds, below 1,800, including twice the projected remaining workload and a 300-second reserve. All work fit the cap. Final exact totals and peak RSS are in decision.json and manifest.json. RSS limits were checked against measured process maxima, not enforced with an OS address-space limit. The representative tracked allocation peak was 1,876,525 bytes; this covers tracked Python/NumPy allocations, not every native scratch allocation. Overall peak RSS is separately reported and below 2 GiB.

| Item | Full ridge | Restricted arms | Meaning |
|---|---:|---:|---|
| Free dynamics coefficients | 24 | 16 | Eight off-block A entries fixed to zero |
| Potential packed float64 payload | 192 B | 128 B | Arithmetic only; 64 B saving if implemented |
| Actual returned dense model array | 192 B | 192 B | Zeros remain stored |
| Signed gains, H=20, m=2, n=4 | 1,280 B | 1,280 B | No controller-size saving |
| Common training arrays Z/Y/states/actions | 26,240 B | 26,240 B | Includes duplicated representations; learner-accessible during fitting |
| Full teacher additionally available during task/direct training | — | 192 B | Plus teacher fitting, Riccati state, moments and derivatives |
| Restricted selection matrix L | — | 3,072 B | Training-only structure implementation |
| Explicit restricted stacked design | — | 102,400 B | Training scratch; not deployment state |
| Optimizer vectors/history | — | Included in tracked peak | Saved traces remain research artifacts, unavailable to deployed controller |

The raw condition field model_numeric_bytes means packed free-coefficient payload. raw.csv adds explicit packed_coefficient_payload_bytes and actual_dense_model_array_bytes to prevent confusing it with allocation. No byte frontier or realized memory saving is claimed. A controller-only deployment can discard the entire dynamics model for every arm; all gain sequences then have the same size.

Full ridge mean fit CPU was 0.000026375 s; direct fitting excluding the teacher was 0.138354 s per goal-condition. These are measured small-run times, not robust hardware benchmarks. Restricted LS used a generic stacked design and is not an optimized sparse solver. All arms use the same controller implementation and dimension. Teacher training overhead is recorded separately per row and shared once when accounting for the entire suite.

Rollout made 418 objective/analytic-gradient calls; direct teacher made 2,395, including starts, across the fixed matrix. A direct call synthesizes 20 gains and differentiates them along 16 directions, then evaluates teacher moments and the policy-cost gradient. Source code fixes those operations; no low-level BLAS/LAPACK hardware-operation count is claimed. The representative full-fit replay in verification is additional charged work, not a new scientific comparison.

Train/evaluation counts: 12 conditions × 200 training transitions; equal-sized held-out prediction tapes, reused fairly by every arm. Linear costs use exact moments, no plant rollout calls. External training: 4 × 100 transitions; held-out prediction: 4 × 100; control evaluation: 4 tapes × 20 starts × 3 methods × 40 steps = 9,600 simulator steps, plus source-parity checks. Repeated reads/overlapping windows are computational accesses, not fresh observations. Goal-specific fit repetitions were charged even when an objective did not depend on the goal. Tests and deterministic verification replays are also in the ledger.

Persistent learner deployment is stateless beyond the saved model or gain sequence; there is no online optimizer, RNG, history buffer or checkpoint continuation. Offline optimizer state is temporary; complete final parameters and traces are retained for research reproducibility. Structural metadata and Python-object overhead are not included in the theoretical packed payload, and are covered only approximately by the allocation profile. Thus no precise end-to-end 64-byte resource advantage is claimed.
