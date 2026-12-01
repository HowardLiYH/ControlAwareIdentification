# Codex launch directive — Option B

Read `00_RESEARCH_LIFECYCLE.md` and `02_OPTION_B_IMPLEMENTATION.md` in full. Consult roadmap sections 18–19 (and its LQR foundations) if supplied. The implementation specification is the detailed project contract; this prompt authorizes only B0–B2.

Create or use an isolated workspace for **Control-Relevant Error Geometry in Learned Dynamical Systems**. This is a separate research question from continual memory, shared expert adaptation and PDE operators. Do not introduce GAUSE, MoE, retention, or a new neural architecture. Our question is when a restricted prediction-optimal dynamics model is not control-optimal, and whether a non-oracle approximation to control relevance can be useful. The next deliverable is actual small mathematical/baseline work, not a generic survey.

## Execute now

1. Complete B0: read the closest primary literature on control-oriented system identification, model-task Hessians, value-aware and value-gradient losses, misspecification and model reduction. Identify the precise candidate gap or establish that prior methods already solve it. No claim that control-aware prediction itself is novel.
2. Complete B1: derive and verify constant-SPD-output-weight invariance of unconstrained full-rank LS, the exact tied two-coordinate counterexample, the restricted quadratic projection and optimality condition, finite-horizon LQR/performance identity and the local task metric. Distinguish open-loop rollout sensitivity from actual closed-loop cost and include the missing cross-time terms. Verify data-only plug-in versus true optimum and estimation/misspecification assumptions.
3. Complete B2 on the prescribed small development plant suites and common exogenous tapes. Implement full and restricted LS, a multistep prediction reference, and relevant prior control-aware and direct estimated-teacher control references under a declared optimization cap. Use the fitted reference from allowed data; true plant is evaluator-only. Account for full-teacher parameters, training and solve overhead separately from deployment capacity. Do not claim an optimizer's best found solution is globally optimal.
4. Establish whether the chosen restriction has a meaningful deployment/structure motivation. The unrestricted full model may be cheap enough to eliminate the need for reduction. Compare data-estimated geometry with realized cost on development parameter perturbations. Check whether existing direct control-aware optimization already resolves the proposed question; if so, narrow or stop.
5. Conduct the small maintained Pendulum near-upright physical development check after pinning source and verifying observation/integration/clipping, or report exact blocker. Classical physics-feature and local linear fits are strong references; no unsupported nonlinear optimality or safety guarantee.

## Verification and budget

Initial **1,800 CPU-seconds** including failed attempts, tests, analysis and declared routine allowance; reserve 300 for verification/report. One scientific worker and one numerical thread; at most two concurrent scientific workers across A–D, otherwise serialize. No paid cloud/GPU. Write the exact development config and seed manifest before fitting. Verify analytic minimizers, LS/projection equivalence, LQR and moment cost, finite-difference derivatives, solver residuals, baseline objectives, causal data access and resource accounting. No reserved confirmation or external-reporting data access. Preserve all outcomes.

## Return for scientific review

Deliver question/prior-art/assumption matrix, derivation notebook, verified baseline implementation, raw results and plots, resource/teacher-cost accounting, external-development status and `decision.md` (CONTINUE / REFORMULATE / DEFER / STOP). If a distinct gap survives, prepare exactly one B3 task-Hessian projection candidate and a prospective B4 experiment with matched prediction metric and strongest control-aware references, justified primary outcome/margin/sample size and stop rules. Do not train B3 or execute B4 until separate review. Do not add continual learning merely to make B resemble A.

Use the shared cross-project report format in `README_START_HERE.md`. Share verified numerical utility fixes, not held-out data or post-test tuning. Preserve previous GAUSE evidence and user work. Deliver exact paths, commands and provenance; remote publication only with explicit destination approval. Stop after the bounded feasibility package.
