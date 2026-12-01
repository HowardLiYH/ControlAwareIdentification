# Research decision record

## 2026-12-01 — D001: initial scope and resource contract

All four source files read completely. Execute only B0–B2. Retain 1,800 CPU-second cap, 120-second routine allowance and 300-second verification reserve. Serial scientific execution; system-wide process listing was sandbox-denied, so no aggregate concurrency claim. No other B worker launched. No reporting data generated. An isolated local repository is used; user explicitly selected public HowardLiYH/ControlAwareIdentification.

## D002: prospective implementation details

Use fixed proposed seeds, dimensions, coupling levels and two costs. Define ridge as average residual loss plus 0.01 norm penalty (important scale convention). No tuning. Predeclare finite optimizer calls, two direct-teacher starts, analytic gradients and coefficient bounds. Known W=0.01I is declared shared prior information. Rollout window is three steps. Diagnostics do not solve the B3 control projection. Keep outcomes paired within four base systems.

VaGraM Eq.7 supplies the diagonal squared-gradient objective. Adapt its value function to a fixed data-fitted finite-horizon LQR teacher; use the observed successor and average over remaining horizons. This is a bounded objective adaptation, not reproduction of MBPO/SAC or the published empirical claims. The common ridge scale is fixed using mean weight normalization. No novel method claim.

The fixed block restriction has potential modular-structure relevance but no identified hardware need. Removing eight float64 coefficients saves only 64 bytes. Full B couples both blocks and the controller need not be block diagonal; dense Riccati/controller costs may not decrease. This is a central falsifier, not an assumed benefit.

## D003: environment acquisition

Initial pinned package installation failed because sandbox network DNS was unavailable. No scientific results were produced. Retried with approved network access and installed Gymnasium 1.2.3 and pytest 8.3.5 in the isolated virtual environment. Setup and file operations are covered by the declared routine allowance. Local Pendulum source inspected: observation cos(theta), sin(theta), omega; semi-implicit Euler, dt=.05; torque clip ±2; speed clip ±8; gravity 10. Actual reset keys are x_init/y_init (the source docstring example is stale). Use actual implementation, verify it against independent arithmetic.

## D004: result verification failure and narrow repair

The first reconstruction attempt (results/B2/logs/reconstruct_v1.log) failed a deliberately exact replay assertion, with maximum displayed coefficient difference 1.94e-16. The verifier had copied persisted Fortran-order training matrices into C order, changing floating-point reduction order. Preserve array order with copy(order='K') and rerun the verifier; do not change tolerances, scientific fits, or raw outputs. Failed CPU remains charged. Independent backward cost reconstruction had already passed before this failure. This is a verifier reproducibility defect, not negative algorithm evidence.

## D005: initial scientific reading of the complete matrix

All 12 declared linear conditions and 24 goal conditions completed; all 240 external evaluations completed. No B3/B4 work. Full ridge is cheap and near oracle. Restricted LS maximum normalized regret is 0.0188562, below the prospective 0.05 headroom preference. Direct-teacher best-found models nearly match full-model control costs but every fit has at least one nonconverged start. Do not increase optimizer budget. The value-gradient adaptation and rollout objective are worse on average; preserve favorable subconditions too. Pendulum references differ negligibly in control cost.

Raw condition files label theoretical packed coefficient payload as model_numeric_bytes. Actual returned model arrays are dense 4×6 float64 for every linear arm (192 bytes), including structural zeros. Thus 64 bytes is a possible packing saving, not a measured implementation saving. Controller arrays are 1,280 bytes for all arms. Final analysis explicitly distinguishes these quantities without overwriting original outputs.

## D006: completed gate — STOP

The repaired verifier achieved bitwise replay without tolerance changes. All 144 linear and 240 external costs independently reconstructed; final artifact consistency audit passed. Preserve the rejected verifier source in scripts/archive and every attempt in the ledger. Plot labels were clarified to distinguish potential packed payload from actual dense allocation; no data changed.

Final charged CPU is 141.416189 seconds (21.416189 measured child CPU plus 120 routine allowance), peak process RSS 144,113,664 bytes. No B3 candidate, reserved seeds, confirmation or algorithm modification was launched. H-B1 is an existential mathematical fact but lacks meaningful measured headroom here; H-B2 is mixed; H-B3 is untested. Stop the current method-development branch for scientific review. The sole future proposal is inactive and conditional on a justified application restriction and a precise literature gap.

## D007: public GitHub handoff

Created the explicitly authorized public HowardLiYH/ControlAwareIdentification repository. Initial push failed with HTTP 400; a buffered HTTP/1.1 retry succeeded. GitHub's read-only API verified the complete evidence commit c71614d7c91ee506f850c945f5d367156ff42c15 on codex/b0-b2-feasibility. The containing follow-up commit records this publication outcome and completed checklist; the final handoff supplies its exact hash after remote verification. No scientific files or outcomes were changed by publication. Transport work is within the existing routine allowance.
