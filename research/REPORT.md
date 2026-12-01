# B0–B2 feasibility report — scientific review required

**Recommendation: STOP the current method-development proposal.** The scoped feasibility work is complete. Positive, negative and mixed evidence is preserved; no B3 candidate was trained and no B4 or external-reporting conditions were generated.

## What was tested

Four independent base plants, each with coupling norms 0, .08 and .2, and two fixed quadratic goals. Each condition supplied 200 common exogenous training transitions. Five learned reference arms and a true-plant LQR oracle produced 144 cost rows. Exact moments remove Monte Carlo evaluation uncertainty; variability across sampled plants remains. All results are exploratory, with four independent base units.

The preserved contracts, prospective config and B2 protocol distinguish this bounded baseline program from future candidate development. The primary literature audit finds substantial prior coverage of value-aware objectives, task Hessians, misspecified control and goal-oriented reduction. No distinct novelty claim is established. See prior_art.md for reading depth, assumptions and search log.

## Positive findings

The mathematics is coherent within its assumptions. Constant-SPD output weighting leaves unconstrained full-rank OLS unchanged. The constrained tied example has prediction optimum a=1 and control optimum a=1.1979901497. True regret falls from 3.9803960396 to 0.07959802995, while prediction loss increases from .08 to .15840019879. This is a verified constructed counterexample, not an empirical contribution.

Restricted projection/LS equivalence, its ridge correction, finite-horizon LQR, the exact performance identity, Riccati sensitivities, gradient objectives and rollout cross-time effects pass independent numerical fixtures. The plug-in task quadratic is locally accurate for its own teacher objective: median relative error is .000324813 at perturbation norm .001, .003161496 at .01, .015013082 at .05, and .072063667 at .2.

The direct estimated-teacher objective finds restricted models with almost the same control cost as full ridge, despite materially worse prediction. This demonstrates a useful control/prediction distinction without establishing any need for a new surrogate algorithm.

## Main development results

All costs below are expected dimensionless quadratic cost over H=20, averaged over the 24 goal-conditions. Normalized regret is (J−J*)/max(J*,1e−8). Prediction MSE is squared Euclidean state error per held-out transition.

| Method | Mean true cost | Mean normalized regret | Max normalized regret | Mean prediction MSE |
|---|---:|---:|---:|---:|
| Full ridge | 7.919300923 | .000527316 | .001219626 | .042252428 |
| Restricted ridge | 7.942020079 | .003520803 | .018856179 | .050840760 |
| Restricted multistep prediction | 7.953458244 | .005050887 | .030146968 | .052387951 |
| Fixed-teacher value-gradient adaptation | 7.954540976 | .005026518 | .022978273 | .055440880 |
| Direct teacher, best found | 7.919313963 | .000528745 | .001224329 | .092241873 |
| True-plant oracle | 7.915059890 | 0 | 0 | .040468214 |

The restricted prediction reference never reaches the prospective .05 normalized oracle-headroom preference: its largest gap is .018856179. Even a perfect true-optimal controller could not improve it by .05 on any declared condition.

Direct teacher and full ridge improve on restricted LS in 17/24 conditions and are slightly worse in 7/24. Direct-teacher maximum improvement is .018688669; maximum harm is .000377309. Its average normalized difference versus LS is −.002992059. After averaging correlated conditions within each plant, the four differences are −.006990427, −.002779464, −.001689714 and −.000508629. A descriptive t interval is [−.007482925, .001498807]; this small exploratory sample does not establish population superiority.

The value-gradient adaptation improves 4/24 conditions but harms 20/24; average normalized difference is +.001505715, maximum harm .008701032. Multistep prediction improves 8/24 but harms 16/24; average difference +.001530083, maximum harm .011290789. These outcomes do not refute the full published VaGraM algorithm or all multistep objectives: the exact bounded adaptations and regularization convention matter.

Direct optimization made 2,395 calls. Of its 48 starts, 47 reached the declared call cap and one converged. Every direct fit therefore has at least one nonconverged start. Values are best found, never certified global optima. No budget increase or favorable rerun followed.

## Mixed geometry evidence

Mean relative Frobenius difference between estimated and true-optimum task Hessians is .0920442, maximum .1375175. These are Hessians at different optima; neither comparison makes the estimated metric the true Hessian at the estimated anchor.

True-gradient norm at the teacher ranges from .0613413 to .3482461. Of 288 fixed directional perturbations, 107 reduce true cost from the teacher anchor, while the plug-in quadratic is nonnegative. This is consistent with the necessary first-order true-cost term, not a contradiction of the teacher's local expansion. The project does not certify a finite-data uniform geometry-error or excess-regret bound.

## Physical development check

Gymnasium 1.2.3 Pendulum-v1 was pinned and its local source hashed. Independent arithmetic verified observation convention, semi-implicit Euler integration, dt=.05, torque clipping ±2 and speed clipping ±8. Training uses only decoded public observations and allowed physics features. Four data tapes and 20 common evaluation starts per tape produced 80 episodes per arm, horizon 40.

| Reference | Mean realized native stage + terminal cost | Held-out prediction MSE | Saturated actions / 3,200 | Excursions |
|---|---:|---:|---:|---:|
| Local linear ridge | .0528553355103 | 2.51363e−8 | 30 | 0 |
| Physics-feature fit | .0528550661663 | 1.26411e−16 | 30 | 0 |
| Source linearization, evaluator-only | .0528550661599 | 1.15496e−7 | 30 | 0 |

Excursions mean |angle|>.3 or |speed|>1.0; speed clipping was never reached. The local-linear/physics cost difference is only 2.69344e−7. Physics features recover the permitted simulator structure extremely accurately; near-upright linear control already suffices in this bounded check. The source controller is a named reference, not a nonlinear global optimum. These results do not address swing-up, different gravity/goal families, safety or real hardware.

## Deployment and scientific relevance

The restriction removes eight free coefficients, a potential 64-byte float64 packing saving. Actual implementation arrays remain dense at 192 bytes for every arm, and all H=20 gain sequences occupy 1,280 bytes. Full B and Riccati fill-in mean the fixed blocks do not imply independent controllers. A controller-only deployment can discard the model altogether.

The full fit takes about 26 microseconds per goal-condition in these runs; direct optimization averages .138354 CPU seconds, excluding its separately reported teacher fit. These small timings are illustrative, not a hardware benchmark. The data-fitted teacher, temporary state and repeated goal-specific work are fully charged. No application constraint makes the full model infeasible. The practical justification for this restriction therefore fails.

## Verification, failures and provenance

Twelve fixtures passed. Independent backward formulas reconstruct all 144 linear true/teacher costs with maximum absolute difference 7.11e−15. Reconstruction of all 240 physical costs from float32 observations differs by at most 7.37e−9. Same-layout replay reproduces all learned models bitwise; changing evaluator-only variables does not affect the learner API. This is same-collaborator verification, not independent external replication or OS-level learner sandboxing.

The first verifier changed Fortran-order tape arrays to C order and failed a zero-tolerance replay assertion at approximately 1.94e−16 coefficient difference. The archived attempt and CPU charge remain. Preserving array order fixed the verifier; no tolerance or scientific result changed. Initial package installation also encountered sandbox DNS failure before an authorized retry. The initial wrong literature identifier was rejected after source-title verification.

Every condition, fitted coefficient matrix, training and held-out tape, optimizer trace, geometry diagnostic, simulator trajectory, cost row and failed verification log is retained. Source/config/data hashes, dependency versions and resource totals are in results/B2/manifest.json. See resources.md and reproducibility.md. Figures are generated exclusively from preserved measurements or explicitly labeled analytic formulas.

## Decision

H-B1 is supported as an existential mathematical fact, but consequential practical headroom was not established in the declared development suite. H-B2 is mixed: useful local teacher approximation, no direct true-cost guarantee at an estimated anchor. H-B3 is not tested and is not justified for promotion.

**Stop this method branch.** Preserve the technical report and fixtures as useful negative/mixed feasibility evidence. A separate, reviewed theory question might be worthwhile only after establishing a real restriction and a precise literature gap. The sole inactive proposal is protocols/B4_review_only.md; it authorizes no computation. No further stage, algorithm variant, benchmark substitution or optimizer extension is initiated.
