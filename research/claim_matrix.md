# Claim-to-evidence matrix

All measurements are exploratory development evidence, with four base plants and four physical data tapes. No B3/B4 result exists.

| Claim | Evidence / source | Status and scope | Unsupported extrapolation |
|---|---|---|---|
| Constant SPD output weight leaves unconstrained full-rank OLS unchanged | mathematics.md; test_weight_invariance_and_singular_weight | Derived; numerical fixture passed | No statement for arbitrary regularization, constraints, or sample weights |
| Restricted prediction and control optima can differ | tied analytic fixture; notebook; analytic_fixture.png | Derived; deliberately constructed | Not typical practical importance or novelty |
| Full ridge is a strong feasible reference here | raw.csv, 24 cost conditions; baseline_feasibility.md | Exploratory mean cost 7.919300923; normalized regret .000527316 | Not a general claim for high dimensions or limited real-world devices |
| The declared linear suite lacks .05 normalized headroom | B-LS max oracle gap .018856179 | No one of 24 conditions reaches the planning preference | Does not disprove mismatch in other plant/cost distributions |
| Direct teacher fitting nearly reproduces full-model control performance | mean cost 7.919313963; prediction MSE .092241873; optimizer histories | Best found; 47/48 starts capped, 1 converged | No global optimization guarantee, no claim that true objective was minimized |
| Value-gradient and rollout adaptations are worse on average | complete raw table and four-unit paired differences | Mixed: they improve 4/24 and 8/24 conditions respectively | No refutation of full VaGraM/MBPO or all multistep identification |
| Plug-in quadratic predicts its own local teacher regret increasingly poorly with distance | 288 perturbations; geometry_perturbations.csv/figure | Median relative error .000325 at .001, .072064 at .2 | Not a uniform true-control guarantee |
| True cost at estimated anchor has a nonzero first-order term | analytic derivatives; 107/288 signed cost decreases | Derived distinction, observed in this suite | Cannot equate plug-in Hessian with true Hessian at estimated anchor |
| Near-upright Pendulum is handled by classical references | pinned Gymnasium source hash; 240 episodes; pendulum_raw.csv | Tiny difference in cost; 30 saturated actions per arm, no declared excursions | No swing-up result, safety guarantee, or nonlinear optimality |
| No actual memory reduction implemented | verification.json and dense arrays | All model arrays 192 B; all linear gain sequences 1,280 B | 128 B packed payload is hypothetical without a packing implementation |
| Package is numerically reproducible on this environment | fixture logs, failed and repaired reconstruction, bitwise replay, manifest | Same-environment replay; independent formulas by same collaborator | Not external independent replication or peer review |

The proposed B3 advantage remains NOT TESTED. A theoretical error bound remains OPEN. Neither is inferred from passing verification tests.
