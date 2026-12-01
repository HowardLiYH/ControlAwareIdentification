# Research question and assumption matrix

Status: completed B0–B2 exploratory feasibility, pending scientific review.

**Question:** For a fixed restricted dynamics class, when does prediction-optimal fitting differ materially from control-oriented fitting, and does a data-estimated task metric explain the difference?

**Hypotheses:** H-B1 predicts consequential approximation misalignment in nontrivial systems; H-B2 predicts useful finite-data geometry; H-B3 proposes a new approximation with an advantage against strong existing references. The first is an existential phenomenon, the second has local and true-plant versions that must be separated, and the third is not authorized for training.

**Falsifiers:** a full model is feasible and accurate; a direct existing objective cheaply achieves the desired control; practical headroom is below the declared preference; a surrogate predicts the wrong signed change; the physical family is handled by simple classical models. No new task distribution or restriction may be selected to defeat these outcomes.

| Object | Learner access / assumptions | Evaluator-only / limitations |
|---|---|---|
| Linear state and actions | Fully observed; common exogenous tapes, 200 transitions per condition | True A/B; held-out development tapes |
| Costs | Q=Qf equal identity or diag(4,1,1,1); R=I; H=20 | Actual cost evaluated on true plant |
| Noise / initial moment | Known W=.01I and X0=I declared in config | Exact moment evaluation; no Monte Carlo noise |
| Restriction | Fixed coordinate blocks in A, full B, 16 coefficients | Not a state-dimension reduction or guaranteed sparse controller |
| Teacher | Full ridge fitted on same 200 transitions | Never replaced by true matrices for training |
| Optimization | Fixed bounds and analytic gradients; finite call budgets | Best found is not globally optimal |
| Dependence | Four base seeds; coupled levels and goals paired | No claim of 24 independent plants |
| Physical pilot | Native float32 observations decoded; known dt and kinematics; coefficients fitted | Gravity/source reference evaluator-only; saturated nonlinear costs are not exact LQR regret |
| Resources | 1,800 CPU s including routine allowance and failures | No paid resources; 300 s reserve; no global aggregate usage claim |

A modest conditional mathematical question remains interesting in principle: bound teacher error plus approximation remainder over a scientifically motivated restricted class. This is an **open proof obligation**, not an established novelty gap. No application in this pilot justifies sacrificing even eight coefficients. Scope excludes continual learning, routing, neural architectures, swing-up, safety guarantees, and confirmation.
