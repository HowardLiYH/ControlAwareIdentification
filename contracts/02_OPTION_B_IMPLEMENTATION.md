# Option B — Control-Relevant Error Geometry in Learned Dynamical Systems

**Implementation specification and research contract**  
Suggested repository: `ControlAwareIdentification` · Version 1.0 · 1 December 2026  
Status: proposed, no new experiments performed by this document  
Companion: [Research Lifecycle](00_RESEARCH_LIFECYCLE.md) · [Codex launch prompt](PROMPT_B.md)

## 0. Executive decision and scope

Option B is the cleaner mathematical alternative to Option A. It deliberately removes continual learning, routing, retention, and changing regime history from the first problem. The central scientific question is about **model misspecification and downstream control**: when a model class cannot represent the true dynamics exactly, can a principled approximation better preserve the decisions that the model enables?

**Research question:** Under a fixed reduced dynamics-model class and finite-horizon controller, when does prediction-optimal identification differ materially from control-optimal identification, and can a data-estimated sensitivity criterion reliably approximate the latter?

**Potential contribution:** a precise characterization of prediction–control alignment for restricted model classes; a computable finite-data sensitivity approximation, with an error analysis relative to a stronger control-aware reference; and an independent physical-system test. Ordinary value-aware losses, model-task Hessians, and weighted least squares are known. Their combination is not established novelty.

**Start now with B0–B2 only:** closest literature, derivations, analytic fixtures, conventional identification and task-aware reference pilot, and small external simulator development check. The proposed sensitivity projection candidate in B3 and the frozen reporting experiment in B4 require a distinct go/no-go review. Initial 1,800 CPU-second cap, one thread, no GPU. If the exact problem is already solved, or if the restricted model serves no justified resource/structural purpose, stop or narrow. Do not turn B into a continual-learning extension of A.

Source basis: sections 18–19 of the supplied roadmap (PDF pp. 20–21), plus sections 6–8 and 12 (pp. 8–10 and 14) for LQR and sensitivity. This specification adds provisional development fixtures, a concrete matched projection formulation, and explicit decisions; it does not report new results.

## 1. Hypotheses and problem definition

| Item | First study |
|---|---|
| True dynamics | Fully observed finite-dimensional controlled system, initially LTI; later a distinct nonlinear simulator |
| Learned model | A deliberately restricted linear-in-parameters class, with a declared approximation or deployment reason |
| Data | Common fixed state/action/successor identification tapes; no method-specific exploration |
| Controller | Common finite-horizon unconstrained LQR in the linear study; fixed declared saturation in nonlinear evaluation |
| Information | All methods get same training transitions, cost matrices and allowed prior structure; true plant evaluator-only |
| Target | Realized true-plant cost of the controller synthesized from the learned model |
| Main comparison | Same restricted model class and training information, prediction metric versus control-aware metric |
| Excluded initially | Continual memory, unknown regime discovery, MoE, latent perception, RL policy training, large neural models, end-to-end differentiable MPC, safety guarantees |

- H-B1: under a specified model-class restriction, the prediction and control minimizers differ by a practically consequential amount in some nontrivial systems.
- H-B2: a non-oracle data-estimated task geometry explains when the difference matters and provides a usable approximation under finite-data uncertainty.
- H-B3: the proposed approximation improves actual closed-loop performance relative to strong applicable prediction and control-aware references, at justified deployment and training costs.

**Falsifiers:** full-rank ordinary LS and weighted LS are mathematically identical; the restriction is artificial or an unrestricted model is equally cheap and better; a direct existing task-aware method already attains the desired result; the surrogate does not predict actual cost; the effect is specific to a deliberately favorable diagonal fixture or vanishes in a physical benchmark. Do not claim a general advantage for control-weighted learning.

## 2. B0 — Focused prior-art and novelty audit

Use primary sources and inspect their complete relevant assumptions, losses and proof statements. Initial entry pages have been screened; novelty is open.

| Reference | What to check |
|---|---|
| [Mania, Tu & Recht, Certainty Equivalence is Efficient for Linear Quadratic Control, 2019](https://arxiv.org/abs/1902.07826) | Correct specification, quadratic regret and perturbation bounds; what changes when the optimal plant is not representable? |
| [Wagenmaker, Simchowitz & Jamieson, Task-Optimal Exploration, ICML 2021](https://proceedings.mlr.press/v139/wagenmaker21a.html) | Local model-task Hessian and data acquisition; does their method already characterize our restricted projection? |
| [Farahmand, Barreto & Nikovski, Value-Aware Loss Function, AISTATS 2017](https://proceedings.mlr.press/v54/farahmand17a.html) | Value-aware objectives and finite-data guarantees. |
| [Voelcker et al., Value Gradient weighted Model-Based RL (VaGraM), ICLR 2022](https://arxiv.org/abs/2204.01464) | Approximation capacity, value gradients and stability of practical training; reproduce the applicable objective or label an adaptation. |
| [Lee, Rantzer & Matni, Adaptive LQ control with model misspecification, L4DC 2024](https://proceedings.mlr.press/v242/lee24a.html) | Cost of a misspecified dynamics basis. |
| [Control-oriented system identification: Classical, learning, and physics-informed approaches](https://doi.org/10.1016/j.arcontrol.2026.101067) | Survey reading lead from the roadmap; verify version and compare classical identification, model reduction and decision-oriented methods. |

Search additionally for control-relevant identification, prediction-error methods for control, closed-loop model reduction, optimal approximate models, task-weighted regression, goal-oriented approximation, misspecified certainty equivalence, decision-focused learning and value equivalence. Inspect prior methods that directly optimize controller synthesis from a fitted reference model. For each, record exact assumptions, model class, oracle information, training and control cost, empirical setting, theorem, overlap and possible remaining gap.

Do not assert novelty based on the phrase “prediction–control misalignment.” The desired contribution should be narrower: e.g. a finite-data error analysis for a particular restricted class and computable approximation, or an interpretable condition identifying when task geometry does and does not alter the best approximation. If this is already established, reproduce or redirect rather than building a duplicate algorithm.

## 3. B1 — Mathematical specification and verification

### 3.1 Two different optimization problems

Let $F$ denote the true transition map and $\widehat F_\theta$ the allowed model. For a fixed exogenous identification distribution $\mathcal D$,

$$\theta_{pred}\in\arg\min_{\theta\in\mathcal C}E_{(x,u)\sim\mathcal D}\|F(x,u)-\widehat F_\theta(x,u)\|^2.$$

For a specified control horizon, cost and controller synthesis procedure $\kappa(\widehat F)$,

$$\theta_{ctl}\in\arg\min_{\theta\in\mathcal C}J_F(\kappa(\widehat F_\theta)).$$

These distributions need not coincide; closed-loop states depend on the synthesized controller. The true-control optimization above defines an oracle target, not a learner-accessible training objective. A learner may use only training data and permitted fitted surrogates. For stochastic $F$, specify conditional mean and noise separately. If true dynamics are nonlinear, a linear controller reference is not necessarily globally optimal.

Use the signed gain convention $u_t=K_tx_t$ from the roadmap. Finite-horizon LQR for a model $(A,B)$ is

$$P_H=Q_f,\quad M_t=R+B^\top P_{t+1}B,\quad K_t=-M_t^{-1}B^\top P_{t+1}A,$$
$$P_t=Q+K_t^\top RK_t+(A+BK_t)^\top P_{t+1}(A+BK_t).$$

$Q,Q_f\succeq0,R\succ0$. Evaluate on the true LTI plant using state second moments $X_{t+1}^K=(A_{true}+B_{true}K_t)X_t^K(A_{true}+B_{true}K_t)^\top+W$. The exact true LQR performance difference is

$$J_F(K)-J_F(K^*)=\sum_t \operatorname{tr}[(K_t-K_t^*)^\top M_t^*(K_t-K_t^*)X_t^K].$$

Derive by Bellman completion of squares and telescoping, or reuse a verified immutable common library. Independently check cost and gain sign. Finite-horizon LQR is not a nonlinear safety or infinite-horizon stability certificate.

### 3.2 Critical negative test: constant output weights may change nothing

For $Y\in\mathbb R^{n\times N}$, $Z\in\mathbb R^{p\times N}$ and unconstrained $\Theta\in\mathbb R^{n\times p}$,

$$L_W(\Theta)=\tfrac12\operatorname{tr}[W(Y-\Theta Z)(Y-\Theta Z)^\top],\quad W\succ0.$$

Differentiate: $\nabla_\Theta L_W=W(\Theta ZZ^\top-YZ^\top)$. If $ZZ^\top$ is invertible,

$$\Theta_W=YZ^\top(ZZ^\top)^{-1}=\Theta_{LS}.$$

This holds for the stated unconstrained common-design, unregularized objective even when the finite sample is noisy. It does not apply unchanged to a singular weight, state-dependent weights, constrained class, or differently weighted ridge penalty. Verify a numerical fixture with random SPD weights and full-rank design; report exact equality to tolerance. If the proposed method only adds such a weight, stop: there is no new estimator in that case.

### 3.3 Exact constrained-model counterexample

Use $x_1=A x_0+u_0$ with $A=\operatorname{diag}(1.2,0.8)$, exact $B=I$, $E[x_0x_0^\top]=I$, $Q=0$, $Q_f=\operatorname{diag}(100,1)$, $R=I$, no disturbance. Restrict model to $\widehat A=aI$.

The squared-vector prediction error (conditional mean, no noise) and exact control regret are

$$L_{pred}(a)=(a-1.2)^2+(a-0.8)^2,$$
$$\mathcal R(a)=\frac{10000}{101}(a-1.2)^2+\frac12(a-0.8)^2.$$

Reason: each coordinate's optimal action under its model is $u_i=-q_i a x_i/(1+q_i)$; the true optimum substitutes $a_i$, so completion of squares yields the weighted squared coefficient error. Therefore

$$a_{pred}=1,\quad a_{ctl}=\frac{(10000/101)1.2+0.5\cdot0.8}{10000/101+0.5}\approx1.19799.$$

Check $L_{pred}(a_{pred})=.08$, $\mathcal R(a_{pred})\approx3.9804$, and $\mathcal R(a_{ctl})\approx.0796$. Plot analytic curves with minimizers and correctly label any display scaling. This is a worked counterexample, not empirical evidence or a novel theorem.

### 3.4 Restricted parameterization and projection geometry

For an LTI model define $\theta=\operatorname{vec}([A\ B])$ in column-major order. Let the admissible affine class be $\theta=\theta_0+L\alpha$, where $L\in\mathbb R^{d\times k}$ has full column rank. $L$ represents a fixed structural restriction (e.g. missing inter-block couplings), not a learned MoE. With a full data-fitted reference $\tilde\theta$ and quadratic metric $G\succeq0$,

$$\alpha_G=\arg\min_\alpha\tfrac12(\theta_0+L\alpha-\tilde\theta)^\top G(\theta_0+L\alpha-\tilde\theta).$$

If $L^\top GL\succ0$,

$$L^\top GL\,\alpha_G=L^\top G(\tilde\theta-\theta_0).$$

Given the prediction projection $\alpha_P$, it is also a minimizer for the control quadratic metric $G_C$ iff

$$L^\top G_C(\theta_0+L\alpha_P-\tilde\theta)=0.$$

This follows from convex first-order optimality (uniqueness requires positive definiteness on the subspace). The equality is for quadratic surrogate objectives, not necessarily the nonlinear true control objective. If reference belongs to the class and both metrics are positive definite on it, both recover the same reference. A meaningful difference requires a misspecification or information/regularization effect. Ridge terms must be matched explicitly when used.

Prediction metric $G_P=D^\top D/N$ for stacked design $D$, with one row block $z^\top\otimes I_n$ per transition. With the unrestricted ordinary LS solution, its quadratic expansion yields exactly the restricted least-squares minimizer; ridge/priors require the appropriate modified metric and anchor. Check this identity to avoid an unfair matched control. A PSD metric with singular restricted Gram matrix requires a predeclared minimum-norm/regularized convention, not a hidden epsilon.

### 3.5 Local task geometry and approximation error

On a full estimated reference plant $\tilde\theta$, define the plug-in task Hessian

$$G_C=2\sum_t D_t^\top(\tilde X_t\otimes\tilde M_t)D_t,$$

where $D_t$ is the Jacobian of $\operatorname{vec}K_t$ wrt model parameters at $\tilde\theta$, and $\tilde X_t,\tilde M_t$ are moments and Bellman matrices on the estimated plant. Differentiate finite-horizon Riccati recursion as in roadmap §12.2 or Option A §3.3; verify finite differences. The metric is PSD at the fitted reference's own optimum. It is not generally the true objective Hessian at that reference. Finite-data estimation error and initial control regret must appear in the analysis. Coordinate scaling matters; use fixed units/normalization. At a nonoptimal true anchor a first-order term need not vanish.

If true cost $f$ and a fitted-reference surrogate $\tilde f$ satisfy $\sup_{\theta\in\mathcal C}|f(\theta)-\tilde f(\theta)|\le\varepsilon$ on the declared bounded region, and $\hat\theta$ is $\xi$-suboptimal for $\tilde f$, then

$$f(\hat\theta)-\inf_{\theta\in\mathcal C}f(\theta)\le 2\varepsilon+\xi.$$

Proof: add/subtract $\tilde f$ at the candidate and a true minimizer (or minimizing sequence). This elementary conditional bound illustrates the real proof obligation: derive a nontrivial finite-data bound on the surrogate mismatch and optimization error, with explicit regularity and model-class conditions. Do not claim the bound is achieved or new merely by writing it. For the task-Hessian projection, bound the Taylor remainder across the chosen restricted set and verify how far it is from the reference. A large restriction may invalidate local geometry; that is a scientifically meaningful limit.

### 3.6 Long-horizon residual propagation

For fixed common actions near a reference trajectory, $e_{t+1}=\widehat F(x_t,u_t)-F(x_t,u_t)$ and local state error satisfies $\Delta x_{t+1}\approx A_t\Delta x_t+e_{t+1}$ (identify conditions on true/learned Jacobians and remainder). With equal initial states,

$$\Delta x_H\approx\sum_{j=0}^{H-1}\Phi(H,j+1)e_{j+1},\quad\Phi(H,j+1)=A_{H-1}\cdots A_{j+1}.$$

The weighted terminal error includes cross-time terms $e_i^\top\Phi(H,i)^\top Q_f\Phi(H,j)e_j$. A sum of independent weighted one-step losses drops those terms unless justified by a stochastic assumption or upper-bound inequality. With feedback, action differences and controller sensitivity also enter. Verify with a small exact linear example. Do not equate open-loop rollout loss with closed-loop regret.

## 4. B2 — Baseline-first feasibility pilot

### 4.1 Fixed development defaults

| Setting | Development choice (not reporting protocol) |
|---|---|
| Analytic case | §3.3, plus correct specification/constant weight no-effect control |
| Linear plant dimensions | $n=4,m=2$; float64 |
| Full teacher | Full $(A,B)$ fitted from common transitions by ridge; no true parameters |
| Restricted class | Block-diagonal $A$ (two 2×2 blocks), full $B$; 16 free coefficients vs 24 full. Fix block coordinates before performance inspection. Explain deployment or structural relevance. |
| Plant generator | Two 2×2 random blocks with operator norm .65; add off-block couplings with spectral norm 0 (well-specified), .08 or .2; full random $B$ with iid $N(0,1/n)$; scaling makes norm at most .85. |
| Development suites | Four independent base systems, seeds 210101–210104; evaluate fixed coupling levels; within-suite conditions are correlated |
| Data | 200 transitions per condition from 20 independent resets × 10 steps; $x_0\sim N(0,I)$, exogenous iid Uniform[-1,1] actions, additive Gaussian covariance $.01 I$; use separate held-out development tapes for prediction |
| Cost/horizon | $H=20$ initially; $Q=Q_f=I$ and $Q=Q_f=\operatorname{diag}(4,1,1,1)$ as two declared goals; $R=I,X_0=I$ |
| Ridge / tuning | $.01$ engineering default (loss scaling explicit); optional same small {.001,.01,.1} development grid, all trials logged |
| Reserved seeds | 211xxx confirmation, 212xxx external confirmation; not generated until freeze |

Generator details: use SeedSequence child domains for plant, observation/action, noise, held-out starts. Construct off-block matrix by zeroing diagonal 2×2 blocks of a random normal matrix and scaling to requested spectral norm; use zero coupling exactly at level 0. Do not condition on which method wins. Report design rank, conditioning, norm and controllability metadata; all accepted draws included. This is an intentionally restricted model class, not evidence that real plants need precisely this sparsity. Include the full model as a strong deployment-unmatched (or feasible) baseline. If its extra eight numbers and compute are negligible, the practical reason for using the restricted class needs rethinking.

### 4.2 Required reference arms

| ID | Method | Role |
|---|---|---|
| B-Full | Full ridge teacher and its LQR controller | Strong classical comparator; may make reduction unnecessary |
| B-LS | Restricted LS/ridge | Main prediction-oriented reference |
| B-WeightedCheck | Unrestricted constant SPD output weighted LS | Exact no-effect fixture; not claimed as novel method |
| B-Rollout | Restricted multi-step prediction fit under common fixed action tapes | Distinguish one-step vs long-horizon effects. Use a small fixed horizon on development; count all optimizer work. |
| B-TaskAwareRef | A relevant prior value-aware/control-aware objective (derive verified adaptation from source, e.g. value-gradient weighting) | Closest conceptual comparator; do not mislabel an invented weighting as VaGraM. If full implementation incompatible, document bounded applicable adaptation and request review. |
| B-DirectTeacher | Restricted model chosen by minimizing its controller's realized cost **on the data-fitted full teacher** | Strong estimated-control objective, not oracle training. Multi-start deterministic bounded optimizer; label best found, not global optimum. |
| B-Oracle | LQR on true plant; optional true-plant best restricted model as evaluator-only reference | Regret scale and remaining headroom; no oracle labels or gradients to learner |

For B-Rollout/B-DirectTeacher, choose prospective finite evaluation/iteration budget (e.g. max 100 objective calls per fit in development, deterministic initializations), preserve solver failures. The full teacher is acquired from the same data as all arms; account for its stored/temporary state and training cost if used by the candidate or references. Do not let only the candidate access a larger training model without disclosure. Report direct-teacher objective, actual true cost and gap between them. If the published task-aware comparator cannot be faithfully adapted under the cap, report the blocker and the closest verified analytic/reference objective; no confirmatory claim before resolving it.

Run all analytic checks and conventional/reference arms within cap; do not train the proposed B3 sensitivity projection yet. Use a small set of held-out development perturbations of restricted parameters to compare plug-in geometry against actual realized regret. Plot $G_P$ versus $G_C$ spectrum, distance between minimizers, task-Hessian local approximation error as perturbation increases, and full versus restricted cost/parameter/CPU trade-off. Distinguish true oracle diagnostics from data-estimated metric. If no useful residual approximation problem or prior method already solves it, recommend no-go or a sharper question.

### 4.3 Early external physical pilot

Pin [Gymnasium Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) or another approved maintained low-dimensional simulator. Start with near-upright regulation, not full swing-up. Verify torque and speed clipping, state convention, gravity parameter, actual numerical update. Use fixed development reset range e.g. $|\phi|\le .15$, $|\omega|\le .2$ and short bounded excitation rollouts; train only on allowed transitions. A nonlinear physics-feature regression (e.g. $\sin\phi,\omega,u$) and local linearization are strong classical baselines. Consider a fixed low-complexity model restriction only if it has a defensible approximation/compute reason. In a small operating region a linear model may already suffice; that is a valid no-go for the control-sensitive approximation idea in that setting.

Use a common finite-horizon controller design and identical actuator saturation for actual simulator evaluation. Do not compare unconstrained learned-model cost with clipped true cost as if exact LQR regret. Report realized cost, saturation, operating-region excursions, and a named reference rather than claiming a global optimal controller. Reserve distinct gravity/reset/goal conditions for eventual external reporting. If simulator access blocked, preserve evidence and do not substitute a candidate-friendly custom system without approval. An early pilot need only establish the relevance and feasibility of the problem; it is not an external confirmation.

### 4.4 Prospective pilot decision preferences (freeze before running)

Use a positive reference cost scale (e.g. $\max(J^*,10^{-8})$ for the dimensionless positive-cost LQR fixtures) and show absolute costs. A provisional development headroom test is .05 normalized cost units between the restricted prediction controller and a stronger appropriate estimated-control or oracle reference. An oracle gap only shows opportunity; it does not establish attainable performance. If the full model already fits the intended deployment and wins, or the best applicable control-aware baseline attains the desired outcome cheaply, recommend no-go for the proposed method. If no meaningful difference survives beyond the analytically constructed tied example, narrow the question. Require evidence of both a useful approximation restriction and a distinct theorem/method gap, not just different projection coefficients. The .05 value is a planning preference, not a statistical gate or experimentally established threshold; fix or justify an alternative before opening pilot results.

## 5. Conditional B3 — Candidate: task-sensitive projection of a fitted model

Only if B0–B2 identify a distinct gap and obtain approval. This is a single candidate, not a mandate to train several variants.

Given the same full teacher $\tilde\theta$ and restricted affine map $\theta_0+L\alpha$, compare:

$$\alpha_{P}=\arg\min_\alpha \tfrac12\|G_P^{1/2}(\theta_0+L\alpha-\tilde\theta)\|^2+\tfrac\lambda2\|\alpha-\alpha_0\|^2,$$
$$\alpha_{C}=\arg\min_\alpha \tfrac12\|G_C^{1/2}(\theta_0+L\alpha-\tilde\theta)\|^2+\tfrac\lambda2\|\alpha-\alpha_0\|^2.$$

Use the same parameterization, reference, scaling, solver and declared regularization. Normalize positive trace for scale matching if justified and apply to both arms; report physical unnormalized task metric for theory. Define zero trace and rank-deficient cases prospectively. Solve

$$[L^\top G L+\lambda I]\alpha=L^\top G(\tilde\theta-\theta_0)+\lambda\alpha_0.$$

An unregularized prediction control equals restricted LS under the stated reference assumptions; any regularized differences must be explained. Only the metric changes. Use full-reference training overhead and actual reduced-model deployment bytes/compute separately. Compare B-DirectTeacher: if the direct estimated-control solution is already inexpensive and better, a Hessian surrogate needs a credible efficiency, robustness, or theory contribution. Do not introduce more weights or a neural architecture to hide this. A fixed reference metric is a local approximation, not guaranteed adequate far from teacher. If trust region needed, define common region for matched methods before new runs; no adaptive per-candidate rescue.

**Potential theory goal:** characterize when the restricted quadratic metric gives the same optimum as prediction, derive a nontrivial error/control-gap bound that includes (i) finite-data estimation of the full teacher, (ii) misspecification distance and local regularity, (iii) sensitivity metric approximation, and (iv) optimization error. Compare directly to task-optimal/control-oriented identification literature. A theorem about unconstrained correctly specified regression does not solve the misspecified feedback problem. Report open assumptions rather than claim general proof.

## 6. B4 — Prospective confirmatory protocol (not authorized)

Select one model class, one intervention, and one control objective family from scientifically motivated development—not a favorable reporting system. Freeze full model/reference, restricted representation, data, controller, regularization/tuning, solver budget and failure handling. Primary comparison is B-ControlProjection vs B-PredProjection with identical reference and restriction; secondary primary family only if necessary for claim, e.g. versus applicable value-aware reference and direct-teacher reference. Full unrestricted reference remains visible, not necessarily capacity-matched. If the claim is resource efficiency, demonstrate performance noninferiority and actual deployment savings; if full model fits resources and wins, do not claim practical improvement from restricted model alone.

Independent unit: independently drawn physical plant, paired data and evaluation starts/noise; aggregate goals/replicates within plant. Choose sample size based on development variability and meaningful improvement. Candidate primary metric is true-plant normalized regret $(J(K)-J^*)/\max(J^*,s_{min})$ for linear cases; specify $s_{min}>0$ and use absolute costs too. For nonlinear benchmark compare realized cost to a named strong baseline, not unknown global optimum. Proposed effect target: e.g. .05 normalized cost units or an application-motivated noninferiority margin with measured compute/parameter saving; select before reporting. Use appropriately directed paired confidence intervals and Holm if multiple formal tests. Guard against worse instability, constraints, or worst-goal costs with tolerances fixed before reporting. All failed synthesis/rollouts counted; no favorable seed replacement. Use an independently maintained physical system early and its held-out conditions after freeze. A success on one diagonal fixture does not establish a method paper.

## 7. Engineering and verification

```text
ControlAwareIdentification/
  README.md, AGENTS.md, pyproject.toml, requirements.lock
  research/{question,prior_art,mathematics,baseline_feasibility,decisions}.md
  src/cai/{systems,tapes,lqr,identification,restricted_models,reference_objectives,metrics,runner,resource}.py
  tests/{test_weight_invariance,test_tied_fixture,test_projection,test_lqr,test_rollout,test_causality,test_stats}.py
  configs/development.yaml
  protocols/{B2_development,B4_proposal}.md
  results/B2/{manifest.json,raw.csv,summary.json,resource_ledger.jsonl,figures/}
```

Use NumPy/SciPy, float64. Pin a common verified LQR module only if actual hash/interface and tests recorded. No GPU. APIs separate `fit(data, allowed_cost, model_class)` from evaluator `true_cost(model, true_plant)`. Never pass true matrices or future observations to fit. `restricted_map(alpha)` is explicit and checked. Test constant-weight equality (including singular counterexample), tied analytic cost/minimizers, projection-vs-restricted LS parity, restricted Gram KKT residual, Riccati sensitivity and PSD, exact moment vs direct cost, optimizer objective/derivative fidelity, rollout cross-time terms, causal data isolation, deterministic rerun, resource and statistics. Use scale-aware float64 checks ~1e-9 on well-conditioned exact identities; finite difference convergence ~1e-5 or justified absolute tolerance, avoid nonsmooth saturation in derivative tests. Preserve failed tests and budget charges.

Required outputs: problem brief, literature matrix, mathematical proof/fixture notebook, complete baseline table and raw costs, feasible deployment-cost analysis, independent simulator pilot/blocker, local-metric accuracy plots, strongest alternative explanation and next decision. No fabricated method results. For plots, distinguish analytic objective curves, development measurements, and reserved reporting outcomes.

## 8. Completion gate and future research limits

- [ ] Closest prior-art review establishes plausible narrow question (or recommends no-go).
- [ ] Weight-invariance and tied-class exact examples independently verified.
- [ ] Strong full/restricted LS and relevant task-aware/direct-control reference evaluated; all adaptations and failures disclosed.
- [ ] Data-estimated geometry diagnostics compared with realized true cost; no oracle training.
- [ ] Justification for restricted class and resource trade-off; classical full model included.
- [ ] Early external development pilot or exact blocker.
- [ ] B0–B2 stop memo and one proposed future protocol, not another mechanism sweep.

The scientific objective is a focused prediction–control approximation result. Do not add continual memory, shared experts, PDE solvers or a new neural architecture to make the result appear more sophisticated. A result that existing control-aware methods solve it is a valid stopping decision. A theoretical result and a method claim require separate evidence; publication is not guaranteed.

## 9. Shared startup execution and stop contract

This file and `PROMPT_B.md` are proposals until supplied as a user directive. Then implement/run only B0–B2, including approved bounded baseline optimization, not B3 candidate training or reporting. Initial **1,800 CPU-seconds** including failures, tests, analysis and declared routine allowance (e.g. 120 s), reserve 300 for verification/report. One worker for this project, one numerical thread, at most two simultaneous scientific workers across A–D; if aggregate coordination unavailable, serialize. CPU-only, no paid services. Proposed process RSS limit 2 GiB, numerical scratch 128 MiB for small linear pilot; measure actual persistent and temporary state separately. Profile and stop if work cannot fit with reserve; do not remove strongest reference to force completion. A future reporting budget (e.g. 7,200 s) requires separate review. No ledger resets.

Follow [the lifecycle](00_RESEARCH_LIFECYCLE.md). Preserve GAUSE and existing work. Share verified general utilities via immutable version; keep B's data and hypotheses separate from A/C/D. Deliver exact paths, source hashes, reproducibility commands, and commit only approved workspace files. Push to a remote only with explicit repository/publication approval. Stop for scientific review before candidate implementation or confirmatory training.
