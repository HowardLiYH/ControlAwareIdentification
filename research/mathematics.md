# B1 mathematical derivations and limits

Evidence: **Derived and verified; no originality claim.** Executable companion: mathematics.ipynb and tests/test_fixtures.py. Standard perturbation context: [Mania, Tu and Recht (2019)](https://arxiv.org/abs/1902.07826). Model-task geometry already appears in [Wagenmaker et al. (2021), Definition 2.2 and supplement Proposition E.2](https://proceedings.mlr.press/v139/wagenmaker21a.html).

## Objects and information

The distinction is between predicting accurately and choosing a model whose controller acts well on the actual plant. A restricted model may sacrifice prediction in directions that scarcely affect decisions. The restriction itself needs a reason; otherwise the full model remains a natural comparator.

True dynamics are $x_{t+1}=Ax_t+Bu_t+w_t$, with $x_t\in\mathbb R^n$, $u_t\in\mathbb R^m$, fixed unknown $A\in\mathbb R^{n\times n}$ and $B\in\mathbb R^{n\times m}$. Disturbances are independent, zero mean, covariance $W$, and independent of initial state and prior history. B2 has $n=4,m=2,H=20,W=.01I$, and $X_0=E[x_0x_0^\top]=I$.

Put $p=n+m$, $\Theta=[A\ B]$, and $\theta=\operatorname{vec}_F\Theta\in\mathbb R^{np}$, stacking columns. The fixed training tape contains $Z=[z_1,\ldots,z_N]\in\mathbb R^{p\times N}$, $z_i=[x_i;u_i]$, and $Y=[y_1,\ldots,y_N]\in\mathbb R^{n\times N}$. Transitions within a reset are correlated. Four independently drawn base plants, not transitions or coupling levels, are the scientific units.

The learner sees data, costs, coordinates, horizon, initial second moment and declared noise covariance. Only the evaluator sees true $\Theta$ and held-out transitions. The fitted teacher $\widetilde\Theta$ is random before sampling and fixed conditional on a tape; it is not the true plant.

Prediction minimizes $E_{\mathcal D}\|F-\widehat F_\theta\|^2$. Control minimizes $f(\theta)=J_{\Theta}(\kappa(\theta))$ over the restricted class $\mathcal C$. The second is an oracle definition. B-DirectTeacher instead minimizes $\widetilde f(\theta)=J_{\widetilde\Theta}(\kappa(\theta))$, with no true-cost training gradients.

## Constant output weighting: exact negative result

Use $W_o\succ0$ for output weight, distinct from disturbance covariance:

$$L_{W_o}(\Theta)=\tfrac12\operatorname{tr}\{W_o(Y-\Theta Z)(Y-\Theta Z)^\top\}.$$

Writing $E=Y-\Theta Z$, the differential is

$$dL=-\tfrac12\operatorname{tr}(W_o\,d\Theta ZE^\top+W_o EZ^\top d\Theta^\top)
=\operatorname{tr}\{[W_o(\Theta ZZ^\top-YZ^\top)]^\top d\Theta\}.$$

The terms coincide because $W_o$ is symmetric, using trace cyclicity and transpose rules. Thus $\nabla L=W_o(\Theta ZZ^\top-YZ^\top)$. Invertibility of $W_o$ cancels it from the stationarity condition:

$$\Theta ZZ^\top=YZ^\top.$$

If $ZZ^\top\succ0$, the unique solution is $\Theta=YZ^\top(ZZ^\top)^{-1}$, implemented by a solve. For any nonzero perturbation $\Delta$, $\operatorname{tr}(W_o\Delta ZZ^\top\Delta^\top)>0$, establishing strict convexity. Weighted and unweighted fits therefore agree even for noisy data.

Requirements: unrestricted coefficients, shared full-row-rank design, constant SPD weight and no differently weighted penalty. For singular $W_o=\operatorname{diag}(1,1,0)$, the last output coefficients are arbitrary. For a design with two identical rows, $(1,0)Z=(0,1)Z$, so coefficients are nonunique. Sample-dependent weights and constrained models are different problems.

## Exact tied-class counterexample

Use one step, true $A=\operatorname{diag}(1.2,.8)$, $B=I$, $X_0=I$, $Q=0$, $R=I$, $Q_f=\operatorname{diag}(100,1)$, and restriction $\widehat A=aI$. For coordinate $i$,

$$u_i^2+q_i(a_ix_i+u_i)^2
=(1+q_i)\left(u_i+\frac{q_i a_i}{1+q_i}x_i\right)^2+
\frac{q_i a_i^2}{1+q_i}x_i^2.$$

The model uses $u_i=-q_i a x_i/(1+q_i)$. Substitute this, subtract the true minimum, and use $E[x_i^2]=1$:

$$\mathcal R(a)=\sum_i\frac{q_i^2}{1+q_i}(a-a_i)^2
=\frac{10000}{101}(a-1.2)^2+\frac12(a-.8)^2.$$

Prediction loss is $(a-1.2)^2+(a-.8)^2$. Its derivative is $4a-4$, giving $a_P=1$. Regret derivative is $2w_1(a-1.2)+2w_2(a-.8)$, giving

$$a_C=\frac{w_1\,1.2+w_2\,.8}{w_1+w_2},\quad (w_1,w_2)=(10000/101,1/2).$$

Both second derivatives are positive. These are unique global minima of these particular scalar quadratics. The notebook prints their values. This proves an existential mismatch in a deliberately favorable fixture, not typical importance or novelty.

## Restricted projection and alignment

Let $\theta=\theta_0+L\alpha$, with $L\in\mathbb R^{d\times k}$ full column rank. Here $d=24,k=16,\theta_0=0$, and $L$ selects the two diagonal $2\times2$ blocks of $A$ and all of $B$.

For $G\succeq0$, $q(\alpha)=\tfrac12r^\top Gr$, $r=\theta_0+L\alpha-\widetilde\theta$, has

$$\nabla q=L^\top Gr,\qquad\nabla^2q=L^\top GL.$$

Convexity makes zero gradient necessary and sufficient. If $L^\top GL\succ0$, the unique solution satisfies

$$L^\top GL\alpha=L^\top G(\widetilde\theta-\theta_0).$$

A prediction solution $\alpha_P$ also minimizes the task quadratic iff $L^\top G_C(\theta_0+L\alpha_P-\widetilde\theta)=0$. This compares quadratics, not nonlinear true control objectives. If the reference belongs to the class and both restricted Grams are positive definite, both recover it. A singular Gram requires an explicit nonuniqueness convention.

Stack $y=(y_1^\top,\ldots,y_N^\top)^\top$ and design blocks $D_i=z_i^\top\otimes I_n$. Then $G_P=D^\top D/N=(ZZ^\top/N)\otimes I_n$. At unrestricted OLS, $D^\top(D\widetilde\theta-y)=0$. Expanding the squared loss cancels the cross term:

$$\frac{\|D\theta-y\|^2}{2N}
=\frac{\|D\widetilde\theta-y\|^2}{2N}
+\tfrac12(\theta-\widetilde\theta)^\top G_P(\theta-\widetilde\theta).$$

Thus prediction projection equals restricted LS. For ridge loss $\|D\theta-y\|^2/N+\lambda\|\theta\|^2$, the corresponding metric around the full ridge solution is $G_P+\lambda I$. Using only $G_P$ around a ridge anchor changes the objective. Both identities are tested.

## LQR and performance identity

Assume $Q,Q_f\succeq0,R\succ0$ and signed action $u_t=K_tx_t$. Set $P_H=Q_f$. Complete the square in

$$x^\top Qx+u^\top Ru+E[(Ax+Bu+w)^\top P_{t+1}(Ax+Bu+w)].$$

Conditional zero mean removes the cross terms involving $w$. The remaining noise term $\operatorname{tr}(P_{t+1}W)$ does not depend on $u$. With $M_t=R+B^\top P_{t+1}B\succ0$,

$$K_t=-M_t^{-1}B^\top P_{t+1}A,$$
$$P_t=Q+K_t^\top RK_t+(A+BK_t)^\top P_{t+1}(A+BK_t).$$

For another gain sequence $K$, the Bellman residual against true optimal value $V_t^*(x)=x^\top P_t^*x+c_t^*$ is

$$\ell(x,K_tx)+E[V_{t+1}^*(x_{t+1})\mid x]-V_t^*(x)
=x^\top(K_t-K_t^*)^\top M_t^*(K_t-K_t^*)x.$$

Summing and taking expectations telescopes the value terms. Therefore

$$J_\Theta(K)-J_\Theta(K^*)=
\sum_t\operatorname{tr}\{(K_t-K_t^*)^\top M_t^*(K_t-K_t^*)X_t^K\}.$$

Here $X_t^K=E[x_tx_t^\top]$ is a second moment, not necessarily a covariance. It obeys

$$X_{t+1}^K=(A+BK_t)X_t^K(A+BK_t)^\top+W.$$

For nonzero initial mean, include its outer product in $X_0$. Cross terms vanish by conditional zero mean of the disturbance. Verification uses stacked open-loop optimization, deterministic basis-impulse costs, and independent backward evaluation. Finite-horizon solvability is not an infinite-horizon stability or nonlinear safety certificate.

## Riccati sensitivities and local task geometry

Vary $(A,B)$ while holding costs fixed. Differentiate $M_tK_t+B^\top P_{t+1}A=0$. Writing $P=P_{t+1}$,

$$dM_t=dB^\top PB+B^\top(dP)B+B^\top P\,dB,$$
$$M_t\,dK_t=-(dM_t)K_t-dB^\top PA-B^\top(dP)A-B^\top P\,dA.$$

In the value recursion, the $dK_t$ terms cancel by optimality $RK_t+B^\top P(A+BK_t)=0$. Let $C=A+BK_t$, $E=dA+dBK_t$:

$$dP_t=C^\top(dP_{t+1})C+E^\top PC+C^\top PE,\qquad dP_H=0.$$

This gives $D_t=\partial\operatorname{vec}_F K_t/\partial\theta^\top\in\mathbb R^{mn\times d}$. At the teacher optimum, the gain error is $\operatorname{mat}(D_t\delta)+O(\|\delta\|^2)$. The moment perturbation contributes at least third order because gain error appears twice in the performance identity. Using $\operatorname{tr}(E^\top MEX)=\operatorname{vec}(E)^\top(X\otimes M)\operatorname{vec}(E)$,

$$\widetilde f(\widetilde\theta+\delta)-\widetilde f(\widetilde\theta)
=\tfrac12\delta^\top G_C\delta+O(\|\delta\|^3),$$
$$G_C=2\sum_t D_t^\top(\widetilde X_t\otimes\widetilde M_t)D_t\succeq0.$$

PSD follows termwise from $\widetilde X_t\succeq0,\widetilde M_t\succ0$. Uniform remainder control needs a bounded region, bounded derivatives, and conditioning assumptions. Positive $R$ gives pointwise invertibility, not a useful global approximation over arbitrary model parameters.

For true cost at the estimated anchor, however,

$$f(\widetilde\theta+\delta)-f(\widetilde\theta)
=\nabla f(\widetilde\theta)^\top\delta+
\tfrac12\delta^\top\nabla^2f(\widetilde\theta)\delta+O(\|\delta\|^3).$$

The gradient need not vanish, and this Hessian need not be $G_C$. A nonnegative plug-in quadratic cannot explain negative signed changes caused by the first-order term. Diagnostics distinguish teacher geometry, true-optimum geometry, and true directional changes at the estimated anchor. No control-metric projection candidate is fitted.

## Conditional transfer bound and open obligations

Suppose $\sup_{\mathcal C}|f-\widetilde f|\le\varepsilon$ and $\widetilde f(\widehat\theta)\le\inf_{\mathcal C}\widetilde f+\xi$. For any $\eta>0$, choose $\theta_\eta$ with $f(\theta_\eta)\le\inf_{\mathcal C}f+\eta$. Then

$$f(\widehat\theta)\le\widetilde f(\widehat\theta)+\varepsilon
\le\widetilde f(\theta_\eta)+\xi+\varepsilon
\le f(\theta_\eta)+2\varepsilon+\xi
\le\inf_{\mathcal C}f+\eta+2\varepsilon+\xi.$$

Let $\eta\downarrow0$. The excess true cost is at most $2\varepsilon+\xi$. This elementary bound supplies neither $\varepsilon$ nor $\xi$. Best-found L-BFGS-B values do not certify global suboptimality. Finite-data teacher error, excitation, misspecification distance, metric error and uniform Taylor bounds remain unproved in this project.

## Rollout cross-time terms

With common fixed actions, equal initial states, and a local linearized recurrence $\Delta x_{t+1}=A_t\Delta x_t+e_{t+1}$, substitution gives

$$\Delta x_H=\sum_{i=1}^H\Phi(H,i)e_i,\quad
\Phi(H,i)=A_{H-1}\cdots A_i,\quad\Phi(H,H)=I.$$

Squaring in the terminal metric yields

$$\Delta x_H^\top Q_f\Delta x_H
=\sum_{i=1}^H\sum_{j=1}^H e_i^\top\Phi(H,i)^\top Q_f\Phi(H,j)e_j.$$

Removing cross-time terms requires explicit orthogonality assumptions or an inequality instead of equality. Scalar $A=1,H=2$: residuals $(1,1)$ give 4, while the diagonal-only sum is 2; residuals $(1,-1)$ give 0 versus 2. Reinforcement and cancellation both matter.

For nonlinear systems this is first order along a specified common-input trajectory with bounded local second derivatives controlling the remainder. Different feedback controllers add $B_t\Delta u_t$ and change visitation. An open-loop prediction loss is not closed-loop regret.

## Clean review statements

1. Constant SPD output weighting leaves unrestricted full-rank unregularized LS unchanged.
2. The tied fixture proves prediction and control minimizers can differ, under explicit constructed assumptions.
3. Restricted quadratic minimizers agree exactly when the prediction residual satisfies task-metric first-order optimality.
4. The teacher task Hessian is local to the teacher optimum; true cost at an estimated anchor generally includes a nonzero linear term.
5. Uniform surrogate error and certified optimization error imply the conditional $2\varepsilon+\xi$ bound. Neither is certified here.

The key takeaway is that valid local geometry alone does not justify a new estimator or a practical model-reduction claim.
