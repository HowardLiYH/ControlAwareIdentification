# Gate decision — Option B B0–B2 — 2026-12-01

**COMPLETE · MIXED evidence · recommendation: STOP the current method-development branch.**

All authorized literature, derivation, baseline and physical development work is complete. Verification passed after a preserved verifier repair. Scientific promotion fails: the full classical model is feasible, the restriction lacks a demonstrated deployment need, and the declared linear suite has insufficient practical headroom. No B3 training or reporting runs were executed.

- Strongest feasible baseline: full ridge, mean true cost 7.919300923 and mean normalized regret .000527316.
- Restricted LS maximum normalized oracle gap: .018856179, below the prospective .05 preference.
- Direct-teacher best-found cost: 7.919313963; 47/48 starts capped, no global guarantee. Adapted value-gradient and rollout objectives were worse on average, with favorable cases retained.
- Positive mathematics: exact tied counterexample and verified identities. Mixed geometry: accurate local teacher approximation, but nonzero true-anchor gradients and 107/288 negative true-cost changes.
- Physical check: Gymnasium 1.2.3 near-upright Pendulum; classical local/physics fits give nearly identical control cost. No safety or global-optimality claim.
- Charged CPU: **141.416189 / 1,800 s**, including 120 s routine allowance and failed work; measured child CPU 21.416189 s. Peak RSS **144,113,664 bytes**. Remaining cap 1658.583811 s; no further stage authorized.
- No actual deployment memory reduction: all model arrays 192 bytes and all linear controller sequences 1,280 bytes; 64 bytes is only a potential packing saving.

Read [the complete report](research/REPORT.md), [machine-readable decision](decision.json), [claims](research/claim_matrix.md), [resources](research/resources.md), [raw results](results/B2/raw.csv), [source manifest](results/B2/manifest.json), and [reproduction commands](research/reproducibility.md).

The single future-question proposal is [inactive](protocols/B4_review_only.md). Separate scientific review is required before any candidate, algorithm change, new restriction, additional benchmark, reporting study or budget increase. Stop at this handoff.
