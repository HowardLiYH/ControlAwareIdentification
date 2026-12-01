# Control-Relevant Error Geometry — B0–B2 feasibility

**Complete; STOP recommended; awaiting scientific review.** No B3 candidate or B4 reporting run was performed.

Read [the decision](decision.md) and [complete report](research/REPORT.md). The analytic prediction–control mismatch exists, but this pilot does not justify a new method: full ridge is cheap and accurate; the largest restricted-LS oracle gap is .0188562, below the declared .05 headroom preference. Direct estimated-teacher control nearly matches the full model; value-gradient and rollout adaptations are worse on average. Near-upright Pendulum is handled by simple classical models. All positive, negative and mixed findings are retained.

![Development baseline results](results/B2/figures/baseline_costs.png)

The fixed matrix has four independent base plants, 12 coupling conditions, two goals and 144 cost rows. The physical check has 80 episodes per arm. These are exploratory findings, not confirmatory evidence. Direct optimization is best found: 47/48 starts reached their cap. The full model stores 192 bytes; the same dense allocation is used for restricted models. All linear gain sequences store 1,280 bytes.

Charged resources: **141.416189 CPU seconds of 1,800**, including 120 s routine allowance, tests, failed work and analysis. Peak RSS 144,113,664 bytes. One serial scientific worker, one numerical thread, no paid resources. See the append-only [ledger](results/B2/resource_ledger.jsonl).

| Artifact | Purpose |
|---|---|
| [Start here](README_START_HERE.md), [progress](PROGRESS.md), [decisions](research/decisions.md) | Coordination, completed gates, preserved failures and stop boundary |
| [Question](research/question.md), [prior art](research/prior_art.md) | Hypotheses, information contract, reading depth and exact search log |
| [Derivations](research/mathematics.md), [executed notebook](research/mathematics.ipynb) | B1 mathematics and analytic fixture |
| [Protocol](protocols/B2_development.md), [config](configs/development.json), [seed manifest](configs/seed_manifest.json) | Choices fixed before fitting; no tuning or reserved seeds |
| [Raw linear results](results/B2/raw.csv), [physical results](results/B2/pendulum_raw.csv), [summary](results/B2/summary.json) | Every cost, harm, paired effect and descriptive interval |
| [Verification](results/B2/verification.json), [logs](results/B2/logs), [resources](research/resources.md) | Numerical checks, failed attempt and actual vs theoretical storage |
| [Claim matrix](research/claim_matrix.md), [source/data manifest](results/B2/manifest.json) | Supported and unsupported claims, hashes and environment |
| [Reproduction](research/reproducibility.md), [dependency lock](requirements.lock) | Exact commands; preserve outputs and carry forward ledger |

The original four documents are unchanged in [contracts](contracts/). Methodology, coordination, roadmap and execution authorization have distinct roles. Future roadmap stages are not authorized. The one [inactive future proposal](protocols/B4_review_only.md) requires scientific review. GitHub destination explicitly authorized by the user: [HowardLiYH/ControlAwareIdentification](https://github.com/HowardLiYH/ControlAwareIdentification).
