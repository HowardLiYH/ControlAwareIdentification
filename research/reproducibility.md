# Reproduction and provenance

This is a completed development package, not permission for new science. Reproduction of the same fixtures and frozen cases is distinct from a new stage. Do not reset the ledger, overwrite existing outputs, tune after replay, or generate reserved seeds.

The published repository contains all small raw NPZ tapes and physical trajectories (approximately 4 MB total results), JSON parameters and optimization histories, CSV summaries, plots, executed derivation notebook, source, contracts and failed-attempt logs. Primary papers are linked in prior_art.md; no paper PDFs are redistributed. Gymnasium source is obtained through its pinned distribution; its actual acquired module SHA-256 is in the manifest. The original roadmap PDF was not supplied.

Use Python 3.11 and a dedicated environment. requirements.lock pins the packages and applicable transitive dependencies used on this host; versions are not wheel-content hashes and cross-platform bitwise identity is not promised. The source manifest records OS/architecture, actual imported versions, NumPy numerical backend and content hashes. Code was independently written for this study; no external algorithm implementation was copied. Gymnasium is MIT licensed; NumPy/SciPy are BSD licensed; Matplotlib has its own permissive license. Follow dependency distribution licenses. The project does not assign a new license to the user's supplied contracts.

For a separate full replay, choose a new destination. The preparation script copies source/configs, preserves original evidence, and carries forward the resource ledger and failure logs. It launches no experiment:

```bash
python3 scripts/prepare_reproduction.py /private/tmp/control-aware-b2-replay
cd /private/tmp/control-aware-b2-replay
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python scripts/charge.py --label replay_fixtures -- .venv/bin/python -m pytest -q
.venv/bin/python scripts/charge.py --label replay_preflight -- .venv/bin/python -m cai.runner preflight
.venv/bin/python scripts/charge.py --label replay_linear -- .venv/bin/python -m cai.runner remaining
.venv/bin/python scripts/charge.py --label replay_pendulum -- .venv/bin/python -m cai.pendulum
.venv/bin/python scripts/charge.py --label replay_analysis -- .venv/bin/python scripts/analyze.py
.venv/bin/python scripts/charge.py --label replay_verification -- .venv/bin/python scripts/verify_results.py
.venv/bin/python scripts/charge.py --label replay_notebook -- .venv/bin/python scripts/make_notebook.py
```

The preflight checks the remaining cap using carried-forward CPU. On another host it may stop; do not remove references to pass the gate. The wrapper sets single-thread numerical variables before imports and charges child user+system CPU including failures. The cooperative lock works only for processes using that same workspace parent. A replay on a different host is not evidence of coordinated global resource use.

The first scientific case is executed once during preflight and reused. remaining executes exactly eleven cases. Each condition has two goals, five learned arms and one oracle. The output guards refuse overwrites. The source archive for the failed verifier preserves its C-order copy; use only the repaired verifier for reproduction.

The independent evaluator uses a Schur-complement Riccati calculation and backward cost recursion, unlike the forward-moment primary evaluator. It also checks physical costs from saved trajectories. It replays one complete fit with the original array memory order. Source/config hashes lock the final computational implementation; this is not an external preregistration or a claim that a Git commit existed before data collection. Configuration was written before fitting, and no scientific method or seed was changed after outcomes.

To verify the published package without rerunning experiments, compare every file listed in results/B2/checksums.json against SHA-256. The checksum file excludes itself and the manifest that references it to avoid circular hashing. The final Git commit identifies the complete review snapshot; its hash is supplied in the handoff message.
