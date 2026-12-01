"""Final artifact consistency checks, not another experimental stage."""
import csv,json,pathlib
import nbformat
import numpy as np
from scipy.stats import t
ROOT=pathlib.Path(__file__).resolve().parents[1]; out=ROOT/'results/B2'
rows=list(csv.DictReader((out/'raw.csv').open())); summary=json.loads((out/'summary.json').read_text()); cfg=json.loads((ROOT/'configs/development.json').read_text()); v=json.loads((out/'verification.json').read_text())
assert len(rows)==144
keys={(int(r['seed']),float(r['coupling']),int(r['goal']),r['method']) for r in rows}; assert len(keys)==144
for m,metrics in summary['linear'].items():
    arm=[r for r in rows if r['method']==m]
    for key in ['true_cost','normalized_regret','heldout_prediction_mse_vector']:
        np.testing.assert_allclose(np.mean([float(r[key]) for r in arm]),metrics[key],rtol=1e-13)
for m,c in summary['paired_contrasts'].items():
    effects=[]
    lookup={(int(r['seed']),float(r['coupling']),int(r['goal']),r['method']):float(r['normalized_regret']) for r in rows}
    for s in cfg['plant_seeds']:
        effects.append(np.mean([lookup[(s,b,g,m)]-lookup[(s,b,g,'B-LS')] for b in cfg['couplings'] for g in range(2)]))
    np.testing.assert_allclose(effects,c['plant_effects'],rtol=1e-13)
    mean=sum(effects)/4; sd=(sum((x-mean)**2 for x in effects)/3)**.5
    np.testing.assert_allclose([mean-3.182446305284263*sd/2,mean+3.182446305284263*sd/2],c['descriptive_t95'],rtol=1e-12)
nbformat.validate(nbformat.read(ROOT/'research/mathematics.ipynb',as_version=4))
assert v['linear_rows_reconstructed']==144 and v['external_rows_reconstructed']==240
ledger=[json.loads(x) for x in (out/'resource_ledger.jsonl').read_text().splitlines()]
assert sum(r['cpu_seconds'] for r in ledger)<1500
assert max(r.get('peak_rss_bytes',0) for r in ledger)<2*1024**3
assert v['profile_tracemalloc_peak_bytes']<128*1024**2
for r in rows:
    assert int(r['actual_dense_model_array_bytes'])==192
    assert not str(r['seed']).startswith(('211','212'))
assert len(list(csv.DictReader((out/'pendulum_raw.csv').open())))==240
print('PASS: 144 unique linear rows, 240 external rows, four-unit paired summaries, notebook schema, resource limits, actual-vs-packed memory labels, and unused reserved namespaces.')
