"""Prepare review metadata from completed evidence; no fitting or new experiments."""
import hashlib,importlib.metadata as md,json,pathlib,platform,sys
from packaging.requirements import Requirement
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[1]; OUT=ROOT/'results/B2'
def write(p,s): (ROOT/p).write_text(s.rstrip()+'\n' if p.endswith('.md') else s)
def dump(p,obj): write(p,json.dumps(obj,indent=2,sort_keys=True)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

# Preserve the exact failed verifier implementation and remove only machine-local paths from logs.
archive=ROOT/'scripts/archive'; archive.mkdir(exist_ok=True)
old=(ROOT/'scripts/verify_results.py').read_text().replace(".copy(order='K')",".copy()")
(archive/'verify_results_v1.py').write_text(old)
for log in (OUT/'logs').glob('*.log'):
    log.write_text(log.read_text().replace(str(ROOT),'<PROJECT_ROOT>'))

pending=['numpy','scipy','matplotlib','gymnasium','pytest','nbformat']; versions={}
while pending:
    name=pending.pop(); dist=md.distribution(name); canonical=dist.metadata['Name']
    if canonical.lower() in versions: continue
    versions[canonical.lower()]={'name':canonical,'version':dist.version}
    for entry in dist.requires or []:
        r=Requirement(entry)
        if r.marker is None or r.marker.evaluate({'extra':''}): pending.append(r.name)
write('requirements.lock','# Exact installed versions for the executed Python 3.11 environment; no wheel hashes.\n'+'\n'.join(f"{v['name']}=={v['version']}" for _,v in sorted(versions.items()))+'\n')
ledger=[json.loads(line) for line in (OUT/'resource_ledger.jsonl').read_text().splitlines()]
total=sum(r['cpu_seconds'] for r in ledger); peak=max(r.get('peak_rss_bytes',0) for r in ledger)
summary=json.loads((OUT/'summary.json').read_text()); verify=json.loads((OUT/'verification.json').read_text()); external=json.loads((OUT/'pendulum.json').read_text())
decision={
 'project':'B','stage':'B0-B2','status':'COMPLETE','hypothesis_status':'MIXED','recommendation':'STOP',
 'current_question':'Under a fixed restricted dynamics class, when does prediction-optimal fitting differ materially from control-oriented fitting, and does estimated task geometry explain it?',
 'closest_prior_art':[
  {'source':'https://proceedings.mlr.press/v139/wagenmaker21a.html','exact_overlap':'model-task Hessian and local approximation','remaining_gap':'restricted-class finite-data uniform analysis not established as novel'},
  {'source':'https://arxiv.org/abs/2204.01464v2','exact_overlap':'value-gradient weighted model loss','remaining_gap':'our fixed-LQR-teacher adaptation is not a new method claim'},
  {'source':'https://cdn.aaai.org/ojs/20758/20758-13-24771-1-2-20220628.pdf','exact_overlap':'direct model-induced control objectives under misspecification','remaining_gap':'no meaningful application restriction identified'}],
 'mathematics':{'established':'prior model-task geometry, value-aware losses and LQR foundations','verified_derivations':'weight invariance, tied counterexample, projection and ridge parity, performance identity, Riccati derivative, local Hessian, rollout cross terms','open_proof_obligation':'uniform finite-data teacher/surrogate error and certified optimizer error; no novelty established'},
 'strongest_baseline':{'method':'B-Full','outcome':summary['linear']['B-Full'],'resource_use':'24 coefficients; actual model 192 bytes, gains 1280 bytes; no justified deployment constraint excludes it','limitations':'four development base plants; fixed ridge; no population superiority claim'},
 'nontrivial_problem_exists':'NO','nontrivial_problem_scope':'no meaningful practical gap under this declared deployment contract; existential mathematical mismatch does exist',
 'candidate_needed':'NO',
 'external_development_check':{'status':'COMPLETE','source_and_version':'Gymnasium 1.2.3 Pendulum-v1','source_sha256':external['pendulum_source_sha256'],'finding_or_blocker':summary['external'],'limitations':'near-upright g=10 only; no global nonlinear optimum or safety guarantee'},
 'verification':{'passed':verify,'failures':['initial package-install sandbox DNS failure, recovered','reconstruct_v1 exact replay failed because verifier changed array memory order; preserved and repaired'],'artifacts':['results/B2/logs','results/B2/verification.json','tests/test_fixtures.py']},
 'resources':{'cpu_charged':total,'cpu_measured_children':total-120,'routine_allowance':120,'cap':1800,'remaining':1800-total,'verification_reserve_remaining_at_stop':300,'peak_rss':peak,'memory_accounting':'research/resources.md','numerical_threads':1,'scientific_workers':1,'aggregate_other_projects':'not observable; no aggregate claim'},
 'claims_supported':['constructed prediction-control mismatch','insufficient .05 normalized headroom in fixed suite','full classical model feasible','local teacher geometry is not true geometry at estimated anchor','simple physical references suffice in near-upright development'],
 'claims_not_supported':['novel algorithm','B3 superiority','global direct optimization','uniform finite-data guarantee','actual deployment memory reduction','confirmatory effect','broad physical transfer'],
 'next_single_hypothesis_and_gate':'Only inactive theory/application review in protocols/B4_review_only.md; no additional execution authorized',
 'source_and_reproduction_paths':['research/REPORT.md','research/mathematics.ipynb','research/prior_art.md','research/reproducibility.md','results/B2/manifest.json'],
 'reporting_runs_executed':0,'B3_candidates_trained':0,
 'publication_destination':'https://github.com/HowardLiYH/ControlAwareIdentification'
}
dump('decision.json',decision)
write('decision.md',f'''# Gate decision — Option B B0–B2 — 2026-12-01

**COMPLETE · MIXED evidence · recommendation: STOP the current method-development branch.**

All authorized literature, derivation, baseline and physical development work is complete. Verification passed after a preserved verifier repair. Scientific promotion fails: the full classical model is feasible, the restriction lacks a demonstrated deployment need, and the declared linear suite has insufficient practical headroom. No B3 training or reporting runs were executed.

- Strongest feasible baseline: full ridge, mean true cost 7.919300923 and mean normalized regret .000527316.
- Restricted LS maximum normalized oracle gap: .018856179, below the prospective .05 preference.
- Direct-teacher best-found cost: 7.919313963; 47/48 starts capped, no global guarantee. Adapted value-gradient and rollout objectives were worse on average, with favorable cases retained.
- Positive mathematics: exact tied counterexample and verified identities. Mixed geometry: accurate local teacher approximation, but nonzero true-anchor gradients and 107/288 negative true-cost changes.
- Physical check: Gymnasium 1.2.3 near-upright Pendulum; classical local/physics fits give nearly identical control cost. No safety or global-optimality claim.
- Charged CPU: **{total:.6f} / 1,800 s**, including 120 s routine allowance and failed work; measured child CPU {total-120:.6f} s. Peak RSS **{peak:,} bytes**. Remaining cap {1800-total:.6f} s; no further stage authorized.
- No actual deployment memory reduction: all model arrays 192 bytes and all linear controller sequences 1,280 bytes; 64 bytes is only a potential packing saving.

Read [the complete report](research/REPORT.md), [machine-readable decision](decision.json), [claims](research/claim_matrix.md), [resources](research/resources.md), [raw results](results/B2/raw.csv), [source manifest](results/B2/manifest.json), and [reproduction commands](research/reproducibility.md).

The single future-question proposal is [inactive](protocols/B4_review_only.md). Separate scientific review is required before any candidate, algorithm change, new restriction, additional benchmark, reporting study or budget increase. Stop at this handoff.
''')
write('README.md',f'''# Control-Relevant Error Geometry — B0–B2 feasibility

**Complete; STOP recommended; awaiting scientific review.** No B3 candidate or B4 reporting run was performed.

Read [the decision](decision.md) and [complete report](research/REPORT.md). The analytic prediction–control mismatch exists, but this pilot does not justify a new method: full ridge is cheap and accurate; the largest restricted-LS oracle gap is .0188562, below the declared .05 headroom preference. Direct estimated-teacher control nearly matches the full model; value-gradient and rollout adaptations are worse on average. Near-upright Pendulum is handled by simple classical models. All positive, negative and mixed findings are retained.

![Development baseline results](results/B2/figures/baseline_costs.png)

The fixed matrix has four independent base plants, 12 coupling conditions, two goals and 144 cost rows. The physical check has 80 episodes per arm. These are exploratory findings, not confirmatory evidence. Direct optimization is best found: 47/48 starts reached their cap. The full model stores 192 bytes; the same dense allocation is used for restricted models. All linear gain sequences store 1,280 bytes.

Charged resources: **{total:.6f} CPU seconds of 1,800**, including 120 s routine allowance, tests, failed work and analysis. Peak RSS {peak:,} bytes. One serial scientific worker, one numerical thread, no paid resources. See the append-only [ledger](results/B2/resource_ledger.jsonl).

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
''')
dump('configs/seed_manifest.json',{'label':'development only, specified by development.json before fitting','linear_base_seeds':[210101,210102,210103,210104],'linear_domains':{'plant':0,'train':1,'heldout_prediction':2,'geometry':3},'fixture_seeds':[210001,210002,210003,210004,210005,210006,210007,210008],'external_train':[210301,210302,210303,210304],'external_control':[210401,210402,210403,210404],'external_prediction':[210501,210502,210503,210504],'external_source_checks':[210601,210602],'external_episode_mapping':'data/evaluation seed * 100 + episode index','reserved_not_generated':['211xxx','212xxx']})

skip={'.git','.venv','.cache','.pytest_cache','__pycache__'}
paths=[p for p in ROOT.rglob('*') if p.is_file() and not any(part in skip for part in p.relative_to(ROOT).parts) and p.name not in ['manifest.json','checksums.json']]
checks={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}
dump('results/B2/checksums.json',checks)
build=np.__config__.show(mode='dicts').get('Build Dependencies',{})
manifest={'label':'completed exploratory package; content hashes, not external preregistration','date':'2026-12-01','python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'dependencies':versions,'numerical_backend':{key:{k:v for k,v in value.items() if k in ['name','version','openblas configuration']} for key,value in build.items()},'source_sha256':{p:h for p,h in checks.items() if p.startswith(('src/','scripts/','tests/'))},'config_sha256':{p:h for p,h in checks.items() if p.startswith('configs/')},'input_contract_sha256':{p:h for p,h in checks.items() if p.startswith('contracts/')},'data_and_outputs_sha256':{p:h for p,h in checks.items() if p.startswith('results/B2/')},'checksums_sha256':sha(OUT/'checksums.json'),'charged_cpu_seconds':total,'routine_allowance_seconds':120,'peak_rss_bytes':peak,'simulator':{'distribution':'gymnasium','version':'1.2.3','license':'MIT','module_sha256':external['pendulum_source_sha256'],'source_url':external['source_url']},'raw_data_license':'locally generated synthetic/simulator observations; no third-party private data','external_code_copied':False,'paper_sources':'research/prior_art.md; retrieved via browser, not locally hashed','git_commit_reference':'The containing Git commit identifies the final package; omitted here to avoid self-reference','log_sanitization':'Only absolute local project prefix replaced with <PROJECT_ROOT>; failure content and CPU records preserved','B3_candidates_trained':0,'reporting_runs_executed':0}
dump('results/B2/manifest.json',manifest)
print(json.dumps({'files_hashed':len(checks),'charged_cpu':total,'peak_rss_bytes':peak,'checksums_sha256':manifest['checksums_sha256']}))

if __name__=='__main__': pass
