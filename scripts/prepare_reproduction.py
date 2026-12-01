"""Prepare a separate replay directory; preserve and carry forward the ledger."""
import argparse,pathlib,shutil
ROOT=pathlib.Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(); p.add_argument('destination',type=pathlib.Path); a=p.parse_args(); dest=a.destination.resolve()
if dest.exists(): raise SystemExit('Destination must not exist; refusing overwrite')
dest.mkdir(parents=True)
for name in ['src','tests','scripts','configs','protocols','research','contracts']:
    shutil.copytree(ROOT/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ['AGENTS.md','pyproject.toml','requirements.lock','.gitignore']:
    shutil.copy2(ROOT/name,dest/name)
(dest/'results/B2/figures').mkdir(parents=True)
shutil.copytree(ROOT/'results/B2/logs',dest/'results/B2/logs')
shutil.copy2(ROOT/'results/B2/resource_ledger.jsonl',dest/'results/B2/resource_ledger.jsonl')
print(f'Prepared {dest}; original outputs untouched, prior ledger carried forward. No runs launched.')
