"""Serial child-process CPU/RSS accounting, append-only, including failures."""
import argparse, datetime, fcntl, json, os, pathlib, resource, subprocess, sys, time

ROOT=pathlib.Path(__file__).resolve().parents[1]
LEDGER=ROOT/'results/B2/resource_ledger.jsonl'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--label',required=True); p.add_argument('--reserve',type=float,default=300); p.add_argument('command',nargs=argparse.REMAINDER); a=p.parse_args()
    with open(ROOT.parent/'.research_scientific.lock','a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not LEDGER.exists():
            LEDGER.write_text(json.dumps({'label':'routine_allowance','cpu_seconds':120.0,'kind':'declared allowance, not measured','scope':'setup, downloads, shell/file/Git work and report editing'})+'\n')
        prior=sum(json.loads(s)['cpu_seconds'] for s in LEDGER.read_text().splitlines())
        remaining=1800-prior-a.reserve
        if remaining<=0: raise SystemExit('CPU reserve gate blocks launch')
        env=os.environ.copy()
        for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']: env[k]='1'
        env['PYTHONPATH']=str(ROOT/'src'); env['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib'); env['MPLBACKEND']='Agg'
        command=a.command[1:] if a.command[:1]==['--'] else a.command
        def limits():
            resource.setrlimit(resource.RLIMIT_CPU,(max(1,int(remaining)),max(2,int(remaining)+1)))
        start=time.monotonic(); before=resource.getrusage(resource.RUSAGE_CHILDREN)
        log=ROOT/f'results/B2/logs/{a.label}.log'
        if log.exists(): raise SystemExit('Refusing to overwrite attempt log')
        with log.open('w') as output:
            proc=subprocess.run(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,preexec_fn=limits)
        after=resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
        record={'label':a.label,'command':command,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cpu_seconds':cpu,'wall_seconds':time.monotonic()-start,'peak_rss_bytes':after.ru_maxrss if sys.platform=='darwin' else after.ru_maxrss*1024,'exit_code':proc.returncode,'charged_total':prior+cpu,'numerical_threads':1,'worker_processes':1,'log':str(log.relative_to(ROOT))}
        with LEDGER.open('a') as out: out.write(json.dumps(record)+'\n')
        print(json.dumps(record)); print(log.read_text()[-7000:]); sys.exit(proc.returncode)

if __name__=='__main__': main()
