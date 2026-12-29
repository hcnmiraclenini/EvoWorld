"""Replay Profile from local raw data. The generated work and review folders are reusable by Lean/MSE."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import runtime
from runtime import D, ROOT, local
from verify import collect, check_frozen, spec

# Keep the original partitions for the backbone. The CPU pool can be smaller.
generation = dict(Traffic=1, Electricity=1, ETTh1=1, ETTh2=1,
                  PEMS03=4, PEMS08=2, ETTm1=2, ETTm2=2, Weather=3)
review = dict(ETTh1=2, ETTh2=2, ETTm1=4, ETTm2=4, PEMS03=8,
              PEMS08=6, Weather=6, Electricity=12, Traffic=14)
scoring = dict(ETTh1=4, ETTh2=6, ETTm1=4, ETTm2=4, PEMS03=8,
               PEMS08=6, Weather=6, Electricity=12, Traffic=12)
stages = [('generate', generation), ('review', review), ('profile', scoring)]
wide = ('Traffic', 'Electricity')


def launch(run, n, stage, workers, gpu):
    cmd = [sys.executable, '-Bu']
    if stage == 'profile':
        cmd.extend(['score.py', n])
    else:
        cmd.extend(['generate.py', n, stage])
    cmd.extend(['--workers', str(workers)])
    if gpu is not None:
        cmd.append('--cuda')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else gpu,
               CUDA_DEVICE_ORDER='PCI_BUS_ID', PROFILE_RUN=str(run))
    logfile = local(run / 'logs' / f'{n}.{stage}.log')
    with logfile.open('x') as stream:
        p = subprocess.Popen(cmd, cwd=D, env=env, stdout=stream, stderr=subprocess.STDOUT)
    print(f'START {n} {stage} workers={workers} gpu={gpu} pid={p.pid}', flush=True)
    return p


def replay(run, tasks, cpu_budget, gpus):
    t = time.monotonic()
    pending = {n:0 for n in generation if n in tasks}
    active = {}
    errors = []
    while pending or active:
        for n, (p, slots, gpu) in list(active.items()):
            if p.poll() is None:
                continue
            active.pop(n)
            stage = stages[pending[n]][0]
            print(f'END {n} {stage} status={p.returncode} elapsed={time.monotonic()-t:.1f}s', flush=True)
            if p.returncode != 0:
                errors.append(str(run / 'logs' / f'{n}.{stage}.log'))
                pending.pop(n)
            elif pending[n] == len(stages)-1:
                pending.pop(n)
            else:
                pending[n] += 1
        for n,i in list(pending.items()):
            if n in active:
                continue
            stage, costs = stages[i]
            available = cpu_budget - sum(job[1] for job in active.values())
            slots = min(cpu_budget, costs[n])
            if available < slots:
                continue
            gpu = None
            if n in wide and stage == 'generate' and gpus:
                gpu = next((g for g in gpus if g not in {j[2] for j in active.values()}),None)
                if gpu is None:
                    continue
            active[n] = (launch(run, n, stage, slots, gpu), slots, gpu)
        if active:
            time.sleep(1)
    if errors:
        raise RuntimeError('See failed step logs: '+', '.join(errors))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',required=True,help='NEW directory inside the repository. Relative to repository root.')
    ap.add_argument('--tasks',nargs='+',choices=spec,help='By default, run all nine tasks')
    ap.add_argument('--workers',type=int,default=12,help='Upper bound on concurrent CPU workers')
    ap.add_argument('--gpus',default='',help='Comma-separated visible CUDA indices for Traffic and Electricity. Empty uses CPU.')
    args = ap.parse_args()
    tasks = args.tasks or list(spec)
    if not __debug__ or args.workers<1 or len(set(tasks))!=len(tasks):
        ap.error('Use positive workers, unique tasks and a Python without -O')
    gpus = args.gpus.split(',') if args.gpus else []
    if not all(g.isdigit() for g in gpus) or len(set(gpus))!=len(gpus):
        ap.error('CUDA IDs must be unique integers')
    if gpus and 'CUDA_VISIBLE_DEVICES' in os.environ:
        allowed = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
        if not all(int(g)<len(allowed) and allowed[int(g)] for g in gpus):
            ap.error('CUDA index outside CUDA_VISIBLE_DEVICES')
        gpus = [allowed[int(g)] for g in gpus]
    if set(tasks).intersection(wide) and not gpus:
        print('Warning: the archived wide tasks used CUDA. CPU replay may be slower and may differ.',flush=True)
    run = local(args.run)
    if run.exists():
        ap.error('Choose a new run directory, refusing to overwrite '+str(run))
    if not run.parent.is_dir():
        ap.error('The parent of the new run directory must exist')
    check_frozen()
    run.mkdir()
    runtime.RUN = run
    runtime.configure()
    with (run/'execution.json').open('x') as f:
        json.dump(dict(tasks=tasks,workers=args.workers,gpus=gpus,stages=stages),f,indent=2)
    subprocess.run(['g++','-O3','-fPIC','-shared','-march=native','-fopenmp-simd',
                    str(local(D/'score7.cpp')),'-o',str(run/'.runtime/score7.so')],check=True)
    replay(run,tasks,args.workers,gpus)
    collect(run,tasks,save=True)


if __name__=='__main__':
    main()
