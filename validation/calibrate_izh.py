"""Neural-only calibration; no Isaac or robot success claims.

Example from the extension root:
  python validation/calibrate_izh.py --topologies full ring star chain
"""
from pathlib import Path
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import platform
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modules.izh_neurons import IzhConfig,IzhNeuralCore


def calibrate(topology, *, n=16, duration_ms=5000., h_ms=.2, g_ms=.2, seed=0, dtype=torch.float64):
    if not (h_ms>0 and g_ms>=h_ms and duration_ms>0):
        raise ValueError('require positive duration and 0 < h <= g')
    every=round(g_ms/h_ms)
    steps=round(duration_ms/h_ms)
    if not math.isclose(every*h_ms,g_ms,rel_tol=0,abs_tol=1e-10):
        raise ValueError('this standalone calibration requires integer g/h; use MultiClockCPG for asynchronous clocks')
    if not math.isclose(steps*h_ms,duration_ms,rel_tol=0,abs_tol=1e-8):
        raise ValueError('duration must be an integer number of h steps')
    cfg=IzhConfig(topology=topology,seed=seed)
    core=IzhNeuralCore(cfg,num_envs=n,device='cpu',dtype=dtype)
    core.set_omega(torch.full((n,4),math.tau*3,dtype=dtype))
    pending=torch.zeros((n,8),dtype=torch.int64)
    start=time.perf_counter()
    with torch.no_grad():
        for k in range(steps):
            pending+=core.integrate(h_ms)
            if (k+1)%every==0:
                core.deliver(pending)
                pending.zero_()
    theta,rate,valid=core.phase_readout()
    target=torch.tensor([0.,math.pi,math.pi,0.],dtype=torch.float64)
    errors=torch.atan2(torch.sin(theta-theta[:,:1]-target),torch.cos(theta-theta[:,:1]-target)).abs()/math.tau
    freq=1000/core.period_ms
    return {'scope':'neural-only exploratory calibration; no robot simulation, no 95-percent reliability claim',
            'config':asdict(cfg),'n':n,'seed':seed,'seed_meaning':'torch.Generator seed for voltage initialization; n environments are random initial conditions',
            'duration_ms':duration_ms,'h_ms':h_ms,'g_ms':g_ms,'integration':'endpoint-threshold Heun with exact conductance decay',
            'delivery':'emitted counts delivered at end of each g bin; all local and intermodule synapses',
            'drive_omega_rad_s':math.tau*3,'drive_current_nominal':5.,'drive_current_actual':core.current.tolist(),'dtype':str(dtype),'device':'cpu',
            'wall_seconds':time.perf_counter()-start,'all_states_finite':bool(torch.isfinite(core.v).all()&torch.isfinite(core.u).all()&torch.isfinite(core.syn).all()),
            'fatal_numerical_failures':int(core.numerical_failure.sum()),'valid_modules':int(valid.sum()),'total_modules':n*4,
            'frequency_hz_min':float(freq.min()),'frequency_hz_max':float(freq.max()),
            'relative_trot_phase_max_cycles':float(errors.max()),'relative_trot_phase_mean_cycles':float(errors.mean()),
            'first_environment_burst_counts':core.burst_count[0].tolist(),
            'first_environment_period_ms':core.period_ms[0].tolist(),
            'all_periods_ms':core.period_ms.tolist(),'all_relative_phase_errors_cycles':errors.tolist(),
            'all_spike_counts':core.spike_count.tolist()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--topologies',nargs='+',default=['full'])
    parser.add_argument('--num-envs',type=int,default=16)
    parser.add_argument('--duration-ms',type=float,default=5000.)
    parser.add_argument('--h-ms',type=float,default=.2)
    parser.add_argument('--g-ms',type=float,default=.2)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--dtype',choices=['float32','float64'],default='float64')
    parser.add_argument('--output',type=Path,default=ROOT/'validation'/'izh_calibration.json')
    args=parser.parse_args()
    torch.set_num_threads(1)
    records=[]
    for topology in args.topologies:
        record=calibrate(topology,n=args.num_envs,duration_ms=args.duration_ms,h_ms=args.h_ms,g_ms=args.g_ms,seed=args.seed,dtype=getattr(torch,args.dtype))
        records.append(record)
        print(json.dumps({k:record[k] for k in ['config','wall_seconds','all_states_finite','valid_modules','frequency_hz_min','frequency_hz_max','relative_trot_phase_max_cycles']}),flush=True)
    report={'python':platform.python_version(),'torch':torch.__version__,'torch_threads':torch.get_num_threads(),
            'kernel_sha256':hashlib.sha256((ROOT/'modules'/'izh_neurons.py').read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'records':records}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(args.output)


if __name__=='__main__':main()
