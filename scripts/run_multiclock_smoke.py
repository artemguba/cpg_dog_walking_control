"""Untrained diagnostic rollout for Isaac Lab 3; this is not a walking policy."""
from pathlib import Path
import argparse,csv,hashlib,json,math,sys,time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'exts'/'cpg')]
from modules.lab_compat import as_torch

def integer_ratio(duration,step,label):
    ratio=duration/step
    if round(ratio)<1 or not math.isclose(ratio,round(ratio),rel_tol=1e-10,abs_tol=1e-10):
        raise ValueError(f'{label} must be an integer multiple of physics period')
    return round(ratio)

def main():
    from modules.kit_startup import kit_first
    with kit_first(sys.argv[1:]):
        return run_smoke()


def run_smoke():
    try:
        from isaaclab_tasks.utils import add_launcher_args,launch_simulation,load_cfg_from_registry
    except ImportError as exc:
        raise SystemExit('Use the existing Isaac Lab 3 Python environment. No Isaac installation is bundled.') from exc
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',default='MultiClock-CPG-Flat-Unitree-A1-v0')
    parser.add_argument('--num_envs',type=int,default=8)
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--h-ms',type=float,default=.2)
    parser.add_argument('--g-ms',type=float,default=.2)
    parser.add_argument('--topology',choices=['none','chain','ring','star','full'],default='full')
    parser.add_argument('--gain',type=float,default=None,help='Phase gain in s^-1; Izh gain in native conductance units')
    parser.add_argument('--physics-ms',type=float,default=None)
    parser.add_argument('--motor-ms',type=float,default=None)
    parser.add_argument('--posture',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--exteroception',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'smoke')
    add_launcher_args(parser)
    args=parser.parse_args()
    if args.steps<1 or args.num_envs<1:parser.error('steps and num_envs must be positive')
    for name in ['h_ms','g_ms','physics_ms','motor_ms']:
        val=getattr(args,name)
        if val is not None and (not math.isfinite(val) or val<=0):parser.error(name+' must be positive finite')
    from modules.multiclock_registration import register_callback
    register_callback()
    cfg=load_cfg_from_registry(args.task,'env_cfg_entry_point')
    cfg.scene.num_envs=args.num_envs;cfg.seed=args.seed;cfg.debug_vis=False
    cfg.neural_h_s=args.h_ms*.001;cfg.spike_g_s=args.g_ms*.001
    cfg.cpg_topology=args.topology;cfg.cpg_coupling_strength=args.gain
    if args.posture is not None:cfg.enable_reflex_network=args.posture
    if args.exteroception is not None:cfg.enable_exteroception=args.exteroception
    # Preserve policy/motor/sensor periods when a finer physics grid is requested.
    original_policy=cfg.sim.dt*cfg.decimation
    if args.physics_ms is not None:
        cfg.sim.dt=args.physics_ms*.001
        cfg.decimation=integer_ratio(original_policy,cfg.sim.dt,'policy period')
        cfg.sim.render_interval=cfg.decimation
    if args.motor_ms is not None:cfg.motor_update_period_s=args.motor_ms*.001
    integer_ratio(cfg.motor_update_period_s,cfg.sim.dt,'motor period')
    args.output.mkdir(parents=True,exist_ok=True)
    import gymnasium as gym
    import torch
    torch.manual_seed(args.seed)
    status={'status':'initializing','task':args.task,'trained_policy':False,'robot_gait_validated':False,
        'seed':args.seed,'h_s':cfg.neural_h_s,'g_s':cfg.spike_g_s,'physics_s':cfg.sim.dt,
        'policy_s':cfg.sim.dt*cfg.decimation,'motor_s':cfg.motor_update_period_s,'topology':args.topology,
        'backend':cfg.cpg_backend,'gain_requested':args.gain,
        'note':'Readout validity is not gait preservation. Automatic resets are logged explicitly.'}
    manifest=args.output/'summary.json'
    manifest.write_text(json.dumps(status,indent=2),encoding='utf-8')
    env=None;started=time.perf_counter()
    try:
        with launch_simulation(cfg,args):
            try:
                env=gym.make(args.task,cfg=cfg)
                obs,_=env.reset()
                u=env.unwrapped
                status['joint_names']=list(u._robot.joint_names)
                status['body_names']=list(u._robot.body_names)
                status['gain_actual']=u.cpg.coupling_strength
                status['kernel_sha256']=hashlib.sha256((ROOT/'modules'/'multiclock_cpg.py').read_bytes()).hexdigest()
                if u.cpg._izh is not None:
                    from dataclasses import asdict
                    status['izh_config']=asdict(u.cpg._izh.cfg)
                status['contact_sensor_s']=cfg.contact_sensor.update_period
                status['observation_space']=cfg.observation_space
                actions=torch.zeros((args.num_envs,cfg.action_space),device=u.device)
                episodes=torch.zeros(args.num_envs,dtype=torch.int64,device=u.device)
                columns=['step','env','transition_episode','observation_episode','model_s','neural_s','terminated','truncated','after_auto_reset',
                    'reward','readout_valid','vx','vy','yaw_rate']
                columns += [f'phase_{x}_rad' for x in ('FL','FR','RL','RR')]
                columns += [f'contact_{x}' for x in ('FL','FR','RL','RR')]
                fallen=0;valid_rows=0
                with (args.output/'rollout.csv').open('w',newline='',encoding='utf-8') as f:
                    writer=csv.writer(f);writer.writerow(columns)
                    for step in range(args.steps):
                        with torch.inference_mode():obs,reward,terminated,truncated,info=env.step(actions)
                        if not torch.isfinite(obs['policy']).all():raise RuntimeError('Nonfinite policy observations')
                        done=terminated|truncated
                        phase=u.cpg._theta.detach().cpu().tolist()
                        valid=u.cpg.valid.detach().cpu().tolist()
                        velocities=as_torch(u._robot.data.root_lin_vel_b).detach().cpu().tolist()
                        yaw=as_torch(u._robot.data.root_ang_vel_b)[:,2].detach().cpu().tolist()
                        contacts=(torch.linalg.vector_norm(as_torch(u._contact_sensor.data.net_forces_w)[:,u._feet_ids],dim=-1)>1).cpu().tolist()
                        eps=episodes.cpu().tolist();rr=reward.cpu().tolist();tt=terminated.cpu().tolist();tr=truncated.cpu().tolist()
                        for i in range(args.num_envs):
                            writer.writerow([step,i,eps[i],eps[i]+int(tt[i] or tr[i]),(step+1)*u.step_dt,float(u.cpg.clock.ticks[i])*u.cpg.clock.quantum_s,int(tt[i]),int(tr[i]),int(tt[i] or tr[i]),
                                rr[i],int(valid[i]),velocities[i][0],velocities[i][1],yaw[i]]+phase[i]+[int(x) for x in contacts[i]])
                        fallen+=int(terminated.sum());valid_rows+=sum(valid)
                        episodes+=done.to(torch.int64)
                status.update(status='completed_untrained_smoke',steps=args.steps,termination_events=fallen,
                    readout_valid_row_fraction=valid_rows/(args.steps*args.num_envs),
                    physics_apply_count=u._physics_apply_count,
                    expected_physics_apply_count=args.steps*cfg.decimation)
            finally:
                if env is not None:
                    env.close()
                    env=None
    except BaseException as exc:
        status.update(status='failed',error=repr(exc))
        raise
    finally:
        status['wall_seconds']=time.perf_counter()-started
        manifest.write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(json.dumps(status,indent=2))

if __name__=='__main__':main()
