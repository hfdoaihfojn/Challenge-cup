"""
路径重规划仿真 -- 对比基线 (故障后不重分配)
剩余UAV仍飞原固定目标, 故障UAV的目标无人接管 -> 只覆盖2/3目标
与 path_replan.py 对比, 体现重规划的价值 (3/3 vs 2/3)

用法:
    conda activate drones
    cd D:\\gym-pybullet-drones
    python d:/挑战杯/第二次任务交付成品/path_replan_noreplan.py --nogui
"""

import os, sys, time, argparse
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, r"D:\gym-pybullet-drones")
import pybullet as p, pybullet_data
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync

NUM_DRONES = 3; NUM_CAV = 3
SIM_DURATION_SEC = 40; CTRL_FREQ = 48; HOVER_SEC = 2.0
XI = 3.0; ETA = 5.0; Q_STAR = 1.5; V_MAX = 3.0; TANGENT_GAIN = 1.0
ARRIVE_R = 0.5; CRASH_Z = 0.3

INIT_XYZS  = np.array([[-2.5,-2.5,1.2],[-2.0,-2.9,1.2],[-1.5,-2.5,1.2]])
TARGET_POS = np.array([[ 2, 2,1.5],[ 2,-2,1.5],[-2, 2,1.3]])
INIT_RPYS  = np.zeros((NUM_DRONES,3))
UAV_STATIC  = [[-1.0,-0.15, 1.2, 0.7, 'cube']]
UAV_DYNAMIC = [[-1.0,-0.45, 1.2, 0.35, 0, 0.5, 0.25]]
CAV_STATIC  = [[ 0.0, 0.0, 0.4, 0.5, 'cube'],
               [ 1.5,-1.0, 0.4, 0.4, 'cube'],
               [-1.0, 1.5, 0.4, 0.4, 'cube']]
CAV_DYNAMIC = [[ 0.5, 0.5, 0.4, 0.4, 1, 0.6, 0.3]]
ALL_STATIC  = UAV_STATIC + CAV_STATIC
ALL_DYNAMIC = UAV_DYNAMIC + CAV_DYNAMIC
CAV_INIT  = np.array([[ 2.0, 2.0,0.5],[-2.0, 2.0,0.5],[-2.0,-2.0,0.5]])
CAV_PATROL_BOUNDS = [-2.5, 2.5, -2.5, 2.5]
OUTPUT_DIR = r"d:\挑战杯\第二次任务交付成品\noreplan_results"

def compute_avoidance(cp, cv, target, static_obs, dyn_obs, cavs):
    d = target - cp; dist = np.linalg.norm(d)
    va = np.zeros(3)
    if dist > 0.1: va = XI * d
    vo = np.zeros(3)
    all_obs = []
    for sx,sy,sz,_,_ in static_obs: all_obs.append(np.array([sx,sy,sz]))
    for dp in dyn_obs:              all_obs.append(dp.copy())
    for cp_ in cavs:                all_obs.append(cp_.copy())
    for rp in all_obs:
        e = cp - rp; r = np.linalg.norm(e)
        if r < 1e-4 or r > Q_STAR: continue
        e_dir = e / r
        gr = ETA*(1.0/Q_STAR - 1.0/r)/(r*r); cl = max(0, 1 - r/Q_STAR)
        fr_mag = -gr*(0.1 + cl*0.3); fr = fr_mag*e_dir
        to_tgt = target - cp; crz = to_tgt[0]*e[1] - to_tgt[1]*e[0]
        txy = np.array([-e_dir[1], e_dir[0]]) if crz <= 0 else np.array([e_dir[1], -e_dir[0]])
        ft_xy = txy*fr_mag*TANGENT_GAIN
        vo[:2] += fr[:2]+ft_xy; vo[2] += fr[2]
    vg = np.zeros(3)
    if cp[2] < 0.5:   vg[2] = (0.5-cp[2])*5.0
    elif cp[2] < 0.8: vg[2] = (0.8-cp[2])*2.0
    vd = va+vo+vg; vxy = vd[:2]; sp = np.linalg.norm(vxy)
    if sp > V_MAX*0.5: vxy = vxy/sp*(V_MAX*0.5)
    vz = np.clip(vd[2],-0.5,V_MAX*0.5)
    if cp[2] < 0.8: vz = 0.8
    return np.array([vxy[0],vxy[1],vz])

def cav_apf(cp, tp, static_obs, other_cavs):
    d = tp-cp; dist = np.linalg.norm(d)
    va = np.zeros(3)
    if dist > 0.3: va = XI*0.5*d*min(1,V_MAX*0.5/(XI*0.5*dist))
    vr = np.zeros(3)
    for rp in list(static_obs)+list(other_cavs):
        e = cp-rp; r = np.linalg.norm(e)
        if r < 1e-4 or r > Q_STAR: continue
        gr = ETA*(1.0/Q_STAR-1.0/r)/(r*r); cl = max(0,1-r/Q_STAR)
        vr -= gr*e/r*(0.1+cl*0.3)
    vd = va+vr; sp = np.linalg.norm(vd)
    if sp > V_MAX*0.5: vd = vd/sp*(V_MAX*0.5)
    return vd

def update_cavs(cid, ids, cp_, cv_, dt, dyn_cav_obs=None, wps=None):
    if wps is None: wps = [np.array([cp_[i][0], cp_[i][1], 0.5]) for i in range(NUM_CAV)]
    xmin, xmax, ymin, ymax = CAV_PATROL_BOUNDS
    ca = [np.array([x,y,z]) for x,y,z,_,_ in CAV_STATIC]
    if dyn_cav_obs is not None: ca.append(dyn_cav_obs)
    for i in range(NUM_CAV):
        if np.linalg.norm(cp_[i]-wps[i]) < 0.5:
            wps[i] = np.array([np.random.uniform(xmin,xmax),np.random.uniform(ymin,ymax),0.5])
        oc = [cp_[j] for j in range(NUM_CAV) if j!=i]
        vd = cav_apf(cp_[i],wps[i],ca,oc)
        np_ = cp_[i]+vd*dt; np_[2] = 0.5
        p.resetBasePositionAndOrientation(ids[i],np_,[0,0,0,1],physicsClientId=cid)
        cp_[i] = np.array(np_); cv_[i] = vd
    return cp_,cv_,wps

_dyn_cfgs = []
def update_dyn_obs(cid,ids,t):
    global _dyn_cfgs
    if not _dyn_cfgs:
        for x,y,z,s,ax,amp,freq in ALL_DYNAMIC:
            _dyn_cfgs.append({'ax':ax,'amp':amp,'freq':freq,'sx':x,'sy':y,'z':z})
    pos,vel = [],[]
    for bid,cfg in zip(ids,_dyn_cfgs):
        off = cfg['amp']*np.sin(2*np.pi*cfg['freq']*t)
        if cfg['ax']==0:
            np_=[cfg['sx']+off,cfg['sy'],cfg['z']]; v_=[cfg['amp']*2*np.pi*cfg['freq']*np.cos(2*np.pi*cfg['freq']*t),0,0]
        else:
            np_=[cfg['sx'],cfg['sy']+off,cfg['z']]; v_=[0,cfg['amp']*2*np.pi*cfg['freq']*np.cos(2*np.pi*cfg['freq']*t),0]
        p.resetBasePositionAndOrientation(bid,np_,[0,0,0,1],physicsClientId=cid)
        pos.append(np.array(np_)); vel.append(np.array(v_))
    return pos,vel

def check_collision(cid, drone_id, obs_ids):
    for oid in obs_ids:
        if p.getContactPoints(bodyA=drone_id, bodyB=oid, physicsClientId=cid): return True
    return False

def run(gui=True, record_video=False, fail_time=7.0, fail_uav=1):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    env = CtrlAviary(drone_model=DroneModel.CF2X,num_drones=NUM_DRONES,
                     initial_xyzs=INIT_XYZS,initial_rpys=INIT_RPYS,
                     physics=Physics.PYB,pyb_freq=240,ctrl_freq=CTRL_FREQ,
                     gui=gui,record=record_video,obstacles=False,user_debug_gui=False)
    cid = env.getPyBulletClient()
    p.setAdditionalSearchPath(pybullet_data.getDataPath(),physicsClientId=cid)
    obs,_ = env.reset()
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)

    sids=[]; dids=[]; cids_=[]
    for x,y,z,s,_ in UAV_STATIC:
        bid = p.loadURDF("cube_no_rotation.urdf",[x,y,z],[0,0,0,1],globalScaling=s,physicsClientId=cid)
        p.changeVisualShape(bid,-1,rgbaColor=[1,0.1,0.1,1],physicsClientId=cid); sids.append(bid)
    for x,y,z,s,_ in CAV_STATIC:
        bid = p.loadURDF("cube_no_rotation.urdf",[x,y,z],[0,0,0,1],globalScaling=s,physicsClientId=cid)
        p.changeVisualShape(bid,-1,rgbaColor=[1,0.5,0.1,1],physicsClientId=cid); sids.append(bid)
    for x,y,z,s,ax,amp,freq in ALL_DYNAMIC:
        bid = p.loadURDF("sphere2.urdf",[x,y,z],[0,0,0,1],globalScaling=s,physicsClientId=cid)
        p.changeVisualShape(bid,-1,rgbaColor=[0.2,0.2,0.8,0.9],physicsClientId=cid); dids.append(bid)
    for x,y,z in CAV_INIT:
        v = p.createVisualShape(p.GEOM_BOX,halfExtents=[0.4,0.4,0.2],rgbaColor=[1,0.4,0,1],physicsClientId=cid)
        cids_.append(p.createMultiBody(0,-1,v,[x,y,z],physicsClientId=cid))
    tc = [[0.1,0.4,1,0.6],[1,0.5,0.1,0.6],[0.1,0.8,0.2,0.6]]
    for i in range(NUM_DRONES):
        v=p.createVisualShape(p.GEOM_SPHERE,radius=0.5,rgbaColor=tc[i],physicsClientId=cid)
        p.createMultiBody(0,-1,v,TARGET_POS[i],physicsClientId=cid)

    dbg_ids=[]
    if gui:
        for i in range(NUM_DRONES):
            t=p.addUserDebugText(str(i+1), textPosition=[0,0,0.15], textColorRGB=[0,0,0], textSize=2.0,
                                 parentObjectUniqueId=int(env.DRONE_IDS[i]), parentLinkIndex=-1, physicsClientId=cid)
            dbg_ids.append(t)
        for i in range(NUM_DRONES):
            t=p.addUserDebugText(f"GOAL {i+1}", textPosition=TARGET_POS[i]+np.array([0,0,0.6]),
                                 textColorRGB=[0.2,0.2,0.2], textSize=1.5, physicsClientId=cid)
            dbg_ids.append(t)

    ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(NUM_DRONES)]
    TS = int(SIM_DURATION_SEC*CTRL_FREQ)
    lp=np.zeros((NUM_DRONES,TS,3)); lv=np.zeros((NUM_DRONES,TS,3))
    lmd=np.zeros((NUM_DRONES,TS)); ldd=np.zeros((NUM_DRONES,TS))
    ldp=np.zeros((len(dids),TS,3)); lcp=np.zeros((NUM_CAV,TS,3))
    cp_=CAV_INIT.copy().astype(float); cv_=np.zeros((NUM_CAV,3))
    wps = [np.array([cp_[i][0],cp_[i][1],0.5]) for i in range(NUM_CAV)]
    action=np.zeros((NUM_DRONES,4)); START=time.time()
    arrived=np.zeros(NUM_DRONES,bool); crashed=np.zeros(NUM_DRONES,bool)
    failed=np.zeros(NUM_DRONES,bool)
    HS=int(HOVER_SEC*CTRL_FREQ)
    np.random.seed(42)
    fail_triggered=False; fail_time_actual=None
    # 目标覆盖: 哪些目标被任一UAV到达过 (无重分配: 各UAV飞自己的固定目标)
    target_history = np.full((NUM_DRONES,TS), -1)
    for i in range(NUM_DRONES): target_history[i,:] = i  # 固定分配, 始终飞自己的目标

    print(f"[NOREPLAN] 开始仿真, {SIM_DURATION_SEC}秒, 故障UAV={fail_uav+1}@t={fail_time}s (无重分配)",flush=True)
    for step in range(TS):
        st=step/CTRL_FREQ
        dp_,dv_=update_dyn_obs(cid,dids,st)
        dco = dp_[len(UAV_DYNAMIC)] if len(dp_)>len(UAV_DYNAMIC) else None
        cp_,cv_,wps = update_cavs(cid,cids_,cp_,cv_,1.0/CTRL_FREQ,dco,wps)
        ap=obs[:,0:3].copy(); av=obs[:,10:13].copy()

        # 故障触发 (但不重分配!)
        if not fail_triggered and st >= fail_time:
            failed[fail_uav] = True; fail_time_actual = st; fail_triggered = True
            print(f"[NOREPLAN] ⚠ UAV{fail_uav+1} 故障 @t={st:.1f}s (不重分配, 剩余UAV仍飞原目标)",flush=True)
            if gui:
                p.changeVisualShape(int(env.DRONE_IDS[fail_uav]),-1,rgbaColor=[0.5,0.5,0.5,1],physicsClientId=cid)
                p.addUserDebugText(f"UAV{fail_uav+1} FAIL!", textPosition=ap[fail_uav]+np.array([0,0,0.5]),
                                   textColorRGB=[1,0,0], textSize=2.0, physicsClientId=cid)

        if step<HS:
            for i in range(NUM_DRONES):
                action[i,:],_,_=ctrl[i].computeControlFromState(env.CTRL_TIMESTEP,obs[i],INIT_XYZS[i],np.zeros(3))
            obs,_,_,_,_=env.step(action); continue

        for i in range(NUM_DRONES):
            cp=ap[i]; cv=av[i]
            if not crashed[i] and not failed[i] and check_collision(cid, int(env.DRONE_IDS[i]), sids):
                crashed[i]=True; print(f"[NOREPLAN] UAV{i+1} 坠毁 @t={st:.1f}s",flush=True)
            if not crashed[i] and not failed[i] and cp[2] < CRASH_Z:
                crashed[i]=True; print(f"[NOREPLAN] UAV{i+1} 坠地 @t={st:.1f}s",flush=True)
            # 到达检测 (固定目标, 不重分配)
            if not failed[i] and not crashed[i] and not arrived[i]:
                if np.linalg.norm(cp[:2]-TARGET_POS[i,:2]) < ARRIVE_R:
                    arrived[i] = True
                    print(f"[NOREPLAN] UAV{i+1} 到达 GOAL{i+1} @t={st:.1f}s",flush=True)
            # 控制
            if failed[i]:
                tp = cp.copy()
                if cp[2] > 0.05: tp[2] = cp[2] - 0.05
                else: tp[2] = 0.0
            elif crashed[i]:
                tp = cp.copy()
            elif arrived[i]:
                tp = TARGET_POS[i].copy()
            else:
                # 故障UAV的目标无人接管, 剩余UAV仍飞自己的固定目标
                vd = compute_avoidance(cp, cv, TARGET_POS[i], ALL_STATIC, dp_, cp_)
                spd = np.linalg.norm(vd)
                if spd > 0.01: vd = vd/spd*min(spd,0.15)
                tp = cp + vd; tp[2] = max(tp[2], max(TARGET_POS[i][2], 1.0))
            action[i,:],_,_=ctrl[i].computeControlFromState(env.CTRL_TIMESTEP,obs[i],tp,np.zeros(3))
        obs,_,_,_,_=env.step(action)
        for i in range(NUM_DRONES): lp[i,step]=ap[i]; lv[i,step]=av[i]
        for i in range(NUM_DRONES):
            md=float('inf')
            for x,y,z,_,_ in ALL_STATIC: md=min(md,np.linalg.norm(ap[i]-np.array([x,y,z])))
            for d__ in dp_: md=min(md,np.linalg.norm(ap[i]-d__))
            for c__ in cp_: md=min(md,np.linalg.norm(ap[i]-c__))
            lmd[i,step]=md
            dd_=float('inf')
            for j in range(NUM_DRONES):
                if i!=j: dd_=min(dd_,np.linalg.norm(ap[i]-ap[j]))
            ldd[i,step]=dd_
        for k,d__ in enumerate(dp_): ldp[k,step]=d__
        for k,c__ in enumerate(cp_): lcp[k,step]=c__
        if step%(CTRL_FREQ//4)==0: env.render()
        if gui: sync(step,START,env.CTRL_TIMESTEP)
    env.close()

    # 目标覆盖: arrived[i]=True 表示目标i被覆盖 (无重分配下, 故障UAV的arrived=False -> 该目标未覆盖)
    covered = arrived.copy()
    n_covered = int(covered.sum())

    st_obs = [[x,y,z,0.15,0.5] for x,y,z,_,_ in ALL_STATIC]
    np.savez(os.path.join(OUTPUT_DIR,"noreplan_log.npz"),
             pos=lp,vel=lv,min_obs_dist=lmd,min_drone_dist=ldd,
             dyn_obs_pos=ldp,cav_pos=lcp,
             init_xyzs=INIT_XYZS,target_pos=TARGET_POS,
             static_obs=st_obs,dynamic_obs=ALL_DYNAMIC,
             arrived=arrived, crashed=crashed, failed=failed,
             hover_steps=HS, arrive_r=ARRIVE_R, crash_z=CRASH_Z,
             fail_time=fail_time, fail_uav=fail_uav,
             fail_time_actual=fail_time_actual,
             target_history=target_history, covered=covered, n_covered=n_covered)
    print(f"[NOREPLAN] 到达: {arrived.tolist()}  坠毁: {crashed.tolist()}  故障: {failed.tolist()}",flush=True)
    print(f"[NOREPLAN] 目标覆盖: {n_covered}/{NUM_DRONES}  覆盖详情: {covered.tolist()}",flush=True)
    plot_traj(lp,ldp,lcp,failed,fail_time_actual,arrived,covered)

def plot_traj(lp,ldp,lcp,failed,fail_time,arrived,covered):
    fig=plt.figure(figsize=(12,9)); ax=fig.add_subplot(111,projection='3d')
    cs=['#1f77b4','#ff7f0e','#2ca02c']
    fail_step = int(fail_time*CTRL_FREQ) if fail_time else None
    for i in range(NUM_DRONES):
        col = '#888888' if failed[i] else cs[i]
        ls = '--' if failed[i] else '-'
        lbl = f'无人机{i+1}'
        if failed[i]: lbl += ' (故障迫降, 目标无人接管)'
        elif arrived[i]: lbl += ' (到达)'
        ax.plot(lp[i,:,0],lp[i,:,1],lp[i,:,2],color=col,lw=1.3,ls=ls,label=lbl)
        ax.scatter(*lp[i,0,:],color=cs[i],marker='o',s=120,zorder=5,edgecolors='black',linewidths=1.2)
        ax.text(lp[i,0,0],lp[i,0,1],lp[i,0,2]+0.25, str(i+1), color='black', fontsize=13,
                fontweight='bold', ha='center',
                bbox=dict(boxstyle='circle,pad=0.2',fc='white',ec=cs[i],alpha=0.9))
        if failed[i] and fail_step is not None:
            ax.scatter(*lp[i,fail_step,:],color='red',marker='X',s=150,zorder=6,
                       label=f'UAV{i+1}故障点' if i==1 else '')
        n=lp[i].shape[0]; step_arrow=max(1,int(4*CTRL_FREQ))
        for a in range(int(HOVER_SEC*CTRL_FREQ), n-2, step_arrow):
            dx,dy,dz = lp[i,a+2]-lp[i,a]
            if abs(dx)+abs(dy)>0.02:
                ax.quiver(lp[i,a,0],lp[i,a,1],lp[i,a,2],dx,dy,dz,color=col,arrow_length_ratio=0.6,lw=1.3,alpha=0.8)
    for i in range(NUM_DRONES):
        g=TARGET_POS[i]
        ax.scatter(*g,color=cs[i],marker='*',s=220,zorder=5,edgecolors='black',linewidths=0.8)
        cov_tag = '已覆盖' if covered[i] else '未覆盖'
        ax.text(g[0],g[1],g[2]+0.45,f'GOAL {i+1} ({cov_tag})', color='#222', fontsize=10,
                fontweight='bold', ha='center',
                bbox=dict(boxstyle='round,pad=0.25',fc='lightyellow',ec='gray',alpha=0.9))
    for x,y,z,s,_ in UAV_STATIC:
        r=s*0.25; u=np.linspace(0,2*np.pi,20); h=s*0.25
        for zv in np.linspace(z-h,z+h,5): ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='red',alpha=0.4,lw=0.5)
    for x,y,z,s,_ in CAV_STATIC:
        r=s*0.25; u=np.linspace(0,2*np.pi,20); h=s*0.25
        for zv in np.linspace(z-h,z+h,5): ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='orange',alpha=0.4,lw=0.5)
    for k in range(ldp.shape[0]): ax.plot(ldp[k,:,0],ldp[k,:,1],ldp[k,:,2],color='blue',alpha=0.4,lw=0.8,ls='--')
    for k in range(lcp.shape[0]): ax.plot(lcp[k,:,0],lcp[k,:,1],lcp[k,:,2],color='green',alpha=0.5,lw=0.8,ls=':',label='地面车' if k==0 else '')
    ax.set_xlabel('X(米)');ax.set_ylabel('Y(米)');ax.set_zlabel('Z(米)')
    n_cov=int(covered.sum())
    ax.set_title(f'无重规划 (对比基线) — 故障后剩余UAV仍飞原目标\n'
                 f'UAV{int(np.where(failed)[0][0])+1}故障, 其目标无人接管, 仅覆盖 {n_cov}/3 目标')
    ax.legend(loc='upper left', fontsize=8)
    plt.tight_layout();plt.savefig(os.path.join(OUTPUT_DIR,"noreplan_trajectory.png"),dpi=150);plt.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--nogui",action="store_true")
    ap.add_argument("--record",action="store_true")
    ap.add_argument("--fail_time",type=float,default=7.0)
    ap.add_argument("--fail_uav",type=int,default=1)
    a=ap.parse_args()
    run(gui=not a.nogui, record_video=a.record, fail_time=a.fail_time, fail_uav=a.fail_uav)
