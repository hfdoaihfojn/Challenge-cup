"""
定位避障仿真 -- EAPF 方法 (增强人工势场法)
引力 + 衰减斥力 + 切向绕行力
碰撞: loadURDF (硬碰撞, 碰到即坠毁)

用法:
    conda activate drones
    cd D:\gym-pybullet-drones
    python d:/挑战杯/第一次任务交付成品/obstacle_avoidance_eapf.py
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

OUTPUT_DIR = r"d:\挑战杯\第一次任务交付成品\eapf_results"
NUM_DRONES = 3; NUM_CAV = 3
SIM_DURATION_SEC = 30; CTRL_FREQ = 48

# 公共参数 (与APF相同)
XI = 3.0; ETA = 5.0; Q_STAR = 1.5; V_MAX = 3.0  # Q_STAR=1.5 更大检测范围
# 特有参数
TANGENT_GAIN = 1.0

INIT_XYZS  = np.array([[-2,-2,1.0],[-2,1.8,1.0],[ 2,-2,1.2]])
TARGET_POS = np.array([[ 2, 2,1.5],[ 2,-2,1.5],[-2, 2,1.3]])
INIT_RPYS  = np.zeros((NUM_DRONES,3))

# ---- 障碍物 ----
# UAV静态 (飞行高度z≈1.3): 硬碰撞, 碰到即坠毁
UAV_STATIC  = [[ 0.0, 0.0, 1.3, 0.4, 'cube']]  # 中心柱, 三架UAV十字交叉点
# UAV动态: 降低频率(0.25Hz)让UAV有反应时间
UAV_DYNAMIC = [[ 0.0,-0.3, 1.3, 0.35, 0, 0.5, 0.25]]
# CAV静态 (地面, CAV巡逻区域内)
CAV_STATIC  = [[ 0.0, 0.0, 0.4, 0.5, 'cube'],    # 中心
               [ 1.5,-1.0, 0.4, 0.4, 'cube'],    # 右下
               [-1.0, 1.5, 0.4, 0.4, 'cube']]    # 左上
# CAV动态
CAV_DYNAMIC = [[ 0.5, 0.5, 0.4, 0.4, 1, 0.6, 0.3]]

ALL_STATIC  = UAV_STATIC + CAV_STATIC
ALL_DYNAMIC = UAV_DYNAMIC + CAV_DYNAMIC

# CAV初始位置和巡逻区域
CAV_INIT  = np.array([[ 2.0, 2.0,0.5],[-2.0, 2.0,0.5],[-2.0,-2.0,0.5]])
CAV_PATROL_BOUNDS = [-2.5, 2.5, -2.5, 2.5]  # [xmin, xmax, ymin, ymax]

# ============================================================================
def compute_avoidance(cp, cv, target, static_obs, dyn_obs, cavs):
    """增强APF: 引力 + 衰减斥力 + 切向力"""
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

        # 经典APF斥力
        gr = ETA*(1.0/Q_STAR - 1.0/r)/(r*r)
        cl = max(0, 1 - r/Q_STAR)
        fr_mag = -gr*(0.1 + cl*0.3)  # 负号: gr<0 时斥力才远离障碍物
        fr = fr_mag*e_dir

        # 切向力
        to_tgt = target - cp
        crz = to_tgt[0]*e[1] - to_tgt[1]*e[0]
        txy = np.array([-e_dir[1], e_dir[0]]) if crz <= 0 else np.array([e_dir[1], -e_dir[0]])
        ft_xy = txy*fr_mag*TANGENT_GAIN

        vo[:2] += fr[:2]+ft_xy; vo[2] += fr[2]

    # 地面回避
    vg = np.zeros(3)
    if cp[2] < 0.5:   vg[2] = (0.5-cp[2])*5.0
    elif cp[2] < 0.8: vg[2] = (0.8-cp[2])*2.0

    vd = va+vo+vg
    vxy = vd[:2]; sp = np.linalg.norm(vxy)
    if sp > V_MAX*0.5: vxy = vxy/sp*(V_MAX*0.5)
    vz = np.clip(vd[2],-0.5,V_MAX*0.5)
    if cp[2] < 0.8: vz = 0.8
    return np.array([vxy[0],vxy[1],vz])

# ============================================================================
def cav_apf(cp, tp, static_obs, other_cavs):
    """CAV的APF导航"""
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
    """随机巡逻CAV: 随机航点 + EAPF避障(带切向力)"""
    if wps is None:
        wps = [np.array([cp_[i][0], cp_[i][1], 0.5]) for i in range(NUM_CAV)]
    xmin, xmax, ymin, ymax = CAV_PATROL_BOUNDS

    # CAV静态+动态障碍物
    ca = [np.array([x,y,z]) for x,y,z,_,_ in CAV_STATIC]
    if dyn_cav_obs is not None: ca.append(dyn_cav_obs)

    for i in range(NUM_CAV):
        wp = wps[i]
        dist = np.linalg.norm(cp_[i] - wp)
        if dist < 0.5:
            # 生成新随机航点
            wp = np.array([np.random.uniform(xmin,xmax),
                          np.random.uniform(ymin,ymax), 0.5])
            wps[i] = wp
        oc = [cp_[j] for j in range(NUM_CAV) if j!=i]
        # CAV也使用EAPF(带切向力), 而非经典APF
        dyn_list = [dyn_cav_obs] if dyn_cav_obs is not None else []
        vd = compute_avoidance(cp_[i], cv_[i], wp, CAV_STATIC, dyn_list, oc)
        np_ = cp_[i]+vd*dt; np_[2] = 0.5
        p.resetBasePositionAndOrientation(ids[i],np_,[0,0,0,1],physicsClientId=cid)
        cp_[i] = np.array(np_); cv_[i] = vd
    return cp_,cv_,wps

# ============================================================================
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
            np_=[cfg['sx']+off,cfg['sy'],cfg['z']]
            v_ =[cfg['amp']*2*np.pi*cfg['freq']*np.cos(2*np.pi*cfg['freq']*t),0,0]
        else:
            np_=[cfg['sx'],cfg['sy']+off,cfg['z']]
            v_ =[0,cfg['amp']*2*np.pi*cfg['freq']*np.cos(2*np.pi*cfg['freq']*t),0]
        p.resetBasePositionAndOrientation(bid,np_,[0,0,0,1],physicsClientId=cid)
        pos.append(np.array(np_)); vel.append(np.array(v_))
    return pos,vel

# ============================================================================
def run(gui=True,record_video=False):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    env = CtrlAviary(drone_model=DroneModel.CF2X,num_drones=NUM_DRONES,
                     initial_xyzs=INIT_XYZS,initial_rpys=INIT_RPYS,
                     physics=Physics.PYB,pyb_freq=240,ctrl_freq=CTRL_FREQ,
                     gui=gui,record=record_video,obstacles=False,user_debug_gui=False)
    cid = env.getPyBulletClient()
    p.setAdditionalSearchPath(pybullet_data.getDataPath(),physicsClientId=cid)
    obs,_ = env.reset()

    # 创建障碍物 (loadURDF, 硬碰撞)
    sids=[]; dids=[]; cids_=[]
    for x,y,z,s,_ in UAV_STATIC:
        bid = p.loadURDF("cube_no_rotation.urdf",[x,y,z],[0,0,0,1],
                         globalScaling=s,physicsClientId=cid)
        p.changeVisualShape(bid,-1,rgbaColor=[1,0.1,0.1,1],physicsClientId=cid)
        sids.append(bid)
    for x,y,z,s,_ in CAV_STATIC:
        bid = p.loadURDF("cube_no_rotation.urdf",[x,y,z],[0,0,0,1],
                         globalScaling=s,physicsClientId=cid)
        p.changeVisualShape(bid,-1,rgbaColor=[1,0.5,0.1,1],physicsClientId=cid)
        sids.append(bid)
    for x,y,z,s,ax,amp,freq in ALL_DYNAMIC:
        bid = p.loadURDF("sphere2.urdf",[x,y,z],[0,0,0,1],
                         globalScaling=s,physicsClientId=cid)
        p.changeVisualShape(bid,-1,rgbaColor=[0.2,0.2,0.8,0.9],physicsClientId=cid)
        dids.append(bid)
    # CAV (纯视觉, 无碰撞)
    for x,y,z in CAV_INIT:
        v = p.createVisualShape(p.GEOM_BOX,halfExtents=[0.4,0.4,0.2],
                                rgbaColor=[1,0.4,0,1],physicsClientId=cid)
        cids_.append(p.createMultiBody(0,-1,v,[x,y,z],physicsClientId=cid))
    # 目标标记
    tc = [[0.1,0.4,1,0.6],[1,0.5,0.1,0.6],[0.1,0.8,0.2,0.6]]
    for i in range(NUM_DRONES):
        v=p.createVisualShape(p.GEOM_SPHERE,radius=0.5,rgbaColor=tc[i],physicsClientId=cid)
        p.createMultiBody(0,-1,v,TARGET_POS[i],physicsClientId=cid)

    ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(NUM_DRONES)]
    TS = int(SIM_DURATION_SEC*CTRL_FREQ)
    lp=np.zeros((NUM_DRONES,TS,3)); lv=np.zeros((NUM_DRONES,TS,3))
    lmd=np.zeros((NUM_DRONES,TS)); ldd=np.zeros((NUM_DRONES,TS))
    ldp=np.zeros((len(dids),TS,3)); lcp=np.zeros((NUM_CAV,TS,3))
    cp_=CAV_INIT.copy().astype(float); cv_=np.zeros((NUM_CAV,3))
    wps = [np.array([cp_[i][0],cp_[i][1],0.5]) for i in range(NUM_CAV)]
    action=np.zeros((NUM_DRONES,4)); START=time.time()
    arrived=np.zeros(NUM_DRONES,bool); HS=int(2.0*CTRL_FREQ)
    np.random.seed(42)

    print(f"[EAPF] 开始仿真, {SIM_DURATION_SEC}秒, {TS}步...",flush=True)
    for step in range(TS):
        st=step/CTRL_FREQ
        dp_,dv_=update_dyn_obs(cid,dids,st)
        dco = dp_[len(UAV_DYNAMIC)] if len(dp_)>len(UAV_DYNAMIC) else None
        cp_,cv_,wps = update_cavs(cid,cids_,cp_,cv_,1.0/CTRL_FREQ,dco,wps)
        ap=obs[:,0:3].copy(); av=obs[:,10:13].copy()
        if step<HS:
            for i in range(NUM_DRONES):
                action[i,:],_,_=ctrl[i].computeControlFromState(env.CTRL_TIMESTEP,obs[i],INIT_XYZS[i],np.zeros(3))
            obs,_,_,_,_=env.step(action); continue
        for i in range(NUM_DRONES):
            cp=ap[i]; cv=av[i]
            if np.linalg.norm(cp-TARGET_POS[i])<0.5: arrived[i]=True
            if arrived[i]: tp=TARGET_POS[i].copy()
            else:
                vd=compute_avoidance(cp,cv,TARGET_POS[i],ALL_STATIC,dp_,cp_)
                spd=np.linalg.norm(vd)
                if spd>0.01: vd=vd/spd*min(spd,0.08)
                tp=cp+vd; tp[2]=max(tp[2],max(TARGET_POS[i][2],1.0))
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
    st_obs = [[x,y,z,0.15,0.5] for x,y,z,_,_ in ALL_STATIC]
    np.savez(os.path.join(OUTPUT_DIR,"eapf_log.npz"),
             pos=lp,vel=lv,min_obs_dist=lmd,min_drone_dist=ldd,
             dyn_obs_pos=ldp,cav_pos=lcp,
             init_xyzs=INIT_XYZS,target_pos=TARGET_POS,
             static_obs=st_obs,dynamic_obs=ALL_DYNAMIC)
    print(f"[EAPF] 到达状态: {arrived}",flush=True)
    plot_traj(lp,ldp,lcp)

def plot_traj(lp,ldp,lcp):
    fig=plt.figure(figsize=(10,8)); ax=fig.add_subplot(111,projection='3d')
    cs=['#1f77b4','#ff7f0e','#2ca02c']
    for i in range(NUM_DRONES):
        ax.plot(lp[i,:,0],lp[i,:,1],lp[i,:,2],color=cs[i],lw=1,label=f'无人机{i+1}')
        ax.scatter(*lp[i,0,:],color=cs[i],marker='o',s=50)
        ax.scatter(*lp[i,-1,:],color=cs[i],marker='s',s=50)
    for x,y,z,s,_ in UAV_STATIC:
        r=s*0.25; u=np.linspace(0,2*np.pi,20); h=s*0.25
        for zv in np.linspace(z-h,z+h,5): ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='red',alpha=0.4,lw=0.5)
    for x,y,z,s,_ in CAV_STATIC:
        r=s*0.25; u=np.linspace(0,2*np.pi,20); h=s*0.25
        for zv in np.linspace(z-h,z+h,5): ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='orange',alpha=0.4,lw=0.5)
    for k in range(ldp.shape[0]): ax.plot(ldp[k,:,0],ldp[k,:,1],ldp[k,:,2],color='blue',alpha=0.4,lw=0.8,ls='--')
    for k in range(lcp.shape[0]): ax.plot(lcp[k,:,0],lcp[k,:,1],lcp[k,:,2],color='green',alpha=0.5,lw=0.8,ls=':',label='地面车' if k==0 else '')
    ax.set_xlabel('X(米)');ax.set_ylabel('Y(米)');ax.set_zlabel('Z(米)')
    ax.set_title('EAPF (增强人工势场法) -- 无人机避障轨迹');ax.legend()
    plt.tight_layout();plt.savefig(os.path.join(OUTPUT_DIR,"eapf_trajectory.png"),dpi=150);plt.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--nogui",action="store_true");ap.add_argument("--record",action="store_true")
    a=ap.parse_args(); run(gui=not a.nogui,record_video=a.record)
