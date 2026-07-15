"""
定位避障仿真 -- EAPF 方法 (增强人工势场法)
引力 + 衰减斥力 + 切向绕行力
碰撞: loadURDF (硬碰撞, 碰到即坠毁) 或 飞行段(t>=2s) 坠地 z<0.3
到达: 飞行段内到目标 XY 距离 < 0.5m (与坠毁解耦)

用法:
    conda activate drones
    cd D:\\gym-pybullet-drones
    # 场景1: 十字交叉 (原始)
    python d:/挑战杯/第一次任务交付成品/obstacle_avoidance_eapf.py --scenario cross
    # 场景2: 狭窄闸门 (经典APF对称鞍点卡死, 体现EAPF先进性)
    python d:/挑战杯/第一次任务交付成品/obstacle_avoidance_eapf.py --scenario trap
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
SIM_DURATION_SEC = 30; CTRL_FREQ = 48
HOVER_SEC = 2.0  # 悬停预热时长 (秒), 预热段贴地不计入坠毁

# 公共参数 (与APF相同)
XI = 3.0; ETA = 5.0; Q_STAR = 1.5; V_MAX = 3.0  # Q_STAR=1.5 更大检测范围
# 特有参数
TANGENT_GAIN = 1.0

# 到达/坠毁阈值
ARRIVE_R = 0.5     # 到目标 XY 距离 < 0.5m 判定到达
CRASH_Z   = 0.3    # 飞行段 z < 0.3 判定坠毁

# ============================================================================
# 场景定义: cross = 原始十字交叉; trap = 狭窄闸门(APF对称鞍点卡死)
SCENARIOS = {
    "cross": {
        "INIT_XYZS":  np.array([[-2,-2,1.0],[-2,1.8,1.0],[ 2,-2,1.2]]),
        "TARGET_POS": np.array([[ 2, 2,1.5],[ 2,-2,1.5],[-2, 2,1.3]]),
        # UAV静态障碍 (飞行高度): 1 个红色中心柱 (硬碰撞)
        "UAV_STATIC":  [[ 0.0, 0.0, 1.3, 0.4, 'cube']],
        # CAV静态 (地面, CAV巡逻区域内)
        "CAV_STATIC":  [[ 0.0, 0.0, 0.4, 0.5, 'cube'],
                        [ 1.5,-1.0, 0.4, 0.4, 'cube'],
                        [-1.0, 1.5, 0.4, 0.4, 'cube']],
    },
    "trap": {
        # 3架UAV几乎正对狭窄闸门飞行 (起终点镜像), 体现经典APF对称鞍点卡死
        "INIT_XYZS":  np.array([[-2.5,-0.5,1.0],[-2.9, 0.0,1.0],[-2.5, 0.5,1.2]]),
        "TARGET_POS": np.array([[ 2.5, 0.6,1.5],[ 2.9, 0.0,1.5],[ 2.5,-0.6,1.3]]),
        # 狭窄闸门: 两根放大红柱(globalScaling 0.8 -> 0.8m立方), 中心间距1.0m
        # 物理缝隙 1.0-0.8 = 0.2m, Crazyflie(臂展0.08m)勉强可穿过;
        # 经典APF缺乏切向绕行力, 在闸口正中两侧斥力对称 -> 振荡/卡死/撞柱;
        # EAPF切向力打破对称, 引导无人机沿柱体侧面滑行穿过 -> 全部安全到达
        "UAV_STATIC":  [[ 0.0, 0.5, 1.3, 0.8, 'cube'],
                        [ 0.0,-0.5, 1.3, 0.8, 'cube']],
        # CAV静态 (地面)
        "CAV_STATIC":  [[ 0.0, 0.0, 0.4, 0.5, 'cube'],
                        [ 1.5,-1.0, 0.4, 0.4, 'cube'],
                        [-1.0, 1.5, 0.4, 0.4, 'cube']],
        # trap场景: CAV限制在目标侧(x>1.5)巡逻, 远离闸门(x=0)与起飞区, 避免干扰狭窄闸门处的UAV
        "CAV_INIT":  np.array([[ 2.2, 2.2,0.5],[ 2.2,-2.2,0.5],[ 2.2, 0.0,0.5]]),
        "CAV_BOUNDS":[1.5,2.5,-2.5,2.5],  # [xmin,xmax,ymin,ymax]  仅目标侧区域
        # trap场景: CAV地面静态障碍物移到目标侧远端, 不放在闸门正下方(0,0)干扰UAV
        "CAV_STATIC":  [[ 1.8, 1.8, 0.4, 0.4, 'cube'],
                        [ 1.8,-1.8, 0.4, 0.4, 'cube'],
                        [ 2.2, 0.0, 0.4, 0.4, 'cube']],
        # trap场景: UAV动态障碍物放在目标侧远端, 不干扰闸门处的UAV (闸门本身已是难点)
        "UAV_DYNAMIC": [[ 1.8, 1.8, 1.3, 0.35, 0, 0.3, 0.25]],
    },
}
# UAV动态 + CAV动态 (cross场景默认; trap场景在SCENARIOS中覆盖)
UAV_DYNAMIC_DEFAULT = [[ 0.0,-0.3, 1.3, 0.35, 0, 0.5, 0.25]]
CAV_DYNAMIC = [[ 0.5, 0.5, 0.4, 0.4, 1, 0.6, 0.3]]
CAV_INIT_DEFAULT  = np.array([[ 2.0, 2.0,0.5],[-2.0, 2.0,0.5],[-2.0,-2.0,0.5]])
CAV_PATROL_BOUNDS_DEFAULT = [-2.5, 2.5, -2.5, 2.5]  # [xmin, xmax, ymin, ymax]
INIT_RPYS  = np.zeros((NUM_DRONES,3))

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
def update_cavs(cid, ids, cp_, cv_, dt, dyn_cav_obs=None, wps=None, cav_static=None, cav_bounds=None):
    """随机巡逻CAV: 随机航点 + EAPF避障(带切向力)"""
    if wps is None:
        wps = [np.array([cp_[i][0], cp_[i][1], 0.5]) for i in range(NUM_CAV)]
    if cav_bounds is None: cav_bounds = CAV_PATROL_BOUNDS_DEFAULT
    xmin, xmax, ymin, ymax = cav_bounds

    if cav_static is None: cav_static = CAV_STATIC
    ca = [np.array([x,y,z]) for x,y,z,_,_ in cav_static]
    if dyn_cav_obs is not None: ca.append(dyn_cav_obs)

    for i in range(NUM_CAV):
        wp = wps[i]
        dist = np.linalg.norm(cp_[i] - wp)
        if dist < 0.5:
            wp = np.array([np.random.uniform(xmin,xmax),
                          np.random.uniform(ymin,ymax), 0.5])
            wps[i] = wp
        oc = [cp_[j] for j in range(NUM_CAV) if j!=i]
        dyn_list = [dyn_cav_obs] if dyn_cav_obs is not None else []
        vd = compute_avoidance(cp_[i], cv_[i], wp, cav_static, dyn_list, oc)
        np_ = cp_[i]+vd*dt; np_[2] = 0.5
        p.resetBasePositionAndOrientation(ids[i],np_,[0,0,0,1],physicsClientId=cid)
        cp_[i] = np.array(np_); cv_[i] = vd
    return cp_,cv_,wps

# ============================================================================
UAV_DYNAMIC = UAV_DYNAMIC_DEFAULT  # 模块全局, run() 中按场景覆盖
_dyn_cfgs = []
def update_dyn_obs(cid,ids,t):
    global _dyn_cfgs
    if not _dyn_cfgs:
        for x,y,z,s,ax,amp,freq in (UAV_DYNAMIC+CAV_DYNAMIC):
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
def check_collision(cid, drone_id, obs_ids):
    """硬碰撞检测: 无人机与任何障碍物接触即坠毁 (落实文档"碰到即坠毁")"""
    for oid in obs_ids:
        if p.getContactPoints(bodyA=drone_id, bodyB=oid, physicsClientId=cid):
            return True
    return False

# ============================================================================
def run(scenario="cross", gui=True, record_video=False):
    global UAV_DYNAMIC, _dyn_cfgs
    scn = SCENARIOS[scenario]
    INIT_XYZS  = scn["INIT_XYZS"]
    TARGET_POS = scn["TARGET_POS"]
    UAV_STATIC = scn["UAV_STATIC"]
    CAV_STATIC = scn["CAV_STATIC"]
    UAV_DYNAMIC = scn.get("UAV_DYNAMIC", UAV_DYNAMIC_DEFAULT)  # 按场景覆盖
    _dyn_cfgs = []  # 重置动态障碍物配置缓存
    ALL_STATIC = UAV_STATIC + CAV_STATIC
    ALL_DYNAMIC = UAV_DYNAMIC + CAV_DYNAMIC
    CAV_INIT = scn.get("CAV_INIT", CAV_INIT_DEFAULT)
    CAV_BOUNDS = scn.get("CAV_BOUNDS", CAV_PATROL_BOUNDS_DEFAULT)

    OUTPUT_DIR = rf"d:\挑战杯\第一次任务交付成品\eapf_results{'' if scenario=='cross' else '_'+scenario}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    env = CtrlAviary(drone_model=DroneModel.CF2X,num_drones=NUM_DRONES,
                     initial_xyzs=INIT_XYZS,initial_rpys=INIT_RPYS,
                     physics=Physics.PYB,pyb_freq=240,ctrl_freq=CTRL_FREQ,
                     gui=gui,record=record_video,obstacles=False,user_debug_gui=False)
    cid = env.getPyBulletClient()
    p.setAdditionalSearchPath(pybullet_data.getDataPath(),physicsClientId=cid)
    obs,_ = env.reset()
    # 关闭 PyBullet 左侧调试侧栏 (录像更干净)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)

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
    # 目标标记 (半透明大球)
    tc = [[0.1,0.4,1,0.6],[1,0.5,0.1,0.6],[0.1,0.8,0.2,0.6]]
    goal_ids=[]
    for i in range(NUM_DRONES):
        v=p.createVisualShape(p.GEOM_SPHERE,radius=0.5,rgbaColor=tc[i],physicsClientId=cid)
        goal_ids.append(p.createMultiBody(0,-1,v,TARGET_POS[i],physicsClientId=cid))

    # ---- GUI 标注: UAV编号跟随无人机; 目标点标 GOAL ----
    dbg_ids=[]
    if gui:
        for i in range(NUM_DRONES):
            t=p.addUserDebugText(str(i+1), textPosition=[0,0,0.15],
                                 textColorRGB=[0,0,0], textSize=2.0,
                                 parentObjectUniqueId=int(env.DRONE_IDS[i]), parentLinkIndex=-1,
                                 physicsClientId=cid)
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
    HS=int(HOVER_SEC*CTRL_FREQ)
    np.random.seed(42)

    print(f"[EAPF/{scenario}] 开始仿真, {SIM_DURATION_SEC}秒, {TS}步...",flush=True)
    for step in range(TS):
        st=step/CTRL_FREQ
        dp_,dv_=update_dyn_obs(cid,dids,st)
        dco = dp_[len(UAV_DYNAMIC)] if len(dp_)>len(UAV_DYNAMIC) else None
        cp_,cv_,wps = update_cavs(cid,cids_,cp_,cv_,1.0/CTRL_FREQ,dco,wps,CAV_STATIC,CAV_BOUNDS)
        ap=obs[:,0:3].copy(); av=obs[:,10:13].copy()
        if step<HS:
            for i in range(NUM_DRONES):
                action[i,:],_,_=ctrl[i].computeControlFromState(env.CTRL_TIMESTEP,obs[i],INIT_XYZS[i],np.zeros(3))
            obs,_,_,_,_=env.step(action); continue
        for i in range(NUM_DRONES):
            cp=ap[i]; cv=av[i]
            # 坠毁检测 (飞行段): 接触障碍物 或 z<CRASH_Z
            if not crashed[i] and check_collision(cid, i, sids):
                crashed[i]=True
                print(f"[EAPF/{scenario}] UAV{i+1} 触碰障碍物 -> 坠毁 @t={st:.1f}s",flush=True)
            if not crashed[i] and cp[2] < CRASH_Z:
                crashed[i]=True
                print(f"[EAPF/{scenario}] UAV{i+1} 坠地(z={cp[2]:.2f}<0.3) -> 坠毁 @t={st:.1f}s",flush=True)
            # 到达检测 (XY距离, 与坠毁解耦): 坠毁的UAV不再判定到达
            if not crashed[i] and not arrived[i] and np.linalg.norm(cp[:2]-TARGET_POS[i,:2])<ARRIVE_R:
                arrived[i]=True
                print(f"[EAPF/{scenario}] UAV{i+1} 到达目标 @t={st:.1f}s",flush=True)
            # 控制目标: 坠毁->原地悬停(防止坠毁后漂移到目标被误判到达); 到达->稳定在目标
            if crashed[i]:
                tp=cp.copy()
            elif arrived[i]:
                tp=TARGET_POS[i].copy()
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
             static_obs=st_obs,dynamic_obs=ALL_DYNAMIC,
             arrived=arrived, crashed=crashed, hover_steps=HS,
             scenario=scenario, arrive_r=ARRIVE_R, crash_z=CRASH_Z)
    print(f"[EAPF/{scenario}] 到达: {arrived.tolist()}  坠毁: {crashed.tolist()}",flush=True)
    plot_traj(lp,ldp,lcp,scenario,TARGET_POS,INIT_XYZS,UAV_STATIC,CAV_STATIC,arrived,crashed,OUTPUT_DIR)

# ============================================================================
def plot_traj(lp,ldp,lcp,scenario,TARGET_POS,INIT_XYZS,UAV_STATIC,CAV_STATIC,arrived,crashed,OUTPUT_DIR):
    fig=plt.figure(figsize=(11,8.5)); ax=fig.add_subplot(111,projection='3d')
    cs=['#1f77b4','#ff7f0e','#2ca02c']
    for i in range(NUM_DRONES):
        # 轨迹主线 (坠毁后用虚线弱化)
        ls = '--' if crashed[i] else '-'
        ax.plot(lp[i,:,0],lp[i,:,1],lp[i,:,2],color=cs[i],lw=1.3,ls=ls,
                label=f'无人机{i+1}'+(' (坠毁)' if crashed[i] else (' 到达' if arrived[i] else '')))
        # 起点编号标注 (带白底)
        ax.scatter(*lp[i,0,:],color=cs[i],marker='o',s=120,zorder=5,edgecolors='black',linewidths=1.2)
        ax.text(lp[i,0,0],lp[i,0,1],lp[i,0,2]+0.25, str(i+1),
                color='black', fontsize=13, fontweight='bold', ha='center',
                bbox=dict(boxstyle='circle,pad=0.2',fc='white',ec=cs[i],alpha=0.9))
        # 沿轨迹的方向箭头 (每 ~3.5秒一个, 显示走过的路径与方向)
        n=lp[i].shape[0]; step_arrow=max(1,int(3.5*CTRL_FREQ))
        for a in range(int(HOVER_SEC*CTRL_FREQ), n-1, step_arrow):
            dx,dy,dz = lp[i,a+2]-lp[i,a]
            if abs(dx)+abs(dy)>0.02:
                ax.quiver(lp[i,a,0],lp[i,a,1],lp[i,a,2],dx,dy,dz,
                          color=cs[i],arrow_length_ratio=0.6,lw=1.4,alpha=0.85)
    # 终点标注 GOAL
    for i in range(NUM_DRONES):
        ax.scatter(*TARGET_POS[i],color=cs[i],marker='*',s=220,zorder=5,edgecolors='black',linewidths=0.8)
        ax.text(TARGET_POS[i][0],TARGET_POS[i][1],TARGET_POS[i][2]+0.45,f'GOAL {i+1}',
                color='#222',fontsize=11,fontweight='bold',ha='center',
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
    scn_name = "十字交叉场景" if scenario=="cross" else "狭窄闸门场景(APF卡死)"
    ax.set_title(f'EAPF (增强人工势场法) — {scn_name}\n到达 {int(arrived.sum())}/3  坠毁 {int(crashed.sum())}/3')
    ax.legend(loc='upper left', fontsize=8)
    plt.tight_layout();plt.savefig(os.path.join(OUTPUT_DIR,"eapf_trajectory.png"),dpi=150);plt.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--scenario",choices=list(SCENARIOS.keys()),default="cross")
    ap.add_argument("--nogui",action="store_true");ap.add_argument("--record",action="store_true")
    a=ap.parse_args(); run(scenario=a.scenario,gui=not a.nogui,record_video=a.record)
