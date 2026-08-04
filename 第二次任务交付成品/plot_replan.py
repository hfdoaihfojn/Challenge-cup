"""对比图生成 -- 路径重规划: 有重规划 vs 无重规划 (节点故障容错)
用法: conda activate drones && python plot_replan.py
"""
import os, numpy as np, matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = r"d:\挑战杯\第二次任务交付成品"
REPLAN_LOG  = os.path.join(BASE, "replan_results", "replan_log.npz")
NOREPLAN_LOG = os.path.join(BASE, "noreplan_results", "noreplan_log.npz")
OUT_DIR = os.path.join(BASE, "comparison_plots")
os.makedirs(OUT_DIR, exist_ok=True)
NUM = 3; SKIP_DEFAULT = 96; CTRL_FREQ = 48

def load(path):
    return np.load(path, allow_pickle=True) if os.path.exists(path) else None

def sep_obs(static_obs):
    uav=[]; cav=[]
    for x,y,z,r,h in static_obs:
        (uav if z>0.8 else cav).append([x,y,z,r,h])
    return uav, cav

def get_metrics(data):
    skip = int(data['hover_steps']) if 'hover_steps' in data else SKIP_DEFAULT
    pos = np.array([data['pos'][i,skip:] for i in range(NUM)])
    arrived = np.array(data['arrived'], dtype=bool)
    crashed = np.array(data['crashed'], dtype=bool)
    failed = np.array(data['failed'], dtype=bool) if 'failed' in data else np.zeros(NUM,bool)
    covered = np.array(data['covered'], dtype=bool) if 'covered' in data else arrived.copy()
    n_covered = int(data['n_covered']) if 'n_covered' in data else int(covered.sum())
    # 任务完成时间: 最后一个UAV到达/完成的时刻
    fail_time = float(data['fail_time']) if 'fail_time' in data else None
    replan_time = float(data['replan_time']) if 'replan_time' in data and data['replan_time'] is not None else None
    # 总飞行路径
    total_path = sum(np.sum(np.linalg.norm(np.diff(pos[i],axis=0),axis=1)) for i in range(NUM))
    # 故障UAV迫降完成时间 (z<0.1)
    fail_uav = int(data['fail_uav']) if 'fail_uav' in data else None
    land_time = None
    if fail_uav is not None:
        z_traj = data['pos'][fail_uav,skip:,2]
        land_steps = np.where(z_traj < 0.1)[0]
        if len(land_steps)>0: land_time = (skip+land_steps[0])/CTRL_FREQ
    return {'n_covered':n_covered,'covered':covered,'arrived':arrived,'crashed':crashed,
            'failed':failed,'fail_time':fail_time,'replan_time':replan_time,
            'land_time':land_time,'total_path':total_path,'skip':skip,
            '目标覆盖率':f'{n_covered}/{NUM}',
            '坠毁数':f'{int(crashed.sum())}/{NUM}',
            '故障数':f'{int(failed.sum())}/{NUM}',
            '总飞行路径 (米)':f'{total_path:.1f}'}

def plot_3d(replan, noreplan):
    fig=plt.figure(figsize=(18,8))
    m_r=get_metrics(replan); m_n=get_metrics(noreplan)
    for idx,(data,name,m) in enumerate([(replan,"有重规划 (匈牙利算法)",m_r),(noreplan,"无重规划 (对比基线)",m_n)]):
        ax=fig.add_subplot(1,2,idx+1,projection='3d')
        cols=['#1f77b4','#ff7f0e','#2ca02c']
        skip=m['skip']
        failed=np.array(data['failed'],dtype=bool) if 'failed' in data else np.zeros(NUM,bool)
        arrived=np.array(data['arrived'],dtype=bool)
        covered=np.array(data['covered'],dtype=bool) if 'covered' in data else arrived.copy()
        fail_time = m['fail_time']
        fail_step = int(fail_time*CTRL_FREQ) if fail_time else None
        for i in range(NUM):
            p=data['pos'][i]
            col = '#888888' if failed[i] else cols[i]
            ls = '--' if failed[i] else '-'
            tag = ' (故障迫降)' if failed[i] else (' (完成)' if arrived[i] else '')
            ax.plot(p[skip:,0],p[skip:,1],p[skip:,2],color=col,lw=1.4,ls=ls,label=f'无人机{i+1}{tag}')
            ax.scatter(*p[skip,:],color=cols[i],marker='o',s=120,zorder=5,edgecolors='black',linewidths=1.2)
            ax.text(p[skip,0],p[skip,1],p[skip,2]+0.25, str(i+1), color='black', fontsize=13,
                    fontweight='bold', ha='center',
                    bbox=dict(boxstyle='circle,pad=0.2',fc='white',ec=cols[i],alpha=0.9))
            # 故障点
            if failed[i] and fail_step is not None:
                ax.scatter(*p[fail_step,:],color='red',marker='X',s=180,zorder=6,
                           label=f'UAV{i+1}故障点' if i==1 else '')
            # 目标切换点 (仅重规划侧)
            if 'target_history' in data and not failed[i]:
                th=data['target_history'][i]
                switches=[s for s in range(1,len(th)) if th[s]!=th[s-1] and th[s]>=0 and s>=skip]
                for sw in switches:
                    ax.scatter(*p[sw,:],color=cols[i],marker='D',s=90,zorder=6,
                               label=f'UAV{i+1}目标切换' if i==0 and sw==switches[0] else '')
            # 方向箭头
            n=p.shape[0]; step_arrow=max(1,int(4*CTRL_FREQ))
            for a in range(skip, n-2, step_arrow):
                dx,dy,dz = p[a+2]-p[a]
                if abs(dx)+abs(dy)>0.02:
                    ax.quiver(p[a,0],p[a,1],p[a,2],dx,dy,dz,color=col,arrow_length_ratio=0.6,lw=1.3,alpha=0.8)
        # GOAL标注
        for i in range(NUM):
            g=data['target_pos'][i]
            ax.scatter(*g,color=cols[i],marker='*',s=220,zorder=5,edgecolors='black',linewidths=0.8)
            cov = '已覆盖' if covered[i] else '未覆盖'
            fc = '#d4edda' if covered[i] else '#f8d7da'
            ax.text(g[0],g[1],g[2]+0.45,f'GOAL {i+1}\n({cov})', color='#222', fontsize=9,
                    fontweight='bold', ha='center',
                    bbox=dict(boxstyle='round,pad=0.25',fc=fc,ec='gray',alpha=0.9))
        # 障碍物
        uav_obs,cav_obs = sep_obs(data['static_obs'])
        for x,y,z,r,h in uav_obs:
            u=np.linspace(0,2*np.pi,20)
            for zv in np.linspace(z-h/2,z+h/2,5): ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='#e74c3c',alpha=0.35,lw=0.6)
        for x,y,z,r,h in cav_obs:
            u=np.linspace(0,2*np.pi,20)
            for zv in np.linspace(z-h/2,z+h/2,5): ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='#f39c12',alpha=0.35,lw=0.6)
        for k in range(data['dyn_obs_pos'].shape[0]):
            dp=data['dyn_obs_pos'][k]
            ax.plot(dp[skip:,0],dp[skip:,1],dp[skip:,2],color='#9b59b6',alpha=0.5,lw=0.8,ls='--')
        if 'cav_pos' in data:
            for k in range(data['cav_pos'].shape[0]):
                ax.plot(data['cav_pos'][k,skip:,0],data['cav_pos'][k,skip:,1],data['cav_pos'][k,skip:,2],
                        color='#27ae60',alpha=0.6,lw=1.0,ls=':',label='地面车' if k==0 else '')
        if idx==0:
            ax.scatter([],[],[],color='#e74c3c',marker='s',s=30,label='UAV障碍')
            ax.scatter([],[],[],color='#9b59b6',marker='s',s=30,label='动态障碍')
        ax.set_xlabel('X (米)');ax.set_ylabel('Y (米)');ax.set_zlabel('Z (米)')
        ax.set_title(f"{name}\n目标覆盖 {m['目标覆盖率']}  坠毁 {m['坠毁数']}  故障 {m['故障数']}",fontsize=11)
        ax.legend(fontsize=7,loc='upper left',ncol=2)
        ax.set_xlim(-3,3);ax.set_ylim(-3,3);ax.set_zlim(0,2)
    plt.suptitle(f'路径重规划对比 — 节点故障容错  (UAV2故障@t={m_r["fail_time"]:.0f}s)',fontsize=14,fontweight='bold')
    plt.tight_layout();plt.savefig(os.path.join(OUT_DIR,"trajectory_replan_compare.png"),dpi=150);plt.close()
    print("  [OK] trajectory_replan_compare.png")

if __name__=="__main__":
    r=load(REPLAN_LOG); n=load(NOREPLAN_LOG)
    if r is None or n is None:
        print("缺少日志, 请先运行:")
        print("  python path_replan.py --nogui")
        print("  python path_replan_noreplan.py --nogui")
        exit(1)
    print("生成对比图...")
    plot_3d(r,n)
    # 打印关键指标
    mr=get_metrics(r); mn=get_metrics(n)
    print(f"\n=== 关键指标 ===")
    print(f"  有重规划: 目标覆盖 {mr['目标覆盖率']}, 总路径 {mr['总飞行路径 (米)']} 米, 重规划耗时 ~{mr['replan_time']:.1f}s触发")
    print(f"  无重规划: 目标覆盖 {mn['目标覆盖率']}, 总路径 {mn['总飞行路径 (米)']} 米")
    if mr['land_time']: print(f"  故障UAV迫降完成: t={mr['land_time']:.1f}s")
    print(f"对比图已保存至 {OUT_DIR}/")
