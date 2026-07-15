"""对比图生成 -- EAPF vs 传统 APF  (双场景: cross + trap)
到达判定: 飞行段内到目标 XY 距离 < arrive_r (与坠毁解耦)
坠毁判定: 飞行段(t>=hover_steps) z < crash_z 或 接触障碍物
用法: conda activate drones && python plot_comparison.py
"""
import os, numpy as np, matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = r"d:\挑战杯\第一次任务交付成品"
OUT_DIR  = os.path.join(BASE, "comparison_plots")
os.makedirs(OUT_DIR, exist_ok=True)
NUM = 3; SKIP_DEFAULT = 96  # 默认悬停预热步数 (2s @ 48Hz); 优先读 npz 的 hover_steps
CTRL_FREQ = 48

SCENARIOS = {
    "trap":  {"eapf": os.path.join(BASE,"eapf_results_trap","eapf_log.npz"),
              "apf":  os.path.join(BASE,"apf_results_trap","apf_log.npz"),
              "title": "狭窄闸门场景 (经典APF对称鞍点卡死)"},
}

def load(path):
    if not os.path.exists(path):
        return None
    return np.load(path, allow_pickle=True)

def sep_obs(static_obs):
    """按z坐标分离 UAV 障碍(z>0.8) 和 CAV 障碍(z<=0.8)"""
    uav_obs = []; cav_obs = []
    for x,y,z,r,h in static_obs:
        if z > 0.8: uav_obs.append([x,y,z,r,h])
        else:       cav_obs.append([x,y,z,r,h])
    return uav_obs, cav_obs

# ====== 指标计算 (到达/坠毁解耦, 坠毁排除预热段) ======
def metrics(data):
    if data is None: return None
    skip = int(data['hover_steps']) if 'hover_steps' in data else SKIP_DEFAULT
    pos = np.array([data['pos'][i,skip:] for i in range(NUM)])
    arrive_r = float(data['arrive_r']) if 'arrive_r' in data else 0.5
    crash_z  = float(data['crash_z'])  if 'crash_z'  in data else 0.3

    # 优先用仿真层权威结果 (arrived/crashed 数组); 否则从轨迹回退计算
    if 'arrived' in data and 'crashed' in data:
        arrived = np.array(data['arrived'], dtype=bool)
        crashed = np.array(data['crashed'], dtype=bool)
    else:
        # 回退: 坠毁 = 飞行段 z<crash_z; 到达 = 飞行段内最小XY距<arrive_r 且 未坠毁
        crashed = np.array([np.any(pos[i,:,2] < crash_z) for i in range(NUM)])
        min_xy_d = np.array([np.min(np.linalg.norm(pos[i,:,:2]-data['target_pos'][i,:2],axis=1)) for i in range(NUM)])
        arrived = (min_xy_d < arrive_r) & (~crashed)

    not_arrived = (~arrived) & (~crashed)  # 未坠毁但也没到达 (例如卡死)
    md=[np.min(data['min_obs_dist'][i,skip:]) for i in range(NUM)]
    mdd=[np.min(data['min_drone_dist'][i,skip:]) for i in range(NUM)]
    ps=[];sr=[]
    for i in range(NUM):
        p=pos[i]; pl=np.sum(np.linalg.norm(np.diff(p,axis=0),axis=1))
        st=np.linalg.norm(data['target_pos'][i]-data['init_xyzs'][i])
        ps.append(pl);sr.append(pl/st if st>1e-6 else 0)
    avg_spd = np.mean([np.mean(np.linalg.norm(np.diff(pos[i],axis=0),axis=1))*CTRL_FREQ for i in range(NUM)])
    return {'n_arrived': int(arrived.sum()), 'n_crashed': int(crashed.sum()),
            'n_not_arrived': int(not_arrived.sum()),
            'arrived': arrived, 'crashed': crashed, 'not_arrived': not_arrived,
            '到达率':f'{int(arrived.sum())}/{NUM}',
            '坠毁率':f'{int(crashed.sum())}/{NUM}',
            '未到达率':f'{int(not_arrived.sum())}/{NUM}',
            '最小障碍距离 (米)':f'{np.min(md):.2f}','最小无人机间距 (米)':f'{np.min(mdd):.2f}',
            '平均路径/直线比':f'{np.mean(sr):.2f}','平均速度 (米/秒)':f'{avg_spd:.2f}'}

# ====== 图1: 3D轨迹对比 ======
def plot_3d(sapf, apf, scn_key, scn_title, out_name):
    fig=plt.figure(figsize=(16,7))
    m_e = metrics(sapf); m_a = metrics(apf)
    for idx,(data,name,m) in enumerate([(sapf,"EAPF - 增强人工势场法",m_e),(apf,"传统 APF (Khatib 1986)",m_a)]):
        ax=fig.add_subplot(1,2,idx+1,projection='3d')
        cols=['#1f77b4','#ff7f0e','#2ca02c']
        skip = int(data['hover_steps']) if 'hover_steps' in data else SKIP_DEFAULT
        arrived = m['arrived']; crashed = m['crashed']
        for i in range(NUM):
            p=data['pos'][i]
            ls = '--' if crashed[i] else '-'
            tag = ' (坠毁)' if crashed[i] else (' 到达' if arrived[i] else ' 未到达')
            ax.plot(p[skip:,0],p[skip:,1],p[skip:,2],color=cols[i],lw=1.3,ls=ls,
                    label=f'无人机 {i+1}{tag}')
            # 起点编号
            ax.scatter(*p[skip,:],color=cols[i],marker='o',s=120,zorder=5,edgecolors='black',linewidths=1.2)
            ax.text(p[skip,0],p[skip,1],p[skip,2]+0.25, str(i+1), color='black', fontsize=13,
                    fontweight='bold', ha='center',
                    bbox=dict(boxstyle='circle,pad=0.2',fc='white',ec=cols[i],alpha=0.9))
            # 方向箭头
            n=p.shape[0]; step_arrow=max(1,int(3.5*CTRL_FREQ))
            for a in range(skip, n-2, step_arrow):
                dx,dy,dz = p[a+2]-p[a]
                if abs(dx)+abs(dy)>0.02:
                    ax.quiver(p[a,0],p[a,1],p[a,2],dx,dy,dz,color=cols[i],arrow_length_ratio=0.6,lw=1.4,alpha=0.85)
        # 终点 GOAL 标注
        for i in range(NUM):
            g=data['target_pos'][i]
            ax.scatter(*g,color=cols[i],marker='*',s=220,zorder=5,edgecolors='black',linewidths=0.8)
            ax.text(g[0],g[1],g[2]+0.45,f'GOAL {i+1}', color='#222', fontsize=10, fontweight='bold',
                    ha='center', bbox=dict(boxstyle='round,pad=0.25',fc='lightyellow',ec='gray',alpha=0.9))
        uav_obs, cav_obs = sep_obs(data['static_obs'])
        for x,y,z,r,h in uav_obs:
            u=np.linspace(0,2*np.pi,20)
            for zv in np.linspace(z-h/2,z+h/2,5):
                ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='#e74c3c',alpha=0.35,lw=0.6)
        for x,y,z,r,h in cav_obs:
            u=np.linspace(0,2*np.pi,20)
            for zv in np.linspace(z-h/2,z+h/2,5):
                ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='#f39c12',alpha=0.35,lw=0.6)
        for k in range(data['dyn_obs_pos'].shape[0]):
            dp=data['dyn_obs_pos'][k]
            ax.plot(dp[skip:,0],dp[skip:,1],dp[skip:,2],color='#9b59b6',alpha=0.5,lw=0.8,ls='--')
            ax.scatter(*dp[skip,:],color='#9b59b6',marker='o',s=20,alpha=0.6)
            ax.scatter(*dp[-1,:],color='#9b59b6',marker='x',s=20,alpha=0.6)
        if 'cav_pos' in data:
            for k in range(data['cav_pos'].shape[0]):
                ax.plot(data['cav_pos'][k,skip:,0],data['cav_pos'][k,skip:,1],
                        data['cav_pos'][k,skip:,2],color='#27ae60',alpha=0.6,lw=1.0,ls=':',
                        label='地面车' if k==0 else '')
                ax.scatter(*data['cav_pos'][k,skip,:],color='#27ae60',marker='^',s=30)
        if idx==0:
            ax.scatter([],[],[],color='#e74c3c',marker='s',s=30,label='UAV障碍(空中)')
            ax.scatter([],[],[],color='#f39c12',marker='s',s=30,label='CAV障碍(地面)')
            ax.scatter([],[],[],color='#9b59b6',marker='s',s=30,label='动态障碍')
        ax.set_xlabel('X (米)');ax.set_ylabel('Y (米)');ax.set_zlabel('Z (米)')
        ax.set_title(f"{name}\n到达 {m['到达率']}  坠毁 {m['坠毁率']}  未到达 {m['未到达率']}",fontsize=11)
        ax.legend(fontsize=7,loc='upper left',ncol=2)
        ax.set_xlim(-3,3);ax.set_ylim(-3,3);ax.set_zlim(0,2)
    plt.suptitle(f'无人机避障轨迹对比 — EAPF vs 传统 APF  [{scn_title}]',fontsize=14,fontweight='bold')
    plt.tight_layout();plt.savefig(os.path.join(OUT_DIR,out_name),dpi=150);plt.close()
    print(f"  [OK] {out_name}")

# ====== 图2: 单场景汇总表 ======
def plot_table(sapf, apf, scn_title, out_name):
    fig,ax=plt.subplots(figsize=(9.5,4.5));ax.axis('off')
    sm=metrics(sapf);am=metrics(apf)
    keys=['到达率','坠毁率','未到达率','最小障碍距离 (米)','最小无人机间距 (米)','平均路径/直线比','平均速度 (米/秒)']
    rows=[]
    for k in keys:
        sv=sm[k];av_=am[k];bt=False
        try:
            if '最小' in k: bt=float(sv)>float(av_)
            elif '到达' in k: bt=int(sv.split('/')[0])>int(av_.split('/')[0])
            elif any(x in k for x in ['坠毁','未到达']): bt=int(sv.split('/')[0])<int(av_.split('/')[0])
            elif '速度' in k: bt=float(sv)>=float(av_)
            elif '直线' in k: bt=float(sv)<float(av_)
        except (ValueError,TypeError): pass
        rows.append([k,f"{sv}  [优]" if bt else sv, f"{av_}  [优]" if (not bt and sv!=av_) else av_])
    t=ax.table(cellText=rows,colLabels=["指标","EAPF","传统 APF"],cellLoc='center',loc='center')
    t.auto_set_font_size(False);t.set_fontsize(11);t.scale(1,1.8)
    for k,c in t.get_celld().items():
        c.set_edgecolor('gray')
        if k[0]==0: c.set_facecolor('#e0e0e0');c.set_fontsize(12)
        elif k[1]==1 and rows[k[0]-1][1].endswith('[优]'): c.set_facecolor('#d4edda')
        elif k[1]==2 and rows[k[0]-1][2].endswith('[优]'): c.set_facecolor('#d4edda')
    ax.set_title(f'EAPF vs 传统 APF — 汇总表  [{scn_title}]  ([优] = 更优)',fontsize=12,pad=20)
    plt.tight_layout();plt.savefig(os.path.join(OUT_DIR,out_name),dpi=150,bbox_inches='tight');plt.close()
    print(f"  [OK] {out_name}")

if __name__=="__main__":
    for scn_key,scn in SCENARIOS.items():
        e=load(scn["eapf"]); a=load(scn["apf"])
        if e is None or a is None:
            print(f"[跳过] {scn_key}: 缺少日志 (eapf={'有' if e else '无'}, apf={'有' if a else '无'})")
            print(f"       请先运行: obstacle_avoidance_eapf.py --scenario {scn_key}  与  obstacle_avoidance_apf.py --scenario {scn_key}")
            continue
        print(f"生成 {scn_key} 对比图...")
        plot_3d(e,a,scn_key,scn["title"],"trajectory_3d.png")
        plot_table(e,a,scn["title"],"summary_table.png")
    print(f"对比图已保存至 {OUT_DIR}/")
