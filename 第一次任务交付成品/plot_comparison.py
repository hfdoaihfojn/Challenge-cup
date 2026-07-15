"""对比图生成 -- EAPF vs 传统 APF"""
import os, numpy as np, matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = r"d:\挑战杯\第一次任务交付成品"
EAPF_LOG = os.path.join(BASE, "eapf_results", "eapf_log.npz")
APF_LOG  = os.path.join(BASE, "apf_results", "apf_log.npz")
OUT_DIR  = os.path.join(BASE, "comparison_plots")
os.makedirs(OUT_DIR, exist_ok=True)
NUM = 3; SKIP = 150

def load(): return np.load(EAPF_LOG), np.load(APF_LOG)

def sep_obs(static_obs):
    """按z坐标分离 UAV 障碍(z>0.8) 和 CAV 障碍(z<=0.8)"""
    uav_obs = []; cav_obs = []
    for x,y,z,r,h in static_obs:
        if z > 0.8: uav_obs.append([x,y,z,r,h])
        else:       cav_obs.append([x,y,z,r,h])
    return uav_obs, cav_obs

# ====== 图1: 3D轨迹对比 ======
def plot_3d(sapf, apf):
    fig=plt.figure(figsize=(16,7))
    for idx,(data,name) in enumerate([(sapf,"EAPF - 安全人工势场法"),(apf,"传统 APF (Khatib 1986)")]):
        ax=fig.add_subplot(1,2,idx+1,projection='3d')
        cols=['#1f77b4','#ff7f0e','#2ca02c']
        # 无人机轨迹
        for i in range(NUM):
            p=data['pos'][i]
            ax.plot(p[:,0],p[:,1],p[:,2],color=cols[i],lw=1,label=f'无人机 {i+1}')
            ax.scatter(*p[0,:],color=cols[i],marker='o',s=50,zorder=5)
            ax.scatter(*p[-1,:],color=cols[i],marker='s',s=50,zorder=5)
        # 分离 UAV 和 CAV 静态障碍
        uav_obs, cav_obs = sep_obs(data['static_obs'])
        # UAV静态障碍 (红色柱体, 飞行高度)
        for x,y,z,r,h in uav_obs:
            u=np.linspace(0,2*np.pi,20)
            for zv in np.linspace(z-h/2,z+h/2,5):
                ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='#e74c3c',alpha=0.35,lw=0.6)
        # CAV静态障碍 (橙色柱体, 地面高度)
        for x,y,z,r,h in cav_obs:
            u=np.linspace(0,2*np.pi,20)
            for zv in np.linspace(z-h/2,z+h/2,5):
                ax.plot(x+r*np.cos(u),y+r*np.sin(u),zv,color='#f39c12',alpha=0.35,lw=0.6)
        # 动态障碍物轨迹
        for k in range(data['dyn_obs_pos'].shape[0]):
            dp=data['dyn_obs_pos'][k]
            # 轨迹线
            ax.plot(dp[SKIP:,0],dp[SKIP:,1],dp[SKIP:,2],color='#9b59b6',alpha=0.5,lw=0.8,ls='--')
            # 起点和终点位置标记
            ax.scatter(*dp[SKIP,:],color='#9b59b6',marker='o',s=20,alpha=0.6)
            ax.scatter(*dp[-1,:],color='#9b59b6',marker='x',s=20,alpha=0.6)
        # 地面车(CAV)轨迹
        if 'cav_pos' in data:
            for k in range(data['cav_pos'].shape[0]):
                ax.plot(data['cav_pos'][k,SKIP:,0],data['cav_pos'][k,SKIP:,1],
                        data['cav_pos'][k,SKIP:,2],color='#27ae60',alpha=0.6,lw=1.0,ls=':',
                        label='地面车' if k==0 else '')
                ax.scatter(*data['cav_pos'][k,SKIP,:],color='#27ae60',marker='^',s=30)
        # 起点/终点标签 (只第一个子图)
        if idx==0:
            ax.scatter([],[],[],color='#e74c3c',marker='s',s=30,label='UAV障碍(空中)')
            ax.scatter([],[],[],color='#f39c12',marker='s',s=30,label='CAV障碍(地面)')
            ax.scatter([],[],[],color='#9b59b6',marker='s',s=30,label='动态障碍')
        ax.set_xlabel('X (米)');ax.set_ylabel('Y (米)');ax.set_zlabel('Z (米)')
        ax.set_title(name,fontsize=13);ax.legend(fontsize=7,loc='upper left',ncol=2)
        ax.set_xlim(-3,3);ax.set_ylim(-3,3);ax.set_zlim(0,2)
    plt.suptitle('无人机避障轨迹对比 — EAPF vs 传统 APF',fontsize=15,fontweight='bold')
    plt.tight_layout();plt.savefig(os.path.join(OUT_DIR,"trajectory_3d.png"),dpi=150);plt.close()
    print("  [OK] trajectory_3d.png")

# ====== 图2: 汇总表 ======
def plot_table(sapf,apf):
    fig,ax=plt.subplots(figsize=(8,4));ax.axis('off')
    def m(data):
        pos = np.array([data['pos'][i,SKIP:] for i in range(NUM)])
        crashed = sum(1 for i in range(NUM) if np.any(pos[i,:,2] < 0.3))
        md=[np.min(data['min_obs_dist'][i,SKIP:]) for i in range(NUM)]
        mdd=[np.min(data['min_drone_dist'][i,SKIP:]) for i in range(NUM)]
        ps=[];sr=[]
        for i in range(NUM):
            p=pos[i]; pl=np.sum(np.linalg.norm(np.diff(p,axis=0),axis=1))
            st=np.linalg.norm(data['target_pos'][i]-data['init_xyzs'][i])
            ps.append(pl);sr.append(pl/st)
        return {'到达率':f'{NUM-crashed}/{NUM}','坠毁率':f'{crashed/NUM:.0%}',
                '最小障碍距离 (米)':f'{np.min(md):.2f}','最小无人机间距 (米)':f'{np.min(mdd):.2f}',
                '平均路径/直线比':f'{np.mean(sr):.2f}'}
    sm=m(sapf);am=m(apf)
    rows=[]
    for k in sm:
        sv=sm[k];av_=am[k];bt=False
        try:
            if '最小' in k: bt=float(sv)>float(av_)
            elif '到达' in k: bt=float(sv.split('/')[0])>float(av_.split('/')[0])
            elif any(x in k for x in ['坠毁','直线']): bt=float(sv.replace('%',''))<float(av_.replace('%',''))
        except (ValueError,TypeError): pass
        rows.append([k,f"> {sv}" if bt else sv,f"> {av_}" if not bt and sv!=av_ else av_])
    t=ax.table(cellText=rows,colLabels=["指标","EAPF","传统 APF"],cellLoc='center',loc='center')
    t.auto_set_font_size(False);t.set_fontsize(11);t.scale(1,1.8)
    for k,c in t.get_celld().items():
        c.set_edgecolor('gray')
        if k[0]==0: c.set_facecolor('#e0e0e0');c.set_fontsize(12)
    ax.set_title('EAPF vs 传统 APF -- 汇总表 (> = 更优)',fontsize=13,pad=20)
    plt.tight_layout();plt.savefig(os.path.join(OUT_DIR,"summary_table.png"),dpi=150,bbox_inches='tight');plt.close()
    print("  [OK] summary_table.png")

if __name__=="__main__":
    if not os.path.exists(EAPF_LOG): print(f"先运行 obstacle_avoidance_sapf.py");exit(1)
    if not os.path.exists(APF_LOG): print(f"先运行 obstacle_avoidance_apf.py");exit(1)
    s,a=load()
    print("生成对比图...")
    plot_3d(s,a)
    plot_table(s,a)
    print(f"对比图已保存至 {OUT_DIR}/")
