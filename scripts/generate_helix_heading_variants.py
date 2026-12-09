import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from pathlib import Path
import json
out=Path("outputs/helix-heading-variants")
out.mkdir(parents=True,exist_ok=True)
fig=plt.figure(figsize=(11,4),layout="constrained")
for i,(name,angle) in enumerate((("left_90",450),("same_heading",360),("half_turn_more",540))):
    speed,radius,blend,approach,exit_time=.18,.78,4.,1.5,2.5
    omega=speed/radius
    start=approach+blend
    end=start+(np.deg2rad(angle)-omega*blend)/omega
    duration=end+blend+exit_time
    t=np.linspace(0,duration,int(np.ceil(duration/.005))+1)
    def smooth(start_time):
        u=np.clip((t-start_time)/blend,0,1)
        return u**3*(10-15*u+6*u*u)
    active=smooth(approach)-smooth(end)
    yaw=cumulative_trapezoid(omega*active,t,initial=0)
    v=np.column_stack((speed*np.cos(yaw),speed*np.sin(yaw),-.008*active))
    p=cumulative_trapezoid(v,t,axis=0,initial=0)
    assert abs(yaw[-1]-np.deg2rad(angle))<1e-7
    np.savez_compressed(out/(name+".npz"),time_s=t,position_m=p,velocity_m_s=v,core_s=[start,end])
    (out/(name+".json")).write_text(json.dumps({"total_heading_degrees":float(np.degrees(yaw[-1])),"core_heading_degrees":float(angle-np.degrees(omega*blend)),"approach_s":approach,"exit_s":exit_time,"status":"prescribed reference, closed-loop evaluation pending"},indent=2))
    ax=fig.add_subplot(1,3,i+1,projection="3d")
    q=np.column_stack((-p[:,1],p[:,0],-p[:,2]))
    bounds=[0,start,end,duration]
    for a,b,c,style in zip(bounds[:-1],bounds[1:],[".4","#b34c00",".4"],["--","-","-."]):
        mask=(t>=a)&(t<=b)
        ax.plot(*q[mask].T,color=c,ls=style,lw=1.7)
    ax.scatter(*q[0],color="black",s=18)
    ax.scatter(*q[-1],color="black",marker="s",s=18)
    ax.set(title=("Left 90 degrees","Same heading","Half turn more")[i],xlabel="X (m)",ylabel="Y (m)",zlabel="Depth (m)")
    ax.invert_zaxis()
    ax.set_box_aspect(np.maximum(np.ptp(q,axis=0)*[1,1,8],.2))
    ax.view_init(elev=25,azim=-65)
fig.suptitle("Rotated 90 degrees; depth relative to start, vertical scale x8")
fig.savefig(out/"helix_heading_variants_rotated.pdf")
fig.savefig(out/"helix_heading_variants_rotated.png",dpi=200)
