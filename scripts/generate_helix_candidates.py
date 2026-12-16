"""Generate candidate helix references for visual selection."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

OUT = Path("outputs/helix-candidates")
SPEED, BLEND, ENTRY, EXIT = .18, 4., 1.5, 2.5
# Radius in metres, descent speed in m/s, total course change in degrees.
CANDIDATES = [
    (.78,.004,360), (.78,.008,360), (.78,.015,360), (.78,.025,360),
    (.50,.008,360), (1.10,.008,360), (.78,.008,270),
    (.78,.008,450), (.78,.008,540), (1.10,.015,540),
]


def make_candidate(radius, descent_speed, angle):
    omega = SPEED / radius
    start = ENTRY + BLEND
    end = start + np.deg2rad(angle)/omega - BLEND
    duration = end + BLEND + EXIT
    time = np.linspace(0., duration, int(np.ceil(duration/.005))+1)

    def transition(start_time):
        u = np.clip((time-start_time)/BLEND, 0., 1.)
        return u**3*(10.-15.*u+6.*u*u)

    active = transition(ENTRY)-transition(end)
    course = cumulative_trapezoid(omega*active, time, initial=0.)
    velocity = np.column_stack((SPEED*np.cos(course), SPEED*np.sin(course),
                                -descent_speed*active))
    position = cumulative_trapezoid(velocity, time, axis=0, initial=0.)
    assert abs(course[-1]-np.deg2rad(angle)) < 1e-7
    return time, position, velocity, start, end


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 11), layout="constrained")
    rows = []
    for i, (radius, descent_speed, angle) in enumerate(CANDIDATES, 1):
        time, position, velocity, start, end = make_candidate(radius, descent_speed, angle)
        np.savez_compressed(OUT/f"helix_{i:02}.npz", time_s=time, position_m=position,
                            velocity_m_s=velocity, core_s=[start,end])
        depth = -position[-1,2]
        slope = np.degrees(np.arctan2(descent_speed, SPEED))
        rows.append(dict(id=i, radius_m=radius, descent_cm_s=descent_speed*100,
                         slope_degrees=slope, total_turn_degrees=angle,
                         total_depth_m=depth, duration_s=time[-1]))
        q = np.column_stack((position[:,1],-position[:,0],-position[:,2]))
        ax = fig.add_subplot(2,5,i,projection="3d")
        for a,b,color,style in zip((0,start,end),(start,end,time[-1]),
                                   (".4","#b34c00",".4"),("--","-","-.")):
            selected=(time>=a)&(time<=b)
            ax.plot(*q[selected].T,color=color,ls=style,lw=1.8)
        ax.scatter(*q[0],color="black",s=17)
        ax.scatter(*q[-1],color="black",marker="s",s=17)
        ax.set_title(f"{i}   R={radius:.2f} m  |  {angle} deg\n"
                     f"descent={depth:.2f} m  |  slope={slope:.1f} deg",fontsize=10)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.invert_zaxis()
        ax.set_box_aspect(np.maximum(np.ptp(q,axis=0)*[1,1,8],.2))
        ax.view_init(elev=25,azim=-65)
        ax.tick_params(labelsize=7,pad=0)
        ax.locator_params(nbins=3)
    fig.suptitle("Helix candidates · depth scale x8 · black circle = start, square = finish",
                 fontsize=14)
    fig.savefig(OUT/"helix_candidates.pdf")
    fig.savefig(OUT/"helix_candidates.png",dpi=200)
    plt.close(fig)
    with (OUT/"helix_candidates.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
