"""Summarize mirrored fixed-clock trials against paired archived controls."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path("outputs/rail-fixed-clock-mirrored-v1")
OLD=Path("outputs/rail-fixed-clock")
OUT=Path("outputs/mirrored-analysis-v1")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in (201,202,203,204):
        controls=json.loads((OLD/str(seed)/"summary.json").read_text())
        for plant in ("nominal","slow"):
            depth=next(r for r in controls if r["case"]=="fixed_depth_only" and
                       ("sensitivity" in r["plant"]) == (plant=="slow"))
            original=json.loads((OLD/f"{seed}-fixed_aligned-{plant}"/"summary.json").read_text())[0]
            mirror=json.loads((ROOT/f"{seed}-aligned-{plant}"/"summary.json").read_text())[0]
            turn=json.loads((ROOT/f"{seed}-aligned_turn_only-{plant}"/"summary.json").read_text())[0]
            peak=lambda r:100*r["metrics"]["phases"]["depth_1"]["vertical_peak_m"]
            rows.append(dict(seed=seed,plant=plant,depth_only_cm=peak(depth),
                positive_cm=peak(original),negative_cm=peak(mirror),
                positive_delta_cm=peak(original)-peak(depth),negative_delta_cm=peak(mirror)-peak(depth),
                positive_pass=original["metrics"]["tracking_success"],
                negative_pass=mirror["metrics"]["tracking_success"],
                negative_turn_only_pass=turn["metrics"]["tracking_success"]))
    with (OUT/"paired.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(6.5,3.4),layout="constrained")
    for i,plant in enumerate(("nominal","slow")):
        for row in (r for r in rows if r["plant"]==plant):
            ax.plot([i-.17,i+.17],[row["positive_delta_cm"],row["negative_delta_cm"]],
                    color=".65",lw=.8)
            ax.scatter([i-.17,i+.17],[row["positive_delta_cm"],row["negative_delta_cm"]],
                       c=["#0072B2","#D55E00"],s=22,zorder=3)
    ax.plot([],[],marker="o",ls="",color="#0072B2",label="Original turn")
    ax.plot([],[],marker="o",ls="",color="#D55E00",label="Mirrored turn")
    ax.axhline(0,color=".5",lw=.7)
    ax.set(xticks=[0,1],xticklabels=["20 mm/s","10 mm/s"],
           ylabel="Change in peak depth error (cm)",xlabel="Carriage reference slew limit")
    ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
    fig.savefig(OUT/"mirrored_pairs.pdf");fig.savefig(OUT/"mirrored_pairs.png",dpi=200)
    for plant in ("nominal","slow"):
        items=[r for r in rows if r["plant"]==plant]
        print(plant,"mean positive",np.mean([r["positive_delta_cm"] for r in items]),
              "mean mirrored",np.mean([r["negative_delta_cm"] for r in items]),
              "mirrored pass",sum(r["negative_pass"] for r in items),
              "turn only pass",sum(r["negative_turn_only_pass"] for r in items))


if __name__=="__main__":
    main()
