"""Figure for the optimizer audit and end-to-end return comparison."""
from statistics import mean
import matplotlib.pyplot as plt
from report import BASE, TASKS, comparison, read, terminal_scores

audit=read("audit.jsonl")
fig,(left,right)=plt.subplots(1,2,figsize=(9,3.3),layout="constrained")
y=[2,1,0]
for i,task in zip(y,TASKS):
    rows=[r for r in audit if r["task"]==task]
    vals=[100*(1-r["adam_mse"]["64"][1]/r["adam_mse"]["64"][0]) for r in rows]
    left.scatter(vals,[i]*len(vals),s=15,color="#177f79",alpha=.45)
    left.scatter(mean(vals),i,marker="|",s=125,color="#133e45")
for confirm,shift,color in ((True,.1,"#177f79"),(False,-.1,"#a44e35")):
    scores=terminal_scores(64,confirm=confirm)
    for i,task in zip(y,TASKS):
        m,lo,hi=comparison(scores[task],"iid")
        right.errorbar(m,i+shift,xerr=[[m-lo],[hi-m]],fmt="o",ms=4,capsize=3,
                       color=color,label=("Replication (32 seeds)" if confirm else "Pilot (12 seeds)") if i==2 else None)
for ax in (left,right):
    ax.set_yticks(y,["Gate","Arm","Car"])
    ax.set_ylim(-.6,2.6)
    ax.spines[["right","top","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.axvline(0,color="#7d8388",lw=.8,ls="--")
left.set_xlim(left=0)
left.set_title("Error in one Adam step",loc="left",weight="bold")
left.set_xlabel("Reduction in last-layer error (%)")
right.set_title("Return after training",loc="left",weight="bold")
right.set_xlabel("Gain over independent HER (points)")
right.legend(fontsize=8,frameon=False,loc="lower right")
fig.savefig(BASE/"sampler_results.png",dpi=190)
fig.savefig(BASE/"sampler_results.pdf")
