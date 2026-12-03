"""Fig 2, Results 'Screening': Jev 1.13 and d3-ultra vs ASReview LAB 3.0.8 on 39 SYNERGY+ reviews, work saved at 95% recall.
In:  data/1_screening/compare/screening_results.json (rebuilt offline by data/1_screening/code/evaluate.py)
Out: figs/fig2_screening.{pdf,png}; numbers.json["screening"]
Stored results only. Run from paper root: python3 scripts/fig2_screening.py"""
import json
import numpy as np
from matplotlib.patches import Patch
from style import J, save, dump, JEV, OTHER, REF, BASE, WIDTH, plt

X3 = J / "1_screening"
R = json.load(open(X3 / "compare/screening_results.json"))
pr = R["per_review"]
names = sorted(pr)
col = lambda k: np.array([pr[n][k] for n in names], float)
je, ud3, ul, ni = col("jev_oracle"), col("d3u_oracle"), col("asr_from_full"), col("n_inc_test")
d = je - ul
dd3 = ud3 - ul
PG = R["paired"]["jev_oracle_minus_asr_full"]
CI = PG["ci95_B10000_seed0"]

assert len(je) == 39 and ((d > 0).sum(), (d < 0).sum()) == (20, 18)
assert abs(np.median(d) - PG["median"]) < 1e-9 and round(np.median(d), 3) == 0.004
assert (round(CI[0], 3), round(CI[1], 3)) == (-0.066, 0.059)
assert round(np.median(je), 3) == 0.743 and round(np.median(ud3), 3) == 0.741

f, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.1))
a = ax[0]
a.plot([0, 1], [0, 1], ls="--", lw=.8, color=BASE)
for m, c, lab in ((d > 0, JEV, "Jev 1.13 ahead (20)"), (d <= 0, REF, "ASReview ahead or tied (19)")):
    a.scatter(ul[m], je[m], s=8 + 2.2 * ni[m], c=c, alpha=.7, ec="white", lw=.4, zorder=3)
    a.scatter([], [], s=14, c=c, label=lab)
a.scatter(ul, ud3, s=8 + 2.2 * ni, facecolors="none", edgecolors=OTHER, lw=.7, zorder=4)
a.scatter([], [], s=14, facecolors="none", edgecolors=OTHER, label="d3-ultra (open)")
a.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xlabel="ASReview LAB 3.0.8, given the full review", ylabel="model (Jev 1.13, d3-ultra)",
      title="a  Work saved at 95% recall, 39 reviews")
a.set_aspect("equal"); a.legend(loc="lower right", fontsize=6, borderaxespad=.3)
a.text(.0, 1.0, "point size = relevant studies", fontsize=6, va="top", color=BASE)

a = ax[1]
o = np.argsort(d); x = np.arange(39)
a.bar(x, d[o], color=np.where(d[o] > 0, JEV, REF), width=.8)
a.axhline(0, color=REF, lw=.8)
a.axhline(np.median(d), color=BASE, ls="--", lw=.8)
a.scatter(x, dd3[o], s=9, facecolors="white", edgecolors=OTHER, lw=.8, zorder=4)
a.text(.98, .38, f"Jev median {np.median(d):+.3f}, 95% CI {CI[0]:+.3f} to {CI[1]:+.3f}\nd3-ultra median {np.median(dd3):+.3f}",
       fontsize=6.0, va="top", ha="left")
hb = [Patch(color=JEV, label="Jev 1.13 better"), Patch(color=REF, label="ASReview LAB 3.0.8 better"),
      plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=OTHER, ms=3.5, label="d3-ultra − ASReview, same reviews")]
a.set(xlabel="reviews, sorted by Jev difference", ylabel="model − ASReview (work saved)", xticks=[], title="b  Paired difference per review")
a.legend(handles=hb, loc="lower right", fontsize=5.6, borderaxespad=.2, handlelength=1.2)
save(f, "fig2_screening")

dump("screening", {"reviews": f"{len(names)}", "test_records": f"{R['n_test_records']:,}", "test_eligible": f"{R['n_test_eligible']}",
                   "jev_median": f"{np.median(je):.2f}", "asreview_median": f"{np.median(ul):.2f}",
                   "jev_minus_asreview": f"{np.median(d):+.3f}", "ci_lo": f"{CI[0]:+.3f}", "ci_hi": f"{CI[1]:+.3f}",
                   "d3u_median": f"{np.median(ud3):.2f}"})
print("ok")
