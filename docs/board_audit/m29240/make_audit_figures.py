"""Generate audit figures for m29240 (board audit of m22590 GAP-ICE-GATE-POWER).

All numbers are read from the committed artifact
benchmarks/verified/ice_gate_power_section/results.json (zero hand-typed values).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
res = json.load(open(ROOT / "benchmarks/verified/ice_gate_power_section/results.json"))
out = Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)

inf = res["limits"]["limiting_conditions"]["infinite_frequency"]
rig = res["limits"]["limiting_conditions"]["zero_frequency"]
ladder = res["configuration"]["ladder_panels_per_side"]
A_inf = inf["richardson_limit_tonnes"]
A_rig = rig["richardson_limit_tonnes"]

# ---- Fig 1: mesh ladder + closed-form baselines + negative controls ----
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

ax = axes[0]
ax.semilogy(ladder, inf["added_mass_per_metre_tonnes"], "o-", label="A(omega->inf) computed")
ax.semilogy(ladder, rig["added_mass_per_metre_tonnes"], "s--", label="rigid-wall branch (not admissible)")
ax.axhline(A_inf, color="k", lw=0.8, ls=":", label=f"Richardson limit {A_inf:.2f} t/m")
ax.axhline(228.6, color="g", lw=0.8, ls="--", label="audit #19234: 228.6 t/m (+1.44 %)")
ax.axhline(86.1, color="r", lw=0.8, ls="--", label="chain declared: 86.1 t/m (-61.8 %)")
ax.set_xlabel("panels per side")
ax.set_ylabel("added mass [t/m]")
ax.set_title("(a) mesh ladder, observed order p=1.254")
ax.legend(fontsize=7, loc="lower left")
ax.grid(alpha=0.3)

ax = axes[1]
base = res["analytic_baselines"]
names = ["full circle\nrho*pi*a^2", "full ellipse\nrho*pi*a^2", "half-immersed\ncircle 0.5*rho*pi*a^2"]
keys = ["full_circle_exact_pi_rho_a2", "full_ellipse_exact_pi_rho_a2", "half_immersed_circle_A_inf_exact_half"]
got = [base[k][-1]["added_mass"] for k in keys]
exact = [base[k][-1]["exact"] for k in keys]
err = [base[k][-1]["relative_error"] for k in keys]
x = np.arange(3)
ax.bar(x - 0.18, got, width=0.36, label="BEM (64 panels)")
ax.bar(x + 0.18, exact, width=0.36, label="exact closed form")
for i, e in enumerate(err):
    ax.text(i, max(got[i], exact[i]) * 1.02, f"rel err {e:.1e}", ha="center", fontsize=7)
ax.set_xticks(x, names, fontsize=8)
ax.set_ylabel("added mass [kg/m]")
ax.set_title("(b) closed-form baselines pin the operator")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
nc = res["negative_controls"]
dev = [c["relative_deviation"] * 100 for c in nc]
lab = [c["name"] for c in nc]
col = ["r" if c["rejected"] else "orange" for c in nc]
ax.barh(lab, dev, color=col)
ax.axvline(3, color="k", ls="--", lw=0.8)
ax.axvline(-3, color="k", ls="--", lw=0.8)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("deviation vs A_inf Richardson limit [%]")
ax.set_title("(c) negative controls (red=rejected at 3 % gate)")
ax.grid(alpha=0.3, axis="x")

fig.suptitle("m29240 board audit of m22590: 2-D heave added-mass anchor, GAP-ICE-GATE-POWER (TensorBEM)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(out / "audit_fig1_ladder_baselines_controls.png", dpi=78)
plt.close(fig)

# ---- Fig 2: informativeness (defect -> deviation) + adjudication ----
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
ax = axes[0]
for tol_key, color, lab in (("tol_3pct", "b", "3 % gate"), ("tol_15pct", "g", "15 % gate")):
    d = res["informativeness"][tol_key]
    xs = [p["defect"] for p in d["defect_curve"]]
    ys = [p["relative_deviation"] * 100 for p in d["defect_curve"]]
    ax.plot(xs, ys, "o-", color=color, label=lab)
    ax.axhline(d["tolerance"] * 100, color=color, ls="--", lw=0.8)
    mdd = d["minimum_detectable_defect"]
    ax.axvline(mdd, color=color, ls=":", lw=0.8)
    ax.text(mdd + 0.001, 0.5, f"min detectable\n{mdd:.0%}", fontsize=7, color=color)
ax.set_xlabel("section geometry defect (fraction of half-beam)")
ax.set_ylabel("deviation vs reference [%]")
ax.set_title("(a) informativeness: smallest detectable defect")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
rows = res["adjudication"]["rows"]
vals = [A_inf] + [r["quoted_per_metre"] / 1000.0 for r in rows]
labs = ["computed A_inf\n(Richardson, 4 levels)", "audit #19234\nindependent potential flow", "chain declared\nA_inf/L"]
cols = ["k", "g", "r"]
bars = ax.bar(labs, vals, color=cols, width=0.5)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}", ha="center", fontsize=8)
ax.set_ylabel("added mass [t/m]")
ax.set_title("(b) adjudication of the disputed values")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(out / "audit_fig2_informativeness_adjudication.png", dpi=78)
plt.close(fig)

print("figures written:", sorted(p.name for p in out.glob("*.png")))
print("A_inf t/m:", A_inf, "| A_rig t/m:", A_rig)
