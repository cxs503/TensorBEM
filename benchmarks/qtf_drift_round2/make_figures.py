"""Generate the round-2 QTF-DRIFT report figures (convergence + I1/I2 split)."""
import json, math, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tensorbem.cylinder_drift import cylinder_wall_field

RHO = 1025.0; G = 9.81

def load_results():
    p = ROOT / "benchmarks/qtf_drift_round2/results_main.json"
    return json.load(open(p))

def main():
    study = load_results()
    levels = study["levels"]
    outdir = ROOT / "docs/case_qtf_drift_closed_form"
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- fig 1: off-diagonal |T_xx| error vs panels (per pair + median) ----
    fig, ax = plt.subplots(figsize=(7, 5))
    panels = [l["panels"] for l in levels]
    labels = [l["level"] for l in levels]
    pairs = {}
    for l in levels:
        for p in l["pairs"]:
            if p["diagonal"]:
                continue
            key = (p["i"], p["j"])
            pairs.setdefault(key, []).append(p["abs_error"])
    for key, errs in pairs.items():
        ax.plot(panels, errs, "o-", label=f"({key[0]},{key[1]}) ka=({levels[0]['ka'][key[0]]:.2f},{levels[0]['ka'][key[1]]:.2f})")
    med = [l["offdiagonal_median_error"] for l in levels]
    ax.plot(panels, med, "s--", color="k", lw=2, label="off-diag median")
    ax.axhline(0.10, color="r", ls=":", lw=1.5, label="10% case tolerance")
    ax.set_xscale("log")
    ax.set_xticks(panels); ax.set_xticklabels([f"{l}\n{p}" for l, p in zip(labels, panels)])
    ax.set_xlabel("panels (log)")
    ax.set_ylabel("off-diagonal |T_xx| relative error")
    ax.set_title("BEM-QTF-DRIFT round 2: off-diagonal QTF convergence (nodal recovery)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "qtf_r2_convergence.png", dpi=150)
    plt.close(fig)

    # ---- fig 2: I1 (surface) vs I2 (waterline) error split ----
    fig, ax = plt.subplots(figsize=(7, 5))
    for l in levels:
        surf = [p["surface_error"] for p in l["pairs"] if not p["diagonal"]]
        wl = [p["waterline_error"] for p in l["pairs"] if not p["diagonal"]]
        ax.scatter([np.median(surf)] * 1, [np.median(wl)] * 1, s=120,
                   label=f"{l['level']} (n={l['n_theta']},{l['n_z']})", alpha=0.8)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="equal error")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("median surface (I1) error")
    ax.set_ylabel("median waterline (I2) error")
    ax.set_title("BEM-QTF-DRIFT round 2: I1/I2 error decomposition")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "qtf_r2_i1i2_split.png", dpi=150)
    plt.close(fig)

    # ---- fig 3: closed-form |T_xx| map (reference) ----
    fig, ax = plt.subplots(figsize=(6, 5))
    ka = np.linspace(0.15, 1.6, 26)
    n_th = 512
    theta = (2 * math.pi / n_th) * np.arange(n_th, dtype=float)
    dtheta = 2 * math.pi / n_th
    T = np.zeros((len(ka), len(ka)))
    for i, ki in enumerate(ka):
        for j, kj in enumerate(ka):
            fi = cylinder_wall_field(ki, theta, m_max=14)
            fj = cylinder_wall_field(kj, theta, m_max=14)
            psi = fi["psi"] * np.conj(fj["psi"])
            dth = fi["dpsi_dtheta"] * np.conj(fj["dpsi_dtheta"])
            i1 = np.sum((dth + ki * kj * psi) * np.cos(theta)) * dtheta
            i2 = np.sum(psi * np.cos(theta)) * dtheta
            om_i = math.sqrt(G * ki); om_j = math.sqrt(G * kj)
            t = 0.25 * (G * G) / (om_i * om_j) * (1.0 / (ki + kj)) * i1 - 0.25 * G * i2
            T[i, j] = abs(t * RHO)
    im = ax.imshow(T, origin="lower", extent=[ka[0], ka[-1], ka[0], ka[-1]], cmap="viridis")
    ax.set_xlabel("ka_i"); ax.set_ylabel("ka_j")
    ax.set_title("Closed-form |T_xx| (N/m^2, MacCamy-Fuchs)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(outdir / "qtf_r2_closed_form_map.png", dpi=150)
    plt.close(fig)

    print("figures written to", outdir)

if __name__ == "__main__":
    main()
