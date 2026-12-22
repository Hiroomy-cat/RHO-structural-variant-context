#!/usr/bin/env python3
"""Generate Figures 1-3 of the manuscript.

Reads the tables written by 01_build_dataset.py and 02_analysis.py.
Output: results/figures/Fig1_sequence_map.png
        results/figures/Fig2_alphamissense_motifs.png
        results/figures/Fig3_Pro23_neighbourhood.png

Figure 4 (the Pro23 pocket) is a PyMOL rendering and is not produced here.
"""
import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "input"
OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SEED, N_PERM = 1, 5000
GLYC_SITES = {2, 3, 4, 15, 16, 17}
VXPX_START = 342
AMB_LO, AMB_HI = 0.34, 0.564          # AlphaMissense ambiguous zone
COL = {"intradiscal": "#4C72B0", "TM": "#8C8C8C", "cytoplasmic": "#DD8452"}


def style(base=9):
    plt.rcParams.update({
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": base - 2, "xtick.labelsize": base - 2,
        "ytick.labelsize": base - 2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left",
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left")


def strip_with_median(ax, labels, values, colors, jitter=0.12):
    rng = np.random.default_rng(0)
    for i, (vals, c) in enumerate(zip(values, colors)):
        vals = np.asarray(vals, dtype=float)
        ax.scatter(i + rng.uniform(-jitter, jitter, len(vals)), vals,
                   s=12, color=c, alpha=0.65, edgecolor="none")
        ax.plot([i - 0.25, i + 0.25], [np.median(vals)] * 2, color="black", lw=2)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)


def motif_class(pos):
    if pos >= VXPX_START:
        return "CTS VxPx (342-348)"
    if pos in GLYC_SITES:
        return "glyc. sequon N2/T4, N15/T17"
    return "other"


def topology():
    up = json.loads(urllib.request.urlopen(
        "https://rest.uniprot.org/uniprotkb/P08100.json", timeout=60).read())
    return [(f["type"], f.get("description", ""), f["location"]["start"]["value"],
             f["location"]["end"]["value"]) for f in up["features"]
            if f["type"] in {"Topological domain", "Transmembrane"}]


def figure1(uniq, feat, am, topo):
    posmean = am.groupby("pos").am_pathogenicity.mean()
    plp = uniq[uniq.group == "P/LP"]
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.4), sharex=True,
                            gridspec_kw=dict(height_ratios=[0.35, 1.6, 1.1], hspace=0.12))
    ax = axs[0]
    for kind, desc, s, e in topo:
        c = "TM" if kind == "Transmembrane" else (
            "intradiscal" if desc == "Extracellular" else "cytoplasmic")
        ax.axvspan(s - 0.5, e + 0.5, color=COL[c], lw=0)
        if kind == "Transmembrane":
            ax.text((s + e) / 2, 0.5, desc.split("=")[1], ha="center", va="center",
                    color="white", fontsize=7, fontweight="bold")
    ax.text(18, 0.5, "N", ha="center", va="center", color="white", fontsize=7, fontweight="bold")
    ax.text(329, 0.5, "C", ha="center", va="center", color="white", fontsize=7, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(0, 1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Intradiscal (blue), transmembrane helices 1-7 (grey), cytoplasmic (orange)",
                 fontsize=8)
    panel_letter(ax, "a", dy=1.3)

    ax = axs[1]
    ax.axhspan(AMB_LO, AMB_HI, color="#EEEEEE", lw=0, zorder=0)
    line, = ax.plot(posmean.index, posmean.values, color="#333333", lw=0.8, zorder=2)
    pts = ax.scatter(plp.pos, plp.am_pathogenicity, s=12, color="#C44E52",
                     edgecolor="none", zorder=3)
    ax.set_ylabel("AlphaMissense score")
    ax.set_ylim(-0.03, 1.08)
    ax.annotate("p.Pro23His", xy=(23, float(plp.loc[plp.protein_variant == "P23H",
                "am_pathogenicity"].iloc[0])), xytext=(30, 0.08), fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.annotate("VxPx ciliary\ntargeting motif", xy=(345, 0.2), xytext=(290, 0.06),
                fontsize=7, ha="right", arrowprops=dict(arrowstyle="-", lw=0.5))
    panel_letter(ax, "b")

    ax = axs[2]
    ax.plot(feat.pos, feat.plddt, color="#4C72B0", lw=0.9)
    for y in (50, 70, 90):
        ax.axhline(y, ls="--", lw=0.5, color="#999999")
    ax.set_ylabel("pLDDT")
    ax.set_xlabel("Residue (UniProt P08100 numbering)")
    ax.set_ylim(15, 102)
    ax.set_xlim(0, 349)
    ax.legend([line, pts], ["Panel b: mean AlphaMissense score (19 substitutions)",
                            "Panel b: ClinVar P/LP missense variant"],
              loc="lower left", fontsize=7, frameon=False)
    panel_letter(ax, "c")
    fig.savefig(FIG / "Fig1_sequence_map.png")
    plt.close(fig)


def figure2(uniq):
    plp = uniq[uniq.group == "P/LP"]
    vus = uniq[uniq.group == "VUS"]
    blb = uniq[uniq.group == "B/LB"]
    marks = {"other": ("o", "#C44E52", "P/LP, other sites"),
             "glyc. sequon N2/T4, N15/T17": ("s", "#4C72B0", "P/LP, glycosylation sequon"),
             "CTS VxPx (342-348)": ("^", "#DD8452", "P/LP, VxPx motif")}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4),
                            gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.32))
    ax = axs[0]
    ax.axhspan(AMB_LO, AMB_HI, color="#EEEEEE", lw=0, zorder=0)
    ax.scatter(vus.plddt, vus.am_pathogenicity, s=8, color="#B0B0B0", edgecolor="none",
               label=f"VUS (n = {len(vus)})", zorder=1)
    for key, (m, c, lab) in marks.items():
        g = plp[plp.motif == key]
        ax.scatter(g.plddt, g.am_pathogenicity, s=16, marker=m, color=c,
                   edgecolor="white", lw=0.3, label=f"{lab} (n = {len(g)})", zorder=3)
    ax.scatter(blb.plddt, blb.am_pathogenicity, s=22, marker="D", facecolor="none",
               edgecolor="black", lw=0.7, label=f"B/LB (n = {len(blb)})", zorder=4)
    ax.axhline(AMB_HI, ls="--", lw=0.6, color="#555555")
    for name, label, xytext in (("N15S", "p.Asn15Ser", (62, 0.12)),
                                ("P23H", "p.Pro23His", (40, 0.62))):
        r = plp[plp.protein_variant == name]
        if len(r):
            ax.annotate(label, xy=(r.plddt.iloc[0], r.am_pathogenicity.iloc[0]),
                        xytext=xytext, fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.set_xlabel("pLDDT of the variant residue")
    ax.set_ylabel("AlphaMissense score")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(25, 101)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2, fontsize=7,
              handletextpad=0.2, columnspacing=0.8, frameon=False)
    ax.set_title("P/LP variants scored low lie in sequence motifs")
    panel_letter(ax, "a")

    ax = axs[1]
    order = ["other", "glyc. sequon N2/T4, N15/T17", "CTS VxPx (342-348)"]
    labels = ["Other\nsites", "Glycosyl.\nsequons", "VxPx\nmotif"]
    ax.axhspan(AMB_LO, AMB_HI, color="#EEEEEE", lw=0, zorder=0)
    strip_with_median(ax, labels, [plp[plp.motif == k].am_pathogenicity.values for k in order],
                      [marks[k][1] for k in order])
    ax.axhline(AMB_HI, ls="--", lw=0.6, color="#555555")
    for i, k in enumerate(order):
        g = plp[plp.motif == k]
        ax.text(i, 1.07, f"{(g.am_class == 'LPath').sum()}/{len(g)}", ha="center", fontsize=7)
    ax.set_ylim(-0.03, 1.13)
    ax.set_ylabel("AlphaMissense score (P/LP only)")
    ax.set_title("Called pathogenic")
    panel_letter(ax, "b")
    fig.savefig(FIG / "Fig2_alphamissense_motifs.png")
    plt.close(fig)


def figure3(uniq, feat):
    plp_pos = set(uniq[uniq.group == "P/LP"].pos)
    intra = feat[(feat.comp == "intradiscal") & (feat.pos != 23)].copy()
    intra["plp"] = intra.pos.isin(plp_pos)
    rng = np.random.default_rng(SEED)
    rows = []
    for cut in range(4, 17):
        shell = intra.d_P23 <= cut
        frac = intra[shell].plp.mean()
        null = np.array([intra.plp.values[rng.permutation(len(intra))][shell.values].mean()
                         for _ in range(N_PERM)])
        rows.append({"cut": cut, "frac": frac, "frac_rest": intra[~shell].plp.mean(),
                     "p_perm": (np.sum(null >= frac) + 1) / (N_PERM + 1)})
    scan = pd.DataFrame(rows)
    sig = scan.p_perm < 0.05

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9),
                            gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.35))
    ax = axs[0]
    ax.plot(scan.cut, scan.frac, color="#C44E52", lw=1.2, zorder=2)
    ax.scatter(scan.cut[sig], scan.frac[sig], color="#C44E52", s=22, zorder=3)
    ax.scatter(scan.cut[~sig], scan.frac[~sig], facecolor="white", edgecolor="#C44E52",
               s=22, zorder=3)
    ax.plot(scan.cut, scan.frac_rest, color="#7F7F7F", lw=1.2, ls="--", zorder=2)
    ax.axhline(intra.plp.mean(), color="#BBBBBB", lw=0.6, ls=":")
    ax.text(16.3, scan.frac.iloc[-1], "inside shell", color="#A33A3E", fontsize=7, va="center")
    ax.text(16.3, scan.frac_rest.iloc[-1] + 0.02, "outside shell", color="#595959",
            fontsize=7, va="center")
    ax.text(8.6, intra.plp.mean() - 0.025, "all intradiscal residues", color="#6B6B6B", fontsize=7)
    ax.set_xlabel("Shell radius around Pro23 (A)")
    ax.set_ylabel("Residues with >=1 P/LP variant")
    ax.set_xlim(3.5, 19.5)
    ax.set_ylim(-0.03, 0.45)
    ax.set_title("P/LP sites concentrate within 8-16 A of Pro23")
    panel_letter(ax, "a")

    ax = axs[1]
    strip_with_median(ax, ["P/LP\nresidues", "Other\nresidues"],
                      [intra[intra.plp].rsa.values, intra[~intra.plp].rsa.values],
                      ["#C44E52", "#7F7F7F"])
    ax.set_ylabel("Relative solvent accessibility")
    ax.text(0, 1.08, f"n = {int(intra.plp.sum())}", ha="center", fontsize=7)
    ax.text(1, 1.08, f"n = {int((~intra.plp).sum())}", ha="center", fontsize=7)
    ax.set_ylim(-0.03, 1.15)
    ax.set_title("P/LP residues are buried")
    panel_letter(ax, "b")
    fig.savefig(FIG / "Fig3_Pro23_neighbourhood.png")
    plt.close(fig)


def main():
    style()
    uniq = pd.read_csv(OUT / "RHO_clinvar_missense_annotated.csv").drop_duplicates("protein_variant")
    uniq = uniq.assign(motif=uniq.pos.map(motif_class))
    feat = pd.read_csv(OUT / "RHO_residue_features.csv")
    am = pd.read_csv(IN / "AF-P08100-F1-aa-substitutions.csv")
    am = am.assign(pos=am.protein_variant.str[1:-1].astype(int))
    topo = topology()
    figure1(uniq, feat, am, topo)
    figure2(uniq)
    figure3(uniq, feat)
    print("wrote figures to", FIG)


if __name__ == "__main__":
    main()
