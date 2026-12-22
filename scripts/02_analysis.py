#!/usr/bin/env python3
"""Statistical analyses reported in the manuscript.

Reads results/RHO_clinvar_missense_annotated.csv and results/RHO_residue_features.csv
(produced by 01_build_dataset.py) and prints every number quoted in the Results,
writing the two supplementary tables.

Output: results/Table1_PLP_missed_by_AlphaMissense.csv
        results/Table2_prioritised_intradiscal_VUS.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "input"
OUT = ROOT / "results"

SEED = 1
N_PERM = 5000
GLYC_SITES = {2, 3, 4, 15, 16, 17}      # N-glycosylation sequons Asn2-Thr4, Asn15-Thr17
VXPX_START = 342                         # C-terminal ciliary targeting motif, 342-348
RSA_CUTOFF = 0.25                        # chosen thresholds for the VUS filter
DIST_CUTOFF = 16.0


def motif_class(pos):
    if pos >= VXPX_START:
        return "CTS VxPx (342-348)"
    if pos in GLYC_SITES:
        return "glyc. sequon N2/T4, N15/T17"
    return "other"


def main():
    d = pd.read_csv(OUT / "RHO_clinvar_missense_annotated.csv")
    feat = pd.read_csv(OUT / "RHO_residue_features.csv")
    am = pd.read_csv(IN / "AF-P08100-F1-aa-substitutions.csv")

    uniq = d.drop_duplicates("protein_variant").copy()
    uniq["motif"] = uniq.pos.map(motif_class)
    print(f"unique missense variants: {len(uniq)}")
    print(uniq.group.value_counts().to_dict())

    # --- 3.1 compartment enrichment -------------------------------------
    plp = uniq[uniq.group == "P/LP"]
    comps = ["intradiscal", "TM", "cytoplasmic"]
    obs = plp.comp.value_counts().reindex(comps)
    length = feat.comp.value_counts().reindex(comps)
    exp = length / length.sum() * obs.sum()
    chi2, p = stats.chisquare(obs, exp)
    print("\n[3.1] P/LP per compartment:", obs.to_dict())
    print("     residues per compartment:", length.to_dict())
    print("     variants per residue:", (obs / length).round(2).to_dict())
    print(f"     chi-square = {chi2:.1f}, p = {p:.2e}")

    # --- 3.2 AlphaMissense performance ----------------------------------
    sens = (plp.am_class == "LPath").mean()
    print(f"\n[3.2] sensitivity on P/LP: {(plp.am_class == 'LPath').sum()}/{len(plp)} = {sens:.3f}")
    for motif, g in plp.groupby("motif"):
        print(f"     {motif}: {(g.am_class == 'LPath').sum()}/{len(g)} LPath, "
              f"median score {g.am_pathogenicity.median():.3f}")

    am = am.assign(pos=am.protein_variant.str[1:-1].astype(int)).merge(
        feat[["pos", "comp"]], on="pos")
    am["plp"] = am.protein_variant.isin(set(plp.protein_variant))
    print(f"     AUC, whole protein: {roc_auc_score(am.plp, am.am_pathogenicity):.3f}")
    for c in comps:
        s = am[am.comp == c]
        print(f"     AUC, {c}: {roc_auc_score(s.plp, s.am_pathogenicity):.3f}")

    at23 = am[am.pos == 23].sort_values("am_pathogenicity", ascending=False)
    print(f"     Pro23: all 19 substitutions {at23.am_pathogenicity.min():.3f}"
          f"-{at23.am_pathogenicity.max():.3f}, "
          f"all LPath = {(at23.am_class == 'LPath').all()}")
    for v in ("P23H", "N15S", "I290N"):
        row = uniq[uniq.protein_variant == v]
        if len(row):
            r = row.iloc[0]
            print(f"     {v}: {r.cls}, score {r.am_pathogenicity:.3f} ({r.am_class}), "
                  f"pLDDT {r.plddt:.1f}")

    missed = plp[plp.am_class != "LPath"].sort_values("pos")
    missed[["protein_variant", "cdna", "vid", "cls", "review", "am_pathogenicity",
            "am_class", "plddt", "rsa", "comp", "motif"]].round(3).to_csv(
        OUT / "Table1_PLP_missed_by_AlphaMissense.csv", index=False)
    print(f"     Table 1: {len(missed)} P/LP variants not called likely pathogenic")

    # --- 3.3 Pro23 neighbourhood ----------------------------------------
    p23 = feat[feat.pos == 23].iloc[0]
    print(f"\n[3.3] Pro23: pLDDT {p23.plddt:.1f}, RSA {p23.rsa:.2f}")
    intra = feat[(feat.comp == "intradiscal") & (feat.pos != 23)].copy()
    intra["plp"] = intra.pos.isin(set(plp.pos))
    print(f"     {intra.plp.sum()} of {len(intra)} intradiscal residues carry a P/LP variant")

    rng = np.random.default_rng(SEED)
    for cut in range(4, 17):
        shell = intra.d_P23 <= cut
        frac = intra[shell].plp.mean()
        null = np.array([intra.plp.values[rng.permutation(len(intra))][shell.values].mean()
                         for _ in range(N_PERM)])
        pval = (np.sum(null >= frac) + 1) / (N_PERM + 1)
        flag = "*" if pval < 0.05 else " "
        print(f"     {cut:2d} A: {intra[shell].plp.sum():2d}/{int(shell.sum()):2d} inside "
              f"({frac:.3f}) vs {intra[~shell].plp.mean():.3f} outside, p = {pval:.3f} {flag}")

    shell8 = intra.d_P23 <= 8
    shell8_bov = intra.d_P23_1U19 <= 8
    print(f"     8 A shell in AF model: {int(shell8.sum())} residues, "
          f"{int(intra[shell8].plp.sum())} with P/LP")
    print(f"     8 A shell in 1U19:     {int(shell8_bov.sum())} residues, "
          f"{int(intra[shell8_bov].plp.sum())} with P/LP")
    print(f"     max distance of a P/LP intradiscal residue: {intra[intra.plp].d_P23.max():.1f} A")

    u = stats.mannwhitneyu(intra[intra.plp].rsa, intra[~intra.plp].rsa)
    print(f"     RSA intradiscal, P/LP {intra[intra.plp].rsa.median():.2f} vs "
          f"{intra[~intra.plp].rsa.median():.2f}, p = {u.pvalue:.1e}")
    vus = uniq[uniq.group == "VUS"]
    u2 = stats.mannwhitneyu(plp.rsa, vus.rsa)
    print(f"     RSA whole protein, P/LP {plp.rsa.median():.3f} vs VUS "
          f"{vus.rsa.median():.3f}, p = {u2.pvalue:.1e}")

    # --- 3.4 VUS prioritisation -----------------------------------------
    vi = vus[vus.comp == "intradiscal"]
    sel = vi[(vi.am_class == "LPath") & (vi.rsa < RSA_CUTOFF) & (vi.d_P23 <= DIST_CUTOFF)]
    sel[["protein_variant", "cdna", "vid", "am_pathogenicity", "plddt", "rsa",
         "d_P23"]].sort_values("d_P23").round(3).to_csv(
        OUT / "Table2_prioritised_intradiscal_VUS.csv", index=False)
    print(f"\n[3.4] {len(sel)} of {len(vi)} intradiscal VUS pass all three criteria")
    blind = vus[vus.pos.isin(GLYC_SITES) | (vus.pos >= VXPX_START)]
    print(f"     {len(blind)} VUS lie in motifs where AlphaMissense is uninformative: "
          f"{', '.join(sorted(blind.protein_variant))}")


if __name__ == "__main__":
    main()
