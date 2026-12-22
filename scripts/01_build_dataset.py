#!/usr/bin/env python3
"""Build the annotated RHO missense variant table.

Retrieves RHO variant records from ClinVar, keeps single-residue missense
variants on NM_000539.3, and annotates each with its AlphaMissense score,
AlphaFold pLDDT, relative solvent accessibility, topological compartment and
minimum heavy-atom distance to Pro23 (in AF-P08100-F1 and in PDB 1U19).

Output: results/RHO_clinvar_missense_annotated.csv

Requires network access to eutils.ncbi.nlm.nih.gov and rest.uniprot.org.
"""
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, ShrakeRupley
from Bio.PDB.Polypeptide import index_to_one, three_to_index

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "input"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
QUERY = "RHO[gene] AND single_gene[prop]"
TRANSCRIPT = "NM_000539.3"

# Theoretical maximum solvent accessibility, Tien et al. 2013 (PLoS One 8:e80635)
MAX_ASA = {"A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225, "E": 223,
           "G": 104, "H": 224, "I": 197, "L": 201, "K": 236, "M": 224, "F": 240,
           "P": 159, "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174}

AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
       "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
       "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
       "Tyr": "Y", "Val": "V"}


def fetch_clinvar():
    """Return a DataFrame of ClinVar summary records for RHO."""
    url = f"{EUTILS}/esearch.fcgi?db=clinvar&term={urllib.parse.quote(QUERY)}&retmax=2000&retmode=json"
    ids = json.loads(urllib.request.urlopen(url, timeout=60).read())["esearchresult"]["idlist"]
    print(f"ClinVar returned {len(ids)} records")
    rows = []
    for i in range(0, len(ids), 200):
        q = f"{EUTILS}/esummary.fcgi?db=clinvar&retmode=json&id=" + ",".join(ids[i:i + 200])
        data = json.loads(urllib.request.urlopen(q, timeout=120).read())["result"]
        for uid in data["uids"]:
            rec = data[uid]
            germ = rec.get("germline_classification", {})
            rows.append({
                "vid": uid,
                "title": rec.get("title", ""),
                "cls": germ.get("description", ""),
                "review": germ.get("review_status", ""),
                "traits": ";".join(t.get("trait_name", "") for t in germ.get("trait_set", [])),
            })
        time.sleep(0.4)
    return pd.DataFrame(rows)


def parse_missense(clinvar):
    """Keep single-residue missense variants on the MANE Select transcript."""
    pat = re.compile(
        rf"{re.escape(TRANSCRIPT)}\(RHO\):(c\.[^ ]+) \(p\.([A-Z][a-z]{{2}})(\d+)([A-Z][a-z]{{2}})\)$")
    rows = []
    for _, r in clinvar.iterrows():
        m = pat.match(r.title)
        if m and m.group(2) in AA3 and m.group(4) in AA3:
            rows.append({"vid": r.vid, "cdna": m.group(1), "pos": int(m.group(3)),
                         "ref": AA3[m.group(2)], "alt": AA3[m.group(4)],
                         "cls": r.cls, "review": r.review, "traits": r.traits})
    out = pd.DataFrame(rows)
    out["protein_variant"] = out.ref + out.pos.astype(str) + out.alt
    return out


def group_classification(c):
    if c in ("Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"):
        return "P/LP"
    if c in ("Benign", "Likely benign", "Benign/Likely benign"):
        return "B/LB"
    if c == "Uncertain significance":
        return "VUS"
    return "other"


def uniprot_topology():
    """Topological domains, transmembrane helices and sites from UniProt P08100."""
    up = json.loads(urllib.request.urlopen(
        "https://rest.uniprot.org/uniprotkb/P08100.json", timeout=60).read())
    print("UniProt entry version", up["entryAudit"]["entryVersion"])
    keep = {"Topological domain", "Transmembrane", "Glycosylation",
            "Disulfide bond", "Modified residue", "Site", "Binding site"}
    return [(f["type"], f.get("description", ""),
             f["location"]["start"]["value"], f["location"]["end"]["value"])
            for f in up["features"] if f["type"] in keep]


def residue_features(pdb_path, chain_id="A", with_sasa=True):
    """Per-residue one-letter code, pLDDT (B-factor of CA), SASA and coordinates."""
    structure = PDBParser(QUIET=True).get_structure("s", pdb_path)
    model = structure[0]
    if with_sasa:
        ShrakeRupley().compute(model, level="R")
    out = {}
    for res in model[chain_id]:
        if res.id[0] != " ":
            continue
        one = index_to_one(three_to_index(res.get_resname()))
        coords = np.array([a.coord for a in res if a.element != "H"])
        out[res.id[1]] = {
            "aa": one,
            "plddt": res["CA"].get_bfactor() if "CA" in res else np.nan,
            "rsa": min(res.sasa / MAX_ASA[one], 1.5) if with_sasa else np.nan,
            "coords": coords,
        }
    return out


def min_distance(coords_a, coords_b):
    return float(np.min(np.linalg.norm(coords_a[:, None, :] - coords_b[None, :, :], axis=2)))


def compartment(pos, topo):
    for kind, desc, start, end in topo:
        if kind == "Topological domain" and start <= pos <= end:
            # UniProt "Extracellular" is the intradiscal side in rod outer segments
            return "intradiscal" if desc == "Extracellular" else "cytoplasmic"
        if kind == "Transmembrane" and start <= pos <= end:
            return "TM"
    return None


def main():
    clinvar = fetch_clinvar()
    missense = parse_missense(clinvar)
    missense["group"] = missense.cls.map(group_classification)
    print(f"{len(missense)} missense records, "
          f"{missense.protein_variant.nunique()} unique protein variants")

    am = pd.read_csv(IN / "AF-P08100-F1-aa-substitutions.csv")
    missense = missense.merge(am, on="protein_variant", how="left")

    topo = uniprot_topology()
    af = residue_features(IN / "AF_P08100.pdb")
    bov = residue_features(IN / "1U19_bovine_rhodopsin.pdb", with_sasa=False)

    seq = "".join(af[i]["aa"] for i in sorted(af))
    bad = [(p, r) for p, r in zip(missense.pos, missense.ref) if seq[p - 1] != r]
    assert not bad, f"reference residue mismatch: {bad[:5]}"

    feat = pd.DataFrame([{
        "pos": i,
        "aa": af[i]["aa"],
        "plddt": af[i]["plddt"],
        "rsa": af[i]["rsa"],
        "d_P23": min_distance(af[i]["coords"], af[23]["coords"]),
        "d_P23_1U19": (min_distance(bov[i]["coords"], bov[23]["coords"])
                       if i in bov and 23 in bov else np.nan),
    } for i in sorted(af)])
    feat["comp"] = feat.pos.map(lambda p: compartment(p, topo))

    annotated = missense.merge(feat, on="pos", how="left")
    path = OUT / "RHO_clinvar_missense_annotated.csv"
    annotated.to_csv(path, index=False)
    feat.to_csv(OUT / "RHO_residue_features.csv", index=False)
    print("wrote", path, len(annotated), "rows")


if __name__ == "__main__":
    main()
