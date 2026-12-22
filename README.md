# RHO structural variant context

Analysis code and data for the coursework manuscript

> **Structural context predicts where AlphaMissense succeeds and fails for rhodopsin missense variants**
> Danilova O. A., ITMO University, *ITMO Structural Bioinformatics Reports*, 2026

The study asks, for human rhodopsin (*RHO*, UniProt P08100), whether the structural
position of a missense variant predicts how well AlphaMissense can judge it. It finds
that the predictor identifies 87.5 % of ClinVar pathogenic and likely pathogenic
variants overall, but none of the 13 in the C-terminal VxPx ciliary targeting motif,
and that pathogenic sites in the intradiscal domain are buried and lie within 16 Å of
Pro23.

## Layout

```
data/input/      input files, unchanged from their sources (see Provenance)
scripts/         the analysis pipeline, three steps, run in order
results/         everything the pipeline writes, including the manuscript figures
alphafold3/      AlphaFold 3 homodimer job and the script that reads its output
```

## Running the pipeline

Python 3.11 or later. Steps 1 and 3 need network access to
`eutils.ncbi.nlm.nih.gov` and `rest.uniprot.org`.

```bash
pip install -r requirements.txt
python scripts/01_build_dataset.py    # ClinVar retrieval + structural annotation
python scripts/02_analysis.py         # statistics, Tables 1 and 2
python scripts/03_figures.py          # Figures 1-3
```

`02_analysis.py` prints every number quoted in the Results section, in the order the
manuscript reports them, so the output can be read against the text.

| Script | Writes |
|---|---|
| `01_build_dataset.py` | `results/RHO_clinvar_missense_annotated.csv` (423 records, 409 unique variants), `results/RHO_residue_features.csv` (per-residue pLDDT, RSA, compartment, distance to Pro23) |
| `02_analysis.py` | `results/Table1_PLP_missed_by_AlphaMissense.csv`, `results/Table2_prioritised_intradiscal_VUS.csv` |
| `03_figures.py` | `results/figures/Fig1_sequence_map.png`, `Fig2_alphamissense_motifs.png`, `Fig3_Pro23_neighbourhood.png` |

The copies of Figures 1-3 committed here are the ones published in the manuscript;
re-running `03_figures.py` overwrites them with visually equivalent versions that may
differ slightly in font metrics. `results/figures/Fig4_Pro23_pocket.png` is the PyMOL
rendering used as Figure 4.

## Reproducibility

ClinVar is a live database, so `01_build_dataset.py` returns the records as they
stand on the day it is run. The manuscript reports the set retrieved on
**20 December 2026**: 724 ClinVar records, 423 missense records on NM_000539.3,
409 unique protein-level variants (144 P/LP, 226 VUS, 5 B/LB, 34 conflicting or
unclassified). That snapshot is committed as
`results/RHO_clinvar_missense_annotated.csv`; steps 2 and 3 run from the committed
file, so the published numbers and figures reproduce exactly without re-querying.

The permutation test uses `numpy.random.default_rng(1)` and 5000 relabellings.

## Provenance of the input files

| File | Source | Version / accession |
|---|---|---|
| `AF_P08100.pdb` | AlphaFold Protein Structure Database | AF-P08100-F1, AlphaFold Monomer v2.0 |
| `AF-P08100-F1-aa-substitutions.csv` | AlphaFold Protein Structure Database | AlphaMissense scores, all 6612 substitutions in P08100 |
| `1U19_bovine_rhodopsin.pdb` | Protein Data Bank | 1U19, bovine rhodopsin, 2.2 Å |
| ClinVar records | NCBI E-utilities, query `RHO[gene] AND single_gene[prop]` | accessed 20 December 2026 |
| Topology and sites | UniProt | P08100, entry version 250, accessed 20 December 2026 |

## Methods in brief

- **Variant set.** ClinVar titles matching `NM_000539.3(RHO):c.… (p.AaaNNNBbb)` are kept
  as single-residue missense variants and grouped into P/LP, B/LB, VUS and a residual
  group of conflicting or unclassified records.
- **Relative solvent accessibility.** Shrake–Rupley residue SASA (Biopython) divided by
  the theoretical maximum for that residue type (Tien et al. 2013, PLoS One 8:e80635).
- **Distance to Pro23.** Minimum heavy-atom distance, computed in AF-P08100-F1 and
  independently in 1U19.
- **Compartments.** UniProt topological domains; the UniProt label "extracellular" is
  the intradiscal side in rod outer segments and is named so throughout.
- **Motifs.** N-glycosylation sequons Asn2–Thr4 and Asn15–Thr17; VxPx ciliary targeting
  motif taken as residues 342–348.
- **Thresholds.** AlphaMissense's own: likely benign ≤ 0.34, ambiguous 0.34–0.564,
  likely pathogenic > 0.564. The VUS filter in Table 2 additionally uses RSA < 0.25 and
  a distance to Pro23 below 16 Å; both were chosen for this analysis and are not
  validated cutoffs.

## Licence

Code is released under the MIT Licence (see `LICENSE`). The input files in
`data/input/` remain under the terms of their original sources: AlphaFold DB entries
are CC-BY-4.0, PDB entries are in the public domain, and ClinVar and UniProt records
are subject to their own terms of use.
