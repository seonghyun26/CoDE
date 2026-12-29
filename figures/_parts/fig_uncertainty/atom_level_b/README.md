# Atom/residue-level B factor decoding (2026-09-23)

Run everything from `exps/task1/_shared/260923_atom_level_b/`, which holds the token caches and
each model's checkout, as `python <repo>/figures/_parts/fig_uncertainty/atom_level_b/<script>.py`. The scripts
find the repository from their own location and read and write their working files relative to that folder.
Figures and tables are in `figures/fig-uncertainty/representation/three-level/` (see its README).

1. `build_atom_table.py`: pocket heavy atoms of the 732 CL3 complexes with B, coordinates and ligand distance. Writes `atoms2.pkl`.
2. Token extraction, one script per model:
   - `extract_patch_tokens.py {CoE,CoDE}`: CPU, about 6 min each.
   - `extract_profsa_atom_tokens.py`: needs the UniCore venv (`$PROFSA_VENV`). Writes to `profsa/`.
   - `extract_esm2_pocket_tokens.py`: writes to `esm2/`.
   - `extract_ipnet_tokens.py --out ipnet/ipnet_atom_tokens.pkl`: imports the IPDiff checkout in `ipnet/src/`.
   - `extract_cheapnet_tokens.py`: imports the CheapNet checkout in `cheapnet/src/` and writes to `cheapnet/`.

   Each model folder in the results directory has a README describing its environment and checks.
3. `atom_token_decode.py --models CoE,CoDE,ProFSA,CheapNet,IPNet,IPNet-prefusion,ESM-2 --tag all7 [--exclude cheapnet_seen.txt]`: residue/atom MLP decoding with bootstrap CIs.
4. Complex contact B factor across all 8 models: `complex_interface5_mlp.py` (plotted) and `complex_interface5_oof.py`
   (nested ridge) write their OOF predictions straight into the figure folder. `complex_interface_decode.py` compares
   the 5 Å cutoff with the 1/d²-weighted definition under the ridge decoder (the appendix's "no score moves by more
   than 0.02").

Then copy the remaining CSVs into the figure folder and run `cd figures && python -m _parts.fig_uncertainty.three_level`.

The complex-level B value the affinity panel bins on is built here too. It needs only the PDBbind structures,
so it can run from any directory: `build_interface_b.py` writes the 5 Å contact B factor (`b_interface5`, `_z`) to
`figures/fig-uncertainty/affinity/metric-review/ranking-by-metric-filtered-cl3/interface-b-factor-5A.csv`.
