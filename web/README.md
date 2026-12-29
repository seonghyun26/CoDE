# web/ — Drug Design Viewer

One CrossDocked pocket, one generated ligand per method, side by side: a square 3D
panel each with synchronised cameras, and that molecule's Vina / quality / pose numbers
underneath. Static and server-less — no backend, no build step at view time.

```
web/
├── build.py          reads exps/task2/evaluation/, writes site/
├── src/index.html    the viewer (edit this; build.py copies it into site/)
└── site/             the built site — open it, or serve it
    ├── index.html
    └── data/
        ├── manifest.json          methods, pockets, metric schema, poses, provenance
        ├── targets/target_NN.json every method's molecules for that pocket, columnar
        └── struct/target_NN/
            ├── pocket.pdb         the shared 10 Å crop
            ├── ref.sdf            the deposited crystal ligand
            └── <Method>.sdf       record i == that method's mol_idx i
```

```bash
python3 web/build.py                     # write web/site/   (needs rdkit + torch)
python3 web/build.py --limit-targets 3   # smoke build
python3 web/build.py --check             # verify the joins, write nothing

bash web/serve.sh                        # http://localhost:8741
bash web/serve.sh --https                # self-signed, for direct access
```

`serve.sh` binds **127.0.0.1 only**: `0.0.0.0` would publish an unauthenticated page to every
network the server is on. Reach it with

```bash
ssh -N -L 8741:localhost:8741 <server>   # then http://localhost:8741
```

which is also a secure context, so the browser drops the "Not secure" label and the
clipboard API works. `HOST=<LAN address> bash web/serve.sh` opens it to the LAN instead.

Use the voxbind env's python (`conda run -n voxbind python web/build.py`) — the builder needs rdkit and torch.
Editing only the viewer? Change `src/index.html` and copy it over `site/index.html`;
a full rebuild is only needed when the data changes.

## What is in it

The six published baselines (AR, DecompDiff, DiffSBDD, FuncBind, Pocket2Mol, TargetDiff)
and ours, **VoxBind** and **CoDE** — 79 pockets, 61,038 molecules, ~121 MB. The pockets are
the 79 density pockets Table 3 is computed on
(`exps/task2/evaluation/_shared/pocket_sets/density_pockets_selected.json`, the tables'
`in_density79`); the other 21 CrossDocked test pockets have no usable X-ray map, so no
density-conditioned arm was sampled there. `--all-pockets` builds all 100. The roster is
**discovered**, not hardcoded: any folder under `exps/task2/evaluation/` with both
per-molecule tables and molecules on disk becomes a panel. The other `VoxBind*` / `Ours*` /
`Fusion*` folders are skipped by default (`--methods` or `--include-ours` builds them),
because most of them are partial copies of runs from other boxes.

Ours (`OURS_PUBLISHED` in `build.py` maps the bundle folder to the name the viewer shows):

| shown as | bundle folder | Table 3 row | run | in the viewer |
|---|---|---|---|---|
| VoxBind | `VoxBind-sig0.9-ep350` | VoxBind σ=0.9 | `voxbind/exps/exp_sig0.9_v2`, σ=0.9, ep350, 100 per pocket | Vina + quality; PoseCheck and PoseBusters were never run on it |
| CoDE | `VoxBind-Ours` | VoxBind + CDG | `voxbind/exps/voxbind_frozenenc_atomblob7_v2p1_sig0.9`, σ=0.9, ep350, 100 per pocket | all four; PoseCheck against the 10 Å crop, like TargetDiff (the other five baselines use the whole receptor; clashes outside the crop are not counted; Settings says so) |

Their Vina is the baselines' protocol (whole receptor, exhaustiveness 32), and the viewer's
pooled Vina mean / median, QED and SA reproduce `exps/reports/table_drug_design.tex`
for all eight methods. This VoxBind is not `VoxBind-base-ep350-n100`, the 8-GPU
ep350 run: the two share 38 of 7,879 molecules.

Every stored molecule is shown, valid or not. TargetDiff's 511 invalid ones in the 79
pockets (RDKit cannot sanitise them, or they have disconnected fragments; the other five
baselines have none) follow its 7,287 scored ones, carry an **invalid** tag and no numbers, and are left out of
the statistics, which stay on Table 3's molecules. A molecule whose structure cannot be
drawn says **visualization failed** in its panel.

**DecompDiff-prior25**, a separate DecompDiff sampling run (reference prior, 25 per pocket,
2,035 molecules over 97 pockets, read from `exps/task2/native/decompdiff/eval_results_refprior25/`), is not
a Table 3 baseline and is not published. `--methods DecompDiff-prior25,...` still builds it
(`EVAL_PT_METHODS` in `build.py`).

## The two things the build measures rather than assumes

**Molecule order.** The canonical sequence is the meta bundle's
(`<M>{,_part2,_gap}.pt`, the rule the task-2 results collector follows), or — for a
metrics.py tree — the `metrics.json` `samples` list, *not* the SDF's own order
(in the 79 pockets TargetDiff's `samples.sdf` holds 7,798 generated where `mol_idx` counts
the 7,287 valid; the 511 invalid records come after them, in SDF order). SDF record *i* is
the row whose `mol_idx` is *i*, verified at 44,756/44,756.

**Every join.** Each table's SMILES at `mol_idx` is compared against the structure's
own, **stereochemistry ignored**; all 30 (method, evaluation) pairs join at 100%. Below 99%
the build falls back to `(target, SMILES)` and says so in the manifest and on the panel.
Stereo is ignored because the docking pass (`frozenenc_probes/run_docking_eval.py`) writes
its SMILES without it. Compared with it, TargetDiff's docking table agreed at 34%. That was
read as "a different molecule set", and only 2,511 of its 7,287 molecules got a Vina number
(builds up to 2026-10-14). Without stereo it is the same molecules in the same order, and
all 7,287 do. Missing values are empty, never `nan`, and sort last.

## One molecule, not the whole file

A panel shows one molecule, but a method's SDF for a pocket holds ~100 of them. Fetching
the file to draw one record cost 1.3 MB per pocket and used 1% of it.

So `build.py` measures **each record's byte length** and ships them in the shard as
`spans: {<Method>: [n0, n1, …]}` (lengths, not offsets -- the viewer prefix-sums them,
which keeps the shard ~3 KB larger instead of ~20 KB). The viewer then asks for one
record with an HTTP `Range` header:

```
per pocket   1,420 KB  ->  132 KB     (6 molecules = 10.6 KB, all 206 Partial Content)
```

A server that ignores `Range` answers 200 with the whole body; the viewer detects that,
caches it and slices locally, so the page is correct either way. Python's
`http.server` is one of those, so `serve.sh` carries a small 206-capable handler;
Hugging Face's CDN supports ranges already.

Structure text is held in a bounded LRU (the last 8 pockets). Before that it was an
unbounded map, which reached ~139 MB of strings after browsing all 100 pockets.

## Poses

The viewer offers **Docked / Minimized / Generated**. For the six bundle baselines only
*generated* exists: the per-molecule tables carry Vina's *scores* but never its
coordinates, and no `.pdbqt` or docked/minimised SDF is anywhere under
`exps/task2/evaluation/`. A pose button is enabled when any method has that pose;
methods without it are greyed over.

DecompDiff-prior25 (not published, see above) does have them: its eval dump keeps Vina's PDBQT output, whose atoms
are reordered. `map_pose` infers bonds from the docked coordinates and substructure-matches
the generated molecule's skeleton onto them, so the written record is the generated
molecule with docked coordinates (4,050 / 4,070 mapped; the rest are left empty rather
than guessed). The same match gives its **redock RMSD** (symmetry-aware, no realignment),
the only method with one.
Producing them means re-docking, which needs the full receptor — also not on this box
(everything here is scored against the 10 Å crop). The unavailable buttons are disabled
and say so on hover rather than quietly showing the generated pose under another name.

To add them, drop files at:

```
exps/task2/evaluation/<Method>/poses/{minimized,docked}/target_NN.sdf
```

one record per molecule **in the same order as the generated SDF**, then re-run
`build.py`. It refuses any file whose record count disagrees, because a mismatch would
pair the wrong pose with the wrong numbers.

## Interactions

Each panel's eyes draw its interactions as dumbbells: a bead on every atom involved and
a bar between them. H-bond, hydrophobic and the types with no PoseCheck row (ionic,
π-stacking, cation–π, halogen, metal) come from NGL's contact engine, used hidden only
for its `getContactData()`. Pocket and ligand are concatenated for it, which puts them
in models 0 and 1, and NGL drops every cross-model contact unless
`masterModelIndex` names one of them; with the default not a single ligand–pocket
contact survived. vdW contacts are not an NGL type, so `vdwPairs()` applies ProLIF's
rule (distance ≤ sum of vdW radii, MDAnalysis radii, tolerance 0) and draws the closest
pair per residue, as ProLIF counts per residue. Heavy atoms only, so counts can differ
from PoseCheck's.

## PoseBusters checks

The bundle's per-molecule PoseBusters CSV has its 20 individual checks; the shard
carries them as one column, `pb_fail`, a bitmask over `manifest.pb_tests` (bit i = the
i-th check failed). The panel's PoseBusters row folds open onto the checks that
molecule failed. Verified: the number of set bits equals `n_checks - n_pass` for every
molecule.

## Statistics

One section holds the pocket: its header carries the Pose and Show controls and Capture
all, and its body the mean / median per method and, under it, four density charts
(Gaussian KDE, unit area, pooled 1st–99th percentile range). Each chart's metric selector
sits where its x-axis title would, with the unit beside it when the metric has one.
Clashes and strain span several orders of magnitude, so their charts use log10(1 + v)
(ticks 0, 1, 10, 100, …; "log scale" beside the selector). The reference ligand is one
value, drawn as a vertical dotted line labelled "Ref." (on its left near the right edge). The eye beside a method, in its colour, shows or
hides its curve; the one in the corner toggles every method; the reference has no eye.
The axes are fixed by every method, so toggling never rescales them. Resting the mouse on a
method's row for 0.4 s (`DIST_FOCUS_MS`) draws its curves on top and thicker and fades the
others; leaving the table restores them. Colours are the
figures' approved palette (see `palette.md`).

**High affinity** follows TargetDiff's `compute_high_affinity`. It is the share of a
pocket's docked molecules with Vina Dock `<=` the reference ligand's, where the reference
is the one docked in the **same run** as the method. Pockets with fewer than 50 docked
molecules are left out of the average. The five baselines are measured against
`exps/task2/evaluation/Reference/eval/per_pocket` (their `evaluate_from_meta` run).
TargetDiff, VoxBind and CoDE are measured against the `ref_vina_dock` in their own
`samples/eval_docking_results_full79.json`. An arm whose Vina came from `metrics.py`
(e.g. `VoxBind-base-ep350-n100`, `--include-ours`) uses each target's `metrics.json`
reference. `eval/vina_docking/results.json` `source` decides which. Averaged over the 79 pockets, this reproduces
every high-affinity cell of `table_drug_design.tex`. One shared reference instead moves
them by up to 2 points, because Vina's dock search uses a random seed and a re-docked
reference differs from run to run.

## Publishing: Hugging Face Space

`site/` is a plain static directory, and the viewer reads `data/` by relative path, so
it publishes unchanged as a **static Space** (page and data together, private by
default, so only people with access who are logged in can open it):

```bash
# one-time
conda create -n hfspace python=3.11 && conda run -n hfspace pip install -U huggingface_hub
conda run -n hfspace hf auth login      # a WRITE token

# every time the data or the viewer changes
python web/build.py            # (voxbind env) rebuild site/
bash web/deploy_space.sh       # -> https://huggingface.co/spaces/<you>/drug-design-viewer
OWNER=<org> bash web/deploy_space.sh   # under an organisation instead
```

`deploy_space.sh` creates the Space if it is missing (`sdk: static`), uploads `site/`
replacing `data/**` wholesale so nothing stale lingers, and writes the Space card from
`space/README.md`. Edit the viewer in `src/`, never on the Hub.

**Automatic for the page, manual for the data.** `.github/workflows/deploy-space.yml`
uploads `src/index.html` (and the Space card) to the Space on every push to `main` that
changes them, using the repository secret `HF_TOKEN`. The data cannot go that way: it
is built from `exps/task2/evaluation/`, which is not in git, so a data change is
still `build.py` + `deploy_space.sh` on the machine that holds `results/`. A viewer change that needs new data
columns should therefore be pushed together with, or after, a data deploy. `site/` is
not committed (`web/.gitignore`).

A GitHub Pages page with `data/` in a Hugging Face dataset also works (HF's `resolve`
answers cross-origin `Range` requests with 206 and echoes the Origin, verified), but
both must then be public, and the viewer would need a data base-URL option.

The Reference row's Vina (Score / Min / Dock) is the baselines' run,
`exps/task2/evaluation/Reference/eval/per_pocket` (Table 3's Reference row).
`--reference-vina <file>` overrides its Dock with a `{ligand_filename: kcal/mol}` JSON.
