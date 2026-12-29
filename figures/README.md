# Paper figures

## View the published panels

The [paper folder](paper/) contains one PDF per numbered figure, from
[Figure 1](paper/figure-01.pdf) through [Figure 29](paper/figure-29.pdf).
These PDFs preserve the embedded panels. Captions, labels and layout elements
typeset separately by the manuscript may be absent. Use the full submission PDF
to see the page layout.

To extract the panels again, use the original submission PDF with matching
figure numbering. Run commands from the repository root in the `voxbind`
environment.

```bash
python figures/extract_paper.py SUBMISSION.pdf --out figures/paper
```

## Redraw panels from the bundled inputs

The following commands need no training runs or model weights. They write PNG
and PDF files under `figures/fig-*/`. The overview command draws the schematics
and both scatter plots. Use the paper PDF for the final composite with 3D views.

```bash
python figures/draw.py --list
python figures/draw.py overview
python figures/draw.py fig-uncertainty-combined
python figures/draw.py fig-palette-methods fig-posecheck-strain-legend
```

- The overview scatter uses the [214 CASF predictions](_parts/fig_overview/casf2016.csv)
  from CDG v2 seed 0. The highlighted version uses 2p4y and 1vso unless the
  affinity viewer has saved a different selection.
- Figure 2 uses the [decoding statistics](fig-uncertainty/representation/three-level/three-level-decoding.csv)
  and the [CL3 contact B-factor tables](fig-uncertainty/affinity/metric-review/ranking-by-metric-filtered-cl3/).
  Rendering checks the three bin counts and medians against the 733 contacts.
  It does not refit the decoders.
- The [palette](fig-palette/method-palette-approved.json) and
  [target list](../task2-ligand_generation/evaluation/targets_p79.txt)
  are shared by the drawing tools. The PDF capture tests use `pypdf`.

For interactive notebook widgets and 3D viewers, install the additional dependencies with
`python -m pip install -e '.[viewers]'` from the project root.

## Redraw from experiment outputs

The commands below identify the plot families used for the other panels.
They require matching experiment outputs, comparison data or saved camera
views. The final affinity CSVs alone do not contain per-molecule measurements.
The public snapshot includes selected plot CSVs, including the Vina, JSD and PoseCheck tables. It omits raw run trees and
interactive session state. The extracted PDFs above can be used independently.

| Paper figures | Plot IDs or viewer | Inputs |
| --- | --- | --- |
| 3, 9–11 | `fig-vina-per-pocket-dock`, `fig-vina-per-atom`, `fig-baseline-dock-per-pocket` | Per-pocket docking results and matched method scores |
| 4, 12, 16 | `--viewer qual`, `fig-qual-comparisons` | Selected poses and saved 3D captures |
| 5, 14–15 | `posecheck`, `interaction`, `redock` | PoseCheck, interaction and redocking measurements |
| 6, 24–25 | `consistency` | Rigid-fragment RMSD and fragment sizes |
| 7, 26–28 | `posebusters` | PoseBusters checks and failure classifications |
| 8 | `fig-similarity-reference-bars` | Reference similarity scores |
| 13, 17–23 | `jsd` | Generated and reference molecule statistics. See the extracted panels for the curated macrocycle examples. |
| 29 | `--viewer ring` | The selected ring geometry and bond assignments |

See [draw.py](draw.py) for run locations under `exps/task2/` and the
`figures/_data/` layout, and [_parts](_parts/) for the input readers per
family. Some historical baselines use separate evaluation trees next to the
repository. Use `--ids` to inspect a family before running it.

```bash
python figures/draw.py --ids posecheck
python figures/draw.py fig-vina-per-pocket-dock
python figures/draw.py --viewer qual
python figures/draw.py --viewer ring
```

With the full experiment inputs, `bash figures/draw_all.sh --jobs 3` runs
the registered batches and reports failures in per-batch logs. Add
`--with-3d` to assemble saved captures. Use `--existing-only` to refresh
only previously rendered plots. The batch command covers exploratory variants
as well as manuscript panels.
