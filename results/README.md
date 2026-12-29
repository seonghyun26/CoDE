# Final results

The tracked affinity CSVs are under `task1-affinity/methods/`. Each method uses the same schema. The source column distinguishes recorded paper values from re-evaluated predictions.

Run `python script/method_results.py` from the repository root to check the 28 CSVs and 340 rows using only Python and the tracked files. Use `python script/method_results.py --method deepdta` to print a single table. The default command checks structure and coverage. It does not recompute scores.

Use `python script/method_results.py --rebuild` only with the archived experiments under `exps/task1/`, including the probe, native, CASF and per-seed baseline results. The exporter stages the full set before replacing any CSV. It rejects missing rows or metrics, duplicate keys, and reduced sample or seed counts. Review the diff before committing changes.

| Local directory | Contents |
|---|---|
| `exps/pretrain/` | Encoder training runs, checkpoints and logs |
| `exps/task1/` | Probe results, baseline scores, predictions and logs |
| `exps/task1/native/` | Native training runs for baseline models |
| `exps/task1/models/` | Saved baseline models by method, split and seed |
| `exps/task2/` | Generator runs, samples and logs |
| `exps/task2/evaluation/` | Per-method ligand generation evaluations |
| `exps/log/` | Earlier project-wide logs and TensorBoard runs |

The project checkpoint distribution is documented in [model](../model/README.md).
