"""Families that train and export predictions in the same native call."""

import os
import shutil

from baselines.training import Trainer, ROOT
from baselines.benchmark import V2, SPLITS


def short(split):
    return "v2" if split == V2 else split.removeprefix(V2 + "_")


class AEV(Trainer):
    environment = "aevplig"
    batched = True

    def prepare(self, splits):
        graphs = self.data / "graphs/aevplig_edrscc_graphs.pickle"
        for split in splits:
            reuse = ["--reuse", graphs] if graphs.exists() else []
            self.run("build_graphs.py", "--split", split, *reuse, "--out", graphs, cwd=self.root / "src")

    def fit_predict(self, seeds):
        cwd = self.root / "src"
        tag = "edrscc" if self.split == V2 else self.split
        cmd = self.run(
            "train_edrscc.py",
            "--split",
            self.split,
            "--tag",
            tag,
            "--seeds",
            *seeds,
            "--epochs",
            200,
            cwd=cwd,
        )
        for seed in seeds:
            self.keep(
                seed, cmd, self.root / f"output/trained_models/aevplig_edrscc_seed{seed}.model", copy=True
            )
        if self.split == V2:
            if not self.dry:
                shutil.copy2(
                    self.runs / "results/aevplig_edrscc.json", self.runs / f"results/aevplig_{V2}.json"
                )
            cmd = self.run("casf_eval.py", "--seeds", *seeds, "--dump_preds", cwd=cwd)
            for seed in seeds:
                self.keep(
                    seed,
                    cmd,
                    self.root / f"output/casf_ckpts/aevplig_casf_seed{seed}.model",
                    sub="casf",
                    copy=True,
                )


class CheapNet(Trainer):
    environment = "cheapcross"
    directory = "cheapnet/_edrscc"
    batched = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.env.update(
            LD_LIBRARY_PATH=os.pathsep.join(
                filter(None, [str(self.python.parents[1] / "lib"), os.getenv("LD_LIBRARY_PATH")])
            ),
            OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS", "2"),
        )

    def prepare(self, splits):
        for split in splits:
            if split == V2:
                self.run("make_data.py", "--split", split, "--num_process", 12, env={"OMP_NUM_THREADS": "1"})
                self.run("make_casf_data.py")
            else:
                self.run("make_cl_dataroots.py", "--splits", split)

    def fit_predict(self, seeds):
        self.run(
            "train_edrscc.py",
            "--out_dir", self.runs / "_edrscc",
            "--data_root",
            self.data / f"data_{self.split}",
            "--tag",
            self.split,
            "--seeds",
            *seeds,
        )
        if self.split == V2:
            cmd = self.run("train_casf_eval.py", "--out_dir", self.runs / "_edrscc", "--seeds", *seeds)
            for seed in seeds:
                self.keep(seed, cmd, self.root / f"ckpts_casf/cheapnet_casf_seed{seed}.pt", sub="casf")


class DTA(Trainer):
    environment = "dta"

    def prepare(self, splits):
        self.run("make_data.py")
        others = [s for s in splits if s != V2]
        if others:
            self.run("build_dta_splits.py", "--splits", *others)

    def fit_predict(self, seeds):
        self.run(
            "run_deeppurpose.py",
            "--model",
            self.variant,
            "--seed",
            seeds[0],
            "--split",
            "v2" if self.split == V2 else self.split,
        )


class GeoSSL(Trainer):
    environment = "aevplig"
    batched = True

    def prepare(self, splits):
        self.run(
            "src/extract_features.py",
            "--splits",
            *splits,
            "casf2016_eval",
            "casf2016_clean",
            "--device",
            "cuda:0",
        )

    def fit_predict(self, seeds):
        args = [ROOT / "seeded.py", "src.probe", "--device", "cuda:0", "--split", self.split]
        self.run(*args, "--tag", short(self.split))
        if self.split == V2:
            self.run(*args, "--test_from", "casf2016_eval", "--tag", "casf_core")
            self.run(*args, "--test_from", "casf2016_eval", "--nontrain_only", "--tag", "casf_nontrain")
            self.run(*args, "--test_from", "casf2016_clean", "--tag", "casf_clean92")


class HBGSA(Trainer):
    environment = "hbgsa"
    batched = True

    def prepare(self, splits):
        for split in splits:
            self.run("hbonds.py", "--split_csv", SPLITS / f"{split}.csv", cwd=self.root / "src")

    def fit_predict(self, seeds):
        suffix = "" if self.split == V2 else "_" + short(self.split)
        tag = f"edrscc_v2{suffix}_3p06m"
        csv = ",".join(map(str, seeds))
        self.run(
            "train.py",
            "--split_csv",
            SPLITS / f"{self.split}.csv",
            "--tag",
            tag,
            "--seeds",
            csv,
            "--epochs",
            150,
            cwd=self.root / "src",
        )
        if self.split == V2:
            self.run("run_casf2016.py", "--seeds", csv)


class HonestAffinity(Trainer):
    environment = "dsmbind"
    batched = True

    def prepare(self, splits):
        for split in splits:
            self.run("data_prep.py", "--split", split, "--gpu", 0, cwd=self.root / "src")

    def fit_predict(self, seeds):
        self.run(
            "train.py",
            "--split",
            self.split,
            "--seeds",
            *seeds,
            "--gpu",
            0,
            "--dump_dir",
            self.runs / "preds" / self.split,
            cwd=self.root / "src",
        )
        if self.split == V2:
            self.run("casf_eval.py", "--seeds", *seeds, "--gpu", 0, cwd=self.root / "src")


class IPNet(Trainer):
    environment = "get"
    directory = "ipdiff"
    batched = True

    def prepare(self, splits):
        self.run(
            "_edrscc/precompute_mp.py",
            "--pids_file",
            self.data / "all_pids.txt",
            "--out",
            self.data / "tensors_all.pt",
            env={"PYTHONPATH": "."},
        )
        self.run("_edrscc/feats_from_tensors.py", env={"PYTHONPATH": "."})

    def fit_predict(self, seeds):
        module = "run_frozen" if self.variant == "frozen" else "run_retrain"
        self.run(
            ROOT / "seeded.py",
            f"_edrscc.{module}",
            "--only",
            self.split + (",casf" if self.split == V2 else ""),
            env={"PYTHONPATH": "."},
        )


class DSMBind(Trainer):
    environment = "dsmbind"

    def predict(self):
        self.run("_edrscc/src/run_eval.py", "--gpu", 0)
        self.run("_edrscc/src/run_eval_casf.py", "--gpu", 0)
        self.run("_edrscc/src/build_zeroshot_json.py")


class Nesso(Trainer):
    environment = "nesso"

    def prepare(self, splits):
        self.run("build_inputs.py", "--split", V2, "--also_casf")

    def predict(self):
        self.run(
            "predict",
            self.data / "yamls",
            "--out_dir",
            self.runs / "_edrscc/outputs",
            "--cache",
            self.root / ".cache",
            "--devices",
            1,
            "--accelerator",
            "gpu",
            "--no_kernels",
            "--num_workers",
            2,
            "--seed",
            42,
            executable=self.python.with_name("nesso"),
        )
        self.run("score.py", "--out_dir", self.runs / "_edrscc/outputs")
