"""Trainers that require an explicit checkpoint selection and inference pass."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

from src.paths import REPO
from baselines.training import Trainer
from baselines.benchmark import SPLITS, V2
from .standard import short


def tag(split):
    return "" if split == V2 else "_" + short(split)


def suffix(seed):
    return f"_seed{seed}" if seed else ""


class GET(Trainer):
    environment = "get"

    def prepare(self, splits):
        for split in splits:
            if split == V2:
                self.run(
                    "_edrscc/src/make_data.py",
                    "--split_csv",
                    SPLITS / f"{split}.csv",
                    "--out_dir",
                    self.data / "edrscc",
                )
                self.run("_casf_get/make_casf_data.py")
            else:
                self.run("_edrscc/make_cl_dataroots.py", "--splits", split)

    def fit_predict(self, seeds):
        seed = seeds[0]
        folder = self.root / "_edrscc"
        key = f"{self.name}_{short(self.split)}"
        path = folder / f"{key}{suffix(seed)}.json"
        template = folder / f"{self.name}_v2.json"
        if path.exists():
            config = json.loads(path.read_text())
        else:
            base = folder / f"{key}.json"
            config = json.loads((base if base.exists() else template).read_text())
            for field in ("train_set", "valid_set"):
                config[field] = config[field].replace("/edrscc/", f"/edrscc{tag(self.split)}/")
            config["save_dir"] = config["save_dir"].replace("_v2", "_" + short(self.split)).rstrip(
                "/"
            ) + suffix(seed)
            config["seed"] = seed
            if not self.dry:
                path.write_text(json.dumps(config, indent=2))
        config["seed"] = seed
        config["save_dir"] = str(self.runs / "models" / Path(config["save_dir"]).name)
        args = []
        for k, v in config.items():
            if v or k == "seed":
                args.append("--" + k)
                if not isinstance(v, bool):
                    args.append(v)
        log = self.runs / f"logs/train_{self.variant}_{short(self.split)}_seed{seed}.log"
        cmd = self.run("train.py", "--gpus", 0, *args, log=log)
        ckpt = "<best>"
        if not self.dry:
            choices = re.findall(r"Validation: ([0-9.]+), save path: (.*?\.ckpt)", log.read_text())
            if not choices:
                raise RuntimeError(f"No validation checkpoint in {log}")
            ckpt = self.root / min(choices, key=lambda pair: float(pair[0]))[1]
        self.run(
            "inference.py",
            "--test_set",
            self.data / f"edrscc{tag(self.split)}/test.pkl",
            "--task",
            "PDBBind",
            "--ckpt",
            ckpt,
            "--gpu",
            0,
            "--save_path",
            self.runs / f"_edrscc/preds_{self.variant}_{short(self.split)}_seed{seed}.jsonl",
        )
        if self.split == V2:
            out = self.runs / f"_casf_get/preds/preds_{self.variant}_casf5_seed{seed}.jsonl"
            if not self.dry:
                out.parent.mkdir(parents=True, exist_ok=True)
            self.run(
                "_casf_get/run_casf_inference.py",
                "--ckpt",
                ckpt,
                "--gpu",
                0,
                "--test_pkl",
                self.data / "casf2016/test.pkl",
                "--out",
                out,
            )
        self.keep(seed, cmd, ckpt, path)


class ProFSA(Trainer):
    environment = "profsa"

    def prepare(self, splits):
        for split in splits:
            self.run(
                "_edrscc/src/make_lmdb.py",
                "--split_csv",
                SPLITS / f"{split}.csv",
                "--out_dir",
                self.data / f"edrscc{tag(split)}",
            )
        if V2 in splits:
            self.run("_casf/make_casf_lmdb.py")

    def fit_predict(self, seeds):
        seed = seeds[0]
        data = self.data / f"edrscc{tag(self.split)}"
        weights = self.root / "data/log/train/profsa/profsa_release/checkpoints/last.ckpt"
        rd = self.runs / f"runs/lba30{tag(self.split)}{suffix(seed)}"
        cmd = self.run(
            "train.py",
            "experiment=lba30",
            "logging=csv",
            "~callbacks.rich",
            f"dataset.dataset_cfg.train.data_dir={data}",
            f"model.cfg.data_dir={data}",
            f"model.cfg.pretrained_weights={weights}",
            "model.cfg.dropout=0.5",
            "optim.lr=0.0002",
            "scheduler.num_warmup_steps=200",
            "trainer.devices=1",
            f"seed={seed}",
            "run_test=true",
            "+trainer.enable_progress_bar=false",
            f"hydra.run.dir={rd}",
            env={"PROFSA_DUMP_DIR": str(self.runs / "preds" / self.split), "PROFSA_DUMP_SEED": str(seed)},
            log=self.runs / f"logs/{self.split}{suffix(seed)}.log",
        )
        if not self.dry:
            best = max(p for p in (rd / "checkpoints").glob("*.ckpt") if p.name != "last.ckpt")
            self.keep(seed, cmd, best, rd / ".hydra")
        if self.split == V2:
            self.run(
                "_casf/infer_casf.py",
                "--run_dir",
                rd,
                "--ckpt",
                "best",
                "--out",
                self.runs / f"_casf/profsa_casf5_seed{seed}.csv",
                "--casf_data_dir",
                self.data / "casf2016",
            )


class TargetDiff(Trainer):
    directory = REPO / "task2-ligand_generation/baselines/targetdiff"
    environment = "decompdiff"
    url = "https://huggingface.co/OneScience-Group/TargetDiff/resolve/main/weight/pretrained_diffusion.pt"
    digest = "8977821339ba31b7103b46835ef4ddbf7f15f3f2efc5cb1f2a405e7905b09db6"

    def prepare(self, splits):
        path = self.root / "pretrained_models/pretrained_diffusion.pt"
        if not self.dry and (
            not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != self.digest
        ):
            path.parent.mkdir(exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                urlretrieve(self.url, tmp_path)
                if hashlib.sha256(tmp_path.read_bytes()).hexdigest() != self.digest:
                    raise ValueError("Invalid TargetDiff checkpoint")
                tmp_path.replace(path)
            finally:
                tmp_path.unlink(missing_ok=True)
        self.run("_edrscc/build_data.py", "--splits", ",".join(splits))
        self.run("_edrscc/extract_emb.py")

    def fit_predict(self, seeds):
        seed = seeds[0]
        run = self.runs / "runs" / self.split / self.variant / f"seed{seed}"
        cfg = run / f"{self.variant}.yml"
        self.run(
            "_edrscc/make_config.py",
            "--model",
            self.variant,
            "--split",
            self.split,
            "--seed",
            seed,
            "--out",
            cfg,
        )
        cmd = self.run(
            "scripts/property_prediction/train_prop.py",
            cfg,
            "--logdir",
            run,
            env={"PYTHONPATH": str(self.root)},
            log=run / "train.log",
        )
        rd = run / "<run>" if self.dry else max(run.glob(f"{self.variant}_2*/"))
        for split in [self.split] + (["casf2016"] if self.split == V2 else []):
            self.run(
                "_edrscc/predict.py",
                "--run",
                rd,
                "--keys",
                self.data / f"pool/split_{split}.pt",
                "--out",
                self.runs / f"preds/{split}/{self.variant}_seed{seed}.csv",
            )
        if not self.dry:
            best = max((rd / "checkpoints").glob("*.pt"), key=lambda p: int(p.stem))
            self.keep(seed, cmd, best, cfg)
