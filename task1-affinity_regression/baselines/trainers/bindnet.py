"""Uni-Core launch parameters for BindNet scratch and fine-tuning."""

import os
from baselines.training import Trainer
from baselines.benchmark import V2
from .checkpoints import tag

OPTIONS = """
--user-dir ./unimol --train-subset train --num-workers 4 --ddp-backend=c10d --mode train
--task affinity_regres --loss affinity_regres --arch affinity_regres --task-name LBA_affinity
--optimizer adam --adam-eps 1e-6 --clip-norm 1.0 --weight-decay 1e-4
--lr-scheduler polynomial_decay --lr 1e-4 --warmup-updates 1000
--update-freq 1 --log-interval 20 --log-format simple
--keep-interval-updates 1 --no-epoch-checkpoints --no-last-checkpoints
--x-norm-loss 0.01 --delta-pair-repr-norm-loss -1
--mask-prob 0.15 --noise-type uniform --noise 1.0 --only-polar 0
--dict-name dict_protein.txt --ligdict-name dict_ligand.txt
--net complex_crnet --recycling 1 --CLS-use seperate_CLS
--proc-freeze 0 --ligand-freeze 0 --freeze-pretrained-transformer 0 --use-BindNet 1
--keep-best-checkpoints 1 --best-checkpoint-metric valid_pearson --maximize-best-checkpoint-metric
""".split()


class BindNet(Trainer):
    environment = "bindnet"

    def prepare(self, splits):
        for split in splits:
            self.run(
                "_edrscc/src/make_bindnet_data.py",
                "--split",
                split,
                "--out_dir",
                self.data / f"edrscc{tag(split)}",
            )
        if V2 in splits:
            self.run("_edrscc/src/make_casf_data.py")
            link = self.data / "edrscc/lba_casf.npy"
            if not self.dry and not link.exists():
                link.hardlink_to(self.data / "casf/lba_casf.npy")

    def fit_predict(self, seeds):
        seed = seeds[0]
        self.fit_one(seed, False)
        if self.split == V2 and self.variant == "scratch":
            self.fit_one(seed, True)

    def fit_one(self, seed, casf):
        suffix = tag(self.split)
        variant = "casf" if casf else self.variant
        name = f"bindnet_{variant}{suffix}_seed{seed}"
        save = self.runs / "results" / name
        tmp = self.runs / f"tmp_{variant}{suffix}_seed{seed}"
        if not self.dry:
            for folder in [save, tmp]:
                folder.mkdir(parents=True, exist_ok=True)
        steps = self.options.get("bindnet_steps", "20000")
        val = self.options.get("bindnet_validate_every", "200")
        extra = []
        if variant == "ft":
            extra = [
                "--complex-pretrained-model",
                self.options.get("bindnet_checkpoint", "weights/checkpoint_bindnet.pt"),
            ]
        if casf:
            extra = ["--batch-size-valid", 8]
        valid = "valid,casf_test,casf_leaky_test,casf_nontrain_test" if casf else "valid,test"
        cmd = self.run(
            "-m",
            "torch.distributed.launch",
            "--nproc_per_node=1",
            f"--master_port={(10160 if casf else 10120) + seed}",
            self.python.with_name("unicore-train"),
            ".",
            *OPTIONS,
            "--valid-subset",
            valid,
            "--adam-betas",
            "(0.9, 0.99)",
            "--total-num-update",
            steps,
            "--max-update",
            steps,
            "--seed",
            seed,
            "--save-interval-updates",
            200 if casf else self.options.get("bindnet_save_every", val),
            "--validate-interval-updates",
            val,
            "--batch-size",
            self.options.get("bindnet_batch_size", "16"),
            "--save-dir",
            save,
            "--run-name",
            name,
            "--LBA_data",
            self.data / f"edrscc{suffix}/lba",
            "--patience",
            self.options.get("bindnet_patience", "12"),
            "--tmp-save-dir",
            str(tmp) + "/",
            *extra,
            env=dict(
                WANDB_MODE="disabled",
                WANDB_DISABLED="true",
                OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS", "2"),
            ),
            log=self.runs / f"logs/{name}.log",
        )
        ckpt = save / "checkpoint_best.pt"
        args = [] if casf else ["--split", self.split]
        if variant == "ft":
            args.extend(["--tag", "ft"])
        self.run(
            "_edrscc/src/casf_inference.py" if casf else "_edrscc/src/split_inference.py",
            "--gpu",
            0,
            "--seed",
            seed,
            "--checkpoint",
            ckpt,
            *args,
            env=dict(
                LOCAL_RANK="0",
                RANK="0",
                WORLD_SIZE="1",
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=str((10500 if casf else 10400) + seed),
            ),
        )
        self.keep(seed, cmd, ckpt, sub="casf" if casf else None)
