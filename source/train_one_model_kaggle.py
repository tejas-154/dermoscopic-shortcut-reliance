#!/usr/bin/env python
"""Frozen training script - ONE model per process (ISIC 2019 synthetic-hair dose-response study).

Locked recipe: ImageNet-pretrained ResNet-18 (IMAGENET1K_V1), 2-output head, 224x224, ImageNet normalisation,
RandomHorizontalFlip + RandomRotation(15), AdamW lr 1e-4 wd 1e-4, batch 64, 15 epochs, CosineAnnealingLR(T_max=15),
CrossEntropyLoss, float32, deterministic algorithms, no early stopping, primary checkpoint = final epoch 15.
Per-epoch evaluation logs ONLY clean-evaluation loss and balanced accuracy (no counterfactual endpoints).
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # must precede CUDA initialisation -> fresh process per model
import sys, json, time, hashlib, argparse, traceback, platform, importlib.util
from pathlib import Path
import numpy as np

MASTER_SEED = 20260919
N_EPOCHS, BATCH, LR, WD = 15, 64, 1e-4, 1e-4
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PARAMS_2CLASS = 11_177_538            # ResNet-18 (11,689,512 with the 1000-class head) with a 2-output head




# ================================================================
# LOCKED GENERATOR SAFE LOADER
# ================================================================

def load_locked_hair_generator(generator_path):

    import ast
    import hashlib
    from pathlib import Path

    generator_path = Path(
        generator_path
    )

    assert generator_path.exists(), (
        f"Locked generator not found: {generator_path}"
    )

    source = generator_path.read_text(
        encoding="utf-8"
    )

    expected_sha = (
        "32be8092c85458bed31a547f2ba6c57c3e1c2cf257d7cb0f76bd28eebc7b26c2"
    )

    actual_sha = hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()

    assert actual_sha == expected_sha, (
        "LOCKED GENERATOR SHA256 MISMATCH.\n"
        f"Expected: {expected_sha}\n"
        f"Actual:   {actual_sha}"
    )

    tree = ast.parse(
        source,
        filename=str(generator_path)
    )

    allowed = []

    for node in tree.body:

        if isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.FunctionDef,
                ast.AsyncFunctionDef
            )
        ):

            allowed.append(
                node
            )

        elif isinstance(
            node,
            ast.Assign
        ):

            try:

                ast.literal_eval(
                    node.value
                )

                allowed.append(
                    node
                )

            except Exception:

                pass

        elif isinstance(
            node,
            ast.AnnAssign
        ):

            if node.value is not None:

                try:

                    ast.literal_eval(
                        node.value
                    )

                    allowed.append(
                        node
                    )

                except Exception:

                    pass

    module = ast.Module(
        body=allowed,
        type_ignores=[]
    )

    ast.fix_missing_locations(
        module
    )

    ns = {
        "__file__":
            str(generator_path),

        "__name__":
            "locked_recovered_hair_generator"
    }

    exec(
        compile(
            module,
            str(generator_path),
            "exec"
        ),
        ns
    )

    required = {
        "artifact_seed",
        "cubic_bezier",
        "generate_hair_mask",
        "apply_hair"
    }

    missing = sorted(
        required - set(ns.keys())
    )

    assert not missing, (
        "Safe generator loader is missing required "
        f"definitions: {missing}"
    )

    return ns

def derive_seed(master, purpose, rho="", rep="", ident=""):
    rho_s = f"{rho:.1f}" if isinstance(rho, float) else str(rho)
    return int.from_bytes(hashlib.sha256(f"{master}|{purpose}|{rho_s}|{rep}|{ident}".encode()).digest()[:8], "big")


def sample_rng(aug_seed, epoch, idx):
    """Per-sample deterministic RNG: independent of worker count, batch composition and iteration order."""
    return np.random.default_rng(np.random.SeedSequence([int(aug_seed), int(epoch), int(idx)]))


def augment_uint8(arr, rng):
    """RandomHorizontalFlip(p=0.5) then RandomRotation(15) (uniform angle, nearest, fill 0) - torchvision semantics."""
    from PIL import Image
    img = Image.fromarray(arr)
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    angle = float(rng.uniform(-15.0, 15.0))
    img = img.rotate(angle, resample=Image.Resampling.NEAREST, expand=False, fillcolor=(0, 0, 0))
    return np.asarray(img, dtype=np.uint8)


def to_chw_float(arr):
    x = (arr.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def sha_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def make_dataset_class():
    import torch

    class CacheDataset(torch.utils.data.Dataset):
        def __init__(self, cache_dir, rows, hair_flags, labels, aug_seed=None):
            self.cache_dir = str(cache_dir)
            self.rows = np.asarray(rows)
            self.hair = np.asarray(hair_flags).astype(np.int8)
            self.labels = np.asarray(labels).astype(np.int64)
            self.aug_seed = aug_seed
            self.epoch = 0
            self._clean = None
            self._hair = None

        def _open(self):
            if self._clean is None:
                self._clean = np.load(Path(self.cache_dir) / "clean_224.npy", mmap_mode="r")
                self._hair = np.load(Path(self.cache_dir) / "hair_224.npy", mmap_mode="r")

        def set_epoch(self, e):
            self.epoch = int(e)

        def raw(self, i):
            self._open()
            r = int(self.rows[i])
            return np.array(self._hair[r] if self.hair[i] else self._clean[r])

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            a = self.raw(i)
            if self.aug_seed is not None:
                a = augment_uint8(a, sample_rng(self.aug_seed, self.epoch, i))
            return torch.from_numpy(to_chw_float(a)), int(self.labels[i])

    return CacheDataset


def build_model(gap, seed_init):
    import torch
    import torch.nn as nn
    from torchvision import models
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    torch.manual_seed(seed_init)
    m.fc = nn.Linear(m.fc.in_features, 2)
    if gap == "mean":
        class MeanPool(nn.Module):          # mathematically identical to AdaptiveAvgPool2d((1,1)); deterministic backward
            def forward(self, x):
                return x.mean(dim=(2, 3), keepdim=True)
        m.avgpool = MeanPool()
    assert sum(p.numel() for p in m.parameters()) == PARAMS_2CLASS
    return m


def gap_equivalence(out_dir):
    import torch
    torch.manual_seed(0)
    x = torch.randn(8, 512, 7, 7)
    diff = float((torch.nn.AdaptiveAvgPool2d((1, 1))(x) - x.mean(dim=(2, 3), keepdim=True)).abs().max())
    json.dump({"max_abs_diff_forward": diff}, open(Path(out_dir) / "gap_equivalence.json", "w"))
    print("gap equivalence max abs diff:", diff)


def balanced_accuracy(y, pred):
    s = float(np.mean(pred[y == 1] == 1)); p = float(np.mean(pred[y == 0] == 0))
    return 0.5 * (s + p), s, p


def run(args):
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    project, cache = Path(args.project), Path(args.cache_dir)
    t_start = time.time()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")

    # ---------------- seeds
    if args.mode == "primary":
        st = pd.read_csv(project / "step2V_seed_table_and_run_order" / "TRAINING_SEED_TABLE.csv", dtype=str)
        r = st[(st["rho"] == f"{args.rho:.1f}") & (st["replicate"] == str(args.rep))]
        assert len(r) == 1, "seed row not found"
        seeds = {k: int(r.iloc[0][k]) for k in ("seed_init", "seed_dataloader", "seed_augmentation", "seed_workers")}
        rho, rep = args.rho, args.rep
    else:                                                     # development seeds, outside the 30 primary models
        seeds = {"seed_init": derive_seed(MASTER_SEED, "dev-model-init", "dev", 0),
                 "seed_dataloader": derive_seed(MASTER_SEED, "dev-dataloader", "dev", 0),
                 "seed_augmentation": derive_seed(MASTER_SEED, "dev-augmentation", "dev", 0),
                 "seed_workers": derive_seed(MASTER_SEED, "dev-workers", "dev", 0)}
        rho, rep = 0.6, 1                                     # any locked assignment file; result is discarded

    # ---------------- data
    idx = pd.read_csv(cache / "cache_index.csv")
    row_of = dict(zip(idx["image"], idx["row"]))
    a = pd.read_csv(project / "step1F_lesion_level_rho_assignments" / f"rho_{rho:.1f}_rep_{rep}.csv").sort_values("image").reset_index(drop=True)
    assert (a["split"] == "train").all() and a["image"].is_unique and a["image"].isin(row_of).all()
    assert a.groupby("lesion_id")["hair_present"].nunique().max() == 1, "assignment is not lesion-level"
    audit = pd.read_csv(project / "step1F_lesion_level_rho_assignments" / "step1F_assignment_audit.csv")
    ar = audit[(np.isclose(audit["rho"], rho)) & (audit["replicate"] == rep)].iloc[0]
    M, B = a["malignant"] == 1, a["malignant"] == 0
    assert int(a["hair_present"].sum()) == int(ar["hair_images"]) and len(a) == 18514 and int(a["hair_present"].sum()) * 2 == len(a)
    assert abs(a.loc[M, "hair_present"].mean() - ar["p_h_given_m"]) < 1e-9 and abs(a.loc[B, "hair_present"].mean() - ar["p_h_given_b"]) < 1e-9
    train_rows = a["image"].map(row_of).to_numpy(); train_flags = a["hair_present"].to_numpy(); train_y = a["malignant"].to_numpy()
    if args.mode == "dev":
        train_rows, train_flags, train_y = train_rows[:args.dev_n_train], train_flags[:args.dev_n_train], train_y[:args.dev_n_train]
    ev = idx[idx["split"] == "val"].sort_values("image")
    ev_rows, ev_y = ev["row"].to_numpy(), ev["malignant"].to_numpy()
    if args.mode == "dev":
        ev_rows, ev_y = ev_rows[:args.dev_n_train], ev_y[:args.dev_n_train]

    CacheDataset = make_dataset_class()
    train_ds = CacheDataset(cache, train_rows, train_flags, train_y, aug_seed=seeds["seed_augmentation"])
    eval_ds = CacheDataset(cache, ev_rows, np.zeros(len(ev_rows)), ev_y, aug_seed=None)
    # pipeline self-check: flagged samples really are the hair arrays, unflagged the clean arrays
    cm = np.load(cache / "clean_224.npy", mmap_mode="r"); hm = np.load(cache / "hair_224.npy", mmap_mode="r")
    for i in range(min(64, len(train_ds))):
        r0 = int(train_rows[i]); raw = train_ds.raw(i)
        assert np.array_equal(raw, hm[r0] if train_flags[i] else cm[r0]) and not np.array_equal(hm[r0], cm[r0])

    g = torch.Generator(); g.manual_seed(seeds["seed_dataloader"])
    def winit(w): np.random.seed((seeds["seed_workers"] + w) % (2 ** 32))
    loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH, shuffle=True, generator=g, num_workers=args.num_workers,
                                         worker_init_fn=winit, pin_memory=True, drop_last=False)
    eval_loader = torch.utils.data.DataLoader(eval_ds, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # ---------------- model / optimiser
    model = build_model(args.gap, seeds["seed_init"]).float().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    n_epochs = 1 if args.mode == "dev" else N_EPOCHS

    log_rows, batch_losses = [], []
    best = {"ba": -1.0, "epoch": None}
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        tot, n, correct = 0.0, 0, 0
        for x, y in loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("NON-FINITE LOSS")
            loss.backward(); opt.step()
            lv = float(loss.detach()); tot += lv * len(y); n += len(y); correct += int((logits.argmax(1) == y).sum())
            if args.mode == "dev": batch_losses.append(lv.hex())
        lr_used = opt.param_groups[0]["lr"]
        sched.step()
        # clean-evaluation loss + BA only
        model.eval(); zs, ev_loss = [], 0.0
        with torch.no_grad():
            for x, y in eval_loader:
                x = x.to(device); y = y.to(device)
                lg = model(x); ev_loss += float(F.cross_entropy(lg, y, reduction="sum")); zs.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
        z = np.concatenate(zs); ba, se, sp = balanced_accuracy(ev_y, (z >= 0).astype(int))
        log_rows.append({"epoch": epoch, "lr": lr_used, "train_loss": tot / n, "train_acc": correct / n,
                         "eval_loss": ev_loss / len(ev_y), "eval_BA": ba, "eval_sens": se, "eval_spec": sp, "seconds": round(time.time() - t0, 1)})
        pd.DataFrame(log_rows).to_csv(out / "epoch_log.csv", index=False)
        print(f"epoch {epoch:02d}/{n_epochs}  loss={tot/n:.6f}  eval_BA={ba:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if args.mode == "primary":
            if ba > best["ba"]:                                   # strict '>' keeps the earliest epoch on ties
                best = {"ba": ba, "epoch": epoch}
                torch.save(model.state_dict(), out / "best_eval_ba.tmp"); os.replace(out / "best_eval_ba.tmp", out / "best_eval_ba.pt")
            if args.save_all_epochs:
                torch.save(model.state_dict(), out / f"epoch_{epoch:02d}.tmp"); os.replace(out / f"epoch_{epoch:02d}.tmp", out / f"epoch_{epoch:02d}.pt")
            if epoch == N_EPOCHS:
                torch.save(model.state_dict(), out / "final_epoch15.tmp"); os.replace(out / "final_epoch15.tmp", out / "final_epoch15.pt")

    rec = {"status": "COMPLETED", "mode": args.mode, "rho": rho, "replicate": rep, "epochs": n_epochs, "gap": args.gap,
           "seeds": {k: str(v) for k, v in seeds.items()}, "script_sha256": sha_file(Path(__file__).resolve()),
           "seconds": round(time.time() - t_start, 1), "hair_images_in_training_set": int(np.sum(train_flags)),
           "best_eval_ba_epoch": best["epoch"],
           "env": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0)}}
    if args.mode == "dev":
        rec["batch_losses_hex"] = batch_losses
        rec["final_state_sha256"] = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for _, v in sorted(model.state_dict().items()))).hexdigest()
        if args.ig_check:                                         # one IG step under the deterministic flags (no endpoint value stored)
            spec = importlib.util.spec_from_file_location("analysis_pipeline", args.analysis_module)
            ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)
            ns = load_locked_hair_generator(
                project
                / "step1J_generator_recovery_lock"
                / "recovered_original_hair_generator.py"
            )
            r0 = int(ev_rows[0]); image_id = str(idx.loc[idx["row"] == r0, "image"].iloc[0])
            mask = ns["generate_hair_mask"](image_id=image_id, severity="medium") > 0
            res = ap.ig_enrichment(model, np.array(hm[r0]), mask, device)
            rec["ig_check"] = {"ran": True, "steps_used": res["steps_used"], "completeness_failed": res["completeness_failed"],
                               "completeness_error": res["completeness_error"], "undefined": res["undefined"]}
    else:
        rec["checkpoints"] = {"final_epoch15.pt": sha_file(out / "final_epoch15.pt"), "best_eval_ba.pt": sha_file(out / "best_eval_ba.pt")}
        if args.save_all_epochs:
            rec["checkpoints"].update({f"epoch_{e:02d}.pt": sha_file(out / f"epoch_{e:02d}.pt") for e in range(1, N_EPOCHS + 1)})
    json.dump(rec, open(out / "training_record.json", "w"), indent=2)
    print("COMPLETED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/isic_final_project")
    ap.add_argument("--cache-dir", default="/content/isic_cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["primary", "dev"], default="primary")
    ap.add_argument("--rho", type=float, default=None)
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--gap", choices=["standard", "mean"], default="standard")
    ap.add_argument("--save-all-epochs", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--dev-n-train", type=int, default=512)
    ap.add_argument("--ig-check", type=int, default=0)
    ap.add_argument("--analysis-module", default=None)
    ap.add_argument("--gap-equivalence", type=int, default=0)
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    try:
        if args.gap_equivalence:
            gap_equivalence(args.out_dir); return
        if args.mode == "primary":
            assert args.rho is not None and args.rep is not None
        run(args)
    except BaseException as e:
        info = {"status": "FAILED", "error": repr(e), "traceback": traceback.format_exc(),
                "nondeterministic_op_error": "deterministic implementation" in str(e)}
        json.dump(info, open(Path(args.out_dir) / "FAILED.json", "w"), indent=2)
        print(info["traceback"], file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
