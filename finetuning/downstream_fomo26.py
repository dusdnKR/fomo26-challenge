#!/usr/bin/env python3
"""FOMO26 finetuning: train the deployable weights for one submission track.

Runs once per track over ALL of each task's training data and writes everything
a submission container needs into --fit-final DIR:

    encoder.pth      the pretrained SwinViT, shared by every task
    task1_ft.pth     Task 1  CLS  Infarct          adc, dwi_b1000, flair, swi
    task3_ft.pth     Task 3  REG  BrainAge         t1w
    task5_ft.pth     Task 5  CLS  Polymicrogyria   t1
    task2_seg.pth    Task 2  SEG  Meningioma       flair            [2 classes]
    task4_seg.pth    Task 4  SEG  TrigeminalNeur.  t2w              [3 classes]
    manifest.json    task -> weights/modalities/hyperparameters

Tasks 6 and 7 are embedding tasks and ship the raw encoder, so they need no
finetuning artefact.

Multi-channel handling for tasks 1/3/5: the encoder is single-channel
(`in_chans=1`), so a multi-sequence case is encoded one sequence at a time and
the embeddings averaged (shared-encoder late fusion).

Usage:
  python downstream_fomo26.py --checkpoint <ckpt.pth> --data-root <fomo26 data> \
      --fit-final <out dir> --tasks task1 task3 task5 --finetune-scalar ...

See scripts/method_track/finetune.sh and scripts/open_track/finetune.sh for the
exact invocations used for the submission.
"""
import argparse
import copy
import json
import math
import os
import random
import sys

import numpy as np
import torch
from monai import transforms
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold

# The encoder definition and the SwinUNETR implementation live with the
# pretraining code; both stages must use the identical architecture.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "pretraining"))

# Make the score independent of which GPU the scheduler happened to give us.
# torch.backends.cudnn.allow_tf32 defaults to True, so convolutions run in TF32
# on Ampere and Ada but plain FP32 on Volta -- and SwinUNETR's decoder is
# conv-heavy. Nothing in this file uses autocast or AMP, so nothing else was
# neutralising it.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False   # already the default; pinned


# ── Task registry ─────────────────────────────────────────────────────────────
# `modalities` are the image basenames inside <task>/preprocessed/<sub>/<ses>/.
# ── Task registry ─────────────────────────────────────────────────────────────
# `modalities` are the image basenames inside <task>/preprocessed/<sub>/<ses>/.
TASKS = {
    "task1": dict(dir="Task_1", kind="cls",
                  modalities=["adc", "dwi_b1000", "flair", "swi"],
                  label_files=["label.txt", "labels.txt"]),
    "task2": dict(dir="Task_2", kind="seg", n_classes=2,
                  modalities=["dwi_b1000", "flair", "t2s"],
                  label_files=["seg.nii.gz"]),
    "task3": dict(dir="Task_3", kind="reg",
                  modalities=["t1w"],
                  label_files=["labels.txt", "label.txt"]),
    "task4": dict(dir="Task_4", kind="seg", n_classes=3,
                  modalities=["t2w"],
                  label_files=["seg.nii.gz"]),
    "task5": dict(dir="Task_5", kind="cls",
                  modalities=["t1", "t1w"],
                  label_files=["labels.txt", "label.txt"]),
}


def find_cases(task_root, cfg):
    """Yield (case_id, [image paths], label). Tolerates the sub-/sub_ and
    label.txt/labels.txt inconsistencies between FOMO26 tasks."""
    pre = os.path.join(task_root, "preprocessed")
    lab = os.path.join(task_root, "labels")
    cases = []
    for sub in sorted(os.listdir(pre)):
        for ses in sorted(os.listdir(os.path.join(pre, sub))):
            img_dir = os.path.join(pre, sub, ses)
            imgs = []
            for m in cfg["modalities"]:
                p = os.path.join(img_dir, f"{m}.nii.gz")
                if os.path.isfile(p):
                    imgs.append(p)
            if not imgs:
                continue
            label = None
            for lf in cfg["label_files"]:
                lp = os.path.join(lab, sub, ses, lf)
                if not os.path.isfile(lp):
                    continue
                if lf.endswith(".nii.gz"):     # segmentation: keep the path
                    label = lp
                else:
                    with open(lp) as f:
                        txt = f.read().strip().split()
                    if txt:
                        label = float(txt[0])
                break
            if label is None:
                continue
            cases.append((f"{sub}_{ses}", imgs, label))
    return cases


# A checkpoint must be finetuned under the same image preprocessing it was
# pretrained under, or its features are read off a distribution it never saw.
# This mirrors pretraining/main.py's DataAugmentation.load_image, and the recipe
# is copied into the artefact manifest so the container preprocesses identically.
PREPROC = {
    "current": dict(interp="bilinear", clip=True),
}


DEFAULT_PREPROC = "current"


# One fixed seed for every single-run fit, so a rebuilt container is the same
# container. Folded runs use seed + fold index instead.
SEED_FIT_FINAL = 42


def seed_run(seed):
    """Make one training run reproducible.

    Crop sampling, weight init and batch order all have to be seeded, not just
    the data split; segmentation runs vary widely between seeds otherwise.

    `monai.utils.set_determinism` covers torch, numpy, random and the transform
    RNGs. cuDNN algorithm selection is deliberately left alone: forcing
    deterministic 3D convolutions costs far more than it buys here.
    """
    from monai.utils import set_determinism
    set_determinism(seed=seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def loader_seed_args(seed):
    """DataLoader worker seeding, so `num_workers>0` does not reintroduce the
    variance seed_run just removed."""
    g = torch.Generator()
    g.manual_seed(seed)

    def _init(worker_id):
        s = seed + worker_id
        np.random.seed(s)
        random.seed(s)
    return {"generator": g, "worker_init_fn": _init}


def load_encoder(checkpoint, device):
    """Rebuild SSLHead_Swin from the training args stored in the checkpoint and
    load the SwinViT backbone, mirroring main.py's Phase-2 loader."""
    import models

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    targs = ckpt.get("args", None)
    if targs is None:
        raise SystemExit(f"{checkpoint} has no 'args'; cannot rebuild the model")
    # Attributes SSLHead_Swin reads, defaulted for checkpoints that predate them.
    for k, v in dict(n_modalities=2, distill_reg=False, in_channels=1,
                     device="cpu").items():
        if not hasattr(targs, k):
            setattr(targs, k, v)

    model = models.SSLHead_Swin(targs)
    state = ckpt.get("model", ckpt)
    prefix = "module.SwinViT."
    enc_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    enc = model.get_encoder()
    msg = enc.load_state_dict(enc_state, strict=False)
    print(f"[encoder] loaded {len(enc_state)} tensors "
          f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})")
    return enc.to(device).eval()


# Pretraining uses depths (2,2,18,2); MONAI's SwinUNETR defaults to (2,2,2,2).
# Under the default every SwinUNETR encoder tensor still receives a pretrained
# value, but the checkpoint's deeper stage-3 blocks have nowhere to go, so
# segmentation runs on a shallower encoder than pretraining produced. Pass
# --seg-depths to change it; see the README for which setting is shipped.
SEG_DEPTHS_DEFAULT = (2, 2, 2, 2)


def _depths(args):
    return tuple(int(x) for x in str(args.seg_depths).split(","))


def build_seg_model(checkpoint, in_ch, n_classes, device,
                    depths=SEG_DEPTHS_DEFAULT):
    """SwinUNETR whose SwinViT encoder is initialised from our pretrained weights.

    The pretrained stem is single-channel; for a multi-sequence task its weight
    is tiled across the input channels and rescaled by 1/in_ch so the expected
    activation magnitude is preserved.

    `depths` must match whatever produced the weights being loaded; it is
    recorded in the artefact meta so the container never has to guess.
    """
    from swin_unetr import SwinUNETR

    net = SwinUNETR(img_size=(128, 128, 128), in_channels=in_ch,
                    out_channels=n_classes, feature_size=48, use_checkpoint=True,
                    depths=tuple(depths))
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    prefix = "module.SwinViT."
    enc_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}

    own = net.swinViT.state_dict()
    fit = {}
    for k, v in enc_state.items():
        if k not in own:
            continue
        w = own[k]
        if w.shape == v.shape:
            fit[k] = v
        elif v.dim() == 5 and w.dim() == 5 and v.shape[1] == 1 and w.shape[1] == in_ch:
            fit[k] = v.repeat(1, in_ch, 1, 1, 1) / in_ch   # tile the 1-channel stem
    missing = net.swinViT.load_state_dict(fit, strict=False)
    print(f"[seg] SwinViT init: {len(fit)}/{len(own)} tensors "
          f"(in_ch={in_ch}, missing={len(missing.missing_keys)})")
    return net.to(device)


def seg_transform(n_ch, train, preproc=DEFAULT_PREPROC, pos=2, samples=1,
                  augment=False, full_volume=False):
    """`pos`/`samples`/`augment` only affect training; `full_volume` keeps the
    validation volume whole so sliding-window inference can see all of it."""
    cfg = PREPROC[preproc]
    keys = ["image", "label"]
    base = [
        transforms.LoadImaged(keys=keys),
        transforms.EnsureChannelFirstd(keys=keys),
        transforms.EnsureTyped(keys=keys),
        transforms.Orientationd(keys=keys, axcodes="RAS"),
        transforms.Spacingd(keys=keys, pixdim=(1.25, 1.25, 1.25),
                            mode=(cfg["interp"], "nearest")),
        transforms.ScaleIntensityRangePercentilesd(keys="image", lower=0.05,
                                                   upper=99.95, b_min=0, b_max=1,
                                                   clip=cfg["clip"]),
    ]
    if train:
        # pos:neg biases crops toward the lesion. Foreground is a very small
        # fraction of voxels in both tasks, so a uniformly placed crop is almost
        # always pure background.
        base.append(transforms.RandCropByPosNegLabeld(
            keys=keys, label_key="label", spatial_size=(128, 128, 128),
            pos=pos, neg=1, num_samples=samples, allow_smaller=True))
        if augment:
            # Follows the challenge's published finetuning baselines: augment
            # intensity heavily and keep spatial changes mild. Aggressive spatial
            # augmentation (3-axis flips, rot90) is deliberately avoided -- for an
            # anatomically stereotyped target such as the trigeminal nerve it
            # invents poses that never occur.
            base += [
                transforms.RandAffined(keys=keys, prob=0.2,
                                       rotate_range=(0.26, 0.26, 0.26),   # ~15 deg
                                       scale_range=(0.15, 0.15, 0.15),
                                       mode=("bilinear", "nearest"),
                                       padding_mode="zeros"),
                transforms.RandGaussianNoised(keys="image", prob=0.15, std=0.02),
                transforms.RandBiasFieldd(keys="image", prob=0.15, coeff_range=(0.0, 0.1)),
                transforms.RandAdjustContrastd(keys="image", prob=0.15, gamma=(0.7, 1.5)),
                transforms.RandGaussianSmoothd(keys="image", prob=0.1,
                                               sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0),
                                               sigma_z=(0.5, 1.0)),
            ]
    if train or not full_volume:
        base.append(transforms.ResizeWithPadOrCropd(keys=keys,
                                                    spatial_size=(128, 128, 128)))
    return transforms.Compose(base)


def _sha256(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class ScalarNet(torch.nn.Module):
    """Pretrained SwinViT + a linear head, trained end to end.

    Tasks 1-5 are finetuning tasks, so the encoder is trained rather than frozen:
    a frozen encoder cannot move its features when the test distribution shifts.

    Several sequences are pooled by averaging their embeddings, so the number of
    input sequences never changes the head.
    """

    def __init__(self, enc, embed_dim=768):
        super().__init__()
        self.enc = enc
        self.head = torch.nn.Linear(embed_dim, 1)

    def _pool(self, x):
        out = self.enc(x)
        feat = out[-1] if isinstance(out, (list, tuple)) else out
        return feat.flatten(2).mean(-1)

    def forward(self, xs):
        # xs: list of (B,1,H,W,D), one per sequence
        v = torch.stack([self._pool(x) for x in xs], 0).mean(0)
        return self.head(v).squeeze(-1)


def _scalar_loader(items, tf, shuffle, batch_size=1, seed=SEED_FIT_FINAL):
    from monai.data import Dataset as MonaiDataset
    from torch.utils.data import DataLoader
    kw = loader_seed_args(seed) if shuffle else {}
    return DataLoader(MonaiDataset(items, tf), batch_size=batch_size,
                      shuffle=shuffle, num_workers=2, collate_fn=lambda b: b, **kw)


def _scalar_batch(batch, device):
    """Return (list-of-sequence-tensors, targets) for a collated batch."""
    n_seq = max(len(b["image"]) for b in batch)
    xs = []
    for i in range(n_seq):
        xs.append(torch.stack([b["image"][min(i, len(b["image"]) - 1)]
                               for b in batch]).to(device).float())
    y = torch.tensor([b["label"] for b in batch], device=device).float()
    return xs, y


def finetune_scalar(name, cfg, checkpoint, device, items, epochs, lr, head_lr,
                    preproc=DEFAULT_PREPROC, batch_size=2, log_every=5,
                    norm=None, augment=False, warmup_epochs=0, val_items=None,
                    val_y=None, seed=SEED_FIT_FINAL):
    """Finetune encoder+head on `items`; returns the trained ScalarNet.

    Adam with separate encoder and head learning rates, MSE on z-scored
    regression targets and BCE on classification, plus augmentation, a linear
    warmup into a cosine decay, and -- when the validation split is large enough
    to mean anything -- keeping the best epoch instead of the last.
    """
    import copy

    seed_run(seed)
    enc = load_encoder(checkpoint, device)
    net = ScalarNet(enc).to(device)
    is_cls = cfg["kind"] == "cls"
    loss_fn = (torch.nn.BCEWithLogitsLoss() if is_cls else torch.nn.MSELoss())
    opt = torch.optim.Adam([{"params": net.enc.parameters(), "lr": lr},
                            {"params": net.head.parameters(), "lr": head_lr}],
                           weight_decay=1e-4)
    sched = _warmup_cosine(opt, warmup_epochs, epochs)
    tf = build_transform_items(preproc, augment=augment)
    dl = _scalar_loader(items, tf, shuffle=True, batch_size=batch_size)

    best = None
    if val_items:
        best = {"score": float("inf"), "state": None, "epoch": -1}

    net.train()
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for batch in dl:
            xs, y = _scalar_batch(batch, device)
            if norm is not None:
                y = (y - norm[0]) / norm[1]
            opt.zero_grad()
            loss = loss_fn(net(xs), y)
            loss.backward(); opt.step()
            tot += float(loss)
        sched.step()
        msg = f"   [{name}] ep{ep} loss={tot/max(1,len(dl)):.4f}"
        if val_items:
            pred = predict_scalar_net(net, val_items, device, preproc, is_cls,
                                      norm=norm, batch_size=batch_size)
            # Lower is better for both: MAE for regression, 1-AUC for classification.
            if is_cls:
                try:
                    score = 1.0 - roc_auc_score(val_y.astype(int), pred)
                except ValueError:      # one class only in this split
                    score = float("nan")
            else:
                score = mean_absolute_error(val_y, pred)
            msg += f" val={score:.4f}"
            if np.isfinite(score) and score < best["score"]:
                best.update(score=score, epoch=ep,
                            state=copy.deepcopy(net.state_dict()))
                msg += " *"
        if ep % log_every == 0 or ep == epochs - 1:
            print(msg, flush=True)

    if best and best["state"] is not None:
        print(f"   [{name}] restoring best epoch {best['epoch']} "
              f"(val={best['score']:.4f})", flush=True)
        net.load_state_dict(best["state"])
    return net


@torch.no_grad()
def predict_scalar_net(net, items, device, preproc=DEFAULT_PREPROC, is_cls=False,
                       norm=None, batch_size=2):
    net.eval()
    tf = build_transform_items(preproc)
    out = []
    for b in _scalar_loader(items, tf, shuffle=False, batch_size=batch_size):
        xs, _ = _scalar_batch(b, device)
        z = net(xs)
        z = torch.sigmoid(z) if is_cls else z
        out.extend(z.float().cpu().numpy().reshape(-1).tolist())
    a = np.array(out)
    return a if (is_cls or norm is None) else a * norm[1] + norm[0]


def build_transform_items(preproc=DEFAULT_PREPROC, augment=False):
    """build_transform, but over a list of image paths under key 'images'.

    `augment` adds the intensity/spatial jitter the challenge's published
    finetuning baselines apply. These tasks ship only tens of training cases, so
    without it the model memorises the set well before the epoch budget runs out.
    The presets mirror those baselines (rotation, scale, additive noise, bias
    field, gamma, blur) at basic-to-moderate strength; mirroring is left off, as
    those presets do.

    Note: each sequence of a multi-sequence case is augmented independently.
    That is exact for the single-sequence tasks (3 and 5). Task 1 pools four
    sequences by averaging their embeddings, each encoded separately, so
    independent jitter changes no alignment the model actually uses.
    """
    cfg = PREPROC[preproc]
    steps = [
        transforms.LoadImaged(keys=["image"]),
        transforms.EnsureChannelFirstd(keys=["image"]),
        transforms.Lambdad(keys=["image"], func=lambda x: x[0:1]),
        transforms.EnsureTyped(keys=["image"]),
        transforms.CropForegroundd(keys=["image"], source_key="image"),
        transforms.Spacingd(keys=["image"], pixdim=(1.25, 1.25, 1.25), mode=cfg["interp"]),
        transforms.ScaleIntensityRangePercentilesd(keys="image", lower=0.05,
                                                   upper=99.95, b_min=0, b_max=1,
                                                   clip=cfg["clip"]),
        transforms.ResizeWithPadOrCropd(keys=["image"], spatial_size=(128, 128, 128)),
    ]
    if augment:
        steps += [
            transforms.RandAffined(keys=["image"], prob=0.2,
                                   rotate_range=(0.26, 0.26, 0.26),   # ~15 degrees
                                   scale_range=(0.15, 0.15, 0.15),
                                   mode="bilinear", padding_mode="zeros"),
            transforms.RandGaussianNoised(keys=["image"], prob=0.15, std=0.02),
            transforms.RandBiasFieldd(keys=["image"], prob=0.15, coeff_range=(0.0, 0.1)),
            transforms.RandAdjustContrastd(keys=["image"], prob=0.15, gamma=(0.7, 1.5)),
            transforms.RandGaussianSmoothd(keys=["image"], prob=0.1,
                                           sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0),
                                           sigma_z=(0.5, 1.0)),
        ]
    base = transforms.Compose(steps)

    def _apply(d):
        return {"image": [base({"image": p})["image"] for p in d["images"]],
                "label": d["label"]}
    return _apply


def _warmup_cosine(opt, warmup_epochs, total_epochs):
    """Linear warmup then cosine decay, as the challenge's finetuning configs use
    (`training.warmup_epochs=10` with a cosine schedule). Without warmup the
    randomly initialised head's first large gradients flow straight into a
    pretrained encoder."""
    import math

    def f(ep):
        if warmup_epochs and ep < warmup_epochs:
            return (ep + 1) / warmup_epochs
        t = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def fit_final_seg(name, cfg, data_root, checkpoint, device, epochs, lr,
                  preproc=DEFAULT_PREPROC, pos=2, samples=1, augment=False,
                  depths=SEG_DEPTHS_DEFAULT):
    """Finetune SwinUNETR on every case and return its state_dict + provenance."""
    from monai.data import Dataset as MonaiDataset, list_data_collate
    from monai.losses import DiceCELoss
    from torch.utils.data import DataLoader

    cases = find_cases(os.path.join(data_root, cfg["dir"]), cfg)
    if not cases:
        raise SystemExit(f"[{name}] no cases found -- cannot fit a final head")
    n_ch = max(len(i) for _, i, _ in cases)
    kept = [c for c in cases if len(c[1]) == n_ch]
    # One model means one channel count, so cases missing a sequence have to be
    # dropped -- but dropping them silently would shrink the training set of a
    # head that gets shipped. Stop instead of warning; the fix is to pass
    # --modalities naming the sequences every case actually has.
    if len(kept) < len(cases):
        raise SystemExit(
            f"[{name}] {len(cases) - len(kept)} of {len(cases)} cases lack the "
            f"full {n_ch}-channel set {cfg['modalities']} and would be dropped "
            f"from a head we deploy. Restrict the channels to what every case "
            f"has, e.g. --modalities {name}=<mod>[,<mod>...]")
    cases = kept
    print(f"[{name}] fitting on ALL {len(cases)} cases, {n_ch} channel(s), "
          f"{cfg['n_classes']} classes, {epochs} epochs")
    items = [{"image": imgs if n_ch > 1 else imgs[0], "label": lab}
             for _, imgs, lab in cases]

    net = build_seg_model(checkpoint, n_ch, cfg["n_classes"], device, depths)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    seed_run(SEED_FIT_FINAL)
    dl = DataLoader(MonaiDataset(items, seg_transform(n_ch, True, preproc, pos,
                                                      samples, augment)),
                    batch_size=1, shuffle=True, num_workers=2,
                    collate_fn=list_data_collate)
    net.train()
    for ep in range(epochs):
        tot = 0.0
        for b in dl:
            x = b["image"].to(device).float()
            y = b["label"].to(device).float()
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward(); opt.step()
            tot += float(loss)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"   [{name}] ep{ep} loss={tot/max(1,len(dl)):.4f}", flush=True)

    # pos/samples/augment are recorded, not just used: without them the manifest
    # cannot say which crop recipe produced a shipped head.
    meta = {"in_channels": n_ch, "n_classes": cfg["n_classes"],
            "depths": list(depths),
            "modalities": list(cfg["modalities"]), "n_train": len(cases),
            "epochs": epochs, "lr": lr, "pos": pos, "samples": samples,
            "augment": bool(augment), "preproc": preproc,
            "final_loss": tot / max(1, len(dl))}
    return {k: v.cpu() for k, v in net.state_dict().items()}, meta


def fit_final(args, device):
    """Write every artefact a submission container needs into args.fit_final."""
    outdir = args.fit_final
    os.makedirs(outdir, exist_ok=True)
    manifest = {"checkpoint": os.path.realpath(args.checkpoint),
                "checkpoint_sha256": _sha256(args.checkpoint),
                "preproc": args.preproc, "preproc_cfg": PREPROC[args.preproc],
                "tasks": {}}

    # The encoder is shared by every task, which is the challenge's single-
    # checkpoint rule expressed as a file: one set of backbone weights, copied
    # into each container. Only the SwinViT tensors are kept -- the pretraining
    # heads are dead weight in a 786 MB checkpoint.
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ck.get("model", ck)
    prefix = "module.SwinViT."
    enc_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not enc_state:
        raise SystemExit(f"{args.checkpoint} has no '{prefix}*' tensors")
    enc_path = os.path.join(outdir, "encoder.pth")
    torch.save({"swinvit": enc_state}, enc_path)
    manifest["encoder"] = {"file": "encoder.pth", "tensors": len(enc_state),
                           "bytes": os.path.getsize(enc_path)}
    print(f"[encoder] {len(enc_state)} tensors -> {enc_path} "
          f"({os.path.getsize(enc_path)/1e6:.0f} MB)")
    del ck, state

    scalar = [t for t in args.tasks if TASKS[t]["kind"] != "seg"]
    seg = [t for t in args.tasks if TASKS[t]["kind"] == "seg"]

    # Tasks 1/3/5 ship a finetuned encoder+head each, not a probe on the shared
    # frozen encoder. Each task therefore carries its own encoder weights -- the
    # challenge's single-checkpoint rule is about the PRETRAINED checkpoint,
    # which is still one file and is recorded in the manifest.
    for name in scalar:
        cfg = TASKS[name]
        cases = find_cases(os.path.join(args.data_root, cfg["dir"]), cfg)
        if not cases:
            raise SystemExit(f"[{name}] no cases found -- cannot fit a final head")
        items = [{"images": i, "label": float(l)} for _, i, l in cases]
        y = np.array([it["label"] for it in items])
        is_cls = cfg["kind"] == "cls"
        # Hold out a slice to pick the best epoch, but only when it is big enough
        # to carry a signal -- on the smallest tasks 10% is a couple of cases, and
        # a metric over those would select on noise.
        tr_idx = np.arange(len(items))
        va_idx = np.array([], dtype=int)
        n_val = int(round(args.ft_val_frac * len(items)))
        if n_val >= args.ft_min_val:
            rng = np.random.RandomState(args.seed)
            if is_cls:
                tr_idx, va_idx = next(StratifiedKFold(
                    max(2, int(round(1 / args.ft_val_frac))), shuffle=True,
                    random_state=args.seed).split(items, y.astype(int)))
            else:
                perm = rng.permutation(len(items))
                va_idx, tr_idx = perm[:n_val], perm[n_val:]
        else:
            if args.ft_val_frac > 0:
                print(f"[{name}] val split would be {n_val} cases "
                      f"(< --ft-min-val {args.ft_min_val}); training on all "
                      f"and keeping the last epoch")
        fit_items = [items[i] for i in tr_idx]
        val_items = [items[i] for i in va_idx] if len(va_idx) else None
        norm = None if is_cls else (float(y[tr_idx].mean()),
                                    float(y[tr_idx].std() or 1.0))
        print(f"[{name}] finetuning on {len(fit_items)} cases"
              f"{f' (+{len(va_idx)} val)' if val_items else ''}, "
              f"{args.ft_epochs} epochs, augment={args.ft_augment}, "
              f"warmup={args.ft_warmup_epochs}")
        net = finetune_scalar(name, cfg, args.checkpoint, device, fit_items,
                              args.ft_epochs, args.ft_lr, args.ft_head_lr,
                              args.preproc, batch_size=args.ft_batch_size,
                              norm=norm, augment=args.ft_augment,
                              warmup_epochs=args.ft_warmup_epochs,
                              val_items=val_items,
                              val_y=(y[va_idx] if val_items else None))
        pth = os.path.join(outdir, f"{name}_ft.pth")
        torch.save({"model": net.state_dict(), "kind": cfg["kind"],
                    "norm": norm, "modalities": list(cfg["modalities"])}, pth)
        manifest["tasks"][name] = {
            "kind": cfg["kind"], "file": f"{name}_ft.pth", "mode": "finetune",
            "modalities": list(cfg["modalities"]), "norm": norm,
            "n_train": len(items), "bytes": os.path.getsize(pth),
            "ft_cfg": dict(epochs=args.ft_epochs, lr=args.ft_lr,
                           head_lr=args.ft_head_lr, augment=args.ft_augment,
                           warmup_epochs=args.ft_warmup_epochs,
                           val_frac=args.ft_val_frac)}
        print(f"[{name}] -> {pth} ({os.path.getsize(pth)/1e6:.0f} MB)")
        del net
        torch.cuda.empty_cache()

    for name in seg:
        sd, meta = fit_final_seg(name, TASKS[name], args.data_root, args.checkpoint,
                                 device, args.seg_epochs, args.seg_lr, args.preproc,
                                 pos=args.seg_pos, samples=args.seg_samples,
                                 augment=args.seg_augment, depths=_depths(args))
        p = os.path.join(outdir, f"{name}_seg.pth")
        torch.save({"model": sd, "meta": meta}, p)
        manifest["tasks"][name] = dict(meta, kind="seg", file=f"{name}_seg.pth",
                                       bytes=os.path.getsize(p))
        print(f"[{name}] -> {p} ({os.path.getsize(p)/1e6:.0f} MB)")
        torch.cuda.empty_cache()

    mp = os.path.join(outdir, "manifest.json")
    with open(mp, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n-> {mp}")
    print(json.dumps(manifest["tasks"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True,
                    help="pretrained checkpoint from pretraining/main.py")
    ap.add_argument("--data-root", required=True,
                    help="directory holding Task_1 .. Task_5")
    ap.add_argument("--fit-final", metavar="DIR", required=True,
                    help="write the deployable weights + manifest.json here")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    # Tasks 1 and 2 ship several co-registered sequences and the challenge lets
    # us use any subset, so allow e.g. --modalities task2=flair without editing
    # the registry.
    ap.add_argument("--modalities", nargs="*", default=[],
                    metavar="TASK=mod[,mod...]")
    ap.add_argument("--seed", type=int, default=SEED_FIT_FINAL)

    # Tasks 1/3/5: end-to-end finetuning of encoder + head.
    ap.add_argument("--ft-epochs", type=int, default=25)
    ap.add_argument("--ft-lr", type=float, default=1e-5, help="encoder LR")
    ap.add_argument("--ft-head-lr", type=float, default=1e-3, help="head LR")
    # 2 volumes of 128^3 backpropagated through stage 3 OOMs a 16 GB V100; 1 fits.
    # A 40 GB A100 takes 4.
    ap.add_argument("--ft-batch-size", type=int, default=1)
    ap.add_argument("--ft-augment", action="store_true",
                    help="rotation/scale/noise/bias-field/gamma/blur during finetuning")
    ap.add_argument("--ft-warmup-epochs", type=int, default=0,
                    help="linear warmup before the cosine decay")
    ap.add_argument("--ft-val-frac", type=float, default=0.0,
                    help="hold out this fraction to pick the best epoch; ignored "
                         "when it would yield fewer than --ft-min-val cases")
    ap.add_argument("--ft-min-val", type=int, default=20,
                    help="below this many held-out cases the validation metric is "
                         "noise, so training keeps the last epoch instead")

    # Tasks 2/4: SwinUNETR finetuning.
    ap.add_argument("--seg-epochs", type=int, default=150)
    ap.add_argument("--seg-lr", type=float, default=1e-4)
    ap.add_argument("--seg-pos", type=float, default=4,
                    help="pos:neg ratio for lesion-centred training crops")
    ap.add_argument("--seg-samples", type=int, default=1,
                    help="crops drawn per volume per step")
    ap.add_argument("--seg-augment", action="store_true",
                    help="flips / rot90 / intensity jitter during seg training")
    ap.add_argument("--seg-depths", default="2,2,2,2",
                    help="SwinUNETR stage depths; pass 2,2,18,2 to match the "
                         "pretraining encoder instead of MONAI's default")
    args = ap.parse_args()
    args.preproc = DEFAULT_PREPROC

    for spec in args.modalities:
        task, mods = spec.split("=", 1)
        TASKS[task]["modalities"] = mods.split(",")
        print(f"[{task}] modalities overridden -> {TASKS[task]['modalities']}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[preproc] {args.preproc}: {PREPROC[args.preproc]}  "
          f"(the containers must preprocess identically)")
    fit_final(args, device)


if __name__ == "__main__":
    main()
