"""Shared inference code for every FOMO26 submission container.

One copy of this file goes into each container next to a thin per-task
predict.py. Keeping it shared is not tidiness: the encoder, the preprocessing
recipe and the channel order have to be bit-identical to what produced the
weights, and six hand-written copies is six chances for one of them to drift.

The hard part is segmentation. Tasks 2 and 4 must return a mask with the SAME
shape and geometry as the input, but the model works in a reoriented, resampled
space (RAS, 1.25 mm). So the prediction has to be carried back through the exact
transform stack that produced it. MONAI's Invertd does that from the metadata
each transform records -- which is why the transform list here is built once and
reused for the inverse, rather than re-derived.

Note the validator does NOT catch a geometry error: it only checks that the
output shape matches SOME input and that the affine is finite. A mask that is
correctly shaped but spatially wrong passes validation and scores zero.
"""
import json
import os

import nibabel as nib
import numpy as np
import torch
from monai import transforms
from monai.data import MetaTensor
from monai.inferers import sliding_window_inference

ROI = (128, 128, 128)

# Training-side modality names -> the CLI flags the grader passes. Recorded per
# task in manifest.json so predict.py assembles channels in TRAINING order; a
# permuted channel is silent at runtime and fatal at scoring time.
ARG_OF_MODALITY = {
    "adc": "adc", "dwi_b1000": "dwi", "dwi": "dwi",
    "flair": "flair", "swi": "swi", "t2s": "t2s",
    "t1w": "t1", "t1": "t1", "t2w": "t2", "t2": "t2",
}


def load_manifest(app_dir):
    with open(os.path.join(app_dir, "manifest.json")) as f:
        return json.load(f)


def _preproc_cfg(manifest):
    """interp/clip exactly as downstream_fomo26.PREPROC recorded them."""
    cfg = manifest["preproc_cfg"]
    return cfg["interp"], bool(cfg["clip"])


# ───────────────────────────── classification / regression ────────────────────
def build_probe_transform(manifest):
    """Mirror of downstream_fomo26.build_transform (the linear-probe path)."""
    interp, clip = _preproc_cfg(manifest)
    return transforms.Compose([
        transforms.LoadImaged(keys=["image"]),
        transforms.EnsureChannelFirstd(keys=["image"]),
        transforms.Lambdad(keys=["image"], func=lambda x: x[0:1]),
        transforms.EnsureTyped(keys=["image"]),
        transforms.CropForegroundd(keys=["image"], source_key="image"),
        transforms.Spacingd(keys=["image"], pixdim=(1.25, 1.25, 1.25), mode=interp),
        transforms.ScaleIntensityRangePercentilesd(keys="image", lower=0.05,
                                                   upper=99.95, b_min=0, b_max=1,
                                                   clip=clip),
        transforms.ResizeWithPadOrCropd(keys=["image"], spatial_size=ROI),
    ])


def load_encoder(app_dir, device):
    """The pretrained SwinViT, built exactly as pretraining built it.

    Do NOT reach for SwinUNETR(...).swinViT here. It looks like the same object
    -- same class, and load_state_dict reports missing=0 -- but SwinUNETR defaults
    to depths=(2,2,2,2) while pretraining used depths=[2,2,18,2]. Loading with
    strict=False then silently discards most of the checkpoint's tensors, and the
    encoder that remains has 16 fewer blocks in stage 3: a different network, not
    a rounding difference.

    That matters most for the scalar tasks: their linear heads are fitted on
    these features, so an encoder that is merely similar produces a head reading
    a distribution it never saw.

    SwinTransformer comes from swin_unetr.py, which models.py also imports, so
    building it directly gives a bit-identical encoder while keeping the
    container free of the training-side modules.
    """
    from monai.utils import ensure_tuple_rep
    from swin_unetr import SwinTransformer

    enc = SwinTransformer(
        in_chans=1,
        embed_dim=48,
        window_size=ensure_tuple_rep(7, 3),
        patch_size=ensure_tuple_rep(2, 3),
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=torch.nn.LayerNorm,
        use_checkpoint=False,      # inference: no activation checkpointing
        spatial_dims=3,
    )
    sd = torch.load(os.path.join(app_dir, "encoder.pth"), map_location="cpu")
    msg = enc.load_state_dict(sd["swinvit"], strict=False)
    if msg.missing_keys or msg.unexpected_keys:
        # Refuse rather than serve features from a mismatched encoder: the
        # failure is otherwise invisible and only shows up as a low score.
        raise SystemExit(f"[encoder] architecture mismatch — "
                         f"missing={len(msg.missing_keys)} "
                         f"unexpected={len(msg.unexpected_keys)}")
    return enc.to(device).eval()


@torch.no_grad()
def embed(enc, paths, tf, device):
    """Mean-pooled embedding; several sequences are averaged, as in training."""
    vecs = []
    for p in paths:
        x = tf({"image": p})["image"].unsqueeze(0).to(device).float()
        out = enc(x)
        feat = out[-1] if isinstance(out, (list, tuple)) else out
        vecs.append(feat.flatten(2).mean(-1).squeeze(0).float().cpu().numpy())
    return np.mean(vecs, axis=0)


class ScalarNet(torch.nn.Module):
    """Mirror of downstream_fomo26.ScalarNet -- must stay byte-compatible with the
    state_dict written by --finetune-scalar. Kept here rather than imported so the
    container keeps carrying only swin_unetr.py."""

    def __init__(self, enc, embed_dim=768):
        super().__init__()
        self.enc = enc
        self.head = torch.nn.Linear(embed_dim, 1)

    def _pool(self, x):
        out = self.enc(x)
        feat = out[-1] if isinstance(out, (list, tuple)) else out
        return feat.flatten(2).mean(-1)

    def forward(self, xs):
        v = torch.stack([self._pool(x) for x in xs], 0).mean(0)
        return self.head(v).squeeze(-1)


def _bare_encoder():
    """The SwinViT skeleton, no weights -- ScalarNet's state_dict supplies them."""
    from monai.utils import ensure_tuple_rep
    from swin_unetr import SwinTransformer
    return SwinTransformer(
        in_chans=1, embed_dim=48,
        window_size=ensure_tuple_rep(7, 3), patch_size=ensure_tuple_rep(2, 3),
        depths=[2, 2, 18, 2], num_heads=[3, 6, 12, 24],
        mlp_ratio=4.0, qkv_bias=True, drop_rate=0.0, attn_drop_rate=0.0,
        drop_path_rate=0.1, norm_layer=torch.nn.LayerNorm,
        use_checkpoint=False, spatial_dims=3)


@torch.no_grad()
def predict_scalar_finetuned(app_dir, task, paths, device):
    """Scalar prediction from a finetuned encoder+head (tasks 1/3/5)."""
    manifest = load_manifest(app_dir)
    spec = manifest["tasks"][task]
    blob = torch.load(os.path.join(app_dir, spec["file"]), map_location="cpu")
    net = ScalarNet(_bare_encoder())
    msg = net.load_state_dict(blob["model"], strict=False)
    if msg.missing_keys or msg.unexpected_keys:
        raise SystemExit(f"[{task}] finetuned weights do not fit the model — "
                         f"missing={len(msg.missing_keys)} "
                         f"unexpected={len(msg.unexpected_keys)}")
    net = net.to(device).eval()
    tf = build_probe_transform(manifest)
    xs = [tf({"image": p})["image"].unsqueeze(0).to(device).float() for p in paths]
    z = float(net(xs).reshape(-1)[0])
    if blob["kind"] == "cls":
        return float(torch.sigmoid(torch.tensor(z)))
    norm = blob.get("norm")
    return z * norm[1] + norm[0] if norm else z


def predict_scalar(app_dir, task, paths, device):
    """Return the head's scalar output: probability for cls, value for reg."""
    return predict_scalar_finetuned(app_dir, task, paths, device)


# ──────────────────────────────── segmentation ────────────────────────────────
def build_seg_transform(manifest):
    """Mirror of downstream_fomo26.seg_transform(train=False, full_volume=True).

    No crop or pad: sliding-window inference covers the whole volume, and every
    operation left in the chain is invertible, which is what lets the mask go
    back to the input's grid.
    """
    interp, clip = _preproc_cfg(manifest)
    return transforms.Compose([
        transforms.LoadImaged(keys=["image"]),
        transforms.EnsureChannelFirstd(keys=["image"]),
        transforms.EnsureTyped(keys=["image"]),
        transforms.Orientationd(keys=["image"], axcodes="RAS"),
        transforms.Spacingd(keys=["image"], pixdim=(1.25, 1.25, 1.25), mode=interp),
        transforms.ScaleIntensityRangePercentilesd(keys="image", lower=0.05,
                                                   upper=99.95, b_min=0, b_max=1,
                                                   clip=clip),
    ])


def load_seg_model(app_dir, task, device):
    from swin_unetr import SwinUNETR

    blob = torch.load(os.path.join(app_dir, load_manifest(app_dir)["tasks"][task]["file"]),
                      map_location="cpu")
    meta = blob["meta"]
    # depths must be whatever fit_final_seg used, or load_state_dict below fails
    # (or worse, silently half-loads), so it is read from the artefact's meta
    # rather than assumed here.
    net = SwinUNETR(img_size=ROI, in_channels=meta["in_channels"],
                    out_channels=meta["n_classes"], feature_size=48,
                    use_checkpoint=False, depths=tuple(meta["depths"]))
    net.load_state_dict(blob["model"])
    return net.to(device).eval(), meta


@torch.no_grad()
def predict_mask(app_dir, task, paths, reference_path, device):
    """Segment, then carry the mask back to the reference image's own grid.

    Returns a uint8 array shaped exactly like the reference volume.
    """
    manifest = load_manifest(app_dir)
    net, meta = load_seg_model(app_dir, task, device)
    tf = build_seg_transform(manifest)

    d = tf({"image": paths if len(paths) > 1 else paths[0]})
    img = d["image"]
    if img.shape[0] != meta["in_channels"]:
        raise SystemExit(f"[{task}] got {img.shape[0]} channels, model wants "
                         f"{meta['in_channels']} ({meta['modalities']})")

    x = img.unsqueeze(0).to(device).float()
    logits = sliding_window_inference(x, ROI, 4, net, overlap=0.5)
    pred = logits.argmax(dim=1, keepdim=True)[0].to(torch.uint8).cpu()

    # Invertd replays the recorded transform stack backwards. The prediction has
    # to carry the image's metadata for that to be possible at all.
    d["pred"] = MetaTensor(pred, meta=img.meta,
                           applied_operations=img.applied_operations)
    inv = transforms.Invertd(keys="pred", transform=tf, orig_keys="image",
                             nearest_interp=True, to_tensor=True)
    out = np.asarray(inv(d)["pred"].array).squeeze().astype(np.uint8)

    ref = nib.load(reference_path)
    if out.shape != ref.shape:
        # Inversion should land exactly on the reference grid. If it does not,
        # say so loudly and still return something correctly shaped -- a silent
        # shape fix here would hide a geometry bug that scores zero.
        print(f"[{task}] WARNING inverse gave {out.shape}, reference is "
              f"{ref.shape}; padding/cropping to match", flush=True)
        fixed = np.zeros(ref.shape, dtype=np.uint8)
        sl = tuple(slice(0, min(a, b)) for a, b in zip(out.shape, ref.shape))
        fixed[sl] = out[sl]
        out = fixed
    return out


def save_mask(mask, reference_path, output_path):
    """Write the mask on the reference's geometry, as integers."""
    ref = nib.load(reference_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    img = nib.Nifti1Image(mask.astype(np.uint8), ref.affine, ref.header)
    img.set_data_dtype(np.uint8)
    nib.save(img, output_path)


def save_scalar(value, output_path):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write(f"{value}\n")


def pick_paths(args, task, manifest):
    """Assemble the input paths in the channel order the weights were trained in.

    Tasks 1 and 2 are offered t2s OR swi; whichever arrives fills that slot.
    """
    wanted = manifest["tasks"][task]["modalities"]
    paths = []
    for m in wanted:
        arg = ARG_OF_MODALITY[m]
        p = getattr(args, arg, None)
        if (p is None or not os.path.exists(p)) and arg in ("t2s", "swi"):
            for alt in ("t2s", "swi"):        # the challenge supplies one of them
                q = getattr(args, alt, None)
                if q and os.path.exists(q):
                    p = q
                    break
        if p is None or not os.path.exists(p):
            raise SystemExit(f"[{task}] required input '{m}' (--{arg}) not provided")
        paths.append(p)
    return paths


def device_of_choice():
    return "cuda" if torch.cuda.is_available() else "cpu"
