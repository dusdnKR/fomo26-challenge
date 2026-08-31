"""Multi-task self-supervised pretraining of a SwinUNETR encoder on FOMO300K.

One entry point serves both FOMO26 tracks; they differ only in CLI arguments
(see scripts/method_track/pretrain.sh and scripts/open_track/pretrain.sh).

  Methods track : --tasks rot loc age contrastive modality
                  --loss-weighting fixed
  Open track    : --tasks rot loc contrastive atlas feat texture age
                  --loss-weighting auto --distill-reg --distill-vicreg
                  --borrow-labels-from T1w

Only the SwinViT encoder is kept after pretraining; every task head is discarded.
"""
import os
import copy
import numpy as np
import argparse
import datetime
import time
import math
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import get_brain_dataset
from models import SSLHead_Swin
from monai import transforms
from loss import AutoWeightedLoss, FixedWeightedLoss, Contrast
from ops import rot_rand
import utils
import wandb
import warnings

warnings.filterwarnings("ignore")

# Tasks that can be passed to --tasks.
ALL_TASKS = ['rot', 'loc', 'contrastive', 'atlas', 'feat', 'texture',
             'age', 'modality']


def get_argparser():
    parser = argparse.ArgumentParser(description='FOMO26 multi-task pretraining')

    # Optimizer
    parser.add_argument('--clip-grad', type=float, default=1.0,
                        help='Gradient norm clipping (0 to disable)')
    parser.add_argument('--lr', type=float, default=5e-4, help='learning rate')
    parser.add_argument('--min-lr', type=float, default=1e-7, help='minimum learning rate')
    parser.add_argument('--warmup-epochs', type=int, default=5, help='epochs to warmup LR')
    parser.add_argument('--weight_decay', type=float, default=0.04,
                        help='Initial weight decay')
    parser.add_argument('--weight_decay_end', type=float, default=0.4,
                        help='Final weight decay (cosine schedule)')

    # Training
    parser.add_argument('--epochs', type=int, default=20, help='# of epochs')
    parser.add_argument('--device', default='cuda', help='device to use for training')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--batch_size_per_gpu', default=2, type=int,
                        help='Per-GPU batch-size')
    parser.add_argument('--loc_patch_crops_number', type=int, default=1,
                        help='Number of local crops used by the loc pretext task')
    parser.add_argument('--saveckp_freq', default=1, type=int,
                        help='Save a numbered checkpoint every x epochs')
    parser.add_argument('--use_fp16', type=utils.bool_flag, default=True,
                        help='Mixed precision training')

    # Paths & identifiers
    parser.add_argument('--data-path', type=str, required=True,
                        help='Training dataset root')
    parser.add_argument('--data', type=str, default=None,
                        help='Basename of the QC-passed subject list (<data>.txt), '
                             'looked up in the repo data/ dir then in --data-path')
    parser.add_argument('--in-channels', type=int, default=1)
    parser.add_argument('--output_dir', default='./runs', help='path where to save')
    parser.add_argument('--dist_url', default='env://')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--local-rank', type=int, default=0)

    # Weights & Biases
    parser.add_argument('--project', type=str, default='FOMO26')
    parser.add_argument('--name', type=str, default='ssl')
    parser.add_argument('--run-id', type=str, default=None,
                        help='W&B run ID for resuming a previous run')

    # Multi-modality training (T1w + T2w)
    parser.add_argument('--borrow-labels-from', type=str, default='',
                        help="Sequence whose tabular targets (morphometry/radiomics) "
                             "stand in when a sample has none of its own, e.g. 'T1w' "
                             "so a session's T2w reuses its T1w row. Volume-level "
                             "descriptors of the same brain on the same day transfer; "
                             "the voxel-wise atlas does not and is never borrowed. "
                             "Samples with no row at all are kept with zero targets, "
                             "which remove_zerotensor() skips per sample. "
                             "Empty = drop such samples.")

    # Augmentation
    parser.add_argument('--aug-preset', type=str, default='none',
                        choices=['none', 'intensity'],
                        help='intensity augmentation on pretraining crops; spatial '
                             'augmentation is excluded because rot/loc predict it')

    # Task selection and weighting
    parser.add_argument('--tasks', nargs='+', metavar='TASK', default=ALL_TASKS,
                        help='Tasks to include. Available: ' + ' '.join(ALL_TASKS))
    parser.add_argument('--loss-weighting', type=str, default='auto',
                        choices=['fixed', 'auto'],
                        help='auto: Kendall uncertainty weighting via AutoWeightedLoss. '
                             'fixed: all tasks = 1, atlas = 0.2.')

    # ADReg: EMA-teacher latent-prediction regularizer (Open track)
    parser.add_argument('--distill-reg', action='store_true',
                        help='Add the ADReg EMA-teacher latent-prediction regularizer '
                             'to the multi-task loss.')
    parser.add_argument('--distill-reg-weight', type=float, default=0.5,
                        help='Base regularizer weight lambda for ADReg.')
    parser.add_argument('--distill-reg-warmup-epochs', type=int, default=10,
                        help='Linear warmup epochs for ADReg lambda: 0 -> weight.')
    parser.add_argument('--distill-vicreg', action='store_true',
                        help='VCR-ADReg: add VICReg variance+covariance anti-collapse '
                             'terms on the ADReg student features. Requires --distill-reg.')
    parser.add_argument('--distill-vicreg-var', type=float, default=1.0,
                        help='Weight on the VCR-ADReg variance (std-hinge) term.')
    parser.add_argument('--distill-vicreg-cov', type=float, default=0.04,
                        help='Weight on the VCR-ADReg covariance (decorrelation) term.')

    args = parser.parse_args()

    unknown = [t for t in args.tasks if t not in ALL_TASKS]
    if unknown:
        parser.error(f"unknown task(s): {unknown}; available: {' '.join(ALL_TASKS)}")
    if args.distill_vicreg and not args.distill_reg:
        parser.error('--distill-vicreg requires --distill-reg')
    return args


def remove_zerotensor(tensor_p, tensor):
    """Drop samples whose target is an all-zero sentinel (= target unavailable)."""
    keep = tensor.flatten(1).sum(dim=1) != 0
    return tensor_p[keep], tensor[keep]


def main():
    args = get_argparser()

    args.disable_tasks = [t for t in ALL_TASKS if t not in set(args.tasks)]
    if args.disable_tasks:
        print(f"[multitask] Disabled tasks: {args.disable_tasks}")
    print(f"[multitask] Loss weighting: {args.loss_weighting}")

    os.makedirs(args.output_dir, exist_ok=True)
    utils.init_distributed_mode(args)
    utils.fix_random_seeds(args.seed)
    torch.backends.cudnn.benchmark = True  # fixed input shapes -> cache optimal cuDNN algo

    wandb_resume_step = 0  # last committed step in W&B; iter logs at step <= this are dropped
    if utils.is_main_process():
        wandb.init(project=args.project, name=args.name, config=vars(args),
                   id=args.run_id, resume="allow")
        wandb_resume_step = wandb.run.step

    transform = DataAugmentation(args.loc_patch_crops_number,
                                 aug_preset=args.aug_preset)
    dataset = get_brain_dataset(args=args, transform=transform)
    sampler = torch.utils.data.DistributedSampler(dataset, shuffle=True)
    data_loader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,  # keep workers alive between epochs
    )

    model = SSLHead_Swin(args).cuda()
    model = nn.parallel.DistributedDataParallel(model,
                                                device_ids=[args.gpu],
                                                find_unused_parameters=True)

    if args.loss_weighting == 'auto':
        loss_function = AutoWeightedLoss().cuda()
    else:
        loss_function = FixedWeightedLoss().cuda()

    params_groups = utils.get_params_groups(model)
    loss_params = list(loss_function.parameters())
    if loss_params:
        # Learnable loss-weight parameters exist only in auto mode.
        params_groups.append({"params": loss_params, "lr_scale": 1.0})
    optimizer = torch.optim.AdamW(params_groups)

    lr_schedule = utils.cosine_scheduler(
        args.lr * (args.batch_size_per_gpu * utils.get_world_size()) / 256,  # linear scaling rule
        args.min_lr,
        args.epochs, len(data_loader),
        warmup_epochs=args.warmup_epochs,
    )
    wd_schedule = utils.cosine_scheduler(
        args.weight_decay,
        args.weight_decay_end,
        args.epochs, len(data_loader),
    )

    fp16_scaler = None
    if args.use_fp16:
        fp16_scaler = torch.cuda.amp.GradScaler()

    # EMA target encoder for ADReg (Open track only).
    target_encoder = None
    momentum_schedule = None
    if args.distill_reg:
        target_encoder = copy.deepcopy(model.module.get_encoder()).cuda()
        for p in target_encoder.parameters():
            p.requires_grad = False
        momentum_schedule = utils.cosine_scheduler(
            base_value=0.996, final_value=0.999,
            epochs=args.epochs, niter_per_ep=len(data_loader),
        )
        print("[EMA] Target encoder initialised as EMA copy of SwinViT "
              f"(momentum 0.996 -> 0.999 over {args.epochs} epochs).")

    to_restore = {"epoch": 0}
    utils.restart_from_checkpoint(
        os.path.join(args.output_dir, "checkpoint.pth"),
        run_variables=to_restore,
        model=model,
        optimizer=optimizer,
        fp16_scaler=fp16_scaler,
        loss_function=loss_function,
        target_encoder=target_encoder,
    )
    start_epoch = to_restore["epoch"]

    start_time = time.time()
    print("Starting training !")
    for epoch in range(start_epoch, args.epochs):
        data_loader.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(model, loss_function, data_loader, optimizer,
                                      lr_schedule, wd_schedule, epoch, fp16_scaler, args,
                                      wandb_resume_step=wandb_resume_step,
                                      target_encoder=target_encoder,
                                      momentum_schedule=momentum_schedule,
                                      disable_tasks=args.disable_tasks)

        save_dict = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch + 1,
            'args': args,
            'loss_function': loss_function.state_dict(),
        }
        if target_encoder is not None:
            save_dict['target_encoder'] = target_encoder.state_dict()
        if fp16_scaler is not None:
            save_dict['fp16_scaler'] = fp16_scaler.state_dict()
        utils.save_on_master(save_dict, os.path.join(args.output_dir, 'checkpoint.pth'))
        if args.saveckp_freq and epoch % args.saveckp_freq == 0:
            utils.save_on_master(save_dict,
                                 os.path.join(args.output_dir, f'checkpoint{epoch:04}.pth'))

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch}
        if utils.is_main_process():
            with (Path(args.output_dir) / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")
            epoch_end_it = (epoch + 1) * len(data_loader)
            wandb.log({f"epoch/{k}": v for k, v in log_stats.items()}, step=epoch_end_it)

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print('Training time {}'.format(total_time_str))
    if utils.is_main_process():
        wandb.finish()


def _ema_update(target_encoder, model, momentum_schedule, it):
    """EMA update of the ADReg target encoder."""
    if target_encoder is None or momentum_schedule is None:
        return
    m = momentum_schedule[min(it, len(momentum_schedule) - 1)]
    with torch.no_grad():
        for param_q, param_k in zip(model.module.get_encoder().parameters(),
                                    target_encoder.parameters()):
            param_k.data.mul_(m).add_((1.0 - m) * param_q.data)


def train_one_epoch(model, loss_function, data_loader, optimizer,
                    lr_schedule, wd_schedule, epoch, fp16_scaler, args,
                    wandb_resume_step=0, target_encoder=None,
                    momentum_schedule=None, disable_tasks=None):

    _disabled = set(disable_tasks) if disable_tasks else set()

    criterion_rot = torch.nn.CrossEntropyLoss()
    criterion_loc = torch.nn.CrossEntropyLoss()
    criterion_contrast = Contrast(args)
    criterion_atlas = torch.nn.CrossEntropyLoss()
    criterion_feat = torch.nn.L1Loss()
    criterion_texture = torch.nn.L1Loss()
    criterion_age = torch.nn.SmoothL1Loss()
    criterion_modality = torch.nn.CrossEntropyLoss(ignore_index=-1)

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Epoch: [{}/{}]'.format(epoch, args.epochs)
    for it, (images, atlases, glo_mask, radiomics, features, loc_trues,
             age_targets, modality_targets) in enumerate(
                 metric_logger.log_every(data_loader, 100, header)):
        # update weight decay and learning rate according to their schedule
        it = len(data_loader) * epoch + it  # global training iteration
        for i, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = lr_schedule[it]
            if i == 0:  # only the first group is regularized
                param_group["weight_decay"] = wd_schedule[it]

        images = [im.cuda(non_blocking=True) for im in images]
        atlases = [a.cuda(non_blocking=True) for a in atlases]
        glo_mask = glo_mask.float().cuda(non_blocking=True)
        radiomics = radiomics.float().cuda(non_blocking=True)
        features = features.float().cuda(non_blocking=True)
        loc_trues = loc_trues.long().cuda(non_blocking=True)
        age_targets = age_targets.float().cuda(non_blocking=True)
        modality_targets = modality_targets.long().cuda(non_blocking=True)

        glo_radi = radiomics
        glo_feat = features
        glo_atlas = atlases[0]
        loc_atlas = torch.cat(atlases[1:], dim=0)
        glo_x = images[0]
        loc_x1 = torch.cat(images[-args.loc_patch_crops_number:], dim=0)

        x1, a1, rot1 = rot_rand(args, glo_x, glo_atlas)
        x2, a2, _ = rot_rand(args, glo_x, glo_atlas)
        x3, a3, rot2 = rot_rand(args, loc_x1, loc_atlas)

        use_adreg = args.distill_reg and target_encoder is not None

        with torch.cuda.amp.autocast(fp16_scaler is not None):
            # global forward
            hidden_states_out1, cls_token1 = model.module.encode(x1)
            hidden_states_out2, cls_token2 = model.module.encode_mask(x2, glo_mask)
            rot1_p = model.module.forward_rot(cls_token1)
            texture_p = model.module.forward_texture(hidden_states_out1[4])
            glo_feat_p = model.module.forward_global(hidden_states_out1[4])
            glo_atlas_p = model.module.forward_decoder(hidden_states_out1)
            contrastive1_p = model.module.forward_contrastive(cls_token1)
            contrastive2_p = model.module.forward_contrastive(cls_token2)
            age_p = model.module.forward_age(cls_token1)
            modality_p = model.module.forward_modality(cls_token1)
            # local forward
            hidden_states_out3, cls_token3 = model.module.encode(x3)
            rot2_p = model.module.forward_rot(cls_token3)
            loc_p = model.module.forward_loc(cls_token3)
            loc_atlas_p = model.module.forward_decoder(hidden_states_out3)

            # ── ADReg: EMA-teacher latent-prediction regularizer ──────────
            # Reuses the masked-view student features and an EMA-teacher forward
            # on the full view x2. Target positions = the masked patches of
            # glo_mask. Added below as a warmup-scheduled regularizer, NOT an
            # auto-weighted task.
            distill_loss = torch.tensor(0.0, device=x1.device)
            if use_adreg:
                _L = model.module.distill_reg_layer
                student_feat = hidden_states_out2[_L]
                with torch.no_grad():
                    t_distill = model.module.forward_encoder(target_encoder, x2)
                    teacher_feat_full = t_distill[0][_L]
                G_side = student_feat.shape[2]
                m5d = glo_mask.float().unsqueeze(1)
                m_down = F.adaptive_avg_pool3d(m5d, G_side).squeeze(1)
                distill_mask = (m_down > 0.5).float().reshape(x2.shape[0], -1)
                distill_loss = model.module.forward_distill_reg(
                    student_feat, teacher_feat_full, distill_mask)
                if args.distill_vicreg:
                    v_var, v_cov = model.module.forward_vicreg(student_feat)
                    distill_loss = (distill_loss
                                    + args.distill_vicreg_var * v_var
                                    + args.distill_vicreg_cov * v_cov)

            glo_atlas_p, glo_atlas = remove_zerotensor(glo_atlas_p, a1)
            loc_atlas_p, loc_atlas = remove_zerotensor(loc_atlas_p, a3)
            texture_p, glo_radi = remove_zerotensor(texture_p, glo_radi)
            glo_feat_p, glo_feat = remove_zerotensor(glo_feat_p, glo_feat)

            rot_p = torch.cat([rot1_p, rot2_p], dim=0)
            rot = torch.cat([rot1, rot2], dim=0)

            # per-task raw losses
            rot_loss = 0 if 'rot' in _disabled else criterion_rot(rot_p, rot)
            loc_loss = 0 if 'loc' in _disabled else criterion_loc(loc_p, loc_trues)
            contrastive_loss = 0 if 'contrastive' in _disabled else criterion_contrast(
                contrastive1_p, contrastive2_p)
            if 'atlas' not in _disabled:
                glo_atlas_loss = criterion_atlas(glo_atlas_p, glo_atlas.squeeze(1).long()) if glo_atlas.sum() != 0 else 0
                loc_atlas_loss = criterion_atlas(loc_atlas_p, loc_atlas.squeeze(1).long()) if loc_atlas.sum() != 0 else 0
                atlas_loss = 0.5 * (glo_atlas_loss + loc_atlas_loss)
            else:
                atlas_loss = 0
            feat_loss = 0 if 'feat' in _disabled else (criterion_feat(glo_feat_p, glo_feat) if glo_feat.sum() != 0 else 0)
            texture_loss = 0 if 'texture' in _disabled else (criterion_texture(texture_p, glo_radi) if glo_radi.sum() != 0 else 0)
            # Age: skip subjects whose label is missing (NaN)
            age_valid = ~torch.isnan(age_targets)
            if 'age' in _disabled or not age_valid.any():
                age_loss = 0
            else:
                age_loss = criterion_age(age_p.squeeze(1)[age_valid], age_targets[age_valid])
            if ('modality' in _disabled or modality_p is None
                    or not (modality_targets != -1).any()):
                modality_loss = 0
            else:
                modality_loss = criterion_modality(modality_p, modality_targets)

            raw_losses = {
                "rot": rot_loss,
                "loc": loc_loss,
                "contrastive": contrastive_loss,
                "atlas": atlas_loss,
                "feat": feat_loss,
                "texture": texture_loss,
                "age": age_loss,
                "modality": modality_loss,
            }
            loss, weighted_losses = loss_function(raw_losses)
            # ADReg regularizer: added OUTSIDE the weighted task loss, with a
            # linear lambda warmup (0 -> distill_reg_weight), so it never
            # competes for the uncertainty weighting.
            if use_adreg:
                _adreg_lam = args.distill_reg_weight * min(
                    1.0, epoch / max(1, args.distill_reg_warmup_epochs))
                loss = loss + _adreg_lam * distill_loss

        if not math.isfinite(loss.item()):
            print("Loss is {}, skipping batch".format(loss.item()))
            optimizer.zero_grad()
            continue
        optimizer.zero_grad()
        if fp16_scaler is None:
            loss.backward()
            optimizer.step()
        else:
            fp16_scaler.scale(loss).backward()
            if args.clip_grad:
                fp16_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            fp16_scaler.step(optimizer)
            fp16_scaler.update()

        _ema_update(target_encoder, model, momentum_schedule, it)

        # logging (.item() calls below already trigger implicit GPU-CPU sync)
        _rot = rot_loss.item() if isinstance(rot_loss, torch.Tensor) else rot_loss
        _loc = loc_loss.item() if isinstance(loc_loss, torch.Tensor) else loc_loss
        _con = contrastive_loss.item() if isinstance(contrastive_loss, torch.Tensor) else contrastive_loss
        _atl = atlas_loss.item() if isinstance(atlas_loss, torch.Tensor) else 0
        _feat = feat_loss.item() if isinstance(feat_loss, torch.Tensor) else 0
        _tex = texture_loss.item() if isinstance(texture_loss, torch.Tensor) else 0
        _age = age_loss.item() if isinstance(age_loss, torch.Tensor) else 0
        _mod = modality_loss.item() if isinstance(modality_loss, torch.Tensor) else 0
        _adreg = distill_loss.item() if isinstance(distill_loss, torch.Tensor) else 0
        metric_logger.update(loss=loss.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(wd=optimizer.param_groups[0]["weight_decay"])
        metric_logger.update(
            rot_loss=_rot, loc_loss=_loc, contrastive_loss=_con,
            atlas_loss=_atl, feat_loss=_feat, texture_loss=_tex,
            age_loss=_age, modality_loss=_mod, distill_loss=_adreg,
        )
        # Skip steps already committed in a previous session (resume safety)
        if utils.is_main_process() and it % 100 == 0 and it > wandb_resume_step:
            wandb.log({
                "iter/loss": loss.item(),
                "iter/rot_loss": _rot,
                "iter/loc_loss": _loc,
                "iter/contrastive_loss": _con,
                "iter/atlas_loss": _atl,
                "iter/feat_loss": _feat,
                "iter/texture_loss": _tex,
                "iter/age_loss": _age,
                "iter/modality_loss": _mod,
                "iter/distill_loss": _adreg,
                "iter/lr": optimizer.param_groups[0]["lr"],
                "iter/step": it,
            }, step=it)

    metric_logger.synchronize_between_processes()
    print("\nAveraged stats:", metric_logger, "\n")
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if utils.is_main_process():
        task_weights = loss_function.get_weights()
        print("Effective task weights:", {k: f"{v:.4f}" for k, v in task_weights.items()})
        stats.update({f"w_{k}": v for k, v in task_weights.items()})
    return stats


class MaskGenerator:
    """Uniform random patch masking for the masked second global view."""

    def __init__(self, input_size=128, mask_patch_size=16, model_patch_size=2, mask_ratio=0.75):
        self.input_size = input_size
        self.mask_patch_size = mask_patch_size
        self.model_patch_size = model_patch_size
        self.mask_ratio = mask_ratio

        assert self.input_size % self.mask_patch_size == 0
        assert self.mask_patch_size % self.model_patch_size == 0

        self.rand_size = self.input_size // self.mask_patch_size
        self.scale = self.mask_patch_size // self.model_patch_size

        self.token_count = self.rand_size ** 3
        self.mask_count = int(np.ceil(self.token_count * self.mask_ratio))

    def __call__(self):
        mask_idx = np.random.permutation(self.token_count)[:self.mask_count]
        mask = np.zeros(self.token_count, dtype=int)
        mask[mask_idx] = 1

        mask = mask.reshape((self.rand_size, self.rand_size, self.rand_size))
        mask = mask.repeat(self.scale, axis=0).repeat(self.scale, axis=1).repeat(self.scale, axis=2)

        return mask


# FreeSurfer aparc+aseg label list -> contiguous indices
FS_LABELS = [0, 2, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 31,
             41, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 63, 77,
             251, 252, 253, 254, 255,
             1002, 1003, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013,
             1014, 1015, 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024,
             1025, 1026, 1027, 1028, 1029, 1030, 1031, 1034, 1035,
             2002, 2003, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013,
             2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024,
             2025, 2026, 2027, 2028, 2029, 2030, 2031, 2034, 2035]
FS_LABEL_MAP = {v: i for i, v in enumerate(FS_LABELS)}
NUM_ATLAS_CLASSES = len(FS_LABELS)  # 101


def remap_atlas_labels(x):
    """Remap FreeSurfer aparc+aseg labels to contiguous indices [0, N-1]."""
    out = torch.zeros_like(x)
    for orig, mapped in FS_LABEL_MAP.items():
        out[x == orig] = mapped
    return out


class SafeCropForegroundd(transforms.CropForegroundd):
    """CropForegroundd that never returns a zero-sized crop.

    A brain-extracted volume can come out entirely empty (skull-stripping finds
    no brain, on a small number of exotic sequences). The foreground bounding box
    is then degenerate, and the next Spacingd dies inside grid_sample with
    "expected input to have non-empty spatial dimensions". One such file would
    otherwise kill a multi-day run, so fall back to the uncropped volume. Such
    scans should still be removed by QC.
    """

    def __call__(self, data, *args, **kwargs):
        try:
            out = super().__call__(data, *args, **kwargs)
        except Exception:
            return data
        img = out.get(self.source_key)
        if img is not None and any(int(s) == 0 for s in img.shape[1:]):
            return data
        return out


def _pretrain_aug(preset):
    """Intensity augmentation for pretraining crops.

    Deliberately intensity-only. This pretraining carries `rot` (predict the
    applied rotation) and `loc` (predict where the crop came from) as pretext
    tasks, so rotating or shifting the crop here would corrupt their labels --
    the network would be asked to predict a rotation that no longer matches the
    image. Scaling is left out for the same reason: `loc` regresses position in
    a fixed-size volume.
    """
    if preset in (None, "none"):
        return []
    return [
        transforms.RandGaussianNoised(keys=["image"], prob=0.15, std=0.02),
        transforms.RandBiasFieldd(keys=["image"], prob=0.15, coeff_range=(0.0, 0.1)),
        transforms.RandAdjustContrastd(keys=["image"], prob=0.15, gamma=(0.7, 1.5)),
    ]


class DataAugmentation(object):
    def __init__(self, loc_patch_crops_number, aug_preset='none'):
        self.load_image = transforms.Compose(
            [
                transforms.LoadImaged(keys=["image", "label"], allow_missing_keys=True),
                transforms.EnsureChannelFirstd(keys=["image", "label"], allow_missing_keys=True),
                transforms.Lambdad(keys=["image"], func=lambda x: x[0:1]),
                transforms.EnsureTyped(keys=["image"]),
                SafeCropForegroundd(keys=["image", "label"], source_key="image", allow_missing_keys=True),
                # The intensity image must be interpolated, not sampled: almost
                # every volume is downsampled to 1.25mm, and nearest-neighbour
                # drops voxels with no anti-aliasing. Only the atlas label needs
                # nearest; modes pair positionally with keys.
                transforms.Spacingd(keys=["image", "label"], pixdim=(1.25, 1.25, 1.25),
                                    mode=("bilinear", "nearest"), allow_missing_keys=True),
                transforms.SpatialPadd(keys=["image", "label"], spatial_size=(128, 128, 128),
                                       allow_missing_keys=True),
                # clip: without it the brightest voxels land well above b_max.
                transforms.ScaleIntensityRangePercentilesd(keys="image", lower=0.05, upper=99.95,
                                                           b_min=0, b_max=1, clip=True),
                transforms.Lambdad(keys=["label"], func=remap_atlas_labels, allow_missing_keys=True),
            ]
        )

        self.global_transfo = transforms.Compose([
            transforms.RandSpatialCropd(keys=["image", "label"], roi_size=(128, 128, 128),
                                        random_size=False, allow_missing_keys=True),
            *_pretrain_aug(aug_preset),
        ])
        self.loc_patch_crops_number = loc_patch_crops_number
        self.local_crop_size = 56
        self.local_resize = transforms.Resized(
            keys=["image", "label"], spatial_size=(64, 64, 64),
            mode="nearest", allow_missing_keys=True,
        )
        self.glo_mask_generator = MaskGenerator(
            input_size=128, mask_patch_size=16, model_patch_size=2, mask_ratio=0.75,
        )

    def _crop_local_with_location(self, data, n_bins=3):
        """Crop a local patch and compute its spatial location label (0-8).

        The volume is divided into a 3x3 grid along the first two spatial
        dimensions. The crop center determines which of the 9 bins the patch
        belongs to.
        """
        cs = self.local_crop_size
        img = data['image']
        spatial = np.array(img.shape[1:])  # (D, H, W)

        max_start = np.maximum(spatial - cs, 0)
        starts = np.array([np.random.randint(0, int(m) + 1) for m in max_start])
        centers = starts + cs // 2

        bin_sizes = spatial[:2].astype(float) / n_bins
        bins = np.minimum((centers[:2] / bin_sizes).astype(int), n_bins - 1)
        loc_label = int(bins[0] * n_bins + bins[1])

        s, e = starts, starts + cs
        data['image'] = img[:, s[0]:e[0], s[1]:e[1], s[2]:e[2]]
        if 'label' in data and data['label'] is not None:
            data['label'] = data['label'][:, s[0]:e[0], s[1]:e[1], s[2]:e[2]]

        data = self.local_resize(data)
        return data, loc_label

    def __call__(self, image):
        image = self.load_image(image)
        features = torch.nan_to_num(torch.as_tensor(np.array(image['features'])).float().squeeze(0))
        radiomics = torch.nan_to_num(torch.as_tensor(np.array(image['radiomics'])).float().squeeze(0))
        # NaN age / -1 modality sentinels kept as-is (masked in the loss)
        age = float(np.asarray(image['age']))
        modality = int(np.asarray(image.get('modality', -1)))

        crops = [self.global_transfo(image.copy())]
        local_crop, loc_true = self._crop_local_with_location(image.copy())
        crops.append(local_crop)

        images = [crop['image'] for crop in crops]
        # Datasets without an atlas (Methods track: skull-strip only) yield no
        # 'label' key. Substitute an all-zero sentinel: the default collate
        # cannot batch None, and the atlas losses are guarded by
        # `glo_atlas.sum() != 0` / remove_zerotensor, so zeros are skipped.
        atlases = [crop.get('label') for crop in crops]
        atlases = [a if a is not None else torch.zeros_like(img)
                   for a, img in zip(atlases, images)]

        return (images, atlases, self.glo_mask_generator(), radiomics, features,
                loc_true, age, modality)


if __name__ == "__main__":
    main()
