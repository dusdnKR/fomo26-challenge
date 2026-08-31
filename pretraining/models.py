import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.blocks import UnetOutBlock
from monai.networks.layers.utils import get_act_layer, get_norm_layer
from monai.networks.blocks.convolutions import Convolution
from monai.networks.layers.factories import Act, Norm
from monai.utils import ensure_tuple_rep

from swin_unetr import SwinTransformer
from timm.models.layers import trunc_normal_
from typing import Optional, Sequence, Tuple, Union


# FreeSurfer aparc+aseg -> contiguous index count (matches main.NUM_ATLAS_CLASSES)
NUM_ATLAS_CLASSES = 101


class SSLHead_Swin(nn.Module):
    """SwinUNETR encoder plus one lightweight head per pretext task.

    The submitted encoder is ``self.SwinViT`` alone (350 tensors, 18.4M params);
    every head below is discarded after pretraining.
    """

    def __init__(self, args, dim=768, feat_dim=566, rad_dim=72):
        super(SSLHead_Swin, self).__init__()
        feature_size = 48

        patch_size = ensure_tuple_rep(2, 3)
        window_size = ensure_tuple_rep(7, 3)
        self.SwinViT = SwinTransformer(
            in_chans=args.in_channels,
            embed_dim=feature_size,
            window_size=window_size,
            patch_size=patch_size,
            depths=[2, 2, 18, 2],
            num_heads=[3, 6, 12, 24],
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            norm_layer=torch.nn.LayerNorm,
            use_checkpoint=True,
            spatial_dims=3,
        ).to(args.device)

        self.rotation_head = nn.Linear(dim, 10)
        self.location_head = nn.Linear(dim, 9)
        self.contrastive_head = nn.Linear(dim, 512)
        self.avgpool = nn.AdaptiveAvgPool3d(1)

        head_flat_dim = 32 * (4 ** 3)
        self.glo_feat_head = nn.Sequential(
            nn.Conv3d(dim, 32, 1),
            nn.InstanceNorm3d(32),
            nn.Flatten(),
            nn.Linear(head_flat_dim, feat_dim),
            # No ReLU: targets are z-scored (can be negative)
        )
        self.texture_head = nn.Sequential(
            nn.Conv3d(dim, 32, 1),
            nn.InstanceNorm3d(32),
            nn.Flatten(),
            nn.Linear(head_flat_dim, rad_dim),
            # No ReLU: targets are z-scored (can be negative)
        )

        # Age regression (participants.tsv), used by both tracks.
        self.age_head = nn.Linear(dim, 1)
        # Modality classification (Methods track). n_modalities is set by
        # datasets.get_brain_dataset (= len(MODALITY_CLASSES)); 0 disables it.
        n_modalities = getattr(args, 'n_modalities', 0)
        self.modality_head = nn.Linear(dim, n_modalities) if n_modalities > 0 else None

        self.mask_token = nn.Parameter(torch.zeros(1, 1, feature_size))
        trunc_normal_(self.mask_token, mean=0., std=.02)

        # Atlas segmentation decoder (Open track: 'atlas' in --tasks).
        self.decoder = ConvDecoder(spatial_dims=3, feature_size=feature_size,
                                   norm_name="instance", dim=dim)
        self.patch_size = 2
        self.out = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                out_channels=NUM_ATLAS_CLASSES)

        # ── ADReg: distillation-regularizer predictor (data2vec-style) ─────
        # Per-token MLP that predicts the EMA-teacher latent at masked positions
        # from the student's masked-view features. Lightweight by design: ADReg
        # is a regularizer, not a competing SSL objective.
        # Distill the deepest Swin stage (x4, 4^3 grid, 768 channels).
        self.distill_reg_layer = 4
        if getattr(args, 'distill_reg', False):
            _pdim = dim // (2 ** (4 - self.distill_reg_layer))  # stage-L channels
            self.distill_predictor = nn.Sequential(
                nn.Linear(_pdim, _pdim),
                nn.GELU(),
                nn.Linear(_pdim, _pdim),
            )
        else:
            self.distill_predictor = None

    def get_encoder(self):
        """Return the encoder module (for EMA copy, parameter iteration, etc.)."""
        return self.SwinViT

    def _swin_forward(self, x, mask=None):
        """SwinViT.forward with optional mask-token replacement.

        Returns (hidden_states_out, z4_pre_norm) so callers can avgpool z4 for
        the pooled token.
        """
        z = self.SwinViT.patch_embed(x)
        B, C, H, W, D = z.shape

        if mask is not None:
            z_flat = z.flatten(start_dim=2).transpose(1, 2)  # (B, L, C)
            L = z_flat.shape[1]
            mt = self.mask_token.expand(B, L, -1)
            w = mask.flatten(1).unsqueeze(-1).type_as(mt)
            z_flat = z_flat * (1.0 - w) + mt * w
            z = z_flat.transpose(1, 2).reshape(B, C, H, W, D)

        z0 = self.SwinViT.pos_drop(z)
        z0_out = self.SwinViT.proj_out(z0.contiguous())
        z1 = self.SwinViT.layers1[0](z0.contiguous())
        z1_out = self.SwinViT.proj_out(z1.contiguous())
        z2 = self.SwinViT.layers2[0](z1.contiguous())
        z2_out = self.SwinViT.proj_out(z2.contiguous())
        z3 = self.SwinViT.layers3[0](z2.contiguous())
        z3_out = self.SwinViT.proj_out(z3.contiguous())
        z4 = self.SwinViT.layers4[0](z3.contiguous())
        z4_out = self.SwinViT.proj_out(z4.contiguous())

        return [z0_out, z1_out, z2_out, z3_out, z4_out], z4

    def forward_encoder(self, encoder, x):
        """Run an external SwinTransformer (the ADReg EMA target encoder)."""
        z = encoder.patch_embed(x)
        z0 = encoder.pos_drop(z)
        z0_out = encoder.proj_out(z0.contiguous())
        z1 = encoder.layers1[0](z0.contiguous())
        z1_out = encoder.proj_out(z1.contiguous())
        z2 = encoder.layers2[0](z1.contiguous())
        z2_out = encoder.proj_out(z2.contiguous())
        z3 = encoder.layers3[0](z2.contiguous())
        z3_out = encoder.proj_out(z3.contiguous())
        z4 = encoder.layers4[0](z3.contiguous())
        z4_out = encoder.proj_out(z4.contiguous())

        return [z0_out, z1_out, z2_out, z3_out, z4_out], z4

    def encode(self, x):
        """Forward without masking."""
        hidden_states_out = self.SwinViT(x.contiguous())
        x4 = hidden_states_out[4]
        cls_token = self.avgpool(x4).flatten(start_dim=1)
        return hidden_states_out, cls_token

    def encode_mask(self, x, mask):
        hidden_states_out, z4 = self._swin_forward(x, mask=mask)
        cls_token = self.avgpool(z4).flatten(start_dim=1)
        return hidden_states_out, cls_token

    def forward_distill_reg(self, student_x4, teacher_x4_full, patch_mask):
        """ADReg: EMA-teacher latent-prediction regularizer.

        data2vec-style: predict the EMA target encoder's (layer-normalised)
        latent at the masked positions from the student's masked-view features.
        Collapse is prevented by the asymmetric design (EMA teacher on the full
        view + stop-gradient).

        Args:
            student_x4:      (B, dim, G, G, G) student features (encode_mask output).
            teacher_x4_full: (B, dim, G, G, G) EMA-teacher features, full view.
            patch_mask:      (B, N) with 1 at masked positions; N == G**3.

        Returns:
            scalar Smooth-L1 regularizer loss (averaged over masked tokens).
        """
        s = student_x4.flatten(2).transpose(1, 2)             # (B, N, dim)
        with torch.no_grad():
            t = teacher_x4_full.flatten(2).transpose(1, 2)    # (B, N, dim)
            t = F.layer_norm(t, (t.shape[-1],))               # normalise target
        pred = self.distill_predictor(s)                      # (B, N, dim)
        per_tok = F.smooth_l1_loss(pred, t, reduction='none').mean(dim=-1)  # (B, N)
        m = patch_mask.float()
        return (per_tok * m).sum() / m.sum().clamp(min=1.0)

    def forward_vicreg(self, feat):
        """VCR-ADReg: VICReg variance + covariance anti-collapse on features.

        Applied to the ADReg student stage-L features so the distilled latent
        cannot collapse toward the smooth EMA target. Tokens across the batch are
        treated as samples of a C-dim embedding:
          - variance  : hinge that keeps each channel's std >= 1;
          - covariance: pushes off-diagonal channel covariances to 0.
        Parameter-free; computed in fp32. Ref: VICReg (Bardes et al. 2022).

        Args:
            feat: (B, C, G, G, G) student stage-L features.
        Returns:
            (var_loss, cov_loss) scalars.
        """
        C = feat.shape[1]
        H = feat.flatten(2).transpose(1, 2).reshape(-1, C).float()   # (M, C)
        std = torch.sqrt(H.var(dim=0, unbiased=True) + 1e-4)         # (C,)
        var_loss = F.relu(1.0 - std).mean()
        Hc = H - H.mean(dim=0, keepdim=True)
        cov = (Hc.T @ Hc) / (H.shape[0] - 1)                        # (C, C)
        off = cov - torch.diag(torch.diagonal(cov))
        cov_loss = off.pow(2).sum() / C
        return var_loss, cov_loss

    def forward_rot(self, cls_token):
        return self.rotation_head(cls_token)

    def forward_loc(self, cls_token):
        return self.location_head(cls_token)

    def forward_contrastive(self, cls_token):
        return self.contrastive_head(cls_token)

    def forward_texture(self, x4):
        return self.texture_head(x4)

    def forward_global(self, x4):
        return self.glo_feat_head(x4)

    def forward_age(self, cls_token):
        return self.age_head(cls_token)

    def forward_modality(self, cls_token):
        return self.modality_head(cls_token) if self.modality_head is not None else None

    def forward_decoder(self, hidden_states_out):
        x_upsample = self.decoder(hidden_states_out)
        return self.out(x_upsample)


class ConvDecoder(nn.Module):
    def __init__(self, spatial_dims=3, feature_size=64, norm_name="instance", dim=1024):
        super(ConvDecoder, self).__init__()
        self.encoder10 = EncoderBlock(
            spatial_dims=spatial_dims,
            in_channels=16 * feature_size,
            out_channels=16 * feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
        )

        self.decoder5 = nn.Sequential(
            nn.Conv3d(dim, dim // 2, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(dim // 2),
            nn.LeakyReLU(),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
        )

        self.decoder4 = nn.Sequential(
            nn.Conv3d(dim, dim // 4, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(dim // 4),
            nn.LeakyReLU(),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
        )

        self.decoder3 = nn.Sequential(
            nn.Conv3d(dim // 2, dim // 8, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(dim // 8),
            nn.LeakyReLU(),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
        )
        self.decoder2 = nn.Sequential(
            nn.Conv3d(dim // 4, dim // 16, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(dim // 16),
            nn.LeakyReLU(),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
        )

        self.decoder1 = nn.Sequential(
            nn.Conv3d(dim // 8, dim // 16, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(dim // 16),
            nn.LeakyReLU(),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
        )

    def forward(self, hidden_states_out):
        dec4 = self.encoder10(hidden_states_out[4])
        dec3 = torch.cat((self.decoder5(dec4), hidden_states_out[3]), dim=1)
        dec2 = torch.cat((self.decoder4(dec3), hidden_states_out[2]), dim=1)
        dec1 = torch.cat((self.decoder3(dec2), hidden_states_out[1]), dim=1)
        dec0 = torch.cat((self.decoder2(dec1), hidden_states_out[0]), dim=1)
        out = self.decoder1(dec0)

        return out


class EncoderBlock(nn.Module):
    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[Sequence[int], int],
        stride: Union[Sequence[int], int],
        norm_name: Union[Tuple, str],
        act_name: Union[Tuple, str] = ("leakyrelu", {"inplace": True, "negative_slope": 0.01}),
        dropout: Optional[Union[Tuple, str, float]] = None,
    ):
        super().__init__()
        self.conv = get_conv_layer(
            spatial_dims,
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dropout=dropout,
            act=None,
            norm=None,
            conv_only=False,
        )
        self.lrelu = get_act_layer(name=act_name)
        self.norm = get_norm_layer(name=norm_name, spatial_dims=spatial_dims, channels=out_channels)

    def forward(self, inp):
        out = self.conv(inp)
        out = self.norm(out)
        out = self.lrelu(out)

        return out


def get_conv_layer(
    spatial_dims: int,
    in_channels: int,
    out_channels: int,
    kernel_size: Union[Sequence[int], int] = 3,
    stride: Union[Sequence[int], int] = 1,
    act: Optional[Union[Tuple, str]] = Act.PRELU,
    norm: Optional[Union[Tuple, str]] = Norm.INSTANCE,
    dropout: Optional[Union[Tuple, str, float]] = None,
    bias: bool = False,
    conv_only: bool = True,
    is_transposed: bool = False,
):
    padding = get_padding(kernel_size, stride)
    output_padding = None
    if is_transposed:
        output_padding = get_output_padding(kernel_size, stride, padding)
    return Convolution(
        spatial_dims,
        in_channels,
        out_channels,
        strides=stride,
        kernel_size=kernel_size,
        act=act,
        norm=norm,
        dropout=dropout,
        bias=bias,
        conv_only=conv_only,
        is_transposed=is_transposed,
        padding=padding,
        output_padding=output_padding,
    )


def get_padding(
    kernel_size: Union[Sequence[int], int], stride: Union[Sequence[int], int]
) -> Union[Tuple[int, ...], int]:

    kernel_size_np = np.atleast_1d(kernel_size)
    stride_np = np.atleast_1d(stride)
    padding_np = (kernel_size_np - stride_np + 1) / 2
    if np.min(padding_np) < 0:
        raise AssertionError("padding value should not be negative, please change the kernel size and/or stride.")
    padding = tuple(int(p) for p in padding_np)

    return padding if len(padding) > 1 else padding[0]


def get_output_padding(
    kernel_size: Union[Sequence[int], int], stride: Union[Sequence[int], int], padding: Union[Sequence[int], int]
) -> Union[Tuple[int, ...], int]:
    kernel_size_np = np.atleast_1d(kernel_size)
    stride_np = np.atleast_1d(stride)
    padding_np = np.atleast_1d(padding)

    out_padding_np = 2 * padding_np + stride_np - kernel_size_np
    if np.min(out_padding_np) < 0:
        raise AssertionError("out_padding value should not be negative, please change the kernel size and/or stride.")
    out_padding = tuple(int(p) for p in out_padding_np)

    return out_padding if len(out_padding) > 1 else out_padding[0]
