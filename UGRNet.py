import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveBandGrouping(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        b, c, h, w = x.shape
        spectra = x.permute(0, 2, 3, 1).contiguous().view(-1, 1, c)
        grouped = F.adaptive_avg_pool1d(spectra, self.groups)
        grouped = grouped.view(b, h, w, self.groups).permute(0, 3, 1, 2).contiguous()
        return grouped


class SpectralGroupEncoder(nn.Module):
    def __init__(self, num_bands, stem_ch=8, groups=16):
        super().__init__()
        self.grouping = AdaptiveBandGrouping(groups)
        self.raw_stem = nn.Sequential(
            nn.Conv2d(num_bands, stem_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(stem_ch, stem_ch, 3, 2, 1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU6(inplace=True),
        )
        self.group_stem = nn.Sequential(
            nn.Conv2d(groups, stem_ch, 1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(stem_ch, stem_ch, 3, 2, 1, groups=stem_ch, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(stem_ch, stem_ch, 1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU6(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(stem_ch * 2, stem_ch, 1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        raw = self.raw_stem(x)
        grouped = self.group_stem(self.grouping(x))
        return self.fuse(torch.cat([raw, grouped], dim=1))


class CRB(nn.Module):
    def __init__(self, c_in, c_out, stride=1, expand=2):
        super().__init__()
        hidden = int(c_in * expand)
        squeeze = max(1, c_out // 4)
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.recalib = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_out, squeeze, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(squeeze, c_out, 1, bias=True),
            nn.Sigmoid(),
        )
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.conv(x)
        out = out * self.recalib(out)
        return out + self.shortcut(x)


class LocalContrastCalibrator(nn.Module):
    def __init__(self, c_in, c_out, stride=1, expand=2, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.base = CRB(c_in, c_out, stride=stride, expand=expand)
        self.contrast_path = nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, 1, 1, groups=c_out, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU6(inplace=True),
            nn.Conv2d(c_out, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        local_mean = F.avg_pool2d(out, kernel_size=3, stride=1, padding=1)
        contrast = out - local_mean
        scale = 0.1 * torch.tanh(self.res_scale)
        return out + scale * self.contrast_path(contrast)


class StabilityAwareTokenizer(nn.Module):
    def __init__(self, in_ch, dim):
        super().__init__()
        squeeze = max(4, in_ch // 4)
        self.spatial = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
        )
        self.stat_gate = nn.Sequential(
            nn.Conv2d(in_ch * 2, squeeze, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(squeeze, in_ch, 1, bias=True),
            nn.Sigmoid(),
        )
        self.proj = nn.Conv2d(in_ch, dim, 1, bias=False)
        self.proj_bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        spatial = self.spatial(x)
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = (x - mean).pow(2).mean(dim=(2, 3), keepdim=True)
        std = torch.sqrt(var + 1e-6)
        gate = self.stat_gate(torch.cat([mean, std], dim=1))
        x = x + spatial * gate
        x = self.proj_bn(self.proj(x))
        return x


class UncertaintyGatedRelation(nn.Module):
    def __init__(
        self,
        dim,
        relation_dim=8,
        mlp_ratio=1.5,
        dropout=0.05,
        prior_mode="ugr",
        topology_max_scale=0.2,
    ):
        super().__init__()
        valid_modes = {"none", "fixed", "learnable", "ugr"}
        if prior_mode not in valid_modes:
            raise ValueError(f"prior_mode must be one of {sorted(valid_modes)}, got {prior_mode}")
        self.prior_mode = prior_mode
        self.topology_max_scale = topology_max_scale
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, relation_dim, bias=False)
        self.k = nn.Linear(dim, relation_dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )
        self.topology_scale = nn.Parameter(torch.tensor(0.0))
        self.uncertainty_bias = nn.Parameter(torch.tensor(-1.0))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def _topology_prior(length, device, dtype):
        side = int(math.sqrt(length))
        if side * side != length:
            return None
        y, x = torch.meshgrid(
            torch.arange(side, device=device, dtype=dtype),
            torch.arange(side, device=device, dtype=dtype),
            indexing="ij",
        )
        coords = torch.stack((y.reshape(-1), x.reshape(-1)), dim=1)
        dist2 = (coords[:, None, :] - coords[None, :, :]).pow(2).sum(dim=-1)
        return -dist2 / max(float((side - 1) ** 2), 1.0)

    def forward(self, tokens):
        residual = tokens
        x = self.norm1(tokens)
        q = F.normalize(self.q(x), dim=-1)
        k = F.normalize(self.k(x), dim=-1)
        relation_logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.size(-1))
        relation = F.softmax(relation_logits, dim=-1)

        topology_prior = self._topology_prior(tokens.size(1), tokens.device, tokens.dtype)
        if topology_prior is not None and self.prior_mode != "none" and self.topology_max_scale > 0:
            if self.prior_mode == "fixed":
                topology_scale = relation_logits.new_tensor(self.topology_max_scale)
                relation_logits = relation_logits + topology_scale * topology_prior.unsqueeze(0)
            elif self.prior_mode == "learnable":
                topology_scale = self.topology_max_scale * torch.tanh(self.topology_scale)
                relation_logits = relation_logits + topology_scale * topology_prior.unsqueeze(0)
            else:
                entropy = -(relation * (relation + 1e-6).log()).sum(dim=-1, keepdim=True)
                entropy = entropy / math.log(tokens.size(1))
                uncertainty_gate = torch.sigmoid(4.0 * (entropy - 0.5) + self.uncertainty_bias)
                topology_scale = self.topology_max_scale * torch.tanh(self.topology_scale)
                relation_logits = relation_logits + topology_scale * uncertainty_gate * topology_prior.unsqueeze(0)
            relation = F.softmax(relation_logits, dim=-1)

        message = torch.matmul(relation, self.v(x))
        message = self.proj(message)
        gate = self.gate(torch.cat([x, message], dim=-1))
        tokens = residual + self.res_scale * gate * message
        tokens = tokens + self.res_scale * self.mlp(self.norm2(tokens))
        return tokens, relation


class UGRNet(nn.Module):
    def __init__(
        self,
        num_classes,
        num_bands,
        patch_size,
        stem_ch=8,
        stage=24,
        tf_dim=24,
        band_groups=16,
        relation_dim=8,
        graph_depth=2,
        use_lcc=True,
        relation_prior="ugr",
        topology_max_scale=0.2,
        perturb_scale_range=0.1,
        perturb_noise_std=0.02,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_bands = num_bands
        self.patch_size = patch_size
        self.perturb_scale_range = perturb_scale_range
        self.perturb_noise_std = perturb_noise_std

        self.stem = SpectralGroupEncoder(num_bands, stem_ch=stem_ch, groups=band_groups)
        self.stage = LocalContrastCalibrator(stem_ch, stage, stride=2, expand=2, enabled=use_lcc)
        self.tokenizer = StabilityAwareTokenizer(stage, tf_dim)
        self.graph_blocks = nn.ModuleList(
            [
                UncertaintyGatedRelation(
                    tf_dim,
                    relation_dim=relation_dim,
                    prior_mode=relation_prior,
                    topology_max_scale=topology_max_scale,
                )
                for _ in range(graph_depth)
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Conv2d(tf_dim, num_classes, 1)

    @staticmethod
    def source_perturb(x, scale_range=0.1, noise_std=0.02):
        b, c, _, _ = x.shape
        scale = 1.0 + (torch.rand(b, c, 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * scale_range
        noise = torch.randn_like(x) * noise_std
        return x * scale + noise

    def forward_features(self, x, return_aux=False):
        x = self.stem(x)
        x = self.stage(x)
        b, _, h, w = x.shape
        feat = self.tokenizer(x)
        tokens = feat.flatten(2).transpose(1, 2)
        relations = []
        for block in self.graph_blocks:
            tokens, relation = block(tokens)
            relations.append(relation)
        feat = tokens.transpose(1, 2).reshape(b, -1, h, w)
        pooled = self.pool(feat).flatten(1)
        if not return_aux:
            return feat, pooled
        relation = torch.stack(relations, dim=0).mean(dim=0)
        return feat, pooled, {"tokens": tokens, "relation": relation}

    def forward(self, x, return_aux=False):
        if return_aux:
            feat, pooled, aux = self.forward_features(x, return_aux=True)
            logits = self.head(self.pool(feat)).flatten(1)
            return logits, pooled, aux
        feat, pooled = self.forward_features(x, return_aux=False)
        logits = self.head(self.pool(feat)).flatten(1)
        return logits, pooled

    def forward_consistency(self, x):
        logits, feat, aux = self.forward(x, return_aux=True)
        x_aug = self.source_perturb(
            x,
            scale_range=self.perturb_scale_range,
            noise_std=self.perturb_noise_std,
        )
        logits_aug, feat_aug, aux_aug = self.forward(x_aug, return_aux=True)
        return logits, feat, aux, logits_aug, feat_aug, aux_aug
