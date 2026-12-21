"""SCF-Net | 双级自适应路由的息肉分割网络。

只依赖 PyTorch。默认使用 PVTv2-B2，B0 与 B2 共用相同的解码器结构。
    model = SCFNet()                      # 或 SCFNet("b0")
    model.load_state_dict(state_dict)     # 完整模型参数，使用原工程的 model 字段
    model.eval()
    logits = model(images)["logits"]      # [B, 1, H, W]，未做 sigmoid

可选 encoder_weights 只加载本地 PVTv2 骨干参数。未提供权重时随机初始化。
collect_aux=True 返回结构证据、两级路由权重和预测细化信息。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["EvidenceProbes", "SCFNet", "load_encoder_weights"]


# 1. PVTv2 编码器。保留原实现的模块命名和初始化顺序。
@torch.no_grad()
def _init_pvt(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)
    elif isinstance(module, nn.Conv2d):
        fan_out = math.prod(module.kernel_size) * module.out_channels // module.groups
        nn.init.normal_(module.weight, std=math.sqrt(2.0 / fan_out))
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if not self.training or self.drop_prob == 0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x * x.new_empty(shape).bernoulli_(keep) / keep


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

    def forward(self, x, height, width):
        batch, _, channels = x.shape
        x = x.transpose(1, 2).view(batch, channels, height, width)
        return self.dwconv(x).flatten(2).transpose(1, 2)


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = DWConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.apply(_init_pvt)

    def forward(self, x, height, width):
        x = self.dwconv(self.fc1(x), height, width)
        return self.fc2(self.act(x))


class Attention(nn.Module):
    """使用空间降采样后的键和值计算多头注意力。"""

    def __init__(self, dim, num_heads, sr_ratio):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        self.apply(_init_pvt)

    def forward(self, x, height, width):
        batch, tokens, dim = x.shape
        heads = self.num_heads
        q = self.q(x).reshape(batch, tokens, heads, dim // heads).permute(0, 2, 1, 3)
        if self.sr_ratio > 1:
            x = x.transpose(1, 2).reshape(batch, dim, height, width)
            x = self.norm(self.sr(x).flatten(2).transpose(1, 2))
        kv = self.kv(x).reshape(batch, -1, 2, heads, dim // heads)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        x = (attention @ v).transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim, heads, ratio, sr_ratio, drop_path):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, sr_ratio)
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * ratio)
        self.apply(_init_pvt)

    def forward(self, x, height, width):
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        return x + self.drop_path(self.mlp(self.norm2(x), height, width))


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels, dim, kernel, stride):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, kernel, stride=stride, padding=kernel // 2)
        self.norm = nn.LayerNorm(dim)
        self.apply(_init_pvt)

    def forward(self, x):
        x = self.proj(x)
        height, width = x.shape[-2:]
        return self.norm(x.flatten(2).transpose(1, 2)), height, width


class PVTv2(nn.Module):
    """输出四级特征，空间步长依次为 4、8、16、32。"""

    _variants: ClassVar[dict] = {
        "pvt_v2_b0": ((32, 64, 160, 256), (2, 2, 2, 2)),
        "pvt_v2_b2": ((64, 128, 320, 512), (3, 4, 6, 3)),
    }

    def __init__(self, name):
        super().__init__()
        if name not in self._variants:
            raise ValueError("Expected b0, b2, pvt_v2_b0 or pvt_v2_b2")
        self.widths, depths = self._variants[name]
        in_channels = 3
        for stage, width in enumerate(self.widths, start=1):
            kernel, stride = (7, 4) if stage == 1 else (3, 2)
            embed = OverlapPatchEmbed(in_channels, width, kernel, stride)
            setattr(self, f"patch_embed{stage}", embed)
            in_channels = width

        heads, ratios, reductions = (1, 2, 5, 8), (8, 8, 4, 4), (8, 4, 2, 1)
        drop_paths = iter(torch.linspace(0, 0.1, sum(depths)).tolist())
        for i, (dim, depth) in enumerate(zip(self.widths, depths)):
            blocks = nn.ModuleList(
                Block(dim, heads[i], ratios[i], reductions[i], next(drop_paths))
                for _ in range(depth)
            )
            setattr(self, f"block{i + 1}", blocks)
            setattr(self, f"norm{i + 1}", nn.LayerNorm(dim, eps=1e-6))
        self.apply(_init_pvt)

    def forward(self, x):
        features = []
        for stage in range(1, 5):
            x, height, width = getattr(self, f"patch_embed{stage}")(x)
            for block in getattr(self, f"block{stage}"):
                x = block(x, height, width)
            x = getattr(self, f"norm{stage}")(x)
            x = x.reshape(x.shape[0], height, width, -1).permute(0, 3, 1, 2).contiguous()
            features.append(x)
        return features


def load_encoder_weights(backbone, path):
    """严格加载本地 PVTv2 编码器参数，允许权重文件包含额外的分类头。"""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Local PVTv2 encoder weights missing: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    while isinstance(state, Mapping):
        nested = next(
            (
                state[k]
                for k in ("state_dict", "model", "model_state_dict", "backbone")
                if k in state and isinstance(state[k], Mapping)
            ),
            None,
        )
        if nested is None:
            break
        state = nested
    if not isinstance(state, Mapping):
        raise TypeError(f"Expected a PyTorch state dict in {path}")
    expected = backbone.state_dict()
    selected = {}
    extra_encoder = []
    pvt_prefixes = {name.split(".", 1)[0] for name in expected}
    for key, value in state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            continue
        parts = key.split(".")
        while parts and parts[0] in {"_orig_mod", "module", "model", "net", "backbone", "encoder"}:
            parts.pop(0)
        name = ".".join(parts)
        if name in expected:
            if name in selected:
                raise ValueError(f"Ambiguous encoder key: {name}")
            selected[name] = value
        elif parts and parts[0] in pvt_prefixes:
            # 相同通道数的骨干可能具有不同的块数。
            extra_encoder.append(name)
    missing = sorted(expected.keys() - selected.keys())
    wrong_shapes = [k for k, v in selected.items() if expected[k].shape != v.shape]
    if missing or wrong_shapes or extra_encoder:
        raise ValueError(
            f"Encoder checkpoint does not match: {path}. Missing {len(missing)} "
            f"{missing[:4]}; wrong shapes {wrong_shapes[:4]}; unexpected encoder "
            f"keys {extra_encoder[:4]}. Check B0/B2 selection."
        )
    backbone.load_state_dict(selected, strict=True)
    return {"source": str(path), "loaded_tensors": len(selected)}


# 2. 特征对齐与结构证据
def resize(x, size):
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def pw(cin, cout, act=True):
    layers = [nn.Conv2d(cin, cout, 1, bias=False), nn.GroupNorm(1, cout)]
    return nn.Sequential(*layers, *([nn.GELU()] if act else []))


def dw(channels, kernel=3):
    return nn.Sequential(
        nn.Conv2d(channels, channels, kernel, padding=kernel // 2, groups=channels, bias=False),
        nn.GroupNorm(1, channels),
        nn.GELU(),
    )


def _num_groups(channels: int, max_groups: int = 8) -> int:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return groups


class GroupNormAct(nn.Module):
    def __init__(self, channels: int, act: bool = True):
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.act = nn.GELU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(x))


class StyleAgnosticEncoderAlign(nn.Module):
    """统一通道数，对两组特征分别执行实例归一化和批归一化。"""

    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False)
        half_planes = out_planes // 2
        self.inorm = nn.InstanceNorm2d(half_planes, affine=True)
        self.bnorm = nn.BatchNorm2d(out_planes - half_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        split = x.shape[1] // 2
        x1, x2 = x[:, :split], x[:, split:]
        out = torch.cat([self.inorm(x1), self.bnorm(x2)], dim=1)
        return self.relu(out)


class LesionContext(nn.Module):
    """由 X2、X3、X4 建立共享结构上下文，输出边界强度、区域预测和支持特征。"""

    def __init__(self, channels, boundary_dim, boundary_sigma):
        super().__init__()
        c, d = channels, boundary_dim
        self.groups = math.gcd(4, d)
        self.maps = nn.ModuleList([pw(c, d) for _ in range(3)])
        self.local = dw(d)
        self.wide = nn.Sequential(dw(d, 7), pw(d, d, act=False))
        self.bdm_head = nn.Sequential(dw(d), nn.Conv2d(d, 1, 1))
        self.region_head = nn.Conv2d(d, 1, 1)
        self.kernel_head = nn.Conv2d(d, self.groups * 9, 1)
        self.context_mix = pw(d, d, act=False)
        self.to_support = nn.Conv2d(d, c, 1, bias=False)
        self.local_scale = nn.Parameter(torch.tensor(0.1))
        self.global_scale = nn.Parameter(torch.tensor(0.1))
        self.peak = boundary_sigma / math.sqrt(2.0 * math.pi)

    @staticmethod
    def _region_context(feature, p, boundary):
        f = feature.float()
        confidence = 1.0 - 0.5 * boundary
        fg_w, bg_w = p * confidence, (1.0 - p) * confidence

        def pool(weight):
            return (f * weight).sum((-2, -1), keepdim=True) / weight.sum(
                (-2, -1), keepdim=True
            ).clamp_min(1e-6)

        fg, bg = pool(fg_w), pool(bg_w)
        return (p * fg + (1.0 - p) * bg).to(feature.dtype)

    def _aggregate(self, feature, perception, p, boundary):
        n, c, h, w = feature.shape
        kernels = self.kernel_head(perception).float().reshape(n, self.groups, 9, h, w)
        neighbors_p = F.unfold(p, 3, padding=1).reshape(n, 1, 9, h, w)
        neighbors_b = F.unfold(boundary, 3, padding=1).reshape(n, 1, 9, h, w)
        center_p, center_b = p.unsqueeze(2), boundary.unsqueeze(2)
        agreement = center_p * neighbors_p + (1.0 - center_p) * (1.0 - neighbors_p)
        # 软约束保留弱响应邻域，图像外的填充位置在 softmax 前排除。
        affinity = (0.25 + 0.75 * agreement) * (1.0 - 0.5 * torch.maximum(center_b, neighbors_b))
        kernels = kernels + affinity.clamp_min(1e-6).log()
        valid = F.unfold(torch.ones_like(p), 3, padding=1).reshape(n, 1, 9, h, w)
        kernels = kernels.masked_fill(valid == 0, float("-inf"))
        weights = kernels.softmax(dim=2).to(feature.dtype)
        values = F.unfold(feature, 3, padding=1).reshape(n, self.groups, c // self.groups, 9, h, w)
        return (values * weights.unsqueeze(2)).sum(3).reshape(n, c, h, w)

    def forward(self, features):
        if len(features) != 3:
            raise ValueError("LesionContext expects [X2, X3, X4]")
        size = features[0].shape[-2:]
        mapped = [resize(op(x), size) for op, x in zip(self.maps, features)]
        fused = sum(mapped) / 3.0
        local = fused + self.local(fused)
        wide = local + self.wide(local)
        raw_bdm = F.softplus(self.bdm_head(local))
        b = (raw_bdm / self.peak).clamp(0.0, 1.0)
        region_logits = self.region_head(wide)
        # 引导图在上下文聚合中停止梯度，原始输出仍可接受各自的监督。
        p = region_logits.detach().float().sigmoid()
        b_hint = b.detach().float()
        pooled = self._region_context(wide, p, b_hint)
        perception = wide + pooled
        detail = self._aggregate(local, perception, p, b_hint)
        context = local + self.local_scale * self.context_mix(detail) + self.global_scale * pooled
        return {
            "bdm": raw_bdm,
            "gate": b,
            "support_feature": self.to_support(context),
            "region_logits": region_logits,
        }


# 3. 分层校正与局部补偿
class StructuralRectification(nn.Module):
    """用结构上下文更新高层参考，结合语义一致性与局部响应校正低层特征。"""

    def __init__(self, channels):
        super().__init__()
        d = max(8, channels // 4)
        self.proj_low = pw(channels, d, act=False)
        self.proj_high = pw(channels, d, act=False)
        self.semantic_gate = nn.Sequential(pw(2 * d, d), dw(d), nn.Conv2d(d, 1, 1), nn.Sigmoid())
        self.boundary_projection = nn.Sequential(pw(channels, d), pw(d, channels, act=False))
        self.boundary_gamma = nn.Parameter(torch.tensor(0.1))
        self.local_head = nn.Sequential(dw(channels), nn.Conv2d(channels, 1, 1))
        self.rescue_strength = nn.Parameter(torch.tensor(-1.1))
        self.fuse = nn.Sequential(pw(2 * channels, d), dw(d), pw(d, channels, act=False))
        self.alpha = nn.Parameter(torch.tensor(0.2))
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, f_low, f_high, boundary, collect_aux=False):
        size = f_low.shape[-2:]
        raw_high = resize(f_high, size)
        b = resize(boundary["gate"], size)
        context = resize(boundary["support_feature"], size)
        boundary_update = self.boundary_gamma * b * self.boundary_projection(context)
        f_high = raw_high + boundary_update

        low, high = self.proj_low(f_low), self.proj_high(f_high)
        sim = (
            F.normalize(low.float(), dim=1, eps=1e-6) * F.normalize(high.float(), dim=1, eps=1e-6)
        ).sum(1, keepdim=True)
        gate = self.semantic_gate(torch.cat([low, high], dim=1)).float()
        r_sem = sim.sigmoid() * gate
        local_logits = self.local_head(f_low)
        rho = self.rescue_strength.sigmoid()
        boost = (1.0 - r_sem) * rho * local_logits.float().sigmoid()
        support = r_sem + boost

        eta = self.alpha.sigmoid()
        coefficient = support + eta * (1.0 - support) * gate
        modulated = coefficient.to(f_low.dtype) * f_low
        out = f_low + self.gamma * self.fuse(torch.cat([modulated, f_high], dim=1))

        info = None
        if collect_aux:

            def rms(x):
                return x.float().square().mean((1, 2, 3)).sqrt()

            info = {
                "before": f_low,
                "after": out,
                "r_sem": r_sem,
                "r_used": support,
                "boost": boost,
                "coefficient": coefficient,
                "gate": gate,
                "rho": rho,
                "eta": eta,
                "gamma": self.gamma,
                "boundary_gamma": self.boundary_gamma,
                "local_logits": local_logits,
                "rescue_enabled": r_sem.new_ones(r_sem.shape[0]),
                "boundary_enabled": r_sem.new_ones(r_sem.shape[0]),
                "reference_update_ratio": rms(boundary_update) / rms(raw_high).clamp_min(1e-6),
                "update_ratio": rms(out - f_low) / rms(f_low).clamp_min(1e-6),
            }
        return out, support, info


# 4. 候选路由与预测细化
class CandidateFusion(nn.Module):
    """按像素结合解码查询、候选内容和结构支持度，对候选特征加权。"""

    def __init__(self, channels, count):
        super().__init__()
        h = max(8, channels // 4)
        self.source_proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, h, 1, bias=False), GroupNormAct(h))
            for _ in range(count)
        )
        self.target_proj = nn.Sequential(nn.Conv2d(channels, h, 1, bias=False), GroupNormAct(h))
        self.out_proj = nn.Sequential(
            nn.Conv2d(h, channels, 1, bias=False), GroupNormAct(channels, act=False)
        )
        self.gamma = nn.Parameter(torch.tensor(0.35))
        self.local_refine = nn.Sequential(
            nn.Conv2d(h, h, 3, padding=1, groups=h, bias=False),
            GroupNormAct(h),
            nn.Conv2d(h, h, 1, bias=False),
            GroupNormAct(h, act=False),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(2 * h, h, 1, bias=False),
            GroupNormAct(h),
            nn.Conv2d(h, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        self.scores = nn.ModuleList(
            nn.Sequential(nn.Conv2d(2 * h, h, 1, bias=False), GroupNormAct(h), nn.Conv2d(h, 1, 1))
            for _ in range(count)
        )
        self.level_bias = nn.Parameter(torch.zeros(1, count, 1, 1))
        self.rel_beta = nn.Parameter(torch.tensor(0.5))

    def forward(self, sources, decoder, support, grid, collect_aux=False):
        values = [proj(resize(x, grid)) for proj, x in zip(self.source_proj, sources)]
        q = self.target_proj(resize(decoder, grid))
        # X4 没有对应的校正图。令其先验为 1，使对数偏置为 0。
        priors = torch.cat(
            [resize(r, grid) if r is not None else torch.ones_like(q[:, :1]) for r in support],
            dim=1,
        )
        scores = torch.cat(
            [head(torch.cat([v, q], dim=1)) for head, v in zip(self.scores, values)], dim=1
        )
        scores = scores.float() + self.level_bias.float()
        logits = scores + self.rel_beta.float() * priors.float().clamp(1e-4, 1).log()
        weights = logits.softmax(dim=1)
        fused = sum(weights[:, i : i + 1].to(v.dtype) * v for i, v in enumerate(values))
        refined = fused + self.local_refine(fused)
        gate = self.gate(torch.cat([q, refined], 1))
        out = self.gamma * self.out_proj(gate * refined)

        info = None
        if collect_aux:
            info = {
                "q": q,
                "values": values,
                "weights": weights,
                "used_weights": weights,
                "priors": priors,
                "scores": scores,
                "gate": gate,
                "beta": self.rel_beta,
                "gamma": self.gamma,
                "routable": True,
            }
        return out, info


class ConvBN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class PredictionRefinement(nn.Module):
    """根据局部估计与上一层预测之间的分歧调整残差更新。"""

    def __init__(self, channels):
        super().__init__()
        self.conv0 = ConvBN(2 * channels, channels)
        self.conv_spatial_att = nn.Sequential(
            nn.Conv2d(channels, 1, 3, padding=1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid()
        )
        self.conv_out = nn.Conv2d(channels, 1, 1)
        self.gamma = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, prior_logit, base, routed, collect_aux=False):
        features = torch.cat([base, resize(routed, base.shape[-2:])], dim=1)
        feat = self.conv0(features)
        prior = prior_logit.sigmoid()
        local = self.conv_spatial_att(feat)
        disagreement = (local - prior).abs()
        gain = prior + self.gamma * disagreement
        decoded = feat * gain
        info = None
        if collect_aux:
            info = {
                "local_probability": local,
                "disagreement": disagreement,
                "gate": gain,
                "gamma": self.gamma,
            }
        return prior_logit + self.conv_out(decoded), decoded, info


class ResidualDecoder(nn.Module):
    """在当前特征分辨率上残差更新解码特征与预测。"""

    def __init__(self, channels):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1, bias=False),
            GroupNormAct(channels),
            nn.Conv2d(channels, channels, 1),
        )
        self.logit = nn.Conv2d(channels, 1, 1)

    def forward(self, prior_logit, base, skip):
        feat = base + self.mix(torch.cat([base, resize(skip, base.shape[-2:])], dim=1))
        return resize(prior_logit, base.shape[-2:]) + self.logit(feat), feat


# 5. 完整 SCF-Net
@contextmanager
def _component_init(name):
    """沿用原工程按模块名称分配的初始化种子。"""
    seed = torch.initial_seed()
    offset = int.from_bytes(hashlib.sha256(name.encode("ascii")).digest()[:8], "little")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed((seed + offset) % (2**63 - 1))
        yield


class SCFNet(nn.Module):
    """双级路由完整模型。backbone_name 可选 b2、b0 或对应的 pvt_v2_b2、pvt_v2_b0。"""

    def __init__(
        self,
        backbone_name: str = "pvt_v2_b2",
        channels: int = 64,
        boundary_dim: int = 32,
        boundary_sigma: float = 3.0,
        *,
        encoder_weights: str | Path | None = None,
    ):
        super().__init__()
        if channels < 8 or channels % 2:
            raise ValueError("channels must be an even integer >= 8")
        if boundary_dim < 4 or not math.isfinite(boundary_sigma) or boundary_sigma <= 0:
            raise ValueError("Expected boundary_dim >= 4 and a positive finite boundary_sigma")
        name = backbone_name.lower()
        self.backbone_name = {"b0": "pvt_v2_b0", "b2": "pvt_v2_b2"}.get(name, name)
        self.channels = channels
        self.backbone = PVTv2(self.backbone_name)
        if encoder_weights is not None:
            load_encoder_weights(self.backbone, encoder_weights)
        self.align = nn.ModuleList(
            StyleAgnosticEncoderAlign(width, channels) for width in self.backbone.widths
        )
        self.seed = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False), nn.BatchNorm2d(channels)
        )
        self.seed_logit = nn.Conv2d(channels, 1, 3, padding=1)
        hidden = max(8, channels // 4)
        self.detail = nn.Sequential(
            pw(channels, hidden), dw(hidden), pw(hidden, channels, act=False)
        )
        self.detail_scale = nn.Parameter(torch.tensor(0.1))
        self.decoder4 = ResidualDecoder(channels)
        self.decoder1 = ResidualDecoder(channels)

        with _component_init("dpr3"):
            self.dpr3 = PredictionRefinement(channels)
        with _component_init("dpr2"):
            self.dpr2 = PredictionRefinement(channels)
        with _component_init("adr3"):
            self.adr3 = CandidateFusion(channels, 3)
        with _component_init("adr2"):
            self.adr2 = CandidateFusion(channels, 2)
        with _component_init("boundary"):
            self.boundary = LesionContext(channels, boundary_dim, boundary_sigma)
        self.hsp = nn.ModuleDict()
        for name in ("hsp3", "hsp2"):
            with _component_init(name):
                self.hsp[name] = StructuralRectification(channels)

    def encode(self, image: torch.Tensor):
        """提取四级特征并统一通道数，保留原始图像尺寸。"""
        levels = self.backbone(image)
        return {
            "input_size": image.shape[-2:],
            "features": tuple(layer(x) for layer, x in zip(self.align, levels)),
        }

    def decode(self, cache, collect_aux: bool = False):
        x1, x2, x3, x4 = cache["features"]
        size8 = x2.shape[-2:]
        evidence = self.boundary((x2, x3, x4))
        z3, r3, h3 = self.hsp["hsp3"](x3, x4, evidence, collect_aux)
        z2, r2, h2 = self.hsp["hsp2"](x2, z3, evidence, collect_aux)
        z1 = x1 + self.detail_scale * self.detail(x1)

        v4, v3 = resize(x4, size8), resize(z3, size8)
        seed = self.seed(torch.cat([v4, v3, z2], dim=1))
        p4, d4 = self.decoder4(self.seed_logit(seed), v4, seed)

        # 第 3 级直接在 X3 网格选择 X4、Z3、Z2，避免先放大再缩小。
        s3, t3 = self.adr3((x4, z3, z2), d4, (None, r3, r2), x3.shape[-2:], collect_aux)
        p3, d3, g3 = self.dpr3(p4, v3, s3, collect_aux)
        # 第 2 级用第 3 级更新后的解码特征作查询，在 X2 网格选择 Z3、Z2。
        s2, t2 = self.adr2((z3, z2), d3, (r3, r2), size8, collect_aux)
        p2, d2, g2 = self.dpr2(p3, z2, s2, collect_aux)
        p1, _ = self.decoder1(p2, z1, d2)

        size = cache["input_size"]
        out = {"logits": resize(p1, size), "aux_logits": [resize(p2, size), resize(p3, size)]}
        if collect_aux:
            out.update(
                boundary=evidence,
                hsp={"hsp3": h3, "hsp2": h2},
                adr={"adr3": t3, "adr2": t2},
                dpr={"dpr3": g3, "dpr2": g2},
            )
        return out

    def forward(self, x: torch.Tensor, collect_aux: bool = False):
        """输入 [B,3,H,W]，返回与输入同分辨率的主预测和两级辅助预测。"""
        return self.decode(self.encode(x), collect_aux=collect_aux)


# 6. 可选的独立探针头，不注册到 SCFNet 的参数中。
class ProbeHead(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))

    def forward(self, x):
        return self.net(x)


class EvidenceProbes(nn.Module):
    """接收 model(x, collect_aux=True) 的输出。级内共享读出头，级间独立。"""

    def __init__(self, channels: int = 64):
        super().__init__()
        h = max(8, channels // 4)
        base_seed = torch.initial_seed() + 21991
        self.adr, self.hsp = nn.ModuleDict(), nn.ModuleDict()
        for index, stage in enumerate(("adr3", "adr2", "hsp3", "hsp2")):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed((base_seed + index) % (2**63 - 1))
                if stage.startswith("adr"):
                    self.adr[stage] = ProbeHead(2 * h, h)
                else:
                    self.hsp[stage] = ProbeHead(channels, h)

    def adr_logits(self, out):
        return {
            s: [
                self.adr[s](torch.cat([trace["q"].detach(), v.detach()], dim=1))
                for v in trace["values"]
            ]
            for s, trace in out["adr"].items()
        }

    def forward(self, out):
        if "hsp" not in out or "adr" not in out:
            raise ValueError("Pass the result of model(x, collect_aux=True)")
        before_after = {
            s: {t: self.hsp[s](trace[t].detach()) for t in ("before", "after")}
            for s, trace in out["hsp"].items()
        }
        return before_after, self.adr_logits(out)
