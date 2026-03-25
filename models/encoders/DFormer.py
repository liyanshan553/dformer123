import warnings
from collections import OrderedDict
from copy import deepcopy
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, build_dropout

# from mmcv.cnn.utils.weight_init import (constant_init, trunc_normal_,
#                                         trunc_normal_init)
# from mmcv.runner import (BaseModule, CheckpointLoader, ModuleList,
#                          load_state_dict)
from mmengine.model.base_module import BaseModule
from mmengine.runner.checkpoint import load_state_dict

# from mmcv.utils import to_2tuple
import math


class LayerNorm(nn.Module):
    r"""LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4, norm_cfg=dict(type="SyncBN", requires_grad=True)):
        super().__init__()

        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.pos = nn.Conv2d(dim * mlp_ratio, dim * mlp_ratio, 3, padding=1, groups=dim * mlp_ratio)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = x.permute(0, 3, 1, 2)
        x = self.pos(x) + x
        x = x.permute(0, 2, 3, 1)
        x = self.act(x)
        x = self.fc2(x)

        return x


class RelationCoordGate(nn.Module):
    def __init__(self, dim, reduction=4, min_channels=16, norm_cfg=dict(type="BN", requires_grad=True)):
        super().__init__()
        mid = max(min_channels, dim // reduction)
        self.conv1 = nn.Conv2d(dim * 2, mid, 1, bias=False)
        self.norm1 = build_norm_layer(norm_cfg, mid)[1]
        self.act = nn.GELU()
        self.conv_h = nn.Conv2d(mid, dim * 2, 1, bias=True)
        self.conv_w = nn.Conv2d(mid, dim * 2, 1, bias=True)

    def forward(self, x):
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).transpose(2, 3)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.norm1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.transpose(2, 3)
        a = torch.sigmoid(self.conv_h(y_h) * self.conv_w(y_w))
        g_r, g_d = torch.chunk(a, 2, dim=1)
        return g_r, g_d


class CCMRFuse(nn.Module):
    def __init__(self, dim, reduction=4, min_channels=16, norm_cfg=dict(type="BN", requires_grad=True), **kwargs):
        super().__init__()
        self.use_consistency = kwargs.get("use_consistency", True)
        self.use_conflict = kwargs.get("use_conflict", True)
        self.use_coord_gate = kwargs.get("use_coord_gate", True)
        self.bidirectional = kwargs.get("bidirectional", True)
        self.use_residual = kwargs.get("use_residual", True)

        if self.use_coord_gate:
            self.rel_gate = RelationCoordGate(
                dim,
                reduction=reduction,
                min_channels=min_channels,
                norm_cfg=norm_cfg,
            )
            self.simple_gate = None
        else:
            self.rel_gate = None
            self.simple_gate = nn.Conv2d(dim * 2, dim * 2, 1, bias=True)

        self.phi_r = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            build_norm_layer(norm_cfg, dim)[1],
            nn.GELU(),
            nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=False),
            build_norm_layer(norm_cfg, dim)[1],
        )
        self.phi_d = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            build_norm_layer(norm_cfg, dim)[1],
            nn.GELU(),
            nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=False),
            build_norm_layer(norm_cfg, dim)[1],
        )
        self.psi = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 1, bias=False),
            build_norm_layer(norm_cfg, dim)[1],
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=False),
        )
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))
        self.gamma = nn.Parameter(torch.zeros(1))
        state_ch = kwargs.get("state_ch", 16)
        self.trust_proj = nn.Conv2d(state_ch, dim, kernel_size=1, bias=True)
        self.risk_proj = nn.Conv2d(state_ch, dim, kernel_size=1, bias=True)
        self.beta_t = nn.Parameter(torch.zeros(1))
        self.beta_r = nn.Parameter(torch.zeros(1))

        nn.init.zeros_(self.trust_proj.weight)
        nn.init.zeros_(self.trust_proj.bias)
        nn.init.zeros_(self.risk_proj.weight)
        nn.init.zeros_(self.risk_proj.bias)

    def _relation_gate(self, x):
        if self.rel_gate is not None:
            return self.rel_gate(x)
        g_r, g_d = torch.chunk(torch.sigmoid(self.simple_gate(x)), 2, dim=1)
        return g_r, g_d

    def forward(self, r, d, trust_bias=None, risk_bias=None):
        r = r.permute(0, 3, 1, 2)
        d = d.permute(0, 3, 1, 2)

        c = r * d if self.use_consistency else torch.zeros_like(r)
        u = torch.abs(r - d) if self.use_conflict else torch.zeros_like(r)
        s = 0.5 * (r + d)

        if trust_bias is not None:
            tb = F.interpolate(trust_bias, size=c.shape[-2:], mode="bilinear", align_corners=False)
            c = c * (1 + self.beta_t * torch.sigmoid(self.trust_proj(tb)))

        if risk_bias is not None:
            rb = F.interpolate(risk_bias, size=u.shape[-2:], mode="bilinear", align_corners=False)
            u = u * (1 + self.beta_r * torch.sigmoid(self.risk_proj(rb)))

        g_r, g_d = self._relation_gate(torch.cat([c, u], dim=1))
        r_ = r + self.alpha * g_r * self.phi_d(d)
        if self.bidirectional:
            d_ = d + self.beta * g_d * self.phi_r(r)
        else:
            d_ = d

        base = r_ * d_
        if self.use_residual:
            delta = self.psi(torch.cat([base, torch.abs(r_ - d_), s], dim=1))
            out = base + self.gamma * delta
        else:
            out = base

        return out.permute(0, 2, 3, 1)


class CDTM(nn.Module):
    def __init__(
        self,
        dim,
        reduction=4,
        min_channels=8,
        norm_cfg=dict(type="BN", requires_grad=True),
        use_conflict=True,
        use_depth_instability=True,
    ):
        super().__init__()
        mid = max(min_channels, dim // reduction)

        self.use_conflict = use_conflict
        self.use_depth_instability = use_depth_instability
        self.depth_smooth = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.gate_net = nn.Sequential(
            nn.Conv2d(2, mid, 3, padding=1, bias=False),
            build_norm_layer(norm_cfg, mid)[1],
            nn.GELU(),
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False),
            build_norm_layer(norm_cfg, mid)[1],
            nn.GELU(),
            nn.Conv2d(mid, 1, 1, bias=True),
        )
        self.lambda_gate = nn.Parameter(torch.zeros(1))

    def forward(self, r, d):
        r = r.permute(0, 3, 1, 2)
        d = d.permute(0, 3, 1, 2)

        if self.use_conflict:
            u_map = torch.abs(r - d).mean(dim=1, keepdim=True)
        else:
            u_map = torch.zeros_like(d[:, :1])

        if self.use_depth_instability:
            d_s = self.depth_smooth(d)
            h_map = torch.abs(d - d_s).mean(dim=1, keepdim=True)
        else:
            h_map = torch.zeros_like(d[:, :1])

        z = torch.cat([u_map, h_map], dim=1)
        m = torch.sigmoid(self.gate_net(z))
        scale = 1 + torch.tanh(self.lambda_gate) * (0.5 - m)
        d = d * scale

        return d.permute(0, 2, 3, 1)


class HCRRLite(nn.Module):
    def __init__(
        self,
        rgb_dim,
        depth_dim,
        target_depth_dim,
        state_ch=16,
        route_depth=True,
        route_ccmr=True,
        use_sep_loss=True,
    ):
        super().__init__()
        self.state_ch = state_ch
        self.route_depth_enabled = route_depth
        self.route_ccmr_enabled = route_ccmr
        self.use_sep_loss = use_sep_loss

        self.rgb_proj = nn.Conv2d(rgb_dim, state_ch, kernel_size=1, bias=False)
        self.depth_proj = nn.Conv2d(depth_dim, state_ch, kernel_size=1, bias=False)
        self.depth_smooth = nn.Conv2d(state_ch, state_ch, kernel_size=3, padding=1, groups=state_ch, bias=False)

        self.trust_head = nn.Sequential(
            nn.Conv2d(state_ch * 3, state_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(state_ch),
            nn.GELU(),
            nn.Conv2d(state_ch, state_ch, kernel_size=3, padding=1, bias=True),
        )
        self.risk_head = nn.Sequential(
            nn.Conv2d(state_ch * 2, state_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(state_ch),
            nn.GELU(),
            nn.Conv2d(state_ch, state_ch, kernel_size=3, padding=1, bias=True),
        )

        self.trust_down = nn.Conv2d(state_ch, state_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.risk_down = nn.Conv2d(state_ch, state_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.trust_gate = nn.Conv2d(state_ch * 2, 1, kernel_size=1, bias=True)
        self.risk_gate = nn.Conv2d(state_ch * 2, 1, kernel_size=1, bias=True)

        self.depth_trust_proj = nn.Conv2d(state_ch, target_depth_dim, kernel_size=1, bias=True)
        self.depth_risk_proj = nn.Conv2d(state_ch, target_depth_dim, kernel_size=1, bias=True)
        self.alpha_t = nn.Parameter(torch.zeros(1))
        self.alpha_r = nn.Parameter(torch.zeros(1))

        nn.init.zeros_(self.depth_trust_proj.weight)
        nn.init.zeros_(self.depth_trust_proj.bias)
        nn.init.zeros_(self.depth_risk_proj.weight)
        nn.init.zeros_(self.depth_risk_proj.bias)

    def _global_gate(self, gate_net, cur_state, prev_state):
        pooled = F.adaptive_avg_pool2d(torch.cat([cur_state, prev_state], dim=1), output_size=1)
        return torch.sigmoid(gate_net(pooled))

    def update_state(self, rgb, depth, trust_prev=None, risk_prev=None):
        r_hat = self.rgb_proj(rgb)
        d_hat = self.depth_proj(depth)

        c = r_hat * d_hat
        u = torch.abs(r_hat - d_hat)
        h = torch.abs(d_hat - self.depth_smooth(d_hat))

        # Trust is modeled as high-consistency evidence with low conflict / low instability.
        trust_in = torch.cat([c, 1 - torch.sigmoid(u), 1 - torch.sigmoid(h)], dim=1)
        risk_in = torch.cat([u, h], dim=1)

        trust_cur = self.trust_head(trust_in)
        risk_cur = self.risk_head(risk_in)

        if trust_prev is None or risk_prev is None:
            trust = trust_cur
            risk = risk_cur
        else:
            trust_prev = self.trust_down(trust_prev)
            risk_prev = self.risk_down(risk_prev)

            gate_t = self._global_gate(self.trust_gate, trust_cur, trust_prev)
            gate_r = self._global_gate(self.risk_gate, risk_cur, risk_prev)
            trust = gate_t * trust_prev + (1 - gate_t) * trust_cur
            risk = gate_r * risk_prev + (1 - gate_r) * risk_cur

        if self.use_sep_loss:
            sep_loss = (torch.sigmoid(trust) * torch.sigmoid(risk)).mean()
        else:
            sep_loss = trust.new_zeros(())

        return trust, risk, sep_loss

    def route_depth(self, depth_next, trust, risk):
        if (not self.route_depth_enabled) or trust is None or risk is None:
            return depth_next

        if trust.shape[-2:] != depth_next.shape[-2:]:
            trust = F.interpolate(trust, size=depth_next.shape[-2:], mode="bilinear", align_corners=False)
        if risk.shape[-2:] != depth_next.shape[-2:]:
            risk = F.interpolate(risk, size=depth_next.shape[-2:], mode="bilinear", align_corners=False)

        delta_t = self.depth_trust_proj(trust)
        delta_r = self.depth_risk_proj(risk)
        delta = self.alpha_t * torch.sigmoid(delta_t) - self.alpha_r * torch.sigmoid(delta_r)
        return depth_next * (1 + delta)


class attention(nn.Module):
    def __init__(
        self,
        dim,
        num_head=8,
        window=7,
        norm_cfg=dict(type="SyncBN", requires_grad=True),
        drop_depth=False,
        use_ccmr=False,
        ccmr_cfg=None,
        use_cdtm=False,
        cdtm_cfg=None,
    ):
        super().__init__()
        self.num_head = num_head
        self.window = window

        self.q = nn.Linear(dim, dim)
        self.q_cut = nn.Linear(dim, dim // 2)
        self.a = nn.Linear(dim, dim)
        self.l = nn.Linear(dim, dim)
        self.conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.e_conv = nn.Conv2d(dim // 2, dim // 2, 7, padding=3, groups=dim // 2)
        self.e_fore = nn.Linear(dim // 2, dim // 2)
        self.e_back = nn.Linear(dim // 2, dim // 2)

        self.proj = nn.Linear(dim // 2 * 3, dim)
        if not drop_depth:
            self.proj_e = nn.Linear(dim // 2 * 3, dim // 2)
        if window != 0:
            self.short_cut_linear = nn.Linear(dim // 2 * 3, dim // 2)
            self.kv = nn.Linear(dim, dim)
            self.pool = nn.AdaptiveAvgPool2d(output_size=(7, 7))
            self.proj = nn.Linear(dim * 2, dim)
            if not drop_depth:
                self.proj_e = nn.Linear(dim * 2, dim // 2)

        self.act = nn.GELU()
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
        self.norm_e = LayerNorm(dim // 2, eps=1e-6, data_format="channels_last")
        self.drop_depth = drop_depth
        ccmr_cfg = deepcopy(ccmr_cfg) if ccmr_cfg is not None else {}
        cdtm_cfg = deepcopy(cdtm_cfg) if cdtm_cfg is not None else {}
        self.use_ccmr = use_ccmr and (not drop_depth)
        self.use_cdtm = use_cdtm and (not drop_depth)
        if self.use_ccmr:
            self.ccmr = CCMRFuse(
                dim=dim // 2,
                reduction=ccmr_cfg.get("reduction", 4),
                min_channels=ccmr_cfg.get("min_channels", 16),
                norm_cfg=norm_cfg,
                use_consistency=ccmr_cfg.get("use_consistency", True),
                use_conflict=ccmr_cfg.get("use_conflict", True),
                use_coord_gate=ccmr_cfg.get("use_coord_gate", True),
                bidirectional=ccmr_cfg.get("bidirectional", True),
                use_residual=ccmr_cfg.get("use_residual", True),
            )
        if self.use_cdtm:
            self.cdtm = CDTM(
                dim=dim // 2,
                reduction=cdtm_cfg.get("reduction", 4),
                min_channels=cdtm_cfg.get("min_channels", 8),
                norm_cfg=norm_cfg,
                use_conflict=cdtm_cfg.get("use_conflict", True),
                use_depth_instability=cdtm_cfg.get("use_depth_instability", True),
            )

    def forward(self, x, x_e, trust_bias=None, risk_bias=None):
        B, H, W, C = x.size()
        x = self.norm(x)
        x_e = self.norm_e(x_e)
        if self.window != 0:
            short_cut = torch.cat([x, x_e], dim=3)  ##########
            short_cut = short_cut.permute(0, 3, 1, 2)  #############

        q = self.q(x)
        cutted_x = self.q_cut(x)
        x = self.l(x).permute(0, 3, 1, 2)
        x = self.act(x)

        a = self.conv(x)
        a = a.permute(0, 2, 3, 1)
        a = self.a(a)

        if self.window != 0:
            b = x.permute(0, 2, 3, 1)
            kv = self.kv(b)
            kv = kv.reshape(B, H * W, 2, self.num_head, C // self.num_head // 2).permute(2, 0, 3, 1, 4)
            k, v = kv.unbind(0)
            short_cut = self.pool(short_cut).permute(0, 2, 3, 1)
            short_cut = self.short_cut_linear(short_cut)
            short_cut = short_cut.reshape(B, -1, self.num_head, C // self.num_head // 2).permute(0, 2, 1, 3)
            m = short_cut
            attn = (m * (C // self.num_head // 2) ** -0.5) @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = (
                (attn @ v)
                .reshape(B, self.num_head, self.window, self.window, C // self.num_head // 2)
                .permute(0, 1, 4, 2, 3)
                .reshape(B, C // 2, self.window, self.window)
            )
            attn = F.interpolate(attn, (H, W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)

        x_e = self.e_back(self.e_conv(self.e_fore(x_e).permute(0, 3, 1, 2)).permute(0, 2, 3, 1))
        if self.use_cdtm:
            x_e = self.cdtm(cutted_x, x_e)
        if self.use_ccmr:
            cutted_x = self.ccmr(cutted_x, x_e, trust_bias=trust_bias, risk_bias=risk_bias)
        else:
            cutted_x = cutted_x * x_e
        x = q * a

        if self.window != 0:
            x = torch.cat([x, attn, cutted_x], dim=3)
        else:
            x = torch.cat([x, cutted_x], dim=3)
        if not self.drop_depth:
            x_e = self.proj_e(x)
        x = self.proj(x)

        return x, x_e


class Block(nn.Module):
    def __init__(
        self,
        index,
        dim,
        num_head,
        norm_cfg=dict(type="SyncBN", requires_grad=True),
        mlp_ratio=4.0,
        block_index=0,
        last_block_index=50,
        window=7,
        dropout_layer=None,
        drop_depth=False,
        use_ccmr=False,
        ccmr_cfg=None,
        use_cdtm=False,
        cdtm_cfg=None,
    ):
        super().__init__()

        self.index = index
        layer_scale_init_value = 1e-6
        if block_index > last_block_index:
            window = 0
        self.attn = attention(
            dim,
            num_head,
            window=window,
            norm_cfg=norm_cfg,
            drop_depth=drop_depth,
            use_ccmr=use_ccmr,
            ccmr_cfg=ccmr_cfg,
            use_cdtm=use_cdtm,
            cdtm_cfg=cdtm_cfg,
        )
        self.mlp = MLP(dim, mlp_ratio, norm_cfg=norm_cfg)
        self.dropout_layer = build_dropout(dropout_layer) if dropout_layer else torch.nn.Identity()

        self.layer_scale_1 = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)

        if not drop_depth:
            self.layer_scale_1_e = nn.Parameter(layer_scale_init_value * torch.ones((dim // 2)), requires_grad=True)
            self.layer_scale_2_e = nn.Parameter(layer_scale_init_value * torch.ones((dim // 2)), requires_grad=True)
            self.mlp_e2 = MLP(dim // 2, mlp_ratio)
        self.drop_depth = drop_depth

    def forward(self, x, x_e, trust_bias=None, risk_bias=None):
        res_x, res_e = x, x_e
        x, x_e = self.attn(x, x_e, trust_bias=trust_bias, risk_bias=risk_bias)

        x = res_x + self.dropout_layer(self.layer_scale_1.unsqueeze(0).unsqueeze(0) * x)

        x = x + self.dropout_layer(self.layer_scale_2.unsqueeze(0).unsqueeze(0) * self.mlp(x))
        if not self.drop_depth:
            x_e = res_e + self.dropout_layer(self.layer_scale_1_e.unsqueeze(0).unsqueeze(0) * x_e)
            x_e = x_e + self.dropout_layer(self.layer_scale_2_e.unsqueeze(0).unsqueeze(0) * self.mlp_e2(x_e))

        return x, x_e


class DFormer(BaseModule):
    def __init__(
        self,
        in_channels=4,
        depths=(2, 2, 8, 2),
        dims=(32, 64, 128, 256),
        out_indices=(0, 1, 2, 3),
        windows=[7, 7, 7, 7],
        norm_cfg=dict(type="SyncBN", requires_grad=True),
        mlp_ratios=[8, 8, 4, 4],
        num_heads=(2, 4, 10, 16),
        last_block=[50, 50, 50, 50],
        drop_path_rate=0.1,
        use_ccmr=False,
        ccmr_stages=(False, True, True, False),
        ccmr_cfg=None,
        use_cdtm=False,
        cdtm_stages=(False, True, True, False),
        cdtm_cfg=None,
        use_hcrr=False,
        hcrr_src_stages=(1, 2),
        hcrr_cfg=None,
        init_cfg=None,
    ):
        super().__init__()
        print(drop_path_rate)
        self.depths = depths
        self.init_cfg = init_cfg
        self.out_indices = out_indices
        self.use_ccmr = use_ccmr
        self.ccmr_stages = tuple(ccmr_stages)
        if len(self.ccmr_stages) != len(depths):
            raise ValueError("ccmr_stages length must match number of stages")
        self.ccmr_cfg = deepcopy(ccmr_cfg) if ccmr_cfg is not None else {}
        self.use_cdtm = use_cdtm
        self.cdtm_stages = tuple(cdtm_stages)
        if len(self.cdtm_stages) != len(depths):
            raise ValueError("cdtm_stages length must match number of stages")
        self.cdtm_cfg = deepcopy(cdtm_cfg) if cdtm_cfg is not None else {}
        self.use_hcrr = use_hcrr
        self.hcrr_src_stages = tuple(hcrr_src_stages)
        self.hcrr_cfg = deepcopy(hcrr_cfg) if hcrr_cfg is not None else {}
        if self.use_hcrr:
            for stage_idx in self.hcrr_src_stages:
                if stage_idx < 1 or stage_idx >= len(depths) - 1:
                    raise ValueError("hcrr_src_stages must be selected from middle stages only")
            self.ccmr_cfg.setdefault("state_ch", self.hcrr_cfg.get("state_ch", 16))
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(3, dims[0] // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(dims[0] // 2),
            nn.GELU(),
            nn.Conv2d(dims[0] // 2, dims[0], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(dims[0]),
        )

        self.downsample_layers_e = nn.ModuleList()
        stem_e = nn.Sequential(
            nn.Conv2d(1, dims[0] // 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(dims[0] // 4),
            nn.GELU(),
            nn.Conv2d(dims[0] // 4, dims[0] // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(dims[0] // 2),
        )

        self.downsample_layers.append(stem)
        self.downsample_layers_e.append(stem_e)

        for i in range(len(dims) - 1):
            stride = 2
            downsample_layer = nn.Sequential(
                build_norm_layer(norm_cfg, dims[i])[1],
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=3, stride=stride, padding=1),
            )
            self.downsample_layers.append(downsample_layer)

            downsample_layer_e = nn.Sequential(
                build_norm_layer(norm_cfg, dims[i] // 2)[1],
                nn.Conv2d(dims[i] // 2, dims[i + 1] // 2, kernel_size=3, stride=stride, padding=1),
            )
            self.downsample_layers_e.append(downsample_layer_e)

        self.stages = nn.ModuleList()
        self.hcrr_modules = nn.ModuleDict()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(len(dims)):
            stage_use_ccmr = self.use_ccmr and self.ccmr_stages[i]
            stage_use_cdtm = self.use_cdtm and self.cdtm_stages[i]
            stage = nn.Sequential(
                *[
                    Block(
                        index=cur + j,
                        dim=dims[i],
                        window=windows[i],
                        dropout_layer=dict(type="DropPath", drop_prob=dp_rates[cur + j]),
                        num_head=num_heads[i],
                        norm_cfg=norm_cfg,
                        block_index=depths[i] - j,
                        last_block_index=last_block[i],
                        mlp_ratio=mlp_ratios[i],
                        drop_depth=((i == 3) & (j == depths[i] - 1)),
                        use_ccmr=stage_use_ccmr,
                        ccmr_cfg=self.ccmr_cfg,
                        use_cdtm=stage_use_cdtm,
                        cdtm_cfg=self.cdtm_cfg,
                    )
                    for j in range(depths[i])
                ]
            )
            self.stages.append(stage)
            cur += depths[i]

        if self.use_hcrr:
            for i in self.hcrr_src_stages:
                self.hcrr_modules[str(i)] = HCRRLite(
                    rgb_dim=dims[i],
                    depth_dim=dims[i] // 2,
                    target_depth_dim=dims[i + 1] // 2,
                    state_ch=self.hcrr_cfg.get("state_ch", 16),
                    route_depth=self.hcrr_cfg.get("route_depth", True),
                    route_ccmr=self.hcrr_cfg.get("route_ccmr", True),
                    use_sep_loss=self.hcrr_cfg.get("use_sep_loss", False),
                )

        # for i in out_indices:
        #     layer = LayerNorm(dims[i], eps=1e-6, data_format="channels_first")
        #     layer_name = f'norm{i}'
        #     self.add_module(layer_name, layer)

    def init_weights(self, pretrained):
        _state_dict = torch.load(pretrained)
        if "state_dict_ema" in _state_dict.keys():
            _state_dict = _state_dict["state_dict_ema"]
        else:
            _state_dict = _state_dict["state_dict"]

        state_dict = OrderedDict()
        for k, v in _state_dict.items():
            if k.startswith("backbone."):
                state_dict[k[9:]] = v
            else:
                state_dict[k] = v

        if list(state_dict.keys())[0].startswith("module."):
            state_dict = {k[7:]: v for k, v in state_dict.items()}

        load_state_dict(self, state_dict, strict=False)

    def forward(self, x, x_e):
        if x_e is None:
            x_e = x
        if len(x.shape) == 3:
            x = x.unsqueeze(0)
        if len(x_e.shape) == 3:
            x_e = x_e.unsqueeze(0)

        x_e = x_e[:, 0, :, :].unsqueeze(1)

        trust_state = None
        risk_state = None
        self.hcrr_sep_loss = x.new_zeros(())
        active_hcrr = 0
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x_e = self.downsample_layers_e[i](x_e)

            if self.use_hcrr and (i in (2, 3)):
                src_idx = i - 1
                if str(src_idx) in self.hcrr_modules and trust_state is not None and risk_state is not None:
                    x_e = self.hcrr_modules[str(src_idx)].route_depth(x_e, trust_state, risk_state)

            x = x.permute(0, 2, 3, 1)
            x_e = x_e.permute(0, 2, 3, 1)
            route_ccmr = self.use_hcrr and self.hcrr_cfg.get("route_ccmr", True)
            use_stage_bias = route_ccmr and (i in (2, 3)) and trust_state is not None and risk_state is not None
            stage_trust = trust_state if use_stage_bias else None
            stage_risk = risk_state if use_stage_bias else None
            for blk in self.stages[i]:
                x, x_e = blk(x, x_e, trust_bias=stage_trust, risk_bias=stage_risk)
            x = x.permute(0, 3, 1, 2)
            x_e = x_e.permute(0, 3, 1, 2)
            outs.append(x)

            if self.use_hcrr and (i in self.hcrr_src_stages):
                trust_state, risk_state, sep_loss = self.hcrr_modules[str(i)].update_state(
                    x, x_e, trust_state, risk_state
                )
                self.hcrr_sep_loss = self.hcrr_sep_loss + sep_loss
                active_hcrr += 1
        if active_hcrr > 0:
            self.hcrr_sep_loss = self.hcrr_sep_loss / active_hcrr
        return outs, None


def DFormer_Tiny(pretrained=False, **kwargs):  # 81.5
    model = DFormer(
        dims=[32, 64, 128, 256],
        mlp_ratios=[8, 8, 4, 4],
        depths=[3, 3, 5, 2],
        num_heads=[1, 2, 4, 8],
        windows=[0, 7, 7, 7],
        **kwargs,
    )

    if pretrained:
        model = load_model_weights(model, "scnet", kwargs)
    return model


def DFormer_Small(pretrained=False, **kwargs):  # 81.0
    model = DFormer(
        dims=[64, 128, 256, 512],
        mlp_ratios=[8, 8, 4, 4],
        depths=[2, 2, 4, 2],
        num_heads=[1, 2, 4, 8],
        windows=[0, 7, 7, 7],
        **kwargs,
    )
    if pretrained:
        model = load_model_weights(model, "scnet", kwargs)
    return model


def DFormer_Base(pretrained=False, drop_path_rate=0.1, **kwargs):  # 82.1
    model = DFormer(
        dims=[64, 128, 256, 512],
        mlp_ratios=[8, 8, 4, 4],
        depths=[3, 3, 12, 2],
        num_heads=[1, 2, 4, 8],
        windows=[0, 7, 7, 7],
        drop_path_rate=drop_path_rate,
        **kwargs,
    )

    if pretrained:
        model = load_model_weights(model, "scnet", kwargs)
    return model


def DFormer_Large(pretrained=False, drop_path_rate=0.1, **kwargs):  # 82.1
    model = DFormer(
        dims=[96, 192, 288, 576],
        mlp_ratios=[8, 8, 4, 4],
        depths=[3, 3, 12, 2],
        num_heads=[1, 2, 4, 8],
        windows=[0, 7, 7, 7],
        drop_path_rate=drop_path_rate,
        **kwargs,
    )
    if pretrained:
        model = load_model_weights(model, "scnet", kwargs)
    return model
