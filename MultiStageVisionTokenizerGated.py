import math
from contextlib import nullcontext
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiStageVisionTokenizerGated(nn.Module):
    def __init__(
        self,
        base_vit,
        target_layer_indices: List[int] = [3, 7, 11],
        hidden_size: int = 2560,
        max_visual_tokens: int = 48,
        use_cls: bool = False,
        force_fp32: bool = True,
    ):
        super().__init__()
        self.base_vit = base_vit
        self.target_layer_indices = sorted(target_layer_indices)
        self.hidden_size = hidden_size
        self.max_visual_tokens = max_visual_tokens
        self.use_cls = use_cls
        self.force_fp32 = force_fp32

        vit_dim = base_vit.embed_dim
        self.num_stages = len(self.target_layer_indices)

        self.stage_logits = nn.Parameter(torch.zeros(self.num_stages))
        self.img_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.normal_(self.img_token, std=0.02)

        self.stage_token_scorers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(vit_dim),
                nn.Linear(vit_dim, vit_dim // 4),
                nn.GELU(),
                nn.Linear(vit_dim // 4, 1),
            )
            for _ in range(self.num_stages)
        ])
        for scorer in self.stage_token_scorers:
            nn.init.zeros_(scorer[-1].bias)

        self.proj = nn.Sequential(
            nn.LayerNorm(vit_dim),
            nn.Linear(vit_dim, hidden_size),
        )
        nn.init.xavier_uniform_(self.proj[1].weight, gain=0.5)
        nn.init.zeros_(self.proj[1].bias)

        self.register_buffer(
            "visual_pos_embed",
            self._build_sincos_pos_embed(max_visual_tokens, hidden_size),
            persistent=False,
        )

    @staticmethod
    def _build_sincos_pos_embed(num_tokens: int, dim: int) -> torch.Tensor:
        grid_h = max(1, int(math.sqrt(num_tokens)))
        grid_w = math.ceil(num_tokens / grid_h)
        yy, xx = torch.meshgrid(torch.arange(grid_h), torch.arange(grid_w), indexing="ij")
        coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=1)[:num_tokens].float()

        omega = torch.arange(dim // 4).float() / max(1, (dim // 4 - 1))
        omega = 1.0 / (10000 ** omega)
        out_y = coords[:, 0:1] * omega.unsqueeze(0)
        out_x = coords[:, 1:2] * omega.unsqueeze(0)
        pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
        return pos.unsqueeze(0)

    @staticmethod
    def _sanitize(x: torch.Tensor, clamp_value: float = 50.0) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=clamp_value, neginf=-clamp_value)
        return torch.clamp(x, min=-clamp_value, max=clamp_value)

    @staticmethod
    def _stable_l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
        denom = x.norm(dim=dim, keepdim=True).clamp_min(eps)
        return x / denom

    def extract_features(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        bsz = x.shape[0]
        x = self.base_vit.patch_embed(x)
        x = self._sanitize(x, clamp_value=15.0)

        if getattr(self.base_vit, "cls_token", None) is not None:
            cls_tokens = self.base_vit.cls_token.expand(bsz, -1, -1).to(dtype=x.dtype)
            x = torch.cat((cls_tokens, x), dim=1)

        if getattr(self.base_vit, "pos_embed", None) is not None:
            pos_embed = self.base_vit.pos_embed[:, : x.shape[1], :].to(device=x.device, dtype=x.dtype)
            x = self._sanitize(x + pos_embed, clamp_value=15.0)

        if getattr(self.base_vit, "pos_drop", None) is not None:
            x = self._sanitize(self.base_vit.pos_drop(x), clamp_value=15.0)

        out = {}
        for i, blk in enumerate(self.base_vit.blocks):
            x = self._sanitize(blk(x), clamp_value=15.0)
            if i in self.target_layer_indices:
                out[i] = x

        if getattr(self.base_vit, "norm", None) is not None:
            x = self._sanitize(self.base_vit.norm(x), clamp_value=15.0)
            if self.target_layer_indices[-1] not in out:
                out[self.target_layer_indices[-1]] = x
        return out

    def _select_and_pool_tokens(self, x: torch.Tensor, scorer: nn.Module) -> torch.Tensor:
        x = self._sanitize(x, clamp_value=10.0)
        n_tokens = x.shape[1]
        keep_k = min(self.max_visual_tokens, n_tokens)

        scores = scorer(x.float()).squeeze(-1)
        if keep_k < n_tokens:
            # 先按分数选出 Top-K token，再按原始空间顺序重排，保留空间邻接关系
            _, topk_idx = scores.topk(k=keep_k, dim=1, largest=True, sorted=False)
            topk_idx, _ = torch.sort(topk_idx, dim=1)  # 恢复原始顺序，避免打乱空间布局
            gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, x.size(-1))
            x = torch.gather(x, dim=1, index=gather_idx)

        # token 数不足时补零到固定长度，便于后续批处理
        if x.shape[1] < self.max_visual_tokens:
            pad_len = self.max_visual_tokens - x.shape[1]
            x = F.pad(x, (0, 0, 0, pad_len))
            
        return self._sanitize(x, clamp_value=10.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        autocast_ctx = nullcontext()
        if self.force_fp32 and x.is_cuda:
            autocast_ctx = torch.autocast(device_type="cuda", enabled=False)

        with autocast_ctx:
            if self.force_fp32: x = x.float()

            feats = self.extract_features(x)
            tokens_list = []
            for stage_idx, idx in enumerate(self.target_layer_indices):
                feat = feats[idx]
                if (not self.use_cls) and getattr(self.base_vit, "cls_token", None) is not None:
                    feat = feat[:, 1:, :]
                feat = self._select_and_pool_tokens(feat, self.stage_token_scorers[stage_idx])
                feat = self._stable_l2_normalize(feat, dim=-1)
                tokens_list.append(feat)

            stage_weights = torch.softmax(self.stage_logits, dim=0).to(tokens_list[0])
            fused = sum(w * feat for w, feat in zip(stage_weights, tokens_list))
            fused = self._stable_l2_normalize(fused, dim=-1)
            fused = F.layer_norm(fused, (fused.size(-1),))

            visual_tokens = self.proj(fused)
            visual_tokens = self._sanitize(visual_tokens, clamp_value=12.0)

            pos = self.visual_pos_embed[:, : visual_tokens.shape[1], :].to(visual_tokens)
            visual_tokens = self._sanitize(visual_tokens + pos, clamp_value=12.0)

            img_token = self.img_token.expand(visual_tokens.shape[0], -1, -1).to(visual_tokens.dtype)
            out = torch.cat([img_token, visual_tokens], dim=1)
            
        return out