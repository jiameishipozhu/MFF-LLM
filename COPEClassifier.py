from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from MultiStageVisionTokenizerGated import MultiStageVisionTokenizerGated


class COPEMultiModalClassifier(nn.Module):
    def __init__(self, base_vit, qwen_model, tokenizer, class_labels: List[str], hidden_size: int,
                 max_visual_tokens: int = 48, max_text_tokens: int = 48, use_cls: bool = False,
                 vit_unfreeze_blocks: int = 12, force_tokenizer_fp32: bool = True, prompt_text: str = "",
                 detach_visual_to_qwen: bool = False, ctr_dim: int = 256):
        super().__init__()
        self.class_labels = class_labels
        self.num_classes = len(class_labels)  # 自动识别为 2
        self.hidden_size = hidden_size
        self.detach_visual_to_qwen = detach_visual_to_qwen

        self._configure_vit(base_vit, vit_unfreeze_blocks)
        self.vision_tokenizer = MultiStageVisionTokenizerGated(base_vit=base_vit, target_layer_indices=[3, 7, 11],
                                                               hidden_size=hidden_size,
                                                               max_visual_tokens=max_visual_tokens, use_cls=use_cls,
                                                               force_fp32=force_tokenizer_fp32)

        self.token_score = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, hidden_size // 4), nn.GELU(),
                                         nn.Linear(hidden_size // 4, 1))
        self.pre_classifier_norm = nn.LayerNorm(hidden_size)
        self.visual_head = nn.Sequential(nn.Linear(hidden_size, hidden_size // 2), nn.GELU(), nn.Dropout(0.50),
                                         nn.Linear(hidden_size // 2, self.num_classes))

        self.qwen_model = qwen_model
        for p in self.qwen_model.parameters(): p.requires_grad = False
        self.qwen_model.eval()

        qwen_hidden = self._infer_qwen_hidden_size(qwen_model)
        self.qwen_bridge = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, qwen_hidden))

        self.qwen_pool_query = nn.Parameter(torch.randn(1, 1, qwen_hidden) * 0.02)
        self.qwen_pool = nn.MultiheadAttention(embed_dim=qwen_hidden, num_heads=max(1, qwen_hidden // 128),
                                               batch_first=True, dropout=0.0)
        self.qwen_pool_norm = nn.LayerNorm(qwen_hidden)
        self.qwen_head = nn.Sequential(nn.LayerNorm(qwen_hidden), nn.Linear(qwen_hidden, self.num_classes))

        fusion_in_dim = hidden_size + qwen_hidden + self.num_classes * 2
        self.fusion_gate = nn.Sequential(nn.LayerNorm(fusion_in_dim), nn.Linear(fusion_in_dim, fusion_in_dim // 4),
                                         nn.GELU(), nn.Dropout(0.20), nn.Linear(fusion_in_dim // 4, self.num_classes))
        nn.init.constant_(self.fusion_gate[-1].bias, 0.0)

        self.ctr_proj_v = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, ctr_dim))
        self.ctr_proj_q = nn.Sequential(nn.LayerNorm(qwen_hidden), nn.Linear(qwen_hidden, ctr_dim))

        self._build_prompt_cache(tokenizer, prompt_text, max_text_tokens)

    def _build_prompt_cache(self, tokenizer, prompt_text: str, max_text_tokens: int):
        enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_text_tokens,
                        add_special_tokens=True)
        self.register_buffer("prompt_input_ids", enc["input_ids"], persistent=False)
        self.register_buffer("prompt_attention_mask", enc["attention_mask"], persistent=False)
        with torch.no_grad():
            self.register_buffer("prompt_embeds",
                                 self.qwen_model.get_input_embeddings()(enc["input_ids"]).detach().float(),
                                 persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.qwen_model.eval()
        if not any(p.requires_grad for p in self.vision_tokenizer.base_vit.parameters()):
            self.vision_tokenizer.base_vit.eval()
        return self

    @staticmethod
    def _infer_qwen_hidden_size(qwen_model) -> int:
        for attr in ("hidden_size", "n_embd", "d_model"):
            if hasattr(qwen_model.config, attr): return int(getattr(qwen_model.config, attr))
        return int(qwen_model.get_input_embeddings().weight.shape[1])

    @staticmethod
    def _configure_vit(vit_model, vit_unfreeze_blocks: int):
        for p in vit_model.parameters(): p.requires_grad = False
        if vit_unfreeze_blocks > 0:
            start = max(0, len(vit_model.blocks) - vit_unfreeze_blocks)
            for i in range(start, len(vit_model.blocks)):
                for p in vit_model.blocks[i].parameters(): p.requires_grad = True
            if hasattr(vit_model, "norm"):
                for p in vit_model.norm.parameters(): p.requires_grad = True

    def _pool_visual(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        core_tokens = visual_tokens[:, 1:, :] if visual_tokens.size(1) > 1 else visual_tokens
        scores = self.token_score(core_tokens.float()).squeeze(-1)
        weights = torch.softmax(scores - scores.amax(dim=1, keepdim=True), dim=1).unsqueeze(-1).to(core_tokens)
        pooled = ((core_tokens * weights).sum(dim=1) + core_tokens.mean(dim=1) + core_tokens.amax(dim=1)) / 3.0
        return self.pre_classifier_norm(torch.clamp(pooled, min=-10.0, max=10.0).float())

    def _pool_qwen(self, hidden: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        query = self.qwen_pool_query.expand(hidden.size(0), -1, -1).to(hidden)
        pooled, _ = self.qwen_pool(query=query, key=hidden, value=hidden, key_padding_mask=key_padding_mask)
        return self.qwen_pool_norm(pooled.squeeze(1).float())

    def forward(self, images: torch.Tensor):
        visual_tokens = torch.clamp(self.vision_tokenizer(images), -20.0, 20.0)
        visual_feat = self._pool_visual(visual_tokens)
        visual_logits = torch.clamp(self.visual_head(visual_feat).float(), -20.0, 20.0)

        qwen_tokens = visual_tokens.detach() if self.detach_visual_to_qwen else visual_tokens
        qwen_tokens = torch.clamp(self.qwen_bridge(qwen_tokens.float()), -10.0, 10.0)

        batch_size = qwen_tokens.size(0)
        prompt_embeds = self.prompt_embeds.expand(batch_size, -1, -1).to(qwen_tokens)
        prompt_mask = self.prompt_attention_mask.expand(batch_size, -1).to(qwen_tokens.device)
        prefix_mask = torch.ones(batch_size, qwen_tokens.size(1), device=qwen_tokens.device, dtype=prompt_mask.dtype)

        inputs_embeds = torch.clamp(torch.cat([qwen_tokens, prompt_embeds], dim=1), -10.0, 10.0)
        attention_mask = torch.cat([prefix_mask, prompt_mask], dim=1)

        with torch.autocast(device_type="cuda", enabled=False):
            hidden = self.qwen_model(inputs_embeds=inputs_embeds.float(), attention_mask=attention_mask,
                                     return_dict=True).last_hidden_state.float()

        hidden = torch.clamp(hidden, -20.0, 20.0)
        qwen_feat = self._pool_qwen(hidden[:, qwen_tokens.size(1):, :], key_padding_mask=~(prompt_mask.bool()))
        qwen_logits = torch.clamp(self.qwen_head(qwen_feat).float(), -20.0, 20.0)

        fusion_input = torch.cat([visual_feat, qwen_feat, visual_logits, qwen_logits], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(fusion_input.float()))
        fused_logits = torch.clamp((gate * visual_logits + (1.0 - gate) * qwen_logits).float(), -20.0, 20.0)

        return {
            "visual_logits": visual_logits, "qwen_logits": qwen_logits, "fused_logits": fused_logits,
            "visual_feat": visual_feat, "qwen_feat": qwen_feat,
            "ctr_v": F.normalize(self.ctr_proj_v(visual_feat.float()), dim=-1),
            "ctr_q": F.normalize(self.ctr_proj_q(qwen_feat.float()), dim=-1),
        }