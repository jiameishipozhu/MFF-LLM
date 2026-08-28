import logging
from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import f1_score  # 导入 f1_score 计算模块

logger = logging.getLogger(__name__)


def _compute_grad_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            grad = p.grad.detach()
            if not torch.isnan(grad).any() and not torch.isinf(grad).any():
                total += float(grad.norm(2).item()) ** 2
    return total ** 0.5


def _safe_logits(x: torch.Tensor) -> torch.Tensor:
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=20.0, neginf=-20.0)
    return torch.clamp(x, min=-20.0, max=20.0)


def _contrastive_loss(z_v: torch.Tensor, z_q: torch.Tensor, temperature: float = 0.07):
    z_v = F.normalize(z_v.float(), dim=-1)
    z_q = F.normalize(z_q.float(), dim=-1)
    logits = torch.matmul(z_v, z_q.t()) / temperature
    labels = torch.arange(z_v.size(0), device=z_v.device)
    loss_v2q = F.cross_entropy(logits, labels)
    loss_q2v = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_v2q + loss_q2v)


def _supervised_contrastive_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.12):
    features = F.normalize(features.float(), dim=-1)
    logits = torch.matmul(features, features.t()) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(features.device)
    self_mask = torch.eye(features.size(0), device=features.device, dtype=mask.dtype)
    mask = mask - self_mask
    exp_logits = torch.exp(logits) * (1.0 - self_mask)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-8))
    pos_count = mask.sum(dim=1)
    mean_log_prob_pos = (mask * log_prob).sum(dim=1) / pos_count.clamp_min(1.0)
    valid = (pos_count > 0).float()
    loss = -(mean_log_prob_pos * valid).sum() / valid.sum().clamp_min(1.0)
    return loss


def _compute_losses(outputs, labels, criterion, epoch, args_kwargs):
    visual_logits = _safe_logits(outputs["visual_logits"])
    qwen_logits = _safe_logits(outputs["qwen_logits"])
    fused_logits = _safe_logits(outputs["fused_logits"])

    loss_visual = criterion(visual_logits, labels)
    loss_qwen = criterion(qwen_logits, labels)
    loss_fused = criterion(fused_logits, labels)

    # loss_cls = 0.45 * loss_visual + 0.20 * loss_qwen + 0.35 * loss_fused
    loss_cls = 0.20 * loss_visual + 0.10 * loss_qwen + 0.70 * loss_fused

    loss_ctr = torch.zeros((), device=labels.device)
    if epoch >= args_kwargs['contrastive_start_epoch'] and "ctr_v" in outputs:
        loss_ctr = _contrastive_loss(outputs["ctr_v"], outputs["ctr_q"], args_kwargs['contrastive_temp'])

    loss_supcon = torch.zeros((), device=labels.device)
    if epoch >= args_kwargs['supcon_start_epoch'] and "visual_feat" in outputs:
        loss_supcon = _supervised_contrastive_loss(outputs["visual_feat"], labels, args_kwargs['supcon_temp'])

    loss = loss_cls + args_kwargs.get('contrastive_weight', 0.05) * loss_ctr + args_kwargs.get('supcon_weight', 0.1) * loss_supcon

    return {
        "loss": loss, "loss_ctr": loss_ctr, "loss_supcon": loss_supcon,
        "visual_logits": visual_logits, "qwen_logits": qwen_logits, "fused_logits": fused_logits,
    }


def train_one_epoch(model, ema_model, train_loader, criterion, optimizer, device, epoch,
                    scheduler=None, scaler=None, gradient_accumulation_steps=1,
                    max_grad_norm=1.0, use_amp=False, log_interval=50, **kwargs):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {
        "loss": 0.0,
        "loss_ctr": 0.0,
        "loss_supcon": 0.0,
        "visual_correct": 0,
        "qwen_correct": 0,
        "fused_correct": 0,
        "samples": 0
    }
    skipped = 0

    # 新增：收集训练集的全局标签和预测结果用于计算宏平均 F1
    all_labels = []
    all_preds_visual = []
    all_preds_qwen = []
    all_preds_fused = []

    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1} Train")
    for step, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        batch_size = labels.size(0)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            outputs = model(images)
            pack = _compute_losses(outputs, labels, criterion, epoch, kwargs)
            loss = pack["loss"] / gradient_accumulation_steps

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            skipped += 1
            continue

        loss.backward()

        if ((step + 1) % gradient_accumulation_steps == 0) or ((step + 1) == len(train_loader)):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            
            # 核心修改：判空保护，只有在存在 EMA 时才更新
            if ema_model is not None:
                ema_model.update_parameters(model)
                
            if scheduler:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        totals["loss"] += pack["loss"].item() * batch_size
        totals["loss_ctr"] += pack["loss_ctr"].item() * batch_size if isinstance(pack["loss_ctr"], torch.Tensor) else 0.0
        totals["loss_supcon"] += pack["loss_supcon"].item() * batch_size if isinstance(pack["loss_supcon"], torch.Tensor) else 0.0
        
        preds_v = pack["visual_logits"].argmax(1)
        preds_q = pack["qwen_logits"].argmax(1)
        preds_f = pack["fused_logits"].argmax(1)
        
        totals["visual_correct"] += (preds_v == labels).sum().item()
        totals["qwen_correct"] += (preds_q == labels).sum().item()
        totals["fused_correct"] += (preds_f == labels).sum().item()
        totals["samples"] += batch_size

        # 记录每批次结果，用于 F1 计算
        all_labels.extend(labels.cpu().tolist())
        all_preds_visual.extend(preds_v.cpu().tolist())
        all_preds_qwen.extend(preds_q.cpu().tolist())
        all_preds_fused.extend(preds_f.cpu().tolist())

        pbar.set_postfix(
            loss=f"{totals['loss'] / totals['samples']:.4f}",
            v_acc=f"{totals['visual_correct'] / totals['samples']:.4f}",
            f_acc=f"{totals['fused_correct'] / totals['samples']:.4f}",
        )

    # 统一计算训练集的 Macro F1 分数
    visual_f1 = f1_score(all_labels, all_preds_visual, average="macro") if all_labels else 0.0
    qwen_f1 = f1_score(all_labels, all_preds_qwen, average="macro") if all_labels else 0.0
    fused_f1 = f1_score(all_labels, all_preds_fused, average="macro") if all_labels else 0.0

    num_samples = max(totals["samples"], 1)
    metrics = {
        "loss": totals["loss"] / num_samples,
        "loss_ctr": totals["loss_ctr"] / num_samples,
        "loss_supcon": totals["loss_supcon"] / num_samples,
        "visual_acc": totals["visual_correct"] / num_samples,
        "qwen_acc": totals["qwen_correct"] / num_samples,
        "fused_acc": totals["fused_correct"] / num_samples,
        "visual_f1": visual_f1,
        "qwen_f1": qwen_f1,
        "fused_f1": fused_f1,
        # 新增：返回所有的真实标签和融合模型的预测标签
        "labels": all_labels,           
        "preds_fused": all_preds_fused
    }
    return metrics, skipped


@torch.no_grad()
def validate(model, val_loader, criterion, device, use_amp=False, epoch=999, **kwargs):
    model.eval()
    totals = {
        "loss": 0.0,
        "loss_ctr": 0.0,
        "loss_supcon": 0.0,
        "visual_correct": 0,
        "qwen_correct": 0,
        "fused_correct": 0,
        "samples": 0
    }
    skipped = 0

    # 收集全局标签和预测结果用于计算宏平均 F1
    all_labels = []
    all_preds_visual = []
    all_preds_qwen = []
    all_preds_fused = []

    pbar = tqdm(val_loader, desc="Validating")
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        batch_size = labels.size(0)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            outputs = model(images)
            pack = _compute_losses(outputs, labels, criterion, epoch, kwargs)
            loss = pack["loss"]

        if not torch.isfinite(loss):
            skipped += 1
            continue

        totals["loss"] += pack["loss"].item() * batch_size
        totals["loss_ctr"] += pack["loss_ctr"].item() * batch_size if isinstance(pack["loss_ctr"], torch.Tensor) else 0.0
        totals["loss_supcon"] += pack["loss_supcon"].item() * batch_size if isinstance(pack["loss_supcon"], torch.Tensor) else 0.0

        preds_v = pack["visual_logits"].argmax(1)
        preds_q = pack["qwen_logits"].argmax(1)
        preds_f = pack["fused_logits"].argmax(1)

        totals["visual_correct"] += (preds_v == labels).sum().item()
        totals["qwen_correct"] += (preds_q == labels).sum().item()
        totals["fused_correct"] += (preds_f == labels).sum().item()
        totals["samples"] += batch_size

        # 记录每批次结果
        all_labels.extend(labels.cpu().tolist())
        all_preds_visual.extend(preds_v.cpu().tolist())
        all_preds_qwen.extend(preds_q.cpu().tolist())
        all_preds_fused.extend(preds_f.cpu().tolist())

        pbar.set_postfix(
            v_acc=f"{totals['visual_correct'] / totals['samples']:.4f}",
            f_acc=f"{totals['fused_correct'] / totals['samples']:.4f}",
        )

    # 统一计算 Macro F1 分数
    visual_f1 = f1_score(all_labels, all_preds_visual, average="macro") if all_labels else 0.0
    qwen_f1 = f1_score(all_labels, all_preds_qwen, average="macro") if all_labels else 0.0
    fused_f1 = f1_score(all_labels, all_preds_fused, average="macro") if all_labels else 0.0

    num_samples = max(totals["samples"], 1)
    metrics = {
        "loss": totals["loss"] / num_samples,
        "loss_ctr": totals["loss_ctr"] / num_samples,
        "loss_supcon": totals["loss_supcon"] / num_samples,
        "visual_acc": totals["visual_correct"] / num_samples,
        "qwen_acc": totals["qwen_correct"] / num_samples,
        "fused_acc": totals["fused_correct"] / num_samples,
        "visual_f1": visual_f1,
        "qwen_f1": qwen_f1,
        "fused_f1": fused_f1,
        # 新增：返回所有的真实标签和融合模型的预测标签
        "labels": all_labels,           
        "preds_fused": all_preds_fused
    }
    return metrics, skipped