import argparse
import csv
import logging
import os
import random
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from timm.models.vision_transformer import vit_base_patch16_224
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

from COPEClassifier import COPEMultiModalClassifier
from COPEDataset import COPEDataset
from train_engine import train_one_epoch, validate

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class FocalLoss(nn.Module):
    """
    针对小样本严重不平衡数据集的神器：Focal Loss
    """
    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.0):
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        # 计算基础的交叉熵 (包含 class_weight 和 label_smoothing)
        ce_loss = F.cross_entropy(
            inputs, targets, 
            weight=self.weight, 
            label_smoothing=self.label_smoothing, 
            reduction='none'
        )
        # pt 是模型对正确类别的预测概率
        pt = torch.exp(-ce_loss)
        # 核心：预测越准，(1-pt)**gamma 越小，Loss 越趋近于 0；重点打击错误样本
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

def parse_local_dataset(data_dir):
    """解析本地文件夹结构，返回 image_paths 和 labels"""
    image_paths = []
    labels = []
    class_map = {"nonpain": 0, "pain": 1}
    
    for cls_name, cls_idx in class_map.items():
        cls_dir = os.path.join(data_dir, cls_name)
        if not os.path.exists(cls_dir):
            logger.warning(f"目录不存在: {cls_dir}")
            continue
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                image_paths.append(os.path.join(cls_dir, fname))
                labels.append(cls_idx)
                
    if not image_paths:
        raise ValueError(f"在 {data_dir} 下未找到任何图像文件，请检查目录结构！")
    return image_paths, labels


class TrainingRecorder:
    def __init__(self, save_dir, experiment_name=None):
        self.experiment_name = experiment_name or f"train_exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.save_dir = os.path.join(save_dir, self.experiment_name)
        os.makedirs(self.save_dir, exist_ok=True)
        self.csv_path = os.path.join(self.save_dir, "training_results.csv")
        self.best_model_path = os.path.join(self.save_dir, "best_model.pth")
        self.final_model_path = os.path.join(self.save_dir, "final_model.pth")
        self.best_val_f1 = -1.0
        self.best_epoch = -1

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_loss", "train_ctr_loss", "train_supcon_loss",
                "train_visual_acc", "train_qwen_acc", "train_fused_acc",
                "val_loss", "val_ctr_loss", "val_supcon_loss",
                "val_visual_acc", "val_qwen_acc", "val_fused_acc",
                "val_visual_f1", "val_qwen_f1", "val_fused_f1", 
                "vit_lr", "tokenizer_lr", "bridge_lr", "head_lr",
                "train_skipped", "val_skipped"
            ])

    def record_epoch(self, epoch, train_metrics, val_metrics, lrs, train_skipped, val_skipped):
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                train_metrics.get("loss", 0.0), train_metrics.get("loss_ctr", 0.0), train_metrics.get("loss_supcon", 0.0),
                train_metrics.get("visual_acc", 0.0), train_metrics.get("qwen_acc", 0.0), train_metrics.get("fused_acc", 0.0),
                val_metrics.get("loss", 0.0), val_metrics.get("loss_ctr", 0.0), val_metrics.get("loss_supcon", 0.0),
                val_metrics.get("visual_acc", 0.0), val_metrics.get("qwen_acc", 0.0), val_metrics.get("fused_acc", 0.0),
                val_metrics.get("visual_f1", 0.0), val_metrics.get("qwen_f1", 0.0), val_metrics.get("fused_f1", 0.0),
                lrs[0] if len(lrs) > 0 else None, lrs[1] if len(lrs) > 1 else None, lrs[2] if len(lrs) > 2 else None, lrs[3] if len(lrs) > 3 else None,
                train_skipped, val_skipped,
            ])

        # 保存最佳模型的基准为 F1 分数
        if val_metrics.get("fused_f1", 0.0) > self.best_val_f1:
            self.best_val_f1 = val_metrics["fused_f1"]
            self.best_epoch = epoch + 1
            return True
        return False

    def record_test(self, test_metrics, test_skipped):
        """新增：专门用于记录最终测试集结果的方法"""
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # 严格对齐 CSV 的 22 个列
            writer.writerow([
                "Test_Final",  # epoch 列写为 Test_Final
                # Train 相关的 6 个占位空列
                "", "", "", "", "", "", 
                # Test 的各项指标放在 Val 对应的列里
                test_metrics.get("loss", 0.0), test_metrics.get("loss_ctr", 0.0), test_metrics.get("loss_supcon", 0.0),
                test_metrics.get("visual_acc", 0.0), test_metrics.get("qwen_acc", 0.0), test_metrics.get("fused_acc", 0.0),
                test_metrics.get("visual_f1", 0.0), test_metrics.get("qwen_f1", 0.0), test_metrics.get("fused_f1", 0.0),
                # LR 相关的 4 个占位空列
                "", "", "", "", 
                # Skipped 相关的 2 个列 (训练skipped为空，测试skipped填入)
                "", test_skipped
            ])

    def save_model(self, model, optimizer, scheduler, epoch, path):
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "best_val_f1": self.best_val_f1,
        }, path)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def build_optimizer(model, args):
    vit_params, tokenizer_params, bridge_params, head_params = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "base_vit" in name:
            vit_params.append(p)
        elif "vision_tokenizer" in name:
            tokenizer_params.append(p)
        elif "qwen_bridge" in name:
            bridge_params.append(p)
        else:
            head_params.append(p)

    param_groups = []
    if vit_params: param_groups.append({"params": vit_params, "lr": args.vit_lr, "weight_decay": args.weight_decay, "name": "vit"})
    if tokenizer_params: param_groups.append({"params": tokenizer_params, "lr": args.tokenizer_lr, "weight_decay": args.weight_decay, "name": "tokenizer"})
    if bridge_params: param_groups.append({"params": bridge_params, "lr": args.bridge_lr, "weight_decay": args.weight_decay, "name": "bridge"})
    if head_params: param_groups.append({"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay, "name": "heads"})
    return AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


def get_class_weights(labels, num_classes=2):
    counts = np.bincount(labels, minlength=num_classes)
    # 采用平滑策略，而不是极端的倒数，防止少数类权重过大直接导致训练崩溃
    weights = sum(counts) / (num_classes * (counts + 1e-6))
    return torch.FloatTensor(weights)

def plot_and_save_cm(y_true, y_pred, class_names, save_path, title="Confusion Matrix"):
    """
    绘制并保存混淆矩阵图
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and args.use_bf16
    set_seed(args.seed)
    recorder = TrainingRecorder(args.save_dir, args.experiment_name)

    logger.info(f"解析本地 COPE 数据集: {args.data_dir} ...")
    all_image_paths, all_labels = parse_local_dataset(args.data_dir)
    logger.info(f"共找到 {len(all_image_paths)} 张图像。")

    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        all_image_paths, all_labels, test_size=0.1, random_state=args.seed, stratify=all_labels
    )
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths, train_val_labels, test_size=0.1 / 0.9, random_state=args.seed, stratify=train_val_labels
    )

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        # transforms.RandAugment(num_ops=2, magnitude=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        # transforms.RandomErasing(p=0.05, scale=(0.02, 0.10), ratio=(0.3, 3.3), value="random"),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = COPEDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = COPEDataset(val_paths, val_labels, transform=eval_transform)
    test_dataset = COPEDataset(test_paths, test_labels, transform=eval_transform)

    class_weights = get_class_weights(train_labels, num_classes=2).to(device)

    common_loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=False, **common_loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **common_loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, drop_last=False, **common_loader_kwargs)

    logger.info("加载 ViT...")
    base_vit = vit_base_patch16_224(pretrained=False)
    mae_ckpt = torch.load(args.mae_ckpt_path, map_location="cpu")
    mae_weights = mae_ckpt["model"] if "model" in mae_ckpt else mae_ckpt
    base_vit.load_state_dict(mae_weights, strict=False)

    logger.info("加载 Qwen...")
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model_path, trust_remote_code=True, use_fast=False)
    qwen_model = AutoModel.from_pretrained(args.qwen_model_path, trust_remote_code=True, torch_dtype=torch.float32)

    model = COPEMultiModalClassifier(
        base_vit=base_vit,
        qwen_model=qwen_model,
        tokenizer=tokenizer,
        class_labels=train_dataset.label_names,
        hidden_size=args.hidden_size,
        max_visual_tokens=args.max_visual_tokens,
        max_text_tokens=args.max_text_tokens,
        use_cls=False,
        vit_unfreeze_blocks=args.vit_unfreeze_blocks,
        force_tokenizer_fp32=args.force_tokenizer_fp32,
        prompt_text=args.prompt_text,
        detach_visual_to_qwen=args.detach_visual_to_qwen,
        ctr_dim=args.ctr_dim,
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"共加载 {total_params:,} 参数 | 可训练参数: {trainable_params:,}")

    optimizer = build_optimizer(model, args)
    steps_per_epoch = max(1, len(train_loader) // args.grad_accum_steps)
    warmup_steps = max(1, int(steps_per_epoch * args.warmup_epochs))
    cosine_steps = max(1, steps_per_epoch * args.epochs - warmup_steps)

    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=args.warmup_start_factor, end_factor=1.0, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=args.min_lr),
        ],
        milestones=[warmup_steps],
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    # criterion = FocalLoss(weight=class_weights, gamma=2.0, label_smoothing=args.label_smoothing)

    logger.info("开始 COPE 数据集训练...")
    for epoch in range(args.epochs):
        # 核心修改：移除 EMA，直接使用原始 model 验证
        train_metrics, train_skipped = train_one_epoch(
            model=model, ema_model=None, train_loader=train_loader, criterion=criterion, optimizer=optimizer, device=device, epoch=epoch, scheduler=scheduler, scaler=None, gradient_accumulation_steps=args.grad_accum_steps, max_grad_norm=args.max_grad_norm, use_amp=use_bf16, log_interval=50, contrastive_weight=args.contrastive_weight, contrastive_temp=args.contrastive_temp, contrastive_start_epoch=args.contrastive_start_epoch, supcon_weight=args.supcon_weight, supcon_temp=args.supcon_temp, supcon_start_epoch=args.supcon_start_epoch,
        )

        val_metrics, val_skipped = validate(
            model, val_loader, criterion, device, use_amp=use_bf16, contrastive_weight=args.contrastive_weight, contrastive_temp=args.contrastive_temp, contrastive_start_epoch=args.contrastive_start_epoch, supcon_weight=args.supcon_weight, supcon_temp=args.supcon_temp, supcon_start_epoch=args.supcon_start_epoch, epoch=epoch,
        )

        lrs = [group["lr"] for group in optimizer.param_groups]
        is_best = recorder.record_epoch(epoch, train_metrics, val_metrics, lrs, train_skipped, val_skipped)

        # 核心修改：大幅扩充终端打印信息，包含 v_acc, q_acc 以及 F1 分数，不再显示 EMA 标签
        logger.info(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"Train: loss={train_metrics['loss']:.4f}, f_acc={train_metrics['fused_acc']:.4f}, v_acc={train_metrics.get('visual_acc',0):.4f}, q_acc={train_metrics.get('qwen_acc',0):.4f} | "
            f"Val: loss={val_metrics['loss']:.4f}, f_acc={val_metrics['fused_acc']:.4f}, v_acc={val_metrics.get('visual_acc',0):.4f}, q_acc={val_metrics.get('qwen_acc',0):.4f} | "
            f"F1(F={val_metrics.get('fused_f1', 0.0):.4f}, V={val_metrics.get('visual_f1', 0.0):.4f}, Q={val_metrics.get('qwen_f1', 0.0):.4f}) | "
            f"LR={lrs[0]:.2e}"
        )

        if is_best:
            recorder.save_model(model, optimizer, scheduler, epoch, recorder.best_model_path)
            logger.info(f"[Best] Epoch {epoch+1}: new best Fused F1 = {val_metrics['fused_f1']:.4f} (Acc: {val_metrics.get('fused_acc', 0.0):.4f})")

            # ---> 新增：保存最佳验证集混淆矩阵 <---
            plot_and_save_cm(
                y_true=val_metrics["labels"],
                y_pred=val_metrics["preds_fused"],
                class_names=val_dataset.label_names,
                save_path=os.path.join(recorder.save_dir, "best_val_cm.png"),
                title=f"Best Validation CM (Epoch {epoch+1})"
            )

    # 测试也直接使用最好轮次的 model
    model.load_state_dict(torch.load(recorder.best_model_path, map_location=device)["model_state_dict"])
    test_metrics, test_skipped = validate(
        model, test_loader, criterion, device, use_amp=use_bf16, contrastive_weight=args.contrastive_weight, contrastive_temp=args.contrastive_temp, contrastive_start_epoch=args.contrastive_start_epoch, supcon_weight=args.supcon_weight, supcon_temp=args.supcon_temp, supcon_start_epoch=args.supcon_start_epoch, epoch=args.epochs - 1,
    )

    # 【将测试集结果写入 CSV】
    recorder.record_test(test_metrics, test_skipped)
    # 保存模型
    recorder.save_model(model, optimizer, scheduler, args.epochs - 1, recorder.final_model_path)
    # ---> 新增：保存测试集混淆矩阵 <---
    plot_and_save_cm(
        y_true=test_metrics["labels"],
        y_pred=test_metrics["preds_fused"],
        class_names=test_dataset.label_names,
        save_path=os.path.join(recorder.save_dir, "test_cm.png"),
        title="Test Set Confusion Matrix"
    )
    logger.info(
        f"训练完成 | "
        f"Best Val Fused F1={recorder.best_val_f1:.4f} @ epoch {recorder.best_epoch} | "
        f"Test: loss={test_metrics['loss']:.4f}, "
        f"f_acc={test_metrics['fused_acc']:.4f}, "
        f"fused_f1={test_metrics.get('fused_f1', 0.0):.4f}, "
        f"visual_f1={test_metrics.get('visual_f1', 0.0):.4f}, "
        f"qwen_f1={test_metrics.get('qwen_f1', 0.0):.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument("--data_dir", type=str, default="/root/autodl-tmp/LLM/COPE") 
    parser.add_argument("--save_dir", type=str, default="/root/autodl-tmp/LLM/constrasive_cope/checkpoints")
    parser.add_argument("--experiment_name", type=str, default="cope_qwen_run")
    parser.add_argument("--mae_ckpt_path", type=str, default="/root/autodl-tmp/LLM/mae_finetuned_vit_base.pth")
    parser.add_argument("--qwen_model_path", type=str, default="/root/autodl-tmp/models/Qwen3.5-0.8B-Base")
    
    parser.add_argument("--prompt_text", type=str, default="Examine the face. Classify the state into: nonpain or pain.")
    
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--max_visual_tokens", type=int, default=24)
    parser.add_argument("--max_text_tokens", type=int, default=48)
    parser.add_argument("--vit_unfreeze_blocks", type=int, default=0)
    parser.add_argument("--grad_accum_steps", type=int, default=1)

    parser.add_argument("--vit_lr", type=float, default=5e-6)
    parser.add_argument("--tokenizer_lr", type=float, default=3e-5)
    parser.add_argument("--bridge_lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=3e-5)

    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--max_grad_norm", type=float, default=2.0)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=float, default=3)
    parser.add_argument("--warmup_start_factor", type=float, default=0.01)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--ctr_dim", type=int, default=128)
    parser.add_argument("--contrastive_weight", type=float, default=0)
    parser.add_argument("--contrastive_temp", type=float, default=0.07)
    parser.add_argument("--contrastive_start_epoch", type=int, default=5)
    parser.add_argument("--supcon_weight", type=float, default=0)
    parser.add_argument("--supcon_temp", type=float, default=0.1)
    parser.add_argument("--supcon_start_epoch", type=int, default=5)
    parser.add_argument("--use_bf16", action="store_true", default=True)
    parser.add_argument("--force_tokenizer_fp32", action="store_true", default=True)
    parser.add_argument("--detach_visual_to_qwen", action="store_true")
    args = parser.parse_args()
    main(args)