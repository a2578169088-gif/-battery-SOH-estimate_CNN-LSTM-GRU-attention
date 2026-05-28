import os
import sys
import argparse
import time
from datetime import datetime
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
import numpy as np

from utils import (
    load_config, set_seed, setup_logger, compute_metrics,
    save_checkpoint, save_model, save_norm_params, save_config,
    get_gpu_memory_usage, reset_gpu_memory_stats, create_output_dirs,
    count_parameters, load_checkpoint
)
from dataset import prepare_data
from model import build_model


class EarlyStopping:
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        restore_best: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.counter = 0
        self.best_loss = float('inf')
        self.best_epoch = 0
        self.best_weights = None
        self.early_stop = False

    def __call__(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            if self.restore_best:
                self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False

    def restore_best_weights(self, model: nn.Module):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    scaler: GradScaler = None
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    total_grad_norm = 0.0
    num_batches = 0

    for batch_data in train_loader:
        if len(batch_data) == 3:
            inputs, labels, _ = batch_data
        else:
            inputs, labels = batch_data

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # 计算梯度范数（unscale后再算，得到真实梯度）
            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.data.norm(2).item() ** 2
            grad_norm = grad_norm ** 0.5
            total_grad_norm += grad_norm
            num_batches += 1

            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()

            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.data.norm(2).item() ** 2
            grad_norm = grad_norm ** 0.5
            total_grad_norm += grad_norm
            num_batches += 1

            optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        all_preds.extend(outputs.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(train_loader.dataset)
    avg_grad_norm = total_grad_norm / num_batches if num_batches > 0 else 0.0
    return avg_loss, np.array(all_labels), np.array(all_preds), avg_grad_norm


def validate_epoch(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: str
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_data in val_loader:
            if len(batch_data) == 3:
                inputs, labels, _ = batch_data
            else:
                inputs, labels = batch_data

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * inputs.size(0)
            all_preds.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(val_loader.dataset)
    return avg_loss, np.array(all_labels), np.array(all_preds)


def train(config: Dict, resume_path: str = None, logger=None):
    training_config = config['training']
    output_config = config['output']

    set_seed(training_config['random_seed'])

    dirs = create_output_dirs(output_config['output_dir'])

    timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    log_file = os.path.join(dirs['output'], f'train_{timestamp}.log')

    if logger is None:
        logger = setup_logger(log_file)
        logger.info(f"日志文件: {log_file}")
        logger.info(f"随机种子: {training_config['random_seed']}")

    device = training_config['device']
    if device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA不可用，使用CPU")
        device = 'cpu'
    logger.info(f"使用设备: {device}")

    start_time = time.time()

    if logger:
        logger.info("加载数据...")

    train_loader, val_loader, test_loader, norm_params, train_info, val_info, test_info = prepare_data(config, logger)

    data_load_time = time.time() - start_time
    if logger:
        logger.info(f"数据集加载耗时: {data_load_time:.1f}s")

    save_norm_params(norm_params, os.path.join(dirs['model'], 'norm_params.json'))

    if logger:
        logger.info("构建模型...")

    model = build_model(config)
    model = model.to(device)

    total_params, trainable_params = count_parameters(model)
    if logger:
        logger.info(f"Model: CNN_BiGRU_Attention")
        logger.info(f"模型参数量: {total_params} (可训练: {trainable_params})")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=training_config['learning_rate'],
                           weight_decay=1e-4)

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=training_config['lr_factor'],
        patience=training_config['lr_patience'],
        min_lr=training_config['lr_min']
    )

    early_stopping = EarlyStopping(
        patience=training_config['early_stop_patience'],
        min_delta=training_config['early_stop_min_delta'],
        restore_best=True
    )

    scaler = GradScaler() if device == 'cuda' else None
    log_interval = training_config.get('log_interval', 1)

    start_epoch = 0
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    if resume_path and os.path.exists(resume_path):
        if logger:
            logger.info(f"从checkpoint恢复: {resume_path}")
        checkpoint_info = load_checkpoint(
            resume_path, model, optimizer, scheduler, device
        )
        start_epoch = checkpoint_info['epoch'] + 1
        best_val_loss = checkpoint_info['best_val_loss']
        train_losses = checkpoint_info['train_losses']
        val_losses = checkpoint_info['val_losses']
        if logger:
            logger.info(f"从Epoch {start_epoch}继续训练")

    epochs = training_config['epochs']
    batch_size = training_config['batch_size']

    if logger:
        logger.info(f"开始训练 (epochs={epochs}, batch_size={batch_size})")

    training_start_time = time.time()

    for epoch in range(start_epoch, epochs):
        epoch_start_time = time.time()

        reset_gpu_memory_stats()

        train_loss, train_labels, train_preds, grad_norm = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )

        val_loss, val_labels, val_preds = validate_epoch(
            model, val_loader, criterion, device
        )

        gpu_memory = get_gpu_memory_usage()

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        train_metrics = compute_metrics(train_labels, train_preds)
        val_metrics = compute_metrics(val_labels, val_preds)

        epoch_time = time.time() - epoch_start_time

        if logger:
            logger.info(f"Epoch {epoch + 1}/{epochs} - train_loss: {train_loss:.6f} - val_loss: {val_loss:.6f} - grad_norm: {grad_norm:.4f} - lr: {current_lr:.6f} - time: {epoch_time:.1f}s")
            logger.info(f"  GPU显存峰值: {gpu_memory:.1f} MB")
            logger.info(f"  训练集 RMSE: {train_metrics['RMSE']:.6f}, MAE: {train_metrics['MAE']:.6f}, R²: {train_metrics['R2']:.6f}")
            logger.info(f"  验证集 RMSE: {val_metrics['RMSE']:.6f}, MAE: {val_metrics['MAE']:.6f}, R²: {val_metrics['R2']:.6f}")

            if (epoch + 1) % log_interval == 0 or epoch == 0:
                num_samples = min(100, len(val_labels))
                indices = np.linspace(0, len(val_labels) - 1, num_samples, dtype=int)
                logger.info(f"  验证集预测对比 (电池编号, 循环次数, 预测值, 真实值):")
                for i, idx in enumerate(indices):
                    info = val_info[idx]
                    true_val = val_labels[idx] if val_labels.ndim == 1 else val_labels[idx][0]
                    pred_val = val_preds[idx] if val_preds.ndim == 1 else val_preds[idx][0]
                    logger.info(f"    {info['cell_id']}, {info['cycle']}, {pred_val:.4f}, {true_val:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_model(model, os.path.join(dirs['model'], 'best_model.pt'))
            if logger:
                logger.info(f"  保存最佳模型 (val_loss: {val_loss:.6f})")

        save_checkpoint(
            model, optimizer, scheduler, epoch, best_val_loss,
            train_losses, val_losses, norm_params,
            os.path.join(dirs['model'], 'checkpoint.pt')
        )

        if early_stopping(val_loss, model, epoch + 1):
            if logger:
                logger.info(f"早停触发: 验证损失连续{training_config['early_stop_patience']}个epoch未下降")
            break

    early_stopping.restore_best_weights(model)

    total_training_time = time.time() - training_start_time

    if logger:
        logger.info("============================================================")
        logger.info("           训练完成报告")
        logger.info("============================================================")
        logger.info(f"总训练时间: {total_training_time:.1f}s")
        logger.info(f"最佳Epoch: {early_stopping.best_epoch}")
        logger.info(f"最佳验证损失: {early_stopping.best_loss:.6f}")

    if logger:
        logger.info("测试集评估...")
    model.eval()
    test_loss, test_labels, test_preds = validate_epoch(model, test_loader, criterion, device)
    test_metrics = compute_metrics(test_labels, test_preds)

    if logger:
        logger.info(f"测试集评估:")
        logger.info(f"  RMSE: {test_metrics['RMSE']:.6f}")
        logger.info(f"  MAE: {test_metrics['MAE']:.6f}")
        logger.info(f"  R²: {test_metrics['R2']:.6f}")

        num_samples = min(100, len(test_labels))
        indices = np.linspace(0, len(test_labels) - 1, num_samples, dtype=int)
        logger.info(f"  测试集预测对比 (电池编号, 循环次数, 预测值, 真实值):")
        for i, idx in enumerate(indices):
            info = test_info[idx]
            true_val = test_labels[idx] if test_labels.ndim == 1 else test_labels[idx][0]
            pred_val = test_preds[idx] if test_preds.ndim == 1 else test_preds[idx][0]
            logger.info(f"    {info['cell_id']}, {info['cycle']}, {pred_val:.4f}, {true_val:.4f}")

    save_model(model, os.path.join(dirs['model'], 'final_model.pt'))

    save_config(config, os.path.join(dirs['model'], 'config.json'))

    if logger:
        logger.info(f"模型保存路径: {dirs['model']}")

    return model, train_losses, val_losses, test_metrics


def main():
    parser = argparse.ArgumentParser(description='电池SOH预测模型训练')
    parser.add_argument('--config', type=str, default='config.json',
                        help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的checkpoint路径')
    args = parser.parse_args()

    config = load_config(args.config)

    train(config, args.resume)


if __name__ == '__main__':
    main()
