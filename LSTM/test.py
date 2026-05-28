import os
import sys
import argparse
import json
from datetime import datetime
from typing import Dict

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from utils import (
    load_config, setup_logger, compute_metrics,
    load_model, load_norm_params, create_output_dirs
)
from dataset import DataLoaderManager
from model import build_model


def test(
    config: Dict,
    model_path: str,
    output_dir: str = None,
    logger=None
):
    training_config = config['training']
    output_config = config['output']
    data_config = config['data']

    device = training_config['device']
    if device == 'cuda' and not torch.cuda.is_available():
        if logger:
            logger.warning("CUDA不可用，使用CPU")
        device = 'cpu'

    if output_dir is None:
        output_dir = output_config['output_dir']

    dirs = create_output_dirs(output_dir)

    timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    log_file = os.path.join(dirs['output'], f'test_{timestamp}.log')

    if logger is None:
        logger = setup_logger(log_file)
        logger.info(f"日志文件: {log_file}")

    if logger:
        logger.info("============================================================")
        logger.info("           测试报告")
        logger.info("============================================================")
        logger.info(f"模型路径: {model_path}")

    manager = DataLoaderManager(config, logger)

    norm_params_path = os.path.join(os.path.dirname(model_path), 'norm_params.json')
    if os.path.exists(norm_params_path):
        norm_params = load_norm_params(norm_params_path)
        if logger:
            logger.info(f"加载归一化参数: {norm_params_path}")
    else:
        if logger:
            logger.info("归一化参数文件不存在，从训练数据计算...")
        _, _, _, _ = manager.load_all_data()
        norm_params = manager.norm_params

    test_data_paths = data_config.get('test_data_paths', None)

    if test_data_paths:
        if logger:
            logger.info("使用独立测试数据源...")
        test_data, test_labels, test_sample_info, test_stats = manager.load_test_data(test_data_paths)

        if len(test_data) == 0:
            if logger:
                logger.error("独立测试数据为空，请检查路径配置")
            return None, None

        test_data = manager.normalize(test_data, norm_params)

        if logger:
            logger.info(f"独立测试集样本数: {len(test_data)}")
    else:
        if logger:
            logger.info("未配置独立测试数据，从训练数据中划分测试集...")
        data, labels, sample_info, source_stats = manager.load_all_data()
        normalized_data = manager.normalize(data, norm_params)

        (_, _, _), (_, _, _), (test_data, test_labels, test_sample_info) = \
            manager.split_data_by_source(normalized_data, labels, sample_info, training_config['random_seed'])

        if logger:
            logger.info(f"测试集样本数: {len(test_data)}")

    if logger:
        logger.info("加载模型...")

    model = build_model(config)
    model = load_model(model, model_path, device)
    model = model.to(device)
    model.eval()

    criterion = nn.MSELoss()

    batch_size = training_config['batch_size']

    if logger:
        logger.info(f"开始测试 (batch_size={batch_size})...")

    all_preds = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():
        for i in range(0, len(test_data), batch_size):
            batch_data = test_data[i:i + batch_size]
            batch_labels = test_labels[i:i + batch_size]

            batch_tensor = torch.tensor(batch_data, dtype=torch.float32).to(device)
            batch_labels_tensor = torch.tensor(batch_labels, dtype=torch.float32).unsqueeze(1).to(device)

            batch_preds = model(batch_tensor)
            batch_loss = criterion(batch_preds, batch_labels_tensor)

            total_loss += batch_loss.item() * len(batch_data)
            all_preds.extend(batch_preds.cpu().numpy())
            all_labels.extend(batch_labels_tensor.cpu().numpy())

    test_loss = total_loss / len(test_data)
    test_labels_np = np.array(all_labels)
    test_preds_np = np.array(all_preds)

    metrics = compute_metrics(test_labels_np, test_preds_np)

    if logger:
        logger.info("============================================================")
        logger.info("           测试结果")
        logger.info("============================================================")
        logger.info(f"测试损失: {test_loss:.6f}")
        logger.info(f"RMSE: {metrics['RMSE']:.6f}")
        logger.info(f"MAE: {metrics['MAE']:.6f}")
        logger.info(f"MAPE: {metrics['MAPE']:.2f}%")
        logger.info(f"R²: {metrics['R2']:.6f}")

        num_samples = min(100, len(test_labels_np))
        indices = np.linspace(0, len(test_labels_np) - 1, num_samples, dtype=int)
        logger.info(f"预测对比 (电池编号, 循环次数, 预测值, 真实值):")
        for i, idx in enumerate(indices):
            info = test_sample_info[idx]
            true_val = test_labels_np[idx] if test_labels_np.ndim == 1 else test_labels_np[idx][0]
            pred_val = test_preds_np[idx] if test_preds_np.ndim == 1 else test_preds_np[idx][0]
            logger.info(f"  {info['cell_id']}, {info['cycle']}, {pred_val:.4f}, {true_val:.4f}")

    results = {
        'test_loss': test_loss,
        'metrics': metrics,
        'predictions': {
            'true': test_labels_np.flatten().tolist(),
            'pred': test_preds_np.flatten().tolist()
        }
    }

    results_path = os.path.join(dirs['results'], 'test_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump({
            'test_loss': test_loss,
            'metrics': metrics
        }, f, indent=4)
    if logger:
        logger.info(f"结果保存至: {results_path}")

    predictions_path = os.path.join(dirs['results'], 'test_predictions.json')
    with open(predictions_path, 'w', encoding='utf-8') as f:
        json.dump(results['predictions'], f, indent=4)
    if logger:
        logger.info(f"预测结果保存至: {predictions_path}")

    if output_config.get('save_figures', True):
        if logger:
            logger.info("生成图表...")

        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        ax1 = axes[0, 0]
        ax1.scatter(test_labels_np, test_preds_np, alpha=0.5, s=10)
        min_val = min(test_labels_np.min(), test_preds_np.min())
        max_val = max(test_labels_np.max(), test_preds_np.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', label='理想预测线', linewidth=2)
        ax1.set_xlabel('真实SOH', fontsize=12)
        ax1.set_ylabel('预测SOH', fontsize=12)
        ax1.set_title(f'预测散点图 (R²={metrics["R2"]:.4f})', fontsize=14)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax2 = axes[0, 1]
        errors = (test_preds_np - test_labels_np).flatten()
        ax2.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        ax2.axvline(x=0, color='r', linestyle='--', label='零误差线', linewidth=2)
        ax2.axvline(x=np.mean(errors), color='g', linestyle='-',
                    label=f'平均误差: {np.mean(errors):.4f}', linewidth=2)
        ax2.set_xlabel('预测误差', fontsize=12)
        ax2.set_ylabel('频数', fontsize=12)
        ax2.set_title('误差分布', fontsize=14)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        ax3 = axes[1, 0]
        sample_indices = np.arange(len(test_labels_np))
        ax3.plot(sample_indices, test_labels_np.flatten(), 'b-', label='真实值', alpha=0.7, linewidth=1)
        ax3.plot(sample_indices, test_preds_np.flatten(), 'r-', label='预测值', alpha=0.7, linewidth=1)
        ax3.set_xlabel('样本索引', fontsize=12)
        ax3.set_ylabel('SOH', fontsize=12)
        ax3.set_title('真实值 vs 预测值', fontsize=14)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)

        ax4 = axes[1, 1]
        abs_errors = np.abs(errors)
        sorted_indices = np.argsort(abs_errors)[::-1]
        top_k = min(50, len(sorted_indices))
        ax4.barh(range(top_k), abs_errors[sorted_indices[:top_k]], color='coral', edgecolor='black')
        ax4.set_xlabel('绝对误差', fontsize=12)
        ax4.set_ylabel('样本排名', fontsize=12)
        ax4.set_title(f'误差最大的{top_k}个样本', fontsize=14)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        fig_path = os.path.join(dirs['figures'], 'test_results.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        if logger:
            logger.info(f"图表保存至: {fig_path}")

        fig2, ax = plt.subplots(figsize=(12, 5))
        sorted_indices = np.argsort(test_labels_np.flatten())
        ax.plot(range(len(sorted_indices)), test_labels_np.flatten()[sorted_indices], 'b-',
                label='真实值', alpha=0.7, linewidth=1)
        ax.plot(range(len(sorted_indices)), test_preds_np.flatten()[sorted_indices], 'r-',
                label='预测值', alpha=0.7, linewidth=1)
        ax.fill_between(range(len(sorted_indices)),
                        test_labels_np.flatten()[sorted_indices],
                        test_preds_np.flatten()[sorted_indices],
                        alpha=0.3, color='gray', label='误差区域')
        ax.set_xlabel('样本索引（按真实值排序）', fontsize=12)
        ax.set_ylabel('SOH', fontsize=12)
        ax.set_title('预测结果对比（按真实值排序）', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        fig2_path = os.path.join(dirs['figures'], 'test_comparison.png')
        plt.savefig(fig2_path, dpi=150, bbox_inches='tight')
        plt.close()
        if logger:
            logger.info(f"对比图保存至: {fig2_path}")

    return metrics, results


def main():
    parser = argparse.ArgumentParser(description='电池SOH预测模型测试')
    parser.add_argument('--config', type=str, default='config.json',
                        help='配置文件路径')
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型权重路径')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录')
    args = parser.parse_args()

    config = load_config(args.config)

    test(config, args.model_path, args.output_dir)


if __name__ == '__main__':
    main()
