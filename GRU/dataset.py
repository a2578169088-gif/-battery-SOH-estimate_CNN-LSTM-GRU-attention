import os
import json
import random
from typing import Dict, List, Tuple, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class SOHDataset(Dataset):
    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        sample_info: Optional[List[Dict]] = None
    ):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
        self.sample_info = sample_info

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.sample_info:
            return self.data[idx], self.labels[idx], self.sample_info[idx]
        return self.data[idx], self.labels[idx]


class DataLoaderManager:
    def __init__(self, config: Dict, logger=None):
        self.config = config
        self.data_config = config['data']
        self.logger = logger

        self.seq_len = self.data_config['seq_len']
        self.feature_dim = self.data_config['feature_dim']
        self.train_ratio = self.data_config['train_ratio']
        self.val_ratio = self.data_config['val_ratio']
        self.test_ratio = self.data_config['test_ratio']
        self.data_paths = self.data_config['data_paths']
        self.column_mapping = self.data_config['column_mapping']

        self.norm_params = None

    def _parse_json_column(self, json_str: str) -> np.ndarray:
        try:
            data = json.loads(json_str)
            return np.array(data, dtype=np.float32)
        except (json.JSONDecodeError, TypeError):
            return None

    def _load_single_file(self, file_path: str, source_name: str) -> Tuple[List, List, List, str]:
        samples = []
        labels = []
        sample_info = []
        status = "success"

        cell_id = Path(file_path).stem

        try:
            xlsx = pd.ExcelFile(file_path, engine='openpyxl')
        except Exception as e:
            status = f"corrupted: {e}"
            return samples, labels, sample_info, status

        feature_cols = ['电压/V', '电流/A', '温度/°C', 'Q/Ah', 'IC/(Ah/V)']
        label_col = 'SOH'
        cycle_col = '循环次数'

        for sheet_name in xlsx.sheet_names:
            try:
                df = pd.read_excel(xlsx, sheet_name=sheet_name)
            except Exception as e:
                continue

            if len(df) == 0:
                continue

            missing_cols = [col for col in feature_cols + [label_col] if col not in df.columns]
            if missing_cols:
                continue

            has_cycle_col = cycle_col in df.columns

            for idx, row in df.iterrows():
                features = []
                valid = True

                for col in feature_cols:
                    val = row[col]
                    if isinstance(val, str):
                        arr = self._parse_json_column(val)
                    else:
                        arr = np.array([val] * self.seq_len, dtype=np.float32)

                    if arr is None or len(arr) != self.seq_len:
                        valid = False
                        break
                    features.append(arr)

                if not valid:
                    continue

                sample = np.stack(features, axis=1)
                label = row[label_col]

                if pd.isna(label):
                    continue

                cycle_num = int(row[cycle_col]) if has_cycle_col and not pd.isna(row[cycle_col]) else idx + 1

                samples.append(sample)
                labels.append(float(label))
                sample_info.append({
                    'cell_id': cell_id,
                    'cycle': cycle_num,
                    'source': source_name
                })

        if len(samples) == 0:
            status = "empty"

        return samples, labels, sample_info, status

    def load_all_data(self) -> Tuple[np.ndarray, np.ndarray, List[Dict], Dict]:
        all_samples = []
        all_labels = []
        all_sample_info = []

        source_stats = {}
        total_files = 0
        corrupted_files = []

        if self.logger:
            self.logger.info("============================================================")
            self.logger.info("           数据加载报告")
            self.logger.info("============================================================")

        for source_name, source_path in self.data_paths.items():
            if not os.path.exists(source_path):
                if self.logger:
                    self.logger.warning(f"路径不存在: {source_path}")
                continue

            source_stats[source_name] = {
                'path': source_path,
                'file_count': 0,
                'success_count': 0,
                'empty_count': 0,
                'corrupted': [],
                'sample_count': 0
            }

            xlsx_files = list(Path(source_path).glob('*.xlsx'))
            source_stats[source_name]['file_count'] = len(xlsx_files)
            total_files += len(xlsx_files)

            if self.logger:
                self.logger.info(f"数据源: {source_name}")
                self.logger.info(f"  路径: {source_path}")
                self.logger.info(f"  扫描文件数: {len(xlsx_files)}")

            for xlsx_file in xlsx_files:
                samples, labels, sample_info, status = self._load_single_file(
                    str(xlsx_file), source_name
                )

                if len(samples) > 0:
                    all_samples.extend(samples)
                    all_labels.extend(labels)
                    all_sample_info.extend(sample_info)
                    source_stats[source_name]['success_count'] += 1
                    source_stats[source_name]['sample_count'] += len(samples)
                elif status == "empty" or status == "no_valid_samples":
                    source_stats[source_name]['empty_count'] += 1
                else:
                    source_stats[source_name]['corrupted'].append(xlsx_file.name)
                    corrupted_files.append((source_name, xlsx_file.name))

            if self.logger:
                self.logger.info(f"  成功加载: {source_stats[source_name]['success_count']}")
                self.logger.info(f"  空文件(不满足{self.seq_len}s): {source_stats[source_name]['empty_count']}")
                if source_stats[source_name]['corrupted']:
                    self.logger.info(f"  损坏文件: {len(source_stats[source_name]['corrupted'])}")
                    for cf in source_stats[source_name]['corrupted'][:3]:
                        self.logger.info(f"    ├── {cf}")
                self.logger.info(f"  样本数: {source_stats[source_name]['sample_count']}")
                self.logger.info("------------------------------------------------------------")

        if self.logger:
            self.logger.info(f"扫描文件总数: {total_files}")
            self.logger.info(f"加载样本总数: {len(all_samples)}")

        data = np.array(all_samples)
        labels = np.array(all_labels)

        return data, labels, all_sample_info, source_stats

    def load_test_data(self, test_paths: Dict[str, str]) -> Tuple[np.ndarray, np.ndarray, List[Dict], Dict]:
        all_samples = []
        all_labels = []
        all_sample_info = []

        source_stats = {}
        total_files = 0

        if self.logger:
            self.logger.info("============================================================")
            self.logger.info("           独立测试数据加载报告")
            self.logger.info("============================================================")

        for source_name, source_path in test_paths.items():
            if not os.path.exists(source_path):
                if self.logger:
                    self.logger.warning(f"测试数据路径不存在: {source_path}")
                continue

            source_stats[source_name] = {
                'path': source_path,
                'file_count': 0,
                'success_count': 0,
                'empty_count': 0,
                'corrupted': [],
                'sample_count': 0
            }

            xlsx_files = list(Path(source_path).glob('*.xlsx'))
            source_stats[source_name]['file_count'] = len(xlsx_files)
            total_files += len(xlsx_files)

            if self.logger:
                self.logger.info(f"测试数据源: {source_name}")
                self.logger.info(f"  路径: {source_path}")
                self.logger.info(f"  扫描文件数: {len(xlsx_files)}")

            for xlsx_file in xlsx_files:
                samples, labels, sample_info, status = self._load_single_file(
                    str(xlsx_file), source_name
                )

                if len(samples) > 0:
                    all_samples.extend(samples)
                    all_labels.extend(labels)
                    all_sample_info.extend(sample_info)
                    source_stats[source_name]['success_count'] += 1
                    source_stats[source_name]['sample_count'] += len(samples)
                elif status == "empty" or status == "no_valid_samples":
                    source_stats[source_name]['empty_count'] += 1
                else:
                    source_stats[source_name]['corrupted'].append(xlsx_file.name)

            if self.logger:
                self.logger.info(f"  成功加载: {source_stats[source_name]['success_count']}")
                self.logger.info(f"  空文件(不满足{self.seq_len}s): {source_stats[source_name]['empty_count']}")
                if source_stats[source_name]['corrupted']:
                    self.logger.info(f"  损坏文件: {len(source_stats[source_name]['corrupted'])}")
                self.logger.info(f"  样本数: {source_stats[source_name]['sample_count']}")
                self.logger.info("------------------------------------------------------------")

        if self.logger:
            self.logger.info(f"测试数据扫描文件总数: {total_files}")
            self.logger.info(f"测试数据加载样本总数: {len(all_samples)}")

        if len(all_samples) == 0:
            return np.array([]), np.array([]), [], source_stats

        data = np.array(all_samples)
        labels = np.array(all_labels)

        return data, labels, all_sample_info, source_stats

    def compute_norm_params(self, data: np.ndarray) -> Dict:
        mean = np.mean(data, axis=(0, 1))
        std = np.std(data, axis=(0, 1))
        std = np.where(std == 0, 1, std)

        self.norm_params = {
            'mean': mean.tolist(),
            'std': std.tolist()
        }

        if self.logger:
            self.logger.info(f"归一化参数计算...")
            self.logger.info(f"  均值: {[f'{x:.4f}' for x in mean]}")
            self.logger.info(f"  标准差: {[f'{x:.4f}' for x in std]}")

        return self.norm_params

    def normalize(self, data: np.ndarray, norm_params: Optional[Dict] = None) -> np.ndarray:
        if norm_params is None:
            norm_params = self.norm_params

        mean = np.array(norm_params['mean'])
        std = np.array(norm_params['std'])

        return (data - mean) / std

    def split_data_by_source(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        sample_info: List[Dict],
        seed: int = 42
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, List[Dict]], Tuple[np.ndarray, np.ndarray, List[Dict]], Tuple[np.ndarray, np.ndarray, List[Dict]]]:
        random.seed(seed)

        # 按 (source, cell_id) 分组，每个电池的所有循环作为一个整体
        cell_groups: Dict[str, List[int]] = {}
        for i, info in enumerate(sample_info):
            key = f"{info['source']}|{info['cell_id']}"
            if key not in cell_groups:
                cell_groups[key] = []
            cell_groups[key].append(i)

        # 按 source 汇总 cell key
        unique_sources = list(set(info['source'] for info in sample_info))
        source_cells: Dict[str, List[str]] = {s: [] for s in unique_sources}
        for cell_key in cell_groups:
            source = cell_key.split('|')[0]
            source_cells[source].append(cell_key)

        train_data, train_labels, train_info = [], [], []
        val_data, val_labels, val_info = [], [], []
        test_data, test_labels, test_info = [], [], []

        for source in unique_sources:
            cells = source_cells[source]
            random.shuffle(cells)

            n_cells = len(cells)
            n_train = max(1, int(n_cells * self.train_ratio))
            n_val = max(1, int(n_cells * self.val_ratio))

            train_cells = cells[:n_train]
            val_cells = cells[n_train:n_train + n_val]
            test_cells = cells[n_train + n_val:]

            for cell_key in train_cells:
                for idx in cell_groups[cell_key]:
                    train_data.append(data[idx])
                    train_labels.append(labels[idx])
                    train_info.append(sample_info[idx])

            for cell_key in val_cells:
                for idx in cell_groups[cell_key]:
                    val_data.append(data[idx])
                    val_labels.append(labels[idx])
                    val_info.append(sample_info[idx])

            for cell_key in test_cells:
                for idx in cell_groups[cell_key]:
                    test_data.append(data[idx])
                    test_labels.append(labels[idx])
                    test_info.append(sample_info[idx])

        train_data = np.array(train_data)
        train_labels = np.array(train_labels)
        val_data = np.array(val_data)
        val_labels = np.array(val_labels)
        test_data = np.array(test_data)
        test_labels = np.array(test_labels)

        if self.logger:
            train_cell_ids = set(info['cell_id'] for info in train_info)
            val_cell_ids = set(info['cell_id'] for info in val_info)
            test_cell_ids = set(info['cell_id'] for info in test_info)
            self.logger.info(f"数据集划分（按电池级别）:")
            self.logger.info(f"  训练集: {len(train_data)} 个样本, {len(train_cell_ids)} 个电池")
            self.logger.info(f"  验证集: {len(val_data)} 个样本, {len(val_cell_ids)} 个电池")
            self.logger.info(f"  测试集: {len(test_data)} 个样本, {len(test_cell_ids)} 个电池")

        return (
            (train_data, train_labels, train_info),
            (val_data, val_labels, val_info),
            (test_data, test_labels, test_info)
        )

    def get_dataloaders(
        self,
        train_data: np.ndarray,
        train_labels: np.ndarray,
        val_data: np.ndarray,
        val_labels: np.ndarray,
        test_data: np.ndarray,
        test_labels: np.ndarray,
        batch_size: int,
        num_workers: int = 0
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        train_dataset = SOHDataset(train_data, train_labels)
        val_dataset = SOHDataset(val_data, val_labels)
        test_dataset = SOHDataset(test_data, test_labels)

        pin_memory = torch.cuda.is_available()

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

        return train_loader, val_loader, test_loader


def prepare_data(config: Dict, logger=None) -> Tuple[DataLoader, DataLoader, DataLoader, Dict, List[Dict], List[Dict], List[Dict]]:
    manager = DataLoaderManager(config, logger)

    data, labels, sample_info, source_stats = manager.load_all_data()

    norm_params = manager.compute_norm_params(data)

    normalized_data = manager.normalize(data, norm_params)

    (train_data, train_labels, train_info), (val_data, val_labels, val_info), (test_data, test_labels, test_info) = \
        manager.split_data_by_source(normalized_data, labels, sample_info, config['training']['random_seed'])

    batch_size = config['training']['batch_size']
    train_loader, val_loader, test_loader = manager.get_dataloaders(
        train_data, train_labels,
        val_data, val_labels,
        test_data, test_labels,
        batch_size
    )

    return train_loader, val_loader, test_loader, norm_params, train_info, val_info, test_info
