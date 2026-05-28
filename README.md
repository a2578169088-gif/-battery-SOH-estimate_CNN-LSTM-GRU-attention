# 🔋 电池SOH预测 - 基于深度学习的跨电化学体系电池寿命预测

基于 **CNN + LSTM/GRU + Attention** 机制的电池健康状态（SOH）预测项目，支持多种模型架构对比实验。

## 📊 项目概述

| 项目 | 内容 |
|------|------|
| **预测目标** | SOH（State of Health，健康状态） |
| **开发框架** | PyTorch |
| **输入特征** | 电压、电流、温度、累积容量、增量容量（5维） |
| **输入维度** | (256, 5) 或 (800, 5) |
| **数据来源** | MIT、力神电池、马里兰大学、清华大学、上海交通大学等 |

## 🏗️ 模型架构

```
输入: (batch, seq_len, 5)
       ↓
    CNN层 (特征提取)
       ↓
    BatchNorm + ReLU
       ↓
    LSTM/GRU层 (时序建模)
       ↓
    Dropout
       ↓
    Self-Attention (注意力机制)
       ↓
    全连接层 (回归预测)
       ↓
输出: SOH预测值
```

## 📁 项目结构

```
CNN+LSTM+ATTENTION/
├── Bi-GRU/              # Bi-GRU 模型实现
│   ├── config.json      # 配置文件
│   ├── model.py         # 模型定义
│   ├── train.py         # 训练脚本
│   ├── test.py          # 测试脚本
│   ├── dataset.py       # 数据加载
│   ├── utils.py         # 工具函数
│   └── requirements.txt # 依赖列表
├── Bi-LSTM/             # Bi-LSTM 模型实现
├── GRU/                 # GRU 模型实现
├── LSTM/                # LSTM 模型实现
├── reports/             # 实验报告
│   ├── 四模型对比报告.docx
│   ├── 四模型对比报告.html
│   └── 四模型对比报告.pptx
├── generate_report.py   # 报告生成工具
├── 项目基础文档.md      # 详细技术文档
└── README.md            # 本文件
```

## 🔄 四种模型对比

| 特性 | LSTM | Bi-LSTM | GRU | Bi-GRU |
|------|------|---------|-----|--------|
| 循环单元 | LSTM | Bi-LSTM | GRU | Bi-GRU |
| 方向 | 单向 | 双向 | 单向 | 双向 |
| 输出维度 | 64 | 128 | 64 | 128 |
| 参数量 | ~37K | ~74K | ~37K | ~74K |
| 注意力机制 | Self-Attention | Self-Attention | Self-Attention | Self-Attention |

## 🚀 快速开始

### 1. 环境配置

```bash
# 进入模型目录（以Bi-GRU为例）
cd Bi-GRU

# 创建虚拟环境
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 安装依赖（使用国内镜像）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 安装PyTorch (CUDA版本)
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. 训练模型

```bash
python train.py --config config.json
```

### 3. 测试模型

```bash
python test.py --config config.json --model_path ./output/model/best_model.pt
```

### 4. 从断点恢复训练

```bash
python train.py --config config.json --resume ./output/model/checkpoint.pt
```

## 📦 依赖项

```
torch>=2.0.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
openpyxl>=3.0.0
```

## 📈 数据说明

### 数据来源
- **MIT**: 124个电芯
- **力神电池**: 88个电芯
- **马里兰大学**: 12个电芯（CS/CX）
- **清华大学**: 38个电芯
- **上海交通大学**: 4个电芯

### 输入特征
| 特征 | 说明 |
|------|------|
| 电压_V | 电池电压 (V) |
| 电流_A | 电池电流 (A) |
| 温度_C | 温度 (°C) |
| 累积容量_Ah | 累积容量 (Ah) |
| 增量容量_IC | 微分容量 (Ah/V) |

### 数据预处理
- 1s间隔重采样，线性插值
- 总体归一化（使用全部训练数据计算均值和标准差）
- 按电池级别划分数据集（70%训练 / 15%验证 / 15%测试）

## 📊 评估指标

- **RMSE** (Root Mean Square Error): 均方根误差
- **MAE** (Mean Absolute Error): 平均绝对误差
- **R²** (R-squared): 决定系数

## 🔧 可调整参数

详见 [项目基础文档.md](项目基础文档.md)

### 主要参数
- `seq_len`: 输入序列长度（256或800）
- `cnn_layers`: CNN层数（1-3层）
- `lstm_hidden`: LSTM/GRU隐藏层维度（32/64/128）
- `dropout`: Dropout比例（0.1-0.5）
- `batch_size`: 批大小（16/32/64/128）
- `learning_rate`: 学习率（1e-4 ~ 1e-2）
- `epochs`: 最大训练轮数

## 📝 输出文件

训练完成后会生成以下文件：

```
output/
├── model/
│   ├── best_model.pt      # 最佳模型权重
│   ├── final_model.pt     # 最终模型权重
│   ├── checkpoint.pt      # 断点续训文件
│   └── norm_params.json   # 归一化参数
├── figures/
│   ├── test_results.png   # 测试结果图
│   └── test_comparison.png # 预测对比图
└── results/
    └── test_results.json  # 评估指标
```

## 🛠️ 技术栈

- **深度学习框架**: PyTorch
- **数据处理**: NumPy, Pandas, OpenPyXL
- **可视化**: Matplotlib
- **注意力机制**: Self-Attention (Q/K/V)
- **优化器**: Adam + ReduceLROnPlateau
- **正则化**: Dropout, Early Stopping

## 📚 相关文献

1. A self-attention-based CNN-Bi-LSTM model for accurate state-of-charge estimation
2. Multi-layer CNN-LSTM network with self-attention mechanism for robust estimation of nonlinear uncertain systems
3. Short-Term Stock Correlation Forecasting Based on CNN-BiLSTM Enhanced by Attention Mechanism

## 👨‍💻 使用示例

查看各模型目录下的 `使用方法.md` 获取详细使用说明：

- [Bi-GRU 使用方法](Bi-GRU/使用方法.md)
- [Bi-LSTM 使用方法](Bi-LSTM/使用方法.md)
- [GRU 使用方法](GRU/使用方法.md)
- [LSTM 使用方法](LSTM/使用方法.md)

## ⚠️ 注意事项

1. **GPU显存**: 建议至少6GB显存
2. **数据路径**: 需要根据实际情况修改 `config.json` 中的 `data_paths`
3. **SOH范围**: 放电数据的SOH值可能>1.0（正常现象），模型输出层不使用Sigmoid
4. **随机种子**: 不同模型使用不同种子以保证实验多样性（LSTM:42, Bi-LSTM:43, GRU:44, Bi-GRU:45）

## 📄 许可证

本项目仅供学术研究使用

## 🙏 致谢

感谢以下数据提供方：
- MIT
- 力神电池
- 马里兰大学 CALCE
- 清华大学
- 上海交通大学
