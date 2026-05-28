---
name: lstm-ht-extraction-plan
description: 在 D:\CNN+LSTM+ATTENTION\LSTM 用已训练模型提取 h_T/c_T 做跨圈退化预测的完整方案
metadata: 
  node_type: memory
  type: project
  originSessionId: 22e801ef-1796-410b-b370-9ba081dc4a49
---

# 在已有 LSTM 项目中用 h_T/c_T 做 SOH 预测

## 背景

用户已在 `D:\CNN+LSTM+ATTENTION\LSTM` 训练好 CNN+LSTM+Attention 模型（R²=0.955）。想要从这个已训练的模型中提取 LSTM 的隐状态 h_T 和 c_T，仿照 d:\mamba1 的 Algorithm 2/3 思路做循环寿命预测。

## 关键理解：现有模型的 h_T 是什么

现有模型架构：
```
单圈放电曲线 (256, 5) → CNN(2层,32ch) → (256, 32) → LSTM(1层, hidden=64) → (256, 64)
                                                              └→ SelfAttention → FC → SOH (标量)
```

LSTM 的 h_n 形状: `(num_layers=1, batch, hidden_size=64)` — 编码了**一条放电曲线内部 256 个采样点的形状特征**。

这个 h_n 类似于 Mamba 管线中 CNN 提取的特征向量 — 它是"单圈表示"，不是"跨圈退化状态"。

## 核心思路

虽然 h_n 是单圈编码，但**不同圈数的放电曲线形状不同**（随着老化，电压曲线会变化）。因此：
- 将同一电池的所有圈按时间顺序逐一过模型
- 每圈提取 h_n (64维向量) 和 c_n (64维向量)
- 计算每圈的 L2 范数 → 得到一个随圈数变化的 1D 信号
- 随着电池老化，放电曲线形状变化 → h_n 范数也会趋势性变化
- 在这个信号上做关键点检测 + 线性回归 → 预测循环寿命

## 实施步骤

### Step 1: 修改 model.py 的 forward() 让它能返回隐状态

修改 `D:\CNN+LSTM+ATTENTION\LSTM\model.py` 第 118-136 行的 `forward()`:

当前第 126 行：`lstm_out, _ = self.lstm(x)` — 丢弃了 (h_n, c_n)

需要改为：`lstm_out, (h_n, c_n) = self.lstm(x)`

加一个 `return_hidden=False` 参数，为 True 时返回 `(soh_pred, h_n, c_n)` 而不是只返回 `soh_pred`。

h_n 形状: `(num_layers=1, batch, hidden_size=64)` → squeeze batch 后为 `(1, 64)` 或直接 `(64,)`
c_n 形状: 同上

### Step 2: 创建 extract_hidden.py

仿照 `test.py` 加载模型和数据的模式，新建一个提取脚本：

1. 加载已训练模型 `best_model.pt` + 归一化参数 `norm_params.json`
2. 加载所有电池数据（用 DataLoaderManager，但**不打乱顺序**）
3. 对每个电池：
   a. 取出该电池所有圈的数据，按圈号排序
   b. 逐圈过模型：`model(curve, return_hidden=True)` → 得到 soh_pred, h_n, c_n
   c. 保存：
      - 每圈的 h_n (64,) 向量
      - 每圈的 c_n (64,) 向量
      - 每圈的真实 SOH
      - 每圈的预测 SOH
4. 保存为 `cell_XXX_hidden.npz`

关键：DataLoaderManager 当前把每个圈当作独立样本，按 cell 分组的信息在 `sample_info` 里（包含 cell_id 和 cycle 字段）。提取时需要按 cell_id 分组，按 cycle 排序，逐圈处理。

### Step 3: 计算范数序列 + 关键点 + 线性模型

创建一个 `keypoint_predict.py`：

1. 加载每个电池的 h_n 序列
2. 计算每圈的 L2 范数：`norm = sqrt(sum(h_n**2))` (64维向量的L2范数)
3. 得到范数序列: `[norm_1, norm_2, ..., norm_N]`
4. (可选) 用 VMD 平滑范数序列，取第一模态作为 HFMS（参考 d:\mamba1\algorithm2\main.py 的做法）
5. 在训练电池上找最优关键点 γ：
   - 对每个候选 γ，找到该电池 HFMS 首次 ≥ γ 的圈数 L_trigger
   - 计算 L_trigger 与目标 SOH 对应圈数的 Pearson 相关系数
   - 选相关系数和最大的 γ
6. 拟合线性模型: `cycle@target_SOH = a × L_trigger + b`
7. 在测试电池上评估

### Step 4: 评估预测效果

对测试电池：
1. 计算 HFMS 首次达到 γ 的圈数 L_trigger
2. 用线性模型预测各目标 SOH 对应的圈数
3. 与真实值对比，计算 RMSE/MAE/R²

## 需要改动/新建的文件

| 文件 | 操作 | 说明 |
|------|------|------|
| `model.py` 第118-136行 | 修改 | forward() 加 return_hidden 参数，返回 (h_n, c_n) |
| `extract_hidden.py` | 新建 | 加载模型，逐电池逐圈提取 h_n, c_n，保存 .npz |
| `keypoint_predict.py` | 新建 | 计算范数→(VMD)→关键点搜索→线性模型→评估 |

## 关键参数（从已训练模型）

- LSTM: num_layers=1, hidden_size=64, input_size=32
- CNN: 2层, 32通道, kernel=3
- 输入: (256, 5) 单圈放电曲线
- h_n 形状: (1, 64) → 64维向量
- c_n 形状: (1, 64)
- Norm 计算: L2范数 (Frobenius范数的特例)

## 数据路径

- 模型: `D:\CNN+LSTM+ATTENTION\LSTM\output\model\best_model.pt`
- 归一化参数: `D:\CNN+LSTM+ATTENTION\LSTM\output\model\norm_params.json`
- 训练配置: `D:\CNN+LSTM+ATTENTION\LSTM\output\model\config.json`
- 数据: `D:/CNN+LSTM+ATTENTION/重采样后数据/1-MIT/project_1_discharge_resample_V`

## 与 Mamba 方案的区别

| | Mamba (d:\mamba1) | LSTM (本方案) |
|---|---|---|
| 隐状态来源 | Mamba SSM selective scan | LSTM 最后一层 |
| 隐状态形状 | (512, 64) 矩阵 | (64,) 向量 |
| 范数 | Frobenius范数 (矩阵) | L2范数 (向量) |
| 序列建模 | 跨圈 (每个timestep=一圈) | 圈内 (每个timestep=一个采样点) |
| 跨圈信息 | h_T 直接编码 | 通过范数序列间接捕捉 |
| 训练数据 | 每个cell的所有圈一次性输入 | 每个圈独立输入 |

## 潜在问题

1. **h_n 范数是否有退化趋势？** — 如果 LSTM 学到了"放电曲线形状随老化变化"，范数应该有趋势。如果没有，说明模型只用了 Attention 输出做预测，h_n 不包含退化信息。
2. **c_n 可能比 h_n 更好** — c_n 变化更慢，可能更稳定。建议都试。
3. **数据按 cell 分组** — 当前 `sample_info` 包含 cell_id 和 cycle，可用于分组和排序。需要验证 MIT 数据的 cell 命名规则。
4. **VMD 是否需要** — VMD 用于去噪。范数序列如果已经平滑，可以跳过 VMD，直接用原始范数。
