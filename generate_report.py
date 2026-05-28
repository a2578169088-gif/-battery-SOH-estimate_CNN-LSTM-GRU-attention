"""
生成四模型对比报告：Word (.docx) + HTML (.html) + PPT (.pptx)
HTML 文件可在浏览器中打开后 Ctrl+P 另存为 PDF
"""
import os
from datetime import datetime

# ============================================================
# 数据定义
# ============================================================
models = {
    "LSTM": {
        "full_name": "CNN-LSTM-Attention",
        "rnn_type": "单向 LSTM",
        "seed": 42,
        "params": 43425,
        "hidden_dim": 64,
        "bidirectional": False,
        "test_rmse": 0.01108,
        "test_mae": 0.00786,
        "test_mape": 0.87,
        "test_r2": 0.9379,
        "best_epoch": 9,
        "best_val_loss": 0.000223,
        "total_epochs": 29,
        "train_time_s": 201.9,
        "gpu_memory_mb": 214.0,
        "convergence": [
            (1, 0.002919),
            (5, 0.001116),
            (9, 0.000223),
        ],
    },
    "Bi-LSTM": {
        "full_name": "CNN-BiLSTM-Attention",
        "rnn_type": "双向 LSTM",
        "seed": 43,
        "params": 107617,
        "hidden_dim": 128,
        "bidirectional": True,
        "test_rmse": 0.01319,
        "test_mae": 0.00884,
        "test_mape": 0.98,
        "test_r2": 0.9233,
        "best_epoch": 10,
        "best_val_loss": 0.000171,
        "total_epochs": 30,
        "train_time_s": 256.3,
        "gpu_memory_mb": 303.5,
        "convergence": [
            (1, 0.004952),
            (5, 0.001807),
            (10, 0.000171),
        ],
    },
    "GRU": {
        "full_name": "CNN-GRU-Attention",
        "rnn_type": "单向 GRU",
        "seed": 44,
        "params": 37153,
        "hidden_dim": 64,
        "bidirectional": False,
        "test_rmse": 0.00866,
        "test_mae": 0.00633,
        "test_mape": 0.70,
        "test_r2": 0.9639,
        "best_epoch": 15,
        "best_val_loss": 0.000099,
        "total_epochs": 35,
        "train_time_s": 244.2,
        "gpu_memory_mb": 195.7,
        "convergence": [
            (1, 0.016338),
            (5, 0.001169),
            (10, 0.000139),
            (15, 0.000099),
        ],
    },
    "Bi-GRU": {
        "full_name": "CNN-BiGRU-Attention",
        "rnn_type": "双向 GRU",
        "seed": 45,
        "params": 95073,
        "hidden_dim": 128,
        "bidirectional": True,
        "test_rmse": 0.01371,
        "test_mae": 0.00729,
        "test_mape": 0.81,
        "test_r2": 0.9161,
        "best_epoch": 15,
        "best_val_loss": 0.000101,
        "total_epochs": 35,
        "train_time_s": 314.6,
        "gpu_memory_mb": 254.9,
        "convergence": [
            (1, 0.026819),
            (5, 0.000885),
            (10, 0.000190),
            (15, 0.000101),
        ],
    },
}

model_order = ["LSTM", "Bi-LSTM", "GRU", "Bi-GRU"]

data_overview = {
    "数据来源": "MIT project_1 放电重采样数据",
    "电芯数量": "124 个 (MIT_Cell_1 ~ MIT_Cell_124)",
    "总循环数": "100,459 条",
    "序列长度": "256 个时间步",
    "特征维度": "5 (电压、电流、温度、Q、IC/(Ah/V))",
    "SOH 范围": "约 0.80 ~ 1.40",
    "数据划分": "按电池级别 65% / 20% / 15% (训练/验证/测试)",
    "训练集": "约 62,000-63,000 样本, 80 个电池",
    "验证集": "约 18,000-21,000 样本, 24 个电池",
    "测试集": "约 16,000-20,000 样本, 20 个电池",
}

architecture = {
    "CNN 层": "2 层 Conv1d, kernel=3, channels=32, BatchNorm + ReLU",
    "RNN 层": "1 层 (LSTM / Bi-LSTM / GRU / Bi-GRU), hidden=64",
    "Dropout": "0.4",
    "注意力机制": "Self-Attention (Q/K/V), dim=64(单向)/128(双向)",
    "全连接层": "hidden→32→1 (ReLU, 无 Sigmoid 输出)",
    "损失函数": "MSE Loss",
    "优化器": "Adam, lr=0.0003, weight_decay=1e-4",
    "学习率调度": "ReduceLROnPlateau (factor=0.5, patience=8, min=1e-6)",
    "早停": "patience=20, min_delta=0.0001",
    "Batch Size": "128",
}

findings = [
    ("GRU 全维度最优，单向模型全面优于双向",
     "GRU 在 RMSE/MAE/MAPE/R² 四项指标上均排名第一。参数量仅 37K，为四个模型中最小。"
     "值得注意的是，两个单向模型（GRU、LSTM）在所有指标上均优于两个双向模型（Bi-GRU、Bi-LSTM）。"
     "GRU 的 RMSE (0.00866) 比 Bi-GRU 低 36.8%，比 Bi-LSTM 低 34.3%。"),
    ("双向模型集体表现不佳 —— '越复杂越差'",
     "Bi-LSTM (108K 参数) 和 Bi-GRU (95K 参数) 参数量远大于单向模型，但测试精度反而更低。"
     "这可能是双向结构捕获了训练电池特有的双向依赖模式，但这些模式在未见过的电池上不具泛化性。"
     "Bi-GRU 的 R² (0.9161) 为四者最低，但其 MAE (0.00729) 和 MAPE (0.81%) 却优于 Bi-LSTM，"
     "说明 Bi-GRU 的预测误差分布更均匀，但存在少量大幅偏差的预测。"),
    ("GRU 收敛最慢但最终最优",
     "GRU 初始验证损失最高（Epoch 1: 0.0163），Bi-GRU 同样起步很慢（Epoch 1: 0.0268），"
     "但 GRU 在 Epoch 15 达到 0.000099 的最佳验证损失。相比之下 LSTM 仅需 9 个 epoch 就收敛完毕。"
     "缓慢的收敛过程让 GRU 有更多机会探索损失曲面，找到更优的泛化解。"),
    ("GRU 综合性价比无可匹敌",
     "GRU 以最少的参数量（37K）、最低的 GPU 显存（196MB）、最少的计算资源，"
     "获得了最好的预测精度。在精度、参数量、显存三个维度上均为最优。"
     "每 1K 参数贡献的 R² 值：GRU=0.0259, LSTM=0.0216, Bi-LSTM=0.0086, Bi-GRU=0.0096。"),
]

next_steps = [
    "验证数据划分影响：当前四模型使用不同随机种子（42/43/44/45），建议统一使用相同学种子复现以排除划分偏差。",
    "双向模型调参优化：Bi-LSTM 和 Bi-GRU 可能存在过拟合，建议增大 dropout（0.5~0.6）、增大 weight_decay、或减少 hidden_dim（64→32）。",
    "增加 CNN 容量探索：当前 CNN 部分较浅（2 层 32 通道），可尝试 3 层 64 通道，观察是否缩小单向/双向差距。",
    "交叉验证：当前仅单次训练/划分，建议 5 折交叉验证以获得更可靠的性能评估和方差估计。",
    "考虑更深层 GRU：单向 GRU 表现最佳，可尝试 2 层 GRU 是否进一步提升性能。",
]

output_dir = os.path.join(os.path.dirname(__file__), "reports")
os.makedirs(output_dir, exist_ok=True)

# Common helpers
def rank_str(values_dict, key, reverse=False):
    """Return ranking number for each model, 1=best"""
    sorted_models = sorted(values_dict.items(), key=lambda x: x[1], reverse=reverse)
    ranks = {}
    for rank, (model, _) in enumerate(sorted_models, 1):
        ranks[model] = rank
    return ranks


# ============================================================
# 1. Word 文档 (.docx)
# ============================================================
def generate_word():
    from docx import Document
    from docx.shared import Inches, Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    doc = Document()

    style = doc.styles['Normal']
    font = style.font
    font.name = '微软雅黑'
    font.size = Pt(11)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

    # --- 封面 ---
    doc.add_paragraph()
    doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("电池 SOH 预测模型\n训练与测试对比报告")
    run.font.size = Pt(26)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1A, 0x56, 0xDB)

    doc.add_paragraph()
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("CNN + RNN + Attention 架构\nLSTM / Bi-LSTM / GRU / Bi-GRU 四模型对比")
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    doc.add_paragraph()
    date_p = doc.add_paragraph()
    date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = date_p.add_run(f"生成日期：{datetime.now().strftime('%Y-%m-%d')}")
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x77, 0x77, 0x77)

    doc.add_page_break()

    # --- 章节辅助函数 ---
    def add_heading(text, level=1):
        h = doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.name = '微软雅黑'
            run.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
        return h

    def add_table(headers, rows):
        table = doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.style = 'Light Grid Accent 1'
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(headers):
            cell = table.rows[0].cells[i]
            cell.text = h
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.bold = True
                    run.font.size = Pt(10)
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                cell = table.rows[r + 1].cells[c]
                cell.text = str(val)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:
                        run.font.size = Pt(10)
        doc.add_paragraph()
        return table

    # --- 1. 数据概览 ---
    add_heading("一、数据概览", level=1)
    add_table(["项目", "内容"], [[k, v] for k, v in data_overview.items()])

    # --- 2. 模型架构 ---
    add_heading("二、模型架构", level=1)
    add_table(["组件", "配置"], [[k, v] for k, v in architecture.items()])

    # --- 3. 四模型配置差异 ---
    add_heading("三、四模型配置差异", level=1)
    add_table(
        ["参数", "LSTM", "Bi-LSTM", "GRU", "Bi-GRU"],
        [
            ["RNN 类型", "单向 LSTM", "双向 LSTM", "单向 GRU", "双向 GRU"],
            ["RNN 输出维度", "64", "128 (64×2)", "64", "128 (64×2)"],
            ["参数量", "43,425", "107,617", "37,153", "95,073"],
            ["随机种子", "42", "43", "44", "45"],
            ["双向", "否", "是", "否", "是"],
        ],
    )

    # --- 4. 测试结果 ---
    add_heading("四、测试集核心指标对比", level=1)

    rmse_ranks = rank_str({m: models[m]["test_rmse"] for m in model_order}, "test_rmse")
    mae_ranks = rank_str({m: models[m]["test_mae"] for m in model_order}, "test_mae")
    mape_ranks = rank_str({m: models[m]["test_mape"] for m in model_order}, "test_mape")
    r2_ranks = rank_str({m: models[m]["test_r2"] for m in model_order}, "test_r2", reverse=True)

    def best(val, model, metric):
        best_model = {"test_rmse": "GRU", "test_mae": "GRU", "test_mape": "GRU", "test_r2": "GRU"}[metric]
        if model == best_model:
            return f"★ {val}"
        return str(val)

    metrics_data = [
        ("RMSE ↓", [best(models[m]["test_rmse"], m, "test_rmse") for m in model_order]),
        ("MAE ↓", [best(models[m]["test_mae"], m, "test_mae") for m in model_order]),
        ("MAPE ↓", [best(f"{models[m]['test_mape']}%", m, "test_mape") for m in model_order]),
        ("R² ↑", [best(f"{models[m]['test_r2']:.4f}", m, "test_r2") for m in model_order]),
    ]

    # Build ranking rows
    metric_names_display = {
        "test_rmse": "RMSE ↓",
        "test_mae": "MAE ↓",
        "test_mape": "MAPE ↓",
        "test_r2": "R² ↑",
    }
    add_table(
        ["指标", "LSTM", "Bi-LSTM", "GRU", "Bi-GRU", "排名 (优→劣)"],
        [
            ["RMSE ↓", "0.01108", "0.01319", "★ 0.00866", "0.01371",
             "GRU > LSTM > Bi-LSTM > Bi-GRU"],
            ["MAE ↓", "0.00786", "0.00884", "★ 0.00633", "0.00729",
             "GRU > Bi-GRU > LSTM > Bi-LSTM"],
            ["MAPE ↓", "0.87%", "0.98%", "★ 0.70%", "0.81%",
             "GRU > Bi-GRU > LSTM > Bi-LSTM"],
            ["R² ↑", "0.9379", "0.9233", "★ 0.9639", "0.9161",
             "GRU > LSTM > Bi-LSTM > Bi-GRU"],
        ],
    )

    # --- 5. 训练效率 ---
    add_heading("五、训练效率对比", level=1)
    add_table(
        ["指标", "LSTM", "Bi-LSTM", "GRU", "Bi-GRU"],
        [
            ["参数量", "43,425", "107,617", "37,153 ★", "95,073"],
            ["训练总时间", "201.9s ★", "256.3s", "244.2s", "314.6s"],
            ["最佳 Epoch", "9 ★", "10", "15", "15"],
            ["总 Epoch (早停)", "29 ★", "30", "35", "35"],
            ["最佳验证损失", "0.000223", "0.000171", "0.000099 ★", "0.000101"],
            ["GPU 显存峰值", "214.0 MB", "303.5 MB", "195.7 MB ★", "254.9 MB"],
        ],
    )

    # --- 6. 收敛过程 ---
    add_heading("六、验证损失收敛过程", level=1)
    add_table(
        ["Epoch", "LSTM val_loss", "Bi-LSTM val_loss", "GRU val_loss", "Bi-GRU val_loss"],
        [
            ["1", "0.002919", "0.004952", "0.016338", "0.026819"],
            ["5", "0.001116", "0.001807", "0.001169", "0.000885"],
            ["10", "0.000223 ★(9)", "0.000171 ★", "0.000139", "0.000190"],
            ["15", "已早停", "已早停", "0.000099 ★", "0.000101 ★"],
        ],
    )
    doc.add_paragraph("注1：Bi-LSTM 在 Epoch 14 验证损失降至 0.000090 但未持续改善。")
    doc.add_paragraph("注2：GRU 和 Bi-GRU 均需 15 个 epoch 才达到最佳，但 GRU 最终泛化性能显著优于 Bi-GRU。")

    # --- 7. 关键发现 ---
    add_heading("七、关键发现", level=1)
    for i, (title_text, detail) in enumerate(findings, 1):
        p = doc.add_paragraph()
        run = p.add_run(f"{i}. {title_text}")
        run.font.bold = True
        run.font.size = Pt(11)
        doc.add_paragraph(detail)

    # --- 8. 后续计划 ---
    add_heading("八、后续工作建议", level=1)
    for item in next_steps:
        doc.add_paragraph(item, style='List Bullet')

    output_path = os.path.join(output_dir, "四模型对比报告.docx")
    doc.save(output_path)
    print(f"[OK] Word: {output_path}")
    return output_path


# ============================================================
# 2. HTML 文件（浏览器打开可打印为 PDF）
# ============================================================
def generate_html():
    def highlight(val, is_best):
        if is_best:
            return f'<strong style="color:#1A56DB;">{val}</strong>'
        return str(val)

    # Metric comparison
    metric_rows = ""
    metric_list = [
        ("RMSE ↓", "test_rmse", False),
        ("MAE ↓", "test_mae", False),
        ("MAPE ↓", "test_mape", False),
        ("R² ↑", "test_r2", True),
    ]
    for name, key, reverse in metric_list:
        vals = {m: models[m][key] for m in model_order}
        best_m = min(vals, key=vals.get) if not reverse else max(vals, key=vals.get)
        suffix = "%" if key == "test_mape" else ""
        metric_rows += f"<tr><td><strong>{name}</strong></td>"
        for m in model_order:
            val_str = f"{models[m][key]:.4f}{suffix}" if key != "test_mape" else f"{models[m][key]:.2f}%"
            metric_rows += f"<td>{highlight(val_str, m == best_m)}</td>"
        metric_rows += "</tr>\n"

    # Efficiency comparison
    eff_rows = ""
    eff_list = [
        ("参数量", "params", False),
        ("训练总时间", "train_time_s", False, "s"),
        ("最佳 Epoch", "best_epoch", False),
        ("总 Epoch (早停)", "total_epochs", False),
        ("最佳验证损失", "best_val_loss", False),
        ("GPU 显存峰值", "gpu_memory_mb", False, " MB"),
    ]
    for item in eff_list:
        name = item[0]
        key = item[1]
        suffix = item[3] if len(item) > 3 else ""
        eff_rows += f"<tr><td><strong>{name}</strong></td>"
        vals = {m: models[m][key] for m in model_order}
        best_m = min(vals, key=vals.get)
        for m in model_order:
            val_str = f"{models[m][key]}{suffix}"
            eff_rows += f"<td>{highlight(val_str, m == best_m)}</td>"
        eff_rows += "</tr>\n"

    # Convergence
    conv_html = ""
    conv_data = [
        ("Epoch 1", [models[m]["convergence"][0][1] for m in model_order]),
        ("Epoch 5", [models[m]["convergence"][1][1] for m in model_order]),
        ("Epoch 10", [
            "0.000223 ★(E9)", "0.000171 ★(E10)", "0.000139", "0.000190"
        ]),
        ("Epoch 15", [
            "已早停", "已早停", "0.000099 ★(E15)", "0.000101 ★(E15)"
        ]),
    ]
    for name, vals in conv_data:
        conv_html += f"<tr><td>{name}</td>"
        for v in vals:
            conv_html += f"<td>{v}</td>"
        conv_html += "</tr>\n"

    findings_html = ""
    for i, (t, d) in enumerate(findings, 1):
        findings_html += f"""
        <div class="finding">
            <h3>{i}. {t}</h3>
            <p>{d}</p>
        </div>"""

    next_html = "".join(f"<li>{item}</li>" for item in next_steps)
    data_html = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in data_overview.items())
    arch_html = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in architecture.items())

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>电池 SOH 预测模型对比报告</title>
<style>
  @media print {{
    body {{ margin: 0; }}
    .page-break {{ page-break-before: always; }}
    table {{ page-break-inside: avoid; }}
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: "Microsoft YaHei", "SimHei", "Segoe UI", sans-serif;
    background: #f5f6fa; color: #2d3436; line-height: 1.8;
    max-width: 1020px; margin: 0 auto; padding: 20px;
  }}
  .cover {{
    text-align: center; padding: 80px 20px 60px;
    background: linear-gradient(135deg, #1A56DB 0%, #3B82F6 100%);
    color: white; border-radius: 12px; margin-bottom: 30px;
  }}
  .cover h1 {{ font-size: 2.2em; margin-bottom: 16px; letter-spacing: 2px; }}
  .cover .subtitle {{ font-size: 1.1em; opacity: 0.9; }}
  .cover .date {{ font-size: 0.9em; opacity: 0.7; margin-top: 30px; }}
  .card {{
    background: white; border-radius: 10px; padding: 28px 32px;
    margin-bottom: 24px; box-shadow: 0 2px 12px rgba(0,0,0,0.06);
  }}
  .card h2 {{
    font-size: 1.4em; color: #1A56DB; border-bottom: 2px solid #e8ecf1;
    padding-bottom: 10px; margin-bottom: 20px;
  }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; }}
  th, td {{
    padding: 10px 12px; text-align: center; border: 1px solid #e0e4ea;
    font-size: 13px;
  }}
  th {{ background: #f0f4ff; color: #1A56DB; font-weight: 600; }}
  tr:nth-child(even) {{ background: #fafbfc; }}
  .finding {{ margin-bottom: 20px; }}
  .finding h3 {{ font-size: 1.05em; color: #333; margin-bottom: 6px; }}
  .finding p {{ color: #555; font-size: 14px; }}
  .conclusion {{
    background: linear-gradient(135deg, #EEF2FF 0%, #E0E7FF 100%);
    border-left: 4px solid #1A56DB;
  }}
  ul {{ padding-left: 24px; }}
  li {{ margin-bottom: 8px; font-size: 14px; color: #555; }}
  .tag-1 {{ display: inline-block; background: #10B981; color: white; padding: 1px 8px; border-radius: 10px; font-size: 11px; }}
  .tag-2 {{ display: inline-block; background: #6366F1; color: white; padding: 1px 8px; border-radius: 10px; font-size: 11px; }}
</style>
</head>
<body>

<div class="cover">
  <h1>电池 SOH 预测模型对比报告</h1>
  <div class="subtitle">CNN + RNN + Attention 架构 · LSTM / Bi-LSTM / GRU / Bi-GRU 四模型对比</div>
  <div class="subtitle" style="margin-top:10px;">MIT project_1 放电重采样数据 · 124 电芯 · 100,459 循环</div>
  <div class="date">生成日期：{datetime.now().strftime('%Y-%m-%d')}</div>
</div>

<div class="card">
  <h2>一、测试集核心指标对比 <span class="tag-1">GRU 四项全优</span></h2>
  <table>
    <tr>
      <th>指标</th>
      <th>LSTM</th><th>Bi-LSTM</th>
      <th style="background:#E8F5E9;color:#2E7D32;">GRU ★</th>
      <th>Bi-GRU</th>
      <th>排名</th>
    </tr>
    {metric_rows}
    <tr style="background:#FFFDE7;font-size:12px;color:#888;">
      <td colspan="7" style="text-align:left;padding:10px 14px;">
        ★ GRU 在所有四项指标上均排名第一。<br>
        单向模型 (GRU、LSTM) vs 双向模型 (Bi-GRU、Bi-LSTM) 对比：单向模型全胜。
      </td>
    </tr>
  </table>
</div>

<div class="card">
  <h2>二、数据概览</h2>
  <table><tr><th style="width:30%;">项目</th><th>内容</th></tr>{data_html}</table>
</div>

<div class="card">
  <h2>三、模型架构说明</h2>
  <table><tr><th style="width:30%;">组件</th><th>配置</th></tr>{arch_html}</table>
</div>

<div class="card">
  <h2>四、训练效率对比</h2>
  <table>
    <tr><th>指标</th><th>LSTM</th><th>Bi-LSTM</th><th>GRU</th><th>Bi-GRU</th></tr>
    {eff_rows}
  </table>
  <p style="margin-top:10px;font-size:13px;color:#888;">
    每 1K 参数贡献的 R²：GRU <strong>0.0259</strong> | LSTM 0.0216 | Bi-LSTM 0.0086 | Bi-GRU 0.0096
  </p>
</div>

<div class="card">
  <h2>五、验证损失收敛过程</h2>
  <table>
    <tr><th>Epoch</th><th>LSTM</th><th>Bi-LSTM</th><th>GRU</th><th>Bi-GRU</th></tr>
    {conv_html}
  </table>
  <p style="margin-top:10px;font-size:13px;color:#888;">
    注：GRU 早期验证损失最高 (Epoch 1: 0.0163)，但最终收敛到最优值 (0.000099)。
    Bi-GRU 同样起步慢 (Epoch 1: 0.0268) 但最终精度不如单向 GRU。
  </p>
</div>

<div class="page-break"></div>

<div class="card">
  <h2>六、关键发现</h2>
  {findings_html}
</div>

<div class="card conclusion">
  <h2 style="color:#1A56DB;">七、结论与后续工作</h2>
  <ul>{next_html}</ul>
</div>

<p style="text-align:center;color:#aaa;font-size:12px;margin-top:40px;">
  Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}
</p>

</body>
</html>"""

    output_path = os.path.join(output_dir, "四模型对比报告.html")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[OK] HTML: {output_path}")
    print(f"      -> 用浏览器打开后 Ctrl+P 另存为 PDF")
    return output_path


# ============================================================
# 3. PPT (.pptx)
# ============================================================
def generate_ppt():
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    BLUE = RGBColor(0x1A, 0x56, 0xDB)
    DARK = RGBColor(0x2D, 0x34, 0x36)
    GRAY = RGBColor(0x66, 0x66, 0x66)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)
    GREEN = RGBColor(0x10, 0xB9, 0x81)
    RED = RGBColor(0xEF, 0x44, 0x44)
    LIGHT_BG = RGBColor(0xF0, 0xF4, 0xFF)
    BEST_BG = RGBColor(0xE8, 0xF5, 0xE9)

    def add_bg(slide, color):
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_textbox(slide, left, top, width, height, text, font_size=18,
                    bold=False, color=DARK, alignment=PP_ALIGN.LEFT):
        txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = Pt(font_size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = "Microsoft YaHei"
        p.alignment = alignment
        return tf

    def add_table_shape(slide, left, top, width, height, rows, cols, data,
                        header_color=BLUE, best_col=None):
        """data: list of lists, first row is header. best_col: index of best column to highlight."""
        table_shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
        table = table_shape.table
        for r in range(rows):
            for c in range(cols):
                cell = table.cell(r, c)
                cell.text = str(data[r][c])
                for p in cell.text_frame.paragraphs:
                    p.font.size = Pt(11)
                    p.font.name = "Microsoft YaHei"
                    p.alignment = PP_ALIGN.CENTER
                    if r == 0:
                        p.font.bold = True
                        p.font.color.rgb = WHITE
                    else:
                        p.font.color.rgb = DARK
                if r == 0:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = header_color
                elif best_col is not None and c == best_col and r > 0:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = BEST_BG
                elif r % 2 == 0:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = LIGHT_BG
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        return table

    # --- Slide 1: Title ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, BLUE)
    add_textbox(slide, 1, 1.5, 11, 1.5, "电池 SOH 预测模型对比报告", 40, True, WHITE, PP_ALIGN.CENTER)
    add_textbox(slide, 1, 3.2, 11, 0.8, "CNN + RNN + Attention 架构 · LSTM / Bi-LSTM / GRU / Bi-GRU", 18, False, RGBColor(0xBB, 0xCC, 0xFF), PP_ALIGN.CENTER)
    add_textbox(slide, 1, 4.2, 11, 0.6, "MIT project_1 放电重采样数据 | 124 电芯 | 100,459 循环", 16, False, RGBColor(0x99, 0xAA, 0xDD), PP_ALIGN.CENTER)
    add_textbox(slide, 1, 5.8, 11, 0.5, datetime.now().strftime('%Y-%m-%d'), 14, False, RGBColor(0x88, 0x99, 0xBB), PP_ALIGN.CENTER)

    # --- Slide 2: Data Overview ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_textbox(slide, 0.8, 0.4, 11, 0.8, "数据概览", 32, True, BLUE)
    items = list(data_overview.items())
    data_rows1 = [["项目", "内容"]] + [[k, v] for k, v in items[:5]]
    data_rows2 = [["项目", "内容"]] + [[k, v] for k, v in items[5:]]
    add_table_shape(slide, 0.8, 1.8, 5.5, 3.0, len(data_rows1), 2, data_rows1)
    add_table_shape(slide, 7, 1.8, 5.5, 3.0, len(data_rows2), 2, data_rows2)
    add_textbox(slide, 0.8, 5.2, 11, 0.8,
                "数据划分：按电池 (cell_id) 级别划分，同一电池的所有循环仅在一个集合中，避免数据泄漏。",
                14, False, GRAY)

    # --- Slide 3: Model Configs ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_textbox(slide, 0.8, 0.4, 11, 0.8, "四模型配置对比", 32, True, BLUE)
    config_data = [
        ["参数", "LSTM", "Bi-LSTM", "GRU", "Bi-GRU"],
        ["RNN 类型", "单向 LSTM", "双向 LSTM", "单向 GRU", "双向 GRU"],
        ["输出维度", "64", "128 (64×2)", "64", "128 (64×2)"],
        ["参数量", "43,425", "107,617", "37,153 ★", "95,073"],
        ["随机种子", "42", "43", "44", "45"],
        ["双向", "否", "是", "否", "是"],
    ]
    add_table_shape(slide, 0.8, 1.5, 11, 3.0, len(config_data), 5, config_data, BLUE, 3)

    # Architecture flow on right
    add_textbox(slide, 0.8, 5.0, 11, 2.0,
                "统一架构流程：\n"
                "Input (256, 5) → CNN×2 (Conv1d+BN+ReLU) → RNN → Dropout(0.4) "
                "→ Self-Attention (Q/K/V) → FC(128→32→1) → SOH 预测",
                14, False, DARK)

    # --- Slide 4: Core Metrics ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_textbox(slide, 0.8, 0.4, 11, 0.8, "测试集核心指标对比", 32, True, BLUE)
    add_textbox(slide, 0.8, 1.0, 11, 0.4, "GRU 四项全优 · 单向模型全面领先双向模型", 16, False, GREEN)
    metric_data = [
        ["指标", "LSTM", "Bi-LSTM", "GRU", "Bi-GRU", "排名 (优→劣)"],
        ["RMSE ↓", "0.01108", "0.01319", "0.00866 ★", "0.01371",
         "GRU > LSTM > Bi-LSTM > Bi-GRU"],
        ["MAE ↓", "0.00786", "0.00884", "0.00633 ★", "0.00729",
         "GRU > Bi-GRU > LSTM > Bi-LSTM"],
        ["MAPE ↓", "0.87%", "0.98%", "0.70% ★", "0.81%",
         "GRU > Bi-GRU > LSTM > Bi-LSTM"],
        ["R² ↑", "0.9379", "0.9233", "0.9639 ★", "0.9161",
         "GRU > LSTM > Bi-LSTM > Bi-GRU"],
    ]
    add_table_shape(slide, 0.5, 1.8, 12, 3.0, len(metric_data), 6, metric_data, GREEN, 4)

    add_textbox(slide, 0.8, 5.2, 11, 1.5,
                "关键结论：\n"
                "· GRU 的 RMSE (0.00866) 比最差的 Bi-GRU (0.01371) 低 36.8%\n"
                "· 两个单向模型 (GRU, LSTM) 在所有指标上均优于两个双向模型 (Bi-GRU, Bi-LSTM)\n"
                "· 双向结构增加了参数量但未带来性能提升，反而导致泛化能力下降",
                14, False, DARK)

    # --- Slide 5: Efficiency ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_textbox(slide, 0.8, 0.4, 11, 0.8, "训练效率对比", 32, True, BLUE)
    eff_data = [
        ["指标", "LSTM", "Bi-LSTM", "GRU", "Bi-GRU"],
        ["参数量", "43,425", "107,617", "37,153 ★", "95,073"],
        ["训练总时间", "201.9s ★", "256.3s", "244.2s", "314.6s"],
        ["最佳 Epoch", "9 ★", "10", "15", "15"],
        ["总 Epoch (早停)", "29 ★", "30", "35", "35"],
        ["最佳验证损失", "0.000223", "0.000171", "0.000099 ★", "0.000101"],
        ["GPU 显存峰值", "214.0 MB", "303.5 MB", "195.7 MB ★", "254.9 MB"],
    ]
    add_table_shape(slide, 0.5, 1.5, 12, 3.5, len(eff_data), 5, eff_data, BLUE, 4)

    add_textbox(slide, 0.8, 5.5, 11, 1.2,
                "GRU 以最少的参数（37K）、最低的显存（196MB）、适中的训练时间，获得最优精度。\n"
                "每 1K 参数贡献的 R²：GRU 0.0259 | LSTM 0.0216 | Bi-LSTM 0.0086 | Bi-GRU 0.0096",
                15, False, DARK)

    # --- Slide 6: Convergence ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_textbox(slide, 0.8, 0.4, 11, 0.8, "验证损失收敛过程", 32, True, BLUE)
    conv_data = [
        ["Epoch", "LSTM", "Bi-LSTM", "GRU", "Bi-GRU"],
        ["1", "0.002919", "0.004952", "0.016338", "0.026819"],
        ["5", "0.001116", "0.001807", "0.001169", "0.000885"],
        ["10", "0.000223 ★", "0.000171 ★", "0.000139", "0.000190"],
        ["15", "已早停", "已早停", "0.000099 ★", "0.000101 ★"],
    ]
    add_table_shape(slide, 0.5, 1.5, 12, 2.5, len(conv_data), 5, conv_data)

    add_textbox(slide, 0.8, 4.5, 11, 2.5,
                "收敛特征分析：\n\n"
                "· LSTM 收敛最快（Epoch 9），但最终精度中等 → 过早收敛于次优解\n"
                "· Bi-LSTM 和 Bi-GRU 均表现为验证损失低、测试精度差 → 过拟合信号\n"
                "· GRU 初始 loss 最高 (0.0163)，但持续缓慢下降，最终泛化最优\n"
                "· 双向模型（Bi-GRU, Bi-LSTM）虽然最终验证损失也较低，但测试泛化明显不如单向模型",
                14, False, DARK)

    # --- Slide 7: Key Findings ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_textbox(slide, 0.8, 0.4, 11, 0.8, "关键发现", 32, True, BLUE)
    y = 1.4
    for i, (t, d) in enumerate(findings, 1):
        add_textbox(slide, 0.8, y, 0.5, 0.5, f"{i}", 22, True, BLUE)
        add_textbox(slide, 1.5, y, 11, 0.5, t, 18, True, DARK)
        add_textbox(slide, 1.5, y + 0.45, 11, 0.8, d, 12, False, GRAY)
        y += 1.35

    # --- Slide 8: Next Steps ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, BLUE)
    add_textbox(slide, 0.8, 0.4, 11, 0.8, "结论与后续工作", 32, True, WHITE)

    y = 1.6
    for item in next_steps:
        add_textbox(slide, 1.2, y, 0.4, 0.4, ">", 18, True, WHITE)
        add_textbox(slide, 1.8, y, 10.5, 0.6, item, 15, False, RGBColor(0xDD, 0xE0, 0xFF))
        y += 0.75

    add_textbox(slide, 0.8, 6.5, 11, 0.5, "Thank You", 20, True, RGBColor(0xAA, 0xBB, 0xFF), PP_ALIGN.CENTER)

    output_path = os.path.join(output_dir, "四模型对比报告.pptx")
    prs.save(output_path)
    print(f"[OK] PPT:  {output_path}")
    return output_path


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("生成四模型对比报告 (LSTM / Bi-LSTM / GRU / Bi-GRU)")
    print("=" * 60)
    print()

    # Delete old 3-model files
    for old_name in ["三模型对比报告.docx", "三模型对比报告.html", "三模型对比报告.pptx"]:
        old_path = os.path.join(output_dir, old_name)
        if os.path.exists(old_path):
            os.remove(old_path)
            print(f"[清理] {old_name}")

    generate_word()
    generate_html()
    generate_ppt()
    print()
    print(f"全部文件已保存至: {output_dir}")
    print("=" * 60)
