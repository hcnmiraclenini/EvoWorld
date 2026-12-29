#!/usr/bin/env python3
"""Draw advisor-report figures for EvoWorld."""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent
CSV = ROOT.parent / "数据" / "横向逐长度.csv"

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
font_manager.fontManager.addfont(FONT_REG)
font_manager.fontManager.addfont(FONT_BOLD)
FP = font_manager.FontProperties(fname=FONT_REG)
FPB = font_manager.FontProperties(fname=FONT_BOLD)

plt.rcParams.update(
    {
        "font.family": FP.get_name(),
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

INK = "#1F2A33"
MUTED = "#4A5A66"
LINE = "#2F6F8F"
ACCENT = "#0B6E4F"
PALE = "#F4F7F8"
PALE_BLUE = "#E8F1F6"
PALE_GREEN = "#E7F3EE"
PALE_AMBER = "#F7F1E6"
BOX = "#C5D0D6"


def rounded(ax, x, y, w, h, fc, ec=BOX, lw=1.15, r=0.10):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.01,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
    )


def arrow(ax, x1, y1, x2, y2, color=LINE, lw=1.7):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=lw,
            color=color,
            shrinkA=1,
            shrinkB=1,
        )
    )


def t(ax, x, y, s, size=11, bold=False, color=INK, ha="center", va="center"):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        ha=ha,
        va=va,
        fontproperties=FPB if bold else FP,
    )


def draw_architecture():
    fig, ax = plt.subplots(figsize=(16.4, 10.2), dpi=200)
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    t(ax, 0.35, 9.88, "EvoWorld：从真实观测到未来预测", 20, True, ha="left")
    t(
        ax,
        0.35,
        9.50,
        "每个起点只使用此前真实历史，一次发出完整未来。旧预测对账只在后续起点更新水平和波形。",
        11,
        color=MUTED,
        ha="left",
    )

    rounded(ax, 0.35, 7.55, 2.40, 1.65, PALE)
    t(ax, 1.55, 8.90, "1  真实观测", 12, True)
    t(ax, 1.55, 8.50, "当前起点只看见此前历史", 10)
    t(ax, 1.55, 8.16, "x[0 : t]", 12, True, ACCENT)
    t(ax, 1.55, 7.78, "本次未来真值不可见", 9.5, color=MUTED)

    rounded(ax, 3.10, 7.55, 3.70, 1.65, PALE_BLUE, "#B7CDD8")
    t(ax, 4.95, 8.90, "2  统一状态  W(t)", 12, True)
    t(ax, 4.95, 8.50, "X(t)：最近 96 步真实窗口", 10)
    t(ax, 4.95, 8.16, "Z(t)：t-97 以前长期历史", 10)
    t(ax, 4.95, 7.82, "J / E / Pi：候选、旧预测对账、可信度", 9.5)

    arrow(ax, 2.75, 8.38, 3.10, 8.38)

    rounded(ax, 7.20, 8.18, 4.20, 1.02, PALE_BLUE, "#B7CDD8")
    t(ax, 9.30, 8.92, "3a  主体状态推演", 12, True)
    t(ax, 9.30, 8.52, "近期 96 步编码、递推、校准", 10)
    t(ax, 9.30, 8.28, "冻结权重给出多条候选轨迹", 10)

    rounded(ax, 7.20, 6.95, 4.20, 1.05, PALE_GREEN, "#B7D4C8")
    t(ax, 9.30, 7.72, "3b  长期历史参照", 12, True)
    t(ax, 9.30, 7.34, "共用季节分解，生成三条轨迹", 10)
    t(ax, 9.30, 7.08, "R 多尺度共享   P 逐变量周期   K 低秩分块", 9.2)

    arrow(ax, 6.80, 8.55, 7.20, 8.70)
    arrow(ax, 6.80, 8.10, 7.20, 7.48)

    rounded(ax, 11.80, 7.20, 4.20, 1.75, PALE_AMBER, "#D8C7A4")
    t(ax, 13.90, 8.62, "4  校准并选出主预测 B", 12, True)
    t(ax, 13.90, 8.20, "主体候选先校准，再选出主预测", 10)
    t(ax, 13.90, 7.84, "旧预测整段对账只更新后续起点", 10)
    t(ax, 13.90, 7.48, "已经发出的预测保持原样", 10)

    arrow(ax, 11.40, 8.70, 11.80, 8.30)
    arrow(ax, 11.40, 7.48, 11.80, 7.70)

    rounded(ax, 0.35, 3.55, 11.05, 3.10, "#FBFCFD")
    t(ax, 0.55, 6.35, "5  每 12 步正交读出", 12, True, ha="left")
    t(ax, 0.55, 5.95, "P 把 12 个数换成块均值，只保留整体水平；Q = I - P 去掉均值，只保留块内起伏。", 10.4, ha="left")
    t(ax, 0.55, 5.48, "y_hat = B + sum_i [ w_i^L  P(R_i - B) + w_i^W  Q(R_i - B) ]", 12.5, True, ACCENT, ha="left")
    t(ax, 0.55, 5.05, "水平和波形各用一组非负权重。三条参照合计不超过 0.8，再乘 n / (n + 32)。", 10.4, ha="left")
    t(ax, 0.55, 4.65, "旧预测对账不足时，外层修正接近零，输出回到主预测 B。每个分量至少保留 20% 主预测。", 10.4, ha="left")
    t(ax, 0.55, 4.25, "因为 P 与 Q 正交，一块里的 MSE = 水平误差 + 波形误差。MAE 单独报告。", 10.4, ha="left")
    t(ax, 0.55, 3.85, "读出后再还原到原始单位，得到未来 H 步轨迹。", 10.4, ha="left")

    rounded(ax, 11.80, 3.55, 4.20, 3.10, PALE_GREEN, "#B7D4C8")
    t(ax, 13.90, 6.30, "6  最终预测", 12, True)
    t(ax, 13.90, 5.82, "未来 H 步轨迹", 13, True, ACCENT)
    t(ax, 13.90, 5.38, "ETT / Weather / Electricity / Traffic", 10)
    t(ax, 13.90, 5.04, "H = 96, 192, 336, 720", 10)
    t(ax, 13.90, 4.62, "PEMS03 / PEMS08", 10)
    t(ax, 13.90, 4.28, "H = 48", 10)
    t(ax, 13.90, 3.86, "每个起点一次发完，参数冻结", 10)

    arrow(ax, 11.40, 5.10, 11.80, 5.10)
    arrow(ax, 13.90, 7.20, 13.90, 6.65)

    rounded(ax, 0.35, 0.28, 15.65, 2.95, PALE)
    t(ax, 0.55, 2.92, "7  旧预测对账，只给后面的起点用", 12, True, ha="left")
    t(ax, 0.55, 2.50, "当前起点一次发出完整 H 步。这 H 步自己的真实答案不进入这一次预测。", 10.4, ha="left")
    t(ax, 0.55, 2.10, "滚到后续起点后，更早预测的真实值已经成为历史，才更新水平和波形统计，供这一次新预测使用。", 10.4, ha="left")
    t(ax, 0.55, 1.70, "整条旧预测要等它的 H 步真实值都成为历史，才进入选择器。每段登记起始、中间、末尾三个 12 步块。", 10.4, ha="left")
    t(ax, 0.55, 1.30, "当前起点最近窗口是 [t-96, t-1]，长期支路最多看到 t-97。预测值不写回真实历史。", 10.4, ha="left")
    t(ax, 0.55, 0.78, "虚线表示：对账只在后续起点回到状态。已经发出的预测不再改写。测试期间网络参数固定。", 10.4, color="#8A6A2F", ha="left")

    ax.annotate(
        "",
        xy=(4.95, 7.55),
        xytext=(4.95, 3.23),
        arrowprops=dict(arrowstyle="-|>", color="#8A6A2F", lw=1.45, linestyle=(0, (4, 3))),
    )
    ax.annotate(
        "",
        xy=(13.90, 3.55),
        xytext=(13.90, 3.23),
        arrowprops=dict(arrowstyle="-|>", color="#8A6A2F", lw=1.45, linestyle=(0, (4, 3))),
    )

    fig.tight_layout(pad=0.25)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(ROOT / f"EvoWorld_架构图.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rank_styles(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    styles = ["normal"] * len(values)
    best = values[order[0]]
    second = None
    for i in order:
        if values[i] > best + 1e-15:
            second = values[i]
            break
    for i, v in enumerate(values):
        if abs(v - best) <= 1e-15:
            styles[i] = "best"
        elif second is not None and abs(v - second) <= 1e-15:
            styles[i] = "second"
    return styles


def draw_results():
    rows = list(csv.DictReader(CSV.open(encoding="utf-8-sig")))
    models = [
        ("EvoWorld", "EvoWorld\n(Ours)"),
        ("ConDyGNet", "ConDyGNet\n(2026)"),
        ("TimeFilter", "TimeFilter\n(2025)"),
        ("DUET", "DUET\n(2025)"),
        ("SOFTS", "SOFTS\n(2024)"),
        ("Leddam", "Leddam\n(2024)"),
        ("iTransformer", "iTransformer\n(2024)"),
        ("PatchTST", "PatchTST\n(2023)"),
        ("DLinear", "DLinear\n(2023)"),
    ]

    n_rows = len(rows)
    left = 0.20
    ds_w = 1.28
    h_w = 0.78
    metric_w = 0.80
    col_w = metric_w * 2
    header_h = 0.72
    sub_h = 0.38
    row_h = 0.34
    title_h = 0.70
    footer_h = 1.35
    table_h = header_h + sub_h + n_rows * row_h
    fig_w = left + ds_w + h_w + 9 * col_w + 0.20
    fig_h = title_h + table_h + footer_h + 0.25

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    t(ax, left, fig_h - 0.32, "EvoWorld 与对照方法的逐长度结果", 16, True, ha="left")

    top = fig_h - title_h
    ax.add_patch(Rectangle((left, top - header_h - sub_h), ds_w + h_w, header_h + sub_h, facecolor="#F2F4F6", edgecolor="#C9D1D6", lw=0.6))
    t(ax, left + ds_w / 2, top - 0.40, "Dataset", 9, True)
    t(ax, left + ds_w + h_w / 2, top - 0.40, "Horizon", 9, True)

    x = left + ds_w + h_w
    for key, label in models:
        fc = "#EAF3EE" if key == "EvoWorld" else "#F7F8F9"
        ax.add_patch(Rectangle((x, top - header_h), col_w, header_h, facecolor=fc, edgecolor="#C9D1D6", lw=0.6))
        t(ax, x + col_w / 2, top - header_h / 2, label, 8.0, True)
        ax.add_patch(Rectangle((x, top - header_h - sub_h), metric_w, sub_h, facecolor=fc, edgecolor="#C9D1D6", lw=0.5))
        ax.add_patch(Rectangle((x + metric_w, top - header_h - sub_h), metric_w, sub_h, facecolor=fc, edgecolor="#C9D1D6", lw=0.5))
        t(ax, x + metric_w / 2, top - header_h - sub_h / 2, "MSE", 8)
        t(ax, x + metric_w * 1.5, top - header_h - sub_h / 2, "MAE", 8)
        x += col_w

    y = top - header_h - sub_h
    current_ds = None
    ds_count = 0

    def close_dataset(name, y_bottom, count):
        if name is None:
            return
        height = count * row_h
        ax.add_patch(Rectangle((left, y_bottom), ds_w, height, facecolor="#FBFCFD", edgecolor="#C9D1D6", lw=0.5))
        t(ax, left + ds_w / 2, y_bottom + height / 2, name, 8.2, True)

    for idx, r in enumerate(rows):
        ds = r["dataset"]
        if ds != current_ds:
            close_dataset(current_ds, y, ds_count)
            current_ds = ds
            ds_count = 0
        y -= row_h
        ds_count += 1
        bg = "#FFFFFF" if idx % 2 == 0 else "#F8FAFB"
        if r["H"] == "Avg." or ds in ("七组等权", "九组等权"):
            bg = "#F3F6F4"
        ax.add_patch(Rectangle((left + ds_w, y), h_w, row_h, facecolor=bg, edgecolor="#D5DDE2", lw=0.4))
        t(ax, left + ds_w + h_w / 2, y + row_h / 2, r["H"], 7.5)

        mse_vals = [float(r[f"{k}_MSE"]) for k, _ in models]
        mae_vals = [float(r[f"{k}_MAE"]) for k, _ in models]
        mse_style = rank_styles(mse_vals)
        mae_style = rank_styles(mae_vals)
        x = left + ds_w + h_w
        for j, _ in enumerate(models):
            for vals, styles, dx in ((mse_vals, mse_style, 0.0), (mae_vals, mae_style, metric_w)):
                ax.add_patch(Rectangle((x + dx, y), metric_w, row_h, facecolor=bg, edgecolor="#D5DDE2", lw=0.4))
                style = styles[j]
                color = INK
                bold = False
                if style == "best":
                    color = "#C00000"
                    bold = True
                elif style == "second":
                    color = "#0070C0"
                t(ax, x + dx + metric_w / 2, y + row_h / 2 + (0.02 if style == "second" else 0), f"{vals[j]:.4f}", 7.2, bold, color)
                if style == "second":
                    ax.plot([x + dx + 0.12, x + dx + metric_w - 0.12], [y + 0.07, y + 0.07], color="#0070C0", lw=0.7)
            x += col_w
    close_dataset(current_ds, y, ds_count)

    note_top = y - 0.18
    t(ax, left, note_top, "Best", 8.5, True, "#C00000", ha="left")
    t(ax, left + 0.55, note_top, "Second best", 8.5, False, "#0070C0", ha="left")
    ax.plot([left + 0.55, left + 1.55], [note_top - 0.08, note_top - 0.08], color="#0070C0", lw=0.8)
    t(ax, left + 1.75, note_top, "数值越低越好。排名按未舍入原值计算，并列共享同一名次。", 8.2, color=MUTED, ha="left")
    t(
        ax,
        left,
        note_top - 0.32,
        "七组：四个 ETT、Weather、Electricity、Traffic，各含 96/192/336/720。九组再加入 PEMS03、PEMS08 的 48 步。数据集等权。输入长度 96。",
        8.2,
        color=MUTED,
        ha="left",
    )
    t(
        ax,
        left,
        note_top - 0.62,
        "EvoWorld 取冻结主模型。对照方法沿用原横向表；ConDyGNet 的 PEMS03/08 为 2026-12-25 按相同起点复评。误差在训练段标准化尺度上计算。",
        8.2,
        color=MUTED,
        ha="left",
    )

    fig.tight_layout(pad=0.2)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(ROOT / f"EvoWorld_结果对比总表.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw_architecture()
    draw_results()
    print("wrote figures to", ROOT)
