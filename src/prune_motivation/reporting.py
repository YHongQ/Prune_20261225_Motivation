"""阶段三结果报告：Excel（含口径说明与公式）、文本摘要与 CSV 写出。"""
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .utils import save_json, write_csv

SUMMARY_COLUMNS = [
    "prune_ratio", "condition", "num_pairs",
    "endpoint_mean", "endpoint_std",
    "min_interior_acc_mean", "min_interior_acc_std", "min_interior_alpha_mean",
    "max_barrier_mean", "max_barrier_std", "max_barrier_alpha_mean",
    "endpoint_delta_vs_baseline", "min_interior_acc_delta_vs_baseline",
    "max_barrier_delta_vs_baseline",
]
PAIR_COLUMNS = [
    "prune_ratio", "condition", "seed_a", "seed_b",
    "acc_a", "acc_b", "endpoint_mean",
    "min_interior_acc", "min_interior_alpha", "max_barrier", "max_barrier_alpha",
    "endpoint_delta_vs_baseline", "min_interior_acc_delta_vs_baseline",
    "max_barrier_delta_vs_baseline",
]
ALPHA_COLUMNS = ["prune_ratio", "condition", "seed_a", "seed_b",
                 "alpha", "acc", "baseline", "barrier"]
OVERLAP_COLUMNS = ["prune_ratio", "condition", "seed_a", "seed_b",
                   "both", "only_a", "only_b", "xor", "none", "channels"]

FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
TITLE = Font(name="Arial", size=13, bold=True, color="1F4E78")
HEAD_FILL = PatternFill("solid", start_color="D9E1F2")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
NUM_FMT = "0.00000"
ALPHA_FMT = "0.0000"


def _style_header(ws, row: int, ncols: int) -> None:
    for col in range(1, ncols + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = BOLD
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER


def _autosize(ws, max_width: int = 56) -> None:
    for col in ws.columns:
        width = max((len(str(c.value or "")) for c in col), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(width + 3, 10), max_width)


def _write_table(ws, start_row: int, columns: Sequence[str], rows: Sequence[dict],
                 float_cols: Sequence[str] = (), alpha_cols: Sequence[str] = ()) -> int:
    for col, name in enumerate(columns, start=1):
        ws.cell(row=start_row, column=col, value=name)
    _style_header(ws, start_row, len(columns))
    for offset, row in enumerate(rows, start=1):
        excel_row = start_row + offset
        for col, name in enumerate(columns, start=1):
            cell = ws.cell(row=excel_row, column=col, value=row.get(name))
            cell.font = FONT
            cell.border = BORDER
            if name in alpha_cols:
                cell.number_format = ALPHA_FMT
            elif name in float_cols:
                cell.number_format = NUM_FMT
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
    _autosize(ws)
    return start_row + len(rows)


def build_excel_report(path: str, summary_rows: List[dict], pair_rows: List[dict],
                       alpha_rows: List[dict], overlap_rows: List[dict],
                       details: dict) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "口径说明"
    ws["A1"] = "逐种子剪枝掩码 × 准确率屏障：测量口径与操作步骤"
    ws["A1"].font = TITLE
    alphas = details["alphas"]
    notes = [
        ("实验任务", details.get("task", "")),
        ("配置文件", details.get("config", "")),
        ("随机种子", ", ".join(str(s) for s in details["seeds"])),
        ("模型对数量", str(len(details["pairs"])) + " 组（全部两两组合）"),
        ("剪枝率", ", ".join(f"{r:.2f}" for r in details["ratios"])),
        ("评分方法", details.get("score_method", "")),
        ("α 网格", f"共 {len(alphas)} 点：端点 0、1 + {len(alphas) - 2} 个严格内部点；"
                   f"内部点用于统计“最低插值准确率”与“最大屏障”"),
        ("条件说明 · baseline", "剪枝率 0 的未剪枝原始模型，作为所有剪枝率的共同基线"),
        ("条件说明 · discard", "按该种子自身的评分逐层剪除低分通道，生成层输出与消费层输入置零；"
                              "不同种子掩码一般不重叠"),
        ("条件说明 · merge", "不丢弃低分通道：先按同层校准激活余弦相似度将低分通道合并到自身模型"
                            "同层最相似保留通道（生产层按重要性分数加权平均，消费层贡献累加），"
                            "再在跨模型合并时按并集规则聚合"),
        ("异质掩码并集规则", "同一通道槽位：A、B 都保留→α·A+(1-α)·B；仅一者保留→直接取该者；"
                           "二者都未保留→相关参数全补 0"),
        ("端点准确率", "两端点模型准确率均值（跨全部种子对取均值与样本标准差）"),
        ("最低插值准确率", "15 个严格内部 α 中最低的插值模型准确率，并记录对应 α"),
        ("准确率屏障", "barrier(α) = clip(1 - acc(α) / (α·acc_A + (1-α)·acc_B), 0, 1)，"
                     "取 15 个内部 α 上的最大值；即相对端点线性基线的最大下降比例，"
                     "不是 1 - 最低准确率"),
        ("剪枝率 0 说明", "剪枝率 0 时 discard / merge 与 baseline 完全等价，三行数值相同；"
                        "用于与 r>0 的剪枝丢弃、剪枝合并做对照"),
        ("统计口径", "所有均值/标准差均基于全部两两模型对，标准差为样本标准差 ddof=1"),
        ("Excel 公式", "汇总表的相对变化列、逐 α 明细的 barrier 列与空缺重合统计的异质占比列"
                     "使用 Excel 公式，可由表格软件自动重算核对"),
    ]
    for row_index, (label, value) in enumerate(notes, start=3):
        ws.cell(row=row_index, column=1, value=label).font = BOLD
        ws.cell(row=row_index, column=2, value=value).font = FONT
        ws.cell(row=row_index, column=2).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 110

    float_cols = set(SUMMARY_COLUMNS) - {"prune_ratio", "condition", "num_pairs"}
    ws = wb.create_sheet("汇总表")
    last = _write_table(ws, 1, SUMMARY_COLUMNS, summary_rows, float_cols,
                        ("min_interior_alpha_mean", "max_barrier_alpha_mean"))
    baseline_row_by_ratio = {}
    for row_index, row in enumerate(summary_rows, start=2):
        ratio_key = round(float(row["prune_ratio"]), 6)
        baseline_row_by_ratio.setdefault(ratio_key, row_index)
        if row["condition"] == "baseline":
            baseline_row_by_ratio[ratio_key] = row_index
    for row_index, row in enumerate(summary_rows, start=2):
        base = baseline_row_by_ratio[round(float(row["prune_ratio"]), 6)]
        for col, src_col in ((12, "D"), (13, "F"), (14, "I")):
            cell = ws.cell(row=row_index, column=col)
            cell.value = f"={src_col}{row_index}-{src_col}{base}"
            cell.number_format = NUM_FMT

    ws = wb.create_sheet("逐对明细")
    pair_float = set(PAIR_COLUMNS) - {"prune_ratio", "condition", "seed_a", "seed_b"}
    _write_table(ws, 1, PAIR_COLUMNS, pair_rows, pair_float,
                 ("min_interior_alpha", "max_barrier_alpha"))

    ws = wb.create_sheet("逐α明细")
    last_alpha = _write_table(ws, 1, ALPHA_COLUMNS, alpha_rows,
                              ("acc", "baseline", "barrier"), ("alpha",))
    for row_index in range(2, last_alpha + 1):
        cell = ws.cell(row=row_index, column=8)
        cell.value = f"=MAX(0,1-F{row_index}/G{row_index})"
        cell.number_format = NUM_FMT

    ws = wb.create_sheet("空缺重合统计")
    overlap_excel_rows = [{k: v for k, v in row.items() if k != "ratio_tag"}
                          for row in overlap_rows]
    last_overlap = _write_table(ws, 1, OVERLAP_COLUMNS, overlap_excel_rows)
    ws.cell(row=1, column=11, value="xor_ratio")
    _style_header(ws, 1, 11)
    for row_index in range(2, last_overlap + 1):
        cell = ws.cell(row=row_index, column=11, value=f"=H{row_index}/J{row_index}")
        cell.font = FONT
        cell.border = BORDER
        cell.number_format = NUM_FMT
    _autosize(ws)

    wb.save(path)


def format_summary_text(summary_rows: List[dict], details: dict) -> str:
    lines = [
        "逐种子剪枝掩码 × 准确率屏障测量结果",
        f"任务={details.get('task', '')} | 种子={details['seeds']} "
        f"| 模型对={len(details['pairs'])} | α 点数={len(details['alphas'])} "
        f"（含 {len(details['alphas']) - 2} 个严格内部点）",
        "口径：barrier = max_α clip(1 - acc(α)/(α·acc_A+(1-α)·acc_B), 0, 1)；"
        "空缺并集：二者都有→插值，仅一者有→取该者，皆无→0。",
        "",
        f"{'剪枝率':>7} {'条件':>9} {'端点均值':>10} {'端点std':>9} "
        f"{'最低插值':>10} {'最低std':>9} {'屏障均值':>10} {'屏障std':>9} {'屏障Δ':>10}",
        "-" * 102,
    ]
    for row in summary_rows:
        lines.append(
            f"{row['prune_ratio']:>7.2f} {row['condition']:>9} "
            f"{row['endpoint_mean']:>10.5f} {row['endpoint_std']:>9.5f} "
            f"{row['min_interior_acc_mean']:>10.5f} {row['min_interior_acc_std']:>9.5f} "
            f"{row['max_barrier_mean']:>10.5f} {row['max_barrier_std']:>9.5f} "
            f"{row['max_barrier_delta_vs_baseline']:>+10.5f}"
        )
    return "\n".join(lines) + "\n"


def write_reports(barrier_dir: str, details: dict, summary_rows: List[dict],
                  pair_rows: List[dict], alpha_rows: List[dict],
                  overlap_rows: List[dict]) -> None:
    write_csv(f"{barrier_dir}/summary.csv", summary_rows)
    write_csv(f"{barrier_dir}/pairs.csv", pair_rows)
    write_csv(f"{barrier_dir}/alpha_details.csv", alpha_rows)
    write_csv(f"{barrier_dir}/mask_overlap.csv", overlap_rows)
    save_json(f"{barrier_dir}/details.json", details)
    text = format_summary_text(summary_rows, details)
    with open(f"{barrier_dir}/summary.txt", "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text, flush=True)
    build_excel_report(f"{barrier_dir}/summary.xlsx", summary_rows, pair_rows,
                       alpha_rows, overlap_rows, details)


def _coerce(value):
    if value is None or value == "":
        return value
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def rebuild_excel_report(barrier_dir: str) -> None:
    """基于已有 CSV 与 details.json 重建 Excel，无需重跑昂贵的屏障评估。"""
    directory = Path(barrier_dir)

    def read_csv(name: str) -> List[dict]:
        with (directory / name).open("r", encoding="utf-8-sig", newline="") as handle:
            return [{k: _coerce(v) for k, v in row.items()}
                    for row in csv.DictReader(handle)]

    with (directory / "details.json").open("r", encoding="utf-8") as handle:
        details = json.load(handle)
    build_excel_report(str(directory / "summary.xlsx"),
                       read_csv("summary.csv"), read_csv("pairs.csv"),
                       read_csv("alpha_details.csv"), read_csv("mask_overlap.csv"),
                       details)
