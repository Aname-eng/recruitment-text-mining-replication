"""Manual gold-standard accuracy evaluator for the two-stage text mining pipeline.

Supports two workflows for collaborators verifying replication accuracy:
1. Export a blind annotation sheet (hiding model predictions to avoid anchoring):
   python text_mining_pipeline/scripts/evaluate_accuracy.py --export-template

2. Score model predictions (Strategies A, B, C) against filled manual labels:
   python text_mining_pipeline/scripts/evaluate_accuracy.py \\
       --gold text_mining_pipeline/templates/manual_eval_template_36.csv \\
       --pred text_mining_pipeline/outputs/experiment_details_36.csv
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
VALID_LDS_LABELS = ("非常规劳动力", "常规劳动力")
EVAL_THRESHOLDS = (0.0, 0.70, 0.75, 0.80, 0.85)


def export_blind_template(pred_csv: Path, template_csv: Path) -> Path:
    """Create a blind manual-annotation CSV without model prediction columns."""
    df = pd.read_csv(pred_csv, encoding="utf-8-sig")
    keep_cols = [
        c
        for c in (
            "sample_id",
            "csrc_industry",
            "stock_abbr",
            "code6",
            "pub_year",
            "job_title",
            "job_desc",
        )
        if c in df.columns
    ]
    out_df = df[keep_cols].copy()
    out_df["gold_lds_group"] = ""
    out_df["gold_sub_major_code"] = ""
    out_df["gold_notes"] = ""
    template_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(template_csv, index=False, encoding="utf-8-sig")
    return template_csv


def compute_binary_lds_metrics(
    gold_labels: list[str],
    pred_labels: list[str],
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, and 2x2 confusion counts for LDS binary classes."""
    n = len(gold_labels)
    if n == 0:
        return {
            "n_evaluated": 0,
            "accuracy_pct": None,
            "macro_f1_pct": None,
            "non_routine_precision_pct": None,
            "non_routine_recall_pct": None,
            "non_routine_f1_pct": None,
            "routine_f1_pct": None,
            "tp_nr": 0,
            "fp_nr": 0,
            "fn_nr": 0,
            "tn_r": 0,
            "pred_unlisted_count": 0,
        }

    tp = fp = fn = tn = unlisted = 0
    correct = 0
    for g, p in zip(gold_labels, pred_labels, strict=True):
        if p == g:
            correct += 1
        if p not in VALID_LDS_LABELS:
            unlisted += 1
        if g == "非常规劳动力":
            if p == "非常规劳动力":
                tp += 1
            else:
                fn += 1
        elif g == "常规劳动力":
            if p == "常规劳动力":
                tn += 1
            elif p == "非常规劳动力":
                fp += 1

    nr_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    nr_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    nr_f1 = (2 * nr_prec * nr_rec / (nr_prec + nr_rec)) if (nr_prec + nr_rec) > 0 else 0.0

    r_fp = fn  # gold=NR predicted!=NR
    r_fn = sum(1 for g, p in zip(gold_labels, pred_labels, strict=True) if g == "常规劳动力" and p != "常规劳动力")
    r_prec = tn / (tn + r_fp) if (tn + r_fp) > 0 else 0.0
    r_rec = tn / (tn + r_fn) if (tn + r_fn) > 0 else 0.0
    r_f1 = (2 * r_prec * r_rec / (r_prec + r_rec)) if (r_prec + r_rec) > 0 else 0.0

    return {
        "n_evaluated": n,
        "accuracy_pct": round(100.0 * correct / n, 2),
        "macro_f1_pct": round(100.0 * 0.5 * (nr_f1 + r_f1), 2),
        "non_routine_precision_pct": round(100.0 * nr_prec, 2),
        "non_routine_recall_pct": round(100.0 * nr_rec, 2),
        "non_routine_f1_pct": round(100.0 * nr_f1, 2),
        "routine_f1_pct": round(100.0 * r_f1, 2),
        "tp_nr": tp,
        "fp_nr": fp,
        "fn_nr": fn,
        "tn_r": tn,
        "pred_unlisted_count": unlisted,
    }


def evaluate_predictions(gold_csv: Path, pred_csv: Path) -> dict[str, Any]:
    """Evaluate Strategies A, B, and C against filled manual gold labels."""
    gold_df = pd.read_csv(gold_csv, encoding="utf-8-sig")
    pred_df = pd.read_csv(pred_csv, encoding="utf-8-sig")

    gold_df["gold_lds_group"] = gold_df["gold_lds_group"].fillna("").astype(str).str.strip()
    gold_df["gold_sub_major_code"] = gold_df.get("gold_sub_major_code", "").fillna("").astype(str).str.strip()
    labeled = gold_df[gold_df["gold_lds_group"].isin(VALID_LDS_LABELS)].copy()
    if labeled.empty:
        raise ValueError(
            "No valid labels found in 'gold_lds_group'. "
            "Fill each row with '非常规劳动力' or '常规劳动力' before scoring."
        )

    merged = labeled[["sample_id", "gold_lds_group", "gold_sub_major_code"]].merge(
        pred_df, on="sample_id", how="inner"
    )
    n_total = len(merged)

    strategies_out: dict[str, Any] = {}
    error_cases: dict[str, list[dict[str, Any]]] = {}
    for key, title in (
        ("raw_baseline", "方案A：原始职位描述直配（无LLM）"),
        ("llm_rewrite_paper", "方案B：附表2原法（编号任务 vs 大典任务）"),
        ("title_plus_llm", "方案C：岗位名+任务 vs 职业名+大典任务"),
    ):
        by_threshold: dict[str, Any] = {}
        for thr in EVAL_THRESHOLDS:
            sub = merged[merged[f"{key}_sim"] >= thr]
            metrics = compute_binary_lds_metrics(
                sub["gold_lds_group"].tolist(),
                sub[f"{key}_lds_group"].astype(str).tolist(),
            )
            metrics["coverage_pct"] = round(100.0 * len(sub) / max(n_total, 1), 2)
            # Optional sub-major exact accuracy where gold_sub_major_code is filled
            sub_with_sm = sub[sub["gold_sub_major_code"] != ""]
            if not sub_with_sm.empty:
                sm_acc = float(
                    (
                        sub_with_sm["gold_sub_major_code"]
                        == sub_with_sm[f"{key}_sub_major_code"].astype(str).str.strip()
                    ).mean()
                )
                metrics["sub_major_exact_acc_pct"] = round(100.0 * sm_acc, 2)
            else:
                metrics["sub_major_exact_acc_pct"] = None
            lbl = "all" if thr == 0.0 else f"ge_{thr:.2f}"
            by_threshold[lbl] = metrics

        strategies_out[key] = {"title": title, "by_threshold": by_threshold}

        errs = merged[merged["gold_lds_group"] != merged[f"{key}_lds_group"]]
        error_cases[key] = [
            {
                "sample_id": int(r.sample_id),
                "job_title": str(r.job_title),
                "gold_lds_group": str(r.gold_lds_group),
                "pred_occ": f"{getattr(r, f'{key}_occ_code')} {getattr(r, f'{key}_occ_name')}",
                "pred_lds_group": str(getattr(r, f"{key}_lds_group")),
                "sim": float(getattr(r, f"{key}_sim")),
            }
            for r in errs.itertuples(index=False)
        ]

    return {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "gold_file": gold_csv.name,
        "pred_file": pred_csv.name,
        "total_labeled_samples": n_total,
        "gold_non_routine": int((merged["gold_lds_group"] == "非常规劳动力").sum()),
        "gold_routine": int((merged["gold_lds_group"] == "常规劳动力").sum()),
        "strategies": strategies_out,
        "error_cases": error_cases,
    }


def render_accuracy_html(report: dict[str, Any], out_html: Path) -> Path:
    """Render an independent HTML accuracy report from evaluation results."""
    rows_html: list[str] = []
    for key in ("raw_baseline", "llm_rewrite_paper", "title_plus_llm"):
        st = report["strategies"][key]
        m_all = st["by_threshold"]["all"]
        m_75 = st["by_threshold"]["ge_0.75"]
        m_80 = st["by_threshold"]["ge_0.80"]
        rows_html.append(
            f"<tr><td><strong>{html.escape(st['title'])}</strong></td>"
            f"<td class='num'>{m_all['accuracy_pct']}%</td>"
            f"<td class='num'>{m_all['macro_f1_pct']}%</td>"
            f"<td class='num'>{m_75['accuracy_pct']}%（覆盖 {m_75['coverage_pct']}%）</td>"
            f"<td class='num'><strong>{m_80['accuracy_pct']}%</strong>（覆盖 {m_80['coverage_pct']}%）</td>"
            f"<td class='num'>{m_all['tp_nr']} / {m_all['fp_nr']} / {m_all['fn_nr']} / {m_all['tn_r']}</td></tr>"
        )

    err_rows: list[str] = []
    for e in report["error_cases"]["llm_rewrite_paper"]:
        err_rows.append(
            f"<tr><td class='num'>{e['sample_id']}</td><td>{html.escape(e['job_title'])}</td>"
            f"<td>{html.escape(e['gold_lds_group'])}</td><td>{html.escape(e['pred_occ'])}</td>"
            f"<td>{html.escape(e['pred_lds_group'])}</td><td class='num'>{e['sim']:.4f}</td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8" />
<title>人工核验准确率评测报告</title>
<style>
  body {{ font-family: "Microsoft YaHei", sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
  .box {{ max-width: 1120px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 24px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
  th {{ background: #f1f5f9; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style></head><body>
<div class="box">
  <h1>人工核验准确率评测报告（LDS 二分口径）</h1>
  <p>样本总数：{report['total_labeled_samples']}（人工标注非常规 {report['gold_non_routine']} 条 / 常规 {report['gold_routine']} 条） | 评测时间：{report['evaluated_at']}</p>
  <h2>一、三策略准确率与阈值权衡汇总</h2>
  <table>
    <thead><tr><th>策略</th><th class="num">全量准确率</th><th class="num">全量 Macro-F1</th><th class="num">≥0.75 准确率（覆盖率）</th><th class="num">≥0.80 准确率（覆盖率）</th><th class="num">混淆矩阵 (TP/FP/FN/TN)</th></tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
  <h2>二、方案B（附表2原法）全量错分案例明细（共 {len(err_rows)} 条）</h2>
  <table>
    <thead><tr><th class="num">#</th><th>招聘岗位</th><th>人工标准答案</th><th>模型匹配职业</th><th>模型 LDS 预测</th><th class="num">相似度</th></tr></thead>
    <tbody>{"".join(err_rows) if err_rows else "<tr><td colspan='6'>无错分案例</td></tr>"}</tbody>
  </table>
</div></body></html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Export blind manual template or score accuracy.")
    parser.add_argument("--export-template", action="store_true", help="Generate blind annotation CSV.")
    parser.add_argument(
        "--pred",
        type=Path,
        default=PIPELINE_ROOT / "outputs" / "experiment_details_36.csv",
        help="Path to experiment_details_*.csv.",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=PIPELINE_ROOT / "templates" / "manual_eval_template_36.csv",
        help="Path to filled manual annotation CSV.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run template export or accuracy evaluation."""
    args = parse_args(argv)
    if args.export_template:
        out = export_blind_template(args.pred, args.gold)
        print(f"Exported blind annotation template -> {out}")
        return 0

    report = evaluate_predictions(args.gold, args.pred)
    out_json = PIPELINE_ROOT / "outputs" / "manual_accuracy_report.json"
    out_html = PIPELINE_ROOT / "outputs" / "人工核验准确率评测报告.html"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    render_accuracy_html(report, out_html)

    print(f"Evaluated {report['total_labeled_samples']} labeled samples.")
    for key in ("raw_baseline", "llm_rewrite_paper", "title_plus_llm"):
        st = report["strategies"][key]
        m_all = st["by_threshold"]["all"]
        m_80 = st["by_threshold"]["ge_0.80"]
        print(
            f"  {st['title']}: all_acc={m_all['accuracy_pct']}% (F1={m_all['macro_f1_pct']}%) | "
            f"ge_0.80_acc={m_80['accuracy_pct']}% (cov={m_80['coverage_pct']}%)"
        )
    print(f"Saved JSON -> {out_json}")
    print(f"Saved HTML -> {out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
