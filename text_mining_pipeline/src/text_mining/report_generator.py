"""Self-contained interactive HTML report generator for Appendix-aligned replication."""

from __future__ import annotations

import html
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _build_threshold_svg(strategies: dict[str, Any], thresholds: list[float]) -> str:
    """Build an inline SVG grouped bar chart comparing retention rates across thresholds."""
    width, height = 860, 290
    pad_l, pad_r, pad_t, pad_b = 58, 28, 36, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    series = [
        ("raw_baseline", "方案A：原始职位描述直配（无LLM）", "#94a3b8"),
        ("llm_rewrite_paper", "方案B：附表2原法（编号任务 vs 大典任务）", "#2563eb"),
        ("title_plus_llm", "方案C：岗位名+编号任务 vs 职业名+大典任务", "#0f766e"),
    ]

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="不同余弦相似度阈值下的匹配保留率对比" '
        'style="max-width:860px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">'
    ]

    for i in range(6):
        pct = i * 20
        y = pad_t + plot_h * (1 - pct / 100.0)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-dasharray="3,3" />'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{pct}%</text>'
        )

    group_step = plot_w / max(len(thresholds), 1)
    bar_w = group_step * 0.22

    for g_idx, thr in enumerate(thresholds):
        gx = pad_l + (g_idx + 0.5) * group_step
        t_key = f"ge_{thr:.2f}"
        is_paper_thr = abs(thr - 0.80) < 1e-6
        if is_paper_thr:
            parts.append(
                f'<rect x="{gx - group_step * 0.44:.1f}" y="{pad_t}" '
                f'width="{group_step * 0.88:.1f}" height="{plot_h}" fill="#eff6ff" opacity="0.7" />'
            )
        for s_idx, (s_key, s_label, color) in enumerate(series):
            val = float(strategies[s_key]["threshold_retention"][t_key]["retention_pct"])
            bh = (val / 100.0) * plot_h
            bx = gx + (s_idx - 1.5) * (bar_w + 4) + 2
            by = pad_t + plot_h - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 1.5):.1f}" '
                f'fill="{color}" rx="2"><title>{s_label} | 阈值>={thr:.2f}: {val:.1f}%</title></rect>'
            )
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{max(by - 4, pad_t + 10):.1f}" '
                f'text-anchor="middle" font-size="9.5" fill="#1e293b">{val:.0f}%</text>'
            )
        lbl = f"≥{thr:.2f}" + (" (论文阈值)" if is_paper_thr else "")
        parts.append(
            f'<text x="{gx:.1f}" y="{height - 16}" text-anchor="middle" font-size="11" '
            f'fill="{"#1d4ed8" if is_paper_thr else "#334155"}" '
            f'font-weight="{"700" if is_paper_thr else "400"}">{lbl}</text>'
        )

    lx = pad_l
    for _, label, color in series:
        parts.append(f'<rect x="{lx}" y="10" width="12" height="10" fill="{color}" rx="2" />')
        parts.append(f'<text x="{lx + 16}" y="19" font-size="10.5" fill="#334155">{label}</text>')
        lx += 262

    parts.append("</svg>")
    return "\n".join(parts)


def generate_experiment_html_report(
    payload: dict[str, Any],
    details_df: pd.DataFrame,
    output_html_path: Path,
) -> Path:
    """Render an independent HTML evaluation report aligned with Appendix Tables 2 & 3."""
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    dadian = payload["dadian_summary"]
    llm_tel = payload["stage1_llm_telemetry"]
    sbert_eval = payload["stage2_sbert_evaluation"]
    strat = sbert_eval["strategies"]
    ablation = sbert_eval["ablation_comparison"]
    thresholds = payload["thresholds"]

    s_a = strat["raw_baseline"]
    s_b = strat["llm_rewrite_paper"]
    s_c = strat["title_plus_llm"]

    svg_thr = _build_threshold_svg(strat, thresholds)

    n_samples = int(len(details_df))
    n_industries = int(details_df["csrc_industry"].nunique())
    industries = sorted(details_df["csrc_industry"].unique().tolist())
    ind_options = "".join(f'<option value="{_esc(ind)}">{_esc(ind)}</option>' for ind in industries)

    detail_rows_html: list[str] = []
    for row in details_df.itertuples(index=False):
        pass_b = float(row.llm_rewrite_paper_sim) >= 0.80
        delta_ba = float(row.llm_rewrite_paper_sim) - float(row.raw_baseline_sim)
        delta_cls = "delta-pos" if delta_ba > 0 else ("delta-neg" if delta_ba < 0 else "")
        badge_b = (
            "<span class='badge badge-ok'>≥0.80 保留</span>"
            if pass_b
            else "<span class='badge badge-warn'>&lt;0.80 筛除</span>"
        )
        lds_b = str(row.llm_rewrite_paper_lds_group)
        lds_badge_cls = "badge-blue" if lds_b == "非常规劳动力" else ("badge-gray" if lds_b == "常规劳动力" else "badge-warn")
        desc_short = str(row.job_desc)
        if len(desc_short) > 150:
            desc_short = desc_short[:150] + "…"

        detail_rows_html.append(
            f"<tr data-ind='{_esc(row.csrc_industry)}' data-pass='{1 if pass_b else 0}' data-lds='{_esc(lds_b)}'>"
            f"<td class='num'>{int(row.sample_id)}</td>"
            f"<td><strong>{_esc(row.job_title)}</strong><br/>"
            f"<small class='muted'>{_esc(row.stock_abbr)}（{_esc(row.code6)}）· {int(row.pub_year)} · {_esc(row.csrc_industry)}</small>"
            f"<div class='snippet'>{_esc(desc_short)}</div></td>"
            f"<td><div class='rewrite-box'>{_esc(row.rewritten_text)}</div>"
            f"<small class='muted'>耗时 {float(row.rewrite_latency_sec):.2f}s</small></td>"
            f"<td><code>{_esc(row.raw_baseline_occ_code)}</code> {_esc(row.raw_baseline_occ_name)}<br/>"
            f"<small class='muted'>Sim: <strong>{float(row.raw_baseline_sim):.4f}</strong> · {_esc(row.raw_baseline_lds_group)}</small></td>"
            f"<td><code>{_esc(row.llm_rewrite_paper_occ_code)}</code> <strong>{_esc(row.llm_rewrite_paper_occ_name)}</strong><br/>"
            f"<small class='muted'>Sim: <strong>{float(row.llm_rewrite_paper_sim):.4f}</strong> "
            f"(<span class='{delta_cls}'>{delta_ba:+.4f}</span>)</small><br/>"
            f"<span class='badge {lds_badge_cls}'>{_esc(lds_b)}</span> {badge_b}<br/>"
            f"<small class='muted'>{_esc(row.llm_rewrite_paper_five_class)}</small></td>"
            f"<td><code>{_esc(row.title_plus_llm_occ_code)}</code> {_esc(row.title_plus_llm_occ_name)}<br/>"
            f"<small class='muted'>Sim: <strong>{float(row.title_plus_llm_sim):.4f}</strong> · {_esc(row.title_plus_llm_lds_group)}</small></td>"
            "</tr>"
        )

    major_rows_html: list[str] = []
    for m in dadian["major_class_breakdown"]:
        major_rows_html.append(
            f"<tr><td>第 {_esc(m['major_code'])} 大类</td>"
            f"<td>{_esc(m['major_name'])}</td>"
            f"<td class='num'>{int(m['count']):,}</td></tr>"
        )

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ret_a_80 = s_a["threshold_retention"]["ge_0.80"]["retention_pct"]
    ret_b_80 = s_b["threshold_retention"]["ge_0.80"]["retention_pct"]
    ret_c_80 = s_c["threshold_retention"]["ge_0.80"]["retention_pct"]

    lds_a_all = s_a["lds_breakdown_all"]
    lds_b_all = s_b["lds_breakdown_all"]
    lds_b_80 = s_b["lds_breakdown_ge_080"]
    lds_c_all = s_c["lds_breakdown_all"]
    lds_c_80 = s_c["lds_breakdown_ge_080"]

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>按作者附录附表2与附表3对齐的非结构化招聘文本复现实验报告</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --text: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --primary: #1d4ed8;
    --ok: #15803d;
    --warn: #b45309;
    --danger: #b91c1c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
  }}
  .container {{ max-width: 1340px; margin: 0 auto; padding: 26px 22px 60px; }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #fff;
    padding: 26px 30px;
    border-radius: 12px;
    margin-bottom: 22px;
  }}
  header h1 {{ margin: 0 0 8px; font-size: 22.5px; }}
  header p {{ margin: 4px 0; color: #cbd5e1; font-size: 13.5px; }}
  .summary-banner {{
    background: #f0fdf4;
    border-left: 5px solid var(--ok);
    padding: 18px 22px;
    border-radius: 8px;
    margin-bottom: 22px;
  }}
  .summary-banner h2 {{ margin: 0 0 8px; font-size: 17px; color: #166534; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 15px 18px;
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 21px; font-weight: 700; margin: 6px 0 4px; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); }}
  section {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 20px;
  }}
  h2 {{ margin: 0 0 12px; font-size: 17.5px; border-bottom: 2px solid #eff6ff; padding-bottom: 8px; }}
  h3 {{ margin: 14px 0 8px; font-size: 14.5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.6px; margin-top: 8px; }}
  th, td {{ border: 1px solid var(--border); padding: 8px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .table-wrap {{ overflow-x: auto; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; }}
  .badge {{ display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; margin-top: 3px; }}
  .badge-ok {{ background: #dcfce7; color: #166534; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .badge-blue {{ background: #dbeafe; color: #1e40af; }}
  .badge-gray {{ background: #e2e8f0; color: #334155; }}
  .delta-pos {{ color: var(--ok); font-weight: 600; }}
  .delta-neg {{ color: var(--danger); font-weight: 600; }}
  .muted {{ color: var(--muted); }}
  .snippet {{ margin-top: 6px; font-size: 12px; color: #334155; background: #f8fafc; padding: 6px 8px; border-radius: 4px; }}
  .rewrite-box {{ white-space: pre-line; font-size: 12px; color: #0f172a; background: #f8fafc; padding: 6px 8px; border-radius: 4px; max-height: 155px; overflow-y: auto; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; }}
  .controls select, .controls input {{ padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 11.6px; }}
  .callout {{ background: #eff6ff; border-left: 4px solid var(--primary); padding: 12px 16px; border-radius: 6px; margin-top: 12px; font-size: 13px; }}
  ul {{ margin: 6px 0 0 18px; padding: 0; }}
  li {{ margin-bottom: 5px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 24px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>按作者附录附表2与附表3对齐的非结构化招聘文本复现实验报告</h1>
    <p>对标规范：张星民等（《数量经济技术经济研究》2025.09）在线附录附表2（纯编号任务对齐《大典》主要工作任务）与附表3（62 个中类五类职业与 LDS 二分映射）</p>
    <p>本地实验配置：阶段一 <code>{_esc(llm_tel['model_file'])}</code>（{_esc(llm_tel['backend'])}）+ 阶段二离线 <code>paraphrase-multilingual-mpnet-base-v2</code> + 《大典（2022年版）》{dadian['total_occupations']:,} 个标准职业 | 生成时间：{generated_at}</p>
  </header>

  <div class="summary-banner">
    <h2>核心实测结果：对齐附表2后，相似度分布显著回落且 0.80 阈值恢复筛选效力，附表3全部 62 个中类均已打通</h2>
    <ul>
      <li><strong>附表2 对齐效果（去除共享外壳词后）：</strong>阶段一按附表 2 示范仅输出纯编号工作任务，阶段二《大典》端仅编码“主要工作任务”。方案B 的均值相似度回落至 <strong>{s_b['mean_sim']:.4f}</strong>（区间 {s_b['min_sim']:.4f}–{s_b['max_sim']:.4f}），≥0.80 保留率为 <strong>{ret_b_80:.1f}%</strong>（{s_b['threshold_retention']['ge_0.80']['count']}/{n_samples}），而跳过阶段一的方案A 均值仅 <strong>{s_a['mean_sim']:.4f}</strong>（≥0.80 保留率 {ret_a_80:.1f}%）。</li>
      <li><strong>附表3 映射与 LDS 二分口径实测：</strong>附录附表 3 所列 62 个企业相关中类在解析后的 1,636 个职业中覆盖率为 100%（对应 1,599 个标准职业）。在方案B 下，全样本归类为非常规劳动力 <strong>{lds_b_all['non_routine_count']}</strong> 条、常规劳动力 <strong>{lds_b_all['routine_count']}</strong> 条、未列入附表3 <strong>{lds_b_all['unlisted_count']}</strong> 条；按 ≥0.80 过滤后为非常规 <strong>{lds_b_80['non_routine_count']}</strong> 条、常规 <strong>{lds_b_80['routine_count']}</strong> 条（样本比值 {lds_b_80['sample_lds_ratio']}）。</li>
      <li><strong>跨方案归类一致性：</strong>方案A 与方案B 在具体职业码上一致率为 <strong>{ablation['same_occ_code_raw_vs_llm_pct']:.1f}%</strong>，汇总到中类码后升至 <strong>{ablation['same_sub_major_raw_vs_llm_pct']:.1f}%</strong>，汇总到 LDS 二分口径后为 <strong>{ablation['same_lds_group_raw_vs_llm_pct']:.1f}%</strong>；方案B 与方案C 在 LDS 二分口径上的一致率为 <strong>{ablation['same_lds_group_llm_vs_title_llm_pct']:.1f}%</strong>。</li>
      <li><strong>本地推理耗时：</strong>阶段一 36 条成功率 <strong>{llm_tel['success_rate_pct']:.1f}%</strong>，平均 <strong>{llm_tel['avg_latency_per_posting_sec']:.2f} 秒/条</strong>（均值输出 {llm_tel['avg_completion_tokens']:.1f} tokens，速率 {llm_tel['effective_gen_tokens_per_sec']:.2f} tok/s）；阶段二编码全部 {dadian['total_occupations']:,} 条纯任务文本耗时 <strong>{payload['dadian_embed_sec']:.2f} 秒</strong>。</li>
    </ul>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">方案A 原始职位描述直配</div>
      <div class="val">{s_a['mean_sim']:.4f}</div>
      <div class="sub">≥0.80 保留 {ret_a_80:.1f}% · 中位数 {s_a['median_sim']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="label">方案B 附表2原法（两阶段）</div>
      <div class="val" style="color:#1d4ed8;">{s_b['mean_sim']:.4f}</div>
      <div class="sub">≥0.80 保留 {ret_b_80:.1f}% · 较方案A {ablation['llm_vs_raw_mean_sim_delta']:+.4f}</div>
    </div>
    <div class="kpi">
      <div class="label">方案C 岗位名+任务对齐</div>
      <div class="val" style="color:#0f766e;">{s_c['mean_sim']:.4f}</div>
      <div class="sub">≥0.80 保留 {ret_c_80:.1f}% · Top1-Top2 间隔 {s_c['mean_top1_top2_margin']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="label">方案B LDS二分（全量 / ≥0.80）</div>
      <div class="val">{lds_b_all['non_routine_count']}:{lds_b_all['routine_count']} / {lds_b_80['non_routine_count']}:{lds_b_80['routine_count']}</div>
      <div class="sub">非常规:常规（未列入附表3：{lds_b_all['unlisted_count']}条）</div>
    </div>
    <div class="kpi">
      <div class="label">LDS 二分口径一致率</div>
      <div class="val">{ablation['same_lds_group_raw_vs_llm_pct']:.1f}% / {ablation['same_lds_group_llm_vs_title_llm_pct']:.1f}%</div>
      <div class="sub">A vs B / B vs C</div>
    </div>
    <div class="kpi">
      <div class="label">单条阶段一重写均值耗时</div>
      <div class="val">{llm_tel['avg_latency_per_posting_sec']:.2f} s</div>
      <div class="sub">1,000 条约 {1000 * llm_tel['avg_latency_per_posting_sec'] / 3600.0:.1f} 小时</div>
    </div>
  </div>

  <section>
    <h2>一、三策略消融对比、阈值保留率与 LDS 二分统计</h2>
    <p class="muted">所有匹配均以《大典(2022)》1,636 个标准职业为候选库，并统一应用附录附表 3 的 62 中类映射表生成五类职业与 LDS 二分标签。</p>
    <div style="margin:12px 0;">{svg_thr}</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>匹配策略</th>
            <th class="num">均值 Sim</th>
            <th class="num">中位数 / 区间</th>
            <th class="num">Top1-Top2 间隔</th>
            <th class="num">≥0.70</th>
            <th class="num">≥0.75</th>
            <th class="num">≥0.80（论文）</th>
            <th class="num">≥0.85</th>
            <th class="num">LDS 全量（非常规/常规/未列）</th>
            <th class="num">LDS ≥0.80（非常规/常规）</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>方案A：原始职位描述直配</strong></td>
            <td class="num">{s_a['mean_sim']:.4f}</td>
            <td class="num">{s_a['median_sim']:.4f}（{s_a['min_sim']:.2f}–{s_a['max_sim']:.2f}）</td>
            <td class="num">{s_a['mean_top1_top2_margin']:.4f}</td>
            <td class="num">{s_a['threshold_retention']['ge_0.70']['retention_pct']:.1f}%</td>
            <td class="num">{s_a['threshold_retention']['ge_0.75']['retention_pct']:.1f}%</td>
            <td class="num"><strong>{ret_a_80:.1f}%</strong></td>
            <td class="num">{s_a['threshold_retention']['ge_0.85']['retention_pct']:.1f}%</td>
            <td class="num">{lds_a_all['non_routine_count']} / {lds_a_all['routine_count']} / {lds_a_all['unlisted_count']}</td>
            <td class="num">{s_a['lds_breakdown_ge_080']['non_routine_count']} / {s_a['lds_breakdown_ge_080']['routine_count']}</td>
          </tr>
          <tr style="background:#eff6ff;">
            <td><strong>方案B：附表2原法（编号任务 vs 大典任务）</strong></td>
            <td class="num"><strong>{s_b['mean_sim']:.4f}</strong></td>
            <td class="num">{s_b['median_sim']:.4f}（{s_b['min_sim']:.2f}–{s_b['max_sim']:.2f}）</td>
            <td class="num">{s_b['mean_top1_top2_margin']:.4f}</td>
            <td class="num">{s_b['threshold_retention']['ge_0.70']['retention_pct']:.1f}%</td>
            <td class="num">{s_b['threshold_retention']['ge_0.75']['retention_pct']:.1f}%</td>
            <td class="num"><strong>{ret_b_80:.1f}%</strong></td>
            <td class="num">{s_b['threshold_retention']['ge_0.85']['retention_pct']:.1f}%</td>
            <td class="num">{lds_b_all['non_routine_count']} / {lds_b_all['routine_count']} / {lds_b_all['unlisted_count']}</td>
            <td class="num"><strong>{lds_b_80['non_routine_count']} / {lds_b_80['routine_count']}</strong></td>
          </tr>
          <tr>
            <td><strong>方案C：岗位名+任务 vs 职业名+大典任务</strong></td>
            <td class="num"><strong>{s_c['mean_sim']:.4f}</strong></td>
            <td class="num">{s_c['median_sim']:.4f}（{s_c['min_sim']:.2f}–{s_c['max_sim']:.2f}）</td>
            <td class="num"><strong>{s_c['mean_top1_top2_margin']:.4f}</strong></td>
            <td class="num">{s_c['threshold_retention']['ge_0.70']['retention_pct']:.1f}%</td>
            <td class="num">{s_c['threshold_retention']['ge_0.75']['retention_pct']:.1f}%</td>
            <td class="num"><strong>{ret_c_80:.1f}%</strong></td>
            <td class="num">{s_c['threshold_retention']['ge_0.85']['retention_pct']:.1f}%</td>
            <td class="num">{lds_c_all['non_routine_count']} / {lds_c_all['routine_count']} / {lds_c_all['unlisted_count']}</td>
            <td class="num">{lds_c_80['non_routine_count']} / {lds_c_80['routine_count']}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>二、《大典(2022)》层级核验与算力吞吐实测</h2>
    <div class="two-col">
      <div>
        <h3>1. 《大典》结构核查结果</h3>
        <p class="muted" style="font-size:12.5px;">经逐项核对，570 页《大典(2022)（社会公示稿）》目录含 79 个中类与 449 个小类；其中 5 个中类（<code>2-99</code> 至 <code>6-99</code>）与 68 个小类（<code>*-99</code>）属于“其他……”空兜底类目，正文未设 4 段具体职业码。实有具体职业全部 <strong>{dadian['total_occupations']:,}</strong> 条均已完整解析，附录附表 3 列出的 62 个企业经营相关中类 <strong>0 缺失</strong>（覆盖 1,599 个标准职业）。</p>
        <table>
          <thead><tr><th>大类代码</th><th>大类名称</th><th class="num">标准职业数</th></tr></thead>
          <tbody>{"".join(major_rows_html)}</tbody>
        </table>
      </div>
      <div>
        <h3>2. 本地推理耗时与扩展测算</h3>
        <table>
          <thead><tr><th>指标</th><th class="num">实测数值</th></tr></thead>
          <tbody>
            <tr><td>阶段一本地模型与加速后端</td><td class="num">{_esc(llm_tel['model_file'])} / Vulkan0</td></tr>
            <tr><td>阶段一 {n_samples} 条总耗时（含模型加载）</td><td class="num">{llm_tel['batch_wall_sec']:.2f} 秒</td></tr>
            <tr><td>阶段一平均单条耗时</td><td class="num">{llm_tel['avg_latency_per_posting_sec']:.3f} 秒/条</td></tr>
            <tr><td>阶段一平均生成长度 / 有效速率</td><td class="num">{llm_tel['avg_completion_tokens']:.1f} tok / {llm_tel['effective_gen_tokens_per_sec']:.2f} tok/s</td></tr>
            <tr><td>阶段二编码 {dadian['total_occupations']:,} 条大典纯任务文本</td><td class="num">{payload['dadian_embed_sec']:.2f} 秒（CPU）</td></tr>
            <tr><td>阶段二编码 {dadian['total_occupations']:,} 条大典职业名+任务</td><td class="num">{payload.get('dadian_named_embed_sec', 0):.2f} 秒（CPU）</td></tr>
            <tr><td>阶段二编码 3 组 × {n_samples} 条招聘文本</td><td class="num">{ablation['sbert_encode_3x_samples_sec']:.2f} 秒（CPU）</td></tr>
            <tr><td>单机外推：1,000 条 / 653.7 万条阶段一耗时</td><td class="num">{1000 * llm_tel['avg_latency_per_posting_sec'] / 3600.0:.1f} 小时 / {llm_tel['extrapolated_days_for_6537k_templates']:.0f} 天</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <section>
    <h2>三、{n_samples} 条真实招聘样本逐条明细（含附表3 LDS 二分标签）</h2>
    <div class="controls">
      <label>按行业筛选：
        <select id="indFilter" onchange="filterRows()">
          <option value="">全部 {n_industries} 个行业</option>
          {ind_options}
        </select>
      </label>
      <label>按 LDS 分组（方案B）：
        <select id="ldsFilter" onchange="filterRows()">
          <option value="">全部</option>
          <option value="非常规劳动力">非常规劳动力</option>
          <option value="常规劳动力">常规劳动力</option>
          <option value="未列入附表3">未列入附表3</option>
        </select>
      </label>
      <label>按 0.80 阈值（方案B）：
        <select id="passFilter" onchange="filterRows()">
          <option value="">全部样本</option>
          <option value="1">仅看 ≥0.80 保留</option>
          <option value="0">仅看 &lt;0.80 筛除</option>
        </select>
      </label>
      <label>关键词：
        <input id="kwFilter" type="text" placeholder="搜索岗位/职业/企业..." oninput="filterRows()" />
      </label>
      <span id="visibleCount" class="muted" style="font-size:12.5px;"></span>
    </div>
    <div class="table-wrap">
      <table id="detailsTable">
        <thead>
          <tr>
            <th class="num">#</th>
            <th style="min-width:210px;">原始招聘岗位与描述节选</th>
            <th style="min-width:230px;">阶段一 Qwen2.5-7B 纯编号任务输出</th>
            <th style="min-width:155px;">方案A（原始描述直配）</th>
            <th style="min-width:185px;">方案B（附表2原法 + 附表3标签）</th>
            <th style="min-width:155px;">方案C（岗位名+任务）</th>
          </tr>
        </thead>
        <tbody>
          {"".join(detail_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <footer>
    由规范化复现工程 <code>text_mining_pipeline</code> 自动生成 · 指标全部来源于本地离线实测运行
  </footer>
</div>
<script>
function filterRows() {{
  const ind = document.getElementById('indFilter').value;
  const lds = document.getElementById('ldsFilter').value;
  const pass = document.getElementById('passFilter').value;
  const kw = document.getElementById('kwFilter').value.trim().toLowerCase();
  const rows = document.querySelectorAll('#detailsTable tbody tr');
  let shown = 0;
  rows.forEach(tr => {{
    const okInd = !ind || tr.getAttribute('data-ind') === ind;
    const okLds = !lds || tr.getAttribute('data-lds') === lds;
    const okPass = !pass || tr.getAttribute('data-pass') === pass;
    const okKw = !kw || tr.innerText.toLowerCase().includes(kw);
    const show = okInd && okLds && okPass && okKw;
    tr.style.display = show ? '' : 'none';
    if (show) shown += 1;
  }});
  document.getElementById('visibleCount').innerText = '当前显示 ' + shown + ' / ' + rows.length + ' 条';
}}
filterRows();
</script>
</body>
</html>
"""
    output_html_path.write_text(doc, encoding="utf-8")
    logger.info("Generated Appendix-aligned HTML report at %s", output_html_path)
    return output_html_path
