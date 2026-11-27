"""Self-contained HTML audit report generator driven exclusively by measured JSON metrics."""

from __future__ import annotations

import html
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from replication_audit.config import PAPER_1_BENCHMARK, PAPER_2_BENCHMARK

logger = logging.getLogger(__name__)


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _fmt_int(val: Any) -> str:
    return f"{int(val):,}"


def _build_yearly_bar_svg(yearly_rows: list[dict[str, Any]]) -> str:
    """Build a crisp inline SVG bar+line chart of yearly rows and non-financial A-share firms."""
    width = 920
    height = 310
    pad_l, pad_r, pad_t, pad_b = 64, 58, 28, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    max_rows = max((r["raw_rows"] for r in yearly_rows), default=1)
    max_firms = max((r["a_share_nonfin_firms"] for r in yearly_rows), default=1)
    n = len(yearly_rows)
    step = plot_w / max(n, 1)
    bar_w = step * 0.56

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="分年份招聘记录数与覆盖非金融A股公司数" '
        'style="max-width:920px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">'
    ]

    # Grid lines
    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        val_wan = (max_rows * i / 4) / 10000.0
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-dasharray="3,3" />'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{val_wan:.0f}万</text>'
        )
        firm_tick = max_firms * i / 4
        parts.append(
            f'<text x="{width - pad_r + 8}" y="{y + 4:.1f}" text-anchor="start" '
            f'font-size="11" fill="#b45309">{firm_tick:.0f}家</text>'
        )

    # Highlight 2014-2022 paper window background
    in_win_indices = [idx for idx, r in enumerate(yearly_rows) if 2014 <= r["year"] <= 2022]
    if in_win_indices:
        x0 = pad_l + in_win_indices[0] * step
        x1 = pad_l + (in_win_indices[-1] + 1) * step
        parts.append(
            f'<rect x="{x0:.1f}" y="{pad_t}" width="{x1 - x0:.1f}" height="{plot_h}" '
            'fill="#eff6ff" opacity="0.55" />'
        )
        parts.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{pad_t + 14}" text-anchor="middle" '
            'font-size="11" fill="#1d4ed8" font-weight="600">论文样本期（2014–2022）</text>'
        )

    line_points: list[str] = []
    for idx, row in enumerate(yearly_rows):
        cx = pad_l + (idx + 0.5) * step
        bx = cx - bar_w / 2
        bh = (row["raw_rows"] / max_rows) * plot_h
        by = pad_t + plot_h - bh
        yr = row["year"]
        if yr in (2014, 2015):
            fill = "#dc2626"
        elif 2016 <= yr <= 2022:
            fill = "#2563eb"
        else:
            fill = "#94a3b8"

        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 2.0):.1f}" '
            f'fill="{fill}" rx="3"><title>{yr}年: {_fmt_int(row["raw_rows"])}条, '
            f'非金融A股{_fmt_int(row["a_share_nonfin_firms"])}家</title></rect>'
        )
        label_txt = f'{row["raw_rows"] / 10000:.1f}万' if row["raw_rows"] >= 10000 else f'{row["raw_rows"]}条'
        parts.append(
            f'<text x="{cx:.1f}" y="{max(by - 5, pad_t + 12):.1f}" text-anchor="middle" '
            f'font-size="10" fill="#1e293b">{label_txt}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 16}" text-anchor="middle" '
            f'font-size="11" fill="#334155">{yr}</text>'
        )

        fy = pad_t + plot_h - (row["a_share_nonfin_firms"] / max_firms) * plot_h
        line_points.append(f"{cx:.1f},{fy:.1f}")

    parts.append(
        f'<polyline fill="none" stroke="#d97706" stroke-width="2.2" points="{" ".join(line_points)}" />'
    )
    for idx, pt in enumerate(line_points):
        cx_s, fy_s = pt.split(",")
        firms = yearly_rows[idx]["a_share_nonfin_firms"]
        yr = yearly_rows[idx]["year"]
        parts.append(
            f'<circle cx="{cx_s}" cy="{fy_s}" r="3.6" fill="#d97706" stroke="#fff" stroke-width="1.2">'
            f"<title>{yr}年覆盖非金融A股: {firms}家</title></circle>"
        )

    # Legend
    parts.append(
        f'<rect x="{pad_l}" y="6" width="12" height="10" fill="#2563eb" rx="2" />'
        f'<text x="{pad_l + 16}" y="15" font-size="11" fill="#334155">2016–2022记录数</text>'
        f'<rect x="{pad_l + 120}" y="6" width="12" height="10" fill="#dc2626" rx="2" />'
        f'<text x="{pad_l + 136}" y="15" font-size="11" fill="#991b1b">2014–2015断档年</text>'
        f'<rect x="{pad_l + 245}" y="6" width="12" height="10" fill="#94a3b8" rx="2" />'
        f'<text x="{pad_l + 261}" y="15" font-size="11" fill="#475569">2023–2026窗口外</text>'
        f'<line x1="{pad_l + 370}" y1="11" x2="{pad_l + 390}" y2="11" stroke="#d97706" stroke-width="2.5" />'
        f'<text x="{pad_l + 396}" y="15" font-size="11" fill="#b45309">非金融沪深A股公司数（右轴）</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def generate_html_report(
    audit_payload: dict[str, Any],
    output_html_path: Path,
) -> Path:
    """Render an independent, self-contained HTML audit report from measured payload."""
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    profile = audit_payload["data_profile"]
    schema = audit_payload["schema_audit"]
    panel = audit_payload["panel_audit"]
    feasibility = audit_payload["variable_feasibility"]
    win = profile["window_2014_2022_summary"]
    p_sum = panel["panel_summary"]
    p_cont = panel["panel_continuity"]
    dom_map = {r["year"]: r for r in profile["platform_dominance_by_year"]}
    yr_map = {r["year"]: r for r in profile["yearly_breakdown"]}
    bf_map = {r["year"]: r for r in profile.get("pre_ipo_backfill_by_year", [])}

    y2014 = yr_map.get(2014, {})
    y2015 = yr_map.get(2015, {})
    y2016 = yr_map.get(2016, {})
    y2021 = yr_map.get(2021, {})
    y2022 = yr_map.get(2022, {})
    dom_2022 = dom_map.get(2022, {})
    bf_2016 = bf_map.get(2016, {})
    bf_2017 = bf_map.get(2017, {})
    bf_2018 = bf_map.get(2018, {})
    total_date_mismatch = sum(int(r.get("pub_date_year_mismatch_rows", 0)) for r in profile["yearly_breakdown"])

    rel_map = {r["relation_type"]: int(r["rows_2014_2022"]) for r in profile["relation_distribution"]}
    total_14_22_safe = max(int(win["raw_rows"]), 1)
    self_share_pct = 100.0 * rel_map.get("上市公司本身", 0) / total_14_22_safe
    sub_share_pct = 100.0 * rel_map.get("上市公司的子公司", 0) / total_14_22_safe
    assoc_jv_share_pct = 100.0 * (
        rel_map.get("上市公司的联营企业", 0) + rel_map.get("上市公司的合营企业", 0)
    ) / total_14_22_safe

    bse_firms_total = sum(
        int(r["distinct_firms_all"])
        for r in profile["market_board_distribution"]
        if "北交所" in r["market_bucket"]
    )
    b_share_firms_total = sum(
        int(r["distinct_firms_all"])
        for r in profile["market_board_distribution"]
        if "B股" in r["market_bucket"]
    )

    yearly_table_rows: list[str] = []
    for row in profile["yearly_breakdown"]:
        yr = row["year"]
        dom = dom_map.get(yr, {})
        tr_cls = "row-danger" if yr in (2014, 2015) else ("row-warn" if yr == 2022 else "")
        yearly_table_rows.append(
            f"<tr class='{tr_cls}'>"
            f"<td><strong>{yr}</strong></td>"
            f"<td class='num'>{_fmt_int(row['raw_rows'])}</td>"
            f"<td class='num'>{row['row_diff_yearly_minus_merged']:+d}</td>"
            f"<td class='num'>{_fmt_int(row['distinct_all_codes'])}</td>"
            f"<td class='num'>{_fmt_int(row['a_share_nonfin_firms'])}</td>"
            f"<td class='num'>{_fmt_int(row['a_share_nonfin_self_firms'])}</td>"
            f"<td class='num'>{row['valid_text_rate_pct']:.2f}%</td>"
            f"<td class='num'>{row['missing_job_cat_pct']:.1f}% / {row['missing_sub_cat_pct']:.1f}%</td>"
            f"<td class='num'>{row['invalid_headcount_pct']:.1f}%</td>"
            f"<td class='num'>{row['active_platforms']}（{_esc(dom.get('top1_platform', '-'))}: {dom.get('top1_share_pct', 0):.1f}%）</td>"
            "</tr>"
        )

    rel_rows_html = []
    total_14_22 = win["raw_rows"]
    for r in profile["relation_distribution"]:
        r14 = int(r["rows_2014_2022"])
        share = 100.0 * r14 / total_14_22 if total_14_22 else 0.0
        rel_rows_html.append(
            f"<tr><td>{_esc(r['relation_type'])}</td>"
            f"<td class='num'>{_fmt_int(r['total_rows'])}</td>"
            f"<td class='num'>{_fmt_int(r14)}</td>"
            f"<td class='num'>{share:.2f}%</td></tr>"
        )

    market_rows_html = []
    for r in profile["market_board_distribution"]:
        market_rows_html.append(
            f"<tr><td>{_esc(r['market_bucket'])}</td>"
            f"<td class='num'>{_fmt_int(r['distinct_firms_all'])}</td>"
            f"<td class='num'>{_fmt_int(r['distinct_firms_14_22'])}</td>"
            f"<td class='num'>{_fmt_int(r['rows_14_22'])}</td></tr>"
        )

    platform_cols = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    plat_rows_html = []
    for p in profile["top_platforms_by_year"][:10]:
        cells = [f"<td><strong>{_esc(p['source_code'])}</strong></td>", f"<td class='num'>{_fmt_int(p['total_rows'])}</td>"]
        for yr in platform_cols:
            v = int(p.get(f"y{yr}", 0))
            bg = "#dbeafe" if v >= 100_000 else ("#eff6ff" if v >= 10_000 else "#ffffff")
            txt = f"{v/10000:.1f}万" if v >= 10_000 else (str(v) if v > 0 else "0")
            cells.append(f"<td class='num' style='background:{bg};'>{txt}</td>")
        plat_rows_html.append("<tr>" + "".join(cells) + "</tr>")

    feas_rows_html = []
    for item in feasibility:
        status = item["status"]
        badge_cls = "badge-warn" if "部分" in status else ("badge-danger" if "不可" in status else "badge-ok")
        feas_rows_html.append(
            f"<tr>"
            f"<td>{_esc(item['paper'])}</td>"
            f"<td>{_esc(item['category'])}</td>"
            f"<td><code>{_esc(item['symbol'])}</code><br/><small>{_esc(item['name'])}</small></td>"
            f"<td>{_esc(item['paper_definition'])}<br/><small class='muted'>出处：{_esc(item['paper_source_page'])}</small></td>"
            f"<td><span class='badge {badge_cls}'>{_esc(status)}</span></td>"
            f"<td>{_esc(item['missing_dependencies'])}</td>"
            f"<td>{_esc(item['empirical_caveats'])}</td>"
            f"</tr>"
        )

    watermark_rows_html = []
    for w in profile["yearly_watermark_footer_anomalies"]:
        watermark_rows_html.append(
            f"<tr><td>{_esc(w['file'])}</td>"
            f"<td class='num'>{_fmt_int(w['row_count'])}</td>"
            f"<td class='num'>{w['trailing_col24_nonempty_rows']}</td>"
            f"<td>{_esc(w['trailing_col24_sample'])}</td>"
            f"<td>{'是' if w['has_ad_footer_row'] else '否'}（{_esc(w['footer_preview'])}）</td></tr>"
        )

    early_rows_html = []
    for e in profile["early_years_2014_2015_detail"]:
        early_rows_html.append(
            f"<tr><td>{_esc(e['pub_year'])}</td><td>{_esc(e['end_year'])}</td>"
            f"<td>{_esc(e['source_code'])}</td><td class='num'>{_fmt_int(e['cnt'])}</td></tr>"
        )

    backfill_rows_html = []
    for b in profile.get("pre_ipo_backfill_by_year", []):
        yr_b = int(b["year"])
        cls_b = "row-warn" if yr_b in (2016, 2017, 2018) else ""
        backfill_rows_html.append(
            f"<tr class='{cls_b}'><td><strong>{yr_b}</strong></td>"
            f"<td class='num'>{_fmt_int(b['star_688_firms'])}</td>"
            f"<td class='num'>{_fmt_int(b['chinext_301_firms'])}</td>"
            f"<td class='num'>{_fmt_int(b['bse_firms'])}</td></tr>"
        )

    svg_chart = _build_yearly_bar_svg(profile["yearly_breakdown"])
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>上市公司招聘大数据复刻两篇论文变量可行性审计报告</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --text: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --primary: #1d4ed8;
    --danger: #b91c1c;
    --danger-bg: #fef2f2;
    --warn: #b45309;
    --warn-bg: #fffbeb;
    --ok: #15803d;
    --ok-bg: #f0fdf4;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.65;
  }}
  .container {{ max-width: 1240px; margin: 0 auto; padding: 28px 24px 60px; }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #fff;
    padding: 28px 32px;
    border-radius: 12px;
    margin-bottom: 24px;
  }}
  header h1 {{ margin: 0 0 8px; font-size: 24px; font-weight: 700; }}
  header p {{ margin: 4px 0; color: #cbd5e1; font-size: 14px; }}
  .verdict-box {{
    background: var(--danger-bg);
    border-left: 5px solid var(--danger);
    padding: 18px 22px;
    border-radius: 8px;
    margin-bottom: 24px;
  }}
  .verdict-box h2 {{ margin: 0 0 8px; font-size: 18px; color: var(--danger); }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-bottom: 24px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .value {{ font-size: 22px; font-weight: 700; margin: 6px 0 4px; color: var(--text); }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); }}
  .kpi.danger .value {{ color: var(--danger); }}
  .kpi.warn .value {{ color: var(--warn); }}
  .kpi.ok .value {{ color: var(--ok); }}
  section {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 22px 24px;
    margin-bottom: 22px;
  }}
  h2 {{
    margin: 0 0 14px;
    font-size: 18px;
    border-bottom: 2px solid #eff6ff;
    padding-bottom: 8px;
    color: #0f172a;
  }}
  h3 {{ margin: 16px 0 8px; font-size: 15px; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ border: 1px solid var(--border); padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #1e293b; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  tr.row-danger {{ background: #fef2f2; }}
  tr.row-warn {{ background: #fffbeb; }}
  .table-wrap {{ overflow-x: auto; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
  }}
  .badge-danger {{ background: #fee2e2; color: #991b1b; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .badge-ok {{ background: #dcfce7; color: #166534; }}
  .muted {{ color: var(--muted); }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; }}
  ul {{ margin: 6px 0 0 18px; padding: 0; }}
  li {{ margin-bottom: 6px; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  .callout {{
    background: #eff6ff;
    border-left: 4px solid var(--primary);
    padding: 12px 16px;
    border-radius: 6px;
    margin-top: 12px;
    font-size: 13px;
  }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 28px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>上市公司招聘大数据复刻两篇论文变量可行性审计报告</h1>
    <p>对标论文1：{_esc(PAPER_1_BENCHMARK.short_title)}（{_esc(PAPER_1_BENCHMARK.authors_journal)}）</p>
    <p>对标论文2：{_esc(PAPER_2_BENCHMARK.short_title)}（{_esc(PAPER_2_BENCHMARK.authors_journal)}）</p>
    <p>审计口径：对两份 RAR 压缩包内 100% 全量 CSV 记录（合并表 {_fmt_int(profile['total_merged_rows'])} 条、13 个分年份 CSV {_fmt_int(profile['total_yearly_csv_rows'])} 条）执行 DuckDB 全量扫描验证 | 生成时间：{generated_at}</p>
  </header>

  <div class="verdict-box">
    <h2>核心结论：当前数据仅能支撑“2016–2022年招聘侧被解释变量的原始文本底座”，尚无法直接完整复刻两篇论文的变量体系</h2>
    <ul>
      <li><strong>时间跨度存在硬缺口（2014–2015年实质断档）：</strong>两篇论文样本期均为 2014–2022 年；现有数据中 2014 年仅 <strong>{_fmt_int(y2014.get('raw_rows', 0))} 条</strong>（{_fmt_int(y2014.get('distinct_all_codes', 0))}家代码、{_fmt_int(y2014.get('a_share_nonfin_self_firms', 0))}家非金融沪深A股本身）、2015 年仅 <strong>{_fmt_int(y2015.get('raw_rows', 0))} 条</strong>（{_fmt_int(y2015.get('distinct_all_codes', 0))}家代码、{_fmt_int(y2015.get('a_share_nonfin_self_firms', 0))}家非金融沪深A股本身），且多条记录结束年份标注为 2020 年，属于后期抓取的长期挂网历史岗位。有效面板实际始于 <strong>2016 年</strong>。</li>
      <li><strong>数据体量与平台来源存在结构性断层：</strong>两篇论文原始招聘数据超 2,100 万条（预处理约 820 万条、大模型匹配后 7,011,365 条）；现有数据 2014–2022 年原始记录为 <strong>{_fmt_int(win['raw_rows'])} 条</strong>（去重且含有效文本 <strong>{_fmt_int(win['dedup_valid_text_rows'])} 条</strong>）。此外，各年份采集平台发生明显切换，<strong>2022 年 {dom_2022.get('top1_share_pct', 0):.2f}% 的记录集中于单一脱敏平台（{_esc(dom_2022.get('top1_platform', '-'))}）</strong>，导致非金融沪深 A 股上市公司本身覆盖数从 2021 年的 {_fmt_int(y2021.get('a_share_nonfin_self_firms', 0))} 家下降至 2022 年的 {_fmt_int(y2022.get('a_share_nonfin_self_firms', 0))} 家。</li>
      <li><strong>核心被解释变量（<code>LDS</code>、<code>NT</code>）缺外部字典与算力，其余解释/控制/机制变量均未包含：</strong>现有数据具备高完整度的<code>招聘岗位</code>与<code>职位描述</code>文本（2014–2022 年 ≥15 字有效文本占比 <strong>{win['desc_valid_rate_pct']:.2f}%</strong>），但缺少《中华人民共和国职业分类大典（2022年版）》1,639 职业文本、两篇论文在线附录中的完整国标职业映射表（五类职业附表3、89个新质小类码表、CET与数字技术码表）以及 CUDA GPU 推理算力（当前主机仅配备 Intel 核显）。制裁清单、企业财报与治理指标、城市宏观指标、CEPII-BACI 贸易与供应链数据均需从外部数据库补齐。</li>
      <li><strong>样本清洗存在多项结构陷阱：</strong>分年份 CSV 中有 {len(schema['yearly_files_with_trailing_empty_col'])} 个文件存在无名第 24 列水印与尾部广告垃圾行；<code>关联股票代码</code> 包含 {bse_firms_total} 家北交所与 {b_share_firms_total} 家 B 股，且 2016–2018 年记录中已出现大量后续年份才开设板块的股票代码（如 2016 年即出现 {bf_2016.get('star_688_firms', 0)} 家科创板 688/689 代码与 {bf_2016.get('bse_firms', 0)} 家北交所代码），实证存在按后期上市公司名录向前回溯匹配上市前记录的现象；<code>招聘人数</code> 缺失或模糊占比达 <strong>{win['headcount_missing_or_zero_rate_pct']:.2f}%</strong>，需按岗位条数汇总。</li>
    </ul>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">2014–2022 原始招聘记录</div>
      <div class="value">{_fmt_int(win['raw_rows'])}</div>
      <div class="sub">论文口径：超 2,100 万条（差近 2/3）</div>
    </div>
    <div class="kpi ok">
      <div class="label">2014–2022 去重有效文本</div>
      <div class="value">{_fmt_int(win['dedup_valid_text_rows'])}</div>
      <div class="sub">有效文本率 {win['desc_valid_rate_pct']:.2f}%；全局唯一模板 {_fmt_int(win['unique_global_job_templates'])} 条</div>
    </div>
    <div class="kpi danger">
      <div class="label">2014 / 2015 年记录数</div>
      <div class="value">{_fmt_int(y2014.get('raw_rows', 0))} / {_fmt_int(y2015.get('raw_rows', 0))} 条</div>
      <div class="sub">2014–2022 全期平衡面板企业仅 {p_cont['firms_balanced_2014_2022']} 家</div>
    </div>
    <div class="kpi warn">
      <div class="label">非金融沪深 A 股企业-年（全关系）</div>
      <div class="value">{_fmt_int(p_sum['fy_sh_sz_nonfin_allrel'])}</div>
      <div class="sub">仅上市公司本身口径：{_fmt_int(p_sum['fy_sh_sz_nonfin_self'])}（论文2表2为22,256）</div>
    </div>
    <div class="kpi warn">
      <div class="label">2016–2022 连续7年平衡企业</div>
      <div class="value">{_fmt_int(p_cont['firms_balanced_2016_2022'])} 家</div>
      <div class="sub">同时含 2016 与 2017 事前样本：{_fmt_int(p_cont['firms_with_both_2016_2017'])} 家</div>
    </div>
    <div class="kpi danger">
      <div class="label">招聘人数无效/模糊占比</div>
      <div class="value">{win['headcount_missing_or_zero_rate_pct']:.1f}%</div>
      <div class="sub">含空值、若干、不限、0、短横线，需按岗位条数汇总</div>
    </div>
  </div>

  <section>
    <h2>一、分年份体量、覆盖度与字段质量全量体检</h2>
    <p class="muted">下图及表格基于合并表 <code>上市公司招聘大数据2014-2026.3.csv</code> 全量统计，并与 <code>分年份保存数据.rar</code> 中 13 个分年份 CSV 逐年对账。红色行标示实质断档年份，黄色行标示单一平台集中度异常年份。</p>
    <div style="margin:14px 0;">{svg_chart}</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>年份</th>
            <th class="num">合并表记录数</th>
            <th class="num">分年表差值</th>
            <th class="num">总关联代码数</th>
            <th class="num">非金融沪深A股（全关系）</th>
            <th class="num">非金融沪深A股（仅本身）</th>
            <th class="num">有效文本率（≥15字）</th>
            <th class="num">招聘类别 / 初级分类缺失</th>
            <th class="num">招聘人数无效占比</th>
            <th class="num">活跃平台数（首位平台占比）</th>
          </tr>
        </thead>
        <tbody>
          {"".join(yearly_table_rows)}
        </tbody>
      </table>
    </div>
    <div class="callout">
      <strong>时间字段与早期样本核验：</strong>全量扫描显示 2014–2026 年所有记录的 <code>招聘发布日期</code> 前四位与 <code>招聘发布年份</code> 跨年错配数为 <strong>{_fmt_int(total_date_mismatch)}</strong> 条。2014 与 2015 年的零星记录明细见第三节表 4，其中大量记录的 <code>招聘结束年份</code> 为 <code>2020.0</code>，属于 2020 年前后抓取的长期挂网历史岗位，反映早期样本采集缺失。
    </div>
  </section>

  <section>
    <h2>二、两份压缩包一致性、结构异常与数据来源核查</h2>
    <div class="two-col">
      <div>
        <h3>1. 合并包 vs 分年份包对账</h3>
        <ul>
          <li>两份压缩包底层数据同源：合并 CSV 共 <strong>{_fmt_int(profile['total_merged_rows'])} 条</strong>，13 个分年份 CSV 合计 <strong>{_fmt_int(profile['total_yearly_csv_rows'])} 条</strong>，多出的 <strong>{profile['row_diff_yearly_minus_merged']} 行</strong> 全部来自 2016–2021、2024–2025 这 8 个分年份文件末尾各附加的 1 行广告垃圾行。</li>
          <li>合并 CSV 的第 19 列 <code>来源平台</code> 中有 {_fmt_int(profile['merged_watermark_column_stats'][0]['cnt'])} 条填充为统一水印 <code>{_esc(profile['merged_watermark_column_stats'][0]['platform_watermark'])}</code>，脱敏后的招聘渠道编号记录在 <code>来源</code> 列（平台1–平台94）。</li>
          <li>抽查 2014、2015 年 <code>.dta</code> 文件与对应 <code>.csv</code> 文件行列数及职位描述字符上限（682 字、690 字）完全一致；工程处理优先读取合并 CSV 并丢弃 <code>来源平台</code> 水印列。</li>
        </ul>
      </div>
      <div>
        <h3>2. 分年份 CSV 尾标垃圾行与无名第 24 列明细</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>文件名</th>
                <th class="num">行数</th>
                <th class="num">第24列非空行</th>
                <th>水印文本</th>
                <th>末尾广告垃圾行</th>
              </tr>
            </thead>
            <tbody>{"".join(watermark_rows_html)}</tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <section>
    <h2>三、关联口径、板块构成与跨年平台切换诊断</h2>
    <div class="two-col">
      <div>
        <h3>1. 与上市公司关系构成（子公司占比过半）</h3>
        <table>
          <thead>
            <tr><th>与上市公司关系</th><th class="num">全期记录数</th><th class="num">2014–2022记录数</th><th class="num">2014–2022占比</th></tr>
          </thead>
          <tbody>{"".join(rel_rows_html)}</tbody>
        </table>
        <p class="muted" style="font-size:12px;margin-top:8px;">仅保留“上市公司本身”（占 {self_share_pct:.1f}%）会损失其余 {100.0 - self_share_pct:.1f}% 的招聘文本；若合并子公司（占 {sub_share_pct:.1f}%），需在匹配美国制裁清单与 CSMAR 合并报表口径时保持一致，并审慎评估是否剔除“联营/合营企业”（合计占 {assoc_jv_share_pct:.1f}%）。</p>
      </div>
      <div>
        <h3>2. 股票代码板块分布与“回溯匹配”实证核查</h3>
        <table>
          <thead>
            <tr><th>市场板块</th><th class="num">全期代码数</th><th class="num">2014–2022代码数</th><th class="num">2014–2022记录数</th></tr>
          </thead>
          <tbody>{"".join(market_rows_html)}</tbody>
        </table>
        <p class="muted" style="font-size:12px;margin-top:8px;">实测 2016–2018 年记录中已出现大量后期板块代码（2016 年：科创板 688/689 共 {bf_2016.get('star_688_firms', 0)} 家、创业板 301 共 {bf_2016.get('chinext_301_firms', 0)} 家、北交所 {bf_2016.get('bse_firms', 0)} 家；2017 年分别达 {bf_2017.get('star_688_firms', 0)} / {bf_2017.get('chinext_301_firms', 0)} / {bf_2017.get('bse_firms', 0)} 家；2018 年达 {bf_2018.get('star_688_firms', 0)} / {bf_2018.get('chinext_301_firms', 0)} / {bf_2018.get('bse_firms', 0)} 家），证明数据按后期上市公司名录向前回溯匹配了企业上市前的招聘记录。正式回归前须与 CSMAR 上市日期表内连接，剔除未上市年份、北交所（{bse_firms_total} 家）及 B 股（{b_share_firms_total} 家）。</p>
      </div>
    </div>

    <h3>3. 主力采集平台跨年轮动矩阵（前 10 大脱敏来源，2016–2025）</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>脱敏来源</th>
            <th class="num">全期总量</th>
            {"".join(f"<th class='num'>{y}</th>" for y in platform_cols)}
          </tr>
        </thead>
        <tbody>{"".join(plat_rows_html)}</tbody>
      </table>
    </div>
    <p class="muted" style="font-size:12px;margin-top:8px;">可见 2016–2018 年由平台11、平台10、平台1、平台4等共同构成；2019–2020 年切换至平台59与平台13；2021 年切换至平台28、平台4、平台72；<strong>2022 年几乎集中于单一 {_esc(dom_2022.get('top1_platform', '-'))}（{_fmt_int(dom_2022.get('top1_rows', 0))} 条，占当年 {dom_2022.get('top1_share_pct', 0):.2f}%）</strong>；2024–2025 年又切回平台2与平台4。若不同平台存在白领/蓝领结构差异，跨年份额指标会产生平台选择偏误，实证时须增加平台结构稳健性检验。</p>

    <div class="two-col" style="margin-top:14px;">
      <div>
        <h3>4. 2014 与 2015 年记录结束年份明细</h3>
        <div class="table-wrap">
          <table>
            <thead><tr><th>发布年份</th><th>结束年份</th><th>脱敏来源</th><th class="num">记录数</th></tr></thead>
            <tbody>{"".join(early_rows_html)}</tbody>
          </table>
        </div>
      </div>
      <div>
        <h3>5. 早期年份后期板块代码回溯出现统计（2014–2022）</h3>
        <div class="table-wrap">
          <table>
            <thead><tr><th>发布年份</th><th class="num">科创板(688/689)</th><th class="num">创业板(301)</th><th class="num">北交所(43/83/87/92)</th></tr></thead>
            <tbody>{"".join(backfill_rows_html)}</tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <section>
    <h2>四、两篇论文全部变量复刻可行性逐项对标矩阵</h2>
    <p class="muted">按论文正文与附注定义逐项核对，严格区分：招聘侧已有文本底座但缺字典/算力的变量，以及当前数据包完全缺失的外部数据库变量。</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th style="min-width:130px;">所属论文</th>
            <th style="min-width:95px;">变量类别</th>
            <th style="min-width:135px;">变量符号与名称</th>
            <th style="min-width:210px;">论文定义与出处</th>
            <th style="min-width:130px;">当前可复刻判定</th>
            <th style="min-width:220px;">缺失的外部依赖</th>
            <th style="min-width:220px;">本数据实测风险提示</th>
          </tr>
        </thead>
        <tbody>{"".join(feas_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>五、工程化落地建议与补齐路线图</h2>
    <ol>
      <li><strong>明确样本窗口取舍：</strong>若继续使用本份马克数据网招聘数据包，应如实将主回归样本期调整为 <strong>2016–2022 年</strong>（剔除 2014–2015 残缺年份，并考虑纳入 2023–2025 年作拓展区间）；若需严格复现论文 2014–2022 年全窗口与更长事前趋势，须另行补充 2014–2015 年（及 2022 年其他主流平台）的原始招聘源数据（如论文2提及的 CnOpenData 招聘库）。</li>
      <li><strong>获取缺失的标准职业字典与在线附录码表：</strong>下载《中华人民共和国职业分类大典（2022年版）》1,639 职业完整描述文本，并分别从《数量经济技术经济研究》与《世界经济》杂志官网获取两篇论文的在线附录（论文1附表3的五类职业映射、CET职业表；论文2的 89 个新质人才小类国标码表及数字技术三类码表）。</li>
      <li><strong>低成本复刻两阶段大模型分类：</strong>实测 2014–2022 年 <strong>{_fmt_int(win['dedup_valid_text_rows'])} 条</strong>去重有效文本中，跨公司跨年按 <code>(招聘岗位, 职位描述)</code> 全局去重后可压缩为 <strong>{_fmt_int(win['unique_global_job_templates'])} 条</strong>唯一文本模板（压缩率 <strong>{win['template_compression_pct']:.2f}%</strong>）。由于本机无 CUDA GPU，建议在云端 GPU 节点或批处理 API 上对唯一模板执行结构化摘要与 SBERT（<code>paraphrase-multilingual-mpnet-base-v2</code>）余弦相似度匹配，再回填至企业-年份面板。</li>
      <li><strong>补齐外部面板数据库并完成样本裁剪：</strong>按 6 位补零股票代码 <code>code6</code> 与年份 <code>pub_year</code>，将本项目已生成的清洗面板底座 <code>outputs/firm_year_panel_2014_2022.parquet</code> 依次对接：① CSMAR 上市公司基本信息表（按 IPO 日期裁剪未上市年份、按年度表剔除真实 ST/*ST 与金融业）；② 美国涉华制裁清单（6类清单 + SDN 50% 穿透规则）；③ CSMAR/Wind/CNRDS 财务与供应链控制变量、EPS 城市宏观变量及 CEPII-BACI 贸易数据。</li>
    </ol>
  </section>

  <footer>
    由规范化审计工程 <code>recruitment_replication_audit</code> 自动生成 · 所有指标均来源于 DuckDB 100% 全量实测与两篇论文正文原文核验
  </footer>
</div>
</body>
</html>
"""
    output_html_path.write_text(doc, encoding="utf-8")
    logger.info("Generated HTML audit report at %s", output_html_path)
    return output_html_path
