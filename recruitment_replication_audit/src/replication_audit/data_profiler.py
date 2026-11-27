"""Full-dataset DuckDB profiler for recruitment CSV archives.

Performs 100% full-scan empirical auditing (no sampling approximations) across:
- Yearly vs. merged archive reconciliation and watermark/footer row detection;
- Yearly volume, firm coverage, relation scope, and missing-value rates;
- Stock market board distribution and IPO backfilling diagnostics;
- Platform switching dynamics across 2014-2026;
- Headcount usability, job description text quality, and deduplication ratios.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import duckdb

from replication_audit.config import PAPER_SAMPLE_YEARS

logger = logging.getLogger(__name__)


def _csv_source_expr(csv_path_or_glob: str, *, include_filename: bool = False) -> str:
    extra = ", filename=true" if include_filename else ""
    return (
        f"read_csv('{csv_path_or_glob}', header=true, all_varchar=true, "
        f"quote='\"', escape='\"', strict_mode=false{extra})"
    )


def detect_yearly_watermark_footer_rows(
    yearly_csv_dir: Path,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
) -> list[dict[str, Any]]:
    """Inspect yearly CSVs for trailing ad-footer rows and populated empty 24th columns."""
    own_con = con is None
    if con is None:
        con = duckdb.connect()
        con.execute("PRAGMA threads=8;")

    anomalies: list[dict[str, Any]] = []
    for path in sorted(yearly_csv_dir.glob("*.csv")):
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle))
        has_trailing_empty = bool(header and header[-1] == "")
        if not has_trailing_empty:
            continue

        # Fast DuckDB scan for the trailing unnamed 24th column ("column23") and ad-footer rows
        expr = _csv_source_expr(path.as_posix(), include_filename=False)
        cols = con.execute(f"DESCRIBE SELECT * FROM {expr}").fetchdf()["column_name"].tolist()
        col24 = cols[23]
        col1, col2, col3 = cols[0], cols[1], cols[2]

        stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS row_count,
                SUM(CASE WHEN "{col24}" IS NOT NULL AND trim("{col24}") <> '' THEN 1 ELSE 0 END) AS col24_nonempty,
                MIN(CASE WHEN "{col24}" IS NOT NULL AND trim("{col24}") <> '' THEN trim("{col24}") END) AS col24_sample,
                SUM(CASE WHEN ( "{col1}" IS NULL OR trim("{col1}") = '' )
                          AND ( "{col3}" IS NULL OR trim("{col3}") = '' )
                          AND "{col2}" IS NOT NULL AND trim("{col2}") <> '' THEN 1 ELSE 0 END) AS footer_cnt,
                MIN(CASE WHEN ( "{col1}" IS NULL OR trim("{col1}") = '' )
                          AND ( "{col3}" IS NULL OR trim("{col3}") = '' )
                          AND "{col2}" IS NOT NULL AND trim("{col2}") <> '' THEN trim("{col2}") END) AS footer_sample
            FROM {expr}
            """
        ).fetchdf().iloc[0]

        anomalies.append(
            {
                "file": path.name,
                "row_count": int(stats["row_count"]),
                "trailing_col24_nonempty_rows": int(stats["col24_nonempty"]),
                "trailing_col24_sample": str(stats["col24_sample"] or ""),
                "has_ad_footer_row": int(stats["footer_cnt"]) > 0,
                "footer_preview": str(stats["footer_sample"] or ""),
            }
        )

    if own_con:
        con.close()
    return anomalies


def run_full_data_profile(
    yearly_csv_dir: Path,
    merged_csv_path: Path,
    *,
    threads: int = 8,
) -> dict[str, Any]:
    """Execute complete DuckDB audit queries against both yearly and merged CSVs."""
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={int(threads)};")

    yearly_glob = (yearly_csv_dir / "*.csv").as_posix()
    merged_posix = merged_csv_path.as_posix()
    y_expr = _csv_source_expr(yearly_glob, include_filename=True)
    m_expr = _csv_source_expr(merged_posix, include_filename=False)

    logger.info("Running archive reconciliation queries...")
    yearly_totals_df = con.execute(
        f"""
        SELECT
            CAST(regexp_extract(filename, '([0-9]{{4}})\\.csv$', 1) AS INTEGER) AS year,
            COUNT(*) AS yearly_csv_rows
        FROM {y_expr}
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchdf()

    logger.info("Profiling yearly breakdown on merged CSV (8.99M rows)...")
    merged_yearly_df = con.execute(
        f"""
        WITH base AS (
            SELECT
                TRY_CAST(trim("招聘发布年份") AS INTEGER) AS year,
                lpad(regexp_replace(trim("关联股票代码"), '\\.0$', ''), 6, '0') AS code6,
                trim("股票简称") AS stock_abbr,
                trim("与上市公司关系") AS rel,
                trim("上市公司行业") AS ind,
                trim("招聘岗位") AS job_title,
                trim("职位描述") AS job_desc,
                trim("招聘人数") AS headcount,
                trim("招聘类别") AS job_cat,
                trim("初级分类") AS sub_cat,
                trim("来源") AS src,
                trim("招聘发布日期") AS pub_date
            FROM {m_expr}
        )
        SELECT
            year,
            COUNT(*) AS raw_rows,
            COUNT(DISTINCT code6) AS distinct_all_codes,
            COUNT(DISTINCT CASE
                WHEN substr(code6,1,3) IN ('600','601','603','605','688','689','000','001','002','003','300','301')
                 AND ind NOT IN ('货币金融服务','资本市场服务','保险业','其他金融业')
                THEN code6 END) AS a_share_nonfin_firms,
            COUNT(DISTINCT CASE
                WHEN substr(code6,1,3) IN ('600','601','603','605','688','689','000','001','002','003','300','301')
                 AND ind NOT IN ('货币金融服务','资本市场服务','保险业','其他金融业')
                 AND rel = '上市公司本身'
                THEN code6 END) AS a_share_nonfin_self_firms,
            COUNT(DISTINCT src) AS active_platforms,
            SUM(CASE WHEN job_desc IS NOT NULL AND length(job_desc) >= 15 AND job_title IS NOT NULL AND job_title <> '' THEN 1 ELSE 0 END)
                AS valid_text_rows,
            SUM(CASE WHEN job_cat IS NULL OR job_cat = '' THEN 1 ELSE 0 END) AS missing_job_cat_rows,
            SUM(CASE WHEN sub_cat IS NULL OR sub_cat = '' THEN 1 ELSE 0 END) AS missing_sub_cat_rows,
            SUM(CASE WHEN headcount IS NULL OR headcount = '' OR headcount IN ('0','若干','若干人','不限','-','多名','多人','面议') THEN 1 ELSE 0 END)
                AS invalid_or_vague_headcount_rows,
            SUM(CASE WHEN pub_date IS NOT NULL AND length(pub_date) >= 4 AND TRY_CAST(substr(pub_date, 1, 4) AS INTEGER) <> year THEN 1 ELSE 0 END)
                AS pub_date_year_mismatch_rows
        FROM base
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchdf()

    reconciled_df = merged_yearly_df.merge(yearly_totals_df, on="year", how="outer").sort_values("year")
    yearly_breakdown: list[dict[str, Any]] = []
    for row in reconciled_df.to_dict(orient="records"):
        raw = int(row["raw_rows"])
        yr_rows = int(row["yearly_csv_rows"])
        yearly_breakdown.append(
            {
                "year": int(row["year"]),
                "raw_rows": raw,
                "yearly_csv_rows": yr_rows,
                "row_diff_yearly_minus_merged": yr_rows - raw,
                "distinct_all_codes": int(row["distinct_all_codes"]),
                "a_share_nonfin_firms": int(row["a_share_nonfin_firms"]),
                "a_share_nonfin_self_firms": int(row["a_share_nonfin_self_firms"]),
                "active_platforms": int(row["active_platforms"]),
                "valid_text_rows": int(row["valid_text_rows"]),
                "valid_text_rate_pct": round(100.0 * int(row["valid_text_rows"]) / raw, 2) if raw else 0.0,
                "missing_job_cat_pct": round(100.0 * int(row["missing_job_cat_rows"]) / raw, 2) if raw else 0.0,
                "missing_sub_cat_pct": round(100.0 * int(row["missing_sub_cat_rows"]) / raw, 2) if raw else 0.0,
                "invalid_headcount_pct": round(100.0 * int(row["invalid_or_vague_headcount_rows"]) / raw, 2) if raw else 0.0,
                "pub_date_year_mismatch_rows": int(row["pub_date_year_mismatch_rows"]),
            }
        )

    logger.info("Profiling market buckets, relation types, watermark column, and headcount...")
    watermark_df = con.execute(
        f"""
        SELECT coalesce(nullif(trim("来源平台"), ''), '<EMPTY>') AS platform_watermark, COUNT(*) AS cnt
        FROM {m_expr}
        GROUP BY 1 ORDER BY 2 DESC
        """
    ).fetchdf()

    relation_df = con.execute(
        f"""
        SELECT
            trim("与上市公司关系") AS relation_type,
            COUNT(*) AS total_rows,
            SUM(CASE WHEN TRY_CAST(trim("招聘发布年份") AS INTEGER) BETWEEN 2014 AND 2022 THEN 1 ELSE 0 END) AS rows_2014_2022
        FROM {m_expr}
        GROUP BY 1 ORDER BY 2 DESC
        """
    ).fetchdf()

    market_df = con.execute(
        f"""
        WITH codes AS (
            SELECT
                lpad(regexp_replace(trim("关联股票代码"), '\\.0$', ''), 6, '0') AS code6,
                TRY_CAST(trim("招聘发布年份") AS INTEGER) AS pub_year
            FROM {m_expr}
        )
        SELECT
            CASE
                WHEN substr(code6, 1, 3) IN ('600','601','603','605') THEN '沪市主板A股 (600/601/603/605)'
                WHEN substr(code6, 1, 3) IN ('000','001','002','003') THEN '深市主板/中小板A股 (000-003)'
                WHEN substr(code6, 1, 3) IN ('300','301') THEN '创业板A股 (300/301)'
                WHEN substr(code6, 1, 3) IN ('688','689') THEN '科创板A股 (688/689)'
                WHEN substr(code6, 1, 2) IN ('43','83','87','92') THEN '北交所A股 (43/83/87/92)'
                WHEN substr(code6, 1, 3) IN ('200','900') THEN 'B股 (200/900)'
                ELSE '其他/异常代码'
            END AS market_bucket,
            COUNT(DISTINCT code6) AS distinct_firms_all,
            COUNT(DISTINCT CASE WHEN pub_year BETWEEN 2014 AND 2022 THEN code6 END) AS distinct_firms_14_22,
            COUNT(*) AS total_rows,
            SUM(CASE WHEN pub_year BETWEEN 2014 AND 2022 THEN 1 ELSE 0 END) AS rows_14_22
        FROM codes
        GROUP BY 1 ORDER BY 2 DESC
        """
    ).fetchdf()

    logger.info("Profiling platform concentration and yearly switching...")
    top_platforms_df = con.execute(
        f"""
        SELECT
            trim("来源") AS source_code,
            COUNT(*) AS total_rows,
            SUM(CASE WHEN trim("招聘发布年份")='2014' THEN 1 ELSE 0 END) AS y2014,
            SUM(CASE WHEN trim("招聘发布年份")='2015' THEN 1 ELSE 0 END) AS y2015,
            SUM(CASE WHEN trim("招聘发布年份")='2016' THEN 1 ELSE 0 END) AS y2016,
            SUM(CASE WHEN trim("招聘发布年份")='2017' THEN 1 ELSE 0 END) AS y2017,
            SUM(CASE WHEN trim("招聘发布年份")='2018' THEN 1 ELSE 0 END) AS y2018,
            SUM(CASE WHEN trim("招聘发布年份")='2019' THEN 1 ELSE 0 END) AS y2019,
            SUM(CASE WHEN trim("招聘发布年份")='2020' THEN 1 ELSE 0 END) AS y2020,
            SUM(CASE WHEN trim("招聘发布年份")='2021' THEN 1 ELSE 0 END) AS y2021,
            SUM(CASE WHEN trim("招聘发布年份")='2022' THEN 1 ELSE 0 END) AS y2022,
            SUM(CASE WHEN trim("招聘发布年份")='2023' THEN 1 ELSE 0 END) AS y2023,
            SUM(CASE WHEN trim("招聘发布年份")='2024' THEN 1 ELSE 0 END) AS y2024,
            SUM(CASE WHEN trim("招聘发布年份")='2025' THEN 1 ELSE 0 END) AS y2025,
            SUM(CASE WHEN trim("招聘发布年份")='2026' THEN 1 ELSE 0 END) AS y2026
        FROM {m_expr}
        GROUP BY 1
        ORDER BY 2 DESC
        LIMIT 12
        """
    ).fetchdf()

    platform_dominance_df = con.execute(
        f"""
        WITH per_yr AS (
            SELECT
                TRY_CAST(trim("招聘发布年份") AS INTEGER) AS year,
                trim("来源") AS source_code,
                COUNT(*) AS cnt
            FROM {m_expr}
            GROUP BY 1, 2
        ),
        ranked AS (
            SELECT
                year,
                source_code,
                cnt,
                SUM(cnt) OVER (PARTITION BY year) AS yr_total,
                ROW_NUMBER() OVER (PARTITION BY year ORDER BY cnt DESC) AS rn
            FROM per_yr
        )
        SELECT
            year,
            source_code AS top1_platform,
            cnt AS top1_rows,
            ROUND(100.0 * cnt / yr_total, 2) AS top1_share_pct
        FROM ranked
        WHERE rn = 1
        ORDER BY year
        """
    ).fetchdf()

    logger.info("Profiling 2014-2022 text length, headcount usability, and deduplication...")
    win_summary = con.execute(
        f"""
        WITH base AS (
            SELECT
                lpad(regexp_replace(trim("关联股票代码"), '\\.0$', ''), 6, '0') AS code6,
                trim("股票简称") AS stock_abbr,
                trim("企业名称") AS firm_name,
                trim("与上市公司关系") AS rel,
                trim("上市公司行业") AS ind,
                TRY_CAST(trim("招聘发布年份") AS INTEGER) AS pub_year,
                trim("招聘岗位") AS job_title,
                trim("职位描述") AS job_desc,
                trim("招聘人数") AS headcount
            FROM {m_expr}
            WHERE TRY_CAST(trim("招聘发布年份") AS INTEGER) BETWEEN {min(PAPER_SAMPLE_YEARS)} AND {max(PAPER_SAMPLE_YEARS)}
        ),
        flagged AS (
            SELECT *,
                (substr(code6,1,3) IN ('600','601','603','605','688','689','000','001','002','003','300','301')) AS is_sh_sz_ashare,
                (ind IN ('货币金融服务','资本市场服务','保险业','其他金融业')) AS is_fin,
                (upper(coalesce(stock_abbr,'')) LIKE '%ST%') AS is_st_static,
                (job_title IS NOT NULL AND job_title <> '' AND job_desc IS NOT NULL AND length(job_desc) >= 15) AS valid_text,
                (headcount IS NULL OR headcount = '' OR headcount IN ('0','若干','若干人','不限','-','多名','多人','面议')) AS bad_hc
            FROM base
        )
        SELECT
            COUNT(*) AS raw_rows,
            SUM(CASE WHEN valid_text THEN 1 ELSE 0 END) AS raw_valid_text_rows,
            SUM(CASE WHEN bad_hc THEN 1 ELSE 0 END) AS bad_headcount_rows,
            COUNT(DISTINCT (code6, pub_year, rel, firm_name, job_title, job_desc)) AS dedup_rows,
            COUNT(DISTINCT CASE WHEN valid_text THEN (code6, pub_year, rel, firm_name, job_title, job_desc) END) AS dedup_valid_text_rows,
            COUNT(DISTINCT CASE WHEN valid_text THEN (job_title, job_desc) END) AS unique_global_job_templates,
            COUNT(DISTINCT CASE WHEN is_sh_sz_ashare AND NOT is_fin THEN (code6, pub_year) END) AS firm_year_obs_all_relations_nonfin_ashare,
            COUNT(DISTINCT CASE WHEN is_sh_sz_ashare AND NOT is_fin AND NOT is_st_static THEN (code6, pub_year) END) AS firm_year_obs_all_relations_nonfin_nonst,
            COUNT(DISTINCT CASE WHEN is_sh_sz_ashare AND NOT is_fin AND rel = '上市公司本身' THEN (code6, pub_year) END) AS firm_year_obs_self_only_nonfin_ashare,
            COUNT(DISTINCT CASE WHEN is_sh_sz_ashare AND NOT is_fin AND NOT is_st_static AND rel = '上市公司本身' THEN (code6, pub_year) END) AS firm_year_obs_self_only_nonfin_nonst
        FROM flagged
        """
    ).fetchdf().iloc[0].to_dict()

    desc_buckets_df = con.execute(
        f"""
        SELECT
            CASE
                WHEN "职位描述" IS NULL OR trim("职位描述") = '' THEN '空值 (0字)'
                WHEN length(trim("职位描述")) < 15 THEN '极短 (<15字)'
                WHEN length(trim("职位描述")) < 50 THEN '较短 (15-49字)'
                WHEN length(trim("职位描述")) < 200 THEN '中等 (50-199字)'
                ELSE '充实 (>=200字)'
            END AS length_bucket,
            COUNT(*) AS cnt
        FROM {m_expr}
        WHERE TRY_CAST(trim("招聘发布年份") AS INTEGER) BETWEEN 2014 AND 2022
        GROUP BY 1
        """
    ).fetchdf()

    early_years_df = con.execute(
        f"""
        SELECT
            trim("招聘发布年份") AS pub_year,
            coalesce(nullif(trim("招聘结束年份"), ''), '缺失') AS end_year,
            trim("来源") AS source_code,
            COUNT(*) AS cnt
        FROM {m_expr}
        WHERE trim("招聘发布年份") IN ('2014', '2015')
        GROUP BY 1, 2, 3
        ORDER BY 1, 4 DESC
        """
    ).fetchdf()

    logger.info("Checking pre-IPO backfilling via STAR/ChiNext-301/BSE codes in 2014-2022...")
    backfill_df = con.execute(
        f"""
        WITH base AS (
            SELECT
                TRY_CAST(trim("招聘发布年份") AS INTEGER) AS year,
                lpad(regexp_replace(trim("关联股票代码"), '\\.0$', ''), 6, '0') AS code6
            FROM {m_expr}
            WHERE TRY_CAST(trim("招聘发布年份") AS INTEGER) BETWEEN 2014 AND 2022
        )
        SELECT
            year,
            COUNT(DISTINCT CASE WHEN substr(code6, 1, 3) IN ('688', '689') THEN code6 END) AS star_688_firms,
            COUNT(DISTINCT CASE WHEN substr(code6, 1, 3) = '301' THEN code6 END) AS chinext_301_firms,
            COUNT(DISTINCT CASE WHEN substr(code6, 1, 2) IN ('43', '83', '87', '92') THEN code6 END) AS bse_firms
        FROM base
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchdf()

    watermark_anomalies = detect_yearly_watermark_footer_rows(yearly_csv_dir, con=con)
    con.close()

    raw_14_22 = int(win_summary["raw_rows"])
    dedup_valid = int(win_summary["dedup_valid_text_rows"])
    unique_templates = int(win_summary["unique_global_job_templates"])

    window_2014_2022_summary = {
        "raw_rows": raw_14_22,
        "raw_valid_text_rows": int(win_summary["raw_valid_text_rows"]),
        "desc_valid_rate_pct": round(100.0 * int(win_summary["raw_valid_text_rows"]) / raw_14_22, 2),
        "headcount_missing_or_zero_rows": int(win_summary["bad_headcount_rows"]),
        "headcount_missing_or_zero_rate_pct": round(100.0 * int(win_summary["bad_headcount_rows"]) / raw_14_22, 2),
        "dedup_rows": int(win_summary["dedup_rows"]),
        "dedup_valid_text_rows": dedup_valid,
        "unique_global_job_templates": unique_templates,
        "template_compression_pct": round(100.0 * (1.0 - unique_templates / dedup_valid), 2) if dedup_valid else 0.0,
        "firm_year_obs_all_relations_nonfin_ashare": int(win_summary["firm_year_obs_all_relations_nonfin_ashare"]),
        "firm_year_obs_all_relations_nonfin_nonst": int(win_summary["firm_year_obs_all_relations_nonfin_nonst"]),
        "firm_year_obs_self_only_nonfin_ashare": int(win_summary["firm_year_obs_self_only_nonfin_ashare"]),
        "firm_year_obs_self_only_nonfin_nonst": int(win_summary["firm_year_obs_self_only_nonfin_nonst"]),
    }

    return {
        "total_merged_rows": int(sum(r["raw_rows"] for r in yearly_breakdown)),
        "total_yearly_csv_rows": int(sum(r["yearly_csv_rows"] for r in yearly_breakdown)),
        "row_diff_yearly_minus_merged": int(sum(r["row_diff_yearly_minus_merged"] for r in yearly_breakdown)),
        "merged_watermark_column_stats": watermark_df.to_dict(orient="records"),
        "yearly_watermark_footer_anomalies": watermark_anomalies,
        "yearly_breakdown": yearly_breakdown,
        "window_2014_2022_summary": window_2014_2022_summary,
        "relation_distribution": relation_df.to_dict(orient="records"),
        "market_board_distribution": market_df.to_dict(orient="records"),
        "pre_ipo_backfill_by_year": backfill_df.to_dict(orient="records"),
        "top_platforms_by_year": top_platforms_df.to_dict(orient="records"),
        "platform_dominance_by_year": platform_dominance_df.to_dict(orient="records"),
        "desc_length_distribution_2014_2022": desc_buckets_df.to_dict(orient="records"),
        "early_years_2014_2015_detail": early_years_df.to_dict(orient="records"),
    }
