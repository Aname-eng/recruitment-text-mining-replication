"""Firm-year panel construction, normalization utilities, and benchmark checks.

Implements deterministic cleaning rules grounded in Zhang et al. (2025a, 2025b):
- Six-digit A-share stock code standardization and market-board classification;
- CSRC financial industry exclusion and approximate ST-name flagging;
- Headcount parsing and missingness classification;
- Multi-key deduplication and valid-text filtering;
- Exporting a clean firm-year recruitment base panel for downstream LLM matching.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import duckdb

from replication_audit.config import (
    A_SHARE_PREFIXES,
    BSE_PREFIXES,
    FINANCIAL_INDUSTRY_KEYWORDS,
)

logger = logging.getLogger(__name__)

_PURE_DIGITS_RE = re.compile(r"^\d+$")
_RANGE_RE = re.compile(r"^(\d+)\s*[-~至到]\s*(\d+)\s*人?$")
_INT_WITH_UNIT_RE = re.compile(r"^(\d+)(?:\.0+)?\s*人?$")
_VAGUE_HEADCOUNT_TOKENS = frozenset({"若干", "不限", "多名", "多人", "面议", "待定", "若干人"})


def normalize_stock_code(raw_code: Any) -> str | None:
    """Normalize a raw stock code into a 6-digit zero-padded string.

    Returns ``None`` when the input is missing, non-numeric, or longer than 6 digits.
    """
    if raw_code is None:
        return None
    text = str(raw_code).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    if text.endswith(".0"):
        text = text[:-2]
    if not _PURE_DIGITS_RE.match(text) or len(text) > 6:
        return None
    return text.zfill(6)


def classify_stock_market(code6: str | None) -> str:
    """Classify a 6-digit normalized stock code into its exchange/board bucket."""
    if not code6 or len(code6) != 6 or not _PURE_DIGITS_RE.match(code6):
        return "INVALID"
    prefix3 = code6[:3]
    prefix2 = code6[:2]
    if prefix3 in {"600", "601", "603", "605"}:
        return "SH_MAIN_A"
    if prefix3 in {"688", "689"}:
        return "SH_STAR_A"
    if prefix3 in {"000", "001", "002", "003"}:
        return "SZ_MAIN_SME_A"
    if prefix3 in {"300", "301"}:
        return "SZ_CHINEXT_A"
    if prefix2 in BSE_PREFIXES:
        return "BSE_A"
    if prefix3 in {"200", "900"}:
        return "B_SHARE"
    return "OTHER"


def is_a_share_code(code6: str | None, *, include_bse: bool = False) -> bool:
    """Check whether a normalized 6-digit code belongs to China A-share boards."""
    if not code6 or len(code6) != 6:
        return False
    if code6[:3] in A_SHARE_PREFIXES:
        return True
    if include_bse and code6[:2] in BSE_PREFIXES:
        return True
    return False


def is_financial_industry(industry_name: Any) -> bool:
    """Return True if the CSRC industry label represents a financial sector."""
    if industry_name is None:
        return False
    text = str(industry_name).strip()
    return any(keyword in text for keyword in FINANCIAL_INDUSTRY_KEYWORDS)


def is_st_stock_abbr(stock_abbr: Any) -> bool:
    """Flag ST / *ST stock abbreviations (static proxy only; verify with CSMAR yearly ST)."""
    if stock_abbr is None:
        return False
    text = str(stock_abbr).strip().upper()
    return "ST" in text


def parse_headcount(raw_value: Any) -> tuple[float | None, str]:
    """Parse raw headcount strings and return (numeric_value, status_tag)."""
    if raw_value is None:
        return None, "missing"
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None, "missing"
    if text in _VAGUE_HEADCOUNT_TOKENS:
        return None, "vague_text"

    match_int = _INT_WITH_UNIT_RE.match(text)
    if match_int:
        val = int(match_int.group(1))
        if val == 0:
            return 0.0, "zero"
        return float(val), "positive_int"

    match_range = _RANGE_RE.match(text)
    if match_range:
        low, high = int(match_range.group(1)), int(match_range.group(2))
        if low == 0 and high == 0:
            return 0.0, "zero"
        return (low + high) / 2.0, "range_mean"

    return None, "unparseable"


def is_valid_job_text(job_title: Any, job_desc: Any, *, min_desc_len: int = 15) -> bool:
    """Validate whether a posting carries extractable title and description text."""
    if job_title is None or job_desc is None:
        return False
    title = str(job_title).strip()
    desc = str(job_desc).strip()
    if not title or title.lower() in {"nan", "none"}:
        return False
    if not desc or desc.lower() in {"nan", "none"}:
        return False
    return len(desc) >= min_desc_len


def build_clean_firm_year_panel(
    merged_csv_path: Path,
    output_parquet_path: Path,
    *,
    start_year: int = 2014,
    end_year: int = 2022,
    min_desc_len: int = 15,
    threads: int = 8,
) -> dict[str, Any]:
    """Build a deduplicated firm-year base panel from the merged recruitment CSV.

    Produces a Parquet table keyed by (code6, pub_year) with posting counts under
    both all-relationship and parent-firm-only scopes, plus summary coverage metrics.
    """
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={int(threads)};")

    csv_expr = (
        f"read_csv('{merged_csv_path.as_posix()}', header=true, all_varchar=true, "
        "quote='\"', escape='\"', strict_mode=false)"
    )

    panel_sql = f"""
    WITH raw_filtered AS (
        SELECT
            lpad(regexp_replace(trim("关联股票代码"), '\\.0$', ''), 6, '0') AS code6,
            trim("股票简称") AS stock_abbr,
            trim("企业名称") AS firm_name,
            trim("与上市公司关系") AS relation_type,
            trim("上市公司行业") AS csrc_industry,
            TRY_CAST(trim("招聘发布年份") AS INTEGER) AS pub_year,
            trim("招聘岗位") AS job_title,
            trim("职位描述") AS job_desc,
            trim("来源") AS source_code,
            trim("招聘人数") AS raw_headcount
        FROM {csv_expr}
        WHERE TRY_CAST(trim("招聘发布年份") AS INTEGER) BETWEEN {start_year} AND {end_year}
          AND "关联股票代码" IS NOT NULL
          AND regexp_matches(regexp_replace(trim("关联股票代码"), '\\.0$', ''), '^[0-9]{{1,6}}$')
    ),
    classified AS (
        SELECT
            *,
            (substr(code6, 1, 3) IN (
                '600','601','603','605','688','689',
                '000','001','002','003','300','301'
            )) AS is_sh_sz_ashare,
            (substr(code6, 1, 2) IN ('43','83','87','92')) AS is_bse_ashare,
            (csrc_industry IN ('货币金融服务','资本市场服务','保险业','其他金融业')) AS is_financial,
            (upper(coalesce(stock_abbr, '')) LIKE '%ST%') AS is_st_static,
            (
                job_title IS NOT NULL AND job_title <> ''
                AND job_desc IS NOT NULL AND length(job_desc) >= {min_desc_len}
            ) AS has_valid_text
        FROM raw_filtered
    ),
    deduped AS (
        SELECT
            code6,
            pub_year,
            any_value(stock_abbr) AS stock_abbr,
            any_value(csrc_industry) AS csrc_industry,
            bool_or(is_sh_sz_ashare) AS is_sh_sz_ashare,
            bool_or(is_bse_ashare) AS is_bse_ashare,
            bool_or(is_financial) AS is_financial,
            bool_or(is_st_static) AS is_st_static,
            relation_type,
            firm_name,
            job_title,
            job_desc,
            any_value(has_valid_text) AS has_valid_text,
            any_value(source_code) AS source_code
        FROM classified
        GROUP BY code6, pub_year, relation_type, firm_name, job_title, job_desc
    )
    SELECT
        code6,
        pub_year,
        any_value(stock_abbr) AS stock_abbr,
        any_value(csrc_industry) AS csrc_industry,
        bool_or(is_sh_sz_ashare) AS is_sh_sz_ashare,
        bool_or(is_bse_ashare) AS is_bse_ashare,
        bool_or(is_financial) AS is_financial,
        bool_or(is_st_static) AS is_st_static,
        COUNT(*) AS dedup_postings_all_rel,
        SUM(CASE WHEN has_valid_text THEN 1 ELSE 0 END) AS valid_text_postings_all_rel,
        SUM(CASE WHEN relation_type = '上市公司本身' THEN 1 ELSE 0 END) AS dedup_postings_self,
        SUM(
            CASE WHEN relation_type = '上市公司本身' AND has_valid_text THEN 1 ELSE 0 END
        ) AS valid_text_postings_self,
        COUNT(DISTINCT source_code) AS distinct_source_platforms
    FROM deduped
    GROUP BY code6, pub_year
    ORDER BY code6, pub_year
    """

    con.execute(
        f"COPY ({panel_sql}) TO '{output_parquet_path.as_posix()}' (FORMAT PARQUET);"
    )

    summary = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_firm_years_all,
            COUNT(DISTINCT code6) AS total_firms_all,
            SUM(CASE WHEN is_sh_sz_ashare AND NOT is_financial THEN 1 ELSE 0 END)
                AS fy_sh_sz_nonfin_allrel,
            SUM(CASE WHEN is_sh_sz_ashare AND NOT is_financial AND NOT is_st_static THEN 1 ELSE 0 END)
                AS fy_sh_sz_nonfin_nonst_allrel,
            SUM(CASE WHEN is_sh_sz_ashare AND NOT is_financial AND valid_text_postings_self > 0 THEN 1 ELSE 0 END)
                AS fy_sh_sz_nonfin_self,
            SUM(CASE WHEN is_sh_sz_ashare AND NOT is_financial AND NOT is_st_static AND valid_text_postings_self > 0 THEN 1 ELSE 0 END)
                AS fy_sh_sz_nonfin_nonst_self,
            SUM(CASE WHEN (is_sh_sz_ashare OR is_bse_ashare) AND NOT is_financial THEN 1 ELSE 0 END)
                AS fy_all_ashare_bse_nonfin,
            SUM(CASE WHEN is_sh_sz_ashare AND NOT is_financial AND valid_text_postings_all_rel >= 5 THEN 1 ELSE 0 END)
                AS fy_sh_sz_nonfin_ge5_postings,
            SUM(CASE WHEN is_sh_sz_ashare AND NOT is_financial AND valid_text_postings_all_rel >= 10 THEN 1 ELSE 0 END)
                AS fy_sh_sz_nonfin_ge10_postings,
            MEDIAN(CASE WHEN is_sh_sz_ashare AND NOT is_financial THEN valid_text_postings_all_rel END)
                AS median_postings_per_fy,
            QUANTILE_CONT(CASE WHEN is_sh_sz_ashare AND NOT is_financial THEN valid_text_postings_all_rel END, 0.25)
                AS p25_postings_per_fy,
            QUANTILE_CONT(CASE WHEN is_sh_sz_ashare AND NOT is_financial THEN valid_text_postings_all_rel END, 0.75)
                AS p75_postings_per_fy
        FROM read_parquet('{output_parquet_path.as_posix()}')
        """
    ).fetchdf().iloc[0].to_dict()

    # Check continuous panel coverage for DID pre-trend windows
    continuity = con.execute(
        f"""
        WITH base AS (
            SELECT code6, pub_year
            FROM read_parquet('{output_parquet_path.as_posix()}')
            WHERE is_sh_sz_ashare AND NOT is_financial AND valid_text_postings_all_rel > 0
        ),
        per_firm AS (
            SELECT
                code6,
                COUNT(*) AS years_present,
                MIN(pub_year) AS first_year,
                MAX(pub_year) AS last_year,
                SUM(CASE WHEN pub_year IN (2014, 2015) THEN 1 ELSE 0 END) AS has_14_15,
                SUM(CASE WHEN pub_year BETWEEN 2016 AND 2017 THEN 1 ELSE 0 END) AS pre_16_17_cnt,
                SUM(CASE WHEN pub_year BETWEEN 2016 AND 2022 THEN 1 ELSE 0 END) AS span_16_22_cnt
            FROM base
            GROUP BY code6
        )
        SELECT
            COUNT(*) AS distinct_nonfin_ashare_firms,
            SUM(CASE WHEN has_14_15 > 0 THEN 1 ELSE 0 END) AS firms_with_2014_or_2015,
            SUM(CASE WHEN years_present = 9 THEN 1 ELSE 0 END) AS firms_balanced_2014_2022,
            SUM(CASE WHEN pre_16_17_cnt = 2 THEN 1 ELSE 0 END) AS firms_with_both_2016_2017,
            SUM(CASE WHEN span_16_22_cnt = 7 THEN 1 ELSE 0 END) AS firms_balanced_2016_2022
        FROM per_firm
        """
    ).fetchdf().iloc[0].to_dict()

    con.close()
    result = {
        "output_parquet": str(output_parquet_path),
        "panel_summary": {k: (int(v) if isinstance(v, (int,)) or (hasattr(v, "is_integer") and v.is_integer()) else round(float(v), 2)) for k, v in summary.items()},
        "panel_continuity": {k: int(v) for k, v in continuity.items()},
    }
    logger.info("Exported firm-year base panel to %s (%s)", output_parquet_path, result["panel_summary"])
    return result
