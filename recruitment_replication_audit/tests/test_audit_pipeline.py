"""Unit tests for recruitment replication audit normalization and validation rules."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from replication_audit.config import EXPECTED_YEARLY_COLUMNS
from replication_audit.panel_builder import (
    classify_stock_market,
    is_a_share_code,
    is_financial_industry,
    is_st_stock_abbr,
    is_valid_job_text,
    normalize_stock_code,
    parse_headcount,
)
from replication_audit.schema import inspect_csv_header


class TestStockCodeNormalization:
    """Tests for 6-digit A-share stock code standardization and classification."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("1", "000001"),
            (27, "000027"),
            ("921.0", "000921"),
            (" 601877 ", "601877"),
            ("688001", "688001"),
            ("830799", "830799"),
            ("", None),
            (None, None),
            ("nan", None),
            ("00001.HK", None),
            ("1234567", None),
        ],
    )
    def test_normalize_stock_code(self, raw: object, expected: str | None) -> None:
        assert normalize_stock_code(raw) == expected

    @pytest.mark.parametrize(
        ("code6", "expected_market", "sh_sz_only", "with_bse"),
        [
            ("600519", "SH_MAIN_A", True, True),
            ("688981", "SH_STAR_A", True, True),
            ("000001", "SZ_MAIN_SME_A", True, True),
            ("300750", "SZ_CHINEXT_A", True, True),
            ("830799", "BSE_A", False, True),
            ("920001", "BSE_A", False, True),
            ("200002", "B_SHARE", False, False),
            ("900901", "B_SHARE", False, False),
            ("INVALID", "INVALID", False, False),
        ],
    )
    def test_market_classification(
        self, code6: str, expected_market: str, sh_sz_only: bool, with_bse: bool
    ) -> None:
        assert classify_stock_market(code6) == expected_market
        assert is_a_share_code(code6, include_bse=False) is sh_sz_only
        assert is_a_share_code(code6, include_bse=True) is with_bse


class TestCleaningRules:
    """Tests for financial-sector, ST-flag, headcount, and text-validity helpers."""

    def test_financial_industry_detection(self) -> None:
        assert is_financial_industry("货币金融服务") is True
        assert is_financial_industry("资本市场服务") is True
        assert is_financial_industry("保险业") is True
        assert is_financial_industry("电气机械和器材制造业") is False
        assert is_financial_industry(None) is False

    def test_st_abbreviation_detection(self) -> None:
        assert is_st_stock_abbr("*ST康美") is True
        assert is_st_stock_abbr("ST易购") is True
        assert is_st_stock_abbr("平安银行") is False
        assert is_st_stock_abbr(None) is False

    @pytest.mark.parametrize(
        ("raw", "exp_val", "exp_tag"),
        [
            (None, None, "missing"),
            ("", None, "missing"),
            ("nan", None, "missing"),
            ("0", 0.0, "zero"),
            ("2", 2.0, "positive_int"),
            ("15.0", 15.0, "positive_int"),
            ("3人", 3.0, "positive_int"),
            ("2-4人", 3.0, "range_mean"),
            ("若干", None, "vague_text"),
            ("不限", None, "vague_text"),
            ("面谈详议", None, "unparseable"),
        ],
    )
    def test_parse_headcount(
        self, raw: object, exp_val: float | None, exp_tag: str
    ) -> None:
        val, tag = parse_headcount(raw)
        assert val == exp_val
        assert tag == exp_tag

    def test_valid_job_text(self) -> None:
        assert is_valid_job_text("算法工程师", "负责大语言模型训练与自然语言处理核心算法研发工作") is True
        assert is_valid_job_text("算法工程师", "面议") is False
        assert is_valid_job_text("", "负责大语言模型训练与自然语言处理核心算法研发工作") is False
        assert is_valid_job_text("算法工程师", None) is False


class TestSchemaValidation:
    """Tests for CSV header inspection and trailing empty column detection."""

    def test_detects_trailing_empty_column(self, tmp_path: Path) -> None:
        sample_csv = tmp_path / "sample_2016.csv"
        header_with_trailing = [*EXPECTED_YEARLY_COLUMNS, ""]
        with sample_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header_with_trailing)
            writer.writerow(["测试公司"] * len(header_with_trailing))

        report = inspect_csv_header(sample_csv, EXPECTED_YEARLY_COLUMNS)
        assert report.has_utf8_bom is True
        assert report.has_trailing_empty_column is True
        assert report.column_count == 24
        assert report.schema_matches_expected is False

    def test_clean_header_passes(self, tmp_path: Path) -> None:
        sample_csv = tmp_path / "sample_2022.csv"
        with sample_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(EXPECTED_YEARLY_COLUMNS)
            writer.writerow(["测试公司"] * len(EXPECTED_YEARLY_COLUMNS))

        report = inspect_csv_header(sample_csv, EXPECTED_YEARLY_COLUMNS)
        assert report.has_trailing_empty_column is False
        assert report.schema_matches_expected is True


class TestEndToEndPipeline:
    """Integration test covering profiling, panel export, feasibility matrix, and HTML rendering."""

    def test_synthetic_pipeline_end_to_end(self, tmp_path: Path) -> None:
        from replication_audit.config import EXPECTED_MERGED_COLUMNS
        from replication_audit.data_profiler import run_full_data_profile
        from replication_audit.panel_builder import build_clean_firm_year_panel
        from replication_audit.report_generator import generate_html_report
        from replication_audit.schema import audit_all_schemas
        from replication_audit.variable_feasibility import build_feasibility_matrix

        yearly_dir = tmp_path / "yearly"
        yearly_dir.mkdir()
        merged_csv = tmp_path / "merged.csv"

        base_rows = [
            # Valid A-share non-financial parent row (2016)
            {
                "企业名称": "中兴通讯股份有限公司",
                "股票简称": "中兴通讯",
                "关联股票代码": "63",
                "与上市公司关系": "上市公司本身",
                "上市公司行业": "计算机、通信和其他电子设备制造业",
                "招聘发布年份": "2016",
                "招聘结束年份": "2016.0",
                "招聘岗位": "芯片研发工程师",
                "工作城市": "深圳",
                "工作区域": "南山区",
                "最低月薪": "20000",
                "最高月薪": "35000",
                "职位描述": "负责基带芯片架构设计、Verilog仿真验证与流片调试工作。",
                "学历要求": "硕士",
                "要求经验": "3年",
                "招聘人数": "若干",
                "招聘类别": "",
                "初级分类": "",
                "来源平台": "马克数据网",
                "公司地点": "深圳",
                "工作地点": "深圳南山",
                "招聘发布日期": "2016-05-12",
                "招聘结束日期": "2016-06-12",
                "来源": "平台4",
            },
            # Exact duplicate of row 1 to verify deduplication
            {
                "企业名称": "中兴通讯股份有限公司",
                "股票简称": "中兴通讯",
                "关联股票代码": "63",
                "与上市公司关系": "上市公司本身",
                "上市公司行业": "计算机、通信和其他电子设备制造业",
                "招聘发布年份": "2016",
                "招聘结束年份": "2016.0",
                "招聘岗位": "芯片研发工程师",
                "工作城市": "深圳",
                "工作区域": "南山区",
                "最低月薪": "20000",
                "最高月薪": "35000",
                "职位描述": "负责基带芯片架构设计、Verilog仿真验证与流片调试工作。",
                "学历要求": "硕士",
                "要求经验": "3年",
                "招聘人数": "若干",
                "招聘类别": "",
                "初级分类": "",
                "来源平台": "马克数据网",
                "公司地点": "深圳",
                "工作地点": "深圳南山",
                "招聘发布日期": "2016-05-12",
                "招聘结束日期": "2016-06-12",
                "来源": "平台4",
            },
            # Financial A-share row (should be excluded from non-financial counts)
            {
                "企业名称": "平安银行股份有限公司",
                "股票简称": "平安银行",
                "关联股票代码": "1",
                "与上市公司关系": "上市公司本身",
                "上市公司行业": "货币金融服务",
                "招聘发布年份": "2016",
                "招聘结束年份": "2016.0",
                "招聘岗位": "风控专员",
                "工作城市": "深圳",
                "工作区域": "福田区",
                "最低月薪": "12000",
                "最高月薪": "18000",
                "职位描述": "负责零售信贷资产风险评估、模型监控与合规报表编制。",
                "学历要求": "本科",
                "要求经验": "2年",
                "招聘人数": "2",
                "招聘类别": "银行",
                "初级分类": "风控",
                "来源平台": "马克数据网",
                "公司地点": "深圳",
                "工作地点": "深圳福田",
                "招聘发布日期": "2016-08-01",
                "招聘结束日期": "2016-09-01",
                "来源": "平台2",
            },
        ]

        with merged_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(EXPECTED_MERGED_COLUMNS))
            writer.writeheader()
            writer.writerows(base_rows)

        yearly_2016 = yearly_dir / "上市公司招聘数据2016.csv"
        with yearly_2016.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([*EXPECTED_YEARLY_COLUMNS, ""])
            for row in base_rows:
                writer.writerow([row[col] for col in EXPECTED_YEARLY_COLUMNS] + [""])
            writer.writerow(["", "更多数据，尽在“马克数据网”"] + [""] * 22)

        schema_res = audit_all_schemas(yearly_dir, merged_csv)
        assert schema_res["yearly_files_with_trailing_empty_col"] == ["上市公司招聘数据2016.csv"]

        profile_res = run_full_data_profile(yearly_dir, merged_csv, threads=2)
        assert profile_res["total_merged_rows"] == 3
        assert profile_res["total_yearly_csv_rows"] == 4
        assert profile_res["row_diff_yearly_minus_merged"] == 1
        assert profile_res["window_2014_2022_summary"]["dedup_valid_text_rows"] == 2
        assert profile_res["yearly_watermark_footer_anomalies"][0]["has_ad_footer_row"] is True

        panel_parquet = tmp_path / "panel.parquet"
        panel_res = build_clean_firm_year_panel(merged_csv, panel_parquet, threads=2)
        assert panel_parquet.exists()
        assert panel_res["panel_summary"]["fy_sh_sz_nonfin_allrel"] == 1

        feasibility = build_feasibility_matrix(profile_res)
        assert len(feasibility) >= 10

        out_html = tmp_path / "report.html"
        generate_html_report(
            {
                "schema_audit": schema_res,
                "data_profile": profile_res,
                "panel_audit": panel_res,
                "variable_feasibility": feasibility,
            },
            out_html,
        )
        html_text = out_html.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in html_text
        assert "中兴通讯" not in html_text  # Report aggregates cleanly without leaking single rows
        assert "LDS_it" in html_text and "NT_it" in html_text

