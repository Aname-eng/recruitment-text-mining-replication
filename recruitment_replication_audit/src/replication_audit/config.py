"""Configuration and paper-grounded benchmark constants.

All benchmark figures in this module are extracted verbatim from the two
reference papers located in the workspace root directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AuditPaths:
    """File system paths for raw archives, temporary extraction, and outputs."""

    workspace_root: Path
    project_root: Path
    yearly_archive: Path
    merged_archive: Path
    temp_extract_root: Path
    yearly_csv_dir: Path
    merged_csv_dir: Path
    output_dir: Path
    metrics_json: Path
    html_report: Path
    seven_zip_bin: Path

    @classmethod
    def default(cls, workspace_root: Path | None = None) -> AuditPaths:
        """Construct portable archive, temporary, and output paths."""
        import shutil

        project = Path(__file__).resolve().parents[2]
        repo_root = project.parent
        root = workspace_root or (repo_root / "raw_data")
        tmp = project / "_tmp_audit_csv"
        out = project / "outputs"
        seven_zip = shutil.which("7z") or r"C:\Program Files\7-Zip\7z.exe"
        return cls(
            workspace_root=root,
            project_root=project,
            yearly_archive=root / "分年份保存数据.rar",
            merged_archive=root / "上市公司招聘大数据2014-2026.3.rar",
            temp_extract_root=tmp,
            yearly_csv_dir=tmp / "yearly",
            merged_csv_dir=tmp / "merged",
            output_dir=out,
            metrics_json=out / "audit_metrics.json",
            html_report=out / "论文变量复刻可行性审计报告.html",
            seven_zip_bin=Path(seven_zip),
        )


@dataclass(frozen=True)
class PaperBenchmark:
    """Published data-scale and sample-size benchmarks from the two papers."""

    paper_id: str
    short_title: str
    authors_journal: str
    sample_start_year: int
    sample_end_year: int
    raw_postings_claim: str
    preprocessed_postings_claim: str
    matched_postings_count: int
    baseline_firm_year_obs: int
    max_reported_firm_year_obs: int
    sanctioned_a_share_firms: int
    core_dv_name: str
    core_dv_formula: str


PAPER_1_BENCHMARK = PaperBenchmark(
    paper_id="paper1_jqte_2025",
    short_title="外部技术断供、工作任务与企业劳动力需求结构",
    authors_journal="张星民、张建清、刘小慧、吴新雨，《数量经济技术经济研究》2025年第9期，72-93页",
    sample_start_year=2014,
    sample_end_year=2022,
    raw_postings_claim="超2100万条（第74、81页）",
    preprocessed_postings_claim="约820万条（匹配上市公司+去重+删除无法提取文本，第81页）",
    matched_postings_count=7_011_365,
    baseline_firm_year_obs=16_270,
    max_reported_firm_year_obs=20_756,
    sanctioned_a_share_firms=127,
    core_dv_name="LDS_it（企业劳动力需求结构）",
    core_dv_formula="非常规劳动力招聘数量 / 常规劳动力招聘数量（非常规=非常规分析型+非常规互动型；常规=常规认知型+常规操作型+非常规操作型）",
)

PAPER_2_BENCHMARK = PaperBenchmark(
    paper_id="paper2_jwe_2025",
    short_title="大国战略竞争下的新质人才需求：来自大模型数据挖掘的证据",
    authors_journal="张建清、张星民、伍骏骞，《世界经济》2025年第9期，117-145页",
    sample_start_year=2014,
    sample_end_year=2022,
    raw_postings_claim="超2100万条（第120页，含51job/猎聘/智联/58/拉勾及CnOpenData）",
    preprocessed_postings_claim="未单独列报中间值（经去重与无法提取文本删除后进入两阶段LLM）",
    matched_postings_count=7_011_365,
    baseline_firm_year_obs=22_256,
    max_reported_firm_year_obs=22_256,
    sanctioned_a_share_firms=127,
    core_dv_name="NT_it（新质人才需求份额）",
    core_dv_formula="企业新质人才招聘数量 / 企业招聘总量（新质人才覆盖《大典2022》89个小类职业，占449个小类的19.82%）",
)

# Expected columns observed in initial archive inspection
EXPECTED_YEARLY_COLUMNS: tuple[str, ...] = (
    "企业名称",
    "股票简称",
    "关联股票代码",
    "与上市公司关系",
    "上市公司行业",
    "招聘发布年份",
    "招聘结束年份",
    "招聘岗位",
    "工作城市",
    "工作区域",
    "最低月薪",
    "最高月薪",
    "职位描述",
    "学历要求",
    "要求经验",
    "招聘人数",
    "招聘类别",
    "初级分类",
    "公司地点",
    "工作地点",
    "招聘发布日期",
    "招聘结束日期",
    "来源",
)

EXPECTED_MERGED_COLUMNS: tuple[str, ...] = (
    "企业名称",
    "股票简称",
    "关联股票代码",
    "与上市公司关系",
    "上市公司行业",
    "招聘发布年份",
    "招聘结束年份",
    "招聘岗位",
    "工作城市",
    "工作区域",
    "最低月薪",
    "最高月薪",
    "职位描述",
    "学历要求",
    "要求经验",
    "招聘人数",
    "招聘类别",
    "初级分类",
    "来源平台",
    "公司地点",
    "工作地点",
    "招聘发布日期",
    "招聘结束日期",
    "来源",
)

# CSRC financial industry names (used for standard A-share financial sector exclusion)
FINANCIAL_INDUSTRY_KEYWORDS: tuple[str, ...] = (
    "货币金融服务",
    "资本市场服务",
    "保险业",
    "其他金融业",
)

# A-share main/SME/ChiNext/STAR/BSE stock code prefixes (6-digit zero-padded)
A_SHARE_PREFIXES: tuple[str, ...] = (
    "000",
    "001",
    "002",
    "003",
    "300",
    "301",
    "600",
    "601",
    "603",
    "605",
    "688",
    "689",
)
BSE_PREFIXES: tuple[str, ...] = ("43", "83", "87", "92")

PAPER_SAMPLE_YEARS: tuple[int, ...] = tuple(range(2014, 2023))
ALL_ARCHIVE_YEARS: tuple[int, ...] = tuple(range(2014, 2027))
