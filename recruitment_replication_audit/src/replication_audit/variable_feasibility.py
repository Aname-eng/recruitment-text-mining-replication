"""Variable-level replication feasibility matrix for Zhang et al. (2025a, 2025b).

Evaluates every variable required by both papers against:
1. Whether the raw fields exist in the current local recruitment archives;
2. What external reference dictionaries, APIs/GPUs, or databases are missing;
3. Empirical data-quality caveats observed from full-archive DuckDB profiling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class VariableRequirement:
    """Structured specification and replication status of one paper variable."""

    paper: str
    category: str
    symbol: str
    name: str
    paper_definition: str
    paper_source_page: str
    local_data_support: str
    status: str  # "条件可复刻" | "部分可构造（缺核心映射/算力）" | "不可直接复刻（缺外部数据）"
    missing_dependencies: str
    empirical_caveats: str


def build_feasibility_matrix(audit_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Build variable-level feasibility assessments grounded in measured audit stats."""
    yearly_stats = {
        str(row["year"]): row for row in audit_metrics.get("yearly_breakdown", [])
    }
    r2014 = yearly_stats.get("2014", {}).get("raw_rows", 0)
    r2015 = yearly_stats.get("2015", {}).get("raw_rows", 0)
    f2014 = yearly_stats.get("2014", {}).get("a_share_nonfin_firms", 0)
    f2015 = yearly_stats.get("2015", {}).get("a_share_nonfin_firms", 0)

    win = audit_metrics.get("window_2014_2022_summary", {})
    raw_14_22 = win.get("raw_rows", 0)
    dedup_valid_14_22 = win.get("dedup_valid_text_rows", 0)
    panel_all_14_22 = win.get("firm_year_obs_all_relations_nonfin_ashare", 0)
    panel_self_14_22 = win.get("firm_year_obs_self_only_nonfin_ashare", 0)
    desc_nonnull_rate = win.get("desc_valid_rate_pct", 0.0)
    headcount_missing_rate = win.get("headcount_missing_or_zero_rate_pct", 0.0)

    data_gap_note = (
        f"实测2014-2022年原始记录{raw_14_22:,}条、去重且含有效文本{dedup_valid_14_22:,}条"
        f"（职位描述有效率{desc_nonnull_rate:.1f}%）；但2014年仅{r2014:,}条/{f2014}家非金融A股、"
        f"2015年仅{r2015:,}条/{f2015}家，与论文2014年起算的面板及DID事前趋势窗口存在严重断档。"
        f"全关系口径非金融A股企业-年面板为{panel_all_14_22:,}个（仅上市公司本身口径为{panel_self_14_22:,}个）。"
        f"此外，招聘人数缺失或为0占比达{headcount_missing_rate:.1f}%，需以招聘岗位条数而非招聘人数汇总。"
    )

    items: list[VariableRequirement] = [
        # ==================== 论文1：张星民等（数量经济技术经济研究 2025.09） ====================
        VariableRequirement(
            paper="论文1（数量经济技术经济研究 2025）",
            category="被解释变量",
            symbol="LDS_it",
            name="企业劳动力需求结构",
            paper_definition="非常规劳动力招聘数量 / 常规劳动力招聘数量（非常规=非常规分析型+非常规互动型；常规=常规认知型+常规操作型+非常规操作型）",
            paper_source_page="第81-83页、表1",
            local_data_support="具备核心文本原料（关联股票代码、企业名称、招聘发布年份、招聘岗位、职位描述）",
            status="部分可构造（缺核心映射/算力）",
            missing_dependencies=(
                "1) 《中华人民共和国职业分类大典（2022年版）》1639个标准职业描述文本；"
                "2) 论文附表3（在线附录）中《大典》中类—ISCO-08—O*NET五类职业完整映射表；"
                "3) ChatGLM2-6B与SBERT(paraphrase-multilingual-mpnet-base-v2)全量千万级推理算力（本机无CUDA GPU）"
            ),
            empirical_caveats=data_gap_note,
        ),
        VariableRequirement(
            paper="论文1（数量经济技术经济研究 2025）",
            category="机制变量（招聘侧）",
            symbol="Nr_C, Nr_E, R_E",
            name="新增非常规职业种类数、非常规与常规招聘需求数",
            paper_definition="Nr_C为企业每年新增非常规职业招聘种类数；Nr_E、R_E为非常规与常规劳动力年度招聘需求数",
            paper_source_page="第86-87页、表3(1)(3)(8)",
            local_data_support="与LDS_it共享同一套清洗后的企业-年份招聘文本底座",
            status="部分可构造（缺核心映射/算力）",
            missing_dependencies="同LDS_it：缺《大典2022》1639职业文本、在线附录五类映射表及大模型推理算力",
            empirical_caveats=(
                f"Nr_C依赖跨年增量比较（当年较历史既有职业的新增种类），由于2014-2015年仅{r2014}+{r2015}条记录，"
                "2016年将成为事实上的首次观测年，早期基期职业集合严重不全。"
            ),
        ),
        VariableRequirement(
            paper="论文1（数量经济技术经济研究 2025）",
            category="机制变量（招聘侧）",
            symbol="CET_C, CET_E",
            name="关键和新兴技术（CET）新增职业种类与招聘需求数",
            paper_definition="依据美国政府关键和新兴技术清单检索《大典》职业工作任务，识别CET职业并计算新增种类与招聘数",
            paper_source_page="第86页、表3(2)(4)",
            local_data_support="具备招聘文本底座",
            status="部分可构造（缺核心映射/算力）",
            missing_dependencies="除《大典2022》与大模型匹配外，额外缺少美国关键和新兴技术(CET)清单与《大典》1639职业的对应关系表",
            empirical_caveats="同样受2014-2015年样本断档影响。",
        ),
        VariableRequirement(
            paper="论文1（数量经济技术经济研究 2025）",
            category="核心解释变量",
            symbol="Blockade_it",
            name="外部技术断供虚拟变量",
            paper_definition="企业首次被列入美国13类涉华制裁清单（A股127家涉及6类清单）当年及之后赋1，否则为0",
            paper_source_page="第83-84页",
            local_data_support="现有数据仅提供上市公司股票代码与企业名称（用于后续匹配），不含任何制裁清单字段",
            status="不可直接复刻（缺外部数据）",
            missing_dependencies="需外部采集美国国务院、财政部、商务部、国防部历年涉华制裁清单并完成中英文实体与上市公司（含子公司）映射",
            empirical_caveats="招聘数据包含“上市公司本身”与“上市公司的子公司/联营/合营企业”关系字段，匹配制裁实体时需明确合并口径。",
        ),
        VariableRequirement(
            paper="论文1（数量经济技术经济研究 2025）",
            category="机制与异质性变量（外部）",
            symbol="ΔIUP, ΔIQ, ΔRP, 供应链集中度, 产品多元化, 政府补贴",
            name="进口管制均价/数量变化、研发营业成本比增量及三项异质性分组变量",
            paper_definition="CEPII-BACI行业美国管制商品价格与数量；研发费用/营业成本；前五大供应商采购占比；营收/利润超10%产品数；政府补助金额",
            paper_source_page="第86-89页、表3-表4",
            local_data_support="现有招聘数据包中完全不包含财务、海关贸易、供应链或政府补助字段",
            status="不可直接复刻（缺外部数据）",
            missing_dependencies="需外部接入CEPII-BACI贸易库、美国出口管制商品清单及CSMAR/CNRDS/上市公司年报财务与供应链库",
            empirical_caveats="招聘数据包提供了“上市公司行业”字段（CSRC行业名称），可供后续对接行业级贸易数据。",
        ),
        VariableRequirement(
            paper="论文1（数量经济技术经济研究 2025）",
            category="微观与宏观控制变量",
            symbol="Size, Age, Roa, Tobin, Lev, Soe, Top1, Gjob, Wage, Robot, Digit, Open; Pgdp, Indus, Pop, Edu, Fin",
            name="12个企业层面控制变量 + 5个城市层面控制变量（含ST/ST*及财务异常剔除）",
            paper_definition="涵盖企业规模、上市年限、盈利/成长/杠杆/所有制/股权集中度、就业增长率、工资、工业机器人、数字化指数、海外业务，以及城市人均GDP、三产占比、人口、教育支出、金融发展",
            paper_source_page="第84-85页",
            local_data_support="现有数据仅含股票代码、股票简称（可用于粗判ST但非历史逐年ST状态）、上市公司行业与工作城市；缺乏全部财报与宏观统计变量",
            status="不可直接复刻（缺外部数据）",
            missing_dependencies="需外部接入CSMAR、CNRDS、Wind（含历年ST/*ST标识、工业机器人IFR渗透度、年报数字化词频）及EPS/城市统计公报",
            empirical_caveats="现有数据中的“股票简称”属于单时点快照而非逐年历史状态，执行ST/*ST剔除须对接CSMAR年度状态表。",
        ),
        # ==================== 论文2：张建清等（世界经济 2025.09） ====================
        VariableRequirement(
            paper="论文2（世界经济 2025）",
            category="被解释变量",
            symbol="NT_it",
            name="企业新质人才需求份额",
            paper_definition="企业新质人才招聘数量 / 企业招聘总量（先经O*NET-ISCO08-大典筛选非常规职业，再细化至《大典2022》89个小类职业，占449个小类的19.82%）",
            paper_source_page="第120-123、130-131页、表2",
            local_data_support="具备核心文本原料（关联股票代码、招聘发布年份、招聘岗位、职位描述）",
            status="部分可构造（缺核心映射/算力）",
            missing_dependencies=(
                "1) 《大典2022》1639个标准职业描述文本；"
                "2) 论文在线附录中89个新质人才小类国标分类码完整清单（正文仅列举典型职业示例）；"
                "3) ChatGLM2-6B + SBERT全量语义匹配算力"
            ),
            empirical_caveats=data_gap_note,
        ),
        VariableRequirement(
            paper="论文2（世界经济 2025）",
            category="异质性与技能方向变量（招聘侧）",
            symbol="高技术/高效能/高质量份额; Category_it; 数字技术三类份额",
            name="三类新质人才份额、新增新质职业种类数对数、三类数字技术人才份额",
            paper_definition="高技术/高效能/高质量新质人才占比；较既往年份新增新质职业种类数取对数；数字技术创新型/融合型/技能改进型职业占比",
            paper_source_page="第134-136、140页、表3/表4/表7",
            local_data_support="与NT_it共享同一套企业-年份招聘文本底座",
            status="部分可构造（缺核心映射/算力）",
            missing_dependencies="除《大典2022》与大模型分类外，缺在线附录中89个小类的三类细分标签及《大典2022》数字技术职业三类细分码表",
            empirical_caveats="Category_it涉及跨年新增职业计数，同样受2014-2015年严重断档影响。",
        ),
        VariableRequirement(
            paper="论文2（世界经济 2025）",
            category="核心解释变量",
            symbol="Sanction_it, Sanction^j_it",
            name="美国清单式制裁虚拟变量及6类分清单虚拟变量",
            paper_definition="涵盖UVL、EL、MEU、CCMC、NS-CMIC、SDN（含SDN 50%穿透规则），首次列入当年及之后=1，剔除中途移出清单企业",
            paper_source_page="第124、131-132、136页、表1、图1",
            local_data_support="现有数据不含制裁清单信息",
            status="不可直接复刻（缺外部数据）",
            missing_dependencies="需外部采集1997年以来美国各部门涉华制裁清单、联邦公报及SDN 50%股权穿透数据",
            empirical_caveats="无招聘数据直接支撑。",
        ),
        VariableRequirement(
            paper="论文2（世界经济 2025）",
            category="机制/异质性/拓展变量（外部）",
            symbol="Revenue, Imprice, 技术密集型, OP-TFP, 供应链上下游, 宏观就业外推",
            name="主营业务收入、受控物项进口均价、技术密集度、全要素生产率、前五大供应商/客户、人口普查就业",
            paper_definition="主营业务收入对数；《商业管制清单》3379种物项+CEPII-BACI进口均价对数；施新政等(2019)技术密集型；OP法TFP；上市公司前五大供应商/客户配对；人口普查与行业就业包络反推",
            paper_source_page="第133-141页、表3/表5/表6/表8",
            local_data_support="现有招聘数据包中不含财务、海关贸易、供应链上下游名单或人口普查数据",
            status="不可直接复刻（缺外部数据）",
            missing_dependencies="需外部接入CSMAR/Wind财务与供应链数据库、美国CCL 3379清单+CEPII-BACI贸易库及国家统计局人口普查/行业就业数据",
            empirical_caveats="无招聘数据直接支撑。",
        ),
        VariableRequirement(
            paper="论文2（世界经济 2025）",
            category="微观与宏观控制变量",
            symbol="Size, Age, Roa, Tobin, Lev, Soe, Top1; Pgdp, Indus, Wage, Edu, Fin, Open",
            name="7个企业层面控制变量 + 6个城市层面控制变量",
            paper_definition="企业规模、上市年限、ROA、TobinQ、资产负债率、国有控股、第一大股东持股；城市人均GDP、三产占比、城镇职工平均工资、教育支出占比、存贷款/GDP、货物进出口/GDP",
            paper_source_page="第131-132页",
            local_data_support="现有招聘数据不含财务与宏观统计变量",
            status="不可直接复刻（缺外部数据）",
            missing_dependencies="需外部接入CSMAR、Wind、CNRDS、EPS及各城市统计公报",
            empirical_caveats="论文2中Wage与Open为城市层面指标，与论文1中位于企业层面存在口径差异，后续补数时需分别构造。",
        ),
    ]
    return [asdict(item) for item in items]
