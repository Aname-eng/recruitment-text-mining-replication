"""Appendix Table 3 occupation-to-task and LDS binary mapping (Zhang et al., 2025a).

Source: Online Appendix (`附录.docx`), Appendix 3, Table 3 ("职业分类体系"),
mapping 62 enterprise-related sub-major codes (中类 GBM3) from Dadian (2022)
into 5 task-based occupation categories and the 2-group LDS numerator/denominator.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskClassification:
    """Task-type and LDS binary classification for a Dadian sub-major code."""

    five_class_label: str
    lds_group: str  # "非常规劳动力" | "常规劳动力" | "未列入附表3"
    is_partial_split_note: bool = False


# Appendix Table 3 exact mapping
NON_ROUTINE_ANALYTICAL: frozenset[str] = frozenset(
    {"2-01", "2-02", "2-03", "2-04", "2-05"}
)
NON_ROUTINE_INTERACTIVE: frozenset[str] = frozenset(
    {"1-06", "2-06", "2-07", "2-09", "2-10"}
)
NON_ROUTINE_MANUAL_PURE: frozenset[str] = frozenset(
    {"4-03", "4-13", "4-14"}
)
# 4-09 and 4-10 appear in both 非常规操作型 and 常规操作型 in Appendix Table 3;
# both fall into the LDS denominator ("常规劳动力").
MANUAL_SHARED_SUB_MAJORS: frozenset[str] = frozenset({"4-09", "4-10"})
ROUTINE_COGNITIVE: frozenset[str] = frozenset(
    {"3-01", "3-02", "4-01", "4-05", "4-06", "4-07"}
)
ROUTINE_MANUAL_PURE: frozenset[str] = frozenset(
    {
        "4-02",
        "4-04",
        "4-08",
        "4-11",
        "4-12",
        "5-01",
        "5-02",
        "5-03",
        "5-04",
        "5-05",
        *(f"6-{i:02d}" for i in range(1, 32)),
    }
)


def classify_sub_major_for_lds(sub_major_code: str) -> TaskClassification:
    """Map a Dadian 2-segment sub-major code (e.g. '2-02') using Appendix Table 3."""
    code = str(sub_major_code).strip()
    if code in NON_ROUTINE_ANALYTICAL:
        return TaskClassification("非常规分析型职业", "非常规劳动力")
    if code in NON_ROUTINE_INTERACTIVE:
        return TaskClassification("非常规互动型职业", "非常规劳动力")
    if code in NON_ROUTINE_MANUAL_PURE:
        return TaskClassification("非常规操作型职业", "常规劳动力")
    if code in MANUAL_SHARED_SUB_MAJORS:
        return TaskClassification(
            "非常规/常规操作型职业（附表3拆分类）",
            "常规劳动力",
            is_partial_split_note=True,
        )
    if code in ROUTINE_COGNITIVE:
        return TaskClassification("常规认知型职业", "常规劳动力")
    if code in ROUTINE_MANUAL_PURE:
        return TaskClassification("常规操作型职业", "常规劳动力")
    return TaskClassification("未列入附表3（非企业经营/兜底类）", "未列入附表3")
