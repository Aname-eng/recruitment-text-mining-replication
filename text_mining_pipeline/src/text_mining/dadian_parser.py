"""Parser for the 570-page National Occupational Classification Dictionary (2022).

Converts `大典.pdf` to cleaned Markdown (stripping running headers/footers) and
extracts every standard 4-level occupation record (major, sub-major, minor,
occupation code, name, S/L digital/green markers, definition, main tasks, and
canonical matching text).
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import fitz
import pandas as pd

logger = logging.getLogger(__name__)

_MAJOR_NAMES: dict[str, str] = {
    "1": "党的机关、国家机关、群众团体和社会组织、企事业单位负责人",
    "2": "专业技术人员",
    "3": "办事人员和有关人员",
    "4": "社会生产服务和生活服务人员",
    "5": "农、林、牧、渔业生产及辅助人员",
    "6": "生产制造及有关人员",
    "7": "军队人员",
    "8": "不便分类的其他从业人员",
}

_SUB_MAJOR_RE = re.compile(r"^([1-8]-\d{2})\s*[（(]GBM\s*\d+[）)]\s*(.*)$")
_MINOR_RE = re.compile(r"^([1-8]-\d{2}-\d{2})\s*[（(]GBM\s*\d+[）)]\s*(.*)$")
_OCC_HEAD_RE = re.compile(r"^([1-8]-\d{2}-\d{2}-\d{2})\u3000(.+)$")
_FOOTER_GBM_RE = re.compile(r"^[1-8]\s*[（(]GBM$")
_PURE_DIGITS_RE = re.compile(r"^\d+$")
_MARKER_ONLY_RE = re.compile(r"^([SL])(?:\s+([SL]))?$")


@dataclass
class OccupationRecord:
    """One parsed standard occupation entry from Dadian (2022)."""

    occ_code: str
    occ_name: str
    major_code: str
    major_name: str
    sub_major_code: str
    sub_major_name: str
    minor_code: str
    minor_name: str
    is_digital: bool
    is_green: bool
    definition: str
    main_tasks: str
    sub_jobs: str
    canonical_text: str


def strip_page_footer_lines(page_text: str) -> list[str]:
    """Remove fixed running footers/page numbers from a single Dadian body page."""
    raw_lines = [line.strip() for line in page_text.splitlines()]
    lines = [line for line in raw_lines if line]
    if not lines:
        return []

    # Pattern A (odd pages): ['4', '4', '中华人民共和国', '职业分类大典（2022年版）']
    if (
        len(lines) >= 2
        and lines[-1] == "职业分类大典（2022年版）"
        and lines[-2] == "中华人民共和国"
    ):
        lines = lines[:-2]
        while lines and _PURE_DIGITS_RE.match(lines[-1]) and len(lines[-1]) <= 3:
            lines.pop()

    # Pattern B (even pages): ['<page_no>', '1（GBM', '10000）\u3000<major_name>']
    if len(lines) >= 2 and "）" in lines[-1] and _FOOTER_GBM_RE.match(lines[-2]):
        lines = lines[:-2]
        while lines and _PURE_DIGITS_RE.match(lines[-1]) and len(lines[-1]) <= 3:
            lines.pop()

    return lines


def _join_wrapped_chinese(lines: list[str]) -> str:
    """Join wrapped PDF lines without injecting spaces between CJK characters."""
    cleaned: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if cleaned:
            prev = cleaned[-1]
            # Keep space only when joining ASCII alphanumeric tokens
            if prev[-1].isascii() and prev[-1].isalnum() and s[0].isascii() and s[0].isalnum():
                cleaned[-1] = prev + " " + s
            else:
                cleaned[-1] = prev + s
        else:
            cleaned.append(s)
    return "".join(cleaned)


def convert_dadian_pdf_to_markdown(pdf_path: Path, md_out_path: Path) -> str:
    """Convert 大典.pdf into a clean page-delimited UTF-8 Markdown file."""
    md_out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    chunks = ["# 中华人民共和国职业分类大典（2022年版）\n"]
    for idx, page in enumerate(doc, start=1):
        chunks.append(f"\n<!-- PAGE {idx} -->\n")
        chunks.append(page.get_text("text"))
    full_md = "\n".join(chunks)
    md_out_path.write_text(full_md, encoding="utf-8")
    logger.info("Converted %s (%d pages) to Markdown at %s", pdf_path.name, len(doc), md_out_path)
    return full_md


def _merge_split_gbm_headers(lines: list[str]) -> list[str]:
    """Merge multi-line GBM header blocks like '2-02-11（GBM' + '20211）' + '电气工程技术人员'."""
    merged: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        cur = lines[i]
        # Case: '2-02-11（GBM' followed by '20211）'
        if re.match(r"^[1-8](?:-\d{2}){1,2}\s*[（(]GBM$", cur) and i + 1 < n and re.match(r"^\d+[）)]", lines[i + 1]):
            combined = f"{cur} {lines[i + 1]}"
            i += 2
            # If no title on the same line, pull the next line as title when it's not a code/body line
            if combined.endswith(("）", ")")) and i < n and not re.match(r"^[1-8]-\d{2}", lines[i]):
                combined = f"{combined} {lines[i]}"
                i += 1
            merged.append(combined)
            continue
        merged.append(cur)
        i += 1
    return merged


def parse_dadian_markdown(md_text: str) -> list[OccupationRecord]:
    """Parse all 4-segment standard occupation entries from Dadian Markdown text."""
    # Body starts at PAGE 8 ("第一大类")
    body_idx = md_text.find("<!-- PAGE 8 -->")
    body_text = md_text[body_idx:] if body_idx != -1 else md_text

    # Clean each page footer individually
    page_blocks = re.split(r"<!-- PAGE \d+ -->", body_text)
    all_lines: list[str] = []
    for blk in page_blocks:
        all_lines.extend(strip_page_footer_lines(blk))
    all_lines = _merge_split_gbm_headers(all_lines)

    sub_major_map: dict[str, str] = {}
    minor_map: dict[str, str] = {}
    records: list[OccupationRecord] = []

    i = 0
    n = len(all_lines)
    while i < n:
        line = all_lines[i]

        m_sub = _SUB_MAJOR_RE.match(line)
        if m_sub:
            sub_major_map[m_sub.group(1)] = m_sub.group(2).strip()
            i += 1
            continue

        m_min = _MINOR_RE.match(line)
        if m_min:
            minor_map[m_min.group(1)] = m_min.group(2).strip()
            i += 1
            continue

        m_occ = _OCC_HEAD_RE.match(line)
        if not m_occ:
            i += 1
            continue

        occ_code = m_occ.group(1)
        occ_name_raw = m_occ.group(2).strip()
        is_digital = False
        is_green = False

        # Check trailing inline S/L markers on title line
        m_tail = re.search(r"[\s\u3000]+([SL])(?:\s+([SL]))?$", occ_name_raw)
        if m_tail:
            flags = {g for g in m_tail.groups() if g}
            is_digital = is_digital or ("S" in flags)
            is_green = is_green or ("L" in flags)
            occ_name_raw = occ_name_raw[: m_tail.start()].strip()

        # Collect body lines belonging to this occupation until next section header or occupation
        i += 1
        entry_lines: list[str] = []
        while i < n:
            nxt = all_lines[i]
            if (
                _OCC_HEAD_RE.match(nxt)
                or _MINOR_RE.match(nxt)
                or _SUB_MAJOR_RE.match(nxt)
                or re.match(r"^第[一二三四五六七八]大类$", nxt)
                or re.match(r"^[1-8]\s*[（(]GBM", nxt)
            ):
                break
            entry_lines.append(nxt)
            i += 1

        # Handle wrapped occupation title continuation & standalone S/L marker lines at start
        def_lines: list[str] = []
        task_lines: list[str] = []
        subjob_lines: list[str] = []
        section = "title_or_def"

        for el in entry_lines:
            if el in {"主要工作任务:", "主要工作任务："}:
                section = "tasks"
                continue
            if el.startswith("本职业包含但不限于下列工种"):
                section = "subjobs"
                continue
            m_mk = _MARKER_ONLY_RE.match(el)
            if m_mk and section == "title_or_def":
                flags = {g for g in m_mk.groups() if g}
                is_digital = is_digital or ("S" in flags)
                is_green = is_green or ("L" in flags)
                continue

            if section == "title_or_def":
                # If title wrapped onto next short line before definition starts
                if (
                    not def_lines
                    and len(el) <= 10
                    and not el.startswith(("从事", "在", "对", "操作", "使用", "运用", "进行", "负责", "利用", "按"))
                    and "。" not in el
                    and "，" not in el
                    and "," not in el
                ):
                    occ_name_raw += el
                else:
                    def_lines.append(el)
            elif section == "tasks":
                task_lines.append(el)
            else:
                subjob_lines.append(el)

        # Clean any stray S/L suffix attached without space (e.g. '节水工程技术人员L')
        occ_name = re.sub(r"[\s\u3000]+", "", occ_name_raw)
        while occ_name and occ_name[-1] in {"S", "L"} and len(occ_name) > 2:
            if occ_name[-1] == "S":
                is_digital = True
            else:
                is_green = True
            occ_name = occ_name[:-1]

        definition = _join_wrapped_chinese(def_lines)
        # Keep numbered tasks nicely separated
        tasks_joined = _join_wrapped_chinese(task_lines)
        tasks_formatted = re.sub(r"(?<!^)(\d+\.)", r"\n\1", tasks_joined).strip()
        sub_jobs = " ".join(subjob_lines).strip()

        major_code = occ_code.split("-")[0]
        sub_major_code = "-".join(occ_code.split("-")[:2])
        minor_code = "-".join(occ_code.split("-")[:3])

        # Pure task text aligned with Appendix Table 2 (fallback to definition for the 11 taskless entries)
        canonical_text = tasks_formatted if tasks_formatted else definition

        records.append(
            OccupationRecord(
                occ_code=occ_code,
                occ_name=occ_name,
                major_code=major_code,
                major_name=_MAJOR_NAMES.get(major_code, ""),
                sub_major_code=sub_major_code,
                sub_major_name=sub_major_map.get(sub_major_code, ""),
                minor_code=minor_code,
                minor_name=minor_map.get(minor_code, ""),
                is_digital=is_digital,
                is_green=is_green,
                definition=definition,
                main_tasks=tasks_formatted,
                sub_jobs=sub_jobs,
                canonical_text=canonical_text,
            )
        )

    return records


def build_dadian_table(
    pdf_path: Path,
    md_cache_path: Path,
    parquet_out_path: Path,
) -> dict[str, Any]:
    """End-to-end convert, parse, validate, and export Dadian (2022) occupations."""
    if md_cache_path.exists() and md_cache_path.stat().st_size > 500_000:
        md_text = md_cache_path.read_text(encoding="utf-8")
    else:
        md_text = convert_dadian_pdf_to_markdown(pdf_path, md_cache_path)

    records = parse_dadian_markdown(md_text)
    df = pd.DataFrame([asdict(r) for r in records])
    parquet_out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_out_path, index=False)

    summary = {
        "total_occupations": int(len(df)),
        "distinct_major_classes": int(df["major_code"].nunique()),
        "distinct_sub_major_classes": int(df["sub_major_code"].nunique()),
        "distinct_minor_classes": int(df["minor_code"].nunique()),
        "digital_occupations_S": int(df["is_digital"].sum()),
        "green_occupations_L": int(df["is_green"].sum()),
        "with_nonempty_definition": int((df["definition"].str.len() > 0).sum()),
        "with_nonempty_tasks": int((df["main_tasks"].str.len() > 0).sum()),
        "avg_canonical_text_chars": round(float(df["canonical_text"].str.len().mean()), 1),
        "major_class_breakdown": (
            df.groupby(["major_code", "major_name"]).size().reset_index(name="count").to_dict(orient="records")
        ),
    }
    logger.info("Parsed Dadian (2022): %s", {k: v for k, v in summary.items() if k != "major_class_breakdown"})
    return summary
