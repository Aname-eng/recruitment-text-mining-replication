"""Unit tests for the two-stage recruitment text mining pipeline."""

from __future__ import annotations

import numpy as np
import torch

from text_mining.config import build_stage1_user_prompt
from text_mining.dadian_parser import parse_dadian_markdown, strip_page_footer_lines
from text_mining.sbert_matcher import mean_pool_and_normalize, top_k_cosine_search


class TestDadianParser:
    """Tests for running-footer removal and 4-level occupation extraction."""

    def test_strip_odd_and_even_page_footers(self) -> None:
        odd_page = "正文行一\n正文行二\n4\n4\n中华人民共和国\n职业分类大典（2022年版）\n"
        assert strip_page_footer_lines(odd_page) == ["正文行一", "正文行二"]

        even_page = "正文行三\n5\n1（GBM\n10000）\u3000企事业单位负责人\n"
        assert strip_page_footer_lines(even_page) == ["正文行三"]

    def test_parse_occupation_with_markers_and_wrapped_name(self) -> None:
        sample_md = """
<!-- PAGE 8 -->
第二大类
2-02（GBM
20200）
工程技术人员
2-02-10（GBM
20210）
信息通信工程技术人员
本小类包括下列职业:
2-02-10-12 人工智能工程技术人员
2-02-10-12\u3000人工智能工程技术
人员
S
从事与人工智能相关的算法、深度学习等技术研究和开发的人员。
主要工作任务:
1.研究、开发人工智能算法与系统;
2.搭建机器学习模型并进行训练优化。
本职业包含但不限于下列工种:
机器学习工程师
"""
        records = parse_dadian_markdown(sample_md)
        assert len(records) == 1
        rec = records[0]
        assert rec.occ_code == "2-02-10-12"
        assert rec.occ_name == "人工智能工程技术人员"
        assert rec.major_code == "2"
        assert rec.sub_major_code == "2-02"
        assert rec.minor_code == "2-02-10"
        assert rec.is_digital is True
        assert rec.is_green is False
        assert "算法、深度学习" in rec.definition
        assert "1.研究、开发人工智能算法与系统;" in rec.main_tasks
        assert "2.搭建机器学习模型并进行训练优化。" in rec.main_tasks
        assert "机器学习工程师" in rec.sub_jobs


class TestSbertMath:
    """Tests for mean pooling, L2 normalization, and top-k cosine search."""

    def test_mean_pool_ignores_padding_tokens(self) -> None:
        hidden = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]]])
        mask = torch.tensor([[1, 1, 0]])
        out = mean_pool_and_normalize(hidden, mask)
        assert out.shape == (1, 2)
        assert np.allclose(out.numpy(), np.array([[1.0, 0.0]]), atol=1e-6)

    def test_top_k_cosine_search_ordering(self) -> None:
        corpus = np.array(
            [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]],
            dtype=np.float32,
        )
        queries = np.array([[0.99, 0.141067], [0.1, 0.994987]], dtype=np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        idx, scores = top_k_cosine_search(queries, corpus, k=2)
        assert idx[0, 0] == 0 and idx[0, 1] == 1
        assert idx[1, 0] == 2 and idx[1, 1] == 1
        assert scores[0, 0] > scores[0, 1]
        assert scores[1, 0] > scores[1, 1]


def test_stage1_prompt_sanitizes_whitespace_and_truncates() -> None:
    prompt = build_stage1_user_prompt(" 算法  工程师 ", "A" * 1200, max_desc_chars=100)
    assert "算法 工程师" in prompt
    assert len(prompt) < 200


def test_checkpoint_loader_reads_valid_entries(tmp_path) -> None:
    import json
    from text_mining.llm_rewriter import load_checkpoint_results

    ckpt = tmp_path / "ckpt.jsonl"
    lines = [
        {"sample_id": 1, "rewritten_text": "1. 测试任务。", "prompt_tokens": 100, "completion_tokens": 30, "latency_sec": 2.5, "ok": True, "error_message": ""},
        {"sample_id": 2, "rewritten_text": "", "prompt_tokens": 0, "completion_tokens": 0, "latency_sec": 1.0, "ok": False, "error_message": "err"},
    ]
    ckpt.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines), encoding="utf-8")
    loaded = load_checkpoint_results(ckpt)
    assert list(loaded.keys()) == [1]
    assert loaded[1].rewritten_text == "1. 测试任务。"


class TestAppendixTable3Mapping:
    """Tests for Appendix Table 3 five-class and LDS binary mapping."""

    def test_non_routine_and_routine_sub_majors(self) -> None:
        from text_mining.occupation_mapping import classify_sub_major_for_lds

        assert classify_sub_major_for_lds("2-02").lds_group == "非常规劳动力"
        assert classify_sub_major_for_lds("2-02").five_class_label == "非常规分析型职业"
        assert classify_sub_major_for_lds("1-06").lds_group == "非常规劳动力"
        assert classify_sub_major_for_lds("2-06").five_class_label == "非常规互动型职业"
        # Explicit appendix rules: 4-04 & 4-07 map to routine labor
        assert classify_sub_major_for_lds("4-04").lds_group == "常规劳动力"
        assert classify_sub_major_for_lds("4-07").lds_group == "常规劳动力"
        assert classify_sub_major_for_lds("4-09").lds_group == "常规劳动力"
        assert classify_sub_major_for_lds("4-09").is_partial_split_note is True
        assert classify_sub_major_for_lds("6-25").lds_group == "常规劳动力"
        assert classify_sub_major_for_lds("1-01").lds_group == "未列入附表3"
        assert classify_sub_major_for_lds("2-08").lds_group == "未列入附表3"

    def test_attached_sl_marker_stripped_from_name(self) -> None:
        sample_md = """
<!-- PAGE 8 -->
2-02-21-05\u3000节水工程技术人员L
从事水资源节约利用的技术人员。
主要工作任务:
1.制定节水方案;
"""
        recs = parse_dadian_markdown(sample_md)
        assert len(recs) == 1
        assert recs[0].occ_name == "节水工程技术人员"
        assert recs[0].is_green is True
        assert recs[0].canonical_text.startswith("1.制定节水方案")


class TestManualAccuracyEvaluator:
    """Tests for blind template export and binary LDS accuracy/F1 computation."""

    def test_binary_lds_metrics_exact(self) -> None:
        import sys
        from pathlib import Path

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from evaluate_accuracy import compute_binary_lds_metrics

        gold = ["非常规劳动力", "非常规劳动力", "常规劳动力", "常规劳动力"]
        pred = ["非常规劳动力", "常规劳动力", "常规劳动力", "常规劳动力"]
        m = compute_binary_lds_metrics(gold, pred)
        assert m["n_evaluated"] == 4
        assert m["accuracy_pct"] == 75.0
        assert m["tp_nr"] == 1 and m["fn_nr"] == 1 and m["tn_r"] == 2 and m["fp_nr"] == 0
        assert m["non_routine_precision_pct"] == 100.0
        assert m["non_routine_recall_pct"] == 50.0
