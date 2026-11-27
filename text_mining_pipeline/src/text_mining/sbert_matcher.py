"""Stage-2 offline SBERT encoder and cosine-similarity occupation matcher.

Aligned strictly with Online Appendix Table 2 & Table 3 (`附录.docx`):
- Encodes Dadian (2022) pure main-task texts (`canonical_text`) and optional
  name+task texts strictly offline with `paraphrase-multilingual-mpnet-base-v2`;
- Compares three strategies:
  A) Raw job description vs. Dadian pure tasks (baseline without Stage-1);
  B) Stage-1 numbered task list vs. Dadian pure tasks (Appendix Table 2 method);
  C) Job title + Stage-1 numbered task list vs. Dadian occ_name + pure tasks;
- Maps matched sub-major codes to Appendix Table 3 five-class & LDS binary groups.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from text_mining.config import InferenceConfig
from text_mining.occupation_mapping import classify_sub_major_for_lds

logger = logging.getLogger(__name__)


def mean_pool_and_normalize(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute attention-masked mean pooling followed by L2 unit normalization."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    pooled = summed / counts
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


class OfflineSbertEncoder:
    """Strictly offline HuggingFace wrapper replicating Sentence-BERT encoding."""

    def __init__(self, model_dir: Path, max_length: int = 256) -> None:
        if not model_dir.exists():
            raise FileNotFoundError(f"Offline SBERT directory not found: {model_dir}")
        self.model_dir = model_dir
        self.max_length = max_length
        logger.info("Loading offline SBERT model from %s ...", model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
        self.model.eval()

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode a list of texts into an L2-normalized float32 matrix (N, D)."""
        if not texts:
            return np.empty((0, 768), dtype=np.float32)

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                outputs = self.model(**encoded)
                vecs = mean_pool_and_normalize(
                    outputs.last_hidden_state,
                    encoded["attention_mask"],
                )
                chunks.append(vecs.cpu().numpy().astype(np.float32))
        return np.vstack(chunks)


def top_k_cosine_search(
    query_vecs: np.ndarray,
    corpus_vecs: np.ndarray,
    k: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k indices and cosine scores assuming unit-normalized inputs."""
    sim_matrix = query_vecs @ corpus_vecs.T
    k_eff = min(k, sim_matrix.shape[1])
    top_idx = np.argpartition(-sim_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_arange = np.arange(sim_matrix.shape[0])[:, None]
    top_scores = sim_matrix[row_arange, top_idx]
    order = np.argsort(-top_scores, axis=1)
    sorted_idx = top_idx[row_arange, order]
    sorted_scores = top_scores[row_arange, order]
    return sorted_idx, sorted_scores


def get_or_build_corpus_embeddings(
    encoder: OfflineSbertEncoder,
    texts: list[str],
    cache_npy_path: Path,
    *,
    batch_size: int = 64,
    force_rebuild: bool = False,
    label: str = "Dadian corpus",
) -> tuple[np.ndarray, float]:
    """Encode corpus texts or load cached float32 embeddings if row count matches."""
    if not force_rebuild and cache_npy_path.exists():
        cached = np.load(cache_npy_path)
        if cached.shape[0] == len(texts):
            logger.info("Loaded cached %s embeddings %s from %s", label, cached.shape, cache_npy_path)
            return cached, 0.0

    logger.info("Encoding %d %s texts with offline SBERT...", len(texts), label)
    t0 = time.perf_counter()
    vecs = encoder.encode(texts, batch_size=batch_size)
    dt = time.perf_counter() - t0
    cache_npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_npy_path, vecs)
    logger.info("Encoded %d %s texts in %.2fs -> %s", len(texts), label, dt, cache_npy_path)
    return vecs, round(dt, 2)


def _summarize_strategy(
    scores_top1: np.ndarray,
    scores_top2: np.ndarray,
    matched_rows: pd.DataFrame,
    lds_groups: list[str],
    five_classes: list[str],
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    margins = scores_top1 - scores_top2
    thresh_stats = {
        f"ge_{t:.2f}": {
            "count": int((scores_top1 >= t).sum()),
            "retention_pct": round(100.0 * float((scores_top1 >= t).mean()), 2),
        }
        for t in thresholds
    }

    # LDS binary breakdown (all top-1 vs >=0.80 retained)
    def _lds_counts(mask: np.ndarray) -> dict[str, Any]:
        sub_g = [g for g, keep in zip(lds_groups, mask, strict=True) if keep]
        nr = sum(1 for g in sub_g if g == "非常规劳动力")
        r = sum(1 for g in sub_g if g == "常规劳动力")
        unlisted = sum(1 for g in sub_g if g == "未列入附表3")
        return {
            "non_routine_count": nr,
            "routine_count": r,
            "unlisted_count": unlisted,
            "sample_lds_ratio": round(nr / r, 3) if r > 0 else None,
        }

    five_dist = (
        pd.Series(five_classes)
        .value_counts()
        .reset_index()
        .rename(columns={"index": "five_class", 0: "count", "count": "count"})
    )
    # Normalize pandas >=2.0 value_counts column names safely
    five_dist.columns = ["five_class", "count"]

    return {
        "n_samples": int(len(scores_top1)),
        "mean_sim": round(float(scores_top1.mean()), 4),
        "median_sim": round(float(np.median(scores_top1)), 4),
        "p25_sim": round(float(np.percentile(scores_top1, 25)), 4),
        "p75_sim": round(float(np.percentile(scores_top1, 75)), 4),
        "min_sim": round(float(scores_top1.min()), 4),
        "max_sim": round(float(scores_top1.max()), 4),
        "mean_top1_top2_margin": round(float(margins.mean()), 4),
        "distinct_matched_occupations": int(matched_rows["occ_code"].nunique()),
        "digital_occ_matched_count": int(matched_rows["is_digital"].sum()),
        "threshold_retention": thresh_stats,
        "lds_breakdown_all": _lds_counts(np.ones(len(scores_top1), dtype=bool)),
        "lds_breakdown_ge_080": _lds_counts(scores_top1 >= 0.80),
        "five_class_distribution": five_dist.to_dict(orient="records"),
    }


def evaluate_matching_strategies(
    sample_df: pd.DataFrame,
    rewrites: list[dict[str, Any]],
    dadian_df: pd.DataFrame,
    dadian_tasks_vecs: np.ndarray,
    dadian_named_tasks_vecs: np.ndarray,
    encoder: OfflineSbertEncoder,
    cfg: InferenceConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run and compare three matching strategies with Appendix Table 3 LDS labels."""
    rewrite_map = {int(r["sample_id"]): r for r in rewrites}
    merged = sample_df.copy()
    merged["rewritten_text"] = merged["sample_id"].map(
        lambda sid: rewrite_map[int(sid)]["rewritten_text"]
    )
    merged["rewrite_latency_sec"] = merged["sample_id"].map(
        lambda sid: rewrite_map[int(sid)]["latency_sec"]
    )

    # Strategy A: Raw job_desc directly vs Dadian pure main_tasks
    raw_inputs = [str(row.job_desc).strip() for row in merged.itertuples(index=False)]
    # Strategy B (Appendix Table 2): Stage-1 numbered tasks vs Dadian pure main_tasks
    llm_only_inputs = merged["rewritten_text"].tolist()
    # Strategy C: Clean title + numbered tasks vs Dadian occ_name + pure main_tasks
    title_plus_llm_inputs = [
        f"{row.job_title}\n{row.rewritten_text}"
        for row in merged.itertuples(index=False)
    ]

    t0 = time.perf_counter()
    vecs_a = encoder.encode(raw_inputs, batch_size=cfg.sbert_batch_size)
    vecs_b = encoder.encode(llm_only_inputs, batch_size=cfg.sbert_batch_size)
    vecs_c = encoder.encode(title_plus_llm_inputs, batch_size=cfg.sbert_batch_size)
    encode_sec = round(time.perf_counter() - t0, 2)

    configs = [
        ("raw_baseline", vecs_a, dadian_tasks_vecs),
        ("llm_rewrite_paper", vecs_b, dadian_tasks_vecs),
        ("title_plus_llm", vecs_c, dadian_named_tasks_vecs),
    ]

    strategy_summaries: dict[str, Any] = {}
    for key, q_vecs, c_vecs in configs:
        top_idx, top_scores = top_k_cosine_search(q_vecs, c_vecs, k=2)
        top1_df = dadian_df.iloc[top_idx[:, 0]].reset_index(drop=True)
        top2_df = dadian_df.iloc[top_idx[:, 1]].reset_index(drop=True)

        mapped = [classify_sub_major_for_lds(code) for code in top1_df["sub_major_code"]]
        lds_groups = [m.lds_group for m in mapped]
        five_classes = [m.five_class_label for m in mapped]

        merged[f"{key}_occ_code"] = top1_df["occ_code"].values
        merged[f"{key}_occ_name"] = top1_df["occ_name"].values
        merged[f"{key}_sub_major_code"] = top1_df["sub_major_code"].values
        merged[f"{key}_sub_major"] = (
            top1_df["sub_major_code"] + " " + top1_df["sub_major_name"]
        ).values
        merged[f"{key}_major_code"] = top1_df["major_code"].values
        merged[f"{key}_five_class"] = five_classes
        merged[f"{key}_lds_group"] = lds_groups
        merged[f"{key}_is_digital"] = top1_df["is_digital"].values
        merged[f"{key}_sim"] = np.round(top_scores[:, 0], 4)
        merged[f"{key}_top2_name"] = top2_df["occ_name"].values
        merged[f"{key}_top2_sim"] = np.round(top_scores[:, 1], 4)

        strategy_summaries[key] = _summarize_strategy(
            top_scores[:, 0],
            top_scores[:, 1],
            top1_df,
            lds_groups,
            five_classes,
            cfg.eval_thresholds,
        )

    sim_diff_b_a = merged["llm_rewrite_paper_sim"] - merged["raw_baseline_sim"]
    sim_diff_c_a = merged["title_plus_llm_sim"] - merged["raw_baseline_sim"]
    agreement = {
        "sbert_encode_3x_samples_sec": encode_sec,
        "llm_vs_raw_mean_sim_delta": round(float(sim_diff_b_a.mean()), 4),
        "llm_vs_raw_improved_count": int((sim_diff_b_a > 0).sum()),
        "title_llm_vs_raw_mean_sim_delta": round(float(sim_diff_c_a.mean()), 4),
        "title_llm_vs_raw_improved_count": int((sim_diff_c_a > 0).sum()),
        "same_occ_code_raw_vs_llm_pct": round(
            100.0 * float((merged["raw_baseline_occ_code"] == merged["llm_rewrite_paper_occ_code"]).mean()),
            2,
        ),
        "same_sub_major_raw_vs_llm_pct": round(
            100.0 * float((merged["raw_baseline_sub_major_code"] == merged["llm_rewrite_paper_sub_major_code"]).mean()),
            2,
        ),
        "same_lds_group_raw_vs_llm_pct": round(
            100.0 * float((merged["raw_baseline_lds_group"] == merged["llm_rewrite_paper_lds_group"]).mean()),
            2,
        ),
        "same_lds_group_llm_vs_title_llm_pct": round(
            100.0 * float((merged["llm_rewrite_paper_lds_group"] == merged["title_plus_llm_lds_group"]).mean()),
            2,
        ),
    }

    return merged, {
        "strategies": strategy_summaries,
        "ablation_comparison": agreement,
    }
