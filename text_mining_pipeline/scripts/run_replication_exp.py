"""CLI entry point to run the Appendix-aligned two-stage text mining experiment.

Examples:
    # Continue from the bundled 36-sample checkpoint up to 60 samples (GPU/Vulkan):
    python text_mining_pipeline/scripts/run_replication_exp.py --limit 60

    # Pure CPU mode (no GPU offloading):
    python text_mining_pipeline/scripts/run_replication_exp.py --limit 60 --n-gpu-layers 0

    # Custom model or sample file paths:
    python text_mining_pipeline/scripts/run_replication_exp.py --limit 100 \\
        --sample-file my_sample.parquet --gguf-model D:/models/qwen.gguf
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from text_mining.config import InferenceConfig, PipelinePaths  # noqa: E402
from text_mining.dadian_parser import build_dadian_table  # noqa: E402
from text_mining.llm_rewriter import run_batch_rewriting  # noqa: E402
from text_mining.report_generator import generate_experiment_html_report  # noqa: E402
from text_mining.sbert_matcher import (  # noqa: E402
    OfflineSbertEncoder,
    evaluate_matching_strategies,
    get_or_build_corpus_embeddings,
)

logger = logging.getLogger("run_replication_exp")


def configure_logging(verbose: bool) -> None:
    """Set up structured timestamped console logging."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse portable CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Replicate Zhang et al. (2025a) Appendix-aligned two-stage text mining."
    )
    parser.add_argument("--limit", type=int, default=36, help="Number of postings to process (default: 36).")
    parser.add_argument("--port", type=int, default=8089, help="Localhost port for llama-server (default: 8089).")
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=99,
        help="GPU layers to offload in llama-server (99 for full GPU, 0 for CPU-only).",
    )
    parser.add_argument("--data-root", type=Path, default=None, help="Folder containing 大典.pdf and raw RARs.")
    parser.add_argument("--gguf-model", type=Path, default=None, help="Path to local GGUF LLM file.")
    parser.add_argument("--llama-server", type=Path, default=None, help="Path to llama-server binary.")
    parser.add_argument("--sbert-dir", type=Path, default=None, help="Path to local offline SBERT directory.")
    parser.add_argument("--sample-file", type=Path, default=None, help="Optional custom .parquet or .csv sample file.")
    parser.add_argument(
        "--force-rebuild-dadian",
        action="store_true",
        help="Force re-parsing 大典.pdf and re-encoding occupation embeddings.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def _load_sample_dataframe(sample_path: Path, limit: int) -> pd.DataFrame:
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample file not found: {sample_path}")
    if sample_path.suffix.lower() == ".csv":
        df = pd.read_csv(sample_path, encoding="utf-8-sig")
    else:
        df = pd.read_parquet(sample_path)
    return df.head(limit).copy()


def _load_or_build_dadian(paths: PipelinePaths, force_rebuild: bool) -> tuple[pd.DataFrame, dict]:
    if not force_rebuild and paths.dadian_parquet.exists():
        df = pd.read_parquet(paths.dadian_parquet)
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
        logger.info("Loaded pre-parsed Dadian (2022) table (%d occupations).", len(df))
        return df, summary

    summary = build_dadian_table(
        pdf_path=paths.dadian_pdf,
        md_cache_path=paths.dadian_md_cache,
        parquet_out_path=paths.dadian_parquet,
    )
    return pd.read_parquet(paths.dadian_parquet), summary


def main(argv: list[str] | None = None) -> int:
    """Execute Dadian loading, Stage-1 rewriting, Stage-2 matching, and HTML reporting."""
    args = parse_args(argv)
    configure_logging(args.verbose)
    paths = PipelinePaths.default(
        data_root=args.data_root,
        gguf_model=args.gguf_model,
        llama_server_bin=args.llama_server,
        sbert_model_dir=args.sbert_dir,
        sample_parquet=args.sample_file,
    )
    cfg = InferenceConfig(server_port=args.port, n_gpu_layers=args.n_gpu_layers)
    paths.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Step 1/4: Loading structured Dadian (2022) occupation corpus...")
    dadian_df, dadian_summary = _load_or_build_dadian(paths, args.force_rebuild_dadian)

    logger.info("Step 2/4: Loading recruitment postings (limit=%d)...", args.limit)
    sample_df = _load_sample_dataframe(paths.sample_parquet, args.limit)
    n_rows = len(sample_df)

    logger.info("Step 3/4: Running Stage-1 Appendix-Table-2 local LLM rewriting...")
    rewrites, llm_telemetry = run_batch_rewriting(
        records=sample_df.to_dict(orient="records"),
        server_bin=paths.llama_server_bin,
        model_path=paths.gguf_model,
        cfg=cfg,
        log_path=paths.output_dir / "llama_server.log",
        checkpoint_path=paths.stage1_checkpoint_jsonl,
    )

    logger.info("Step 4/4: Running Stage-2 offline SBERT encoding & Appendix-Table-3 LDS evaluation...")
    encoder = OfflineSbertEncoder(paths.sbert_model_dir, max_length=cfg.sbert_max_length)

    pure_task_texts = dadian_df["canonical_text"].tolist()
    named_task_texts = [
        f"{row.occ_name}\n{row.canonical_text}" for row in dadian_df.itertuples(index=False)
    ]

    tasks_vecs, tasks_embed_sec = get_or_build_corpus_embeddings(
        encoder=encoder,
        texts=pure_task_texts,
        cache_npy_path=paths.dadian_tasks_embeddings_npy,
        batch_size=cfg.sbert_batch_size,
        force_rebuild=args.force_rebuild_dadian,
        label="Dadian pure-tasks",
    )
    named_vecs, named_embed_sec = get_or_build_corpus_embeddings(
        encoder=encoder,
        texts=named_task_texts,
        cache_npy_path=paths.dadian_named_tasks_embeddings_npy,
        batch_size=cfg.sbert_batch_size,
        force_rebuild=args.force_rebuild_dadian,
        label="Dadian name+tasks",
    )

    details_df, sbert_eval = evaluate_matching_strategies(
        sample_df=sample_df,
        rewrites=rewrites,
        dadian_df=dadian_df,
        dadian_tasks_vecs=tasks_vecs,
        dadian_named_tasks_vecs=named_vecs,
        encoder=encoder,
        cfg=cfg,
    )

    details_csv = paths.output_dir / f"experiment_details_{n_rows}.csv"
    details_df.to_csv(details_csv, index=False, encoding="utf-8-sig")
    payload = {
        "alignment_spec": "Appendix Table 2 (numbered tasks vs Dadian main_tasks) + Appendix Table 3 (62 sub-majors LDS mapping)",
        "dadian_summary": dadian_summary,
        "dadian_embed_sec": tasks_embed_sec,
        "dadian_named_embed_sec": named_embed_sec,
        "thresholds": list(cfg.eval_thresholds),
        "stage1_llm_telemetry": llm_telemetry,
        "stage2_sbert_evaluation": sbert_eval,
    }
    paths.results_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    generate_experiment_html_report(payload, details_df, paths.html_report)
    logger.info("Replication experiment completed (%d samples). Report: %s", n_rows, paths.html_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
