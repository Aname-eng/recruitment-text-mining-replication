"""Portable paths, inference hyperparameters, and Appendix-Table-2 prompts."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


def _default_repo_root() -> Path:
    """Resolve repository root relative to this package (zero hardcoded drive paths)."""
    return Path(__file__).resolve().parents[3]


def _default_llama_server_name() -> str:
    return "llama-server.exe" if sys.platform.startswith("win") else "llama-server"


@dataclass(frozen=True)
class PipelinePaths:
    """Resolved portable paths for data, models, binaries, and outputs."""

    repo_root: Path
    data_root: Path
    pipeline_root: Path
    dadian_pdf: Path
    dadian_md_cache: Path
    gguf_model: Path
    llama_server_bin: Path
    sbert_model_dir: Path
    sample_parquet: Path
    output_dir: Path
    dadian_parquet: Path
    dadian_tasks_embeddings_npy: Path
    dadian_named_tasks_embeddings_npy: Path
    stage1_checkpoint_jsonl: Path
    results_json: Path
    details_csv: Path
    html_report: Path

    @classmethod
    def default(
        cls,
        *,
        data_root: Path | None = None,
        gguf_model: Path | None = None,
        llama_server_bin: Path | None = None,
        sbert_model_dir: Path | None = None,
        sample_parquet: Path | None = None,
    ) -> PipelinePaths:
        """Build portable default paths with optional CLI / environment overrides."""
        repo = _default_repo_root()
        pipe = repo / "text_mining_pipeline"
        out = pipe / "outputs"

        resolved_data = data_root or Path(os.environ.get("DATA_ROOT", repo / "raw_data"))
        resolved_gguf = gguf_model or Path(
            os.environ.get(
                "GGUF_MODEL_PATH",
                repo / "models" / "llm" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            )
        )
        resolved_server = llama_server_bin or Path(
            os.environ.get(
                "LLAMA_SERVER_BIN",
                repo / "runtime" / "llama_cpp" / _default_llama_server_name(),
            )
        )
        resolved_sbert = sbert_model_dir or Path(
            os.environ.get(
                "SBERT_MODEL_DIR",
                repo / "models" / "embeddings" / "paraphrase-multilingual-mpnet-base-v2",
            )
        )
        resolved_sample = sample_parquet or (pipe / "data" / "stratified_sample_60.parquet")

        return cls(
            repo_root=repo,
            data_root=resolved_data,
            pipeline_root=pipe,
            dadian_pdf=resolved_data / "大典.pdf",
            dadian_md_cache=pipe / ".cache" / "dadian_2022_extracted.md",
            gguf_model=resolved_gguf,
            llama_server_bin=resolved_server,
            sbert_model_dir=resolved_sbert,
            sample_parquet=resolved_sample,
            output_dir=out,
            dadian_parquet=out / "dadian_2022_occupations.parquet",
            dadian_tasks_embeddings_npy=out / "dadian_2022_tasks_embeddings.npy",
            dadian_named_tasks_embeddings_npy=out / "dadian_2022_named_tasks_embeddings.npy",
            stage1_checkpoint_jsonl=out / "stage1_rewrites_v2_tasks.jsonl",
            results_json=out / "experiment_results.json",
            details_csv=out / "experiment_details_36.csv",
            html_report=out / "非结构化文本处理方法复现实验报告.html",
        )


@dataclass(frozen=True)
class InferenceConfig:
    """Hyperparameters for Stage-1 local LLM and Stage-2 offline SBERT."""

    server_host: str = "127.0.0.1"
    server_port: int = 8089
    n_gpu_layers: int = 99
    ctx_size: int = 4096
    max_tokens: int = 220
    temperature: float = 0.0
    top_p: float = 1.0
    request_timeout_sec: int = 180
    sbert_max_length: int = 256
    sbert_batch_size: int = 64
    paper_similarity_threshold: float = 0.80
    eval_thresholds: tuple[float, ...] = (0.65, 0.70, 0.75, 0.80, 0.85)


# Aligned strictly with Online Appendix Table 2 (`附录.docx`, 附表2):
STAGE1_SYSTEM_PROMPT = """你是一名职业信息文本处理专家。请将企业发布的非结构化网络招聘信息整理为简洁、客观的编号工作任务与技能要点列表，用于与《中华人民共和国职业分类大典（2022年版）》的“主要工作任务”直接计算语义相似度。

严格遵守以下要求：
1. 剔除公司介绍、薪资奖金、五险一金、办公地点、年龄性别限制、招聘联系人与宣传口号。
2. 仅基于原始岗位名称和职位描述中的真实内容提炼 4 至 6 条具体工作内容与核心专业技能，禁止凭空补充原文未提及的职责。
3. 直接输出编号条目（1. ……；2. ……；），不要输出“职业定义：”“主要工作任务：”等标题前缀或任何额外说明。

以下是论文附录附表2给出的三组标准输出示范：

【示范1（室内主创设计师）】
1.深入研究客户需求，制定设计方案；
2.熟练掌握各种室内设计软件；
3.具有良好的审美能力；
4.沟通能力强，与客户保持良好的沟通；
5.负责施工质量及进度进行控制和监督。

【示范2（内控审计专员）】
1.开展企业内部审计工作；
2.熟悉审计管理工作；
3.沟通协调审计工作；
4.具有审计职业资格和相关审计工作经历；
5.遵纪守法，廉洁从业，具有良好的审计职业素养和审计工作业绩。

【示范3（AI工程师）】
1.设计和开发AI模型，并进行测试和优化；
2.收集、整理、清洗和预处理数据；
3.调整参数和算法，优化模型性能；
4.实行功能和性能测试，保障系统稳定可靠；
5.维护升级已部署系统，解决可能出现的难题。"""


def build_stage1_user_prompt(job_title: str, job_desc: str, max_desc_chars: int = 800) -> str:
    """Format a single raw recruitment posting into the Stage-1 user prompt."""
    clean_title = " ".join(str(job_title).split())
    clean_desc = " ".join(str(job_desc).split())[:max_desc_chars]
    return (
        f"请将下面这条企业招聘信息改写为《大典》标准格式的工作任务描述：\n"
        f"招聘岗位：{clean_title}\n"
        f"原始职位描述：{clean_desc}"
    )
