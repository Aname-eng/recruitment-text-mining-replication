# Recruitment Text Mining Replication (`Zhang et al., 2025, JQTE`)

Reproducible two-stage Transformer text mining pipeline and data-quality audit for:
**张星民、张建清、刘小慧、吴新雨（2025）：《外部技术断供、工作任务与企业劳动力需求结构——基于Transformer架构大数据文本挖掘的微观证据》，《数量经济技术经济研究》2025年第9期，72–93页。**

> 完整图文版协作说明请用浏览器打开仓库根目录的 `协作与复现上手指南.html`。

## Repository Layout

- `text_mining_pipeline/`: Two-stage local LLM (`Qwen2.5-7B-Instruct-GGUF`) + offline SBERT (`paraphrase-multilingual-mpnet-base-v2`) occupation classification pipeline aligned with Online Appendix Table 2 & Table 3 (`62` enterprise-related sub-major codes -> 5-class & LDS binary labels).
  - Pre-built artifacts included: `outputs/dadian_2022_occupations.parquet` (`1,636` standard occupations), cached SBERT embeddings (`*.npy`), 60-posting stratified sample (`data/stratified_sample_60.csv`), 36-posting Stage-1 checkpoint (`outputs/stage1_rewrites_v2_tasks.jsonl`), blind manual-annotation sheet (`templates/manual_eval_template_36.csv`), and interactive HTML report (`outputs/非结构化文本处理方法复现实验报告.html`).
- `recruitment_replication_audit/`: Full-scan DuckDB data-quality audit over the `8.99M`-row recruitment archive, exporting `outputs/firm_year_panel_2014_2022.parquet` (`34,847` firm-years) and `outputs/论文变量复刻可行性审计报告.html`.
- `scripts/download_models_cn.py`: Resumable Chinese-mirror downloader (ModelScope / HF-Mirror / gh-proxy) for local LLM weights, minimal SBERT files (`~1.05 GB`), and Windows Vulkan `llama.cpp`.

## Quick Start

```bash
git clone https://github.com/Aname-eng/recruitment-text-mining-replication.git
cd recruitment-text-mining-replication
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 1. Download models via Chinese mirrors (zero VPN traffic)
python scripts/download_models_cn.py --all

# 2. Verify unit tests
python -m pytest text_mining_pipeline/tests recruitment_replication_audit/tests -v

# 3. Continue Stage-1 + Stage-2 experiment from the existing 36-row checkpoint to 60 rows
python text_mining_pipeline/scripts/run_replication_exp.py --limit 60

# 4. After filling gold_lds_group in templates/manual_eval_template_36.csv, score accuracy
python text_mining_pipeline/scripts/evaluate_accuracy.py \
  --gold text_mining_pipeline/templates/manual_eval_template_36.csv \
  --pred text_mining_pipeline/outputs/experiment_details_36.csv
```
