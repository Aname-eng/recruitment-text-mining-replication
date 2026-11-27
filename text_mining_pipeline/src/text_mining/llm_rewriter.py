"""Stage-1 local Vulkan LLM rewriter powered by llama.cpp llama-server."""

from __future__ import annotations

import json
import logging
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from text_mining.config import (
    STAGE1_SYSTEM_PROMPT,
    InferenceConfig,
    build_stage1_user_prompt,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RewriteResult:
    """Structured output and latency telemetry for one rewritten job posting."""

    sample_id: int
    rewritten_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    ok: bool
    error_message: str


class LocalLlamaServer:
    """Context-managed local llama-server process using Vulkan GPU offloading."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        cfg: InferenceConfig,
        log_path: Path | None = None,
    ) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.cfg = cfg
        self.log_path = log_path
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None

    @property
    def base_url(self) -> str:
        """Return local HTTP base URL of the running server."""
        return f"http://{self.cfg.server_host}:{self.cfg.server_port}"

    def _wait_ready(self, timeout_sec: int = 90) -> None:
        deadline = time.monotonic() + timeout_sec
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early with code {self._proc.returncode}"
                )
            try:
                with urllib.request.urlopen(health_url, timeout=3) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8"))
                        if body.get("status") == "ok":
                            return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server failed to become healthy within {timeout_sec}s")

    def __enter__(self) -> LocalLlamaServer:
        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server not found: {self.server_bin}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")

        cmd = [
            str(self.server_bin),
            "-m",
            str(self.model_path),
            "--host",
            self.cfg.server_host,
            "--port",
            str(self.cfg.server_port),
            "-ngl",
            str(self.cfg.n_gpu_layers),
            "-c",
            str(self.cfg.ctx_size),
            "--parallel",
            "1",
            "--cache-reuse",
            "256",
        ]
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("wb")
            stdout_dst, stderr_dst = self._log_file, self._log_file
        else:
            stdout_dst, stderr_dst = subprocess.DEVNULL, subprocess.DEVNULL

        logger.info("Starting local Vulkan llama-server on %s ...", self.base_url)
        self._proc = subprocess.Popen(cmd, stdout=stdout_dst, stderr=stderr_dst)
        try:
            self._wait_ready(timeout_sec=90)
        except Exception:
            self.__exit__(None, None, None)
            raise
        logger.info("llama-server is ready (model=%s).", self.model_path.name)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        logger.info("Stopped local llama-server.")

    def rewrite_posting(self, sample_id: int, job_title: str, job_desc: str) -> RewriteResult:
        """Send one recruitment posting to the local server for Dadian-style rewriting."""
        payload = {
            "model": self.model_path.name,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                {"role": "user", "content": build_stage1_user_prompt(job_title, job_desc)},
            ],
        }
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.request_timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            content = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            return RewriteResult(
                sample_id=sample_id,
                rewritten_text=content,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                latency_sec=round(dt, 3),
                ok=bool(content),
                error_message="" if content else "Empty completion content",
            )
        except Exception as exc:
            dt = time.perf_counter() - t0
            logger.warning("Rewrite failed for sample_id=%d: %s", sample_id, exc)
            return RewriteResult(
                sample_id=sample_id,
                rewritten_text="",
                prompt_tokens=0,
                completion_tokens=0,
                latency_sec=round(dt, 3),
                ok=False,
                error_message=str(exc),
            )


def load_checkpoint_results(checkpoint_path: Path) -> dict[int, RewriteResult]:
    """Load previously completed Stage-1 rewrites from a JSONL checkpoint file."""
    loaded: dict[int, RewriteResult] = {}
    if not checkpoint_path.exists():
        return loaded
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if item.get("ok") and item.get("rewritten_text"):
                sid = int(item["sample_id"])
                loaded[sid] = RewriteResult(
                    sample_id=sid,
                    rewritten_text=str(item["rewritten_text"]),
                    prompt_tokens=int(item.get("prompt_tokens", 0)),
                    completion_tokens=int(item.get("completion_tokens", 0)),
                    latency_sec=float(item.get("latency_sec", 0.0)),
                    ok=True,
                    error_message="",
                )
    return loaded


def run_batch_rewriting(
    records: list[dict[str, Any]],
    server_bin: Path,
    model_path: Path,
    cfg: InferenceConfig,
    log_path: Path,
    checkpoint_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic Stage-1 rewriting across a batch with JSONL checkpoint resume."""
    cached_map = load_checkpoint_results(checkpoint_path) if checkpoint_path else {}
    pending = [rec for rec in records if int(rec["sample_id"]) not in cached_map]
    logger.info(
        "Stage-1 batch size=%d (cached=%d, pending=%d).",
        len(records),
        len(records) - len(pending),
        len(pending),
    )

    t_batch0 = time.perf_counter()
    if pending:
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with LocalLlamaServer(server_bin, model_path, cfg, log_path=log_path) as server:
            total = len(records)
            done_cnt = total - len(pending)
            for rec in pending:
                res = server.rewrite_posting(
                    sample_id=int(rec["sample_id"]),
                    job_title=str(rec["job_title"]),
                    job_desc=str(rec["job_desc"]),
                )
                cached_map[res.sample_id] = res
                if checkpoint_path is not None and res.ok:
                    with checkpoint_path.open("a", encoding="utf-8") as ckpt_f:
                        ckpt_f.write(json.dumps(asdict(res), ensure_ascii=False) + "\n")
                        ckpt_f.flush()
                done_cnt += 1
                if done_cnt % 6 == 0 or done_cnt == total:
                    logger.info(
                        "Stage-1 rewrite progress: %d/%d (last=%.2fs, tokens=%d)",
                        done_cnt,
                        total,
                        res.latency_sec,
                        res.completion_tokens,
                    )

    results = [cached_map[int(rec["sample_id"])] for rec in records]
    total_wall = time.perf_counter() - t_batch0
    ok_rows = [r for r in results if r.ok]
    total_gen_tokens = sum(r.completion_tokens for r in ok_rows)
    total_infer_sec = sum(r.latency_sec for r in ok_rows)
    avg_latency = total_infer_sec / max(len(ok_rows), 1)
    avg_tps = total_gen_tokens / max(total_infer_sec, 1e-6)

    # Extrapolate single-machine wall-clock days for the full 6,537,209 unique templates
    full_unique_templates = 6_537_209
    est_days_local_single = (full_unique_templates * avg_latency) / 86400.0

    telemetry = {
        "model_file": model_path.name,
        "backend": "llama.cpp Vulkan0 (Intel Arc 140T GPU, ngl=99)",
        "total_attempted": len(results),
        "total_succeeded": len(ok_rows),
        "success_rate_pct": round(100.0 * len(ok_rows) / max(len(results), 1), 2),
        "batch_wall_sec": round(total_wall, 2),
        "avg_latency_per_posting_sec": round(avg_latency, 3),
        "avg_completion_tokens": round(total_gen_tokens / max(len(ok_rows), 1), 1),
        "effective_gen_tokens_per_sec": round(avg_tps, 2),
        "extrapolated_days_for_6537k_templates": round(est_days_local_single, 1),
    }
    return [asdict(r) for r in results], telemetry
