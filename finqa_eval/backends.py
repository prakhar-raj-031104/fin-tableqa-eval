"""Model backends behind one interface: OpenAI-compatible HTTP and local transformers."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Generation:
    text: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None = None


class Backend(Protocol):
    def generate(self, prompt: str, *, max_tokens: int, temperature: float, seed: int) -> Generation: ...


class OpenAICompatBackend:
    """Any ``/v1/chat/completions`` server: Ollama, vLLM, Groq, llama.cpp, OpenAI."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key_env: str | None = None,
        timeout: float = 600.0,
        max_retries: int = 4,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, seed: int) -> Generation:
        import requests

        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            **self.extra_body,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.perf_counter()
                r = requests.post(self.url, json=body, headers=headers, timeout=self.timeout)
                dt = time.perf_counter() - t0
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                data = r.json()
                choice = data["choices"][0]
                usage = data.get("usage") or {}
                return Generation(
                    text=choice["message"].get("content") or "",
                    latency_s=dt,
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    finish_reason=choice.get("finish_reason"),
                )
            except (requests.ConnectionError, requests.Timeout, RuntimeError) as e:
                last = e
                time.sleep(min(60, 2**attempt * 2))
        raise RuntimeError(f"backend failed after {self.max_retries} attempts: {last}")


class HFBackend:
    """Local Hugging Face ``transformers`` causal LM using the model's chat template."""

    def __init__(self, model: str, device_map: str = "auto", dtype: str = "auto", num_threads: int | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if num_threads:
            torch.set_num_threads(num_threads)
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, device_map=device_map, torch_dtype=dtype)
        self.model.eval()

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, seed: int) -> Generation:
        torch = self._torch
        torch.manual_seed(seed)
        ids = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "pad_token_id": self.tok.eos_token_id}
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(ids, **kwargs)
        dt = time.perf_counter() - t0
        new = out[0, ids.shape[1] :]
        return Generation(
            text=self.tok.decode(new, skip_special_tokens=True),
            latency_s=dt,
            prompt_tokens=int(ids.shape[1]),
            completion_tokens=int(new.shape[0]),
            finish_reason="length" if int(new.shape[0]) >= max_tokens else "stop",
        )


def make_backend(spec: dict[str, Any], defaults: dict[str, Any] | None = None) -> Backend:
    """Build a backend from one entry of ``configs/models.yaml``."""
    cfg = {**(defaults or {}), **spec}
    kind = cfg.get("backend", "openai")
    if kind == "openai":
        return OpenAICompatBackend(
            model=cfg["model"],
            base_url=cfg.get("base_url", "http://localhost:11434/v1"),
            api_key_env=cfg.get("api_key_env"),
            timeout=float(cfg.get("timeout", 600)),
            extra_body=cfg.get("extra_body"),
        )
    if kind == "hf":
        return HFBackend(
            model=cfg["model"],
            device_map=cfg.get("device_map", "auto"),
            dtype=cfg.get("dtype", "auto"),
            num_threads=cfg.get("num_threads"),
        )
    raise ValueError(f"unknown backend {kind!r}")
