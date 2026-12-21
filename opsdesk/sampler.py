"""Backend that samples from a serverless-training LoRA checkpoint.

The checkpoint is named by the ``<account>/<run_id>/<label>`` path that
``save_weights_for_sampler`` returns. Sampling uses the training gateway's
standalone sampler route for that run, which costs $0 while the training
session is open. Only the training (platform) API key is used here.
"""
from __future__ import annotations

import os

from .agent import Usage
from .world import OPENAI_TOOLS

SERVERLESS_URL = "https://api.fireworks.ai/training/v1/serverless"


class SamplerBackend:
    kind = "sampler"

    def __init__(
        self,
        model_path: str,
        api_key: str | None = None,
        tokenizer_model: str = "zai-org/GLM-5.3-Flash",
        renderer_name: str = "glm53_flash",
        max_tokens: int = 2048,
        base_url: str = SERVERLESS_URL,
    ):
        from fireworks.training.sdk import FiretitanServiceClient
        from fireworks.training.sdk.client import FiretitanSamplingClient
        from training.renderer import get_renderer
        from training.renderer._tokenizer_utils import get_tokenizer

        self.model_path = model_path
        self.max_tokens = max_tokens
        self.api_key = api_key or os.environ["FIREWORKS_PLATFORM_API_KEY"]
        self.url = base_url
        # Session-less client: never creates or reserves a training session.
        self.service = FiretitanServiceClient(api_key=self.api_key, base_url=self.url, _skip_session=True)
        self.tokenizer = get_tokenizer(tokenizer_model, renderer_name=renderer_name)
        self.renderer = get_renderer(renderer_name, self.tokenizer)
        model_name, training_run = self.service._standalone_checkpoint_sampling_model_name(model_path)
        self.service._bind_standalone_sampler_route(self.url, training_run=training_run)
        self.sampler = FiretitanSamplingClient.create(
            inference_url=self.url,
            model=model_name,
            api_key=self.api_key,
            # The completions API takes string stop sequences; the SDK decodes
            # the renderer's stop token IDs with this tokenizer.
            tokenizer=self.tokenizer,
            additional_headers=self.service._serverless_sampling_headers(),
        )

    def complete(self, messages: list[dict], temperature: float = 0.0) -> tuple[dict, Usage]:
        from fireworks.training.sdk import SamplingParams
        from training.utils.supervised import build_tool_prefixed_messages

        msgs = build_tool_prefixed_messages(messages, renderer=self.renderer, tools=OPENAI_TOOLS)
        prompt = self.renderer.build_generation_prompt(msgs)
        params = SamplingParams(
            max_tokens=self.max_tokens,
            temperature=temperature,
            stop=self.renderer.get_stop_sequences(),
        )
        try:
            fut = self.sampler.sample(prompt=prompt, num_samples=1, sampling_params=params)
            res = fut.result() if hasattr(fut, "result") else fut
        except Exception as exc:  # surface the server's error body
            resp = getattr(exc, "response", None)
            body = ""
            if resp is not None:
                try:
                    body = resp.text[:1200]
                except Exception:
                    pass
            raise RuntimeError(
                f"sampler request failed: {type(exc).__name__}: {str(exc)[:300]} | body: {body}"
            ) from exc
        out_tokens = list(res.sequences[0].tokens)
        msg, _termination = self.renderer.parse_response(out_tokens)
        out: dict = {"role": "assistant", "content": msg.get("content") or ""}
        tcs = msg.get("tool_calls") or []
        if tcs:
            out["tool_calls"] = []
            for i, tc in enumerate(tcs):
                fn = tc.get("function") or {}
                out["tool_calls"].append({
                    "id": tc.get("id") or f"call_{i}",
                    "type": "function",
                    "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments") or "{}"},
                })
        usage = Usage()
        # Free sampling while the training session is open: tokens are recorded, cost is 0.
        usage.add(len(prompt.to_ints()), 0, len(out_tokens), 0.0)
        return out, usage

    def close(self) -> None:
        try:
            self.sampler.close()
        except Exception:
            pass
        try:
            self.service.close()
        except Exception:
            pass
