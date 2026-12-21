"""Backend that samples from a serverless-training LoRA checkpoint.

A run's checkpoint is referenced as ``<account>/<run_id>/<label>`` (for example
``kunalb123/run-<hex>/step-50``). The sampling gateway addresses serverless
checkpoints by their session-scoped resource name instead:
``accounts/<account>/trainingSessions/<ts>/checkpoints/<stored name>``, where
the stored name is ``<run_id>-<label>-<suffix>``. ``resolve_sampler_checkpoint``
turns one into the other using the run's progress file, training log and the
control-plane checkpoint list.

Sampling goes to the training session's rollout host (the SDK's standalone
sampling path), which costs $0 while the training session is open. Only the
training (platform) API key is used here.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
from pathlib import Path

from .agent import Usage
from .world import OPENAI_TOOLS

SERVERLESS_URL = "https://api.fireworks.ai/training/v1/serverless"
CONTROL_PLANE_URL = "https://api.fireworks.ai"

_STORED_RE = re.compile(
    r"Sampler server-stored name '([^']+)' differs from caller name '([^']+)'"
)
_SESSION_RE = re.compile(r"Serverless training session (ts-[0-9a-z-]+), run (run-[0-9a-f]+)")


def _candidate_train_dirs() -> list[Path]:
    """``runs/train/<name>`` directories that may describe the run."""
    env_dir = os.environ.get("OPSDESK_TRAIN_DIR")
    dirs: list[Path] = [Path(env_dir)] if env_dir else []
    roots = [Path(__file__).resolve().parents[1], Path.cwd()]
    for root in roots:
        for base in (root, root.parent):
            dirs.extend(Path(p) for p in sorted(glob.glob(str(base / "runs" / "train" / "*"))))
    seen: list[Path] = []
    for d in dirs:
        if d.is_dir() and d not in seen:
            seen.append(d)
    return seen


def _find_session(account: str, run_id: str) -> str | None:
    """Training-session resource name for ``run_id``, from progress/log files."""
    want = f"accounts/{account}/trainingSessions/"
    for d in _candidate_train_dirs():
        prog = d / "progress.jsonl"
        if prog.is_file():
            try:
                for line in prog.read_text(errors="replace").splitlines():
                    if "session_started" not in line or run_id not in line:
                        continue
                    e = json.loads(line)
                    if e.get("event") == "session_started" and e.get("run") == run_id:
                        sess = str(e.get("session") or "")
                        if sess.startswith(want):
                            return sess
            except (OSError, ValueError):
                pass
        log = d / "train.log"
        if log.is_file():
            try:
                for sid, rid in _SESSION_RE.findall(log.read_text(errors="replace")):
                    if rid == run_id:
                        return f"accounts/{account}/trainingSessions/{sid}"
            except OSError:
                pass
    return None


def _stored_name_from_logs(run_id: str, caller: str) -> str | None:
    for d in _candidate_train_dirs():
        log = d / "train.log"
        if not log.is_file():
            continue
        try:
            text = log.read_text(errors="replace")
        except OSError:
            continue
        for stored, name in _STORED_RE.findall(text):
            if name == caller and stored.startswith(run_id + "-"):
                return stored
    return None


def _stored_name_from_api(session: str, run_id: str, caller: str, api_key: str) -> str | None:
    """Look the sampler checkpoint up in the control-plane session checkpoint list."""
    import httpx

    try:
        r = httpx.get(
            f"{CONTROL_PLANE_URL}/v1/{session}/checkpoints",
            params={"pageSize": 200},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        if r.status_code != 200:
            return None
        rows = r.json().get("trainingSessionCheckpoints") or r.json().get("checkpoints") or []
    except Exception:
        return None
    for row in rows:
        if not row.get("promotable"):
            continue
        cname = str(row.get("checkpointName") or row.get("name", "").rsplit("/", 1)[-1])
        if cname == f"{run_id}-{caller}" or re.fullmatch(re.escape(f"{run_id}-{caller}") + r"-[0-9a-f]{8}", cname):
            return cname
    return None


def resolve_sampler_checkpoint(model_path: str, api_key: str | None = None, wait_s: float = 120.0) -> str:
    """Turn a run checkpoint ref into the session-scoped path the gateway serves.

    Accepts ``<account>/<run_id>/<label>`` and returns
    ``accounts/<account>/trainingSessions/<ts>/checkpoints/<stored name>``.
    Paths that already name a training session pass through unchanged. Waits up
    to ``wait_s`` for the checkpoint to show up (the eval starts as soon as the
    trainer reports it saved).
    """
    ref = model_path.strip().strip("/")
    if ref.startswith("accounts/") and "/trainingSessions/" in ref:
        return ref
    parts = ref.split("/")
    if len(parts) != 3 or not parts[1].startswith("run-"):
        return model_path
    account, run_id, caller = parts
    m = re.fullmatch(re.escape(run_id) + r"-(.+)-[0-9a-f]{8}", caller)
    if m:  # already a stored name: look it up by its original label
        caller = m.group(1)
    key = api_key or os.environ.get("FIREWORKS_PLATFORM_API_KEY", "")
    session = _find_session(account, run_id)
    if session is None:
        print(f"warning: no training session found for {model_path!r}; using the ref as given", file=sys.stderr)
        return model_path
    deadline = time.time() + wait_s
    while True:
        stored = (
            _stored_name_from_logs(run_id, caller)
            or (_stored_name_from_api(session, run_id, caller, key) if key else None)
            or (caller if re.fullmatch(re.escape(f"{run_id}-{caller}") + r"-[0-9a-f]{8}", caller) else None)
        )
        if stored:
            return f"{session}/checkpoints/{stored}"
        if time.time() >= deadline:
            print(
                f"warning: sampler checkpoint {model_path!r} not listed yet; using the ref as given",
                file=sys.stderr,
            )
            return model_path
        time.sleep(3.0)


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

        self.requested_path = model_path
        self.max_tokens = max_tokens
        self.api_key = api_key or os.environ["FIREWORKS_PLATFORM_API_KEY"]
        self.url = base_url
        self.model_path = resolve_sampler_checkpoint(model_path, api_key=self.api_key)
        # Session-less client: never creates or reserves a training session.
        self.service = FiretitanServiceClient(api_key=self.api_key, base_url=self.url, _skip_session=True)
        self.tokenizer = get_tokenizer(tokenizer_model, renderer_name=renderer_name)
        self.renderer = get_renderer(renderer_name, self.tokenizer)
        if self.model_path.startswith("accounts/") and "/trainingSessions/" in self.model_path:
            # Session-scoped path: the gateway routes straight to that
            # session's rollout host (the SDK's standalone sampling path).
            model_name = self.model_path
        else:
            model_name, training_run = self.service._standalone_checkpoint_sampling_model_name(self.model_path)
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
