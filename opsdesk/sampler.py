"""Backend that samples from a serverless-training LoRA checkpoint.

A run's checkpoint is referenced as ``<account>/<run_id>/<label>`` (for example
``kunalb123/run-<hex>/step-50``). The sampling gateway addresses serverless
checkpoints as
``accounts/<account>/trainingSessions/<ts>/checkpoints/<account>/<run_id>/<name>``
(or ``accounts/<account>/trainingSamplers/checkpoints/<account>/<run_id>/<name>``
through a standalone sampler route), where the service stored the checkpoint
under ``<run_id>-<label>-<suffix>``. ``candidate_model_names`` builds those
paths from the run's progress file, training log and the control-plane
checkpoint list; the backend tries them in order and moves on when the gateway
rejects a model name with 400.

Sampling goes to the training session's rollout host, which costs $0 while the
training session is open. Only the training (platform) API key is used here.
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


def resolve_checkpoint(model_path: str, api_key: str | None = None, wait_s: float = 120.0) -> dict:
    """Resolve a run checkpoint ref to the pieces the gateway path is built from.

    Accepts ``<account>/<run_id>/<label>`` (or the stored name in place of the
    label) and returns ``{"account", "run_id", "label", "session", "stored"}``
    where ``stored`` is the checkpoint name the service saved it under
    (``<run_id>-<label>-<suffix>``). Waits up to ``wait_s`` for the checkpoint
    to be listed (the eval starts as soon as the trainer reports it saved).
    Returns ``{}`` for refs it does not recognise.
    """
    ref = model_path.strip().strip("/")
    parts = ref.split("/")
    if len(parts) != 3 or not parts[1].startswith("run-"):
        return {}
    account, run_id, caller = parts
    m = re.fullmatch(re.escape(run_id) + r"-(.+)-[0-9a-f]{8}", caller)
    if m:  # already a stored name: look it up by its original label
        caller = m.group(1)
    key = api_key or os.environ.get("FIREWORKS_PLATFORM_API_KEY", "")
    session = _find_session(account, run_id)
    if session is None:
        print(f"warning: no training session found for {model_path!r}", file=sys.stderr)
        return {}
    deadline = time.time() + wait_s
    while True:
        stored = _stored_name_from_logs(run_id, caller) or (
            _stored_name_from_api(session, run_id, caller, key) if key else None
        )
        if stored:
            return {"account": account, "run_id": run_id, "label": caller, "session": session, "stored": stored}
        if time.time() >= deadline:
            print(f"warning: sampler checkpoint {model_path!r} not listed yet", file=sys.stderr)
            return {"account": account, "run_id": run_id, "label": caller, "session": session, "stored": ""}
        time.sleep(3.0)


def candidate_model_names(model_path: str, api_key: str | None = None) -> list[tuple[str, str | None]]:
    """Gateway model names to try, in order, as ``(model, training_run)``.

    A non-None ``training_run`` means the standalone sampler route must be
    bound for that run before sampling. The gateway accepts a session-scoped
    checkpoint path ``accounts/<a>/trainingSessions/<ts>/checkpoints/<a>/<run>/<name>``
    or a standalone ``accounts/<a>/trainingSamplers/checkpoints/<a>/<run>/<name>``,
    where ``<name>`` is ``<label>-<session suffix>``. The other spellings are
    kept as fallbacks (the backend falls through on a 400).
    """
    ref = model_path.strip().strip("/")
    if ref.startswith("accounts/") and ("/trainingSessions/" in ref or "/trainingSamplers/" in ref):
        return [(ref, None)]
    info = resolve_checkpoint(ref, api_key=api_key)
    if not info:
        return [(model_path, None)]
    a, run, label, session, stored = info["account"], info["run_id"], info["label"], info["session"], info["stored"]
    # The gateway resolves <account>/<run_id>/<name> against the stored
    # checkpoint row <run_id>-<name>-<suffix>, i.e. <name> is the label with
    # the session suffix but without the run-id prefix (verified against the
    # live gateway: 200 for "step-100-28264067", 400 for "step-100" and for
    # the full stored name).
    short = stored[len(run) + 1:] if stored.startswith(run + "-") else ""
    names = [n for n in dict.fromkeys([short, label, stored]) if n]
    out: list[tuple[str, str | None]] = []
    for name in names:
        out.append((f"{session}/checkpoints/{a}/{run}/{name}", None))
    if stored:
        out.append((f"{session}/checkpoints/{stored}", None))
    training_run = f"accounts/{a}/trainingRuns/{run}"
    for name in names:
        out.append((f"accounts/{a}/trainingSamplers/checkpoints/{a}/{run}/{name}", training_run))
    return out


def _content_text(content) -> str:
    """Plain answer text from a renderer message ``content``.

    When the reply contains a ``<think>`` block the renderer splits content
    into parts (``{"type": "text", "text": ...}`` and
    ``{"type": "thinking", "thinking": ...}``); scoring wants the visible text
    only, matching what hosted-API backends return.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    chunks.append(part.get("text") or "")
            elif getattr(part, "type", None) == "text":
                chunks.append(getattr(part, "text", "") or "")
        return "".join(chunks)
    return str(content)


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
        # Session-less client: never creates or reserves a training session.
        self.service = FiretitanServiceClient(api_key=self.api_key, base_url=self.url, _skip_session=True)
        self.tokenizer = get_tokenizer(tokenizer_model, renderer_name=renderer_name)
        self.renderer = get_renderer(renderer_name, self.tokenizer)
        self._create = FiretitanSamplingClient.create
        self.candidates = candidate_model_names(model_path, api_key=self.api_key)
        self._bound_run: str | None = None
        self._cand_idx = -1
        self._use_next_candidate()

    def _use_next_candidate(self) -> None:
        self._cand_idx += 1
        model_name, training_run = self.candidates[self._cand_idx]
        if training_run and training_run != self._bound_run:
            self.service._bind_standalone_sampler_route(self.url, training_run=training_run)
            self._bound_run = training_run
        self.model_name = model_name
        old = getattr(self, "sampler", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        self.sampler = self._create(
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
        while True:
            try:
                fut = self.sampler.sample(prompt=prompt, num_samples=1, sampling_params=params)
                res = fut.result() if hasattr(fut, "result") else fut
                break
            except Exception as exc:  # surface the server's error body
                resp = getattr(exc, "response", None)
                body = ""
                if resp is not None:
                    try:
                        body = resp.text[:1200]
                    except Exception:
                        pass
                # A 400 about the model name means this candidate is not the
                # form the gateway expects: try the next one.
                if "400" in str(exc) and self._cand_idx + 1 < len(self.candidates):
                    print(
                        f"sampler: model {self.model_name!r} rejected (400); trying next candidate",
                        file=sys.stderr,
                    )
                    self._use_next_candidate()
                    continue
                raise RuntimeError(
                    f"sampler request failed: {type(exc).__name__}: {str(exc)[:300]} | body: {body}"
                ) from exc
        out_tokens = list(res.sequences[0].tokens)
        msg, _termination = self.renderer.parse_response(out_tokens)
        out: dict = {"role": "assistant", "content": _content_text(msg.get("content"))}
        tcs = msg.get("tool_calls") or []
        if tcs:
            out["tool_calls"] = []
            for i, tc in enumerate(tcs):
                # The renderer returns ToolCall models (attributes); hosted-API
                # backends return OpenAI dicts. Accept either.
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    tid = tc.get("id")
                    fname = fn.get("name", "")
                    fargs = fn.get("arguments") or "{}"
                else:
                    fn = getattr(tc, "function", None)
                    tid = getattr(tc, "id", None)
                    fname = getattr(fn, "name", "") if fn is not None else ""
                    fargs = (getattr(fn, "arguments", None) or "{}") if fn is not None else "{}"
                if not isinstance(fargs, str):
                    fargs = json.dumps(fargs)
                out["tool_calls"].append({
                    "id": tid or f"call_{i}",
                    "type": "function",
                    "function": {"name": fname, "arguments": fargs},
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
