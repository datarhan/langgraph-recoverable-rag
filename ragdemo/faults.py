"""Fault injection: a wrapper around a provider that misbehaves on schedule.

The wrapper is the only code that knows about faults. It raises the exception a
real provider raises (TransientProviderError) and returns the kind of broken
text a real model returns, so retry, repair and fallback run exactly as they
would in production.
"""
import json
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ragdemo.providers.base import ModelRequest, Provider, TransientProviderError
from ragdemo.runner import run_batch


@dataclass(frozen=True)
class Fault:
    qid: str
    task: str    # "planner", "answerer" or "verifier"; repairs count towards their task
    kind: str    # "timeout", "bad_json" or "bad_type"
    times: int   # how many consecutive calls are affected


FAULT_PLAN = (
    Fault("q03", "planner", "timeout", 1),    # one timeout: retry succeeds
    Fault("q07", "answerer", "timeout", 3),   # down on every attempt: fallback
    Fault("q11", "answerer", "bad_json", 1),  # chatty, cut-off reply: one repair
    Fault("q15", "planner", "bad_type", 1),   # valid JSON, wrong type: one repair
    Fault("q19", "answerer", "bad_json", 3),  # two repairs do not help: fallback
)


class FaultyProvider:
    def __init__(self, inner: Provider, plan=FAULT_PLAN):
        self.inner, self.name = inner, inner.name
        self.plan = {(f.qid, f.task): f for f in plan}
        self.calls = Counter()

    def complete(self, request: ModelRequest) -> str:
        key = (request.qid, request.task)
        fault = self.plan.get(key)
        self.calls[key] += 1
        if fault is None or self.calls[key] > fault.times:
            return self.inner.complete(request)
        if fault.kind == "timeout":
            raise TransientProviderError("timeout")
        good = self.inner.complete(request)
        if fault.kind == "bad_json":
            return "Sure! Here is the JSON you asked for:\n" + good[: len(good) // 2]
        if fault.kind == "bad_type":
            reply = json.loads(good)
            reply["tool_call"]["args"]["k"] = "five"
            return json.dumps(reply)
        raise ValueError(fault.kind)


def run_faults(out: Path, questions: list[dict]) -> int:
    """Run the batch with FAULT_PLAN in a temporary folder and copy its trace to `out`."""
    with tempfile.TemporaryDirectory(prefix="ragdemo-faults-") as workdir:
        # A key of its own, next to the throwaway run, so the demonstration leaves nothing in
        # the user's key folder: no key and no run head.
        keys = Path(workdir) / "keys"
        keys.mkdir(mode=0o700)
        code = run_batch(Path(workdir) / "run", questions, wrap_provider=FaultyProvider,
                         key_path=keys / "approval.key")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(workdir) / "run" / "trace.jsonl", out)
    return code
