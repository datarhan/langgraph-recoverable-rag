"""Wire the parts together and answer one question."""
import time
from pathlib import Path

from ragdemo.budget import Budget
from ragdemo.decisions import Decisions
from ragdemo.glossary import load_glossary
from ragdemo.corpus import load_chunks
from ragdemo.graph import Deps, build_graph
from ragdemo.index import Index, build_index
from ragdemo.modelcall import ModelCallFailed, ModelCaller
from ragdemo.outbox import Outbox
from ragdemo.paths import CORPUS_DIR
from ragdemo.tools import ToolBox
from ragdemo.trace import MemoryTracer


def build_deps(workdir: Path, provider, fallback=None, tracer=None, budget=None, degrade=None,
               enforce_allow_list=True, sleep=time.sleep, crash_after=None, run_id="adhoc",
               done_steps=None, require_approval=False, decisions=None) -> Deps:
    """Build the index in `workdir` and connect provider, guard, outbox and caps. A batch run
    passes the `decisions` it has already checked; this is where files start to change."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    tracer = tracer if tracer is not None else MemoryTracer()
    budget = budget if budget is not None else Budget()
    decisions = decisions if decisions is not None else Decisions(workdir / "decisions.jsonl", None)
    decisions.repair()
    build_index(workdir / "index.sqlite", load_chunks(CORPUS_DIR), degrade=degrade)
    outbox = Outbox(workdir / "outbox.jsonl", tracer, crash_after=crash_after)
    return Deps(
        call_model=ModelCaller(provider, fallback, tracer, budget, sleep=sleep, seed=run_id),
        tools=ToolBox(Index(workdir / "index.sqlite"), outbox, tracer, enforce_allow_list),
        outbox=outbox, tracer=tracer, budget=budget, glossary=load_glossary(),
        decisions=decisions, run_id=run_id,
        require_approval=require_approval,
        done_steps=set(done_steps or ()),
    )


def answer_question(deps: Deps, qid: str, question: str) -> dict:
    """Run planner, retriever, answerer and verifier once; return the `ask` JSON object.

    A question no provider gave a valid reply for comes back with status "failed" and the
    reason in `error` (question_failed in the trace), not as an exception: `eval` scores it
    as wrong and goes on, `ask` prints it and exits 1."""
    steps_before = deps.budget.steps
    try:
        state = build_graph(deps).invoke({"qid": qid, "question": question, "deliver": False})
    except ModelCallFailed as failure:
        deps.tracer.emit("question_failed", qid=qid, error=str(failure))
        return {"id": qid, "question": question, "status": "failed", "error": str(failure),
                "answer": "", "citations": [], "evidence": [], "retrieved": [], "neighbours": [],
                "refusal_reason": None, "blocked_tool_calls": [], "writes": [],
                "provider": deps.call_model.primary.name, "steps": deps.budget.steps - steps_before,
                "cost_usd": round(deps.budget.cost_usd, 4)}
    return {
        "id": qid,
        "question": question,
        "status": state["result"]["status"],
        "answer": state["result"]["answer"],
        "citations": state["result"]["citations"],
        "evidence": state["result"]["evidence"],
        "retrieved": [chunk["chunk_id"] for chunk in state["retrieved"]],
        "neighbours": [chunk["chunk_id"] for chunk in state["neighbours"]],
        "refusal_reason": state["result"]["refusal_reason"],
        "blocked_tool_calls": state["blocked"],
        "writes": state["writes"],
        "provider": deps.call_model.primary.name,
        "steps": deps.budget.steps - steps_before,
        "cost_usd": round(deps.budget.cost_usd, 4),
    }
