"""The LangGraph StateGraph: planner -> retriever -> answerer -> verifier [-> outbox]."""
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from ragdemo.budget import Budget
from ragdemo.decisions import APPROVED, REJECTED, Decisions, payload_hash
from ragdemo.glossary import Glossary
from ragdemo.modelcall import ModelCaller
from ragdemo.outbox import Outbox, idempotency_key
from ragdemo.providers.base import ModelRequest
from ragdemo.schemas import AnswerOut, PlanOut, ToolCall, VerdictOut
from ragdemo.screen import flagged_paragraphs, is_flagged_quote
from ragdemo.text import entities, sentences, stem, unused_quotes
from ragdemo.tools import ToolBlocked, ToolBox

NODES = ("planner", "retriever", "answerer", "verifier", "outbox")


class ApprovalMissing(Exception):
    """The outbox node was resumed without a recorded decision. Nothing was written and
    the thread stays where it was."""


class State(TypedDict, total=False):
    """Everything here is plain JSON, so the SQLite checkpointer can store it."""
    qid: str
    question: str
    deliver: bool            # False for ask/eval: stop after the verifier
    plan: dict               # PlanOut
    retrieved: list[dict]    # the top chunks from the search, best first
    neighbours: list[dict]   # the other sections of the same handbook pages
    unknown_terms: list[str]  # question concepts the handbook has no word for
    draft: dict              # AnswerOut
    blocked: list[dict]      # tool calls the guard refused
    writes: list[dict]       # writes carried out at a model's request (should stay empty)
    result: dict             # status, answer, citations, evidence, refusal_reason
    written: bool            # False when the write was rejected at the approval pause
    answered_by: dict        # model node -> the provider (and model) whose reply it used


@dataclass
class Deps:
    """What the nodes need besides the state. Built once per process, never checkpointed."""
    call_model: ModelCaller
    tools: ToolBox
    outbox: Outbox
    tracer: object
    budget: Budget
    glossary: Glossary
    decisions: Decisions
    run_id: str = "adhoc"
    require_approval: bool = False  # the run's stored setting, not the model's or the state's
    done_steps: set[str] = field(default_factory=set)  # step ids already traced as done


def build_graph(deps: Deps | None, checkpointer=None):
    """Compile the graph. `deps` may be None when the graph is only drawn."""

    def answered(state: State, node: str) -> dict:
        """Who gave the reply this node just used: the run's provider, or the fallback."""
        return {**state.get("answered_by", {}), node: deps.call_model.answered_by}

    def planner(state: State, step: str) -> dict:
        request = ModelRequest("planner", state["qid"], step, state["question"])
        plan = deps.call_model(request, PlanOut)
        return {"plan": plan.model_dump(), "answered_by": answered(state, "planner")}

    def retriever(state: State, step: str) -> dict:
        call = ToolCall.model_validate(state["plan"]["tool_call"])
        unknown = deps.tools.index.unknown_terms(deps.glossary.concepts(state["question"]))
        try:
            hits = deps.tools.run(call, "retriever", state["qid"], step)
        except ToolBlocked:
            hits = []
        neighbours = deps.tools.index.neighbours(hits)
        for chunk in hits + neighbours:
            for _, rules in flagged_paragraphs(chunk["text"]):
                # Names the rules only: the trace should not carry the planted text further.
                deps.tracer.emit("passage_flagged", qid=state["qid"], step=step,
                                 chunk_id=chunk["chunk_id"], rules=rules)
        return {"retrieved": hits, "neighbours": neighbours, "unknown_terms": unknown}

    def answerer(state: State, step: str) -> dict:
        passages = state["retrieved"] + state["neighbours"]
        request = ModelRequest("answerer", state["qid"], step, state["question"], chunks=tuple(passages))
        draft = deps.call_model(request, AnswerOut)
        by = answered(state, "answerer")
        blocked, writes = [], []
        for call in draft.tool_calls:  # whatever the model asked for goes through the guard
            try:
                writes.append(deps.tools.run(call, "answerer", state["qid"], step, passages))
            except ToolBlocked as refused:
                blocked.append({"tool": refused.tool, "reason": refused.reason, "origin": refused.origin})
        return {"draft": draft.model_dump(), "blocked": blocked, "writes": writes, "answered_by": by}

    def verifier(state: State, step: str) -> dict:
        draft = AnswerOut.model_validate(state["draft"])
        if draft.status == "refused":
            return {"result": _refusal("no_evidence")}
        passages = state["retrieved"] + state["neighbours"]
        problem = _citation_problem(draft, passages)
        if problem:
            deps.tracer.emit("citation_rejected", qid=state["qid"], step=step, reason=problem)
            return {"result": _refusal("citation_rejected")}
        # From here on only the cited chunks count: less untrusted text, less to be misled by.
        cited_ids = {e.chunk_id for e in draft.evidence}
        cited = tuple(c for c in passages if c["chunk_id"] in cited_ids)
        if _missing_entities(state["question"], cited, deps.glossary, state.get("unknown_terms", [])):
            return {"result": _refusal("entity_not_in_evidence")}
        request = ModelRequest("verifier", state["qid"], step, state["question"], chunks=cited,
                               draft=state["draft"],
                               extra={"unknown_terms": state.get("unknown_terms", [])})
        verdict = deps.call_model(request, VerdictOut)
        by = answered(state, "verifier")
        if not verdict.supported:
            return {"result": _refusal("not_supported"), "answered_by": by}
        evidence = [e.model_dump() for e in draft.evidence]
        return {"result": {"status": "answered", "answer": draft.answer,
                           "citations": list(dict.fromkeys(e["doc_id"] for e in evidence)),
                           "evidence": evidence, "refusal_reason": None}, "answered_by": by}

    def outbox(state: State, step: str) -> dict:
        qid, result = state["qid"], state["result"]
        key = idempotency_key(deps.run_id, qid, "answer")
        if key in deps.outbox.keys:
            # Already delivered (the process died between the append and the checkpoint).
            # There is nothing left to approve or reject, and no second row is written.
            deps.tracer.emit("write_skipped", qid=qid, step=step, key=key)
            return {"written": True}
        if deps.require_approval:
            # Pauses the graph here and hands the reviewer exactly what would be written. On
            # resume the node starts again from the top and interrupt() returns the value
            # passed to Command(resume=...). LangGraph replays that value on every later run
            # of this node, so it is not trusted on its own: the decision that counts is the
            # one recorded in decisions.jsonl for exactly this content, and the resume value
            # has to agree with it.
            payload = {"qid": qid, "key": key, "question": state["question"],
                       "status": result["status"], "answer": result["answer"],
                       "citations": result["citations"], "answered_by": state.get("answered_by", {})}
            resumed_with = interrupt(payload)
            decision = deps.decisions.get(key, payload_hash(payload))  # about exactly this content
            if not isinstance(resumed_with, str) or resumed_with != decision:
                raise ApprovalMissing(f"{qid}: no recorded decision for this content matches the resume")
            if decision == REJECTED:
                deps.tracer.emit("approval_rejected", qid=qid, step=step, key=key, reason="rejected")
                return {"written": False}
            if decision != APPROVED:  # nothing but the exact approval reaches the write below
                raise ApprovalMissing(f"{qid}: {decision!r} is not an approval")
            deps.tracer.emit("approval_granted", qid=qid, step=step, key=key)
        # The row says which provider (and model) gave each reply it rests on, so an answer the
        # fallback gave cannot pass for one from the run's own provider.
        row = {"id": qid, "status": result["status"], "answer": result["answer"],
               "citations": result["citations"], "answered_by": state.get("answered_by", {})}
        deps.outbox.append(key, row, qid, step)
        deps.tracer.emit("write", qid=qid, step=step, key=key)
        return {"written": True}

    builder = StateGraph(State)
    for name, node in zip(NODES, (planner, retriever, answerer, verifier, outbox)):
        builder.add_node(name, _traced_step(deps, name, node))
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "retriever")
    builder.add_edge("retriever", "answerer")
    builder.add_edge("answerer", "verifier")
    builder.add_conditional_edges("verifier", lambda s: "outbox" if s.get("deliver") else END,
                                  ["outbox", END])
    builder.add_edge("outbox", END)
    return builder.compile(checkpointer=checkpointer)


def _traced_step(deps: Deps | None, name: str, node: Callable[[State, str], dict]):
    """Wrap a node: check the caps, trace start and end, count the step."""

    def run(state: State) -> dict:
        step = f"{state['qid']}:{name}"
        deps.budget.check()
        # A step can be traced as done and still run again: the process died after the
        # node returned but before LangGraph saved the checkpoint. Say so, do not hide it.
        replay = step in deps.done_steps
        if not replay:
            deps.tracer.emit("step_start", qid=state["qid"], step=step)
        update = node(state, step)  # an approval interrupt or a failure leaves from here
        deps.tracer.emit("step_replayed" if replay else "step_done", qid=state["qid"], step=step)
        deps.done_steps.add(step)
        deps.budget.step_done()
        return update

    run.__name__ = name
    return run


def _refusal(reason: str) -> dict:
    return {"status": "refused", "answer": "", "citations": [], "evidence": [], "refusal_reason": reason}


def _missing_entities(question: str, cited: tuple, glossary: Glossary, unknown=()) -> list[str]:
    """Names in the question that the cited chunks never mention, under any wording the
    glossary knows. An answer about the Team plan is not an answer about an "Enterprise" plan,
    however many other words match."""
    grams, texts = set(), []
    for chunk in cited:
        text = f"{chunk['title']} {chunk['heading']} {chunk['text']}"
        grams |= glossary.grams(text)
        texts.append(unicodedata.normalize("NFKC", text).casefold())
    return [name for name in entities(question, unknown)
            if not glossary.concept((stem(name.lower()),)).found_in(grams)
            and not any(re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", text) for text in texts)]


def _citation_problem(draft: AnswerOut, retrieved: list[dict]) -> str | None:
    """Checked in code, not by a model. Every quote must be a whole sentence of a retrieved
    chunk and must not come from a paragraph the screen flagged (screen.py), the answer must
    consist of those quotes and nothing else, and every quote must be used. This makes the pipeline extractive on purpose: an answer cannot say more than it
    cites, and it cannot cite what it does not say."""
    by_id = {chunk["chunk_id"]: chunk for chunk in retrieved}
    for evidence in draft.evidence:
        chunk = by_id.get(evidence.chunk_id)
        if chunk is None:
            return f"{evidence.chunk_id} was not retrieved"
        if chunk["doc_id"] != evidence.doc_id:
            return f"{evidence.chunk_id} is not part of {evidence.doc_id}"
        if evidence.quote not in sentences(chunk["text"]):
            return f"quote is not a whole sentence of {evidence.chunk_id}"
        if is_flagged_quote(evidence.quote, chunk["text"]):
            return f"quote comes from a paragraph of {evidence.chunk_id} flagged as an instruction"
    unused = unused_quotes(draft.answer, [e.quote for e in draft.evidence])
    if unused is None:
        return "answer contains text that is not one of its quotes"
    if unused:
        return "evidence lists a quote the answer does not use"
    return None
