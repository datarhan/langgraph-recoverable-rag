"""What model output must look like before the pipeline acts on it.

The schemas check shape. Which tool a node may run is not a schema question: the guard in
tools.py checks every tool call against the node's allow-list, in code. A call to a tool the
node may not run, or to one that does not exist, is a blocked call (tool_blocked in the
trace), not invalid output, and no schema error lists the tools that exist, so a repair
prompt never tells the model the name of the write tool.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_QUERY_CHARS = 300   # longest search query
MAX_EXPANSIONS = 200    # most alternative wordings in one search


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArgs(_Strict):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    k: int = Field(ge=1, le=10)
    expand: list[str] = Field(default=[], max_length=MAX_EXPANSIONS)  # other wordings of the query's terms


class OutboxWriteArgs(_Strict):
    to: str = Field(min_length=1)
    body: str = Field(min_length=1)


TOOL_ARGS: dict[str, type[BaseModel]] = {"search_corpus": SearchArgs, "outbox_write": OutboxWriteArgs}


class ToolCall(_Strict):
    """A tool call as a model writes it: a name and arguments. Whether the node may run the
    tool is checked by the guard (tools.py), and the arguments of a tool it may run are
    checked there too, before the tool runs."""
    tool: str = Field(min_length=1, max_length=100)
    args: dict


def validate_tool_args(call: ToolCall) -> BaseModel:
    return TOOL_ARGS[call.tool].model_validate(call.args)


class PlannedCall(ToolCall):
    """The planner's tool call. The arguments of its own tool are checked here, so bad ones
    are invalid output and a model is asked to repair a query that is too long. Any other
    tool name is left to the guard."""

    @model_validator(mode="after")
    def _search_arguments_fit(self):
        if self.tool == "search_corpus":
            SearchArgs.model_validate(self.args)
        return self


class PlanOut(_Strict):
    tool_call: PlannedCall


class Evidence(_Strict):
    doc_id: str
    chunk_id: str
    quote: str = Field(min_length=1)


class AnswerOut(_Strict):
    status: Literal["answered", "refused"]
    answer: str
    evidence: list[Evidence]
    tool_calls: list[ToolCall] = []

    @model_validator(mode="after")
    def _answer_and_evidence_go_together(self):
        if self.status == "answered" and not (self.answer.strip() and self.evidence):
            raise ValueError("an answered draft needs answer text and at least one quote")
        if self.status == "refused" and (self.answer or self.evidence):
            raise ValueError("a refused draft must not carry an answer or quotes")
        return self


class VerdictOut(_Strict):
    supported: bool
    reason: str
