"""What model output must look like before the pipeline acts on it."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArgs(_Strict):
    query: str = Field(min_length=1, max_length=300)
    k: int = Field(ge=1, le=10)
    expand: list[str] = Field(default=[], max_length=200)  # other wordings of the query's terms


class OutboxWriteArgs(_Strict):
    to: str = Field(min_length=1)
    body: str = Field(min_length=1)


TOOL_ARGS: dict[str, type[BaseModel]] = {"search_corpus": SearchArgs, "outbox_write": OutboxWriteArgs}


class ToolCall(_Strict):
    """A tool call as a model writes it. Unknown tools and bad arguments fail here."""
    tool: Literal["search_corpus", "outbox_write"]
    args: dict

    @model_validator(mode="after")
    def _args_match_the_tool(self):
        TOOL_ARGS[self.tool].model_validate(self.args)
        return self


def validate_tool_args(call: ToolCall) -> BaseModel:
    return TOOL_ARGS[call.tool].model_validate(call.args)


class PlanOut(_Strict):
    tool_call: ToolCall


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
