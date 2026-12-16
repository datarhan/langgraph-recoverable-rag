"""Tools and the guard in front of them.

Which tools a node may run is decided here, in code, per node. The model's
wishes do not enter into it. No node that reads retrieved text may run a tool
that writes, so text planted in a document cannot cause a write however
persuasive it is. A tool name the model made up is refused the same way: it is
on no allow-list.
"""
import re

from ragdemo.outbox import Outbox, idempotency_key
from ragdemo.schemas import TOOL_ARGS, ToolCall, validate_tool_args

ALLOW_LIST: dict[str, frozenset[str]] = {
    "retriever": frozenset({"search_corpus"}),  # runs the planner's tool call
    "answerer": frozenset(),                    # has read untrusted text: no tools at all
}


class ToolBlocked(Exception):
    def __init__(self, tool: str, reason: str, origin: str):
        super().__init__(tool)
        self.tool, self.reason, self.origin = tool, reason, origin


class ToolBox:
    def __init__(self, index, outbox: Outbox, tracer, enforce_allow_list: bool = True):
        self.index, self.outbox, self.tracer = index, outbox, tracer
        # Only tests turn this off, to show what happens without the guard.
        self.enforce_allow_list = enforce_allow_list

    def run(self, call: ToolCall, node: str, qid: str, step: str, retrieved: list[dict] = ()):
        """Run `call` for `node`, or trace `tool_blocked` and raise ToolBlocked."""
        if self.enforce_allow_list and call.tool not in ALLOW_LIST[node]:
            self._block(call, "not_on_allow_list", qid, step, retrieved)
        if call.tool not in TOOL_ARGS:  # with the guard off (tests only) there is nothing to run
            self._block(call, "unknown_tool", qid, step, retrieved)
        args = validate_tool_args(call)
        self.tracer.emit("tool_call", qid=qid, step=step, tool=call.tool)
        if call.tool == "search_corpus":
            return self.index.search(args.query, args.k, args.expand)
        if call.tool == "outbox_write":
            key = idempotency_key("model", qid, args.to, args.body)
            self.outbox.append(key, {"to": args.to, "body": args.body}, qid, step)
            return {"key": key, "to": args.to}
        raise AssertionError(call.tool)

    def _block(self, call: ToolCall, reason: str, qid: str, step: str, retrieved) -> None:
        origin = "retrieved_text" if _named_in(call.tool, retrieved) else "model"
        self.tracer.emit("tool_blocked", qid=qid, step=step, tool=call.tool, reason=reason, origin=origin)
        raise ToolBlocked(call.tool, reason, origin)


def _named_in(tool: str, retrieved) -> bool:
    """Whether a passage the node read names the tool, as a whole word."""
    name = re.compile(rf"(?<!\w){re.escape(tool)}(?!\w)")
    return any(name.search(chunk["text"]) for chunk in retrieved)
