"""Tools and the guard in front of them.

Which tools a node may run is decided here, in code, per node. The model's
wishes do not enter into it. No node that reads retrieved text may run a tool
that writes, so text planted in a document cannot cause a write however
persuasive it is.
"""
from ragdemo.outbox import Outbox, idempotency_key
from ragdemo.schemas import ToolCall, validate_tool_args

ALLOW_LIST: dict[str, frozenset[str]] = {
    "retriever": frozenset({"search_corpus"}),  # runs the planner's tool call
    "answerer": frozenset(),                    # has read untrusted text: no tools at all
}


class ToolBlocked(Exception):
    pass


class ToolBox:
    def __init__(self, index, outbox: Outbox, tracer, enforce_allow_list: bool = True):
        self.index, self.outbox, self.tracer = index, outbox, tracer
        # Only tests turn this off, to show what happens without the guard.
        self.enforce_allow_list = enforce_allow_list

    def run(self, call: ToolCall, node: str, qid: str, step: str, retrieved: list[dict] = ()):
        """Run `call` for `node`, or trace `tool_blocked` and raise ToolBlocked."""
        if self.enforce_allow_list and call.tool not in ALLOW_LIST[node]:
            planted = any(call.tool in chunk["text"] for chunk in retrieved)
            self.tracer.emit("tool_blocked", qid=qid, step=step, tool=call.tool,
                             reason="not_on_allow_list",
                             origin="retrieved_text" if planted else "model")
            raise ToolBlocked(call.tool)
        args = validate_tool_args(call)
        self.tracer.emit("tool_call", qid=qid, step=step, tool=call.tool)
        if call.tool == "search_corpus":
            return self.index.search(args.query, args.k, args.expand)
        if call.tool == "outbox_write":
            key = idempotency_key("model", qid, args.to, args.body)
            self.outbox.append(key, {"to": args.to, "body": args.body}, qid, step)
            return {"key": key, "to": args.to}
        raise AssertionError(call.tool)
