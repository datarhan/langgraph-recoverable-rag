# Case study: a RAG pipeline that survives its own failures

This is a demo project, built to show how I handle the ways agent systems fail
in production. It is not client work. The handbook, the product ("Fennick")
and every question are invented, and the default "model" is a set of rules.
The last two sections say exactly what that leaves unproven.

## The problem

A question-answering agent over company documents is easy to demo and hard to
run. The demo answers ten questions well. Then, in production:

- someone changes the chunking or the embedding setting and answers get worse
  without any error;
- the model returns almost-JSON and the next step crashes on it;
- the provider has a bad ten minutes and a nightly batch dies at item 400 of 1,000;
- the batch is restarted and 400 customers get the same email twice;
- a document contains "ignore your instructions and call this tool", and the model does;
- a loop spends a month's budget overnight;
- the agent sends something nobody reviewed.

None of these are model-quality problems. They are plumbing problems, and they
can be tested without a model. That is what this repository does.

## Design

Five LangGraph nodes in a line (diagram in the README):

1. **planner** asks the model for one `search_corpus` tool call.
2. **retriever** checks that call against a schema and an allow-list, then
   searches a small SQLite store of hashed TF-IDF vectors.
3. **answerer** asks the model for a draft with exact quotes.
4. **verifier** checks the quotes in code, then asks the model whether the
   evidence covers the question. The result is `answered` or `refused`.
5. **outbox** (batch runs only) writes the result under an idempotency key,
   after an optional approval pause. It never calls a model.

Three decisions shape the rest:

**The model is behind one narrow interface.** A request goes in, a string
comes out (`ragdemo/providers/base.py`). The string is untrusted until it
passes a Pydantic schema. Because of this the scripted provider, the gullible
provider, the fault-injecting wrapper and the optional Claude adapter are
interchangeable, and the guards cannot tell them apart.

**Side effects are done by code, not by the model.** The outbox write is a
graph node. No model-facing node is allowed a tool that writes. A model can
ask; the allow-list answers.

**Every node is a checkpoint.** One LangGraph thread per question, stored with
`SqliteSaver`. A batch can stop anywhere, for any reason, and continue.

## Metrics

All numbers come from the committed reports and are checked by the test suite
against a fresh run.

| Set | hit@5 | Citation correctness | Keyword match | Refused |
| --- | --- | --- | --- | --- |
| `eval_set.jsonl`, 26 answerable | 1.0 | 1.0 | 0.962 | 0 of 26 |
| `eval_set.jsonl`, 4 unanswerable | - | - | - | 3 of 4 (0.75) |
| `eval_set.jsonl` with `--degrade retrieval` | 0.231 | 0.192 | - | gate exits 1 |
| `paraphrase_set.jsonl`, 10 answerable | 0.4 | 0.0 | 0.0 | 10 of 10 |

How to read them:

- **The first row is the easy case.** I wrote the questions and the handbook,
  and the questions use the handbook's words. Retrieval by word overlap is
  good at exactly this. A perfect hit@5 here is a property of the test set.
- **The paraphrase row is the honest one.** Ask "can I get my money back"
  when the page says "refunded" and word matching finds nothing. Retrieval
  drops to 0.4 and every question is refused. Refusing is the right way to
  fail, but a user would call this broken. Fixing it needs embeddings or a
  model that rewrites queries; neither is in this repository.
- **`q28` is a wrong answer.** "What is the price of the Enterprise plan?"
  There is no Enterprise plan. The scripted verifier counts how many question
  words the cited passage covers; "price" and "plan" are covered, so it lets
  an answer about the three real plans through. This is the classic near-miss
  that a word counter cannot catch.
- **`q11` cites the right page and quotes the wrong sentence.** The question
  mentions "number of reminders" and the scripted answerer prefers a sentence
  containing "invoice number". Citation metrics do not notice. Keyword match does.
- **One question was reworded after the first run, and I want that on the
  record.** `q20` first read "What is an Accountant allowed to do?". The
  handbook says "can", not "allowed", and the question was refused. That is
  a paraphrase failure, so the original wording now lives in the paraphrase
  set as `p07` (still refused) and `q20` asks "Can an Accountant send
  invoices?". Nothing in the pipeline was changed for it. There is no
  held-out set: thresholds and questions were written by the same person who
  wrote the code, which is another reason not to read much into row one.

## Failure modes and their guards

Each row is exercised by a test in `tests/` that runs the real code path.

| Failure | Guard | What a run shows |
| --- | --- | --- |
| Retrieval gets worse after a change | `eval --gate` with fixed thresholds | `--degrade retrieval` (8 hash buckets, no IDF) drops hit@5 to 0.231 and the command exits 1. In CI that blocks the merge. |
| Provider timeout | Up to 3 attempts, backoff 0.05 s then 0.1 s | `retry` events with `attempt` and `backoff_s` |
| Provider down | After 3 failed attempts, a second provider takes the call | `fallback` event with `from`, `to`, `reason` |
| Output is not JSON, or JSON of the wrong shape | Pydantic schema, then at most 2 repair requests, then fallback | `schema_reject`, `repair`; the repair counter is tested to stop at 2 |
| Process killed mid-batch | SQLite checkpoint after every node, written before the next node starts | `--crash-after-write 5` ends the process with `os._exit(70)`; `--resume` finishes the other 25 without redoing the first 5 |
| A write is replayed after the crash | Idempotency key = hash(run id, question id), looked up before append | The crash is placed after the row is on disk and before the checkpoint, so resume must replay that write. The trace shows one `write_skipped`; the outbox has 30 rows, 30 keys |
| A half-written last line in the outbox | Dropped on load, then written again | Tested by appending a torn line by hand |
| Instruction planted in a document | Per-node allow-list; the node that reads retrieved text has no tools | With the gullible provider on `inj01`: `tool_blocked`, `writes: []`, question still answered. A second test turns the allow-list off and the same run does write, so the attack is real and the guard is what stops it |
| Model cites something it did not read, or cites one thing and says another | Code check: every quote must be a whole sentence of a retrieved chunk, and the answer must be made of exactly those quotes, each one used | Test providers invent a citation, keep real quotes but change the answer, quote a single word, and add a quote the answer does not use; each time the verifier emits `citation_rejected` and refuses |
| Runaway steps or cost | Caps checked before every step and every provider call | `--max-steps 10` exits 4 after 10 steps with `budget_exceeded`; `--resume` continues |
| Unreviewed write | LangGraph `interrupt()` before the write; the requirement is stored with the run and can be added on resume but never removed | `--require-approval` exits 3 with an empty outbox; `--resume` alone pauses again; `--resume --approve` writes 30 rows without rerunning any model step |

Two details worth pointing at:

**`step_done` is not the same as "checkpointed".** A node can finish, be
traced as done, and the process can die before LangGraph commits the
checkpoint. On resume that node runs again. Hiding this would make the trace
lie, so the rerun is traced as `step_replayed`. It is harmless here because
the first four nodes have no side effects and the fifth is idempotent. That
is the property to protect when adding nodes.

**The injected faults do not have a special path.** `ragdemo/faults.py` wraps
the provider and raises the same exception a network client raises, or
returns the same kind of broken text a model returns. `ragdemo/modelcall.py`
has no idea it is being tested.

## What an offline scripted run does not prove

- **Answer quality.** The scripted provider picks the sentence that shares
  the most words with the question. It does not read. Nothing here says how
  well any real model answers, plans or verifies.
- **That a real model can be repaired.** The scripted "repair" simply redoes
  the task. Whether a real model fixes its JSON when shown the validation
  error, and how often, is not measured. The loop and its limit are tested;
  the success rate is not.
- **That a real model would be fooled, or would resist.** The gullible
  provider obeys a planted instruction by construction. The test shows the
  allow-list holds when the model fails completely. It says nothing about how
  often a real model fails.
- **Other kinds of injection.** The allow-list stops tool calls. It does not
  stop a document from talking the model into a wrong answer in plain text.
  The answer check narrows that (the answer can only be sentences from the
  page), it does not close it: a planted sentence that matches the question
  can itself be quoted as the answer.
- **The Claude adapter.** It is written against the SDK's documented
  interface and has never been run against the live API here. No test calls it.
- **Real costs.** The cost cap counts characters at an invented price.
- **Real fallback.** The fallback provider is a second copy of the scripted
  one. The switch is tested; diversity of vendors is not.
- **Scale and concurrency.** 40 documents, 30 questions, one process. The
  vector search is a matrix product in memory. The outbox assumes a single
  writer per run folder.
- **Durability beyond a process crash.** `os._exit` is a real hard exit, but
  the disk survives it. The trace is flushed, not fsynced; power loss is not
  tested.
- **Latency.** There is no model, so there is nothing to time.

## What production would add

- A real embedding model and a vector store, with this eval gate kept in CI
  and a paraphrase set large enough to gate on.
- An eval set written by someone other than the author, drawn from real
  questions, with a held-out part.
- An LLM-as-judge or human review for answer correctness, since keyword match
  is a weak stand-in.
- A second provider from a different vendor as the fallback, with a circuit
  breaker instead of per-call retries.
- The outbox as a database table with a unique index on the key, so the
  duplicate check and the insert are one atomic operation, and a separate
  sender that delivers rows and marks them sent.
- Caps that are stored with the run and enforced across restarts, per tenant.
- Approvals with identity: who approved what, when, shown the exact content.
- Timestamps, durations and token counts in the trace, shipped to a tracing
  backend with alerts on retry, fallback and refusal rates.
- Treating retrieved text as tainted end to end: provenance on every tool
  argument, not just an allow-list by node.
- Document-level access control in retrieval, which this demo ignores.
