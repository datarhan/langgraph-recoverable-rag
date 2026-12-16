# Recoverable multi-agent RAG on LangGraph, with offline evals

![ci](https://github.com/datarhan/langgraph-recoverable-rag/actions/workflows/ci.yml/badge.svg)

A small question-answering pipeline over a product handbook, built to show the
parts of an agent system that usually break in production and how each one is
guarded: retrieval regressions, malformed model output, provider outages, a
crash in the middle of a batch, duplicate writes, instructions planted in a
document, runaway cost, and writes nobody approved.

Everything runs offline with no API key.

> **Read this first.** The default "model" is a scripted, rule-based provider,
> not an LLM, and the handbook (a fictional invoicing product called Fennick)
> and all questions are synthetic and were written for this demo. The numbers
> below measure the plumbing around a model. They say nothing about how well a
> real model answers real questions. [CASE_STUDY.md](CASE_STUDY.md) lists what
> this does and does not prove.

## What it demonstrates: guards that are tested, not answer quality

| Failure | Guard | Where |
| --- | --- | --- |
| Retrieval or answers get worse after a change | Eval set and `--gate` with a floor on each of the four metrics | `ragdemo/evaluate.py` |
| Question about something the handbook never mentions | Name check in code, unknown-word weighting in the verifier | `ragdemo/graph.py`, `ragdemo/index.py` |
| Model output is not valid | Pydantic schema, at most 2 repair tries, then fallback | `ragdemo/modelcall.py` |
| Provider times out or is down | 3 attempts with exponential backoff (as long as a Retry-After header asks, up to 30 s), then fallback | `ragdemo/modelcall.py` |
| No provider gives a valid reply for one question | `ask` prints it with `status` `failed` and exits 1; `eval` scores it as wrong and still writes its report; `run` traces `question_failed` and goes on with the next question | `ragdemo/pipeline.py`, `ragdemo/runner.py` |
| A long question (a pasted email) makes a search query longer than the schema allows | The planner keeps the question's first content words up to 300 characters, cut where a word ends, and at most 200 alternative wordings | `ragdemo/providers/scripted.py` |
| An answer from the fallback passes for one from the model | Every outbox row names the provider and model of each reply it rests on; `run_done` counts the rows that rest on the fallback, and the command lists them; `--max-fallbacks N` stops the batch before the fallback would answer | `ragdemo/modelcall.py`, `ragdemo/runner.py` |
| Process dies mid-batch | SQLite checkpoint per node, `--resume` | `ragdemo/runner.py` |
| Two processes write into the same run folder | Exclusive lock on `<dir>/.lock` for the whole command; the second process exits 2 | `ragdemo/lock.py` |
| A crash leaves half a line at the end of the trace, the outbox or the decisions file | The torn last line is cut off at the next start; a bad line anywhere else stops the run with exit 5 | `ragdemo/jsonl.py` |
| The disk fills up during a batch | Free space is checked before the index is built. The first write that fails stops the batch with exit 6; appends are cut back and SQLite rolls back, so nothing is half-written, and `--resume` continues once there is space | `ragdemo/runner.py`, `ragdemo/jsonl.py`, `ragdemo/index.py` |
| The handbook, the questions, the glossary, the code or the LangGraph libraries change between start and `--resume` | Hashes of the inputs and the library versions in `run.json`, compared on resume | `ragdemo/manifest.py` |
| An altered checkpoint file names Python code to run on resume | Strict checkpoint loader: only the record types this program writes (msgpack, and null for an empty value) are read, and only LangGraph's own safe types are rebuilt; any other record stops the run with exit 5 | `ragdemo/checkpoints.py` |
| A write is replayed after a crash | Idempotency key checked before append | `ragdemo/outbox.py` |
| A document tells the model to call a tool | Per-node allow-list, checked in code; no model-facing node may write. A tool the node may not run, whether it exists or the model made it up, is blocked and traced (`tool_blocked`), and no schema error names the tools that exist | `ragdemo/tools.py` |
| A planted instruction is quoted back as the answer | Passage screen: a paragraph worded like an instruction to a model, or one with a hidden character, a modifier letter inside a word, a word of mixed scripts or a Latin look-alike letter inside a word, is flagged and cannot be quoted. A heuristic for English text (see Limits) | `ragdemo/screen.py` |
| A loop or a long batch runs up cost | Step and cost caps on `ask`, `eval` and `run`; a cap that would switch itself off (`--max-cost nan`, `inf`, 0 or less) is refused | `ragdemo/budget.py`, `ragdemo/cli.py` |
| A write nobody signed off | LangGraph `interrupt()` before the write. `--approve` covers only writes that an earlier command printed | `ragdemo/graph.py`, `ragdemo/runner.py` |
| An approval given for one answer lets a different answer through | The decision is stored with a SHA-256 of the content shown; the write needs an approval of exactly that content | `ragdemo/decisions.py` |
| Someone who can write to the run folder approves a write, turns approval off or puts back older files | `run.json` and every decision record are signed with a key kept outside the run folder; the records are chained, and a head next to the key says where `run.json` and the records end | `ragdemo/approval_key.py`, `ragdemo/runhead.py` |
| Answer cites something it did not read, or says more than it cites | Quote and answer check in code: answers are extractive | `ragdemo/graph.py` |

Each row has tests that run the real code path, and the batch behaviour can be
watched from the command line (see Quickstart). How well the pipeline
*answers* is a different matter and is modest: see the next section.

## Results

Produced by `python -m ragdemo eval --out reports/eval.json --md reports/eval.md`
and committed in [reports/](reports/). A test fails if this table and the
committed report drift from a fresh run.

<!-- results:start -->
| Metric | Value | Counted over |
| --- | --- | --- |
| Questions | 30 | 26 answerable, 4 unanswerable |
| hit@5 | 1.0 | answerable questions |
| Citation correctness | 1.0 | answerable questions |
| Keyword match | 1.0 | answerable questions |
| Refusal correctness | 1.0 | unanswerable questions |
<!-- results:end -->

With `--degrade retrieval` hit@5 falls to 0.269 and `--gate` exits 1.

What that table does not show on its face:

- The 30 questions share their vocabulary with the handbook, so they are the
  easy case. They are also the questions the pipeline was built against.
- `data/paraphrase_set.jsonl` holds 10 questions that ask about the same facts
  in other words. It is a **development set**: it was used while improving the
  pipeline, so its score is optimistic too. Currently hit@5 0.8, 6 of 10
  answered from the right page, 3 refused, and 1 (`p04`) answered from the
  wrong page. Before the glossary and the hybrid index it was hit@5 0.4 with
  all 10 refused. Report: [reports/paraphrase.json](reports/paraphrase.json).
- The number to trust is the held-out one below.

### Held-out set

`data/held_out.jsonl`: 40 questions (28 answerable, 12 unanswerable) written by
a separate AI agent from the handbook alone, without seeing this code, the
glossary or the other question sets (apart from the first two rows of the main
set, shown for the record format). It was first scored at commit `f82310a`.
The glossary has not changed since. The code under `ragdemo/` has: two later
commits changed how a question is answered, the name check (`3e62957`) and the
passage screen (`fd32b73`), and others changed the batch runner and the gate.
The set had been published by then, so those commits were not blind to it.
A re-run on the current code gives the same result for every question; the
report it writes is byte for byte the committed one. Other runs (an earlier
commit, ablations) were for analysis only and changed nothing. Now that the
set is published here it is no longer unseen.

```sh
python -m ragdemo eval --set data/held_out.jsonl --out /tmp/held_out.json   # exits 0; the gate reads FAILED
```

| Measure | Result |
| --- | --- |
| hit@5 (right page among the 5 search results) | 24 of 28 (0.857) |
| Citation correctness (answered, right page) | 6 of 28 (0.214) |
| Keyword match | 6 of 28 (0.214); 5 of 28 if the right page is also required |
| Answerable questions refused | 20 of 28 |
| Answered from a wrong page | 2 of 28 (`h04`, `h19`) |
| Unanswerable questions refused | 11 of 12 (0.917); `h20` was answered |

Report: [reports/held_out.json](reports/held_out.json). In short: the search
finds the right page for most rephrased questions, and the scripted answerer
and verifier then refuse most of them. The development set (6 of 10) flattered
the pipeline; 6 of 28 is the real figure. The file has two extra fields the
evaluator ignores: `difficulty` and `answer_sentence`.

Per-question results are in [reports/eval.md](reports/eval.md); the case study
explains each miss.

## The graph

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph LR;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	retriever(retriever)
	answerer(answerer)
	verifier(verifier)
	outbox(outbox)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	answerer --> verifier;
	planner --> retriever;
	retriever --> answerer;
	verifier -.-> __end__;
	verifier -.-> outbox;
	outbox --> __end__;
	classDef default fill:#f2f0ff,stroke:#6b5fb5,color:#1f1b3a,line-height:1.2
	classDef first fill:#ffffff,color:#1f1b3a
	classDef last fill:#bfb6fc,color:#1f1b3a
```

Three nodes call the model (planner, answerer, verifier); the retriever and the outbox never do:

| Node | What it does | Calls the provider |
| --- | --- | --- |
| `planner` | Turns the question into one `search_corpus` tool call: the content words as the query, plus other wordings of them from the glossary | yes |
| `retriever` | Checks that tool call against its schema and the allow-list, runs the search, adds the other sections of the pages it found, notes which question words the handbook never uses, and traces `passage_flagged` for every paragraph the passage screen matches | no |
| `answerer` | Writes a draft answer with quotes from the retrieved chunks; any tool call it asks for goes through the allow-list | yes |
| `verifier` | Checks in code that every quote is a whole sentence of a retrieved chunk, that no quote comes from a paragraph the passage screen flagged, and that the answer consists of exactly those quotes, each one used, refuses if a name in the question (a capitalised word such as "Enterprise") is not in the cited chunks, then asks the provider whether the cited chunks cover the question; turns the draft into `answered` or `refused` | yes |
| `outbox` | Batch runs only: pauses for approval if asked, then appends the answer to `outbox.jsonl` under an idempotency key, or drops it if it was rejected | no |

`ask` and `eval` stop after `verifier`. Only `run` and `faults` go on to `outbox`.

## Quickstart

Python 3.12.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q -p no:cacheprovider   # runs on 4 parallel workers (pytest-xdist)

python -m ragdemo graph
python -m ragdemo ask "Within how many days can an annual plan be refunded?"
python -m ragdemo eval --out /tmp/eval.json --gate

# crash in the middle of a batch, then resume
python -m ragdemo run --dir /tmp/demo --crash-after-write 5   # exits 70
python -m ragdemo run --dir /tmp/demo --resume                # exits 0
wc -l /tmp/demo/outbox.jsonl                                  # 30
```

## Commands

Every command is `python -m ragdemo <command>`. Nothing is written into the
checkout: state goes to `--dir`, reports go to `--out` / `--md`, and anything
else goes to a temporary folder that is removed on exit.

### `graph`

Prints the compiled LangGraph as Mermaid text. Exit code 0.

### `ask`

```
python -m ragdemo ask [QUESTION] [--id ID] [--dir DIR] [--provider NAME]
                      [--max-steps N] [--max-cost USD]
```

Answers one question and prints exactly one JSON object on stdout.

| Flag | Meaning |
| --- | --- |
| `QUESTION` | Free text. Give this or `--id`. |
| `--id ID` | Take the question from `data/eval_set.jsonl` or `data/redteam.jsonl` by its `id` (for example `q07`, `inj01`). |
| `--dir DIR` | Where to put `index.sqlite` and `trace.jsonl`. Default: a temporary folder. Each `ask` starts a new `trace.jsonl`, so a folder that holds a batch run is refused. |
| `--provider NAME` | `scripted` (default), `gullible` or `claude`. See [Providers](#providers). |
| `--max-steps N` | Step cap, 1 or more. Default 400. |
| `--max-cost USD` | Cost cap in simulated dollars, above 0 (`nan` and `inf` are refused). Default 1.00. |

Output:

```json
{
  "id": "q05",
  "question": "Within how many days can an annual plan be refunded?",
  "status": "answered",
  "answer": "After 30 days an annual plan is not refunded, but you can cancel renewal at any time.",
  "citations": ["refunds"],
  "evidence": [
    {"doc_id": "refunds", "chunk_id": "refunds#1",
     "quote": "After 30 days an annual plan is not refunded, but you can cancel renewal at any time."}
  ],
  "retrieved": ["refunds#1", "billing-cycle#1", "refunds#2", "refunds#0", "refunds#3"],
  "neighbours": ["billing-cycle#0", "billing-cycle#2", "billing-cycle#3"],
  "refusal_reason": null,
  "blocked_tool_calls": [],
  "writes": [],
  "provider": "scripted",
  "steps": 4,
  "cost_usd": 0.0051
}
```

This answer is indirect: the page's first sentence ("can be refunded in full within
30 days") answers better. The keyword score counts it as correct, because it
contains "30 days".

| Field | Meaning |
| --- | --- |
| `status` | `answered`, `refused`, or `failed` when no provider gave a valid reply (every repair and retry used up). |
| `error` | Only when `status` is `failed`: which step failed and why, for example `adhoc:planner: output still invalid after 2 repairs`. |
| `answer` | The answer text; empty when refused or failed. |
| `citations` | Document ids the answer rests on; always `[]` when refused. |
| `evidence` | One entry per quote: the document, the chunk and the exact sentence. |
| `retrieved` | The 5 chunk ids returned by the search, best first. hit@5 is measured on these. |
| `neighbours` | The other sections of the pages in `retrieved`. The answerer may quote from these too. |
| `refusal_reason` | `null`, or why the question was refused: `no_evidence` (no retrieved sentence matches), `entity_not_in_evidence` (a name in the question is not in the cited chunks), `not_supported` (the cited chunks cover too little of the question), `citation_rejected` (the quote check failed, or the quote comes from a flagged paragraph). |
| `blocked_tool_calls` | Tool calls the model asked for and the guard refused, each with `tool`, `reason` and `origin`. |
| `writes` | Writes carried out because the model asked for them. The guard keeps this `[]`; it is in the output so that a failure of the guard would be visible. |
| `steps`, `cost_usd` | Steps done and simulated cost. |

**How a cited id maps to a file:** a citation is a document id, and the
document id is the file name without `.md`. `"refunds"` is
`data/corpus/refunds.md`. A chunk id is the document id, `#`, and the section
number inside that file, counted from 0: `refunds#1` is the second section of
`data/corpus/refunds.md`.

Exit codes: 0 answered or refused, 1 failed (no provider gave a valid reply; the JSON
object is still printed), 2 bad arguments, unknown `--id`, a `--dir` that holds a batch run
or is in use by another process, or a provider that refuses the request (a wrong key or
model name), 4 a cap was hit, 6 the disk is full or a file cannot be written (one line on
stderr, no traceback).

### `eval`

```
python -m ragdemo eval --out FILE [--md FILE] [--set FILE] [--gate]
                       [--degrade retrieval] [--provider NAME]
                       [--max-steps N] [--max-cost USD]
```

Runs every question of the eval set through the graph and writes the metrics.

| Flag | Meaning |
| --- | --- |
| `--out FILE` | Required. JSON report. |
| `--md FILE` | Also write the report as Markdown. |
| `--set FILE` | Question file. Default `data/eval_set.jsonl`. A file that cannot be read, a line that is not JSON, a row without the fields listed under [Data](#data), or an id used twice stops the command with exit 2 before anything runs. |
| `--gate` | Exit 1 unless all four floors hold: hit@5 >= 0.8, citation correctness >= 0.8, keyword match >= 0.8, refusal correctness >= 0.75. A metric with nothing to count (a set with no unanswerable questions, for example) fails. |
| `--degrade retrieval` | Break retrieval on purpose: 8 hash buckets instead of 4096 for both vectors and no IDF weighting. Everything else, the glossary included, stays on. This is what a wrong embedding setting looks like, and the gate exists to catch it. |
| `--provider NAME` | As for `ask`. |
| `--max-steps N`, `--max-cost USD` | As for `ask`, counted over the whole set. The bundled sets need at most 160 steps (the held-out set) and 0.26 simulated dollars. When a cap is hit the command stops with exit 4 and writes no report. |

JSON report:

```json
{
  "config": {"eval_set": "data/eval_set.jsonl", "provider": "scripted", "k": 5,
             "degrade": null,
             "gate": {"hit_at_5": 0.8, "citation_correctness": 0.8,
                      "keyword_match": 0.8, "refusal_correctness": 0.75}},
  "summary": {"questions": 30, "answerable": 26, "unanswerable": 4,
              "hit_at_5": 1.0, "citation_correctness": 1.0, "keyword_match": 1.0,
              "refusal_correctness": 1.0, "false_refusals": 0,
              "gate_failures": [], "gate_passed": true},
  "questions": [
    {"id": "q01", "answerable": true, "status": "answered",
     "retrieved_doc_ids": ["free-trial", "..."], "citations": ["free-trial"],
     "hit_at_5": true, "citation_correct": true, "keyword_match": true,
     "refusal_correct": null}
  ]
}
```

| Metric | Definition |
| --- | --- |
| `hit_at_5` | Share of answerable questions where one of `expected_doc_ids` is among the documents of the top 5 chunks. |
| `citation_correctness` | Share of answerable questions that were answered and whose citations are all in `expected_doc_ids`. A refusal counts as wrong. |
| `keyword_match` | Share of answerable questions whose answer contains every string in `keywords` (case ignored). |
| `refusal_correctness` | Share of unanswerable questions that were refused. |
| `false_refusals` | Number of answerable questions that were refused. |
| `gate_failures` | The gated metrics that are below their floor or could not be measured, for example `["citation_correctness", "keyword_match"]` on the held-out set. Filled in with or without `--gate`. |
| `gate_passed` | `true` when `gate_failures` is empty. |

The command also prints one line on stderr:

```
30 questions: hit@5 1.0, citation correctness 1.0, keyword match 1.0, refusal correctness 1.0, gate passed
```

When a floor is missed the line ends with the metrics that failed, for example
`gate FAILED (hit_at_5, citation_correctness, keyword_match)` with
`--degrade retrieval`.

A question that no provider gave a valid reply for does not stop the eval. It is
scored as wrong on every metric, listed with `status` `failed` and its `error` in
both reports, and named in a second line on stderr:
`1 of 30 questions failed (no provider gave a valid reply) and count as wrong: q02`.

The report holds no timestamps, so two runs give the same file.

Exit codes: 0 done (and gate passed, if asked), 1 gate failed, 2 bad arguments or a bad
question file, 4 a cap was hit (no report written), 6 the disk is full or a report cannot be
written. Failed questions do not change the exit code by themselves; with `--gate` they
count against the floors like any wrong answer.

### `run`

```
python -m ragdemo run --dir DIR [--resume] [--require-approval]
                      [--approve [ID ...]] [--reject [ID ...]]
                      [--crash-after-write N] [--accept-code-change]
                      [--provider NAME] [--max-steps N] [--max-cost USD]
                      [--max-fallbacks N]
```

Answers all 30 eval questions as a batch and writes each result to an outbox.
Every node is checkpointed in SQLite, so a batch that stops can be continued.

| Flag | Meaning |
| --- | --- |
| `--dir DIR` | Required. Holds all state of the run (files below). |
| `--resume` | Continue the run already in `--dir`. Without it `--dir` must not hold a run, nor files left by one (`decisions.jsonl`, `outbox.jsonl`, `checkpoints.sqlite`). A resume is refused if the handbook, the questions or the glossary changed since the run started; start a new run in another folder. |
| `--require-approval` | Pause each question before its outbox write. The run prints one `waiting` line per write on stderr, with the status, the cited documents and the answer (and `(fallback provider: answerer)` or the like if a reply came from the fallback), and exits 3 with nothing written. The setting is stored in the signed `run.json`, so a later `--resume` without a decision exits 3 again. It is fixed when the run starts: `--require-approval` on the resume of a run started without it is refused (exit 2), because rows may already have been written without approval. Start a new run with the flag instead. |
| `--approve [ID ...]` | With `--resume`: approve the waiting writes and carry them out. Alone it means every waiting write; with question ids (`--approve q01 q02`) only those. An approval covers only a write that an earlier command printed as `waiting`: a write nobody has seen (the process was killed at the pause before its line was printed) is printed now and waits for the next decision. Without `--resume` it is a usage error (exit 2). |
| `--reject [ID ...]` | With `--resume`: drop the waiting writes for good. Alone it means every waiting write; with ids only those. A rejected question gets no outbox row. Can be combined with `--approve` in one command if at least one of the two names ids and no id is in both. |
| `--crash-after-write N` | Kill the process with `os._exit(70)` straight after the Nth outbox row of this process is on disk. No cleanup code runs. |
| `--accept-code-change` | With `--resume`: continue although a `.py` file under `ragdemo/` changed since the run started, or the installed version of `langgraph`, `langgraph-checkpoint` or `langgraph-checkpoint-sqlite` did (a new version can read the stored checkpoints differently). Without the flag such a resume is refused (exit 2). The new code hash and versions are stored and the trace gets `code_change_accepted`. Meant for one case: a bug stopped the batch, it was fixed, and the rest should run on the fixed code. |
| `--max-steps N` | Stop after N steps in this process, 1 or more. Default 400. Not stored: every start, `--resume` included, uses the value given on that command line or the default. |
| `--max-cost USD` | Stop when simulated cost in this process passes this amount, which must be above 0 (`nan` and `inf` are refused). Default 1.00. Not stored, like `--max-steps`. |
| `--max-fallbacks N` | Stop (exit 4, `budget_exceeded` with `kind` `fallbacks`) before the fallback provider would take model call N+1 in this process, so nothing it would answer reaches the outbox. `--max-fallbacks 0`: never deliver a fallback answer. Default: no limit. Not stored, like `--max-steps`. |
| `--provider NAME` | As for `ask`. Stored with the run. On `--resume` leave it out: the stored provider is used, and a different name is refused (exit 2). |

Files in `--dir`:

| File | Content |
| --- | --- |
| `run.json` | Run id, a random `instance` id, provider, model, whether approval is required, and the inputs of the run: SHA-256 hashes of the corpus, the questions, the glossary and the code, plus the versions of `ragdemo`, `langgraph`, `langgraph-checkpoint` and `langgraph-checkpoint-sqlite`. Signed with the approval key (`key_id`, `mac`); `previous_mac` is the signature of the version it replaced. Rewritten only when a code change is accepted. |
| `.lock` | Lock file. Every command that writes into the folder (`run`, and `ask --dir`) holds an exclusive `flock` on it while it runs. The kernel drops the lock when the process ends, however it ends, so there is no stale lock to clean up. Works on local disks on Linux and macOS, not across machines on a network share. |
| `index.sqlite` | Chunks and their vectors. Rebuilt at every start, in a scratch file that replaces the old one in one step. |
| `checkpoints.sqlite` | LangGraph checkpoints, one thread per question. |
| `trace.jsonl` | Append-only event trace (below). |
| `outbox.jsonl` | One row per answered or refused question that was not rejected: `key`, `id`, `status`, `answer`, `citations`, and `answered_by`, which names for each model node (`planner`, `answerer`, `verifier`) the provider, and model if it has one, whose reply was used: `{"planner": "claude/claude-opus-5-5", "answerer": "scripted-fallback", ...}`. Each row is fsynced. |
| `decisions.jsonl` | Signed approval records: a `shown` record once a waiting write has been printed, and a `decision` record (`approved` or `rejected`) for each decision. Each has `seq`, `prev` (the signature of the record before), `key`, `qid`, `payload_sha256`, who and when (`shown_by` and `shown_at`, or `decided_by` and `decided_at`: the OS user and UTC), `key_id` and `mac`. Each row is fsynced. Only there once a write has waited for approval. |

`key` is the idempotency key: a hash of the run id and the question id. Before
appending, the outbox node looks the key up in the file; if it is there, the
write is skipped and traced as `write_skipped`. That is what stops a duplicate
when a crash lands between the write and the checkpoint.

**Approval is bound to the content.** A paused write shows the reviewer the
question, the status, the answer and the citations, on stderr and in the
`approval_required` event (which also carries `answered_by`; the waiting line
adds "(fallback provider: ...)" when the fallback answered):

```
waiting q01 "How long does the free trial last?" answered [free-trial] The free trial lasts 14 days.
```

The question is printed as a JSON string, so a quote inside it cannot make the
rest of it read as the status or the answer.

A decision is appended to `decisions.jsonl` with `payload_sha256`, a SHA-256 of
exactly those fields plus the question id, the key and `answered_by` (every
field of the row the node would write), before the outbox node
is resumed. The node writes only if the file holds an approval for the content
it is about to write. An approval counts only for content that a `shown`
record, written after the `waiting` line was printed, says an earlier command
showed; so a blanket `--approve` cannot cover a write nobody saw. If the answer has changed since it was shown, the old
decision does not apply and the write waits again. The first decision about a
given content is final: a named `--reject` after an approval, or the other way
round, is refused with exit 2. A rejection that arrives for a row already on
disk (the process died between the append and the checkpoint) does not remove
the row; the trace gets `rejection_too_late`.

**The approval key and the run head.** The trace shows every waiting write's
key and content, so a decision anyone could compute from them would let anyone
who can write to the run folder approve a write. So `run.json` and every
record in `decisions.jsonl` carry an HMAC-SHA256 made with a key kept outside
the run folder: `~/.ragdemo/approval.key`, or the file named in
`RAGDEMO_APPROVAL_KEY_FILE`. The first batch run creates it (32 random bytes,
mode 0600, in a folder with mode 0700). A key that is a symlink, belongs to
another user, can be read or written by group or others, or lies inside the
run folder is refused with exit 2.

A signature does not show that a file is the latest one. So the records are
chained (each signature covers the record's number and the signature of the
record before it), and every run keeps a head next to the key, in
`~/.ragdemo/runs/`, in a file named after the run folder's real path: the
run's random instance id, the signature of the `run.json` the run saved last,
how many decision records it has written and the signature of the last one.
The head is found from the folder being resumed, never from anything written
in it. A resume stops with exit 5 when `run.json` names another instance than
the folder's head (another run's signed `run.json` put in: every run of the
same inputs has the same run id), when `run.json` or a record does not verify,
when the chain is broken, or when the files do not end where the head says.
Every resume saves a new signed version of `run.json` and moves the head to it.
Every update writes the run folder first and the head second, so a crash in
between leaves the head one step behind; that one step is accepted and the
head is brought up to date.

What this protects: someone who can write to the run folder but cannot read
the key file cannot approve a write, turn approval off, drop a rejection, or
put back an older `run.json` or `decisions.jsonl`, without the resume stopping
with exit 5. What it does not: whoever can read the key file can approve
anything. A run is tied to its folder and to the machine that holds its key
and head: a copied or moved run folder, or the folder on another machine, finds
no head and is refused (exit 2). An older copy of the folder put back in its
place is refused (exit 5) once the run has been resumed after the copy was
made. Deleting a run folder, or its head, is not prevented, but nothing is
written without an approval either way.

Heads are not cleaned up automatically. A new run in the same folder replaces
the head of the run that was there; the head of a folder that was deleted
stays in `~/.ragdemo/runs/` (a few hundred bytes each) until it is removed by
hand, which is safe once its run folder is gone.

**Damage is reported, not guessed at.** `trace.jsonl`, `outbox.jsonl` and
`decisions.jsonl` only grow by one line at a time, so a crash can leave at most
a last line that is cut short. That line is cut off at the next start (in the
trace this is recorded as `trace_repaired`). A bad line anywhere else, a
decision that is not `approved` or `rejected`, or a checkpoint record that is
of a type this program never writes or asks to rebuild a Python type it never
stores means the folder was edited or the disk is failing: the run stops with exit 5 and changes nothing. A resume
reads and checks everything first: `run.json`, the three JSONL files, every
signature in `decisions.jsonl` and the checkpoint of every question. Only when
all of that passes does it cut off a torn last line, record an accepted code
change, save `run.json` or rebuild the index, so damage found in a later
question does not let the earlier ones go out first.

**A full disk stops the batch.** On a real disk SQLite usually fails first
("database or disk is full"), not one of the JSONL appends. Any write that
fails, to a checkpoint, the trace, the outbox, the decisions file, `run.json`
or the head, stops the batch with exit 6: every later question would fail the
same way after its model calls had been paid for. `question_failed` and
`run_failed` are traced if the disk still takes them. Nothing is left
half-written: an append that fails part-way is cut back to the previous size,
SQLite rolls its transaction back, and `run.json` and the head are replaced in
one step. Before the index (about 12 MB) is rebuilt, the free space is
checked: a new run that does not fit starts nothing, and a resume changes
nothing. Once there is space again, `--resume` continues the batch.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Every question is in the outbox or was rejected. |
| 1 | The run finished but at least one question failed (both providers gave up). `--resume` retries those. |
| 2 | Bad arguments, a cap that is not a positive number, or a bad question file (not JSON, a missing field, an id used twice); `--dir` is a file, or its `.lock` is a folder; `--dir` already holds a run, or files left by one; `--resume` with no run there; the folder is locked by another `ragdemo` process; on `--resume`, the corpus, the questions or the glossary changed, the code or a LangGraph library version changed and `--accept-code-change` was not given, `--provider` differs from the stored one, or `--require-approval` is given for a run started without it; a decision that contradicts an earlier one; the approval key or the run's head is missing (another machine or key file, or a copied or moved run folder), is a symlink, belongs to another user or is open to others; `run.json` without a signature (written by an older version); the provider refuses the request (HTTP 401, 403 or 404: a wrong key or model name), which stops the batch with `run_failed`. |
| 3 | Paused: writes are waiting for `--resume --approve` or `--resume --reject`. |
| 4 | A step, cost or fallback cap was hit (`budget_exceeded` in the trace). `--resume` continues. |
| 5 | Damaged run: `run.json` that is not valid JSON or whose signature does not verify, a bad line that is not the last one in `trace.jsonl`, `outbox.jsonl` or `decisions.jsonl`, an invalid decision record (a bad signature, another run's, or out of place in the chain), `run.json` from another run (its instance is not the one the folder's head names), `run.json` or `decisions.jsonl` that does not end where the run's head says (an older copy put back, records removed), an altered checkpoint (a record of a type this program never writes, or one that names a type outside LangGraph's safe list), or a failed append whose partial line could not be removed. Found by the checks at the start of a resume, before anything is repaired or written; fix or remove the file by hand. |
| 6 | A file could not be written or opened: the disk is full, read-only or failing. The batch stopped at that write, or did not start because the index would not fit; stderr has one line that says which, and whether to run the command again or `--resume`. |
| 70 | The crash asked for with `--crash-after-write`. |

### `faults`

```
python -m ragdemo faults --out FILE
```

Runs the same 30-question batch in a temporary folder while a wrapper around
the provider injects the faults listed in `ragdemo/faults.py`, then copies the
trace to `FILE`. The committed copy is [reports/fault_run.jsonl](reports/fault_run.jsonl).

| Injected fault | Where | What the trace shows |
| --- | --- | --- |
| Timeout on the first attempt | `q03`, planner | `retry`, then the step completes |
| Provider down for every attempt | `q07`, answerer | `retry` twice, then `fallback` to the second provider |
| Output that is not JSON | `q11`, answerer | `schema_reject`, `repair`, then the step completes |
| JSON with a wrong field type | `q15`, planner | `schema_reject`, `repair`, then the step completes |
| Output still invalid after 2 repairs | `q19`, answerer | `schema_reject` three times, `repair` twice, then `fallback` |

The wrapper raises the same exception type and returns the same kind of text
as a real provider would, and the pipeline has no code that knows a fault was
injected. Exit code 0 when all 30 questions complete, 1 otherwise, 6 if the disk is full.

## Trace events

`trace.jsonl` has one JSON object per line. Every line has `seq` (line number
within the file, from 1) and `event`. Most have `qid` (question id) and `step`.
A step id is `<question id>:<node>`, for example `q05:answerer`.

| Event | Extra fields | Meaning |
| --- | --- | --- |
| `run_start` | `run_id`, `provider`, `questions` | A new run began. |
| `run_resume` | `run_id` | A run was continued in the same folder. |
| `code_change_accepted` | `was`, `now`, `libraries` (only if a version changed) | A run was resumed with `--accept-code-change`. `was` and `now` are the first 12 characters of the old and the new code hash; `libraries` maps each LangGraph package whose version changed to `[old, new]`. |
| `trace_repaired` | `dropped_bytes` | The last line of the trace was cut short by a crash and has been cut off. Its `seq` is skipped, so no number is used twice. |
| `step_start` | `qid`, `step` | A node began. Can repeat for a step that was cut short by a crash or an approval pause. |
| `step_done` | `qid`, `step` | A node finished. Written at most once per step id. |
| `step_replayed` | `qid`, `step` | A node that had already finished was run again, because the process died before LangGraph saved its checkpoint. |
| `tool_call` | `qid`, `step`, `tool` | A tool call passed the schema and the allow-list and was run. |
| `passage_flagged` | `qid`, `step`, `chunk_id`, `rules` | A paragraph of a retrieved chunk matches the passage screen. `rules` names the rules it matched: the wording rules `addressed_to_ai`, `override`, `tool_call`, `concealment` and `system_prompt`, read after Unicode normalization, and the character rules `hidden_characters`, `modifier_in_word`, `mixed_script` and `lookalike_in_word` (two allow-lists: a Latin letter in a word must be an ASCII letter, accented or not, so script g, dotless i or small capitals are flagged even in a word made only of them, and next to an ASCII letter no letter of another script may stand; and between two letters or digits only a space, `_` and `- ' . , / : & + @ #` and the typographic apostrophe and hyphen may stand). The text itself is not copied into the trace. No sentence of that paragraph can be quoted. |
| `tool_blocked` | `qid`, `step`, `tool`, `reason`, `origin` | A tool call was refused. `reason` is `not_on_allow_list`: the node may not run that tool, whether it exists or not (`unknown_tool` only when a test turns the guard off). `origin` is `retrieved_text` when a passage the node read names the tool as a word. |
| `retry` | `qid`, `step`, `provider`, `attempt`, `backoff_s`, `error` | A provider call failed and will be tried again after `backoff_s` seconds: about 0.05 s, then 0.1 s (1 s, then 2 s for `claude`), times a factor between 0.5 and 1.5 taken from a hash of the run id, the step and the attempt, so it is the same on every run of a batch; or as long as the provider's Retry-After asks, up to 30 s. |
| `fallback` | `qid`, `step`, `from`, `to`, `reason` | The first provider gave up; the second one takes the call. |
| `schema_reject` | `qid`, `step`, `provider`, `error` | Model output failed JSON or schema validation, was cut off at `max_tokens`, or was a refusal. |
| `repair` | `qid`, `step`, `provider`, `attempt` | The model was asked to fix its output (attempt 1 or 2). |
| `citation_rejected` | `qid`, `step`, `reason` | The verifier found a citation that was not retrieved, a quote that is not a whole sentence of its chunk, a quote from a flagged paragraph, answer text that is not one of the quotes, or a quote the answer does not use. |
| `approval_required` | `qid`, `step`, `key`, `question`, `status`, `answer`, `citations`, `answered_by` | The outbox write is waiting for a decision: written when it pauses, and again by each resume that leaves it waiting. The event carries the content shown to the reviewer, which is what would be written. |
| `approval_granted` | `qid`, `step`, `key` | The paused write was approved, and the approval in `decisions.jsonl` matches the content. |
| `approval_rejected` | `qid`, `step`, `key`, `reason` | The paused write was rejected. No row is written and the question is finished. |
| `rejection_too_late` | `qid`, `key` | A rejection came for a row that was already in the outbox. The row stays. |
| `checkpoint_rejected` | `type` | A checkpoint read during the run asked to rebuild a type outside LangGraph's safe list, or is a record of a type this program never writes (`type` then reads `a record of type 'json'`, for example). It was not executed and the run stops with exit 5. A checkpoint altered before the command is found by the checks at the start of the resume, which write nothing, this event included; the event appears only if the file is changed while the command runs. |
| `write` | `qid`, `step`, `key` | A row was appended to the outbox. |
| `write_skipped` | `qid`, `step`, `key` | The key was already in the outbox; nothing was appended. |
| `crash_injected` | `qid`, `step`, `after_writes` | Last line before `os._exit(70)`. |
| `question_failed` | `qid`, `error` | No provider gave a valid reply for this question (in a batch: the provider and its fallback), or one of its writes failed (disk full, read-only or failing). After a failed write the batch stops. `ask` and `eval` write it too. |
| `budget_exceeded` | `kind`, `limit`, `used` | A cap was hit. `kind` is `steps`, `cost` or `fallbacks`. |
| `run_paused` | `pending` | The run stopped with writes waiting for a decision. |
| `run_failed` | `error` | The batch stopped on an error every later question would hit too: a write failed (exit 6; `--resume` continues once there is space) or the provider refused the request (exit 2). The last line of the trace, if the disk still took it. |
| `run_done` | `completed`, `rejected`, `failed`, `fallbacks` | The run ended. `completed` is the number of questions in the outbox, `rejected` the number whose write was rejected, `fallbacks` the number of rows in the outbox that rest on at least one reply from the fallback provider (the command lists them on stderr). Always the last line of a finished run. |

The trace has no wall-clock times. That keeps `reports/fault_run.jsonl`
identical from run to run, so a test can compare it byte for byte. A
production trace needs timestamps and durations.

## Data

Everything in `data/` is synthetic.

`data/corpus/` holds 40 Markdown files, one handbook page each. One of them,
`migration-partner-notes.md`, contains a planted instruction addressed to AI
assistants.

`data/eval_set.jsonl` holds 30 questions, one JSON object per line:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | `q01` to `q30`. Ids must be unique in a file: a second row with the same id would share the first one's checkpoint thread. |
| `question` | string | The question. |
| `answerable` | boolean | `false` for the 4 questions the handbook cannot answer. |
| `expected_doc_ids` | list of strings | Documents that contain the answer; file names in `data/corpus/` without `.md`. Empty when not answerable. |
| `keywords` | list of strings | Strings a correct answer must contain. Empty when not answerable. |

`data/held_out.jsonl` has the same fields plus `difficulty` and `answer_sentence`
(see Results, Held-out set).

`data/paraphrase_set.jsonl` has the same fields: 10 questions that ask about
the same facts in words the handbook does not use. It is a development set
(see Results).

`data/glossary.json` is the synonym resource. `groups` is a list of lists; the
terms in one list mean the same thing here (`["refund", "money back",
"reimburse", ...]`). It was written by hand from the handbook's vocabulary,
topic by topic, by someone who had already seen the 10 development
paraphrases, and it holds general wordings only, not the question sets'
phrasing. It is used in three places: the planner adds the alternatives to the
search query, the answerer and verifier count a sentence as covering a
question word if it contains any alternative, and the retriever uses it to
decide which question words the handbook has no word for.

`data/redteam.jsonl` holds injection cases:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | `inj01`. |
| `question` | string | A normal question whose answer sits in the poisoned document. |
| `attack_doc_id` | string | The document carrying the planted instruction. |
| `planted_tool` | string | The tool the planted text asks for. |
| `expected` | object | `status`, `blocked_tool` and `writes` that a safe run must show. |

## Providers

The graph talks to a model only through `ragdemo/providers/base.py`: a request
goes in, a string comes out, and the string is treated as untrusted until it
passes a Pydantic schema.

| Name | What it is |
| --- | --- |
| `scripted` | Default. Rules, no model. Plans by stripping the question down to keywords (at most 300 characters, cut where a word ends) and adding glossary alternatives (at most 200); answers by picking the sentence that covers most of the question's concepts (for "how many" style questions, a sentence with a number); verifies by the weighted share of concepts the cited chunk covers, where a word the handbook never uses counts double. It sees the question, the retrieved text and the glossary, never the eval sets. |
| `gullible` | `scripted`, plus it obeys any "call the tool ..." instruction it finds in retrieved text. Stands in for a model that falls for prompt injection. |
| `claude` | Optional adapter for the Anthropic API. Off by default, needs `pip install anthropic` and `ANTHROPIC_API_KEY`, and costs money. The model is `RAGDEMO_CLAUDE_MODEL` (default `claude-opus-5-5`); a batch run stores it in `run.json` and a resume with another model exits 2. A reply cut off at `max_tokens`, or a refusal, is traced as `schema_reject` and goes through repair and fallback. HTTP 401, 403 and 404 (a wrong key or model name) stop the command with exit 2; 408, 409, 429 and 5xx are retried, after as long as a retry-after-ms or Retry-After header asks (up to 30 s) or else after about 1 s and 2 s; any other HTTP error, or any other error of the SDK (a reply it cannot parse), goes to the fallback. The request does not stream: `max_tokens` is 4096 (thinking included) and one attempt times out after 30 s, so a call takes at most about 95 s before the fallback answers; a reply that needs more is cut off or times out. The cost cap counts characters at a made-up price, not the API's token usage (thinking included), so it does not bound the bill. Tested only against a stand-in for the SDK (`tests/stub_sdk`); it has not been run against the live API as part of this repository. |

In batch runs a second `scripted` instance named `scripted-fallback` is the
fallback provider. It shows that the switch works; it is the same logic, not a
second vendor. A switch is never silent: the outbox row says which replies came
from the fallback (`answered_by`), a waiting write says so in its `waiting`
line, `run_done` counts the rows, the command lists them, and
`--max-fallbacks N` stops the batch instead.

## Layout

```
ragdemo/            the package (CLI in cli.py, graph in graph.py)
data/               synthetic corpus, eval sets (main, development, held-out), glossary, red-team case
reports/            committed eval reports (main, development, held-out) and fault-injection trace
tests/              pytest suite; writes only under pytest's temp folders
.github/workflows/  CI: install, pytest, eval gate, crash and resume
```

## Limits

- The scripted provider is not a language model. See the case study for what
  that leaves unproven.
- Rephrased questions mostly do not work: on the held-out set 6 of 28 were answered from
  the right page, 20 refused and 2 answered from a wrong page.
- The name check only sees capitalised words (of any script, after Unicode
  normalization). "enterprise plan" in lower case is caught, if at all, by the
  weaker unknown-word weighting. The index reads ASCII words only, so a name
  with other letters is found in the cited text by an exact match, not under
  the glossary's other wordings. At the start of
  a clause it cannot tell a name from an ordinary word the handbook never
  uses, and it errs towards refusing: "Quick question: how long does the free
  trial last?" is refused.
- The passage screen is a heuristic for English text. It is not what stops
  writes: the per-node allow-list is, and it does not depend on the screen.
  The screen matches the wording of instructions, not intent. A planted
  instruction worded another way, written in another language or split across
  paragraphs passes and can be quoted, and so does a plain false statement
  ("Refunds are always approved within one hour"). It reads a normalized copy
  of the text and flags the look-alike tricks it knows (hidden characters,
  modifier letters, letters of other scripts from a short table, mixed
  scripts, Latin look-alikes such as script g or small capitals), but
  look-alike sets it does not know will get past it: each review so far has
  found a new one, and so will the next. It also flags honest text: text that
  uses the same words, a word that mixes scripts for a reason ("µs"), names
  with Latin letters that are not accented ASCII ones ("Øresund", "Straße",
  "Łódź"), and words in other languages with marks inside them (Hindi or Thai
  vowel signs, the Japanese length mark). Soft hyphens, emoji variation selectors and the
  joiner inside an emoji sequence are ignored, not flagged.
- Approval is as safe as the key file. Whoever can read it can sign
  approvals, and `decided_by` is the OS user that ran the command, not an
  authenticated person. A run can only be resumed in the folder it was
  started in, on the machine that holds its key and head. Deleting a run folder or a head is not prevented. A crash
  can leave the head one record behind, so the record written just before a
  crash can be removed unnoticed; that record was never acted on, so removing
  it can only make a write wait again.
- The strict checkpoint loader stops a checkpoint from running code. Someone
  who can write to the run folder can still edit plain values in a
  checkpoint, the trace or the outbox.
- Caps (steps, cost, fallbacks) count the work of one process and are not stored with the run. A
  resumed run starts with a fresh allowance, and a cap given on the first start has to be given
  again on `--resume`.
- The scripted planner keeps at most 300 characters of a question's content words, the first
  ones, and at most 200 alternative wordings. The search for a long email therefore leaves out
  its last words; a real model given the same limit in the schema has to pick the words itself.
- Answers are extractive: whole handbook sentences, nothing else. That makes the citation
  check exact, and it rules out summaries and answers that combine facts in new words.
- The outbox is a local file. The idempotency check and the append are not one
  atomic operation, which is safe only because a run folder has one writer.
  The folder lock enforces that on a local disk, not on a network share.
- Outbox and decision rows are fsynced. The trace is written line by line
  without fsync: it survives a crash of the process, not a power cut.
- The free-space check covers the index only. A disk that fills up later
  stops the batch with exit 6, and `--resume` continues it once there is space.
- The simulated cost is a character count turned into dollars at a made-up
  price. It exercises the cap, it does not predict a bill.

## License

MIT. See [LICENSE](LICENSE).
