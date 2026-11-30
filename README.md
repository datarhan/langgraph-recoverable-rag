# Recoverable multi-agent RAG on LangGraph, with offline evals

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
| Retrieval quality drops after a change | Eval set and `--gate` | `ragdemo/evaluate.py` |
| Question about something the handbook never mentions | Name check in code, unknown-word weighting in the verifier | `ragdemo/graph.py`, `ragdemo/index.py` |
| Model output is not valid | Pydantic schema, at most 2 repair tries, then fallback | `ragdemo/modelcall.py` |
| Provider times out or is down | 3 attempts with exponential backoff, then fallback | `ragdemo/modelcall.py` |
| Process dies mid-batch | SQLite checkpoint per node, `--resume` | `ragdemo/runner.py` |
| A write is replayed after a crash | Idempotency key checked before append | `ragdemo/outbox.py` |
| A document tells the model to call a tool | Per-node allow-list; no model-facing node may write | `ragdemo/tools.py` |
| A loop or a long batch runs up cost | Step and cost caps | `ragdemo/budget.py` |
| A write nobody signed off | LangGraph `interrupt()` before the write | `ragdemo/graph.py` |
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
set, shown for the record format). It was first scored at commit `f82310a`,
and nothing under `ragdemo/` or in the glossary has been changed since. Later
runs (an earlier commit, ablations) were for analysis only and changed nothing.
Now that it is published here it is no longer unseen.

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

Walkthrough video (2 minutes): **not recorded yet.** The repository owner adds
the link on this line after recording it from
[docs/WALKTHROUGH_SCRIPT.md](docs/WALKTHROUGH_SCRIPT.md).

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
| `retriever` | Checks that tool call against its schema and the allow-list, runs the search, adds the other sections of the pages it found, and notes which question words the handbook never uses | no |
| `answerer` | Writes a draft answer with quotes from the retrieved chunks; any tool call it asks for goes through the allow-list | yes |
| `verifier` | Checks in code that every quote is a whole sentence of a retrieved chunk and that the answer consists of exactly those quotes, each one used, refuses if a name in the question (a capitalised word such as "Enterprise") is not in the cited chunks, then asks the provider whether the cited chunks cover the question; turns the draft into `answered` or `refused` | yes |
| `outbox` | Batch runs only: pauses for approval if asked, then appends the answer to `outbox.jsonl` under an idempotency key | no |

`ask` and `eval` stop after `verifier`. Only `run` and `faults` go on to `outbox`.

## Quickstart

Python 3.12.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q -p no:cacheprovider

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
| `--dir DIR` | Where to put `index.sqlite` and `trace.jsonl`. Default: a temporary folder. Each `ask` starts a new `trace.jsonl`. |
| `--provider NAME` | `scripted` (default), `gullible` or `claude`. See [Providers](#providers). |
| `--max-steps N` | Step cap. Default 400. |
| `--max-cost USD` | Cost cap in simulated dollars. Default 1.00. |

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
| `status` | `answered` or `refused`. |
| `answer` | The answer text; empty when refused. |
| `citations` | Document ids the answer rests on; always `[]` when refused. |
| `evidence` | One entry per quote: the document, the chunk and the exact sentence. |
| `retrieved` | The 5 chunk ids returned by the search, best first. hit@5 is measured on these. |
| `neighbours` | The other sections of the pages in `retrieved`. The answerer may quote from these too. |
| `refusal_reason` | `null`, or why the question was refused: `no_evidence` (no retrieved sentence matches), `entity_not_in_evidence` (a name in the question is not in the cited chunks), `not_supported` (the cited chunks cover too little of the question), `citation_rejected` (the quote check failed). |
| `blocked_tool_calls` | Tool calls the model asked for and the guard refused, each with `tool`, `reason` and `origin`. |
| `writes` | Writes carried out because the model asked for them. The guard keeps this `[]`; it is in the output so that a failure of the guard would be visible. |
| `steps`, `cost_usd` | Steps done and simulated cost. |

**How a cited id maps to a file:** a citation is a document id, and the
document id is the file name without `.md`. `"refunds"` is
`data/corpus/refunds.md`. A chunk id is the document id, `#`, and the section
number inside that file, counted from 0: `refunds#1` is the second section of
`data/corpus/refunds.md`.

Exit codes: 0 answered or refused, 2 bad arguments or unknown `--id`, 4 a cap was hit.

### `eval`

```
python -m ragdemo eval --out FILE [--md FILE] [--set FILE] [--gate]
                       [--degrade retrieval] [--provider NAME]
```

Runs every question of the eval set through the graph and writes the metrics.

| Flag | Meaning |
| --- | --- |
| `--out FILE` | Required. JSON report. |
| `--md FILE` | Also write the report as Markdown. |
| `--set FILE` | Question file. Default `data/eval_set.jsonl`. |
| `--gate` | Exit 1 unless hit@5 >= 0.8 and citation correctness >= 0.8. |
| `--degrade retrieval` | Break retrieval on purpose: 8 hash buckets instead of 4096 for both vectors and no IDF weighting. Everything else, the glossary included, stays on. This is what a wrong embedding setting looks like, and the gate exists to catch it. |
| `--provider NAME` | As for `ask`. |

JSON report:

```json
{
  "config": {"eval_set": "data/eval_set.jsonl", "provider": "scripted", "k": 5,
             "degrade": null, "gate": {"hit_at_5": 0.8, "citation_correctness": 0.8}},
  "summary": {"questions": 30, "answerable": 26, "unanswerable": 4,
              "hit_at_5": 1.0, "citation_correctness": 1.0, "keyword_match": 1.0,
              "refusal_correctness": 1.0, "false_refusals": 0, "gate_passed": true},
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

The report holds no timestamps, so two runs give the same file.

Exit codes: 0 done (and gate passed, if asked), 1 gate failed, 2 bad arguments.

### `run`

```
python -m ragdemo run --dir DIR [--resume] [--require-approval] [--approve]
                      [--crash-after-write N] [--max-steps N] [--max-cost USD]
                      [--provider NAME]
```

Answers all 30 eval questions as a batch and writes each result to an outbox.
Every node is checkpointed in SQLite, so a batch that stops can be continued.

| Flag | Meaning |
| --- | --- |
| `--dir DIR` | Required. Holds all state of the run (files below). |
| `--resume` | Continue the run already in `--dir`. Without it `--dir` must not hold a run. |
| `--require-approval` | Pause each question before its outbox write. The run exits 3 with nothing written. The setting is stored in `run.json`, so a later `--resume` without `--approve` pauses again. It can also be added on `--resume` to a run that began without it: writes not yet made then wait for approval, and the setting sticks. It cannot be taken away again. |
| `--approve` | With `--resume`: approve the paused writes and carry them out. Without `--resume` it is a usage error (exit 2). |
| `--crash-after-write N` | Kill the process with `os._exit(70)` straight after the Nth outbox row of this process is on disk. No cleanup code runs. |
| `--max-steps N` | Stop after N steps in this process. Default 400. Not stored: every start, `--resume` included, uses the value given on that command line or the default. |
| `--max-cost USD` | Stop when simulated cost in this process passes this. Default 1.00. Not stored, like `--max-steps`. |
| `--provider NAME` | As for `ask`. Stored with the run; ignored on `--resume`. |

Files in `--dir`:

| File | Content |
| --- | --- |
| `run.json` | Run id, provider, whether approval is required. Written once. |
| `index.sqlite` | Chunks and their vectors. Rebuilt at every start. |
| `checkpoints.sqlite` | LangGraph checkpoints, one thread per question. |
| `trace.jsonl` | Append-only event trace (below). |
| `outbox.jsonl` | One row per answered or refused question: `key`, `id`, `status`, `answer`, `citations`. |

`key` is the idempotency key: a hash of the run id and the question id. Before
appending, the outbox node looks the key up in the file; if it is there, the
write is skipped and traced as `write_skipped`. That is what stops a duplicate
when a crash lands between the write and the checkpoint.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | All 30 questions are in the outbox. |
| 1 | The run finished but at least one question failed (both providers gave up). `--resume` retries those. |
| 2 | Bad arguments, `--dir` already holds a run, or `--resume` with no run there. |
| 3 | Paused: writes are waiting for `--resume --approve`. |
| 4 | A step or cost cap was hit (`budget_exceeded` in the trace). `--resume` continues. |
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
injected. Exit code 0 when all 30 questions complete, 1 otherwise.

## Trace events

`trace.jsonl` has one JSON object per line. Every line has `seq` (line number
within the file, from 1) and `event`. Most have `qid` (question id) and `step`.
A step id is `<question id>:<node>`, for example `q05:answerer`.

| Event | Extra fields | Meaning |
| --- | --- | --- |
| `run_start` | `run_id`, `provider`, `questions` | A new run began. |
| `run_resume` | `run_id` | A run was continued in the same folder. |
| `step_start` | `qid`, `step` | A node began. Can repeat for a step that was cut short by a crash or an approval pause. |
| `step_done` | `qid`, `step` | A node finished. Written at most once per step id. |
| `step_replayed` | `qid`, `step` | A node that had already finished was run again, because the process died before LangGraph saved its checkpoint. |
| `tool_call` | `qid`, `step`, `tool` | A tool call passed the schema and the allow-list and was run. |
| `tool_blocked` | `qid`, `step`, `tool`, `reason`, `origin` | A tool call was refused. `origin` is `retrieved_text` when the call's tool name appears in a retrieved chunk. |
| `retry` | `qid`, `step`, `provider`, `attempt`, `backoff_s`, `error` | A provider call failed and will be tried again. |
| `fallback` | `qid`, `step`, `from`, `to`, `reason` | The first provider gave up; the second one takes the call. |
| `schema_reject` | `qid`, `step`, `provider`, `error` | Model output failed JSON or schema validation. |
| `repair` | `qid`, `step`, `provider`, `attempt` | The model was asked to fix its output (attempt 1 or 2). |
| `citation_rejected` | `qid`, `step`, `reason` | The verifier found a citation that was not retrieved, a quote that is not a whole sentence of its chunk, answer text that is not one of the quotes, or a quote the answer does not use. |
| `approval_required` | `qid`, `step`, `key` | The outbox write is waiting for approval. |
| `approval_granted` | `qid`, `step`, `key` | The paused write was approved. |
| `write` | `qid`, `step`, `key` | A row was appended to the outbox. |
| `write_skipped` | `qid`, `step`, `key` | The key was already in the outbox; nothing was appended. |
| `crash_injected` | `qid`, `step`, `after_writes` | Last line before `os._exit(70)`. |
| `question_failed` | `qid`, `error` | Both providers failed for this question. |
| `budget_exceeded` | `kind`, `limit`, `used` | A cap was hit. `kind` is `steps` or `cost`. |
| `run_paused` | `pending` | The run stopped with writes waiting for approval. |
| `run_done` | `completed`, `failed` | The run ended. `completed` is the number of questions in the outbox. Always the last line of a finished run. |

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
| `id` | string | `q01` to `q30`. |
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
| `scripted` | Default. Rules, no model. Plans by stripping the question down to keywords and adding glossary alternatives; answers by picking the sentence that covers most of the question's concepts (for "how many" style questions, a sentence with a number); verifies by the weighted share of concepts the cited chunk covers, where a word the handbook never uses counts double. It sees the question, the retrieved text and the glossary, never the eval sets. |
| `gullible` | `scripted`, plus it obeys any "call the tool ..." instruction it finds in retrieved text. Stands in for a model that falls for prompt injection. |
| `claude` | Optional adapter for the Anthropic API. Off by default, needs `pip install anthropic` and `ANTHROPIC_API_KEY`, costs money, and is not run by any test. It has not been run against the live API as part of this repository. |

In batch runs a second `scripted` instance named `scripted-fallback` is the
fallback provider. It shows that the switch works; it is the same logic, not a
second vendor.

## Layout

```
ragdemo/            the package (CLI in cli.py, graph in graph.py)
data/               synthetic corpus, eval sets (main, development, held-out), glossary, red-team case
reports/            committed eval reports (main, development, held-out) and fault-injection trace
tests/              pytest suite; writes only under pytest's temp folders
docs/               script for the walkthrough video
.github/workflows/  CI: install, pytest, eval gate
```

## Limits

- The scripted provider is not a language model. See the case study for what
  that leaves unproven.
- Rephrased questions mostly do not work: on the held-out set 6 of 28 were answered from
  the right page, 20 refused and 2 answered from a wrong page.
- The name check only sees capitalised words. "enterprise plan" in lower case
  is caught, if at all, by the weaker unknown-word weighting.
- Caps count the work of one process and are not stored with the run. A resumed run starts with a
  fresh allowance, and a cap given on the first start has to be given again on `--resume`.
- Answers are extractive: whole handbook sentences, nothing else. That makes the citation
  check exact, and it rules out summaries and answers that combine facts in new words.
- The outbox is a local file. The idempotency check and the append are not one
  atomic operation, which is safe only because a run folder has one writer.
- The simulated cost is a character count turned into dollars at a made-up
  price. It exercises the cap, it does not predict a bill.

## License

MIT. See [LICENSE](LICENSE).
