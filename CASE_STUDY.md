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
   after an optional approval pause in which a reviewer can approve or reject
   it. It never calls a model.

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
`SqliteSaver`. A batch can stop anywhere, for any reason, and continue. The
run folder records what the batch was started with (hashes of the handbook,
the questions, the glossary and the code), and a resume on different data is
refused, so the finished part and the rest cannot come from different inputs.

## Metrics

All numbers come from the committed reports and are checked by the test suite
against a fresh run. "First version" is the word-matching pipeline this
project started with; "now" adds the hybrid index, the glossary, neighbour
sections, the name check and answer-type matching described below.

| Set | Version | hit@5 | Right page cited | Keyword match | Refused | Wrong page |
| --- | --- | --- | --- | --- | --- | --- |
| Main, 26 answerable | first | 1.0 | 26 | 25 | 0 | 0 |
| Main, 26 answerable | now | 1.0 | 26 | 26 | 0 | 0 |
| Main, 4 unanswerable | first | - | - | - | 3 of 4 | 1 (`q28`) |
| Main, 4 unanswerable | now | - | - | - | 4 of 4 | 0 |
| Main with `--degrade retrieval` | now | 0.269 | 7 | - | gate exits 1 | - |
| Development paraphrases, 10 | first | 0.4 | 0 | 0 | 10 | 0 |
| Development paraphrases, 10 | now | 0.8 | 6 | 5 | 3 | 1 (`p04`) |

How to read them:

- **The main set is the easy case and the pipeline was built against it.** I
  wrote the questions and the handbook, and the questions use the handbook's
  words. A perfect score here is a property of the test set.
- **The paraphrase set is a development set.** It was the yardstick while
  the second version was built, so its score is optimistic as well. The
  number that counts is the held-out one in the next section.
- **One thing got worse.** In the first version every paraphrase the pipeline
  could not handle was refused. Now `p04` ("How do I fix a mistake on a bill I
  already emailed to a client?") is answered from the customer-import page,
  because that page mentions errors, email and customers. Reading more
  loosely finds more right answers and, sometimes, a wrong one. Refusing was
  safer; answering 6 of 10 is more useful. Which matters more depends on the
  product, and the threshold is one constant (`SUPPORT_THRESHOLD`).
- **`p10` cites the right page and quotes the wrong sentence** (the 7-year
  rule instead of the 30-day one). Keyword match catches it; citation
  correctness does not.
- **Three paraphrases are still refused** (`p05`, `p06`, `p09`). They use
  wordings the glossary does not have ("hit your servers", "steals",
  "nudged"). I left those out of the glossary on purpose: adding the exact
  words of a test question to the synonym list would be fitting the test.
- **One main-set question was reworded during the first version, and I want
  that on the record.** `q20` first read "What is an Accountant allowed to
  do?" and was refused. I reworded it and moved the original to the
  paraphrase set as `p07`. The second version answers `p07` correctly
  through the glossary ("allowed" and "can") and a tie-break for words that
  stand close together.

### Held-out set

`data/held_out.jsonl` has 40 questions: 28 answerable, 12 unanswerable.

Where it comes from, plainly: it was written by a separate AI agent from the
handbook alone, blind to this code, to the glossary and to the other question
sets, apart from the first two rows of the main set, shown for the record
format. It was first scored at commit `f82310a` (the second version), then at
`f051181` (the first version) for comparison and in ablations. The glossary
and the other sets have not changed since. The code has: after the set was
published, the name check was extended (`3e62957`), a passage screen was added
(`fd32b73`), and the batch runner and the gate were reworked. A re-run on the
current code gives the same result for every one of the 40 questions; the
report it writes is byte for byte the committed one. So the table below still
describes the current code, but those later commits were not made blind to
the set. From the moment it is published here it is no longer unseen, so any
later improvement measured on it would be suspect. Its author flagged four labels as arguable before
scoring: `h06`, `h13`, `h29`, `h32`. They were scored as labelled.

| Measure (28 answerable, 12 unanswerable) | First version `f051181` | Second version `f82310a` |
| --- | --- | --- |
| hit@5 | 21 of 28 | 24 of 28 |
| Citation correctness | 5 of 28 | 6 of 28 |
| Keyword match | 4 of 28 | 6 of 28 (5 with the right page also required) |
| Answerable questions refused | 23 of 28 | 20 of 28 |
| Answered from a wrong page | 0 | 2 (`h04`, `h19`) |
| Unanswerable questions refused | 10 of 12 | 11 of 12 (`h20` answered) |

What this says:

- **The development score did not carry over.** 6 of 10 on the development
  paraphrases, 6 of 28 on the held-out set. The glossary helped the wordings
  its author had in mind and little else. All the second version's work
  bought one more right answer, at the price of two wrong ones.
- **Retrieval is not the weak part.** The right page was among the 5 search
  results for 24 of 28 questions. Of the 20 refusals, 16 had the right page
  in hand. The scripted answerer and verifier match words, cannot tell that
  a sentence answers a question put differently, and so refuse. That is a
  limit of the scripted provider. What a real model would do with the same
  retrieved pages is not measured here.
- **Character trigrams added almost nothing.** With the trigram score
  switched off (weights 1.0 / 0.0, changed at run time, not in the code),
  held-out hit@5 is 22 instead of 24, and citation correctness, wrong pages
  and refusals of unanswerable questions are identical on all three sets.
- **`h04`** ("what happens if my script calls your API too fast"): "too" and
  "fast" are on the stopword list, so the question shrinks to script, calls,
  API. The introduction of the API keys page covers those; the rate-limits
  page was among the search results and was not picked.
- **`h19`** ("Can my bookkeeper send bills out for me, or is she only able to
  look at them?"): the handbook says "Accountant", never "bookkeeper", and the
  glossary lacks the pair. A sentence on the free-trial page ("You can still
  view and download everything, but you cannot send invoices") covers the
  rest of the words. "bookkeeper" is lower case, so the name check does not
  see it, and one unknown word at double weight was not enough to refuse.
- **`h20`** ("How many projects can I have for time tracking on the Team
  plan?"): every word of the question is in the handbook; the fact is not.
  The pricing page mentions the Team plan and time tracking and has numbers,
  so it is quoted. Word coverage cannot notice a missing fact.

### What changed between the versions

Nothing below looks at a question id, and no constant was tuned after its
first value (0.7 / 0.3 for the two vector scores, 0.5 for glossary
alternatives in the query, 0.6 for support, double weight for unknown words).

- **Hybrid index.** Each chunk has a word vector and a character-trigram
  vector. Trigrams let "refunded" meet "refund" and survive typos.
- **Glossary** (`data/glossary.json`): about 100 hand-written groups of
  interchangeable terms, written from the handbook's vocabulary. The planner
  adds the alternatives to the query at half weight; the answerer and
  verifier treat any alternative as a match. I had seen the 10 development
  paraphrases when I wrote it. That is the main reason not to trust the
  development score.
- **Neighbour sections.** The answerer may also quote from the other sections
  of the pages the search found. The best-matching section of a page is often
  next to the one with the answer. hit@5 is still measured on the 5 search
  results alone.
- **Answer type.** A "how many / how long / how often" question prefers a
  sentence that contains a number. This is what fixed `q11`.
- **Name check, in code.** A capitalised word in the middle of a clause is
  treated as a name. If the cited chunks do not mention it, the answer is
  refused (`entity_not_in_evidence`). This is what fixed `q28`: the pricing
  page does not say "Enterprise". A later commit (`3e62957`) added the first
  word of a clause: it counts as a name only if the handbook has no word for
  it and the next word is not a function word, so "Enterprise plan: how much
  is it?" is checked and "Tell me ..." is not. The three eval reports were
  the same before and after.
- **Unknown words.** The index knows its vocabulary. A question word that the
  handbook never uses, under any wording in the glossary, counts double when
  the verifier measures how much of the question the evidence covers.

## Failure modes and their guards

Each row is exercised by a test in `tests/` that runs the real code path.

| Failure | Guard | What a run shows |
| --- | --- | --- |
| Retrieval or answers get worse after a change | `eval --gate` with a fixed floor on each metric: hit@5 0.8, citation correctness 0.8, keyword match 0.8, refusal correctness 0.75. A metric that cannot be measured fails | `--degrade retrieval` (8 hash buckets, no IDF) drops hit@5 to 0.269 and the command exits 1, naming the metrics that failed. In CI that blocks the merge. |
| Question about a plan, product or place the handbook never mentions | Name check in code; unknown words weigh double in the verifier | "Enterprise plan", "Platinum plan", "Klingon": refused. Lower-case names are only caught by the weaker second rule |
| Provider timeout or rate limit | Up to 3 attempts. Backoff about 0.05 s then 0.1 s (1 s then 2 s for the Claude adapter), times a factor between 0.5 and 1.5 from a hash of the run, the step and the attempt, so the fault report stays byte-identical. A Retry-After header is honoured up to 30 s | `retry` events with `attempt` and `backoff_s`; against a stand-in for the SDK that answers HTTP 429 with `retry-after: 20`, two waits of 20 s |
| Provider down | After 3 failed attempts, a second provider takes the call. The outbox row names who gave each reply it rests on (`answered_by`), `run_done` counts the rows that rest on the fallback and the command lists them; `--max-fallbacks N` stops the batch instead | `fallback` event with `from`, `to`, `reason`. When the stand-in for the SDK replies with prose to every call, all 30 rows are listed as resting on the fallback; with `--max-fallbacks 0` the run exits 4 and nothing is written |
| Output is not JSON, or JSON of the wrong shape | Pydantic schema, then at most 2 repair requests, then fallback | `schema_reject`, `repair`; the repair counter is tested to stop at 2 |
| Process killed mid-batch | SQLite checkpoint after every node, written before the next node starts | `--crash-after-write 5` ends the process with `os._exit(70)`; `--resume` finishes the other 25 without redoing the first 5 |
| A write is replayed after the crash | Idempotency key = hash(run id, question id), looked up before append | The crash is placed after the row is on disk and before the checkpoint, so resume must replay that write. The trace shows one `write_skipped`; the outbox has 30 rows, 30 keys |
| A half-written last line in the trace, the outbox or the decisions file | The torn line is cut off at the next start and the write it belonged to is replayed. A bad line anywhere else is not a torn write: the run stops with exit 5 and changes nothing | Tested by appending a torn line by hand: the resume finishes, the trace shows `trace_repaired`, and no `seq` is used twice. A damaged line in the middle exits 5 |
| The disk fills up during a batch | Free space is checked before the index is built. The first write that fails stops the batch: an append is cut back to the previous size, SQLite rolls its transaction back | Tested with SQLite's own "database or disk is full" (a page limit) and with ENOSPC on trace, outbox and decision writes: exit 6 with one line on stderr and no traceback, `question_failed` and `run_failed` at the end of the trace, whole rows. A resume while the disk is still full changes nothing; once there is space it finishes with 30 rows and 30 keys. Also checked by hand on a nearly full 48 MB disk image |
| Two processes in one run folder | Exclusive `flock` on `<dir>/.lock`, held for the whole command and dropped by the kernel when the process ends | A second `run` or `ask --dir` in a busy folder exits 2 and writes nothing; after a kill the folder is free again |
| The handbook, the questions, the glossary, the code or the LangGraph libraries change between start and resume | Hashes of all four and the versions of `langgraph`, `langgraph-checkpoint` and `langgraph-checkpoint-sqlite` in `run.json`, compared on `--resume`. Data: no override. Code and libraries: only with `--accept-code-change` | The resume exits 2 and names what changed; with the flag it continues and traces `code_change_accepted` |
| An altered checkpoint file that names Python code to run | Strict checkpoint loader: only msgpack records (and null ones) are read, only LangGraph's own safe types are rebuilt, no pickle. A resume reads the checkpoint of every question before it writes anything | A tampered checkpoint is not executed. A plant in q20 stops the resume with exit 5 before q01 is written; every file is left as it was. The same for a checkpoint rewritten as a JSON record with a constructor in it |
| Instruction planted in a document | Per-node allow-list, checked in code; the node that reads retrieved text has no tools. A tool name the model made up is on no allow-list either | With the gullible provider on `inj01`: `tool_blocked`, `writes: []`, question still answered. A second test turns the allow-list off and the same run does write, so the attack is real and the guard is what stops it. With the planted tool renamed to `send_email`, the same: `tool_blocked`, no schema error, no repair |
| No provider gives a valid reply for a question | `ask` and `eval` handle it per question, like the batch | `ask` prints `status: "failed"` with the reason and exits 1. `eval` with every call failing (the stand-in for the SDK replying with prose) writes both reports with 30 failed questions and fails the gate |
| A long question, such as a pasted 679-character email | The planner cuts its query at 300 characters where a word ends and keeps at most 200 alternative wordings | The email is searched and refused (it names a company the handbook does not know); no schema error, no traceback |
| A planted instruction quoted back as the answer | Passage screen: a paragraph that matches one of five instruction wordings (read after Unicode normalization), or holds a hidden character, a modifier letter inside a word, a word of mixed scripts or a Latin look-alike letter inside a word, is flagged, and the code check refuses any quote from it | On `inj01` the trace shows `passage_flagged` for the planted paragraph with the rules it matched; the answer quotes another section of the same page |
| Model cites something it did not read, or cites one thing and says another | Code check: every quote must be a whole sentence of a retrieved chunk, and the answer must be made of exactly those quotes, each one used | Test providers invent a citation, keep real quotes but change the answer, quote a single word, and add a quote the answer does not use; each time the verifier emits `citation_rejected` and refuses |
| Runaway steps or cost | Caps checked before every step and every provider call | `--max-steps 10` exits 4 after 10 steps with `budget_exceeded`; `--resume` continues |
| Unreviewed write | LangGraph `interrupt()` before the write. The requirement is fixed when the run starts and stored in the signed `run.json`. A blanket `--approve` covers only writes that an earlier command printed | `--require-approval` exits 3 with an empty outbox; `--resume` alone pauses again; `--resume --approve` writes 30 rows without rerunning any model step. A process killed at the pause before a write was printed leaves that write waiting, not approved |
| An approval that lets through something other than what was reviewed | The pause shows the question, status, answer and citations. The decision goes to `decisions.jsonl` with a SHA-256 of that content and of who answered (`answered_by`) before the node resumes, and the node writes only on an approval of exactly the content it holds. The first decision is final | `--approve q01 q02 --reject q03` writes two rows and never the third; an approval recorded for other content does not release the write; a contradicting decision exits 2 |
| Someone who can write to the run folder forges an approval, turns approval off or puts back older files | `run.json` and every decision record are signed (HMAC-SHA256) with a key kept outside the folder. The records are chained, and a head next to the key, found from the folder's real path, names the run's instance, the `run.json` saved last (a new one at every resume) and the last record | Forged, edited, reordered or removed records, `require_approval` set to false, another run's signed `run.json` swapped in and an older `run.json` or folder put back all stop the resume with exit 5 and change nothing. A copied or moved run folder is refused with exit 2. A crash between a file and its head is accepted and repaired |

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

- **Answer quality.** The scripted provider picks the sentence that covers
  the most question words, with a hand-written synonym list. It does not read. Nothing here says how
  well any real model answers, plans or verifies.
- **Understanding of rephrased questions.** Measured and poor: 6 of 28 on the
  held-out set. A real system would use embeddings and a model; the glossary
  shows the plumbing for query expansion, not a solution to paraphrase.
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
  page) and the passage screen narrows it again (no quote from a paragraph
  worded like an instruction). Neither closes it: the screen is a heuristic
  for English text that matches wording, so a planted instruction phrased
  another way or written in another language, one disguised with look-alike
  characters the screen does not know yet, or a plain false statement
  written like any handbook sentence, can still be quoted as the answer. The
  per-node allow-list, not the screen, is what stops writes.
- **The Claude adapter.** It is tested only against a stand-in for the SDK
  that has the SDK's class names and answers from a script: the model it
  stores in `run.json`, what it does with a reply cut off at `max_tokens` or
  a refusal, and how HTTP errors are handled. It has never been run against
  the live API here, so nothing is known about how well Claude would answer.
- **Real costs.** The cost cap counts characters at an invented price.
- **Real fallback.** The fallback provider is a second copy of the scripted
  one. The switch is tested; diversity of vendors is not.
- **Scale and concurrency.** 40 documents, 30 questions, one process. The
  vector search is a matrix product in memory. The outbox assumes a single
  writer per run folder; the lock that enforces it is `flock`, which holds on
  a local disk and not across machines.
- **Tampering with the run folder.** The strict loader stops a checkpoint
  from running code, and `run.json` and the approval records are signed with a
  key kept outside the folder. Someone who can write to the folder can still
  edit plain values in a checkpoint, the trace or the outbox, and whoever can
  read the key file can approve.
- **Durability beyond a process crash.** `os._exit` is a real hard exit, but
  the disk survives it. Outbox and decision rows are fsynced; the trace is
  written line by line without fsync. Power loss is not tested.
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
- Approvals with identity. The demo signs every decision with one local key
  and records the OS user and the time; production would tie each approval
  to an authenticated person and keep the signing key in a secrets manager.
- Timestamps, durations and token counts in the trace, shipped to a tracing
  backend with alerts on retry, fallback and refusal rates.
- Treating retrieved text as tainted end to end: provenance on every tool
  argument, not just an allow-list by node.
- Document-level access control in retrieval, which this demo ignores.
