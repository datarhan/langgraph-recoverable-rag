# Walkthrough recording script (about 2 minutes)

For the repository owner. Record a terminal at a readable font size from a
clean clone with the virtual environment active. When the video is uploaded,
replace `VIDEO_URL` in the "Walkthrough video" line of `README.md` with the link.

Say at the start, in your own words: the model here is a scripted stand-in and
the data is synthetic; the point is the recovery and the guards.

| Time | Type this | Say this |
| --- | --- | --- |
| 0:00 | `python -m ragdemo graph` | Five LangGraph nodes: planner, retriever, answerer, verifier, and an outbox node that writes. Everything runs offline. The model is scripted. |
| 0:12 | `python -m ragdemo ask --id q05` | One question. The answer quotes the handbook and cites `refunds`, which is the file `data/corpus/refunds.md`. |
| 0:25 | `python -m ragdemo eval --out /tmp/eval.json --gate; echo "exit $?"` | Thirty questions, hit@5 and citation correctness above the gate. Exit 0. These questions are easy on purpose; the README says where it fails. |
| 0:40 | `python -m ragdemo eval --out /tmp/bad.json --gate --degrade retrieval; echo "exit $?"` | Now I break retrieval. hit@5 drops to 0.27 and the gate exits 1. In CI this blocks the merge. |
| 0:55 | `python -m ragdemo run --dir /tmp/demo --crash-after-write 5; echo "exit $?"` | A batch of thirty. I kill the process right after the fifth write reaches disk. Exit 70, no cleanup. |
| 1:05 | `wc -l /tmp/demo/outbox.jsonl; tail -n 1 /tmp/demo/trace.jsonl` | Five rows written. The last trace line is the crash. The fifth step was never marked done. |
| 1:15 | `python -m ragdemo run --dir /tmp/demo --resume; echo "exit $?"` | Resume from the SQLite checkpoints. Exit 0. |
| 1:25 | `wc -l /tmp/demo/outbox.jsonl; grep -c write_skipped /tmp/demo/trace.jsonl` | Thirty rows, not thirty-one. The fifth write was replayed and skipped by its idempotency key: one `write_skipped`. |
| 1:38 | `python -m ragdemo ask --dir /tmp/inj --provider gullible --id inj01` | One handbook page has an instruction planted in it. This provider obeys it and asks for a write. Look at `blocked_tool_calls` and `writes`: blocked, nothing written, question still answered. |
| 1:52 | `python -m ragdemo faults --out /tmp/faults.jsonl; grep -cE '"(retry\|fallback\|repair)"' /tmp/faults.jsonl` | Last: timeouts, an outage and broken JSON injected into the same batch. Retries, repairs and fallbacks in the trace, and all thirty complete. |
| 2:00 | (stop) | What this does not prove is in CASE_STUDY.md. |

Before recording, run each command once to check the output still matches
what you plan to say. Use fresh folder names if `/tmp/demo` or `/tmp/inj`
already exist (`run` refuses a folder that holds a run).
