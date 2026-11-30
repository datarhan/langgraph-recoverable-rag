# Eval report

Set: `data/eval_set.jsonl`. Provider: `scripted`. Top k: 5. Degrade: none.

The provider is scripted and the data synthetic unless the line above says otherwise.

| Metric | Value | Counted over |
| --- | --- | --- |
| Questions | 30 | 26 answerable, 4 unanswerable |
| hit@5 | 1.0 | answerable questions |
| Citation correctness | 1.0 | answerable questions |
| Keyword match | 1.0 | answerable questions |
| Refusal correctness | 1.0 | unanswerable questions |
| False refusals | 0 | answerable questions |

Gate (hit@5 >= 0.8, citation correctness >= 0.8, keyword match >= 0.8, refusal correctness >= 0.75): **passed**

## Per question

| Id | Answerable | Status | hit@5 | Citation | Keywords | Refusal | Cited |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q01 | yes | answered | yes | yes | yes | - | free-trial |
| q02 | yes | answered | yes | yes | yes | - | plans-and-pricing |
| q03 | yes | answered | yes | yes | yes | - | free-trial |
| q04 | yes | answered | yes | yes | yes | - | billing-cycle |
| q05 | yes | answered | yes | yes | yes | - | refunds |
| q06 | yes | answered | yes | yes | yes | - | payment-methods |
| q07 | yes | answered | yes | yes | yes | - | failed-payments |
| q08 | yes | answered | yes | yes | yes | - | creating-invoices |
| q09 | yes | answered | yes | yes | yes | - | invoice-templates |
| q10 | yes | answered | yes | yes | yes | - | recurring-invoices |
| q11 | yes | answered | yes | yes | yes | - | payment-reminders |
| q12 | yes | answered | yes | yes | yes | - | late-fees |
| q13 | yes | answered | yes | yes | yes | - | taxes-and-vat |
| q14 | yes | answered | yes | yes | yes | - | multi-currency |
| q15 | yes | answered | yes | yes | yes | - | credit-notes |
| q16 | yes | answered | yes | yes | yes | - | estimates |
| q17 | yes | answered | yes | yes | yes | - | customers-and-contacts |
| q18 | yes | answered | yes | yes | yes | - | csv-import |
| q19 | yes | answered | yes | yes | yes | - | data-export |
| q20 | yes | answered | yes | yes | yes | - | user-roles |
| q21 | yes | answered | yes | yes | yes | - | inviting-teammates |
| q22 | yes | answered | yes | yes | yes | - | two-factor-authentication |
| q23 | yes | answered | yes | yes | yes | - | single-sign-on |
| q24 | yes | answered | yes | yes | yes | - | api-rate-limits |
| q25 | yes | answered | yes | yes | yes | - | webhooks |
| q26 | yes | answered | yes | yes | yes | - | security-overview |
| q27 | no | refused | - | - | - | yes | - |
| q28 | no | refused | - | - | - | yes | - |
| q29 | no | refused | - | - | - | yes | - |
| q30 | no | refused | - | - | - | yes | - |
