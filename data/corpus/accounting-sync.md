# Accounting sync

Keep your bookkeeping software in step with Fennick.

## What is synced

Invoices, payments, credit notes and customers are sent to the connected ledger. The sync is one-way, from Fennick to the ledger. Changes made in the ledger are not copied back.

## Timing

The accounting sync runs every 15 minutes. You can also press Sync now on any invoice.

## Sync errors

If the ledger rejects a record, for example because an account code is missing, the record is listed under Integrations > Sync errors with the reason. Fix the cause and press Retry. Nothing is sent twice: each record carries a reference that the ledger uses to spot repeats.
