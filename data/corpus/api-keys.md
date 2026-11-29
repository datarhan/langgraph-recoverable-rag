# API keys

API keys let your own software talk to Fennick.

## Creating a key

Admins create keys under Settings > Developers. The full key is shown only once, when it is created, so copy it right away. A workspace can have up to 10 active API keys.

## Scopes

Each key is either read-only or read-write. Give a key the smallest scope that does the job.

## Rotating and revoking

To rotate a key, create a new one, switch your software over, then revoke the old one. A revoked key stops working within one minute. Keys that have not been used for 90 days are flagged in the list but are not revoked automatically.
