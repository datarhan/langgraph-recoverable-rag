# Security overview

A short summary of how Fennick protects your data.

## Encryption

Data is encrypted in transit with TLS 1.2 or newer and encrypted at rest with AES-256. API keys and webhook secrets are stored hashed.

## Backups

Backups are taken every 6 hours and kept for 35 days. Backups are stored in a second region, and a restore is tested every month.

## Access by Fennick staff

Staff cannot open a workspace unless the Owner grants support access. Support access lasts 72 hours and then switches itself off. Every staff action in a workspace is written to the audit log.
