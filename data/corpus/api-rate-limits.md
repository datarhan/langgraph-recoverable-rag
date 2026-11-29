# API rate limits

Limits keep the API fast for everyone.

## The limit

Each API key may make 120 requests per minute. Short bursts of up to 20 extra requests are allowed, then the limit applies again.

## When you go over

A request over the limit gets HTTP status 429. The response has a Retry-After header that says how many seconds to wait. Requests that get a 429 are not processed, so it is safe to send them again.

## Bulk endpoints

To create many invoices, use the bulk endpoint, which accepts up to 100 invoices in one request and counts as a single request against the limit.
