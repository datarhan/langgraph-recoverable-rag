# Webhooks

Webhooks notify your server when something happens in Fennick.

## Events

You can subscribe to events such as invoice.sent, invoice.paid, invoice.overdue and customer.created. A workspace can register up to 20 webhook endpoints.

## Delivery and retries

Your endpoint must answer with a 2xx status within 10 seconds. A failed webhook delivery is retried up to 8 times over 24 hours, with growing gaps. After that the event is marked failed and can be resent by hand for 30 days.

## Verifying a webhook

Each delivery is signed with HMAC-SHA256, and the signature is in the Fennick-Signature header. Every event also has a unique id; use it to ignore an event you have already handled.
