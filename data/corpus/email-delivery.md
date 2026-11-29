# Email delivery

How invoice emails are sent and how to keep them out of spam.

## Sender address

By default invoice emails come from invoices@mail.fennick.example with your workspace name as the display name. Replies go to the workspace owner unless you set another reply-to address.

## Sending from your own domain

On the Team and Business plans you can send from your own domain. Add the two DKIM records shown under Settings > Email to your DNS. Fennick checks them every 10 minutes until they are found.

## Bounces

If an invoice email bounces, the invoice is marked "not delivered" and the owner gets a notice. Fix the address and send again; the invoice number does not change.
