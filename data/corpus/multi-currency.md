# Multi-currency invoicing

Bill customers in their own currency.

## Supported currencies

Fennick supports 32 currencies. Each customer has a default currency, and you can override it on a single invoice.

## Exchange rates

Exchange rates are refreshed once a day at 06:00 UTC. The rate is locked when the invoice is sent, so later rate changes do not alter an invoice that is already out.

## Reporting

Reports convert every invoice into the workspace base currency using the rate locked on that invoice. The base currency is set when the workspace is created and can only be changed by support.
