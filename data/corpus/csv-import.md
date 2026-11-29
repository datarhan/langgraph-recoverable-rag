# Importing customers from a file

Bring an existing customer list into Fennick.

## File formats and limits

You can import customers from CSV or XLSX files. A file can hold up to 5,000 rows and must be smaller than 10 MB. Larger lists have to be split into several files.

## Column mapping

After the upload, match each column in your file to a Fennick field. Only the customer name is required. Fennick remembers the mapping for your next import.

## Errors and duplicates

Rows with errors are skipped and listed in a downloadable error report. A row counts as a duplicate when its email address matches an existing customer; duplicates are skipped, not overwritten.
