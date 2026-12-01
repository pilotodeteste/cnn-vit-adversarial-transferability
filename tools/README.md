# Tools

## Anonymized copy for double-blind review

`python tools/export_anonymous.py <folder>` writes a copy of the code, notebooks, data mirror, audit and design log
without git history and with every author and institution identifier replaced; it stops if any identifier is left.
The course reports, the proposal and the literature search are not exported. Push the folder as a new single-commit
repository and share it through an anonymizing proxy (e.g., anonymous.4open.science).
