# Prompt templates

Files are named `<name>_<version>.txt`. The version (and a SHA-256 prefix of the template)
is stored with every prediction. To change a prompt, add a new `_v2.txt` file and set
`prompt_version` in the config rather than editing a template in place: cached responses
are keyed on the full prompt text, so an edited template is re-queried, never mixed.

| file | used for |
| --- | --- |
| `closed_book_v1.txt` | condition `closed_book` |
| `context_v1.txt` | `full_context`, `retrieved`, `oracle`, `full_context_rowwise` |
| `mcq_v1.txt` | positional-bias multiple choice |
