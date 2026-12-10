# Third-party notices

This repository contains no third-party source code, dataset or model weights. It uses the components below, which
are obtained separately and keep their own licences. Licences are given as stated by each source when checked on
10 December 2026.

## Python packages

Installed from the Python Package Index (`pyproject.toml`, `requirements/research-lock-cu128.txt`). Each keeps its
own licence, which is recorded in its installed metadata. One of them deserves a note:

- **libinjection-python** (https://github.com/wzhvictor/libinjection-python): GNU General Public License v3 or
  later. It is needed only by the libinjection baseline. It is therefore an optional extra
  (`pip install "laftsm[baselines]"`) and is not installed with the package by default.

## Pretrained models

Downloaded into the local Hugging Face cache by `laftsm prepare --pretrained`, at the revisions recorded in
`src/laftsm/data/download.py`.

| Model | Licence | Source |
|---|---|---|
| `microsoft/codebert-base` | MIT (stated in the CodeBERT repository, https://github.com/microsoft/CodeBERT; the model card states no licence) | https://huggingface.co/microsoft/codebert-base |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |

## External tools

| Tool | Licence | Use |
|---|---|---|
| OWASP Core Rule Set, image `owasp/modsecurity-crs` (pinned by digest in `src/laftsm/experiments/baselines.py`) | Apache-2.0 (https://github.com/coreruleset/coreruleset, https://github.com/coreruleset/modsecurity-crs-docker) | rule-based baseline, run in Docker |

## Datasets

See `data/README.md`. No dataset file is distributed here.
