---
title: AI-Tx Challenge
sdk: gradio
sdk_version: "6.28.0"
app_file: app.py
license: apache-2.0
---

# AI-Tx Agent: Rare Disease Therapeutics QA

ReAct agent built on open-weight Qwen3 models for the [AI-Tx Challenge](https://aitxchallenge.org/),
Tier 1. Given a rare disease patient's genotype and clinical context, the agent
retrieves evidence from live biomedical APIs and answers with the sentence each
claim rests on. If no retrieved text supports a claim, it says so rather than guessing.

**Results on the challenge's public Phase 1 validator (n = 16, greedy decoding).**

| | First graded run (8B, 2026-10-07) | Best run (32B-FP8, 2026-10-27) |
|---|---|---|
| Correct answers, exact match against the key | 3 of 16 | 12 of 16 |
| Correct answers, counting three reviewed cases | 5 of 16 | 15 of 16 |
| Citations verbatim in their source | 0 of 43 | 34 of 39 |
| Invented identifiers in answers | 1 | 0 |

A short illustrated overview, with two before-and-after examples and what was
learned, is at **[jialanm.github.io/aitx-agent](https://jialanm.github.io/aitx-agent/)**.
The per-run tables, the three reviewed cases, and the regressions are in
[progress_reports/](progress_reports/).

**Status (December 2026).** The Phase 1 question-answering task closed on
June 30, 2026. The final task, [Actionability Report Generation](https://aitxchallenge.org/#markdown-report-template),
is due January 5, 2027: the same patient input without a question, returning
a markdown report in the challenge's template. The report chain is complete,
five goals covering the template's sections (targeted therapies, supportive
care and precautions, trials, off-label and repurposing, bespoke therapies),
and `scripts/build_submission.py` runs it on the challenge's patient cases
and writes the submission file. The separate
[trial_eligibility_evaluator/](trial_eligibility_evaluator/) folder holds a
course project that judges whether a patient qualifies for a trial, intended
as the check on the report's trial section.

## How it works

1. Parses HGVS variant notation and clinical context deterministically.
2. Routes to biomedical APIs in a category-specific priority order.
3. Iteratively retrieves and reasons over evidence (ReAct loop, max 5 iterations).
4. Normalises the answer to the requested format and validates it, re-prompting once if invalid.
5. Returns the answer with evidence records built only from URLs the tools actually fetched.

## Tools (9)

| Tool | API | Use case |
|------|-----|----------|
| ClinVar | NCBI E-utilities | Variant pathogenicity and clinical significance |
| Ensembl | Ensembl REST | Variant effect prediction (VEP), gene information |
| GeneReviews | NCBI PubMed/Bookshelf | Expert management guidelines for genetic conditions |
| ClinicalTrials.gov | CT.gov v2 API | Active clinical trials for gene/condition |
| PubMed | NCBI E-utilities | Biomedical literature search |
| UniProt | UniProt REST | Protein domains, functional annotations |
| PharmGKB | ClinPGx API (formerly PharmGKB) | Drug-gene interactions, pharmacogenomics |
| OMIM | NCBI E-utilities | Gene-disease relationships, inheritance patterns |
| FDA Labels | openFDA API | Approved drug indications, contraindications |
| PHAROS | NCATS Pharos GraphQL | Target development level, approved drugs acting on the protein |
| N1C guidelines | PMC (Cheerie et al. 2025, CC BY 4.0) | ASO eligibility rules, with the paper's sections on request |
| ClinGen dosage | ClinGen gene curation TSV | Haploinsufficiency and triplosensitivity scores |
| Genetics reference | src/tools/genetics_reference.md (cited rules) | Reading frame, splicing, exon skipping, nonsense-mediated decay, read-through |

No API keys are required. The three NCBI tools (ClinVar, GeneReviews, PubMed)
share E-utilities' limit of three requests per second per address, which a single
question can exceed and surface as an API error with no evidence. Setting
`NCBI_API_KEY` in the environment raises that limit to ten; the key is read on each
request and never written to output, logs, or error text.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer. Running the
agent loads Qwen3-8B in bfloat16, which needs a GPU with at least 24 GB of memory
(about 16.4 GB for the weights plus working memory). The unit tests need no GPU.

```bash
uv sync                      # creates .venv and installs dependencies
uv run pytest -m "not slow"  # unit tests, no GPU or network
uv run pytest -m slow        # integration tests against the live APIs
uv run python app.py         # Gradio app on http://localhost:7860
```

`requirements.txt` duplicates the dependency list because Hugging Face Spaces
installs from it; `pyproject.toml` is the source of truth. A deployment chooses
the model with two environment variables, `AITX_MODEL` and `AITX_PRECISION`
(for example `Qwen/Qwen3-32B-FP8` and `fp8`); they default to Qwen3-8B in
bfloat16. `NCBI_API_KEY` is optional and read from the environment only.

## API

The Gradio app exposes two named endpoints that take and return JSON strings.
With `gradio_client`:

```python
from gradio_client import Client

client = Client("http://localhost:7860")
report_json = client.predict(patient_json, api_name="/actionability_report")  # final task
output_json = client.predict(input_json, api_name="/predict")                 # Phase 1 QA
```

`/actionability_report` takes `id` and `patient` (`genotype` list and
`clinical_context`) and returns `id` and `report_markdown`, with the template's
sections in order. Each subsection is built by one goal: a short conversation
with its own tools, whose patient arguments the harness fixes, ending in a JSON
list of records; a record is kept only if its source URL came from a tool in that
goal, its quote is verbatim in that source's text, and a second model call
judges that the quote supports the claim. Every verdict is in the trace.

`/predict` follows the Phase 1 task schema: `id`, `patient`, and `question`
(`category`, `answer_format`, `prompt`, `date_submitted`); it returns `id`,
`response`, and an `evidence` list of `source`, `time_accessed`, and
`justification` records.

## Evaluation

```bash
uv run python scripts/eval.py              # runs the Phase 1 validator set, reports exact-match accuracy
uv run python scripts/eval.py --model Qwen/Qwen3-32B-FP8 --precision fp8   # another model; both are recorded in the run metadata
uv run python scripts/debug_question.py 0  # trace a single question by index
uv run python scripts/fetch_validator.py   # re-download the set at its pinned revision and verify checksum
```

The question set is the challenge's public
[Phase1_Model_Validator](https://huggingface.co/datasets/aitxchallenge/Phase1_Model_Validator)
(MIT, 16 questions with reference answers), split into `data/phase1_questions.json`,
which is all the agent ever sees, and `data/phase1_answers.json`, which the harness
consults only after the agent has answered. The manifest beside them records the
source revision and a checksum for each file. Scores are in the table at the top
of this file and, per run, in `progress_reports/`.
Each eval run records the git commit, model id, decoding settings, and file
checksums in its results file, and writes a trace file beside it
(`eval_results_X.json` pairs with `eval_trace_X.json`) holding, per question,
every tool call with its arguments, timing, and evidence, each point where the
loop intervened (forced first tool, auto-chain, empty-answer retry, validation
retry), and the final conversation. Eval outputs and traces are not committed.

## License

Apache-2.0. See [LICENSE](LICENSE).

## Acknowledgements

Claude Code was used as a coding assistant during development. Design
decisions, clinical review, and the evaluation are the author's own.
