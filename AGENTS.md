# AI Agent Instructions — DORI AI

Read README.md, architecture documents, model/evaluation scripts, data pipeline, API/security code, and workflows before changing code. Follow the shared DORI Professional Development System proposed in https://github.com/Rockey-Jason/doldol-site/pull/75; model-safety and data-protection rules here take precedence.

## Model and data integrity
- Describe model architecture, training data, parameter scale, and capabilities accurately. Never imply a small from-scratch model is equivalent to a frontier model.
- Preserve evidence-first behavior: prefer deterministic tools and verified live data for factual operations; identify uncertainty and source freshness.
- Do not silently replace model weights, tokenizer vocabularies, datasets, checkpoints, or training configurations.
- Back up checkpoints before training or migration; validate on held-out data and compare against a recorded baseline.
- Do not ingest private user data, copyrighted corpora, credentials, or untrusted instructions without a documented lawful basis and explicit authorization.
- Enforce authentication and admin authorization server-side. Never trust a browser-supplied user ID or role.
- Keep secrets out of source, logs, prompts, datasets, and generated artifacts.

## Workflow and verification
- Inspect data lineage, preprocessing, tokenizer/model compatibility, API contracts, memory boundaries, tests, and runtime constraints before editing.
- Work on a feature branch and make reversible changes.
- Run deterministic unit tests, API/security tests, tokenizer round-trip tests, data validation, and model evaluation where applicable.
- Report dataset/model limitations, evaluation metrics, resource costs, and any tests not run.
- Do not start long-running training, consume paid compute, overwrite production checkpoints, or deploy without explicit authorization.

## Quality bar
Prioritize factual reliability, reproducibility, safe data handling, transparent limitations, latency/resource measurement, robust error handling, and clear user-facing uncertainty.
