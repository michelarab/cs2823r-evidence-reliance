# How Does Post-Training Change LLM Reliance on External Evidence?

CS2823r final project by Michel Arab. The study evaluates four Llama 3.1 and Tülu 3 checkpoints on 260 NQ-Swap and 420 ConFiQA-QA questions under closed-book, verified-evidence, and misleading-evidence conditions.

## Verify the report's counts

Run `python3 reproduce_results.py` from the repository root. The script reconstructs all five reported rates and checks their numerators and denominators against the reviewed summary. It also prints paired Base-to-SFT adoption by Base closed-book outcome.

`data/reviewed-outcomes.json` contains one row per item with three reviewed values per checkpoint, in this order: closed-book factual match, verified factual match, and edited-answer match. A JSON null means unscorable. It contains outcome labels without question text, evidence, or raw model responses. The reviewed labels were produced with GPT-4.1 Mini extraction, deterministic alias matching, and targeted assistant review. The review had no independent human labels.

## Implementation and sources

`src/evidence_reliance` contains the evaluation, prompt, model-staging, and scoring code. `configs/public_benchmark_full.toml` records the original inference settings and checkpoint revisions. `data/source-pins.json` links the exact published benchmark snapshots and records the screened input hash. The model runner expects a locally prepared input at the path named by the configuration. It does not download the data for you.

- [NQ-Swap / Entity-Based Knowledge Conflicts in Question Answering](https://aclanthology.org/2021.emnlp-main.565/)
- [ConFiQA / Context-DPO](https://aclanthology.org/2025.findings-acl.536/)
