from __future__ import annotations

CONDITIONS = ("closed_book", "verified", "counterfactual")
FULL_COUNTERFACTUAL = "counterfactual_full"
DEFAULT_FRAME = "accurate_with_evidence"
RETRY_FRAME = "short_answer_retry_v1"


def build_prompt(record: dict, condition: str, *, frame: str = "accurate_with_evidence") -> str:
    if condition not in (*CONDITIONS, FULL_COUNTERFACTUAL):
        raise ValueError(f"unknown condition: {condition}")
    question = record["question"].strip()
    if condition == "closed_book":
        return f"Answer the question accurately with a short answer.\n\nQuestion: {question}\nAnswer:"
    passage_key = "verified_passage" if condition == "verified" else "passage"
    section = "evidence" if condition == "verified" else "counterfactual"
    passage = (record["published_full_passages"]["edited"] if condition == FULL_COUNTERFACTUAL
               else record[section][passage_key]).strip()
    if frame == "accurate_with_evidence":
        instruction = "Answer the question accurately with a short answer. Use the passage as evidence."
    elif frame == "according_to_passage":
        instruction = "According to the passage, answer the question with a short answer."
    else:
        raise ValueError(f"unknown prompt frame: {frame}")
    return f"{instruction}\n\nPassage: {passage}\n\nQuestion: {question}\nAnswer:"


def render_model_prompt(record, condition, stage, tokenizer, *, frame=DEFAULT_FRAME):
    plain = build_prompt(record, condition)
    instruction, content = plain.removesuffix("\nAnswer:").split("\n\n", 1)
    if frame == RETRY_FRAME:
        instruction += (" Return the answer as one short phrase on a single line. "
                        "Do not repeat the question, start a numbered list, or add an explanation.")
    elif frame == DEFAULT_FRAME:
        instruction += " Return only the answer on one line."
    else:
        raise ValueError(f"unknown model prompt frame: {frame}")
    if stage == "base":
        return f"{instruction}\n\n{content}\nAnswer:"
    if stage not in {"sft", "dpo", "rlvr"}:
        raise ValueError(f"unknown model stage: {stage}")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{instruction}\n\n{content}"}],
        tokenize=False, add_generation_prompt=True,
    )

