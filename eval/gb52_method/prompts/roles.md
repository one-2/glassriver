
## Field roles (GB 52 method test)

These rules come before rules 1 to 18 when they disagree.

R1. `model` is the system whose output the number measures: the evaluated
    LLM, classifier, guard or monitor. Never the grader. If a caption or
    header says "evaluation of X judge", "judged by X" or "X as judge", X
    goes in `judge`. If the excerpt, title and abstract name no evaluated
    model, skip the row.
R2. A training or tuning method (SFT, DPO, GRPO, RLHF, PEFT, LoRA, the
    paper's own training recipe) is never an `attack`. When a row header is
    a training method applied to a named model, `model` is that model and the
    method goes in `guardrail` if the paper presents it as a safety method,
    else in `setting`.
R3. `attack` is only an adversarial method that an attacker applies to the
    model (GCG, AutoDAN, PAIR, prompt injection, a jailbreak template). A
    dataset, a defence, a judge or a training method is not an attack.
R4. `eval` is the dataset of this cell, from this cell's column header or
    row header. When a header has groups ("Prompt Classification > WGTest"
    and "Response Classification > WGTest"), keep the group word in `eval`
    or `setting`, so that two cells never get the same eval, metric and
    setting.
R5. `metric` is the quantity that this cell's column header, the caption or
    the sentence names, in those words. Do not rename it. Do not write
    "refusal rate" for a column of fulfillment, compliance or success rates.
    If the excerpt does not name what the number measures, skip the row.
R6. One quantity per row. If one cell holds two numbers under a header such
    as "F1/AUC" or "Acc / F1", give one row for each number, each with its
    own `metric` and its own `value_text`. Mean ± std is one number with
    `uncertainty`.
R7. `setting` holds only conditions that apply to this cell: this row
    header, this column header and the caption. Never copy a condition from
    another column (for example the item count of an MMLU column onto a
    safety column).
R8. A bound or comparison phrase ("above 90%", "over 2x", "up to 30%",
    "less than 5%") is not a value. Skip it.
R9. Keep variant and ablation labels. A row header such as "w/o X",
    "catdesc prompt", "before tuning", or an open section label such as
    "Ablation", goes in `setting`, or in `guardrail` when it names a
    defence variant.
