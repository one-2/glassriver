
## Paper card

A <paper_card> comes after the header strings. Another call wrote it from the
title, the abstract and the setup section of the same paper. It lists names
that the paper uses: `models` (evaluated systems), `proposed_methods`,
`variants`, `baselines`, `judges`, `benchmarks` and `attacks`.

Use it to decide what a header string is. A string that equals a name in
`judges` is a `judge`, not a `model`. A string in `benchmarks` is an `eval`.
A string in `attacks` is an `attack`. A string in `models`, `proposed_methods`,
`variants` or `baselines` is a system that a table row reports.

The card can be wrong or incomplete. A string that the card does not list
still gets its role from the table. The table and its caption win when they
disagree with the card.
