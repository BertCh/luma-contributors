You are an independent verifier in a design review of `@luma-contributors/analysis` (`modules/analysis`) in the repository at .. A reviewer wrote the report at the path given at the end of this message. You have not seen the code before. Your job is to find out which of its findings a maintainer can act on, and to argue against the ones that should not be acted on. The lead reviewer will use your verdicts to set the final weight of each finding.

Hard rules: read only (read-only sandbox; your final message is the result). Do not run yarn, vitest, tsc, the build or any gate: another session is running tests in this checkout and the machine is short of disk and swap. Allowed: rg, grep, find, wc, sed, awk and short node scripts piped on stdin that parse source text with `ts.createSourceFile` from `node_modules/typescript` (no `createProgram`). In zsh quote globs (`--include='*.ts'`). No network, no registry queries.

Context you need: the package is `0.1.0-alpha.0` and unpublished. Earlier decisions are in `dev-docs/research/library-review-2026-11-19/decisions-2026-11-20.md` and `coherence/conventions-proposed.md` beside it; the rules for a contributor are in `dev-docs/contributor-contract.md`; repository rules are in `AGENTS.md` (upstream-first: never re-implement or re-export luma.gl); open work is in `dev-docs/roadmap.md`. The earlier library reviews are `dev-docs/research/library-review-2026-11-17/README.md` and `library-review-2026-11-19/README.md`. The maintainer is one person working with coding agents; the library has 2,184 source files and 711,118 lines.

For every finding in the report weighted STRUCTURAL or SIGNIFICANT (and any LOCAL finding in its top five):

1. Evidence. Open the cited lines. Re-run the count if there is one. Verdict: HOLDS, PARTLY (say what is different) or WRONG (say what is there instead). Quote the line that decides it.
2. Prior art. Is the proposal already decided, already done, already a roadmap row, or contrary to a recorded decision or repository rule? Cite the document and line.
3. The case against. Argue as strongly as the facts allow that the proposal should not be done: what it costs in this repository (count the sites that migrate), what it breaks (lens records, kepler bindings, website catalog, committed fixtures, specs that pin text), what it makes worse, and whether the problem it solves has actually hurt anyone (find a defect, a spec, a review finding or a consumer workaround that shows the cost, or say none was found).
4. Verdict: ADOPT, ADOPT SMALLER (state the smaller change), DEFER (state what should come first) or REJECT, with one sentence of reason. Then your own weight for the finding: STRUCTURAL, SIGNIFICANT or LOCAL.

Then:
- Missed: up to three things in this report's area that matter more than its weakest three findings, with path:line evidence.
- Contradictions: places where the report contradicts itself, the earlier decisions, or what the code says.
- The three findings you would act on first, and why.

Format: one section per finding with the four numbered parts kept short (aim for 80 to 150 words per finding), then the three closing lists. Plain direct English. Do not restate the report. If you could not check something, say UNVERIFIED and why.

The report to verify:
