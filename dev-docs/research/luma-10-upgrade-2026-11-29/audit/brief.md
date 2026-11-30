# Read-only audit: luma.gl 10.0.0 against the luma-contributors workaround register

You are a reviewer. Do not edit, create or delete any file in the repository. Do not install anything, do not use the network, do not run the repository's test suites, builds or typechecks. Reading files, grep, and small `node -e` inspection snippets are fine. Your final message is the report (markdown, at most about 25 KB).

## Situation
- Repository: /Users/robertchristie/Documents/GitHub/luma-contributors (geospatial/analysis code built on published luma.gl; see AGENTS.md, section "Relationship to luma.gl (upstream-first)").
- It is pinned to `@luma.gl/*@10.0.0-alpha.16`, installed at /Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl (dist JavaScript and .d.ts).
- luma.gl 10.0.0 was published on 2026-11-29. The candidate is installed, isolated, at /private/tmp/claude-501/-Users-robertchristie-Documents-GitHub-luma-contributors/9c772392-366a-4163-a5c1-7770821e9ba2/scratchpad/install10/node_modules/@luma.gl (core, shaders, graph, engine; dist JavaScript and .d.ts), with math.gl 5.0.5 and loaders.gl 5.0.3 beside it.
- Upstream v10.0.0 docs and graph TypeScript source: /private/tmp/claude-501/-Users-robertchristie-Documents-GitHub-luma-contributors/9c772392-366a-4163-a5c1-7770821e9ba2/scratchpad/upstream-v10 (docs/api-reference, docs/api-guide, docs/upgrade-guide.md, docs/whats-new.md, CHANGELOG.md, modules/graph/src, modules/shaders/src/modules/geospatial). Commit subjects alpha.16..v10.0.0: /private/tmp/claude-501/-Users-robertchristie-Documents-GitHub-luma-contributors/9c772392-366a-4163-a5c1-7770821e9ba2/scratchpad/upstream-v10/commits-alpha16-to-v10.txt.
- Export inventory diff alpha.16 -> 10.0.0 (added/removed names, CHANGED DECLARATIONS, CHANGED STRING VALUES): /private/tmp/claude-501/-Users-robertchristie-Documents-GitHub-luma-contributors/9c772392-366a-4163-a5c1-7770821e9ba2/scratchpad/inventory/diff-alpha16-to-10.0.0.txt. Import census of this repository against 10.0.0: /private/tmp/claude-501/-Users-robertchristie-Documents-GitHub-luma-contributors/9c772392-366a-4163-a5c1-7770821e9ba2/scratchpad/inventory/usage-report-10.0.0.json.
- The register of local workarounds and local kernels: /Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-workarounds.md (rows are long table lines; use grep -n on the row title, then read that line). Requests to upstream: /Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-proposals.md and /Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-drafts/.

## What to decide, for each register row in your slice
Compare what the row says luma.gl lacks ("What luma.gl needs" column) with what 10.0.0 publishes through a PUBLIC entry point (a key of the package.json "exports" map without an `_internal` segment). Give one verdict per row:
- RETIRE-READY: the public 10.0.0 API satisfies the stated need; local code could delegate. Name the entry point and symbol and the contract you read.
- PARTIAL: 10.0.0 adds something relevant but a stated need remains. Say exactly what remains.
- UNCHANGED: nothing relevant changed.
- BREAKS/BEHAVIOUR: a 10.0.0 change would break the local code, or silently change its results (changed defaults, limits, WGSL, rounding, thrown errors).
Do not trust symbol names or doc headlines: open the 10.0.0 implementation (.d.ts, dist JavaScript or upstream src) and state the option names, limits and defaults you actually read. Compare with the alpha.16 dist when deciding whether behaviour changed. Each claim needs evidence as path:line. Mark anything you inferred without reading as UNVERIFIED.

## Also report, for your area
1. Behaviour changes in upstream classes or shader modules that this repository already imports in your area (start from CHANGED DECLARATIONS / CHANGED STRING VALUES in the diff and from the commit list; diff the two dist copies). Name the local files that call them (grep in /Users/robertchristie/Documents/GitHub/luma-contributors/modules, /Users/robertchristie/Documents/GitHub/luma-contributors/examples, /Users/robertchristie/Documents/GitHub/luma-contributors/website/src) and what could change or throw.
2. New 10.0.0 public features in your area that are not in the register but could replace or simplify local code in /Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src (or modules/kepler, modules/lenses, examples). Name the local file and the upstream symbol, and say whether it is a drop-in, an adapter job, or not worth it. Be selective: only where upstream is actually better or removes real local code.
3. Anything that must change for the repository to compile and run on 10.0.0 in your area.

## Report format
- A table: row title | verdict | 10.0.0 public entry and symbol | evidence (path:line) | what remains / what to do.
- Then the three numbered sections above, short.
- End with at most five highest-value actions for your area, ordered.
Keep it factual. No praise, no restating the register.
