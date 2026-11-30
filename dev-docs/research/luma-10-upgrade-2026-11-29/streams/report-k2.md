K2 now quotes generated schema identifiers and materializes GPU SQL results using the engine’s live row counts and row identities. The scoped typecheck passed, and all **59 tests across eight Node specs** passed. WebGPU execution remains unverified.

### Parser findings

The alpha.16 probe accepted bare `limit` and `order` and rejected double-quoted identifiers. In 10.0.0, `SELECT`, `ARRAY`, `FROM`, `WHERE`, `LIMIT`, `OFFSET`, `AS`, `TRUE`, `FALSE`, `NULL`, `ALL`, `AND`, `OR`, `NOT`, `IN`, `IS`, `DISTINCT`, `ORDER`, `GROUP`, `HAVING`, `JOIN`, `UNION`, `CASE`, `CAST`, `WHEN`, `THEN`, `ELSE`, and `END` are interpreted as syntax in unqualified column expressions. User-authored unqualified references to those names require quoting.

Double quotes preserve identifier spelling and case. An embedded quote is doubled, so `tracking"id` becomes `"tracking""id"`. The parser accepts quoted nonempty column names and rejects `""`. Table registration still takes bare identifier-shaped names.

### Changes

- [resident-sql-strings.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/resident-sql-strings.ts) quotes generated column references and aliases and lets key-only grouping use upstream observed grouping.
- [resident-sql-compose.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/resident-sql-compose.ts) tracks decoded aliases so quoted names resolve correctly in rewritten join projections and ordering.
- [resident-sql-plan.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/resident-sql-plan.ts) distinguishes source selection, aggregate result selection, and global ordering. CTE predicate merging now respects quoted identifiers.
- [resident-sql-gpu-runtime.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/resident-sql-gpu-runtime.ts) filters empty dictionary slots before native HAVING, ordering, or paging. Resident gathers and Arrow readback use the same result identities.
- The Node specs `strings`, `compose`, `plan`, `table-names`, `cte`, and `aggregate-tail` cover those changes. `strings-gpu` adds result count and order assertions for grouped, global aggregate, and UNION ALL queries. `compose-gpu` adds a quoted join case and fixes an existing fixture type inference error.

### Verification

- `node node_modules/typescript/bin/tsc -p .typecheck/k2/tsconfig.json` passed.
- `yarn vitest run --project node modules/kepler/test/resident-sql-{strings,compose,plan,table-names,cte,expressions,aggregate-tail,arrow-metadata}.node.spec.ts` passed with 59 tests.
- Schema-only probes against installed 10.0.0 and the alpha.16 copy confirmed the parser behavior above.

For the lead’s WebGPU run:

```sh
yarn vitest run --project headless modules/kepler/test/resident-sql-{strings,compose,expressions}-gpu.spec.ts
```

I identified no required changes outside the owned files.