// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync
} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {afterEach, expect, it, vi} from 'vitest';
import {
  equalExportSignatures,
  listExportNames,
  listExportSignature,
  loadDependencyGraph
} from '../../../../scripts/test-selection/graph.mjs';
import {
  type Change,
  readSelectionRules,
  type SelectionRules,
  selectTests
} from '../../../../scripts/test-selection/select.mjs';

const directories: string[] = [];
const emptyRules: SelectionRules = {
  schemaVersion: 1,
  escalate: [],
  rules: [],
  hubs: [],
  ignore: []
};
const base = 'modules/analysis/src/leaf.ts';
const testDirectory = 'modules/analysis/test';
const first = `${testDirectory}/first.node.spec.ts`;
const second = `${testDirectory}/second.node.spec.ts`;
const third = `${testDirectory}/third.node.spec.ts`;
const distant = `${testDirectory}/distant.spec.ts`;

function write(root: string, path: string, contents: string) {
  mkdirSync(dirname(join(root, path)), {recursive: true});
  writeFileSync(join(root, path), contents);
}

async function fixture(
  sources: Record<string, string>,
  options: {files?: string[]; cached?: boolean} = {}
) {
  const root = mkdtempSync(join(tmpdir(), 'test-selection-'));
  directories.push(root);
  for (const [path, source] of Object.entries(sources)) write(root, path, source);
  const files = options.files ?? Object.keys(sources);
  const cacheFile = options.cached ? join(root, 'graph.json') : null;
  const load = (changedPaths?: string[]) =>
    loadDependencyGraph({root, files, cacheFile, changedPaths});
  const graph = await load();
  const node = files.filter(path => path.endsWith('.node.spec.ts'));
  const headless = files.filter(path => path.endsWith('.spec.ts') && !node.includes(path));
  function select(changed: Change[], overrides: Partial<Parameters<typeof selectTests>[0]> = {}) {
    return selectTests({
      graph,
      changed,
      tier: 'focused',
      rules: emptyRules,
      testFiles: {node, headless},
      slowFiles: new Set(),
      ...overrides
    });
  }
  return {root, graph, load, select};
}

const modify = (path: string): Change => ({path, status: 'M'});

afterEach(() => {
  for (const directory of directories.splice(0)) rmSync(directory, {recursive: true, force: true});
});

it('traces named re-exports through star barrels without crossing to sibling exports', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const opaque = 'modules/analysis/src/opaque.ts';
  const {graph, select} = await fixture({
    [base]: 'export const leaf = 0, another = 1;',
    'modules/analysis/src/sibling.ts': 'export const sibling = 2;',
    'modules/analysis/src/alias.ts': "export {leaf as renamed, another} from './leaf.js';",
    [barrel]: "export * from './alias.js'; export * from './sibling.js';",
    [opaque]: "import './side-effects'; export * from './index.js';",
    'modules/analysis/src/side-effects.ts': 'console.log(1);',
    [first]: "import {renamed} from '../src/index.js';",
    [second]: "import {sibling} from '../src/index.js';",
    [third]: "import {another} from '../src/opaque.js';"
  });
  expect(graph.importersOf(base, {symbols: ['leaf']})).toEqual(new Set([first]));
  expect(graph.importersOf(opaque)).toEqual(new Set([third]));
  expect(graph.files.get(opaque)?.ownCode).toBe(true);
  expect(graph.files.get(barrel)?.ownCode).toBe(false);
  const result = select([{...modify(base), exportsChanged: false}]);
  expect(result.node).toEqual([first, third]);
  expect(result.explanations[first]).toContain(`${base} <- ${barrel} (barrel) <- ${first}`);
  expect(select([modify('modules/analysis/src/side-effects.ts')]).node).toEqual([third]);
});

it('keeps type-only edges and traces a namespace re-export through a cycle', async () => {
  const {graph} = await fixture({
    [base]: 'export type Value = number; export const runtime = 1;',
    'modules/analysis/src/one.ts': "export * from './two'; export type {Value} from './leaf';",
    'modules/analysis/src/two.ts': "export * from './one'; export * as space from './leaf';",
    [first]: "import type {Value} from '../src/two';",
    [second]: "import {space} from '../src/one';",
    [third]: "type View = import('../src/leaf').Value;"
  });
  expect(graph.files.get(first)?.imports).toEqual([
    {specifier: '../src/two', names: ['Value'], kind: 'type'}
  ]);
  expect(graph.files.get('modules/analysis/src/one.ts')?.namedReexports[0]?.kind).toBe('type');
  expect(graph.importersOf(base, {symbols: ['runtime']})).toEqual(new Set([second]));
  expect(graph.importersOf(base, {symbols: ['Value']})).toEqual(
    new Set([first, second, third, 'modules/analysis/src/one.ts'])
  );
});

it('keeps whole-module imports and non-code asset references', async () => {
  const cases = {
    sideEffect: "import '../src/index';",
    namespace: "import * as all from '../src/index';",
    default: "import value from '../src/index';",
    dynamic: "void import /* comment */ ('../src/index');",
    require: "require('../src/index');",
    raw: "import {a} from '../src/x.json?raw';",
    url: "new URL('../src/x.json', import.meta.url);"
  };
  const specs = Object.entries(cases).map(
    ([method, source]) => [`${testDirectory}/${method}.node.spec.ts`, source] as const
  );
  const {graph, select} = await fixture({
    [base]: 'export const leaf = 1; export default 2;',
    'modules/analysis/src/index.ts': "export {leaf, default} from './leaf';",
    'modules/analysis/src/x.json': '{}',
    ...Object.fromEntries(specs)
  });
  expect(graph.importersOf(base, {symbols: ['unknown']})).toEqual(
    new Set(specs.slice(0, 5).map(([path]) => path))
  );
  expect(graph.importersOf('modules/analysis/src/x.json')).toEqual(
    new Set(specs.slice(5).map(([path]) => path))
  );
  expect(select([modify('modules/analysis/src/x.json')]).node).toEqual(
    specs.slice(5).map(([path]) => path)
  );
});

it('expands real globs and watches new files while ignoring glob syntax in strings', async () => {
  const newFile = 'docs/lens-records/deeper/b-new.json';
  const {graph, select} = await fixture({
    [first]:
      "import.meta.glob(['/docs/lens-records/**/{a,b}-?*.json', '!/docs/lens-records/**/b-skip.json'], {query: '?raw'});",
    [second]: 'const source = "import.meta.glob(\'/docs/lens-records/**/*.json\')";',
    'docs/lens-records/a-one.json': '{}',
    'docs/lens-records/deeper/b-skip.json': '{}',
    'docs/lens-records/c-one.json': '{}'
  });
  expect(graph.files.get(second)?.globs).toEqual([]);
  expect(graph.importersOf('docs/lens-records/a-one.json')).toEqual(new Set([first]));
  expect(graph.importersOf('docs/lens-records/deeper/b-skip.json').size).toBe(0);
  expect(graph.watchersOf('docs/lens-records/deeper/b-skip.json').size).toBe(0);
  expect(graph.importersOf(newFile).size).toBe(0);
  expect(graph.watchersOf(newFile)).toEqual(new Set([first]));
  const result = select([{path: newFile, status: 'A'}]);
  expect(result.node).toEqual([first]);
  expect(result.explanations[first]).toContain('watch: glob docs/lens-records/**/{a,b}-?*.json');
});

it('harvests exact, prefix, and missing literals from tests and imported script helpers', async () => {
  const {graph, select} = await fixture({
    [first]: "const tracked = `docs/data/known.md`; readFileSync('./missing.md');",
    [second]: "import '../../../scripts/helper.mjs';",
    'scripts/helper.mjs': "import {readdirSync} from 'node:fs'; readdirSync('docs/data');",
    'scripts/unused.mjs': "const unused = 'docs/data';",
    'docs/data/known.md': ''
  });
  const prefixHelper = 'scripts/helper.mjs';
  expect(graph.files.get(first)?.usesFileSystem).toBe(true);
  expect(graph.files.get(first)?.literals).toEqual([
    'docs/data/known.md',
    `${testDirectory}/missing.md`
  ]);
  expect(graph.importersOf('docs/data/known.md').size).toBe(0);
  expect(graph.watchersOf('docs/data/known.md')).toEqual(new Set([first, prefixHelper]));
  expect(graph.watchersOf('docs/data/known.md/child')).toEqual(new Set([prefixHelper]));
  expect(graph.watchersOf(`${testDirectory}/missing.md`)).toEqual(new Set([first]));
  expect(graph.watchersOf(`${testDirectory}/missing.md/child`).size).toBe(0);
  const change: Change = {path: 'docs/data/new.md', status: 'A'};
  const focused = select([change]);
  expect(focused.node).toEqual([]);
  expect(focused.deferredStructure).toEqual([second]);
  const result = select([change], {tier: 'affected'});
  expect(result.node).toEqual([second]);
  expect(result.explanations[second]).toContain('watch: literal docs/data');
});

it('resolves commented test config aliases, inherited baseUrl and ordered wildcard fallbacks', async () => {
  const {graph} = await fixture({
    [base]: 'export const leaf = 1;',
    'modules/analysis/src/dotted.scenario.mts': 'export const value = 2;',
    'tsconfig.test.json': '{/* preferred test aliases */ "extends": "./settings/base.json"}',
    'settings/base.json': `{"compilerOptions":{"baseUrl":"../modules/analysis","paths":{
      "@test/*": ["missing/*"], "@test/feature-*": ["nonexistent/*", "src/*"]
    }}}`,
    'tsconfig.json': '{"compilerOptions":{"paths":{"@test/*":["other/*"]}}}',
    [first]: "import {leaf} from '@test/feature-leaf.js';",
    [second]: "import {value} from '@test/feature-dotted.scenario.mjs';",
    [third]: "import value from 'some-external-package';"
  });
  expect(graph.importersOf(base)).toEqual(new Set([first]));
  expect(graph.importersOf('modules/analysis/src/dotted.scenario.mts')).toEqual(new Set([second]));
  expect(graph.unresolved).toEqual([]);
});

it('finds deleted import candidates, including a rename, and walks downstream', async () => {
  const helper = 'modules/analysis/src/helper.ts';
  const newPath = 'modules/analysis/src/replacement.ts';
  const {graph, select} = await fixture({
    [helper]: "import {leaf} from './leaf.js'; export const result = leaf;",
    [newPath]: 'export const other = 1;',
    [first]: "import {result} from '../src/helper';",
    [second]: "import {other} from '../src/replacement';"
  });
  expect(graph.unresolved).toEqual([
    expect.objectContaining({
      file: helper,
      specifier: './leaf.js',
      candidates: expect.arrayContaining([base])
    })
  ]);
  const deleted = select([{path: base, status: 'D'}]);
  expect(deleted.tier).toBe('affected');
  expect(deleted.node).toEqual([first]);
  expect(deleted.explanations[first]).toContain(`deleted file importer: ${base}`);
  expect(deleted.lintFiles).toEqual([]);
  const renamed = select([{path: newPath, previousPath: base, status: 'R'}]);
  expect(renamed.tier).toBe('affected');
  expect(renamed.node).toEqual([first, second]);
  expect(renamed.lintFiles).toEqual([newPath]);
  expect(select([modify(helper)]).reasons).toContain(`Unresolved local imports: ${helper}`);
});

it('selects changed specs and uses the real configuration escalation', async () => {
  const {select} = await fixture({
    [first]: 'export {};',
    [second]: 'export {};',
    'vitest.config.ts': 'export {};'
  });
  expect(select([modify(first)]).node).toEqual([first]);
  expect(select([modify(first)]).explanations[first]).toContain('changed spec');
  expect(select([{path: first, status: 'D'}], {tier: 'broad'}).node).toEqual([second]);
  const rulesFile = fileURLToPath(
    new URL('../../../../scripts/test-selection-rules.json', import.meta.url)
  );
  const rules = readSelectionRules(dirname(dirname(rulesFile)));
  const plan = select([modify('vitest.config.ts')], {rules});
  expect(plan.tier).toBe('broad');
  expect(plan.escalation?.tier).toBe('full');
  expect(plan.node).toEqual([first, second]);
  expect(plan.lintFiles).toEqual(['vitest.config.ts']);
});

it('stops at depth two in focused selection when three specs already match', async () => {
  const {select} = await fixture({
    [base]: 'export const leaf = 1;',
    'modules/analysis/src/middle.ts': "import {leaf} from './leaf'; export const middle = leaf;",
    'modules/analysis/src/end.ts': "import {middle} from './middle'; export const end = middle;",
    [first]: "import {leaf} from '../src/leaf';",
    [second]: "import {middle} from '../src/middle';",
    [third]: "import {middle} from '../src/middle';",
    [distant]: "import {end} from '../src/end';"
  });
  const focused = select([{...modify(base), exportsChanged: false}]);
  expect(focused.node).toEqual([first, second, third]);
  expect(focused.headless).toEqual([]);
  const affected = select([modify(base)], {tier: 'affected'});
  expect(affected.headless).toEqual([distant]);
  expect(affected.typecheckRoots).toContain('modules/analysis/src/end.ts');
});

it('deepens a sparse focused walk and substitutes catalog specs at a focused hub', async () => {
  const hub = 'modules/analysis/src/hub.ts';
  const {select} = await fixture({
    [base]: 'export const leaf = 1;',
    'modules/analysis/src/middle.ts': "import {leaf} from './leaf'; export const middle = leaf;",
    [hub]: "import {middle} from './middle'; export {middle};",
    [first]: "import {middle} from '../src/hub';",
    [second]: 'export {};'
  });
  const focused = select([modify(base)]);
  expect(focused.node).toEqual([first]);
  expect(focused.reasons).toContain(`Focused depth 3 for ${base} (1 reachable specs)`);
  const rules: SelectionRules = {
    ...emptyRules,
    hubs: [{module: hub, focusedReplacement: ['**/second.node.spec.ts'], reason: 'fixture hub'}]
  };
  const replacement = select([modify(base)], {rules});
  expect(replacement.node).toEqual([second]);
  expect(replacement.explanations[second]).toContain(`hub replacement: ${hub}`);
  expect(replacement.uncovered).toEqual([]);
  expect(select([modify(base)], {rules, tier: 'affected'}).node).toEqual([first, second]);
});

it('defers unchanged slow specs only in focused selection', async () => {
  const {select} = await fixture({[base]: 'export {};', [first]: "import '../src/leaf';"});
  const slowFiles = new Set([first]);
  const focused = select([modify(base)], {slowFiles});
  expect(focused.node).toEqual([]);
  expect(focused.deferredSlow).toEqual([first]);
  expect(focused.explanations[first]).toContain('slow: deferred in focused tier');
  expect(select([modify(base)], {tier: 'affected', slowFiles}).node).toEqual([first]);
  expect(select([modify(base), modify(first)], {slowFiles}).node).toEqual([first]);
});

it('applies inventory, prioritizes changed and rule specs, and reports cuts and uncovered files', async () => {
  const noTest = 'modules/analysis/src/no-test.ts';
  const {select} = await fixture({
    [base]: 'export {};',
    [noTest]: 'export {};',
    [first]: "import '../src/leaf';",
    [second]: 'export {};',
    [third]: 'export {};',
    [distant]: "import '../src/leaf';",
    [`${testDirectory}/excluded.spec.ts`]: "import '../src/leaf';"
  });
  const result = select([modify(base), modify(noTest), modify(third)], {
    testFiles: {node: [first, second, third], headless: [distant]},
    rules: {...emptyRules, rules: [{glob: [noTest], specs: [second], reason: 'structure'}]},
    budget: {maxNode: 2, headlessSeconds: 2, durations: new Map([[distant, 3]])}
  });
  expect(result.node).toEqual([second, third]);
  expect(result.dropped).toEqual([distant, first]);
  expect(result.explanations[first]).toContain('budget: maxNode');
  expect(result.explanations[distant]).toContain('budget: headlessSeconds');
  expect(result.reasons).toContain('Omitted 1 graph-reached specs outside the test inventory');
  expect(result.uncovered).toEqual([noTest]);
  expect(result.reasons).toContain(`UNCOVERED: ${noTest}`);
});

it('suggests broad without changing the tier or preemptively cutting requested specs', async () => {
  const {select} = await fixture({[base]: 'export {};', [distant]: "import '../src/leaf';"});
  const result = select([modify(base)], {budget: {durations: new Map([[distant, 901]])}});
  expect(result.tier).toBe('focused');
  expect(result.headless).toEqual([distant]);
  expect(result.escalation).toEqual({
    tier: 'broad',
    reasons: ['Predicted headless time exceeds 900 seconds'],
    suggested: true
  });
});

it('reuses parse results by metadata and hash, then reparses changed text and corrupt caches', async () => {
  const {root, graph, load} = await fixture({[base]: 'export const value = 1;'}, {cached: true});
  expect(graph.stats).toMatchObject({parsed: 1, reused: 0, cacheHit: false});
  expect((await load()).stats).toMatchObject({parsed: 0, reused: 1, cacheHit: true});
  const changedTime = new Date('2026-01-01');
  utimesSync(join(root, base), changedTime, changedTime);
  const touched = await load();
  expect(touched.stats).toMatchObject({parsed: 0, reused: 1, cacheHit: true});
  expect(touched.files.get(base)?.mtimeMs).toBe(changedTime.valueOf());
  write(root, base, 'export const otherValue = 2;');
  expect((await load()).stats).toMatchObject({parsed: 1, reused: 0, cacheHit: true});
  const cache = JSON.parse(readFileSync(join(root, 'graph.json'), 'utf8'));
  cache.files[0].imports.push(null);
  write(root, 'graph.json', JSON.stringify(cache));
  expect((await load()).stats).toMatchObject({parsed: 1, reused: 0, cacheHit: false});
  write(root, 'graph.json', '{corrupt');
  expect((await load()).stats).toMatchObject({parsed: 1, reused: 0, cacheHit: false});
});

it('returns static typecheck roots, lint, and rule checks without selecting specs', async () => {
  const {select} = await fixture({
    [base]: 'export {};',
    [first]: "import '../src/leaf';",
    'docs/data/known.md': '',
    'docs/skip.png': ''
  });
  const result = select(
    [modify(`./${base}`), modify('docs/data/known.md'), modify('docs/skip.png')],
    {
      tier: 'static',
      rules: {
        ...emptyRules,
        ignore: ['**/*.png'],
        rules: [
          {
            glob: [base],
            specs: [first],
            checks: ['check-upstream-first'],
            steps: ['build'],
            reason: 'fixture'
          }
        ]
      }
    }
  );
  expect(result.tier).toBe('static');
  expect(result.node).toEqual([]);
  expect(result.headless).toEqual([]);
  expect(result.typecheckRoots).toEqual([base, first]);
  expect(result.lintFiles).toEqual(['docs/data/known.md', base]);
  expect(result.checks).toEqual(['check-upstream-first']);
  expect(result.steps).toEqual(['build']);
  expect(result.reasons).toContain('Ignored: docs/skip.png');
});

it('raises a changed file with parse diagnostics and keeps its direct importers', async () => {
  const {select} = await fixture({
    [base]: 'export const value =',
    [first]: "import {value} from '../src/leaf';"
  });
  const result = select([modify(base)]);
  expect(result.tier).toBe('affected');
  expect(result.escalation).toBeNull();
  expect(result.node).toEqual([first]);
  expect(result.reasons).toContain(`Parse diagnostics: ${base}`);
});

it('refreshes asset resolution and config aliases when reloading cached parses', async () => {
  const asset = 'docs/data/added.json';
  const config = 'settings/base.json';
  const {root, graph, load} = await fixture(
    {
      [base]: 'export const value = 1;',
      [first]: "import {value} from '@leaf'; import.meta.glob('/docs/data/*.json');",
      'tsconfig.test.json': '{"extends": "./settings/base.json"}',
      [config]: '{"compilerOptions":{"paths":{"@leaf":["../modules/analysis/src/leaf"]}}}'
    },
    {cached: true}
  );
  expect(graph.importersOf(base)).toEqual(new Set([first]));
  expect(graph.importersOf(asset).size).toBe(0);
  write(root, asset, '{}');
  const withAsset = await load();
  expect(withAsset.stats.parsed).toBe(0);
  expect(withAsset.importersOf(asset)).toEqual(new Set([first]));
  write(root, config, '{"compilerOptions":{"paths":{"@leaf":["../missing"]}}}');
  const withConfig = await load();
  expect(withConfig.stats.cacheHit).toBe(false);
  expect(withConfig.importersOf(base).size).toBe(0);
  expect(withConfig.unresolved).toEqual([
    expect.objectContaining({file: first, specifier: '@leaf'})
  ]);
});

it('defers tree watches for content-only code changes and keeps independent import routes', async () => {
  const helper = `${testDirectory}/tree-helper.ts`;
  const added = 'modules/analysis/src/added.ts';
  const {graph, select} = await fixture({
    [base]: 'export const leaf = 1;',
    [added]: 'export {};',
    [helper]: "readdirSync('modules/analysis/src');",
    [first]: "import './tree-helper';",
    [second]: "import {leaf} from '../src/leaf'; readdirSync('modules/analysis/src');",
    [third]: "import.meta.glob('/modules/analysis/src/**/*.ts');"
  });
  expect(graph.watchersOf(base, {kind: 'structure'})).toEqual(new Set([helper, second, third]));
  expect(graph.watchersOf(base, {kind: 'specific'})).toEqual(new Set());
  expect(graph.importersOf(base, {includeStructureWatches: false})).toEqual(new Set([second]));

  const contentEdit = {...modify(base), exportsChanged: false};
  const focused = select([contentEdit]);
  expect(focused.node).toEqual([second]);
  expect(focused.deferredStructure).toEqual([first, third]);
  expect(focused.explanations[first]).toContain(
    `deferred structure watch: ${helper} watches modules/analysis/src (content-only change of ${base}; runs at affected)`
  );
  expect(focused.typecheckRoots).toEqual([base, second]);
  expect(focused.reasons).toContain(
    `${base}: content-only change: structure watchers deferred to affected`
  );
  expect(focused.uncovered).toEqual([]);

  const staticPlan = select([contentEdit], {tier: 'static'});
  expect(staticPlan.node).toEqual([]);
  expect(staticPlan.deferredStructure).toEqual([first, third]);
  expect(staticPlan.typecheckRoots).toEqual([base, second]);

  const affected = select([contentEdit], {tier: 'affected'});
  expect(affected.node).toEqual([first, second, third]);
  expect(affected.deferredStructure).toEqual([]);

  const addedPlan = select([{path: added, status: 'A'}]);
  expect(addedPlan.node).toEqual([first, second, third]);
  expect(addedPlan.reasons).toContain(`${added}: structural change: added`);
  const deleted = select([{path: base, status: 'D'}]);
  expect(deleted.node).toEqual([first, second, third]);
  expect(deleted.deferredStructure).toEqual([]);
  const renamed = select([{path: added, previousPath: base, status: 'R'}]);
  expect(renamed.node).toEqual([first, second, third]);
  expect(renamed.deferredStructure).toEqual([]);

  const newExports = select([{...modify(base), exportsChanged: true}]);
  expect(newExports.node).toEqual([first, second, third]);
  expect(newExports.reasons).toContain(`${base}: structural change: exports differ`);
});

it('conservatively includes tree watches when exports are unknown and compares reparsed cached records', async () => {
  const {root, graph, load, select} = await fixture(
    {
      [base]: 'export const leaf = 1;',
      [first]: "readdirSync('modules/analysis/src');"
    },
    {cached: true}
  );
  expect(graph.exportsChanged?.(base)).toBeUndefined();
  const unknown = select([modify(base)]);
  expect(unknown.node).toEqual([first]);
  expect(unknown.reasons.filter(reason => reason.startsWith('export change unknown'))).toEqual([
    'export change unknown; structure watchers included (1 file)'
  ]);

  write(root, base, 'export const leaf = 100;');
  const contentEdit = await load();
  expect(contentEdit.exportsChanged?.(base)).toBe(false);
  const unchangedExports = select([modify(base)], {graph: contentEdit});
  expect(unchangedExports.deferredStructure).toEqual([first]);
  expect(unchangedExports.uncovered).toEqual([]);
  expect(unchangedExports.reasons).not.toContain(
    'export change unknown; structure watchers included (1 file)'
  );

  write(root, base, 'export const newName = 1000;');
  const newExports = await load();
  expect(newExports.exportsChanged?.(base)).toBe(true);
  expect(select([modify(base)], {graph: newExports}).node).toEqual([first]);
  expect(select([{...modify(base), exportsChanged: false}], {graph: newExports}).node).toEqual([]);
  expect((await load()).exportsChanged?.(base)).toBeUndefined();
});

it('lists local exports, exported aliases, namespace names and star specifiers deterministically', () => {
  expect(
    listExportNames(
      `
    const local = 0;
    export {local as renamed};
    export default local;
    export const {left, right: alias} = item;
    export type {Value as Shape} from './value.js';
    export * as space from './space';
    export * from './barrel';
    export * from './barrel';
  `,
      base
    )
  ).toEqual(['*:./barrel', 'Shape', 'alias', 'default', 'left', 'renamed', 'space']);
  expect(listExportNames('export = value;', 'value.cts')).toEqual(['export=']);
});

it('selects the export inventory at the focused tier when a named re-export becomes type-only', async () => {
  const directory = `${dirname(base)}/fixture/barrel`;
  const barrel = `${directory}/index.ts`;
  const inventory = `${testDirectory}/analysis-core/public-export-inventory.node.spec.ts`;
  const before = "export {GPUDistanceField} from './leaf';";
  const after = "export type {GPUDistanceField} from './leaf';";
  const rules = readSelectionRules(fileURLToPath(new URL('../../../../', import.meta.url)));
  const {root, load, select} = await fixture(
    {
      [barrel]: before,
      [`${directory}/leaf.ts`]: 'export class GPUDistanceField {}',
      [inventory]: 'export {};'
    },
    {cached: true}
  );

  write(root, barrel, `${before}\n`);
  const contentGraph = await load([barrel]);
  expect(contentGraph.exportsChanged?.(barrel)).toBe(false);
  const contentPlan = select([modify(barrel)], {graph: contentGraph, rules});
  expect(contentPlan.deferredStructure).toContain(inventory);

  const previousExportNames = listExportNames(before, barrel);
  expect(listExportNames(after, barrel)).toEqual(previousExportNames);
  expect(
    equalExportSignatures(listExportSignature(before, barrel), listExportSignature(after, barrel))
  ).toBe(false);
  write(root, barrel, after);
  const graph = await load([barrel]);
  expect(graph.exportsChanged?.(barrel)).toBe(true);
  expect(graph.previousExportNames?.(barrel)).toEqual(previousExportNames);
  const plan = select([{...modify(barrel), previousExportNames}], {graph, rules});
  expect(plan.tier).toBe('focused');
  expect(plan.node).toContain(inventory);
  expect(plan.deferredStructure).not.toContain(inventory);
});

it.each([
  ["export {X} from './leaf';", "export {type X} from './leaf';"],
  ["export * from './leaf';", "export type * from './leaf';"],
  ["export * as X from './leaf';", "export type * as X from './leaf';"],
  ['class X {} export {X};', 'class X {} export type {X};'],
  ['export class X {}', 'export interface X {}'],
  ["import {X} from './leaf'; export {X};", "import type {X} from './leaf'; export {X};"]
])('detects type-only export changes from %s to %s', (before, after) => {
  expect(listExportNames(before, base)).toEqual(listExportNames(after, base));
  expect(
    equalExportSignatures(listExportSignature(before, base), listExportSignature(after, base))
  ).toBe(false);
});

it('classifies narrower prefixes and globs by coverage including glob exclusions', async () => {
  const target = 'docs/large/item-0.md';
  const contents = Object.fromEntries(
    Array.from({length: 100}, (_, index) => [`docs/large/item-${index}.md`, 'fixture'])
  );
  const {graph, select} = await fixture({
    ...contents,
    [first]: "readdirSync('docs/large');",
    [second]: "import.meta.glob('/docs/large/*.md');",
    [third]: "import.meta.glob(['/docs/large/*.md', '!/docs/large/item-99.md']);"
  });
  expect(graph.watchersOf(target, {kind: 'structure'})).toEqual(new Set([first, second]));
  expect(graph.watchersOf(target, {kind: 'specific'})).toEqual(new Set([third]));
  const plan = select([{...modify(target), exportsChanged: false}]);
  expect(plan.node).toEqual([first, second, third]);
  expect(plan.deferredStructure).toEqual([]);
});

it('defers broad test-tree watches for content-only specs and helpers', async () => {
  const helper = `${testDirectory}/data-helper.ts`;
  const {select} = await fixture({
    [helper]: 'export const data = 1;',
    [first]: "import {data} from './data-helper';",
    [second]: "readdirSync('modules/analysis/test');"
  });
  for (const path of [first, helper]) {
    const change = {...modify(path), exportsChanged: false};
    const focused = select([change]);
    expect(focused.node).toEqual([first]);
    expect(focused.deferredStructure).toEqual([second]);
    expect(select([change], {tier: 'static'}).deferredStructure).toEqual([second]);
    expect(select([change], {tier: 'affected'}).node).toEqual([first, second]);
    expect(select([{...change, exportsChanged: true}]).node).toEqual([first, second]);
  }
  expect(select([{path: first, status: 'A'}]).node).toEqual([first, second]);
});

it('limits watcher routes across trees while preserving import routes and typecheck boundaries', async () => {
  const script = 'scripts/helper.ts';
  const website = 'website/src/adapter.ts';
  const example = 'examples/demo.ts';
  const helper = `${testDirectory}/local-helper.ts`;
  const {select} = await fixture({
    [base]: 'export const leaf = 1;',
    [script]:
      "import '../modules/analysis/src/leaf'; readFileSync('modules/analysis/src/leaf.ts');",
    [website]: "import '../../modules/analysis/src/leaf';",
    [example]: "import.meta.glob('/modules/analysis/src/leaf.ts');",
    [helper]: "readFileSync('../src/leaf.ts');",
    [first]: "import '../../../scripts/helper';",
    [second]: "import '../../../website/src/adapter';",
    [third]: "import './local-helper';",
    [distant]: "import '../../../examples/demo';"
  });
  const sourceEdit = {...modify(base), exportsChanged: false};
  const focused = select([sourceEdit]);
  expect(focused.node).toEqual([first, second, third]);
  expect(focused.headless).toEqual([]);
  expect(focused.deferredStructure).toEqual([distant]);
  expect(focused.typecheckRoots).toEqual([base, first, second, third]);
  expect(focused.explanations[first]).toContain(`${base} <- ${script} <- ${first}`);
  expect(
    focused.explanations[distant]?.some(reason =>
      reason.startsWith('deferred tree boundary: examples/')
    )
  ).toBe(true);
  const staticPlan = select([sourceEdit], {tier: 'static'});
  expect(staticPlan.typecheckRoots).toEqual([base]);
  expect(staticPlan.deferredStructure).toEqual([distant]);
  expect(select([sourceEdit, modify(example)]).headless).toEqual([distant]);
  expect(select([sourceEdit], {tier: 'affected'}).headless).toEqual([distant]);
});

it('selects named consumers of leaf and each changed or deleted forwarding barrel', async () => {
  const middle = 'scripts/barrel.ts';
  const barrel = 'modules/analysis/src/index.ts';
  const {root, load, select} = await fixture({
    [base]: 'export const a = 1;',
    [middle]: "export {a as b} from '../modules/analysis/src/leaf';",
    [barrel]: "export * from '../../../scripts/barrel'; export {c} from './another';",
    'modules/analysis/src/another.ts': 'export const c = 1;',
    [first]: "import {b} from '../src/index';",
    [second]: "import {c} from '../src/index';"
  });
  for (const tier of ['focused', 'affected'] as const) {
    expect(select([{...modify(base), exportsChanged: false}], {tier}).node).toEqual([first]);
    expect(select([{...modify(middle), exportsChanged: false}], {tier}).node).toEqual([first]);
    expect(select([modify(barrel)], {tier}).node).toEqual([first, second]);
  }
  expect(select([modify(barrel)], {tier: 'static'}).typecheckRoots).toContain(first);
  rmSync(join(root, middle));
  const graph = await load();
  expect(select([{path: middle, status: 'D'}], {graph}).node).toContain(first);
  expect(
    select([{path: 'scripts/replacement.ts', status: 'R', previousPath: middle}], {graph}).node
  ).toContain(first);
});

it('keeps whole-namespace barrel edges for tests but scopes typecheck to named and direct imports', async () => {
  const barrel = 'modules/analysis/src/barrel.ts';
  const namespaceHelper = `${testDirectory}/namespace-helper.ts`;
  const namedHelper = `${testDirectory}/named-helper.ts`;
  const directHelper = `${testDirectory}/direct-helper.ts`;
  const {select} = await fixture({
    [base]: 'export const leaf = 1;',
    [barrel]: "export {leaf} from './leaf';",
    [namespaceHelper]: "import * as barrel from '../src/barrel';",
    [namedHelper]: "import {leaf} from '../src/barrel';",
    [directHelper]: "import * as direct from '../src/leaf';",
    [first]: "import './namespace-helper';"
  });
  const result = select([{...modify(base), exportsChanged: false}]);
  expect(result.node).toEqual([first]);
  expect(result.typecheckRoots).toEqual([base, directHelper, first, namedHelper]);
  expect(select([modify(base)], {tier: 'affected'}).typecheckRoots).toContain(namespaceHelper);
});

it('applies rule triggers to specs, checks and steps using structural status and parsed WGSL', async () => {
  const shader = 'modules/analysis/src/kernel.ts';
  const {graph, select} = await fixture({
    [base]: 'export const value = 1;',
    [shader]: 'export const kernel = `@compute @workgroup_size(1) fn main() {}`;',
    [first]: 'export {};',
    [second]: 'export {};',
    [third]: 'export {};'
  });
  const glob = ['modules/analysis/src/**'];
  const rules: SelectionRules = {
    ...emptyRules,
    rules: [
      {glob, when: 'always', specs: [first], steps: ['build'], reason: 'fixture guard'},
      {
        glob,
        when: 'structural',
        specs: [second],
        checks: ['check-upstream-first'],
        reason: 'tree audit'
      },
      {
        glob,
        when: 'wgsl',
        specs: [third],
        checks: ['check-contributor-contract'],
        reason: 'shader audit'
      }
    ]
  };
  expect(graph.files.get(base)?.containsWgsl).toBe(false);
  expect(graph.files.get(shader)?.containsWgsl).toBe(true);
  const contentEdit = {...modify(base), exportsChanged: false};
  const focused = select([contentEdit], {rules});
  expect(focused.node).toEqual([first]);
  expect(focused.deferredStructure).toEqual([second, third]);
  expect(focused.checks).toEqual([]);
  expect(focused.steps).toEqual(['build']);
  expect(focused.explanations[second]).toContain(
    `deferred structure rule: tree audit (content-only change of ${base}; runs at affected)`
  );
  expect(focused.explanations[third]).toContain(
    `deferred WGSL rule: shader audit: ${base} (changed file has no WGSL)`
  );

  const shaderEdit = {...modify(shader), exportsChanged: false};
  const withShader = select([shaderEdit], {rules});
  expect(withShader.node).toEqual([first, third]);
  expect(withShader.deferredStructure).toEqual([second]);
  expect(withShader.checks).toEqual(['check-contributor-contract']);
  const staticPlan = select([shaderEdit], {rules, tier: 'static'});
  expect(staticPlan.node).toEqual([]);
  expect(staticPlan.deferredStructure).toEqual([second]);
  expect(staticPlan.checks).toEqual(['check-contributor-contract']);
  expect(staticPlan.steps).toEqual(['build']);

  const structuralChanges: Change[] = [
    {path: base, status: 'A'},
    {path: base, status: 'D'},
    {path: shader, status: 'R', previousPath: base},
    {...modify(base), exportsChanged: true},
    modify(base)
  ];
  for (const change of structuralChanges) {
    const plan = select([change], {rules});
    expect(plan.node, change.status).toEqual([first, second, third]);
    expect(plan.checks).toEqual(['check-contributor-contract', 'check-upstream-first']);
    expect(plan.deferredStructure).toEqual([]);
  }
  const affected = select([contentEdit], {rules, tier: 'affected'});
  expect(affected.node).toEqual([first, second, third]);
  expect(affected.checks).toEqual(['check-contributor-contract', 'check-upstream-first']);
  expect(affected.deferredStructure).toEqual([]);
});

it('applies slow filtering to selected rules and separates structure-only deferrals', async () => {
  const {select} = await fixture({
    [base]: 'export {};',
    [first]: 'export {};',
    [second]: "import '../src/leaf';",
    [third]: 'export {};'
  });
  const rules: SelectionRules = {
    ...emptyRules,
    rules: [
      {glob: [base], when: 'always', specs: [first], reason: 'selected rule'},
      {glob: [base], when: 'structural', specs: [first, second, third], reason: 'tree audit'}
    ]
  };
  const slowFiles = new Set([first, second, third]);
  const contentEdit = {...modify(base), exportsChanged: false};
  const focused = select([contentEdit], {rules, slowFiles});
  expect(focused.node).toEqual([]);
  expect(focused.deferredSlow).toEqual([first, second]);
  expect(focused.deferredStructure).toEqual([third]);
  expect(select([contentEdit, modify(third)], {rules, slowFiles}).node).toEqual([third]);
  expect(select([contentEdit], {rules, slowFiles, tier: 'affected'}).node).toEqual([
    first,
    second,
    third
  ]);
});

it('seeds imports and watches when only the consuming specs were parsed', async () => {
  const {select, graph} = await fixture(
    {
      [base]: 'export {};',
      [first]: "import '../src/leaf';",
      [second]: "readFileSync('../src/leaf.ts');"
    },
    {files: [first, second]}
  );
  expect(graph.files.has(base)).toBe(false);
  expect(select([modify(base)]).node).toEqual([first, second]);
  expect(select([modify(base)], {tier: 'static'}).typecheckRoots).toEqual([first]);
});

it('ignores only paths with no import, watch, rule or deletion candidate', async () => {
  const imported = 'docs/imported.json';
  const watched = 'docs/watched.json';
  const ruled = 'docs/ruled.json';
  const deleted = 'docs/deleted.json';
  const unrelated = 'docs/unrelated.json';
  const {select} = await fixture({
    [imported]: '{}',
    [watched]: '{}',
    [ruled]: '{}',
    [unrelated]: '{}',
    [first]: "import '/docs/imported.json';",
    [second]: "readFileSync('docs/watched.json');",
    [third]: "import '/docs/deleted.json';",
    [distant]: 'export {};'
  });
  const rules: SelectionRules = {
    ...emptyRules,
    ignore: ['docs/**'],
    rules: [{glob: [ruled], specs: [distant], reason: 'fixture'}]
  };
  const result = select(
    [...[imported, watched, ruled, unrelated].map(modify), {path: deleted, status: 'D'}],
    {rules}
  );
  expect(result.node).toEqual([first, second, third]);
  expect(result.headless).toEqual([distant]);
  expect(result.reasons.filter(reason => reason.startsWith('Ignored:'))).toEqual([
    `Ignored: ${unrelated}`
  ]);
});

it('resolves same-file const paths and Vitest actual and mock imports', async () => {
  const asset = 'modules/analysis/src/asset.json';
  const moduleNames = [first, second, third, distant];
  const {graph, select} = await fixture({
    [base]: 'export const value = 1;',
    [asset]: '{}',
    [first]: "const NAME = '../src/leaf' as const; void import(NAME);",
    [second]: "function load() { const NAME = '../src/leaf'; return require(NAME); }",
    [third]:
      "const NAME = '../src/asset.json'; new URL(NAME, import.meta.url); readFileSync(NAME);",
    [distant]:
      "vi.importActual('../src/leaf'); vi.importMock('../src/leaf'); vi.mock('../src/leaf', {});"
  });
  expect(graph.importersOf(base)).toEqual(new Set([first, second, distant]));
  expect(graph.files.get(distant)?.imports.map(({specifier}) => specifier)).toEqual(
    Array(3).fill('../src/leaf')
  );
  expect(graph.importersOf(asset)).toEqual(new Set([third]));
  expect(graph.watchersOf(asset)).toEqual(new Set([third]));
  const result = select([modify(base), modify(asset)]);
  expect([...result.node, ...result.headless]).toEqual(moduleNames);
});

it('retains exact declaration references for changed and removed targets', async () => {
  const declaration = 'website/src/env.d.ts';
  const {root, graph, load, select} = await fixture({
    [declaration]: 'declare type Environment = string;',
    [first]: '/// <reference path="../../../website/src/env.d.ts" />\nexport {};'
  });
  expect(graph.files.has(declaration)).toBe(false);
  expect(graph.importersOf(declaration)).toEqual(new Set([first]));
  expect(select([modify(declaration)]).typecheckRoots).toEqual([first]);
  rmSync(join(root, declaration));
  const postDeletion = await load();
  expect(postDeletion.deletedImportersOf?.(declaration)).toEqual(new Set([first]));
  expect(select([{path: declaration, status: 'D'}], {graph: postDeletion}).node).toEqual([first]);
});

it('preserves an outranked deleted module and missing directory intent', async () => {
  const deleted = 'modules/analysis/src/value.ts';
  const fallback = 'modules/analysis/src/value/index.ts';
  const {graph, select} = await fixture({
    [fallback]: 'export const value = 1;',
    [first]: "import {value} from '../src/value';",
    [second]: "readdirSync('docs/oracles');",
    [third]: "fs.promises.readdir('docs/promises'); opendir('docs/open');"
  });
  expect(graph.unresolved).toEqual([]);
  expect(graph.deletedImportersOf?.(deleted)).toEqual(new Set([first]));
  expect(select([{path: deleted, status: 'D'}]).node).toEqual([first]);
  expect(select([modify(fallback)]).node).toEqual([first]);
  for (const [directory, spec] of [
    ['docs/oracles', second],
    ['docs/promises', third],
    ['docs/open', third]
  ]) {
    const path = directory + '/missing.json';
    expect(graph.watchersOf(path)).toContain(spec);
    expect(select([{path, status: 'D'}]).node).toEqual([spec]);
  }
});

it('uses TypeScript alias prefix precedence and retains TypeScript and Vite resolution targets', async () => {
  const folder = 'modules/analysis/src';
  const {graph} = await fixture({
    'tsconfig.test.json': JSON.stringify({
      compilerOptions: {
        paths: {
          '@/*-feature-long': ['./modules/analysis/src/wrong.ts'],
          '@/components/*': ['./modules/analysis/src/right.ts']
        }
      }
    }),
    [`${folder}/right.ts`]: 'export {};',
    [`${folder}/wrong.ts`]: 'export {};',
    [`${folder}/choice.ts`]: 'export {};',
    [`${folder}/choice.js`]: 'export {};',
    [`${folder}/from-js.tsx`]: 'export {};',
    [`${folder}/from-jsx.tsx`]: 'export {};',
    [`${folder}/from-mjs.mts`]: 'export {};',
    [`${folder}/from-cjs.cts`]: 'export {};',
    [first]: "import '@/components/foo-feature-long';",
    [second]: "import '../src/choice';",
    [third]:
      "import '../src/from-js.js'; import '../src/from-jsx.jsx'; import '../src/from-mjs.mjs'; import '../src/from-cjs.cjs';"
  });
  expect(graph.unresolved).toEqual([]);
  expect(graph.importersOf(`${folder}/right.ts`)).toEqual(new Set([first]));
  expect(graph.importersOf(`${folder}/wrong.ts`).size).toBe(0);
  for (const file of ['choice.ts', 'choice.js']) {
    expect(graph.importersOf(`${folder}/${file}`)).toEqual(new Set([second]));
  }
  for (const file of ['from-js.tsx', 'from-jsx.tsx', 'from-mjs.mts', 'from-cjs.cts']) {
    expect(graph.importersOf(`${folder}/${file}`)).toEqual(new Set([third]));
  }
});

it('canonicalizes workspace exports, symlinks and case aliases to the source spelling', async () => {
  const target = 'modules/analysis/src/probes/codec.ts';
  const typeTarget = 'modules/analysis/src/probes/source-types.ts';
  const upper = 'modules/analysis/src/PROBES/codec.ts';
  const {root, load} = await fixture({
    [target]: 'export const value = 1;',
    [typeTarget]: 'export type Value = number;',
    'modules/analysis/package.json': JSON.stringify({
      name: '@luma-contributors/analysis',
      exports: {
        './special': {types: './dist/probes/source-types.d.ts', import: './dist/probes/codec.js'}
      }
    }),
    [first]: "import {value} from '@luma-contributors/analysis/special';",
    [second]:
      "import {value} from '../../../node_modules/@luma-contributors/analysis/src/probes/codec';",
    [third]: "import {value} from '../src/PROBES/codec';"
  });
  const scopeDirectory = join(root, 'node_modules', '@luma-contributors');
  mkdirSync(scopeDirectory, {recursive: true});
  symlinkSync(join(root, 'modules', 'analysis'), join(scopeDirectory, 'analysis'), 'dir');
  const graph = await load();
  const expected = existsSync(join(root, upper)) ? [first, second, third] : [first, second];
  expect(graph.importersOf(target)).toEqual(new Set(expected));
  expect(graph.importersOf(typeTarget)).toEqual(new Set([first]));
  expect(graph.importersOf(upper).size).toBe(0);
  expect(
    graph.canonicalPath?.('node_modules/@luma-contributors/analysis/src/probes/codec.ts')
  ).toBe(target);
});

it('honors glob bases and character classes and harvests glob-imported helpers', async () => {
  const data = `${testDirectory}/data/one.json`;
  const sibling = `${testDirectory}/one.json`;
  const files = `${testDirectory}/files`;
  const {graph, select} = await fixture({
    [data]: '{}',
    [sibling]: '{}',
    [`${files}/run1.ts`]: 'export {};',
    [`${files}/run3.ts`]: 'export {};',
    'docs/data.txt': '',
    'scripts/probes/helper.mjs': "readFileSync('docs/data.txt');",
    [first]: "import.meta.glob('./*.json', {base: './data', eager: true});",
    [second]: "import.meta.glob('./files/run[12].ts');",
    [third]: "import.meta.glob('/scripts/probes/*.mjs', {eager: true});"
  });
  expect(graph.watchersOf(data)).toEqual(new Set([first]));
  expect(graph.watchersOf(sibling).size).toBe(0);
  expect(graph.watchersOf(`${files}/run1.ts`)).toEqual(new Set([second]));
  expect(graph.watchersOf(`${files}/run2.ts`)).toEqual(new Set([second]));
  expect(graph.watchersOf(`${files}/run3.ts`).size).toBe(0);
  expect(graph.watchersOf('docs/data.txt')).toEqual(new Set(['scripts/probes/helper.mjs']));
  expect(select([modify('docs/data.txt')], {tier: 'affected'}).node).toEqual([third]);
});

it('keeps CommonJS star targets as origins for unknown names', async () => {
  const legacy = 'modules/analysis/src/legacy.cjs';
  const legacyJavaScript = 'modules/analysis/src/legacy.js';
  const {select} = await fixture({
    [legacy]: 'exports.x = 2;',
    [legacyJavaScript]: 'module.exports.x = 1;',
    'modules/analysis/src/wrapper.ts': "export * from './legacy.cjs';",
    'modules/analysis/src/js-wrapper.ts': "export * from './legacy.js';",
    [first]: "import {x} from '../src/wrapper';",
    [second]: "import {x} from '../src/js-wrapper';"
  });
  expect(select([modify(legacy)]).node).toEqual([first]);
  expect(select([modify(legacyJavaScript)]).node).toEqual([second]);
});

it('resolves bare relative URL operands and repository-rooted Vite imports', async () => {
  const helper = 'modules/analysis/src/helper.ts';
  const {select, graph} = await fixture({
    [base]: 'export {};',
    [helper]: "new URL('leaf.ts', import.meta.url);",
    [first]: "import '../src/helper';",
    [second]: "void import('/modules/analysis/src/leaf.ts');"
  });
  expect(graph.unresolved).toEqual([]);
  expect(select([modify(base)]).node).toEqual([first, second]);
});

it('treats raw and URL module reads as byte dependencies on the barrel alone', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const rawSpecs = Array.from(
    {length: 40},
    (_, index) => `${testDirectory}/raw-${index}.node.spec.ts`
  ).sort();
  const {select} = await fixture({
    [base]: 'export const leaf = 1;',
    [barrel]: "export {leaf} from './leaf';",
    ...Object.fromEntries(
      rawSpecs.map(path => [path, "import contents from '../src/index.ts?raw';"])
    ),
    'modules/analysis/src/raw-wrapper.ts': "export * as raw from './index.ts?raw';",
    [first]: "import {raw} from '../src/raw-wrapper';",
    [distant]: "import url from '../src/index.ts?url';"
  });
  const leaf = select([modify(base)], {tier: 'affected'});
  expect(leaf.node).toEqual([]);
  expect(leaf.headless).toEqual([]);
  const changed = select([modify(barrel)]);
  expect(changed.node).toEqual([first, ...rawSpecs]);
  expect(changed.headless).toEqual([distant]);
});

it('content-hashes changed inputs even when file size and mtime are unchanged', async () => {
  const replacement = 'modules/analysis/src/next.ts';
  const {root, load, select} = await fixture(
    {
      [base]: 'export {};',
      [replacement]: 'export {};',
      [first]: "import '../src/leaf';"
    },
    {cached: true}
  );
  const timestamp = new Date('2026-11-20T12:00:00Z');
  utimesSync(join(root, first), timestamp, timestamp);
  await load();
  write(root, first, "import '../src/next';");
  utimesSync(join(root, first), timestamp, timestamp);
  const graph = await load([first]);
  expect(graph.stats.parsed).toBe(1);
  expect(select([modify(base)], {graph}).node).toEqual([]);
  expect(select([modify(replacement)], {graph}).node).toEqual([first]);
});

it('keeps changed specs over budgets and estimates unknown headless times', async () => {
  const optional = `${testDirectory}/optional.spec.ts`;
  const {select} = await fixture({
    [base]: 'export {};',
    [first]: "import '../src/leaf';",
    [second]: 'export {};',
    [distant]: "import '../src/leaf';",
    [optional]: "import '../src/leaf';"
  });
  const budget = {
    maxNode: 0,
    maxHeadless: 0,
    headlessSeconds: 1,
    durations: new Map([[distant, 7]])
  };
  const changed = select([modify(base), modify(first), modify(distant)], {budget});
  expect(changed.node).toEqual([first]);
  expect(changed.headless).toEqual([distant]);
  expect(changed.dropped).toEqual([optional]);
  expect(changed.reasons).toContain(
    'Headless duration unknown for 1 spec; estimated 7 seconds each'
  );

  const estimate = select([modify(base)], {
    budget: {
      headlessSeconds: 10,
      durations: new Map([
        [distant, 6],
        [`${testDirectory}/past.spec.ts`, 4]
      ])
    }
  });
  expect(estimate.headless).toEqual([distant]);
  expect(estimate.dropped).toEqual([optional]);
  expect(estimate.reasons).toContain(
    'Headless duration unknown for 1 spec; estimated 5 seconds each'
  );

  const unknown = select([modify(base)], {budget: {headlessSeconds: 0}});
  expect(unknown.headless).toEqual([distant, optional]);
  expect(unknown.reasons).toContain(
    'Headless duration unknown for 2 specs; estimated 0 seconds each'
  );
});

it('keeps structural consumers after a forwarding target stops exporting its names', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const {root, load, select} = await fixture({
    [base]: 'export const value = 1;',
    [barrel]: "export * from './leaf';",
    [first]: "import {value} from '../src/index';"
  });
  write(root, base, 'export {};');
  const graph = await load();
  const changed = [{...modify(base), exportsChanged: true}];
  expect(select(changed, {graph}).node).toEqual([first]);
  expect(select(changed, {graph, tier: 'affected'}).node).toEqual([first]);
  expect(select(changed, {graph, tier: 'static'}).typecheckRoots).toContain(barrel);
});

it('follows old exports through stars and includes every consumer of the broken named barrel', async () => {
  const middle = 'modules/analysis/src/middle.ts';
  const barrel = 'modules/analysis/src/index.ts';
  const sibling = 'modules/analysis/src/sibling.ts';
  const {select} = await fixture({
    [base]: 'export const current = 1;',
    [middle]: "export * from './leaf'; export * from './sibling';",
    [sibling]: 'export const sibling = 1;',
    'modules/analysis/src/old-surface.ts': 'export const old = 1;',
    [barrel]: "export {old as renamed, sibling} from './middle';",
    [first]: "import {renamed} from '../src/index';",
    [second]: "import {sibling} from '../src/index';",
    [third]: "import {alreadyMissing} from '../src/leaf';"
  });
  for (const previousExportNames of [['old'], ['*:./old-surface'], undefined]) {
    const changed = [{...modify(base), exportsChanged: true, previousExportNames}];
    expect(select(changed).node).toEqual([first, second, third]);
    expect(select(changed, {tier: 'affected'}).node).toEqual([first, second, third]);
  }
});

it('selects direct importers and every consumer of a star barrel with a deleted target', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const {select} = await fixture({
    [barrel]: "export * from './leaf'; export * from './sibling';",
    'modules/analysis/src/sibling.ts': 'export const shared = 1; export const unrelated = 1;',
    [first]: "import {shared} from '../src/index';",
    [second]: "import {unrelated} from '../src/index';",
    [third]: "import {shared} from '../src/leaf';"
  });
  expect(select([{path: base, status: 'D'}]).node).toEqual([first, second, third]);
});

it('recovers old forwarding names from the parse cache', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const {root, load, select} = await fixture(
    {
      [base]: 'export const old = 1;',
      [barrel]: "export * from './leaf'; export {unrelated} from './sibling';",
      'modules/analysis/src/sibling.ts': 'export const unrelated = 1;',
      [first]: "import {old} from '../src/index';",
      [second]: "import {unrelated} from '../src/index';",
      [third]: "import {otherMissing} from '../src/index';"
    },
    {cached: true}
  );
  write(root, base, 'export {};');
  const graph = await load([base]);
  expect(select([modify(base)], {graph}).node).toEqual([first]);
});

it('expands historical stars against cached targets and keeps fallback without history', async () => {
  const origin = 'modules/analysis/src/origin.ts';
  const barrel = 'modules/analysis/src/index.ts';
  const sources = {
    [base]: "export * from './origin';",
    [origin]: 'export const gone = 1;',
    [barrel]: "export * from './leaf';",
    [first]: "import {gone} from '../src/index';",
    [second]: "import {unrelatedMissing} from '../src/index';"
  };
  for (const cached of [true, false]) {
    const {root, load, select} = await fixture(sources, {cached});
    write(root, base, 'export {};');
    write(root, origin, 'export const added = 1;');
    const graph = await load([base, origin]);
    const changed: Change[] = [
      {path: base, status: 'M', exportsChanged: true, previousExportNames: ['*:./origin']},
      {path: origin, status: 'M', exportsChanged: true}
    ];
    for (const tier of ['focused', 'affected'] as const) {
      const result = select(changed, {graph, tier});
      expect(result.node).toContain(first);
      if (cached) expect(result.node).not.toContain(second);
    }
  }
});

it('uses caller export names when a warm cache thinks the latest edit was content-only', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const {root, load, select} = await fixture(
    {
      [base]: 'export const gone = 1;',
      [barrel]: "export * from './leaf';",
      [first]: "import {gone} from '../src/index';"
    },
    {cached: true}
  );
  write(root, base, 'export const kept = 1;');
  const previous = await load([base]);
  expect(previous.exportsChanged?.(base)).toBe(true);
  expect(
    select([{path: base, status: 'M', previousExportNames: ['kept']}], {graph: previous}).node
  ).toEqual([]);
  write(root, base, 'export const kept = 2;');
  const graph = await load([base]);
  expect(graph.exportsChanged?.(base)).toBe(false);
  const changed: Change[] = [{path: base, status: 'M', previousExportNames: ['gone']}];
  expect(select(changed, {graph}).node).toEqual([first]);
});

it('reaches the broken re-exporting spec itself and all its consumers', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const {select} = await fixture({
    [base]: 'export {};',
    [barrel]: "export * from './leaf';",
    [first]: "export {gone as exposed} from '../src/index'; export const unrelated = 1;",
    [second]: "import {exposed} from './first.node.spec';",
    [third]: "import {unrelated} from './first.node.spec';"
  });
  const changed: Change[] = [
    {path: base, status: 'M', previousExportNames: ['gone'], exportsChanged: true}
  ];
  for (const tier of ['focused', 'affected'] as const) {
    const result = select(changed, {tier});
    expect(result.node).toEqual([first, second, third]);
    expect(result.typecheckRoots).toContain(first);
  }
});

it('follows a broken named re-export through every module that links to the barrel', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const middle = 'modules/analysis/src/middle.ts';
  const facade = 'modules/analysis/src/facade.ts';
  const {select} = await fixture({
    [base]: 'export {};',
    [barrel]: "export {gone} from './leaf'; export const kept = 1;",
    [middle]: "import {kept} from './index'; export const intermediate = kept;",
    [facade]: "export * from './middle'; export const other = 1;",
    [first]: "import {kept} from '../src/index';",
    [second]: "import {other} from '../src/facade';"
  });
  const changed: Change[] = [
    {path: base, status: 'M', previousExportNames: ['gone'], exportsChanged: true}
  ];
  for (const tier of ['focused', 'affected'] as const) {
    const result = select(changed, {tier});
    expect(result.node).toEqual([first, second]);
    expect(result.explanations[second]).toContain(
      `${base} <- ${barrel} <- ${middle} <- ${facade} <- ${second}`
    );
  }
});

it.each([
  "export * from './leaf';",
  "export * as ns from './leaf';",
  "export {gone} from './leaf';",
  "import * as leaf from './leaf'; console.log(leaf);",
  "import './leaf';"
])('follows every runtime consumer after deleting the target of %s', async statement => {
  const barrel = 'modules/analysis/src/index.ts';
  const facade = 'modules/analysis/src/facade.ts';
  const {root, load, select} = await fixture({
    [base]: 'export const gone = 1;',
    [barrel]: `${statement} export const kept = 1;`,
    [facade]: "export {kept} from './index'; export const other = 1;",
    [first]: "import {kept} from '../src/index';",
    [second]: "import {other} from '../src/facade';"
  });
  rmSync(join(root, base));
  const graph = await load([base]);
  const changed: Change[] = [{path: base, status: 'D', previousExportNames: ['gone']}];
  for (const tier of ['focused', 'affected'] as const) {
    const result = select(changed, {graph, tier});
    expect(result.node).toEqual([first, second]);
    expect(result.explanations[second]).toContain(`${base} <- ${barrel} <- ${facade} <- ${second}`);
  }
});

it('follows runtime consumers of a barrel whose JSON import target was renamed', async () => {
  const previousPath = 'modules/analysis/src/data.json';
  const path = 'modules/analysis/src/renamed.json';
  const barrel = 'modules/analysis/src/index.ts';
  const facade = 'modules/analysis/src/facade.ts';
  const {select} = await fixture({
    [path]: '{}',
    [barrel]: "export * as data from './data.json'; export const kept = 1;",
    [facade]: "export {kept} from './index'; export const other = 1;",
    [first]: "import {other} from '../src/facade';"
  });
  for (const tier of ['focused', 'affected'] as const) {
    const result = select([{path, previousPath, status: 'R'}], {tier});
    expect(result.node).toEqual([first]);
    expect(result.explanations[first]).toContain(
      `${previousPath} <- ${barrel} <- ${facade} <- ${first}`
    );
  }
});

it('preserves a resolvable star barrel when its deleted target has a fallback', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const {select} = await fixture({
    'modules/analysis/src/leaf/index.ts': 'export const value = 2;',
    [barrel]: "export * from './leaf'; export const kept = 1;",
    [first]: "import {value} from '../src/index';",
    [second]: "import {kept} from '../src/index';"
  });
  const changed: Change[] = [{path: base, status: 'D', previousExportNames: ['value']}];
  expect(select(changed, {tier: 'affected'}).node).toEqual([first]);
});

it('follows eager glob consumers of a broken module and their runtime importers', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const helper = `${testDirectory}/helper.ts`;
  const {graph, select} = await fixture({
    [base]: 'export {};',
    [barrel]: "export {gone} from './leaf'; export const kept = 1;",
    [helper]: "import.meta.glob('../src/ind*.ts', {eager: true}); export const kept = 1;",
    [first]: "import.meta.glob('../src/index.ts', {eager: true});",
    [second]: "import {kept} from './helper';",
    [third]: "import.meta.glob('../src/index.ts', {eager: true, query: '?raw'});"
  });
  expect(graph.watchersOf(barrel)).toEqual(new Set([first, third, helper]));
  const changed: Change[] = [
    {path: base, status: 'M', previousExportNames: ['gone'], exportsChanged: true}
  ];
  for (const tier of ['focused', 'affected'] as const) {
    const result = select(changed, {tier});
    expect(result.node).toEqual([first, second]);
    expect(result.explanations[first]).toContain(`${base} <- ${barrel} <- ${first}`);
    expect(result.explanations[second]).toContain(`${base} <- ${barrel} <- ${helper} <- ${second}`);
  }
});

it('keeps a missing star export precise', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const {select} = await fixture({
    [base]: 'export {};',
    [barrel]: "export * from './leaf'; export const kept = 1;",
    [first]: "import {gone} from '../src/index';",
    [second]: "import {kept} from '../src/index';"
  });
  const changed: Change[] = [
    {path: base, status: 'M', previousExportNames: ['gone'], exportsChanged: true}
  ];
  for (const tier of ['focused', 'affected'] as const) {
    expect(select(changed, {tier}).node).toEqual([first]);
  }
});

it.each([
  ['default', "import gone from './leaf';"],
  ['gone', "import available, {gone} from './leaf';"]
])('includes consumers of a module importing a removed %s binding', async (binding, statement) => {
  const importer = 'modules/analysis/src/importer.ts';
  const {select} = await fixture({
    [base]: binding === 'default' ? 'export {};' : 'export default 0;',
    [importer]: `${statement} export const kept = 1;`,
    [first]: "import {kept} from '../src/importer';"
  });
  const changed: Change[] = [
    {path: base, status: 'M', previousExportNames: [binding], exportsChanged: true}
  ];
  for (const tier of ['focused', 'affected'] as const) {
    expect(select(changed, {tier}).explanations[first]).toContain(
      `${base} <- ${importer} <- ${first}`
    );
  }
});

it('keeps a broken forwarding module’s ordinary import route ahead of watch deferral', async () => {
  const forwarding = 'modules/analysis/src/forwarding.mjs';
  const watcher = `${testDirectory}/watcher.ts`;
  const helper = `${testDirectory}/watch-helper.ts`;
  for (const withWatch of [false, true]) {
    const {root, load, select} = await fixture({
      [base]: 'export {};',
      [forwarding]: "import {gone} from './leaf'; export {kept} from './good';",
      'modules/analysis/src/good.ts': 'export const kept = 1;',
      ...(withWatch
        ? {
            [watcher]: "readdirSync('modules/analysis/src');",
            [helper]: "import './watcher';"
          }
        : {}),
      [first]:
        "import {kept} from '../src/forwarding.mjs';" +
        (withWatch ? "import './watch-helper';" : '')
    });
    const changed: Change[] = [
      {path: base, status: 'M', previousExportNames: ['gone'], exportsChanged: true}
    ];
    for (const tier of ['focused', 'affected'] as const) {
      const result = select(changed, {tier});
      expect(result.node).toEqual([first]);
      expect(result.deferredStructure).not.toContain(first);
      expect(result.explanations[first]).toContain(`${base} <- ${forwarding} <- ${first}`);
    }
    rmSync(join(root, base));
    const graph = await load();
    expect(select([{path: base, status: 'D'}], {graph}).node).toEqual([first]);
  }
});

it('detects a broken ordinary import through a stale named re-export', async () => {
  const alias = 'modules/analysis/src/alias.ts';
  const forwarding = 'modules/analysis/src/forwarding.mjs';
  const {select} = await fixture({
    [base]: 'export {};',
    [alias]: "export {gone as renamed} from './leaf';",
    [forwarding]: "import {renamed} from './alias'; export {kept} from './good';",
    'modules/analysis/src/good.ts': 'export const kept = 1;',
    [first]: "import {kept} from '../src/forwarding.mjs';"
  });
  const changed: Change[] = [
    {path: base, status: 'M', previousExportNames: ['gone'], exportsChanged: true}
  ];
  const result = select(changed, {tier: 'affected'});
  expect(result.node).toEqual([first]);
  expect(result.explanations[first]).toContain(`${base} <- ${alias} <- ${forwarding} <- ${first}`);
});

it('keeps structural inline type roots and explicit cross-tree type dependents', async () => {
  const barrel = 'modules/analysis/src/index.ts';
  const example = 'examples/deck/demo.ts';
  const script = 'scripts/type-reader.ts';
  const website = 'website/src/type-reader.ts';
  const {select} = await fixture({
    [base]: 'export interface Current {}',
    [barrel]: "export * from './leaf';",
    [first]: "export type Missing = typeof import('../src/index').gone;",
    [example]: "export type Value = import('../../modules/analysis/src/leaf').Current;",
    [script]: "export type Value = import('../modules/analysis/src/leaf').Current;",
    [website]: "export type Value = import('../../modules/analysis/src/leaf').Current;"
  });
  const changed: Change[] = [
    {path: base, status: 'M', previousExportNames: ['gone'], exportsChanged: true}
  ];
  for (const tier of ['static', 'focused', 'affected'] as const) {
    const result = select(changed, {tier});
    expect(result.typecheckRoots).toEqual(
      expect.arrayContaining([base, barrel, first, example, script, website])
    );
    expect(result.node).toEqual(tier === 'affected' ? [first] : []);
  }
});

it('keeps inline raw and URL references in typecheck roots without running their specs at focused', async () => {
  const {select} = await fixture({
    [base]: 'export const value = 1;',
    [first]: "export type Source = typeof import('../src/leaf?raw');",
    [second]: "export type Asset = typeof import('../src/leaf?url');"
  });
  for (const tier of ['static', 'focused', 'affected'] as const) {
    const result = select([{...modify(base), exportsChanged: false}], {tier});
    expect(result.typecheckRoots).toEqual([base, first, second]);
    expect(result.node).toEqual(tier === 'affected' ? [first, second] : []);
  }
});

it('keeps the structure depth limit when the changed-file walk rediscovers a glob', async () => {
  const watcher = `${testDirectory}/watcher.ts`;
  const helper = `${testDirectory}/watch-helper.ts`;
  const {select} = await fixture({
    [base]: 'export const value = 1;',
    [watcher]: "export const files = import.meta.glob('/modules/analysis/src/**/*');",
    [helper]: "import './watcher';",
    [first]: "import './watch-helper';"
  });
  const changed = [{...modify(base), exportsChanged: true}];
  const focused = select(changed);
  expect(focused.node).toEqual([]);
  expect(focused.deferredStructure).toEqual([first]);
  expect(select(changed, {tier: 'affected'}).node).toEqual([first]);
});

it('reserves focused Node and headless runs before filling higher-tier budgets', async () => {
  const inlineHeadless = `${testDirectory}/a-early.spec.ts`;
  const fallbackHeadless = `${testDirectory}/z-last.spec.ts`;
  const {select} = await fixture({
    [base]: 'export const value = 1;',
    [first]: "export type Value = typeof import('../src/leaf');",
    [second]: "import '../src/leaf';",
    [distant]: "import '../src/leaf';",
    [inlineHeadless]: "export type Value = typeof import('../src/leaf');",
    [fallbackHeadless]: "export type Value = typeof import('../src/leaf');"
  });
  const changed = [{...modify(base), exportsChanged: false}];
  const budget = {
    maxNode: 1,
    headlessSeconds: 10,
    durations: new Map([
      [distant, 7],
      [inlineHeadless, 7],
      [fallbackHeadless, 3]
    ])
  };
  expect(select(changed, {budget}).node).toEqual([second]);
  expect(select(changed, {budget}).headless).toEqual([distant]);
  for (const tier of ['affected', 'broad'] as const) {
    const result = select(changed, {budget, tier});
    expect(result.node).toEqual([second]);
    expect(result.headless).toEqual([distant, fallbackHeadless]);
    expect(result.dropped).toContain(inlineHeadless);
  }
});

it('counts a structural watch as the first focused hop and defers deeper consumers', async () => {
  const watcher = `${testDirectory}/watcher.ts`;
  const helper = `${testDirectory}/watching-helper.ts`;
  const {select} = await fixture({
    [base]: 'export const value = 1;',
    [watcher]: "readdirSync('modules/analysis/src');",
    [helper]: "import './watcher';",
    [first]: "import './watcher';",
    [second]: "import './watching-helper';"
  });
  const changed = [{...modify(base), exportsChanged: true}];
  const focused = select(changed);
  expect(focused.node).toEqual([first]);
  expect(focused.deferredStructure).toEqual([second]);
  expect(
    focused.explanations[second].some(reason => reason.includes('exceeds focused depth'))
  ).toBe(true);
  expect(select(changed, {tier: 'affected'}).node).toEqual([first, second]);
});

it('keeps tier candidates and typecheck roots monotone across hub replacements and budgets', async () => {
  const hub = 'modules/analysis/src/hub.ts';
  const {select} = await fixture({
    [base]: 'export const value = 1;',
    [hub]: "import {value} from './leaf'; export const result = value;",
    [first]: "import {result} from '../src/hub';",
    [second]: 'export {};',
    [third]: 'export {};'
  });
  const rules: SelectionRules = {
    ...emptyRules,
    hubs: [{module: hub, focusedReplacement: [second], reason: 'fast hub checks'}],
    rules: [{glob: [base], when: 'structural', specs: [third], reason: 'export guard'}]
  };
  for (const exportsChanged of [true, false]) {
    const plans = (['static', 'focused', 'affected'] as const).map(tier =>
      select([{...modify(base), exportsChanged}], {
        tier,
        rules,
        budget: {maxNode: 1},
        slowFiles: new Set([second])
      })
    );
    const candidates = (plan: (typeof plans)[number]) => [
      ...plan.node,
      ...plan.headless,
      ...plan.deferredSlow,
      ...plan.deferredStructure,
      ...plan.dropped
    ];
    for (let index = 1; index < plans.length; index++) {
      const smaller = plans[index - 1];
      const larger = plans[index];
      expect(candidates(larger)).toEqual(expect.arrayContaining(candidates(smaller)));
      expect(larger.typecheckRoots).toEqual(expect.arrayContaining(smaller.typecheckRoots));
    }
  }
});

it('separates inline type references from imports at shallow tiers', async () => {
  const helper = 'modules/analysis/src/typed.ts';
  const javascript = 'modules/analysis/src/typed.mjs';
  const {graph, select} = await fixture({
    [base]: 'export interface Value { count: number }',
    [helper]:
      "export type Value = import('./leaf').Value; export type Module = typeof import('./leaf');",
    [javascript]: "/** @type {import('./leaf').Value} */ export const item = {count: 1};",
    [first]: "import type {Value} from '../src/typed';",
    [second]: "import {item} from '../src/typed.mjs';"
  });
  expect(graph.files.get(helper)?.imports.map(({kind}) => kind)).toEqual([
    'type-reference',
    'type-reference'
  ]);
  expect(graph.files.get(javascript)?.imports.map(({kind}) => kind)).toEqual(['type-reference']);
  for (const tier of ['static', 'focused'] as const) {
    const result = select([{...modify(base), exportsChanged: false}], {tier});
    expect(result.node).toEqual([]);
    expect(result.typecheckRoots).toEqual([base, helper]);
  }
  expect(select([modify(base)], {tier: 'affected'}).node).toEqual([first, second]);
});

it('reports undecidable imports within their directory or template prefix without selecting', async () => {
  const helper = 'modules/analysis/src/scenes/load.ts';
  const prefixed = 'modules/analysis/src/load.ts';
  const local = 'modules/analysis/src/scenes/nested/scene.ts';
  const matchesPrefix = 'modules/analysis/src/packs/pack-one.ts';
  const outsidePrefix = 'modules/analysis/src/packs/other.ts';
  const {select} = await fixture({
    [helper]: 'void import(moduleName);',
    [prefixed]: 'void import(`./packs/pack-${name}.ts`);',
    [local]: 'export {};',
    [matchesPrefix]: 'export {};',
    [outsidePrefix]: 'export {};',
    [first]: "import '../src/scenes/load'; import '../src/load';"
  });
  for (const [path, importer] of [
    [local, helper],
    [matchesPrefix, prefixed]
  ]) {
    const result = select([{...modify(path), exportsChanged: false}]);
    expect(result.reasons).toContain(
      `Undecidable dynamic import: ${importer} may reference ${path}`
    );
    expect(result.node).toEqual([]);
    expect(result.escalation).toBeNull();
  }
  expect(
    select([modify(outsidePrefix)]).reasons.some(reason => reason.includes('Undecidable'))
  ).toBe(false);
});

it('keeps the real first-run helper after the copied distance-field barrel loses exports', async () => {
  const repository = fileURLToPath(new URL('../../../../', import.meta.url));
  const raster = 'modules/analysis/src/raster-analysis';
  const changed = `${raster}/distance-field/index.ts`;
  const core = `${testDirectory}/analysis-core`;
  const helper = `${core}/family-first-run-distance.test-utils.ts`;
  const spec = `${core}/family-first-run.spec.ts`;
  const loader = `${core}/family-first-run.test-utils.ts`;
  const sources = Object.fromEntries(
    [spec, helper, loader].map(path => [path, readFileSync(join(repository, path), 'utf8')])
  );
  const {select} = await fixture({
    ...sources,
    'tsconfig.test.json': JSON.stringify({
      compilerOptions: {
        paths: {
          '@luma-contributors/analysis/raster-analysis': ['./' + raster + '/index.ts']
        }
      }
    }),
    [`${raster}/index.ts`]: "export * from './distance-field/index';",
    [changed]: 'export {};'
  });
  const result = select([{...modify(changed), exportsChanged: true}], {tier: 'affected'});
  expect(result.headless).toContain(spec);
  expect(result.typecheckRoots).toContain(helper);
});

it('keeps actual TypeScript and Vite extension choices and directory package entries', async () => {
  const folder = 'modules/analysis/src';
  const {graph, select} = await fixture({
    'tsconfig.test.json':
      '{"compilerOptions":{"moduleResolution":"bundler","module":"esnext","allowJs":true}}',
    [`${folder}/choice.js`]: 'export {};',
    [`${folder}/choice.mjs`]: 'export {};',
    [`${folder}/choice.mts`]: 'export {};',
    [`${folder}/package-main/package.json`]: '{"main":"./chosen.js"}',
    [`${folder}/package-main/chosen.js`]: 'export {};',
    [`${folder}/package-exports/package.json`]: '{"exports":"./chosen.js"}',
    [`${folder}/package-exports/chosen.js`]: 'export {};',
    [first]: "import '../src/choice';",
    [second]: "import '../src/package-main';",
    [third]: "import '../src/package-exports';"
  });
  expect(select([modify(`${folder}/choice.js`)], {tier: 'affected'}).node).toEqual([first]);
  expect(graph.importersOf(`${folder}/choice.mjs`)).toEqual(new Set([first]));
  expect(graph.importersOf(`${folder}/package-main/chosen.js`)).toEqual(new Set([second]));
  expect(graph.importersOf(`${folder}/package-exports/chosen.js`)).toEqual(new Set([third]));
});

it('indexes deleted files under the canonical ancestor of a symlinked directory', async () => {
  const {root, load, select} = await fixture({[first]: "import '../src/link/leaf';"});
  const directory = join(root, dirname(base));
  mkdirSync(directory, {recursive: true});
  symlinkSync(directory, join(directory, 'link'), 'dir');
  const graph = await load();
  expect(graph.deletedImportersOf?.(base)).toEqual(new Set([first]));
  expect(graph.deletedImportersOf?.('modules/analysis/src/link/leaf.ts')).toEqual(new Set([first]));
  expect(select([{path: base, status: 'D'}], {graph}).node).toEqual([first]);
});

it('matches rules and ignores using the lexical spelling of a symlink change', async () => {
  const alias = 'modules/analysis/src/link.ts';
  const {root, load, select} = await fixture({[base]: 'export {};', [first]: 'export {};'});
  symlinkSync(join(root, base), join(root, alias));
  const graph = await load();
  const rules: SelectionRules = {
    ...emptyRules,
    ignore: ['**'],
    rules: [{glob: [alias], specs: [first], reason: 'lexical alias'}]
  };
  expect(select([modify(alias)], {graph, rules}).node).toEqual([first]);
});

it('keeps a changed inventory spec listed under its symlink spelling', async () => {
  const {root, load, select} = await fixture({[base]: 'export {};'}, {files: [base, first]});
  write(root, first, '');
  rmSync(join(root, first));
  symlinkSync(join(root, base), join(root, first));
  const graph = await load();
  expect(select([modify(first)], {graph}).node).toEqual([first]);
});

it('refreshes a cached alias record with equal size and mtime', async () => {
  const actual = `${testDirectory}/actual.ts`;
  const next = 'modules/analysis/src/next.ts';
  const {root, load, select} = await fixture(
    {
      [base]: 'export {};',
      [next]: 'export {};',
      [actual]: "import '../src/leaf';"
    },
    {files: [base, next, first], cached: true}
  );
  symlinkSync(join(root, actual), join(root, first));
  const timestamp = new Date('2026-11-20T12:00:00Z');
  utimesSync(join(root, actual), timestamp, timestamp);
  await load();
  write(root, actual, "import '../src/next';");
  utimesSync(join(root, actual), timestamp, timestamp);
  const graph = await load([first]);
  expect(graph.files.get(first)?.imports).toContainEqual(
    expect.objectContaining({specifier: '../src/next'})
  );
  expect(select([modify(next)], {graph}).node).toEqual([first]);
});

it('evaluates immutable aliases in their declaration scope including loop initializers', async () => {
  const next = 'modules/analysis/src/next.ts';
  const {graph} = await fixture({
    [base]: 'export {};',
    [next]: 'export {};',
    [first]:
      "const TARGET = '../src/leaf'; for (const TARGET = '../src/next';;) { void import(TARGET); break; }",
    [second]:
      "const TARGET = '../src/leaf'; const PATH = TARGET; function load(TARGET: string) { return require(PATH); }",
    [third]:
      "const TARGET = '../src/leaf'; { const TARGET = '../src/next'; const PATH = TARGET; void import(PATH); }"
  });
  expect(graph.importersOf(base)).toEqual(new Set([second]));
  expect(graph.importersOf(next)).toEqual(new Set([first, third]));
});

it('reports unresolved dynamic imports for shadowed, cyclic and computed paths', async () => {
  const {graph} = await fixture({
    [base]: 'export {};',
    [first]: "const PATH = '../src/leaf'; function load(PATH: string) { return import(PATH); }",
    [second]: 'const FIRST = SECOND; const SECOND = FIRST; require(FIRST);',
    [third]: 'void import(selectModule());'
  });
  const diagnostics = (graph as typeof graph & {dynamicImports?: {file: string}[]}).dynamicImports;
  expect(diagnostics?.map(({file}) => file).sort()).toEqual([first, second, third]);
  expect(graph.importersOf(base).size).toBe(0);
});

it('harvests an isolated readFileSync dependency through a const alias', async () => {
  const asset = `${testDirectory}/only-read-by-fs.json`;
  const {graph, select} = await fixture({
    [asset]: '{}',
    [first]: "const ORIGINAL = './only-read-by-fs.json'; const NAME = ORIGINAL; readFileSync(NAME);"
  });
  expect(graph.importersOf(asset).size).toBe(0);
  expect(graph.watchersOf(asset)).toEqual(new Set([first]));
  expect(select([modify(asset)]).node).toEqual([first]);
});

it('activates raw and URL readers only when the byte target itself changes', async () => {
  const target = 'modules/analysis/src/index.ts';
  const {select} = await fixture({
    [base]: 'export const value = 1;',
    [target]: "import {value} from './leaf'; export const result = value;",
    [first]: "import raw from '../src/index.ts?raw';",
    [second]: "import url from '../src/index.ts?url';",
    [third]: "import {result} from '../src/index';"
  });
  for (const tier of ['focused', 'affected'] as const) {
    expect(select([modify(base)], {tier}).node).toEqual([third]);
    expect(select([modify(target)], {tier}).node).toEqual([first, second, third]);
  }
});

it('records outward file and directory links without parsing their targets', async () => {
  const {root} = await fixture({[first]: "import '../src/out'; import '../src/out-dir/nested';"});
  const outside = mkdtempSync(join(tmpdir(), 'test-selection-outside-'));
  directories.push(outside);
  write(outside, 'nested.ts', 'export {};');
  const fileLink = 'modules/analysis/src/out.ts';
  const dirLink = 'modules/analysis/src/out-dir';
  mkdirSync(join(root, dirname(fileLink)), {recursive: true});
  symlinkSync(join(outside, 'nested.ts'), join(root, fileLink));
  symlinkSync(outside, join(root, dirLink), 'dir');
  const graph = await loadDependencyGraph({root, cacheFile: null});
  const diagnostics = (graph as typeof graph & {outsideRepository?: {path: string}[]})
    .outsideRepository;
  expect(graph.files.has(fileLink)).toBe(false);
  expect(graph.files.has(dirLink + '/nested.ts')).toBe(false);
  expect(graph.importersOf(fileLink).size).toBe(0);
  expect(diagnostics?.map(({path}) => path)).toEqual(expect.arrayContaining([fileLink, dirLink]));
});

it('reports symlink loops without throwing during discovery or resolution', async () => {
  const {root} = await fixture({[first]: "import '../src/loop';"});
  const loop = 'modules/analysis/src/loop.ts';
  mkdirSync(join(root, dirname(loop)), {recursive: true});
  symlinkSync('loop.ts', join(root, loop));
  const graph = await loadDependencyGraph({root, cacheFile: null});
  const diagnostics = (
    graph as typeof graph & {outsideRepository?: {path: string; reason: string}[]}
  ).outsideRepository;
  expect(graph.files.has(loop)).toBe(false);
  expect(diagnostics).toEqual(
    expect.arrayContaining([
      expect.objectContaining({path: loop, reason: expect.stringContaining('ELOOP')})
    ])
  );
});

it('retains lexical rules for outside changes without seeding graph walks', async () => {
  const {select} = await fixture({
    [base]: 'export {};',
    [first]: "import '../src/leaf';",
    [second]: 'export {};'
  });
  const outsideChange = {...modify(base), outsideRepository: true};
  const rules: SelectionRules = {
    ...emptyRules,
    rules: [{glob: [base], specs: [second], reason: 'lexical rule'}]
  };
  const result = select([outsideChange], {rules});
  expect(result.node).toEqual([second]);
  expect(result.reasons.some(reason => reason.includes('Outside repository:'))).toBe(true);
  expect(result.lintFiles).toEqual([]);
  const ignoredOutside = 'scripts/outside.ts';
  const ignored = select([{...modify(ignoredOutside), outsideRepository: true}], {
    rules: {...emptyRules, ignore: ['**']}
  });
  expect(ignored.reasons).toContain(`Outside repository: ${ignoredOutside}`);
});

it('uses directory realpaths for ordinary file resolution', async () => {
  const {load} = await fixture(
    {
      [base]: 'export {};',
      'modules/analysis/src/other.ts': 'export {};',
      [first]: "import '../src/leaf'; import '../src/other';"
    },
    {cached: true}
  );
  const native = vi.spyOn(realpathSync, 'native');
  try {
    await load();
    expect(
      native.mock.calls.map(([path]) => String(path)).filter(path => path.endsWith('.ts'))
    ).toEqual([]);
    expect(
      native.mock.calls.map(([path]) => String(path)).filter(path => path.endsWith('/src')).length
    ).toBeLessThanOrEqual(1);
  } finally {
    native.mockRestore();
  }
});

it('charges a seven-second changed spec before a four-second optional spec under a ten-second cap', async () => {
  const optional = `${testDirectory}/optional.spec.ts`;
  const {select} = await fixture({
    [base]: 'export {};',
    [distant]: 'export {};',
    [optional]: "import '../src/leaf';"
  });
  const result = select([modify(base), modify(distant)], {
    budget: {
      headlessSeconds: 10,
      durations: new Map([
        [distant, 7],
        [optional, 4]
      ])
    }
  });
  expect(result.headless).toEqual([distant]);
  expect(result.dropped).toEqual([optional]);
  expect(result.explanations[optional]).toContain('budget: headlessSeconds');
});
