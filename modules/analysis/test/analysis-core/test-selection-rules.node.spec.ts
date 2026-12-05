// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readdirSync, readFileSync} from 'node:fs';
import {dirname, extname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {beforeAll, expect, it} from 'vitest';
import {
  braceAlternatives,
  compileGlob,
  type DependencyGraph,
  loadDependencyGraph
} from '../../../../scripts/test-selection/graph.mjs';
import {
  type Budget,
  type Change,
  readSelectionRules,
  selectTests,
  type TestFiles,
  type Tier
} from '../../../../scripts/test-selection/select.mjs';
import {listTestFiles} from '../../../../scripts/verification-policy.mjs';

const root = fileURLToPath(new URL('../../../../', import.meta.url));
const rules = readSelectionRules(root);
const tiers = ['full', 'broad', 'affected', 'typecheck-full', 'lint-full'];
const steps = [
  'build',
  'verify-package-exports',
  'check-packed-consumer',
  'typecheck-full',
  'lint-full'
];
const checks = ['check-upstream-first', 'check-contributor-contract'];
const skip = new Set(['node_modules', 'dist', '.git', '.typecheck']);

const analysisTests = 'modules/analysis/test';
const lensesTests = 'modules/lenses/test';
const upstreamGoldenDirectory = `${analysisTests}/oracles/upstream-golden`;
const upstreamGolden = `${analysisTests}/oracles/upstream-golden.node.spec.ts`;
const administration = `${analysisTests}/analysis-core`;
const ontology = `${analysisTests}/gpu-spatial-analysis/ontology`;
const upstreamGuard = `${administration}/upstream-first-guard.node.spec.ts`;
const reservedIdentifiers = `${administration}/wgsl-reserved-identifiers.node.spec.ts`;
const docPublication = `${administration}/doc-publication.node.spec.ts`;
const publicSurface = `${lensesTests}/computation-docs/public-surface.node.spec.ts`;
const showcaseSource = 'examples/deck/spatial-analysis-showcase/src';
const oracleFixtures = `${analysisTests}/oracles/fixtures`;
const lensData = 'modules/lenses/src/computation-lenses/data';
const lensRecords = 'docs/lens-records';
// Paths assembled from separate variables or list entries need an explicit scope.
const filesystemListDirectories = new Map<string, string[]>([
  [upstreamGolden, [upstreamGoldenDirectory]],
  [`${administration}/gate-scripts.node.spec.ts`, [`${analysisTests}/oracles`]],
  ...[
    `${analysisTests}/gpu-raster/parity-wp4-round8-fixtures.parity.node.spec.ts`,
    `${analysisTests}/gpu-spatial-analysis/spatial-interpolation/parity-wp1-round4.parity.node.spec.ts`,
    ...[5, 6, 7, 8].map(
      round => `${analysisTests}/gpu-terrain/parity-wp5-round${round}.parity.node.spec.ts`
    ),
    `${analysisTests}/gpu-terrain/terrain-illumination/parity-wp5-solar-fixtures.parity.node.spec.ts`,
    `${analysisTests}/oracles/round5-provenance.node.spec.ts`
  ].map((spec): [string, string[]] => [spec, [oracleFixtures]]),
  ...['lens-browser-datasets', 'lens-package'].map((name): [string, string[]] => [
    `${lensesTests}/computation-docs/${name}.node.spec.ts`,
    [lensData]
  ]),
  ...[
    'computation-docs/lens-coverage',
    'computation-docs/lens-twins',
    'computation-lenses/record-budget',
    'computation-lenses/scenario-declaration',
    'computation-lenses/website-generated-metadata',
    'computation-views/views/geometry-sampling',
    'computation-views/views/result-table'
  ].map((name): [string, string[]] => [`${lensesTests}/${name}.node.spec.ts`, [lensRecords]]),
  [
    `${lensesTests}/computation-lenses/website-view-model-parity.node.spec.ts`,
    [lensRecords, 'website/src/lens/generated']
  ]
]);
const filesystemListExceptions = new Map<string, string>([
  ...[
    ['analysis-layering', 'Lists TypeScript source files and reads a fixed JSON baseline.'],
    ['doc-package-specifiers', 'Lists Markdown files and reads a fixed package manifest.'],
    [
      'doc-publication',
      'Lists public paths and TypeScript files and reads a fixed table of contents.'
    ],
    [
      'first-run-docs',
      'Uses the package file list to validate URLs without opening the listed paths.'
    ],
    [
      'first-run-review',
      'Uses the package file list to validate URLs without opening the listed paths.'
    ],
    [
      'packed-consumer-checker',
      'Edits a generated package manifest and lists generated declarations.'
    ],
    [
      'release-package',
      'Lists TypeScript sources and inspects a package archive produced by the test.'
    ],
    [
      'public-export-inventory',
      'Lists module TypeScript sources and reads its fixed JSON export pin and package manifest.'
    ],
    ['root-files-roadmap-handoff', 'Lists TypeScript files and reads a fixed JSON baseline.'],
    ['test-changed-cli', 'Lists generated tier receipts in temporary checkouts.'],
    ['test-selection-rules', 'Walks the checkout to build the inventory used by this guard.'],
    ['test-selection', 'Filesystem operations use generated temporary fixtures.'],
    ['test-tiers', 'Lists generated lock directories and reads synthetic owner records.'],
    [
      'typecheck-family-stages',
      'Lists generated receipts, caches and lock directories in temporary checkouts.'
    ],
    [
      'verify-command',
      'Copies the selection library and uses generated JSON fixtures in temporary checkouts.'
    ]
  ].map(([name, reason]): [string, string] => [`${administration}/${name}.node.spec.ts`, reason!]),
  [
    `${analysisTests}/utils/build-inputs-and-outputs.node.spec.ts`,
    'Lists generated build outputs and reads generated JSON fixtures.'
  ],
  [
    `${analysisTests}/utils/packed-archive-identity.node.spec.ts`,
    'Lists generated tarballs and reads package manifests for test setup.'
  ],
  [
    `${analysisTests}/utils/release-qualification.node.spec.ts`,
    'Copies the selection library and uses generated JSON fixtures in temporary checkouts.'
  ],
  [
    `${lensesTests}/computation-lenses/spatial-scenario-choices.node.spec.ts`,
    'Lists TypeScript scenario sources and reads the fixed root tsconfig.'
  ]
]);
const treeScans = new Map([
  [
    'modules/analysis/src',
    [
      ...[
        'analysis-layering',
        'analysis-runtime-boundaries',
        'analysis-vocabulary',
        'contributor-contract-checker',
        'doc-parameters',
        'kernel-audit',
        'no-bare-directory-imports',
        'official-wgsl-copies',
        'release-declarations',
        'upstream-first-guard'
      ].map(name => `${administration}/${name}.node.spec.ts`),
      ...[
        'catalog-status-source',
        'analysis-experience/data-kind-vocabulary',
        'analysis-experience/website-inventory'
      ].map(name => `${ontology}/${name}.node.spec.ts`),
      `${analysisTests}/gpu-spatial-analysis/recipes/recipe-registry-rollback.node.spec.ts`,
      `${analysisTests}/utils/philox-random.node.spec.ts`,
      'modules/kepler/test/curated/curated-analyses.node.spec.ts',
      `${lensesTests}/computation-lenses/gpu-spatial-analysis/s2-lens-contract.node.spec.ts`
    ]
  ],
  [
    'modules/analysis/src/gpu-spatial-analysis',
    [
      `${analysisTests}/gpu-spatial-analysis/spatial-weights/statistics-wgsl-audit.node.spec.ts`,
      ...['cells', 'geometry', 'lines'].map(
        area => `${lensesTests}/gpu-spatial-analysis/computation-pack/s3-${area}-pack.node.spec.ts`
      )
    ]
  ],
  [
    'modules/lenses/src',
    [
      ...['graph-source-paths', 'lens-native-registry', 'lens-package', 'public-surface'].map(
        name => `${lensesTests}/computation-docs/${name}.node.spec.ts`
      ),
      `${administration}/upstream-first-guard.node.spec.ts`
    ]
  ],
  ['modules/kepler', [publicSurface]],
  [
    analysisTests,
    [
      ...['gate-review-oracles', 'gate-scripts', 'oracle-provenance'].map(
        name => `${administration}/${name}.node.spec.ts`
      ),
      ...[4, 5, 6, 7, 8].map(
        round => `${analysisTests}/gpu-raster/parity-wp4-round${round}-fixtures.parity.node.spec.ts`
      ),
      `${analysisTests}/utils/kernel-resource-configurations.node.spec.ts`
    ]
  ],
  [lensesTests, [`${analysisTests}/utils/kernel-resource-configurations.node.spec.ts`]],
  ...['docs/api'].map((prefix): [string, string[]] => [
    prefix,
    [
      `${administration}/doc-publication.node.spec.ts`,
      `${administration}/doc-parameters.node.spec.ts`,
      `${administration}/doc-snippets.node.spec.ts` // Reads docs through the doc-program helper.
    ]
  ])
]);

function addTreeScanner(prefix: string, spec: string) {
  const specs = treeScans.get(prefix);
  if (!specs) treeScans.set(prefix, [spec]);
  else if (!specs.includes(spec)) specs.push(spec);
}

let graph: DependencyGraph;
let inventory: TestFiles;
let files: string[];
let wgslRoots: string[];

function* walk(directory = ''): Generator<string> {
  for (const entry of readdirSync(join(root, directory), {withFileTypes: true})) {
    const path = directory ? `${directory}/${entry.name}` : entry.name;
    if (entry.isDirectory()) {
      if (!skip.has(entry.name)) yield* walk(path);
    } else if (entry.isFile()) {
      yield path;
    }
  }
}

beforeAll(async () => {
  files = [...walk()].sort();
  const moduleSources = [
    ...new Set(files.flatMap(path => /^(modules\/[^/]+\/src)\//.exec(path)?.slice(1) ?? []))
  ];
  wgslRoots = [...moduleSources, showcaseSource];
  for (const prefix of wgslRoots) addTreeScanner(prefix, reservedIdentifiers);
  for (const prefix of [
    ...moduleSources,
    analysisTests,
    lensesTests,
    'modules/kepler/test',
    'examples/deck'
  ]) {
    addTreeScanner(prefix, upstreamGuard);
  }
  for (const prefix of ['docs', 'examples', 'website']) addTreeScanner(prefix, publicSurface);
  // Wholesale re-exports are checked across every package's source tree.
  for (const prefix of ['modules/analysis/src', 'modules/lenses/src', 'modules/kepler/src']) {
    addTreeScanner(prefix, `${administration}/public-export-inventory.node.spec.ts`);
  }
  for (const prefix of ['docs/api', 'docs/lens-records']) {
    addTreeScanner(prefix, `${ontology}/analysis-experience/website-inventory.node.spec.ts`);
  }
  for (const prefix of [
    'modules/analysis/src/analysis-core',
    'modules/analysis/src/gpu-spatial-analysis'
  ]) {
    addTreeScanner(
      prefix,
      `${lensesTests}/computation-lenses/gpu-spatial-analysis/s2-lens-contract.node.spec.ts`
    );
  }
  for (const prefix of [
    'docs',
    'website/public',
    'website/src/routes',
    'modules/analysis/src/gpu-spatial-analysis/ontology'
  ]) {
    addTreeScanner(prefix, docPublication);
  }
  inventory = {node: listTestFiles(root, 'node'), headless: listTestFiles(root, 'headless')};
  graph = await loadDependencyGraph({root, cacheFile: null});
}, 60_000);

function testPaths() {
  return new Set([...inventory.node, ...inventory.headless]);
}

function checkKeys(value: object, allowed: readonly string[], required: readonly string[]) {
  expect(Object.keys(value).filter(key => !allowed.includes(key))).toEqual([]);
  for (const key of required) expect(value).toHaveProperty(key);
}

function checkStrings(values: unknown, allowed?: string[]) {
  expect(Array.isArray(values)).toBe(true);
  expect(values).not.toHaveLength(0);
  for (const value of values as unknown[]) {
    expect(typeof value).toBe('string');
    expect(value).not.toBe('');
    if (allowed) expect(allowed).toContain(value);
  }
}

it('keeps the rule schema and verification vocabulary bounded', () => {
  const rootKeys = [
    '$comment',
    'schemaVersion',
    'escalate',
    'rules',
    'hubs',
    'ignore',
    'fsSelfContained'
  ];
  checkKeys(rules, rootKeys, rootKeys);
  expect(rules.schemaVersion).toBe(1);
  expect(typeof rules.$comment).toBe('string');
  for (const entries of [rules.escalate, rules.rules, rules.hubs, rules.fsSelfContained]) {
    expect(Array.isArray(entries)).toBe(true);
  }
  const commonKeys = ['glob', 'reason'];
  const actionKeys = [...commonKeys, 'tier', 'steps', 'checks'];
  for (const [entries, allowed, required] of [
    [rules.escalate, actionKeys, [...commonKeys, 'tier']],
    [rules.rules, [...actionKeys, 'specs', 'specsMatching', 'when'], commonKeys]
  ] as const) {
    for (const entry of entries) {
      checkKeys(entry, allowed, required);
      checkStrings(entry.glob);
      checkStrings([entry.reason]);
      if (Object.hasOwn(entry, 'when'))
        expect(['always', 'structural', 'wgsl']).toContain(entry.when);
      if (entry.tier !== undefined) expect(tiers).toContain(entry.tier);
      if (entry.steps !== undefined) checkStrings(entry.steps, steps);
      if (entry.checks !== undefined) checkStrings(entry.checks, checks);
      if (entry.specs !== undefined) checkStrings(entry.specs);
      if (entry.specsMatching !== undefined) checkStrings(entry.specsMatching);
    }
  }
  for (const hub of rules.hubs) {
    const keys = ['module', 'focusedReplacement', 'reason'];
    checkKeys(hub, keys, keys);
    checkStrings([hub.module, hub.reason]);
    checkStrings(hub.focusedReplacement);
  }
  for (const entry of rules.fsSelfContained ?? []) {
    checkKeys(entry, commonKeys, commonKeys);
    checkStrings(entry.glob);
    checkStrings([entry.reason]);
  }
  expect(Array.isArray(rules.ignore)).toBe(true);
  if (rules.ignore.length) checkStrings(rules.ignore);
});

function unmatchedAlternatives(patterns: string[], candidates: string[]) {
  return patterns
    .flatMap(braceAlternatives)
    .filter(pattern => !candidates.some(compileGlob(pattern)));
}

it('validates every brace alternative in rule file globs and inventory spec globs', () => {
  const entries = [...rules.escalate, ...rules.rules, ...(rules.fsSelfContained ?? [])];
  const fileGlobs = [...rules.ignore, ...entries.flatMap(({glob}) => glob)];
  expect(unmatchedAlternatives(fileGlobs, files)).toEqual([]);
  const specGlobs = [
    ...rules.rules.flatMap(({specs, specsMatching}) => [
      ...(specs ?? []),
      ...(specsMatching ?? [])
    ]),
    ...rules.hubs.flatMap(({focusedReplacement}) => focusedReplacement)
  ];
  expect(unmatchedAlternatives(specGlobs, [...testPaths()])).toEqual([]);
  expect(rules.hubs.filter(({module}) => !graph.files.has(module))).toEqual([]);
  const absent = `${administration}/no-such-guard.node.spec.ts`;
  const mixed = `${administration}/{analysis-layering,no-such-guard}.node.spec.ts`;
  expect(unmatchedAlternatives([mixed], [...testPaths()])).toEqual([absent]);
  expect(unmatchedAlternatives([mixed], files)).toEqual([absent]);
});

function plan(
  path: string,
  tier: Tier = 'focused',
  exportsChanged?: boolean,
  status: Change['status'] = 'M',
  slowFiles: Set<string> = new Set(),
  budget?: Budget
) {
  return selectTests({
    changed: [{path, status, exportsChanged}],
    tier,
    rules,
    graph,
    testFiles: inventory,
    slowFiles,
    budget
  });
}

it('selects every tree scanner for both a representative file and a new path in another directory', () => {
  const missing = [];
  for (const [prefix, specs] of treeScans) {
    const candidates = files.filter(
      path =>
        path.startsWith(prefix + '/') && (prefix !== 'docs/lens-records' || path.endsWith('.json'))
    );
    const representative = candidates.find(path => graph.files.has(path)) ?? candidates[0];
    expect(representative, prefix).toBeDefined();
    const other = candidates.find(path => dirname(path) !== dirname(representative));
    const otherDirectory = other ? dirname(other) : `${prefix}/test-selection-new-directory`;
    const probe = `${otherDirectory}/test-selection-new-input${extname(representative) || '.ts'}`;
    expect(graph.hasFile?.(probe)).toBe(false);
    for (const [path, status] of [
      [representative, 'M'],
      [probe, 'A']
    ] as const) {
      const selection = plan(path, 'affected', undefined, status);
      const selected = new Set([...selection.node, ...selection.headless]);
      for (const spec of specs) if (!selected.has(spec)) missing.push(`${path} → ${spec}`);
    }
  }
  expect(missing).toEqual([]);
});

it('accounts for every filesystem-using spec with a literal, a rule, or a self-contained entry', () => {
  const matchers = [
    ...rules.rules.flatMap(({specs, specsMatching}) => [
      ...(specs ?? []),
      ...(specsMatching ?? [])
    ]),
    ...(rules.fsSelfContained ?? []).flatMap(({glob}) => glob)
  ].map(compileGlob);
  const missing = [...graph.files.values()]
    .filter(
      ({path, usesFileSystem, literals}) =>
        /\.spec\.[^/]+$/.test(path) &&
        usesFileSystem &&
        !literals.length &&
        !matchers.some(matches => matches(path))
    )
    .map(({path}) => path);
  expect(missing).toEqual([]);
});

it('requires data-directory rules for filesystem specs that use manifest or JSON file lists', () => {
  const matchingRules = rules.rules
    .filter(({when}) => (when ?? 'always') === 'always')
    .map(({glob, specs, specsMatching}) => ({
      specs: [...(specs ?? []), ...(specsMatching ?? [])].map(compileGlob),
      directoryMatchers: glob.some(pattern => pattern.startsWith('!'))
        ? []
        : glob
            .flatMap(braceAlternatives)
            .filter(pattern => pattern.endsWith('/**'))
            .map(pattern => compileGlob(pattern.slice(0, -3)))
    }));
  const missing = [];
  for (const {path, usesFileSystem} of graph.files.values()) {
    if (!usesFileSystem || !/\.spec\.[^/]+$/.test(path)) continue;
    const source = readFileSync(join(root, path), 'utf8');
    const scansJson = /\breaddirSync\s*\(/.test(source) && /\.json\b/.test(source);
    const readsManifestList =
      /\breadFileSync\s*\(/.test(source) &&
      /\b\w*manifest\w*\.(?:files|entries|fixtures|artifacts|inputs|records|datasets)\b/i.test(
        source
      );
    if (!scansJson && !readsManifestList) continue;
    const directories = filesystemListDirectories.get(path);
    if (!directories) {
      if (!filesystemListExceptions.get(path)) missing.push(`${path}: declare a data directory`);
      continue;
    }
    const specRules = matchingRules.filter(rule => rule.specs.some(matches => matches(path)));
    for (const directory of directories) {
      const ancestors: string[] = [];
      for (let ancestor = directory; ancestor !== '.'; ancestor = dirname(ancestor)) {
        ancestors.push(ancestor);
      }
      if (
        !specRules.some(rule => rule.directoryMatchers.some(matches => ancestors.some(matches)))
      ) {
        missing.push(`${path}: no recursive rule for ${directory}`);
      }
    }
  }
  expect(missing).toEqual([]);
});

it.each([
  ['Circuitscape.jl/sgNetworkVerify2_voltages_0_4.txt', 'M'],
  ['PDAL/M3C2Filter.cpp', 'M'],
  ['manifest.json', 'M'],
  ['new-source/new-fixture.data', 'A']
] as const)('selects the upstream provenance spec for %s', (fixture, status) => {
  const path = `${upstreamGoldenDirectory}/${fixture}`;
  for (const tier of ['focused', 'affected', 'broad'] as const) {
    const result = plan(path, tier, false, status);
    expect(result.node, tier).toContain(upstreamGolden);
    expect(result.explanations[upstreamGolden], tier).toContain(
      'rule: Upstream golden fixtures read by manifest entry'
    );
  }
});

it('covers the upstream manifest entries and leaves unrelated oracle fixtures to their readers', () => {
  const manifest = JSON.parse(
    readFileSync(join(root, upstreamGoldenDirectory, 'manifest.json'), 'utf8')
  ) as {files: {local: string}[]};
  for (const {local} of manifest.files) {
    expect(plan(`${upstreamGoldenDirectory}/${local}`, 'focused', false).node, local).toContain(
      upstreamGolden
    );
  }
  for (const tier of ['focused', 'affected'] as const) {
    expect(
      plan(`${oracleFixtures}/parity-wp1-focal-square-6.json`, tier, false).node
    ).not.toContain(upstreamGolden);
    for (const fixture of ['pdal-m3c2-upstream-golden.json', 'circuitscape-upstream-golden.json']) {
      expect(plan(`${oracleFixtures}/${fixture}`, tier, false).node).toContain(upstreamGolden);
    }
  }
});

it('selects lens-record readers for a recorded JSON edit without sweeping both lens test directories', () => {
  for (const tier of ['focused', 'affected'] as const) {
    const result = plan(`${lensRecords}/gpu-spatial-analysis.spatial-error-gm.json`, tier, false);
    expect(result.node).toEqual(
      expect.arrayContaining([
        `${lensesTests}/computation-docs/lens-twins.node.spec.ts`,
        `${lensesTests}/computation-lenses/record-structure.node.spec.ts`,
        `${lensesTests}/computation-lenses/website-view-model-parity.node.spec.ts`
      ])
    );
    expect(result.headless).toContain(`${lensesTests}/computation-lenses/record-structure.spec.ts`);
    const sourceScan = `${lensesTests}/computation-docs/graph-source-paths.node.spec.ts`;
    expect(result.explanations[sourceScan] ?? []).not.toContain(
      'rule: Recorded lens inputs are enumerated or read by computed path'
    );
    expect(result.headless).not.toContain(
      `${lensesTests}/computation-lenses/embedded-dataset-loaders.spec.ts`
    );
    const classBreaks = plan(`${lensRecords}/gpu-dataframe.class-breaks.json`, tier, false);
    expect(classBreaks.node).toContain(`${lensesTests}/computation-docs/lens-package.node.spec.ts`);
  }
});

it('escalates runner configuration and shared test harness changes', () => {
  expect(plan('vitest.config.ts').escalation?.tier).toBe('full');
  const harness = files.find(
    path => path.startsWith('modules/analysis/src/testing/') && graph.files.has(path)
  );
  expect(harness).toBeDefined();
  expect(plan(harness!).tier).toBe('affected');
});

// The sprint added a raster audit importer, Kepler workflow consumers and a source inventory rule.
const distanceFieldAddedNodeSpecs = [
  `${administration}/kernel-audit/rejection-migration.node.spec.ts`,
  'modules/kepler/test/curated/workflow-emerging-capture.node.spec.ts',
  `${lensesTests}/computation-lenses/website-generated-metadata.node.spec.ts`,
  // Imports every family barrel to review qualified operator contracts (BL landing).
  `${ontology}/qualified-operator-contracts-review.node.spec.ts`
];
const distanceFieldAddedHeadlessSpecs = [
  `${analysisTests}/gpu-raster/spline-trajectory/gpu-spline-trajectory-fit.spec.ts`,
  'modules/kepler/test/curated/workflow-emerging-capture.spec.ts',
  'modules/kepler/test/workflows/workflow-resident-surface.spec.ts'
];
// With unknown old export names, the structural plan also follows the lens-directive source watch.
const distanceFieldAddedStructuralSpecs = [
  `${lensesTests}/computation-lenses/reconstruction-error/reconstruction-error-integration.node.spec.ts`,
  `${lensesTests}/computation-lenses/reconstruction-error/reconstruction-error.node.spec.ts`,
  `${lensesTests}/computation-lenses/splatpack/splat-pack-directives.node.spec.ts`,
  // Lists the checkout's test files to check that the perception example suites are planned.
  `${administration}/verify-chunk-planning.node.spec.ts`
];
const distanceFieldAddedSpecCount =
  distanceFieldAddedNodeSpecs.length + distanceFieldAddedHeadlessSpecs.length;
const distanceFieldAddedTypecheckRoots = [
  ...distanceFieldAddedNodeSpecs,
  ...distanceFieldAddedHeadlessSpecs,
  // Spatial perception uses the distance field to find an interior point in a mask.
  'modules/analysis/src/raster-analysis/text-pointing/text-pointing-mask.ts'
];

it('keeps the distance-field content edit focused on its importers', () => {
  const path = 'modules/analysis/src/raster-analysis/distance-field/index.ts';
  const result = plan(path, 'focused', false);
  expect(result.tier).toBe('focused');
  // 72 after the release pass of 2026-12-01 added importers (explorer contour seed, recipe stages);
  // 73 after GN tranche 2 of 2026-12-03.
  expect(result.node.length).toBeLessThanOrEqual(73 + distanceFieldAddedNodeSpecs.length);
  expect(result.node).toEqual(expect.arrayContaining(distanceFieldAddedNodeSpecs));
  expect(result.node).toContain(`${ontology}/catalog-status-source.node.spec.ts`);
  expect(result.headless).toEqual(
    expect.arrayContaining([
      'modules/lenses/test/computation-lenses/forest-field-raster-lenses.spec.ts',
      'modules/lenses/test/computation-lenses/scalar-field-ridges.spec.ts',
      'modules/lenses/test/computation-lenses/showcase-join-readouts.spec.ts',
      ...distanceFieldAddedHeadlessSpecs
    ])
  );
  const directSpecs = [
    ...[
      'distance-field-banded.node',
      'distance-field-required-seeds.node',
      'gpu-distance-field.node',
      'gpu-distance-field',
      'parity-wp4-distance-field.parity',
      'parity-wp4-jump-flood.parity',
      'parity-wp4-singleton.parity.node'
    ].map(name => `${analysisTests}/gpu-raster/distance-field/${name}.spec.ts`),
    `${analysisTests}/gpu-raster/parity-wp4-round3-fixtures.parity.node.spec.ts`,
    `${analysisTests}/gpu-raster/raster-sampling/review-round1.node.spec.ts`,
    `${analysisTests}/gpu-raster/raster-sampling/wave3-sampling.spec.ts`,
    `${analysisTests}/gpu-spatial-analysis/recipes/straight-line-catchments-recipe.spec.ts`,
    `${analysisTests}/gpu-network/network-isochrones/isochrones-showcase-summary.node.spec.ts`
  ];
  expect([...result.node, ...result.headless]).toEqual(expect.arrayContaining(directSpecs));
  expect(result.headless.length).toBeLessThanOrEqual(11 + distanceFieldAddedHeadlessSpecs.length);
  expect(result.typecheckRoots).toEqual(expect.arrayContaining(distanceFieldAddedTypecheckRoots));
  expect(result.typecheckRoots.length).toBeLessThanOrEqual(
    92 + distanceFieldAddedTypecheckRoots.length
  );
  expect(result.checks).toEqual([]);
  expect(result.typecheckRoots.some(root => /^(scripts|website)\//.test(root))).toBe(false);
  expect(
    result.reasons.some(
      reason => reason.startsWith('Focused depth ') && reason.includes('scripts/')
    )
  ).toBe(false);
  const shaderSpec = `${administration}/official-wgsl-copies.node.spec.ts`;
  expect(result.deferredStructure).toContain(shaderSpec);
  expect(
    result.explanations[shaderSpec]?.some(reason => reason.startsWith('deferred WGSL rule:'))
  ).toBe(true);
  const documentSpec = `${administration}/doc-publication.node.spec.ts`;
  expect(result.deferredStructure).toContain(documentSpec);
  expect(
    result.explanations[documentSpec]?.some(reason =>
      reason.startsWith('deferred structure watch:')
    )
  ).toBe(true);
});

it('selects all twelve ordinary consumers of the changed cell-table-compare barrel', () => {
  const result = plan(
    'modules/analysis/src/gpu-spatial-analysis/cell-table-compare/index.ts',
    'affected',
    false
  );
  const spatialTests = `${analysisTests}/gpu-spatial-analysis`;
  expect([...result.node, ...result.headless]).toEqual(
    expect.arrayContaining([
      ...[
        'cell-table-compare-core-limits.node',
        'cell-table-status-layout.node',
        'gpu-cell-table-compare.node',
        'gpu-cell-table-compare',
        'parity-wp2-cell-compare.parity'
      ].map(name => `${spatialTests}/cell-table-compare/${name}.spec.ts`),
      ...[
        'period-comparison-recipe.node',
        'period-comparison-recipe',
        'recipe-builder-glue.node',
        'recipe-status-stages.node',
        'recipes-core-limits.node',
        'recipes-status-oracles'
      ].map(name => `${spatialTests}/recipes/${name}.spec.ts`),
      `${lensesTests}/computation-views/views/cell-compare-formula-binding.node.spec.ts`
    ])
  );
});

it('keeps a content-only color-scale spec edit focused', () => {
  const spec = `${analysisTests}/gpu-dataframe/column-classification/gpu-color-scale.spec.ts`;
  const result = plan(spec, 'focused', false);
  expect(result.headless).toContain(spec);
  expect(result.node.length).toBeLessThanOrEqual(12);
  expect(result.deferredStructure).toContain(`${administration}/doc-publication.node.spec.ts`);
});

it('keeps focused Kepler aggregation imports through the example runtime', () => {
  const result = plan(
    'modules/analysis/src/dataframe-analysis/column-classification/gpu-color-scale.ts',
    'focused',
    false
  );
  const runtime = 'examples/deck/kepler-compute/src/aggregation-runtime.ts';
  const direct = [
    'aggregation-bin-order',
    'aggregation-scale-lookup.node',
    'aggregation-statistics-plan.node',
    'host-aggregation.node',
    'host-aggregation'
  ].map(name => `modules/kepler/test/${name}.spec.ts`);
  expect([...result.node, ...result.headless]).toEqual(expect.arrayContaining(direct));
  expect(
    result.headless.filter(path => path.startsWith('modules/kepler/')).length
  ).toBeGreaterThanOrEqual(17);
  for (const spec of direct) {
    expect(
      result.explanations[spec]?.some(line => line.includes(` <- ${runtime} <- ${spec}`))
    ).toBe(true);
  }
  expect(result.typecheckRoots).not.toContain(runtime);
});

it('selects the real website scripts and const-imported scene consumers', () => {
  const extract = 'website/scripts/extract-inventory.ts';
  const plugin = 'website/build/catalog-plugin.ts';
  const scene = 'website/src/gpu/runs/entries/network-routing-access/network-cost-table.ts';
  const sceneSpec = `${analysisTests}/gpu-network/network-cost-table/network-cost-table-website.node.spec.ts`;
  expect(graph.files.has(extract)).toBe(true);
  expect(graph.files.has(plugin)).toBe(true);
  for (const tier of ['focused', 'affected'] as const) {
    expect(plan(extract, tier, false).node).toContain(
      `${administration}/core-api-exceptions.node.spec.ts`
    );
    expect(plan(plugin, tier, false).node).toContain(
      `${ontology}/analysis-experience/website-analysis-metadata.node.spec.ts`
    );
    expect(plan(scene, tier, false).node).toContain(sceneSpec);
  }
});

it('selects and typechecks real consumers of modified and deleted declaration references', () => {
  const path = 'website/src/env.d.ts';
  const spec = `${ontology}/analysis-experience/website-analysis-metadata.node.spec.ts`;
  expect(graph.files.has(path)).toBe(false);
  expect(graph.importersOf(path, {includeGlobs: false})).toContain(spec);
  for (const status of ['M', 'D'] as const) {
    const result = plan(path, 'focused', false, status);
    expect(result.node).toContain(spec);
    expect(result.typecheckRoots).toContain(spec);
  }
});

it('selects terrain fixture provenance readers and the deleted experiment script guard', () => {
  const dataLock = 'scripts/data-cache/data-lock.json';
  const research = 'scripts/experiments/vecchia-float32.mjs';
  expect(plan(dataLock, 'focused', false).node).toEqual(
    expect.arrayContaining(
      [5, 6, 7].map(
        round => `${analysisTests}/gpu-terrain/parity-wp5-round${round}.parity.node.spec.ts`
      )
    )
  );
  expect(plan(research, 'focused', false, 'D').node).toContain(
    `${administration}/doc-publication.node.spec.ts`
  );
});

it('routes marked and fragment-only real WGSL through the slow guard', () => {
  const guard = `${administration}/wgsl-reserved-identifiers.node.spec.ts`;
  for (const shader of ['adam-step-wgsl.ts', 'cell-key-wgsl.ts']) {
    const path = `modules/analysis/src/analysis-core/kernels/${shader}`;
    expect(graph.files.get(path)?.containsWgsl).toBe(true);
    const result = plan(path, 'focused', false, 'M', new Set([guard]));
    expect(result.deferredSlow).toContain(guard);
    expect(result.deferredStructure).not.toContain(guard);
  }
});

it('marks generated coordinate-encoder bindings for the WGSL guard', () => {
  const path = 'modules/analysis/src/analysis-core/kernels/gpu-fitting-coordinate-encoder.ts';
  const guard = `${administration}/wgsl-reserved-identifiers.node.spec.ts`;
  expect(graph.files.get(path)?.containsWgsl).toBe(true);
  expect(plan(path, 'focused', false, 'M', new Set([guard])).deferredSlow).toContain(guard);
});

it('covers standalone WGSL inputs under every reserved-identifiers scan root', () => {
  expect(wgslRoots.filter(prefix => !treeScans.get(prefix)?.includes(reservedIdentifiers))).toEqual(
    []
  );
  for (const prefix of wgslRoots) {
    const probe = `${prefix}/test-selection-new-directory/reserved-identifiers.wgsl`;
    expect(graph.hasFile?.(probe)).toBe(false);
    expect(plan(probe, 'affected', undefined, 'A').node).toContain(reservedIdentifiers);
  }
});

it('keeps tier run lists, candidates and typecheck roots monotone over both seeded samples', () => {
  // Preserve the exact reviewed draws as the inventory changes.
  const reviewerSeed4242 = [
    'modules/lenses/src/computation-lenses/scenarios/gpu-spatial-analysis/spatial-join-candidates.lens.ts',
    'modules/analysis/src/dataframe-analysis/calendar-buckets/time-zone-transitions.ts',
    'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/space-time-kriging-outputs.ts',
    'modules/lenses/src/computation-lenses/scenarios/gpu-dataframe/ripley-envelope.lens.ts',
    'modules/analysis/src/raster-analysis/gpu-raster-reconstruction.ts',
    'modules/analysis/src/gpu-spatial-analysis/spatial-regression/regression-row-tiles.ts',
    'modules/lenses/src/computation-lenses/scenarios/gpu-spatial-analysis/group-geometry.lens.ts',
    'modules/lenses/src/computation-views/scales/ramps.ts',
    'modules/analysis/src/gpu-spatial-analysis/urban-morphology/visibility-graph-point-grid.ts',
    'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample-operation.ts',
    'modules/analysis/src/gpu-terrain/terrain-illumination/terrain-horizon-parameters.ts',
    'modules/lenses/src/computation-lenses/scenarios/gpu-network/network-facility-optimization.example.ts',
    'modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/gpu-utilization-volume-isopleths-kernels.ts',
    'modules/analysis/src/gpu-terrain/terrain-features/gpu-terrain-peak-prominence.ts',
    'modules/analysis/src/raster-analysis/raster-time-series/raster-stream-parameters.ts',
    'modules/analysis/test/gpu-spatial-analysis/spatial-regionalization/regionalization-audit-twins-fixtures.ts',
    'modules/analysis/test/gpu-spatial-analysis/geometry-predicates/gpu-geometry-predicates-harness.ts',
    'modules/analysis/test/gpu-spatial-analysis/trajectory-cleaning/trajectory-output-oracle-utils.ts',
    'modules/kepler/test/workflows/workflow-raster-handoff-fixtures.ts',
    'modules/analysis/test/gpu-spatial-analysis/dot-density/dot-density-cpu.ts',
    'modules/analysis/src/gpu-network/adjacency-matrix/index.ts',
    'modules/analysis/src/dataframe-analysis/pair-statistics/index.ts',
    'modules/analysis/src/gpu-spatial-analysis/polygon-overlay/index.ts',
    'modules/analysis/src/gpu-spatial-analysis/minimum-bounds/index.ts',
    'modules/analysis/src/dataframe-analysis/column-classification/index.ts'
  ];
  const sourceSeed20261120 = [
    'modules/analysis/src/analysis-core/contracts/analysis-execution-planning.ts',
    'modules/analysis/src/analysis-core/graph-support/arrow-analytics-wide-numeric.ts',
    'modules/analysis/src/analysis-core/kernels/spatial-wgsl-point-helpers.ts',
    'modules/analysis/src/analysis-core/kernels/symmetric-eigen.ts',
    'modules/analysis/src/analysis-core/polygon-triangulation/polygon-triangulation-monotone.ts',
    'modules/analysis/src/dataframe-analysis/composite-indicators/gpu-inequality.ts',
    'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit.ts',
    'modules/analysis/src/dataframe-analysis/time-words-relative/index.ts',
    'modules/analysis/src/gpu-network/k-shortest-paths/k-shortest-paths-wgsl.ts',
    'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/cpu-rank-markov-operation.ts',
    'modules/analysis/src/gpu-spatial-analysis/geometry-measures/cpu-geodesic-pairs-operation.ts',
    'modules/analysis/src/gpu-spatial-analysis/location-allocation/location-allocation-sparse.ts',
    'modules/analysis/src/gpu-spatial-analysis/map-coloring/gpu-map-coloring.ts',
    'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-continuous-spatial-sample.ts',
    'modules/analysis/src/gpu-spatial-analysis/polygon-coverage-topology/index.ts',
    'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gaussian-random-field-parameters.ts',
    'modules/analysis/src/gpu-spatial-analysis/spatial-join/prepare-geometry-input.ts',
    'modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-skater-regions-operation.ts',
    'modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-ward-regions.ts',
    'modules/analysis/src/gpu-spatial-analysis/trajectory-analysis/index.ts',
    'modules/analysis/src/raster-analysis/flow-texture/streamlines-parameters.ts',
    'modules/analysis/src/raster-analysis/polygon-rasterization/gpu-raster-join.ts',
    'modules/analysis/src/raster-analysis/raster-morphology/index.ts',
    'modules/analysis/src/raster-analysis/raster-zonal-statistics/cpu-raster-fractional-zonal-distribution-operation.ts',
    'modules/analysis/src/raster-analysis/raster-zonal-statistics/raster-zonal-fused-statistics.ts',
    'modules/kepler/src/curated/samples/regional-raster-change.ts',
    'modules/kepler/src/workflows/workflow-analysis-search.ts',
    'modules/lenses/src/computation-lenses/scenarios/gpu-spatial-analysis/spatial-lag.example.ts',
    'modules/lenses/src/computation-views/views/timing-view.ts',
    'modules/lenses/src/gpu-spatial-analysis/computation-pack/views/moran-scatter.ts'
  ];
  const missing: string[] = [];
  const budget = {maxNode: 12, maxHeadless: 6};
  const candidates = (selection: ReturnType<typeof plan>) =>
    new Set([
      ...selection.node,
      ...selection.headless,
      ...selection.deferredSlow,
      ...selection.deferredStructure,
      ...selection.dropped
    ]);
  for (const path of [...new Set([...reviewerSeed4242, ...sourceSeed20261120])]) {
    expect(graph.files.has(path), path).toBe(true);
    for (const exportsChanged of [false, true]) {
      const plans = (['static', 'focused', 'affected'] as const).map(tier =>
        plan(path, tier, exportsChanged, 'M', undefined, budget)
      );
      for (let index = 1; index < plans.length; index++) {
        const lower = plans[index - 1];
        const higher = plans[index];
        const higherCandidates = candidates(higher);
        const higherRoots = new Set(higher.typecheckRoots);
        for (const project of ['node', 'headless'] as const) {
          for (const spec of lower[project]) {
            if (!higher[project].includes(spec))
              missing.push(
                `${path} ${exportsChanged} ${lower.tier} → ${higher.tier} ${project} run ${spec}`
              );
          }
        }
        for (const spec of candidates(lower)) {
          if (!higherCandidates.has(spec))
            missing.push(`${path} ${exportsChanged} ${lower.tier} → ${higher.tier} spec ${spec}`);
        }
        for (const root of lower.typecheckRoots) {
          if (!higherRoots.has(root))
            missing.push(`${path} ${exportsChanged} ${lower.tier} → ${higher.tier} root ${root}`);
        }
      }
    }
  }
  expect(missing).toEqual([]);
}, 20_000);

it('bounds the focused structural distance-field edit with unknown old names', () => {
  const path = 'modules/analysis/src/raster-analysis/distance-field/index.ts';
  const content = plan(path, 'focused', false);
  const structural = plan(path, 'focused');
  // The website settlement spec follows the run registry into the raster family.
  expect(structural.node).toEqual(
    expect.arrayContaining([...distanceFieldAddedNodeSpecs, ...distanceFieldAddedStructuralSpecs])
  );
  expect(structural.headless).toEqual(expect.arrayContaining(distanceFieldAddedHeadlessSpecs));
  const addedSpecs = distanceFieldAddedSpecCount + distanceFieldAddedStructuralSpecs.length;
  expect(structural.node.length + structural.headless.length).toBeLessThanOrEqual(167 + addedSpecs);
  expect(structural.typecheckRoots).toEqual(
    expect.arrayContaining([
      ...distanceFieldAddedTypecheckRoots,
      ...distanceFieldAddedStructuralSpecs
    ])
  );
  const addedTypecheckRootCount =
    distanceFieldAddedTypecheckRoots.length + distanceFieldAddedStructuralSpecs.length;
  expect(structural.typecheckRoots.length - addedTypecheckRootCount).toBeLessThanOrEqual(
    2 * (content.typecheckRoots.length - distanceFieldAddedTypecheckRoots.length)
  );
});

it('walks the terrain-illumination barrel inline type reference at affected', () => {
  const path =
    'modules/analysis/src/gpu-terrain/terrain-illumination/terrain-horizon-parameters.ts';
  const result = plan(path, 'affected', false);
  expect(result.headless).toEqual(
    expect.arrayContaining([
      `${analysisTests}/gpu-terrain/parity-wp5-round8-composites.parity.spec.ts`,
      `${analysisTests}/gpu-terrain/terrain-output-secondary.spec.ts`
    ])
  );
});
