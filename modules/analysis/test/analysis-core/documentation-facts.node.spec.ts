// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {expect, it} from 'vitest';
import {resolveNodeHeapOptions} from '../../../../scripts/verification-policy.mjs';
import {GPU_NETWORK_COARSENING_MAXIMUM_GROUP_CAPACITY} from '../../src/gpu-network/network-coarsening/gpu-network-coarsening';

const REPOSITORY_ROOT = resolve(import.meta.dirname, '../../../..');

function readRepositoryFile(path: string): string {
  return readFileSync(resolve(REPOSITORY_ROOT, path), 'utf8');
}

function readNumericConstant(path: string, name: string): number {
  const declaration = readRepositoryFile(path).match(
    new RegExp(`const ${name} = (0x[\\da-f]+|\\d+);`, 'i')
  );
  expect(declaration, `${path}: ${name}`).not.toBeNull();
  return Number(declaration![1]);
}

it('final2 G9 documents runtime-only exclusions independently from the 8192 MiB default typecheck heap', () => {
  const manifest = JSON.parse(readRepositoryFile('test/kepler-compute-example-specs.json'));
  // The two lists are independent; the GeoTIFF spec decodes with the example's declared utif, so
  // it both runs by default and is typechecked.
  expect(typeof manifest.excludedFromRuns).toBe('object');
  expect(typeof manifest.excludedFromTypecheck).toBe('object');
  const geotiffSpec = 'modules/kepler/test/interpolation-geotiff.node.spec.ts';
  expect(manifest.excludedFromRuns[geotiffSpec]).toBeUndefined();
  expect(manifest.excludedFromTypecheck[geotiffSpec]).toBeUndefined();
  expect(manifest.description).toContain('runtime only');
  expect(manifest.description).toContain('8192 MiB');
  expect(manifest.description).not.toMatch(/16 GB|left out of vitest and of the test typecheck/);
  expect(resolveNodeHeapOptions('')).toBe('--max-old-space-size=8192');
});

it('documents every direct lenses dependency and luma peer', () => {
  const manifest = JSON.parse(readRepositoryFile('modules/lenses/package.json'));
  const dependencies = readRepositoryFile('modules/lenses/README.md')
    .split('## Dependencies')[1]
    .split('## Conventions')[0];
  for (const name of [
    ...Object.keys(manifest.dependencies),
    ...Object.keys(manifest.peerDependencies)
  ]) {
    expect(dependencies, name).toContain(name);
  }
});

it('keeps the examples off the retired deck.gl 9.4 core patch', () => {
  // The showcase and explorer moved to deck.gl 10; Kepler's own deck.gl 9.4.1 needs no extension.
  expect(readRepositoryFile('.yarnrc.yml')).not.toMatch(/@deck\.gl\/core@9/);
  for (const example of ['spatial-analysis-showcase', 'spatial-analysis-explorer']) {
    const manifest = JSON.parse(readRepositoryFile(`examples/deck/${example}/package.json`));
    expect(manifest.dependencies['@deck.gl/core'], example).not.toMatch(/9\.4/);
  }
});

it('distinguishes panel-error effects and shipped tiled Rank Markov diagnostics', () => {
  const roadmap = readRepositoryFile('dev-docs/roadmap.md');
  const panelRow = roadmap.split('\n').find(line => line.startsWith('| ST03 |'))!;
  expect(panelRow).toContain('takes unit (default), time and two-way fixed effects');
  expect(panelRow).toContain('time and two-way require `predictorCount + periodCount - 1 <= 15`');
  expect(panelRow).toContain("The fixed-effects estimator refuses `effects: 'random'`");
  expect(panelRow).toContain(
    '`GPUSpatialPanelErrorRandomEffectsMaximumLikelihood` fits independent unit random intercepts'
  );
  expect(panelRow).toContain('entity- or time-clustered CR0 covariance from whitened rows');
  expect(panelRow).toContain(
    'GPU and CPU graph operations expose the separate random-intercept fit'
  );
  expect(panelRow).toContain('Panel lag ML supports fixed and random effects');
  expect(panelRow).toContain('slope CR0 by entity or time, with optional grouped labels');
  expect(panelRow).toContain(
    'Fixed-effects GPU CR0 solves against scaled cluster scores near inverse overflow'
  );
  expect(panelRow).toContain(
    'GPU and CPU forms offer optional CR0 for all coefficients with one cluster per entity'
  );
  expect(panelRow).toContain(
    'Dynamic-panel time clustering, grouped labels, small-sample corrections'
  );
  const rankRow = roadmap.split('\n').find(line => line.startsWith('| ST08 |'))!;
  expect(rankRow).toContain('Sparse Rank Markov transition storage');
  expect(rankRow).toContain(
    '`GPUSparseRankMarkov` emits bounded CSR counts of observed transitions'
  );
  expect(rankRow).toContain('Add a stationary solver and diagnostics over resident CSR counts');
  expect(rankRow).toContain(
    '`GPURankMarkov` tiles optional steady-state, state-sparsity and convergence diagnostics above 64 states'
  );
  expect(rankRow).toContain('subject to dense bindings and the steady-state command budget');
});

it('documents the forest total-row maximum separately from per-batch work', () => {
  const maximumRows = readNumericConstant(
    'modules/analysis/src/dataframe-analysis/forest-inference/forest-inference-parameters.ts',
    'GPU_FOREST_INFERENCE_MAXIMUM_ROW_COUNT'
  );
  const documentation = readRepositoryFile('docs/api/forest-inference.md');
  const row = documentation.split('\n').find(line => line.startsWith('| Total rows |'));
  expect(row).toBeDefined();
  expect(Number(row!.split('|')[2].trim().replaceAll(',', ''))).toBe(maximumRows);
  expect(documentation).toContain('per batch');
  expect(documentation).not.toContain('All views\nare single packed buffers');
});

it('permits forest output subviews while documenting logical and aligned separation', () => {
  const documentation = readRepositoryFile('docs/api/forest-inference.md');
  expect(documentation).toContain('Output views may share a physical buffer');
  expect(documentation).toContain('logical output ranges');
  expect(documentation).toContain('aligned storage-binding ranges');
  expect(documentation).not.toContain('Output buffers must\nbe distinct');
});

it('documents total codec pixels and both sides of the per-contributor chunk budget', () => {
  const documentation = readRepositoryFile('docs/api/gpu-raster/raster-embedding-codecs.md');
  expect(documentation).toContain('total pixelCount is at most 4,294,967,295');
  expect(documentation).toContain('1 + dispatchesPerChunk × nonemptyChunks ≤ 32,768');
  for (const [name, dispatches] of [
    ['Encode', 2],
    ['Decode', 1]
  ] as const) {
    const accepted = Math.floor((32768 - 1) / dispatches);
    expect(documentation).toContain(
      `| ${name} | ${dispatches} | ${accepted.toLocaleString('en-US')} | ${(accepted + 1).toLocaleString('en-US')} |`
    );
  }
});

it('distinguishes executor CPU snapshots from the row helper packing copy', () => {
  const documentation = readRepositoryFile('dev-docs/contributor-contract.md');
  expect(documentation).toContain('CPU-only stages also materialize callback chunk snapshots');
  expect(documentation).toContain('Borrows the callback snapshot for one chunk');
  expect(documentation).toContain('additional packed copy');
});

it('binds separate loss causes and a completeness certificate in the local inference example', () => {
  const documentation = readRepositoryFile('docs/api/gpu-spatial-analysis-cross-reference.md');
  const section = documentation.split('### Local inference and rate outputs')[1]?.split('\n## ')[0];
  expect(section).toContain('overflow: permutationOverflow');
  expect(section).toContain('weightsOverflow: permutationWeightsOverflow');
  expect(section).toContain('candidateOverflow: permutationCandidateOverflow');
  expect(section).toContain('invalidInput: permutationInvalidInput');
  expect(section).toContain('complete: permutationComplete');
  expect(section).toContain('permutationComplete = 1');
  expect(section).toContain('ineligibleCount: permutationIneligibleCount');
  expect(section).toContain('inference for every eligible');
});

it('routes primary setup instructions to the landed typecheck runner and exclusion manifest', () => {
  const readme = readRepositoryFile('README.md');
  const agents = readRepositoryFile('AGENTS.md');
  const runner = readRepositoryFile('scripts/typecheck-tests.mjs');
  for (const documentation of [readme, agents]) {
    expect(documentation).toContain('scripts/typecheck-tests.mjs');
    expect(documentation).toContain('test/kepler-compute-example-specs.json');
  }
  if (runner.includes("'example-backed specs'")) {
    expect(readme).toContain('example-backed');
    expect(readme).toContain('excludedFromTypecheck');
  }
  expect(readme).not.toContain(
    'tests, minus the kepler-compute example specs; same memory setting'
  );
  expect(agents).not.toContain('needs the same NODE_OPTIONS');
});

it('describes preserved caller options and the current default heap without obsolete overrides', () => {
  const callerOptions = '--trace-warnings --max-old-space-size=256';
  expect(resolveNodeHeapOptions(callerOptions)).toBe(callerOptions);
  expect(resolveNodeHeapOptions('')).toBe('--max-old-space-size=8192');
  const readme = readRepositoryFile('README.md');
  expect(readme).not.toMatch(/overrides\s+`NODE_OPTIONS`/);
  expect(readme).not.toMatch(/16,384,\s*16,384\s+and\s+8,192/);
  expect(readme).toContain('preserves all caller');
  expect(readme).toContain('8,192 MiB');
  expect(readme).toContain('family');
});

it('states the coarsening addressing ceiling and the existing 131072-group coverage', () => {
  const guide = readRepositoryFile('docs/api/gpu-network/operators.md')
    .split('### `GPUNetworkCoarsening`')[1]
    .split('\n### ')[0];
  expect(guide).toContain('GPU_NETWORK_COARSENING_MAXIMUM_GROUP_CAPACITY');
  expect(guide).toContain(GPU_NETWORK_COARSENING_MAXIMUM_GROUP_CAPACITY.toLocaleString('en-US'));
  expect(guide).toContain('device storage-binding');
  expect(guide).not.toContain('groupCapacity` (at most 65535)');
  expect(guide).toContain('131,072');
  const headless = readRepositoryFile(
    'modules/analysis/test/gpu-network/network-coarsening/gpu-network-coarsening.spec.ts'
  );
  expect(headless).toMatch(/groupCapacity:\s*131072/);
});

it('keeps the codec dimension maximum consistent across the page', () => {
  const maximumDimensions = readNumericConstant(
    'modules/analysis/src/raster-analysis/raster-embeddings/raster-embedding-common.ts',
    'MAXIMUM_RASTER_EMBEDDING_DIMENSIONS'
  );
  const documentation = readRepositoryFile('docs/api/gpu-raster/raster-embedding-codecs.md');
  const limits = documentation.split('## Limits and verification')[1];
  expect(limits).toBeDefined();
  expect(limits).toContain(`1–${maximumDimensions.toLocaleString('en-US')} dimensions`);
  expect(limits).toContain('per chunk');
  expect(limits).not.toContain('Views are single packed buffers');
});

it('qualifies the SCC reference bound with its exact route', () => {
  const maximumExactNodes = readNumericConstant(
    'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts',
    'GPU_NETWORK_STRUCTURE_EXACT_MAXIMUM_NODE_COUNT'
  );
  const documentation = readRepositoryFile('dev-docs/coverage-matrix.md');
  const row = documentation.split('\n').find(line => line.startsWith('| NW-SCC |'));
  expect(row).toBeDefined();
  expect(row).toContain(
    `exact route is limited to ${maximumExactNodes.toLocaleString('en-US')} vertices`
  );
  expect(row).toContain('parallel');
});

function getCoverageRouteIssues(markdown: string): string[] {
  const requirements: Record<string, readonly RegExp[]> = {
    KG02: [
      /indexed route up to 1,073,741,822 rows/,
      /all-pairs reference up to 65,536 rows/,
      /both at most 256 passes/,
      /Device binding and command budgets can impose smaller configurations/
    ],
    KG03: [
      /(?<![\w.,+-])1,024 rows with materialized costs and 8,192 rows with recomputed costs, both with up to 64 classes\b/,
      /tiled double-single route supports 16,384 rows and up to 128 classes when only natural breaks is compiled/
    ],
    EC03: [
      /The raster adapter is exported; its domain and solver limits still apply\./,
      /at most 1,048,576 vertices, 2,097,152 edges/,
      /independent true residual/
    ]
  };
  return Object.entries(requirements).flatMap(([identity, patterns]) => {
    const rows = markdown.split('\n').filter(line => line.split('|')[1]?.trim() === identity);
    if (rows.length !== 1) return [`${identity}: expected exactly one coverage row`];
    const cells = rows[0].split('|').map(cell => cell.trim());
    const issues = patterns
      .filter(pattern => !pattern.test(cells[4]))
      .map(pattern => `${identity}: missing ${pattern.source}`);
    if (identity === 'EC03' && !cells[5].includes('`addRasterResistanceConnectivityRecipe`'))
      issues.push('EC03: missing exported raster adapter');
    return issues;
  });
}

it('CAT-10 pins route-specific Dorling, natural-breaks and raster-resistance coverage rows', () => {
  const markdown = readRepositoryFile('dev-docs/coverage-matrix.md');
  expect(getCoverageRouteIssues(markdown)).toEqual([]);
  const mutations = [
    [
      'KG02',
      markdown.replace(
        'indexed route up to 1,073,741,822 rows, explicit all-pairs reference up to 65,536 rows',
        'indexed route up to 65,536 rows, explicit all-pairs reference up to 1,073,741,822 rows'
      )
    ],
    [
      'KG03',
      markdown.replace(
        '1,024 rows with materialized costs and 8,192 rows with recomputed costs',
        '8,192 rows with materialized costs and 1,024 rows with recomputed costs'
      )
    ],
    [
      'KG03',
      markdown.replace(
        '16,384 rows and up to 128 classes when only natural breaks is compiled',
        '16,384 rows and up to 128 classes for any classification configuration'
      )
    ],
    [
      'EC03',
      markdown.replace('The raster adapter is exported', 'The raster adapter is not exported')
    ],
    ['EC03', markdown.replace('`addRasterResistanceConnectivityRecipe`', '`removedRasterAdapter`')]
  ];
  for (const [identity, mutated] of mutations) {
    expect(mutated).not.toBe(markdown);
    // Keep all original tokens elsewhere: a whole-document token search must not certify a row.
    const issues = getCoverageRouteIssues(
      `${mutated}\n\nOriginal tokens: ${markdown.replaceAll('|', ' ').replaceAll('\n', ' ')}`
    );
    expect(issues.some(issue => issue.startsWith(`${identity}:`))).toBe(true);
  }
});
