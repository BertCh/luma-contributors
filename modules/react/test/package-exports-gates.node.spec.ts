// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync
} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, matchesGlob, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {afterEach, beforeEach, expect, test} from 'vitest';
import {buildPlan, parseArguments, runPlan} from '../../../scripts/test-changed.mjs';
import {
  BENCHMARK_PATTERNS,
  BROWSER_TEST_PATTERNS,
  buildVerificationStepArguments,
  captureQualificationIdentity,
  listTestFiles,
  NODE_TEST_PATTERNS,
  planNodeChunks,
  VERIFICATION_STEPS
} from '../../../scripts/verification-policy.mjs';

// Track the inputs copied into the fixtures without watching the whole checkout.
const TYPECHECK_RUNNER = new URL('../../../scripts/typecheck-tests.mjs', import.meta.url);
const VERIFICATION_POLICY = new URL('../../../scripts/verification-policy.mjs', import.meta.url);
const TEST_SELECTION = new URL('../../../scripts/test-selection/', import.meta.url);
const INSTALLED_DEPENDENCIES = new URL('../../../node_modules/', import.meta.url);
const CONTRACT_CHECKER = fileURLToPath(
  new URL('../../../scripts/check-contributor-contract.mjs', import.meta.url)
);
const REACT_WORKSPACE = 'modules/react';
const REACT_EXAMPLE = 'examples/deck/react-spatial-analysis';
let fixture: string;

beforeEach(() => {
  fixture = mkdtempSync(join(tmpdir(), 'react-package-gates-'));
});

afterEach(() => {
  rmSync(fixture, {recursive: true, force: true});
});

function writeFixture(relativePath: string, contents: string): void {
  const file = join(fixture, relativePath);
  mkdirSync(dirname(file), {recursive: true});
  writeFileSync(file, contents);
}

test('generates a separate full-example project and inventories its application and Vite roots', () => {
  const application = `${REACT_EXAMPLE}/src/app.tsx`;
  const exampleSpec = `${REACT_EXAMPLE}/src/example.node.spec.ts`;
  const viteConfiguration = `${REACT_EXAMPLE}/vite.config.ts`;
  const reactSpec = `${REACT_WORKSPACE}/test/runtime.spec.tsx`;
  writeFixture('tsconfig.json', '{}');
  writeFixture('test/spec-exclusions.json', '{}');
  writeFixture('website/tsconfig.json', '{}');
  writeFixture('website/src/env.d.ts', 'export {};');
  writeFixture(`${REACT_EXAMPLE}/package.json`, '{}');
  writeFixture(`${REACT_EXAMPLE}/tsconfig.json`, '{"include":["src", "vite.config.ts"]}');
  for (const file of [application, exampleSpec, viteConfiguration, reactSpec])
    writeFixture(file, 'export {};');
  mkdirSync(join(fixture, 'scripts'));
  symlinkSync(fileURLToPath(TEST_SELECTION), join(fixture, 'scripts/test-selection'));
  symlinkSync(fileURLToPath(INSTALLED_DEPENDENCIES), join(fixture, 'node_modules'));
  copyFileSync(TYPECHECK_RUNNER, join(fixture, 'scripts/typecheck-tests.mjs'));
  copyFileSync(VERIFICATION_POLICY, join(fixture, 'scripts/verification-policy.mjs'));
  const result = spawnSync(process.execPath, ['scripts/typecheck-tests.mjs', '--generate-only'], {
    cwd: fixture,
    encoding: 'utf8',
    timeout: 15000
  });
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0);
  const inventory = JSON.parse(
    readFileSync(join(fixture, '.typecheck/test-family-stages.json'), 'utf8')
  );
  const stageConfiguration = '.typecheck/test-families/react-spatial-analysis.json';
  expect(inventory).toEqual([
    {
      label: 'React spatial analysis example',
      configuration: stageConfiguration,
      files: [application, exampleSpec, viteConfiguration]
    }
  ]);
  const stage = JSON.parse(readFileSync(join(fixture, stageConfiguration), 'utf8'));
  expect(stage.extends).toBe(`../../${REACT_EXAMPLE}/tsconfig.json`);
  expect(stage.compilerOptions.tsBuildInfoFile).toBe('./react-spatial-analysis.tsbuildinfo');
  const specStage = JSON.parse(
    readFileSync(join(fixture, '.typecheck/tsconfig.example-specs.json'), 'utf8')
  );
  expect(specStage.include).toEqual(['../website/src/env.d.ts', `../${reactSpec}`]);

  const scoped = spawnSync(
    process.execPath,
    ['scripts/typecheck-tests.mjs', '--generate-only', '--roots', '-'],
    {cwd: fixture, encoding: 'utf8', input: `${exampleSpec}\n`, timeout: 15000}
  );
  expect(scoped.status, `${scoped.stdout}${scoped.stderr}`).toBe(0);
  const scopedConfiguration = JSON.parse(
    readFileSync(join(fixture, '.typecheck/scoped/tsconfig.example-specs.json'), 'utf8')
  );
  expect(scopedConfiguration.include).toEqual([
    '../../website/src/env.d.ts',
    `../../${exampleSpec}`
  ]);
}, 20000);

test('records the different React versions resolved by the workspace and example', () => {
  writeFixture('modules/analysis/package.json', '{}');
  writeFixture(`${REACT_WORKSPACE}/package.json`, '{"peerDependencies":{"react":"^19.0.0"}}');
  writeFixture(`${REACT_EXAMPLE}/package.json`, '{"dependencies":{"react":"^19.0.0"}}');
  writeFixture(
    'node_modules/react/package.json',
    '{"name":"react","version":"19.2.0","exports":{"import":"./index.js"}}'
  );
  writeFixture('node_modules/react/index.js', 'export {};');
  const exampleInstallation = `${REACT_EXAMPLE}/node_modules/react/package.json`;
  writeFixture(exampleInstallation, '{"name":"react","version":"19.3.0"}');
  const before = captureQualificationIdentity(fixture);
  expect(before.resolvedReactDependencies).toEqual({
    [REACT_WORKSPACE]: {geotiff: null, react: '19.2.0'},
    [REACT_EXAMPLE]: {geotiff: null, react: '19.3.0'}
  });

  writeFixture(exampleInstallation, '{"name":"react","version":"19.3.1"}');
  const after = captureQualificationIdentity(fixture);
  expect(after.resolvedReactDependencies[REACT_EXAMPLE]).toEqual({geotiff: null, react: '19.3.1'});
  expect(after.resolvedWorkspaceDependencies).toEqual(before.resolvedWorkspaceDependencies);
  expect(Object.keys(after.resolvedWorkspaceDependencies)).toEqual(['analysis']);
  expect(after.contentSha256).toBe(before.contentSha256);
  expect(after.identitySha256).not.toBe(before.identitySha256);
}, 15000);

test('changes qualification identity when only the hoisted GeoTIFF installation changes', () => {
  writeFixture(`${REACT_WORKSPACE}/package.json`, '{}');
  writeFixture(`${REACT_EXAMPLE}/package.json`, '{}');
  const installation = 'node_modules/geotiff/package.json';
  writeFixture(installation, '{"name":"geotiff","version":"2.1.3"}');
  const before = captureQualificationIdentity(fixture);
  expect(before.resolvedReactDependencies).toEqual({
    [REACT_WORKSPACE]: {geotiff: '2.1.3'},
    [REACT_EXAMPLE]: {geotiff: '2.1.3'}
  });

  writeFixture(installation, '{"name":"geotiff","version":"2.1.4"}');
  const after = captureQualificationIdentity(fixture);
  expect(after.resolvedReactDependencies).toEqual({
    [REACT_WORKSPACE]: {geotiff: '2.1.4'},
    [REACT_EXAMPLE]: {geotiff: '2.1.4'}
  });
  expect(after.contentSha256).toBe(before.contentSha256);
  expect(after.identitySha256).not.toBe(before.identitySha256);
}, 15000);

test('changes qualification identity when only the raster decoder’s nested GeoTIFF changes', () => {
  writeFixture(
    `${REACT_WORKSPACE}/package.json`,
    '{"dependencies":{"@loaders.gl/raster":"5.0.7"}}'
  );
  writeFixture(`${REACT_EXAMPLE}/package.json`, '{}');
  const raster = 'node_modules/@loaders.gl/raster';
  writeFixture(`${raster}/package.json`, '{"name":"@loaders.gl/raster","version":"5.0.7"}');
  writeFixture('node_modules/geotiff/package.json', '{"name":"geotiff","version":"2.1.3"}');
  const nested = `${raster}/node_modules/geotiff/package.json`;
  writeFixture(nested, '{"name":"geotiff","version":"2.1.4"}');
  const before = captureQualificationIdentity(fixture);
  expect(before.resolvedReactRasterGeoTIFF).toEqual({
    [REACT_WORKSPACE]: '2.1.4',
    [REACT_EXAMPLE]: '2.1.4'
  });

  writeFixture(nested, '{"name":"geotiff","version":"2.1.5"}');
  const after = captureQualificationIdentity(fixture);
  expect(after.resolvedReactRasterGeoTIFF).toEqual({
    [REACT_WORKSPACE]: '2.1.5',
    [REACT_EXAMPLE]: '2.1.5'
  });
  expect(after.resolvedReactDependencies).toEqual(before.resolvedReactDependencies);
  expect(after.contentSha256).toBe(before.contentSha256);
  expect(after.identitySha256).not.toBe(before.identitySha256);
}, 15000);

test('assigns React Node specs to a dedicated one-worker verify chunk', () => {
  const lensesSpec = 'modules/lenses/test/sample.node.spec.ts';
  const reactSpec = 'modules/react/test/sample.node.spec.ts';
  expect(planNodeChunks([lensesSpec, reactSpec])).toEqual([
    {name: 'lenses', files: [lensesSpec], maxWorkers: 2},
    {name: 'react', files: [reactSpec], maxWorkers: 1}
  ]);
});

test('verifies the React spatial analysis example specs in the React Node chunk', () => {
  const directory = `${REACT_EXAMPLE}/src`;
  const exampleSpec = `${directory}/analysis.node.spec.ts`;
  const browserSpec = `${directory}/analysis.spec.ts`;
  const perceptionSpec = 'examples/perception/test/sample.node.spec.ts';
  const reactSpec = 'modules/react/test/sample.node.spec.ts';
  for (const file of [exampleSpec, browserSpec, perceptionSpec, reactSpec]) {
    writeFixture(file, 'export {};');
  }
  const nodeFiles = listTestFiles(fixture, 'node', {});
  expect(nodeFiles).toEqual([exampleSpec, perceptionSpec, reactSpec]);
  expect(NODE_TEST_PATTERNS.some(pattern => matchesGlob(exampleSpec, pattern))).toBe(true);
  expect(listTestFiles(fixture, 'headless', {})).toEqual([]);
  expect(BROWSER_TEST_PATTERNS.some(pattern => matchesGlob(browserSpec, pattern))).toBe(false);
  expect(planNodeChunks(nodeFiles)).toEqual([
    {name: 'perception-examples', files: [perceptionSpec], maxWorkers: 1},
    {name: 'react', files: [exampleSpec, reactSpec], maxWorkers: 1}
  ]);
});

test('sends a selected example Node spec to the focused typechecker through --roots', async () => {
  const exampleSpec = `${REACT_EXAMPLE}/src/nested/analysis.node.spec.tsx`;
  writeFixture(exampleSpec, 'export {};');
  writeFixture('scripts/typecheck-tests.mjs', "'--roots';");
  writeFixture(
    'selector.mjs',
    `export function selectTests({testFiles}) {
      return {
        node: [], headless: [], typecheckRoots: testFiles.node, lintFiles: [], checks: [],
        steps: [], reasons: [], deferredSlow: [], dropped: [], uncovered: [], explanations: {}
      };
    }`
  );
  const plan = await buildPlan(parseArguments(['--root', fixture, '--files', exampleSpec]), {
    LUMA_CONTRIBUTORS_TEST_SELECTOR: 'selector.mjs'
  });
  expect(plan.typecheckRoots).toEqual([exampleSpec]);
  const calls: string[][] = [];
  const result = await runPlan(plan, {
    write: () => {},
    runCommand: async command => {
      calls.push(command.arguments_);
      const [script, flag, roots] = command.arguments_;
      expect(script).toBe('scripts/typecheck-tests.mjs');
      expect(flag).toBe('--roots');
      expect(JSON.parse(readFileSync(resolve(fixture, roots), 'utf8'))).toEqual([exampleSpec]);
      return {
        exitCode: 0,
        stdout: 'typecheck-tests: example; compiler running (fixture)\n',
        stderr: ''
      };
    }
  });
  expect(result.exitCode, result.summary).toBe(0);
  expect(calls).toHaveLength(1);
});

test('runs generated chart field verification as its own read-only gate', () => {
  const step = 'check-contributor-chart-fields';
  const index = VERIFICATION_STEPS.indexOf(step);
  expect(VERIFICATION_STEPS.slice(index - 1, index + 2)).toEqual([
    'check-contributor-contract',
    step,
    'typecheck'
  ]);
  expect(buildVerificationStepArguments(step)).toEqual([
    'exec',
    'node',
    'scripts/generate-contributor-chart-fields.mjs',
    '--check'
  ]);
});

test('classifies TSX specs the same way in the disk inventory and Vitest globs', () => {
  const nodeSpec = 'modules/react/test/runtime.node.spec.tsx';
  const browserSpec = 'modules/react/test/component.spec.tsx';
  const benchmarkSpec = 'modules/react/test/render-bench.spec.tsx';
  for (const file of [nodeSpec, browserSpec, benchmarkSpec]) writeFixture(file, 'export {};');
  expect(listTestFiles(fixture, 'node', {})).toEqual([nodeSpec]);
  expect(listTestFiles(fixture, 'headless', {})).toEqual([browserSpec]);
  expect(listTestFiles(fixture, 'benchmarks', {})).toEqual([benchmarkSpec]);
  expect(NODE_TEST_PATTERNS.some(pattern => matchesGlob(nodeSpec, pattern))).toBe(true);
  expect(BROWSER_TEST_PATTERNS.some(pattern => matchesGlob(browserSpec, pattern))).toBe(true);
  expect(NODE_TEST_PATTERNS.some(pattern => matchesGlob(browserSpec, pattern))).toBe(false);
  expect(BENCHMARK_PATTERNS.some(pattern => matchesGlob(benchmarkSpec, pattern))).toBe(true);
});

function prepareContractChecker() {
  writeFixture('modules/analysis/package.json', '{"exports":{".":"./dist/index.js"}}');
  writeFixture('modules/analysis/src/index.ts', 'export {};');
  mkdirSync(join(fixture, 'modules/analysis/src/gpu-spatial-analysis/ontology'), {recursive: true});
  mkdirSync(join(fixture, 'scripts'));
  return (...argumentsList: string[]) =>
    spawnSync(process.execPath, [CONTRACT_CHECKER, '--no-cache', ...argumentsList], {
      cwd: fixture,
      encoding: 'utf8',
      timeout: 10000
    });
}

test('reports shared React contract departures and recognizes their exact baseline sites', () => {
  const runChecker = prepareContractChecker();
  const source = 'modules/react/src/component.tsx';
  writeFixture(source, 'export class GPUView { getCommandNodes() {} }\nexport class ErrorView {}');
  const unreviewed = runChecker('--paths', 'modules/react/src');
  expect(unreviewed.status, unreviewed.stderr).toBe(1);
  expect(unreviewed.stdout).toContain(`NEW multiple-classes ${source}:1 x2`);
  expect(unreviewed.stdout).not.toContain('NEW missing-producer-declaration');
  expect(unreviewed.stdout).not.toContain('NEW unregistered-contributor');
  const recorded = runChecker('--update-baseline', '--reason', 'Existing view and error classes.');
  expect(recorded.status, recorded.stderr).toBe(0);
  const reviewed = runChecker('--all', '--paths', 'modules/react/src');
  expect(reviewed.status, reviewed.stderr).toBe(0);
  expect(reviewed.stdout).toContain(`multiple-classes ${source}:1 x2`);
  expect(reviewed.stdout).toContain('contributor-contract: no new findings');
}, 15000);

test('rejects authored React compute kernels while allowing rendering shaders', () => {
  const runChecker = prepareContractChecker();
  const source = 'modules/react/src';
  const rendering = `${source}/rendering.ts`;
  writeFixture(
    rendering,
    [
      "import * as kernels from '@luma-contributors/analysis/analysis-core';",
      "export const vertex = '/* @compute is for compute */ @vertex fn vertexMain() {}';",
      'export const fragment = `@fragment fn fragmentMain() {}`;',
      'export const render = () => { const kernels = {createWGSLKernelNode() {}}; kernels.createWGSLKernelNode(); };'
    ].join('\n')
  );
  writeFixture(`${source}/rendering.wgsl`, '@fragment fn fragmentMain() {}');
  const rule = 'react-compute-kernel';
  const accepted = runChecker('--rule', rule, '--paths', source);
  expect(accepted.status, accepted.stderr).toBe(0);

  const calls = `${source}/calls.tsx`;
  writeFixture(
    calls,
    [
      "import {createWGSLKernelNode, createWGSLKernelNode as makeKernel} from '@luma-contributors/analysis/analysis-core';",
      "import * as kernels from '@luma-contributors/analysis/analysis-core';",
      'createWGSLKernelNode();',
      'makeKernel();',
      'kernels.createWGSLKernelNode();',
      "const start = kernels['createWGSLKernelNode']; start();",
      'const {createWGSLKernelNode: dispatch} = kernels; dispatch();'
    ].join('\n')
  );
  const inline = `${source}/inline.ts`;
  writeFixture(inline, 'export const shader = `@compute @workgroup_size(${size}) fn run() {}`;');
  const standalone = `${source}/kernel.wgsl`;
  writeFixture(standalone, '@compute @workgroup_size(1) fn run() {}');
  const forbidden = runChecker('--rule', rule, '--paths', source);
  expect(forbidden.status).toBe(1);
  expect(forbidden.stdout).toContain(`NEW ${rule} ${calls}:3 x5`);
  expect(forbidden.stdout).toContain(`NEW ${rule} ${inline}:1`);
  expect(forbidden.stdout).toContain(`NEW ${rule} ${standalone}:1`);
  expect(forbidden.stdout).not.toContain(rendering);
  const baseline = runChecker('--update-baseline', '--reason', 'Fixture');
  expect(baseline.status).toBe(1);
  expect(baseline.stderr).toContain(`Rules with zero baselines cannot be baselined: ${rule}`);
}, 15000);
