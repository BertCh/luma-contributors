// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {execFileSync, spawn, spawnSync, type ChildProcess} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync
} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {
  buildPlan,
  chunkFiles,
  formatPlan,
  parseArguments,
  parseDuration,
  parseNameStatus,
  readHeadlessDurations,
  resolveFamilyDirectory,
  runPlan
} from '../../../../scripts/test-changed.mjs';
import {
  acquireHeadlessLock,
  CLEAR_STALE_LOCK_COMMAND,
  HEADLESS_LOCK_ENV,
  isProcessAlive
} from '../../../../scripts/test-selection/headless-lock.mjs';
import {
  isFullQualificationReceipt,
  listTestFiles
} from '../../../../scripts/verification-policy.mjs';

const ROOT = realpathSync(fileURLToPath(new URL('../../../../', import.meta.url)));
const SCRIPT = new URL('../../../../scripts/test-changed.mjs', import.meta.url);
const GRAPH_MODULE = new URL('../../../../scripts/test-selection/graph.mjs', import.meta.url);
const SELECT_MODULE = new URL('../../../../scripts/test-selection/select.mjs', import.meta.url);
const LEGACY_W4_RUNNING =
  'typecheck-tests: source roots; NODE_OPTIONS=fixture; running (fresh check)';
const SOURCE = 'modules/analysis/src/analysis-core/index.ts';
const CONTRIBUTOR_CHECK = 'check-contributor-contract';
const SCOPED_CONTRACT_NOTE =
  'scoped: cross-file findings outside the changed files are not checked; run the unscoped check (tier affected or yarn verify)';
const NODE_SPECS = [
  'modules/sample/test/family/first.node.spec.ts',
  'modules/sample/test/family/second.node.spec.ts'
];
const HEADLESS_SPECS = [
  'modules/sample/test/family/first.spec.ts',
  'modules/sample/test/family/second.spec.ts'
];
const OUTSIDE_TYPECHECK_ROOTS = [
  'examples/deck/sample/index.ts',
  'modules/sample/src/other.mts',
  'scripts/packed-consumer.cts',
  'scripts/tool.mjs',
  'website/src/index.ts'
];
const directories: string[] = [];
const children: {child: ChildProcess; closed: Promise<number | null>}[] = [];

function createDirectory() {
  const root = realpathSync(mkdtempSync(join(tmpdir(), 'test-changed-')));
  directories.push(root);
  return root;
}

function writeFile(root: string, file: string, contents = '') {
  const path = join(root, file);
  mkdirSync(dirname(path), {recursive: true});
  writeFileSync(path, contents);
  return path;
}

function writeJSON(root: string, file: string, value: unknown) {
  return writeFile(root, file, JSON.stringify(value));
}

function writeExecutable(root: string, name: string, source: string) {
  const file = writeFile(root, `bin/${name}`, `#!/usr/bin/env node\n${source}`);
  chmodSync(file, 0o755);
}

function writeSelector(root: string, selection: Record<string, unknown> = {}) {
  return writeFile(
    root,
    `selector-${randomUUID()}.mjs`,
    `
    export function selectTests({changed, testFiles, budget, graph, rules, tier}) {
      if (!Array.isArray(changed) || !testFiles.node || !(budget.durations instanceof Map))
        throw new Error('unexpected selector inputs');
      return {
        tier, reasons: ['stub reason'], escalation: null, node: [], headless: [],
        deferredSlow: [], dropped: [], uncovered: [], typecheckRoots: [], lintFiles: [],
        checks: [], steps: [], explanations: {},
        ...${JSON.stringify(selection)}
      };
    }
  `
  );
}

function invokeCli(root: string, selector: string | undefined, ...arguments_: string[]) {
  return spawnSync(process.execPath, [fileURLToPath(SCRIPT), '--root', root, ...arguments_], {
    cwd: ROOT,
    env: {...process.env, LUMA_CONTRIBUTORS_TEST_SELECTOR: selector},
    encoding: 'utf8',
    timeout: 32_000
  });
}

function listReceipts(root: string) {
  const directory = join(root, '.typecheck/tiers');
  return existsSync(directory)
    ? readdirSync(directory)
        .filter(file => /^(?:run-|latest)/.test(file))
        .sort()
    : [];
}

function readLatestReceipt(root: string) {
  return JSON.parse(readFileSync(join(root, '.typecheck/tiers/latest.json'), 'utf8'));
}

function runInstrumentedFixture(
  root: string,
  selection: Record<string, unknown>,
  instrumentation: string,
  command: string
) {
  const source = `
    import fs from 'node:fs';
    import {syncBuiltinESMExports} from 'node:module';
    import {resolve} from 'node:path';
    const root = ${JSON.stringify(root)};
    const buildVitestReport = (${buildVitestReport.toString()});
    ${instrumentation}
    syncBuiltinESMExports();
    const {buildPlan, parseArguments, runPlan} = await import(${JSON.stringify(SCRIPT.href)});
    const plan = await buildPlan(parseArguments(['--root', root, '--files',
      ${JSON.stringify(NODE_SPECS[0])}, '--no-lint', '--no-typecheck']));
    const result = await runPlan(plan, {runCommand: async command => {${command}}});
    process.exitCode = result.exitCode;
  `;
  return spawnSync(process.execPath, ['--input-type=module', '-e', source], {
    env: {...process.env, LUMA_CONTRIBUTORS_TEST_SELECTOR: writeSelector(root, selection)},
    encoding: 'utf8',
    timeout: 10_000
  });
}

function makeFixture() {
  const root = createDirectory();
  for (const file of [...NODE_SPECS, ...HEADLESS_SPECS]) writeFile(root, file);
  const lockPath = join(root, 'gpu.lock');
  vi.stubEnv(HEADLESS_LOCK_ENV, lockPath);
  vi.stubEnv('LUMA_CONTRIBUTORS_NO_BROWSER', undefined);
  return {root, lockPath};
}

function findDeadPid() {
  let processId = 999999;
  while (isProcessAlive(processId)) processId++;
  return processId;
}

function writeGpuLockOwner(lockPath: string, pid: number) {
  return writeJSON(lockPath, 'owner.json', {
    pid,
    startedAt: '2026-11-20T00:00:00Z',
    token: 'fixture-owner',
    command: 'test fixture'
  });
}

async function planFixture(
  root: string,
  selection: Record<string, unknown>,
  extraOptions: string[] = []
) {
  const selector = writeSelector(root, selection);
  return buildPlan(
    parseArguments([
      '--root',
      root,
      '--files',
      NODE_SPECS[0],
      '--no-lint',
      '--no-typecheck',
      ...extraOptions
    ]),
    {LUMA_CONTRIBUTORS_TEST_SELECTOR: selector}
  );
}

type RunCommand = NonNullable<NonNullable<Parameters<typeof runPlan>[1]>['runCommand']>;
type Command = Parameters<RunCommand>[0];

function commandResult(exitCode = 0, stdout?: string) {
  return {exitCode, peakRSSBytes: 1024, reason: undefined, stdout};
}

function buildVitestReport(
  suites: {
    name: string;
    assertionResults?: {status?: string; duration?: number}[];
    startTime?: number;
    endTime?: number;
  }[]
) {
  const testResults = suites.map(({assertionResults = [{}], ...suite}) => {
    const assertions = assertionResults.map(assertion => ({
      title: 'fixture',
      status: 'passed',
      ...assertion
    }));
    const status = assertions.some(row => row.status === 'failed')
      ? 'failed'
      : assertions.some(row => row.status === 'passed')
        ? 'passed'
        : 'pending';
    return {...suite, status, assertionResults: assertions};
  });
  const assertions = testResults.flatMap(suite => suite.assertionResults);
  const countAssertions = (status: string) =>
    assertions.filter(row => row.status === status).length;
  const countSuites = (status: string) =>
    testResults.filter(suite => suite.status === status).length;
  return {
    success: countSuites('failed') === 0,
    numTotalTests: assertions.length,
    numPassedTests: countAssertions('passed'),
    numFailedTests: countAssertions('failed'),
    numPendingTests: countAssertions('skipped') + countAssertions('todo'),
    numTodoTests: countAssertions('todo'),
    numTotalTestSuites: testResults.length,
    numPassedTestSuites: countSuites('passed'),
    numFailedTestSuites: countSuites('failed'),
    numPendingTestSuites: countSuites('pending'),
    numRuntimeErrorTestSuites: 0,
    testResults
  };
}

function writeReport(root: string, command: Command, files: string[], status = 'passed') {
  expect(command.reportFile).toBeDefined();
  expect(existsSync(join(root, command.reportFile ?? ''))).toBe(false);
  writeJSON(
    root,
    command.reportFile ?? '',
    buildVitestReport(
      files.map(file => ({
        name: join(root, file),
        assertionResults: [{status}]
      }))
    )
  );
}

afterEach(async () => {
  vi.unstubAllEnvs();
  for (const {child, closed} of children.splice(0)) {
    if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
    await closed;
  }
  for (const directory of directories.splice(0)) rmSync(directory, {recursive: true, force: true});
});

describe('test-changed arguments and inputs', () => {
  it('parses defaults and all options', () => {
    expect(parseArguments([])).toMatchObject({
      tier: 'focused',
      root: expect.any(String),
      maximumRSS: 12,
      minimumDisk: 8,
      lockWaitMilliseconds: Infinity,
      timingDirectories: []
    });
    expect(
      parseArguments([
        '--tier',
        'static',
        '--base',
        'main',
        '--headless-only',
        '--no-lint',
        '--no-typecheck',
        '--plan',
        '--explain',
        'target.ts',
        '--json',
        '--max-headless',
        '25',
        '--max-node',
        '0',
        '--budget',
        '10m',
        '--timings',
        'first-report-directory',
        '--timings',
        'second-report-directory',
        '--lock-wait',
        '90s',
        '--require-headless',
        '--run-full',
        '--max-rss-gib',
        '9.5',
        '--minimum-free-disk-gib',
        '11',
        '--root',
        ROOT
      ])
    ).toMatchObject({
      tier: 'static',
      base: 'main',
      headlessOnly: true,
      noLint: true,
      noTypecheck: true,
      dryRun: true,
      explain: 'target.ts',
      json: true,
      maximumHeadless: 25,
      maximumNode: 0,
      headlessSeconds: 600,
      timingDirectories: ['first-report-directory', 'second-report-directory'],
      lockWaitMilliseconds: 90_000,
      requireHeadless: true,
      runFull: true,
      maximumRSS: 9.5,
      minimumDisk: 11,
      root: ROOT
    });
    expect(parseArguments(['--files', 'a.ts', 'a b.ts', '--node-only', '--dry-run'])).toMatchObject(
      {
        files: ['a.ts', 'a b.ts'],
        nodeOnly: true,
        dryRun: true
      }
    );
    expect(parseArguments(['--slow', '--no-lock-wait'])).toMatchObject({
      slow: true,
      lockWaitMilliseconds: 0
    });
    expect(parseArguments(['--family', 'family'])).toMatchObject({family: 'family'});
    expect(parseArguments(['--staged', '--help'])).toMatchObject({staged: true, help: true});
    expect(parseArguments(['--clear-stale-lock', '--force'])).toMatchObject({
      clearStaleLock: true,
      force: true
    });
  });

  it.each(
    [
      ['--unknown'],
      ['--files'],
      ['--files', '--slow'],
      ['--tier', 'full'],
      ['--base', '--node-only'],
      ['--plan', '--dry-run'],
      ['--max-node', '1.5'],
      ['--max-headless', '-2'],
      ['--budget', '10h'],
      ['--timings', '--dry-run'],
      ['--lock-wait', 'x'],
      ['--max-rss-gib', '13'],
      ['--max-rss-gib', '0'],
      ['--minimum-free-disk-gib', '7.99'],
      ['--node-only', '--headless-only'],
      ['--staged', '--base', 'HEAD'],
      ['--force'],
      ['--clear-stale-lock', '--dry-run'],
      ['--slow', '--family', 'family'],
      ...['--max-node', '--max-headless', '--budget'].flatMap(option => [
        ['--slow', option, '0'],
        ['--family', 'family', option, '0']
      ]),
      ['--no-lint', '--no-lint'],
      ['--explain', 'a', '--explain', 'b']
    ].map(arguments_ => [arguments_])
  )('rejects invalid arguments %j with usage exit code', arguments_ => {
    expect(() => parseArguments(arguments_)).toThrow(expect.objectContaining({exitCode: 64}));
  });

  it('parses name-status, including copies, renames and names containing tabs', () => {
    expect(
      parseNameStatus(
        'R100\told.ts\tnew.ts\nC99\told.ts\tcopy.ts\nD\tdead.ts\nA\tadded.ts\nM\tmodified.ts\nT\tchanged-type.ts\n'
      )
    ).toEqual([
      {path: 'added.ts', status: 'A'},
      {path: 'changed-type.ts', status: 'M'},
      {path: 'copy.ts', status: 'A'},
      {path: 'dead.ts', status: 'D'},
      {path: 'modified.ts', status: 'M'},
      {path: 'new.ts', status: 'R', previousPath: 'old.ts'}
    ]);
    expect(
      parseNameStatus(
        ['M', 'with\ttab.ts', 'R100', 'before\nrename.ts', 'after\nrename.ts', ''].join('\0')
      )
    ).toEqual([
      {path: 'after\nrename.ts', status: 'R', previousPath: 'before\nrename.ts'},
      {path: 'with\ttab.ts', status: 'M'}
    ]);
  });

  it('compares tracked export sets against HEAD, the index and a merge base, including explicit files', async () => {
    const root = createDirectory();
    const git = (...arguments_: string[]) =>
      execFileSync('git', arguments_, {
        cwd: root,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe']
      }).trim();
    const commit = (message: string) =>
      git(
        '-c',
        'user.name=Tier Fixture',
        '-c',
        'user.email=fixture@example.com',
        '-c',
        'commit.gpgSign=false',
        'commit',
        '-qm',
        message
      );
    const unchanged = 'modules/sample/src/unchanged.ts';
    const changed = 'modules/sample/src/changed.tsx';
    const previousPath = 'modules/sample/src/previous.mjs';
    const renamed = 'modules/sample/src/renamed.mjs';
    const added = 'modules/sample/src/added.mts';
    const deleted = 'modules/sample/src/deleted.ts';
    const outside = 'modules/sample/src/outside.ts';
    const document = 'docs/fixture.md';
    const graphModulePath = 'scripts/test-selection/graph.mjs';
    const originalExports = 'export const original = 1;\n';
    git('init', '-q', '--template=');
    writeFile(root, unchanged, 'export const alpha = 1; export const beta = 2;\n');
    writeFile(root, changed, originalExports);
    writeFile(root, previousPath, 'export const renamed = true;\n');
    writeFile(root, deleted, 'export const removed = true;\n');
    writeFile(root, document, '# Base text\n');
    git('add', '--', 'modules', 'docs');
    commit('Base exports');
    const mergeBase = git('rev-parse', 'HEAD');

    writeFile(root, unchanged, 'export const beta = 9; export const alpha = 3;\n');
    writeFile(root, changed, 'export const replacement = 1;\n');
    renameSync(join(root, previousPath), join(root, renamed));
    git('add', '-A', '--', 'modules');
    writeFile(root, added, 'export const added = 1;\n');
    rmSync(join(root, deleted));
    writeFile(root, document, '# Updated text\n');
    symlinkSync(writeFile(createDirectory(), 'external.ts'), join(root, outside));
    const graphPath = writeFile(
      root,
      graphModulePath,
      `
      import {listExportNames as extract} from ${JSON.stringify(GRAPH_MODULE.href)};
      export function listExportNames(text, path) {
        return extract(text, path).reverse();
      }
      `
    );
    const fixtureModules = createDirectory();
    const selector = writeFile(
      fixtureModules,
      'export-observer.mjs',
      `
      import {selectTests as selectStub} from ${JSON.stringify(pathToFileURL(writeSelector(fixtureModules)).href)};
      export function loadDependencyGraph({changedPaths}) {
        return {changedPaths};
      }
      export function selectTests(input) {
        return {
          ...selectStub(input),
          observedGraphPaths: input.graph.changedPaths,
          observedChanges: input.changed
        };
      }
    `
    );
    const plan = (...arguments_: string[]) =>
      buildPlan(parseArguments(['--root', root, ...arguments_]), {
        LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
      });
    const defaultPlan = await plan();
    expect(defaultPlan.observedGraphPaths.slice().sort()).toEqual(
      [document, added, changed, deleted, previousPath, renamed, unchanged, graphModulePath].sort()
    );
    expect(defaultPlan.changed).toEqual(defaultPlan.observedChanges);
    expect(defaultPlan.observedChanges).toEqual(
      expect.arrayContaining([
        {
          path: unchanged,
          status: 'M',
          exportsChanged: false,
          previousExportNames: ['alpha', 'beta']
        },
        {path: changed, status: 'M', exportsChanged: true, previousExportNames: ['original']},
        {
          path: renamed,
          previousPath,
          status: 'R',
          exportsChanged: false,
          previousExportNames: ['renamed']
        },
        {path: added, status: 'A'},
        {path: outside, status: 'A', outsideRepository: true}
      ])
    );
    expect(
      (await plan('--files', changed, unchanged, added, renamed, deleted, document)).changed
    ).toEqual([
      {path: document, status: 'M', exportsChanged: false, previousExportNames: []},
      {path: added, status: 'M'},
      {path: changed, status: 'M', exportsChanged: true, previousExportNames: ['original']},
      {path: deleted, status: 'D', exportsChanged: true, previousExportNames: ['removed']},
      {path: renamed, status: 'M', exportsChanged: true, previousExportNames: []},
      {path: unchanged, status: 'M', exportsChanged: false, previousExportNames: ['alpha', 'beta']}
    ]);

    writeFile(root, changed, 'export const original = 7;\n');
    expect((await plan('--staged')).changed).toContainEqual({
      path: changed,
      status: 'M',
      exportsChanged: true,
      previousExportNames: ['original']
    });
    commit('Index exports');
    expect((await plan()).changed).toContainEqual({
      path: changed,
      status: 'M',
      exportsChanged: true,
      previousExportNames: ['replacement']
    });
    const basePlan = await plan('--base', mergeBase);
    expect(basePlan.changed).toContainEqual({
      path: changed,
      status: 'M',
      exportsChanged: false,
      previousExportNames: ['original']
    });
    expect(basePlan.changed).toContainEqual({
      path: renamed,
      previousPath,
      status: 'R',
      exportsChanged: false,
      previousExportNames: ['renamed']
    });
    expect(await plan('--files', changed, '--base', mergeBase)).toMatchObject({
      base: {mode: 'files', ref: mergeBase, mergeBase},
      changed: [
        {path: changed, status: 'M', exportsChanged: false, previousExportNames: ['original']}
      ]
    });
    const jsonPlan = invokeCli(
      root,
      selector,
      '--files',
      changed,
      '--base',
      mergeBase,
      '--dry-run',
      '--json'
    );
    expect(jsonPlan.status, jsonPlan.stderr).toBe(0);
    expect(JSON.parse(jsonPlan.stdout).changed).toEqual([
      {path: changed, status: 'M', exportsChanged: false, previousExportNames: ['original']}
    ]);
    expect((await plan('--files', changed)).changed).toEqual([
      {path: changed, status: 'M', exportsChanged: true, previousExportNames: ['replacement']}
    ]);

    const originalSearchPath = process.env['PATH'];
    vi.stubEnv('PATH', root);
    expect((await plan('--files', changed)).changed).toEqual([{path: changed, status: 'M'}]);
    vi.stubEnv('PATH', originalSearchPath);
    rmSync(graphPath);
    expect((await plan()).changed).toContainEqual({path: changed, status: 'M'});
    expect((await plan('--files', changed)).changed).toEqual([
      {path: changed, status: 'M', exportsChanged: true, previousExportNames: ['replacement']}
    ]);
  });

  it.each([
    'ts',
    'jsx'
  ])('preserves an export from a deleted .%s file when a barrel switches to an index file', async extension => {
    const {root} = makeFixture();
    const deleted = `modules/sample/src/value.${extension}`;
    const spec = NODE_SPECS[0];
    const git = (...arguments_: string[]) =>
      execFileSync('git', arguments_, {cwd: root, encoding: 'utf8'}).trim();
    git('init', '-q', '--template=');
    writeFile(
      root,
      deleted,
      extension === 'jsx' ? 'export const value = <span />;\n' : 'export const value = 1;\n'
    );
    writeFile(root, 'modules/sample/src/value/index.ts', 'export const value = 2;\n');
    writeFile(root, 'modules/sample/src/index.ts', "export * from './value';\n");
    writeFile(
      root,
      spec,
      "import {value} from '../../src/index';\nexport const usesValue = value;\n"
    );
    writeFile(
      root,
      'scripts/test-selection/graph.mjs',
      `export {listExportNames} from ${JSON.stringify(GRAPH_MODULE.href)};`
    );
    writeJSON(root, 'scripts/test-selection-rules.json', {
      schemaVersion: 1,
      escalate: [],
      rules: [],
      hubs: [],
      ignore: []
    });
    git('add', '.');
    git(
      '-c',
      'user.name=Fixture',
      '-c',
      'user.email=fixture@example.com',
      '-c',
      'commit.gpgSign=false',
      'commit',
      '-qm',
      'base'
    );
    const mergeBase = git('rev-parse', 'HEAD');
    rmSync(join(root, deleted));
    git('add', '-u');
    const selector = writeFile(
      createDirectory(),
      'observe-deletion.mjs',
      `
      import {loadDependencyGraph as loadGraph} from ${JSON.stringify(GRAPH_MODULE.href)};
      import {selectTests as select} from ${JSON.stringify(SELECT_MODULE.href)};
      export function loadDependencyGraph(options) {
        return loadGraph({...options, cacheFile: false});
      }
      export function selectTests(input) {
        return {...select(input), observedChanges: input.changed};
      }
      `
    );

    for (const arguments_ of [[], ['--staged'], ['--base', mergeBase], ['--files', deleted]]) {
      const plan = await buildPlan(
        parseArguments(['--root', root, '--tier', 'affected', ...arguments_]),
        {
          LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
        }
      );
      expect(plan.observedChanges).toEqual([
        {path: deleted, status: 'D', exportsChanged: true, previousExportNames: ['value']}
      ]);
      expect(plan.node).toContain(spec);
    }
  });

  it('leaves explicit export metadata unset when the root is not a Git work tree', async () => {
    const root = createDirectory();
    const file = 'modules/analysis/src/fixture.ts';
    writeFile(root, file, 'export const fixture = true;\n');
    writeFile(
      root,
      'scripts/test-selection/graph.mjs',
      `export {listExportNames} from ${JSON.stringify(GRAPH_MODULE.href)};\n`
    );
    const plan = await buildPlan(parseArguments(['--root', root, '--files', file]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: writeSelector(root)
    });
    expect(plan.changed).toEqual([{path: file, status: 'M'}]);
  });

  it('passes untracked, deleted and both rename paths to the override graph without filtering selector inputs', async () => {
    const root = createDirectory();
    const previousPath = 'docs/previous.md';
    const renamed = 'docs/renamed.md';
    const deleted = 'website/removed.yaml';
    const untracked = 'fixture-data/sample.bin';
    const git = (...arguments_: string[]) =>
      execFileSync('git', arguments_, {cwd: root, stdio: 'pipe'});
    git('init', '-q', '--template=');
    writeFile(root, previousPath, 'Preserve this text so Git detects the rename.\n');
    writeFile(root, deleted, 'fixture: true\n');
    git('add', '--', 'docs', 'website');
    git(
      '-c',
      'user.name=Tier Fixture',
      '-c',
      'user.email=fixture@example.com',
      '-c',
      'commit.gpgSign=false',
      'commit',
      '-qm',
      'Tracked inputs'
    );
    renameSync(join(root, previousPath), join(root, renamed));
    rmSync(join(root, deleted));
    git('add', '-A');
    writeFile(root, untracked, 'An untracked asset with a non-code suffix.\n');
    const fixtureModules = createDirectory();
    const selector = writeFile(
      fixtureModules,
      'graph-override.mjs',
      `
      import {selectTests as selectStub} from ${JSON.stringify(pathToFileURL(writeSelector(fixtureModules)).href)};
      export function loadDependencyGraph({changedPaths}) {
        return {changedPaths};
      }
      export function selectTests(input) {
        return {
          ...selectStub(input),
          observedGraphPaths: input.graph.changedPaths,
          observedChanges: input.changed,
          lintFiles: ${JSON.stringify([renamed, untracked])}
        };
      }
    `
    );
    const plan = await buildPlan(parseArguments(['--root', root, '--no-typecheck']), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    expect(plan.observedGraphPaths?.slice().sort()).toEqual(
      [deleted, previousPath, renamed, untracked].sort()
    );
    expect(plan.observedChanges).toEqual([
      {path: renamed, previousPath, status: 'R'},
      {path: untracked, status: 'A'},
      {path: deleted, status: 'D'}
    ]);
    const runCommand = vi.fn(async () => commandResult(0, 'Checked 2 files'));
    expect((await runPlan(plan, {runCommand, write: () => {}})).exitCode).toBe(0);
    expect(runCommand).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        arguments_: [
          'biome',
          'check',
          '--no-errors-on-unmatched',
          '--files-ignore-unknown=true',
          renamed,
          untracked
        ]
      })
    );
  });

  it('reconciles staged deletions and retains outward Git paths for selection', async () => {
    const root = createDirectory();
    const external = createDirectory();
    const replaced = 'modules/sample/src/recreated.ts';
    const escaping = 'modules/sample/src/outside.ts';
    const git = (...arguments_: string[]) =>
      execFileSync('git', arguments_, {cwd: root, stdio: 'pipe'});
    git('init', '-q', '--template=');
    writeFile(root, replaced, 'export const value = 1;\n');
    writeFile(root, escaping, 'export const value = 2;\n');
    git('add', '--', 'modules');
    git(
      '-c',
      'user.name=Tier Fixture',
      '-c',
      'user.email=fixture@example.com',
      '-c',
      'commit.gpgSign=false',
      'commit',
      '-qm',
      'Tracked paths'
    );
    git('rm', '--cached', '-q', '--', replaced);
    writeFile(root, replaced, 'export const value = 3;\n');
    rmSync(join(root, escaping));
    symlinkSync(
      writeFile(external, 'external.ts', 'export const outside = true;'),
      join(root, escaping)
    );
    const selector = writeSelector(root, {lintFiles: [escaping]});
    const environment = {LUMA_CONTRIBUTORS_TEST_SELECTOR: selector};
    const working = await buildPlan(parseArguments(['--root', root]), environment);
    expect(working.changed).toContainEqual({path: replaced, status: 'M'});
    expect(working.changed).toContainEqual({path: escaping, status: 'M', outsideRepository: true});
    expect(working.lintFiles).toEqual([]);
    expect(formatPlan(working)).toContain(
      `git path kept for selection only: ${escaping} (Path resolves outside the repository:`
    );
    const staged = await buildPlan(parseArguments(['--root', root, '--staged']), environment);
    expect(staged.changed).toEqual([{path: replaced, status: 'D'}]);
  });

  it('escalates an outward staged package.json without forwarding it to the graph or lint', async () => {
    const root = createDirectory();
    const external = createDirectory();
    const packagePath = 'package.json';
    const git = (...arguments_: string[]) =>
      execFileSync('git', arguments_, {cwd: root, stdio: 'pipe'});
    git('init', '-q', '--template=');
    writeJSON(root, packagePath, {name: 'before'});
    git('add', '--', packagePath);
    git(
      '-c',
      'user.name=Tier Fixture',
      '-c',
      'user.email=fixture@example.com',
      '-c',
      'commit.gpgSign=false',
      'commit',
      '-qm',
      'Tracked package'
    );
    writeJSON(root, packagePath, {name: 'staged'});
    git('add', '--', packagePath);
    rmSync(join(root, packagePath));
    symlinkSync(
      writeFile(external, 'outward.json', 'not the staged metadata'),
      join(root, packagePath)
    );
    writeJSON(root, 'scripts/test-selection-rules.json', {
      escalate: [{glob: [packagePath], tier: 'full', reason: 'Package configuration'}],
      rules: [],
      hubs: [],
      ignore: []
    });
    const selector = writeFile(
      root,
      'selector.mjs',
      `
      export {selectTests} from ${JSON.stringify(SELECT_MODULE.href)};
      export function loadDependencyGraph({changedPaths}) {
        if (changedPaths.length) throw new Error('outward path leaked into the graph');
        return {
          files: new Map(), unresolved: [], importersOf: () => new Set(),
          watchersOf: () => new Set(), hasFile: () => true
        };
      }
    `
    );
    const plan = await buildPlan(parseArguments(['--root', root, '--staged']), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    expect(plan.changed).toEqual([{path: packagePath, status: 'M', outsideRepository: true}]);
    expect(plan.escalation).toMatchObject({tier: 'full'});
    expect(plan.lintFiles).toEqual([]);
  });

  it('parses seconds and minutes and keeps chunk boundaries and directory order', () => {
    expect(['90s', '10m', '7', '0', '0.5m'].map(parseDuration)).toEqual([90, 600, 7, 0, 30]);
    expect(() => parseDuration('-1s')).toThrow();
    const files = Array.from(
      {length: 301},
      (_, index) => `file-${String(300 - index).padStart(3, '0')}`
    );
    expect(chunkFiles(files, 150).map(chunk => chunk.length)).toEqual([150, 150, 1]);
    expect(chunkFiles(files, 60).map(chunk => chunk.length)).toEqual([60, 60, 60, 60, 60, 1]);
    expect(chunkFiles(files, 150).flat()).toEqual([...files].sort());
    expect(chunkFiles(['a/sub/a', 'b/b', 'a/z'], 2, true)).toEqual([['a/z', 'a/sub/a'], ['b/b']]);
  });

  it('uses the newest usable Vitest timing per file and ignores unrelated JSON', () => {
    const root = createDirectory();
    expect(readHeadlessDurations(root)).toEqual({
      reportCount: 0,
      durations: new Map(),
      directories: []
    });
    const older = writeJSON(
      root,
      '.typecheck/verify/headless-1.json',
      buildVitestReport([
        {name: HEADLESS_SPECS[0], startTime: 100, endTime: 2100},
        {name: HEADLESS_SPECS[1], assertionResults: [{duration: 20}, {duration: 30}]}
      ])
    );
    const newer = writeJSON(
      root,
      '.typecheck/verify/run-example-headless-2.json',
      buildVitestReport([
        {name: join(root, HEADLESS_SPECS[0]), startTime: 100, endTime: 1300},
        {name: 'modules/sample/test/unknown.spec.ts', assertionResults: [{}]}
      ])
    );
    utimesSync(older, 1000, 1000);
    utimesSync(newer, 2000, 2000);
    writeJSON(root, '.typecheck/verify/headless-files.json', HEADLESS_SPECS);
    writeFile(root, '.typecheck/verify/headless-running.json', '{');
    writeJSON(
      root,
      '.typecheck/verify/node.json',
      buildVitestReport([{name: HEADLESS_SPECS[1], startTime: 0, endTime: 10000}])
    );
    expect(readHeadlessDurations(root)).toEqual({
      reportCount: 2,
      directories: [join(root, '.typecheck/verify')],
      durations: new Map([
        [HEADLESS_SPECS[0], 1.2],
        [HEADLESS_SPECS[1], 0.05]
      ])
    });
  });

  it('reads repeatable timing directories and the environment and maps reports from other checkouts', () => {
    const {root} = makeFixture();
    const previousCheckout = createDirectory();
    const defaultDirectory = join(root, '.typecheck/verify');
    const firstDirectory = join(previousCheckout, 'reports');
    const secondDirectory = createDirectory();
    const environmentDirectory = createDirectory();
    const firstSuite = writeFile(previousCheckout, HEADLESS_SPECS[0]);
    const oldReport = writeJSON(
      defaultDirectory,
      'headless-old.json',
      buildVitestReport([{name: join(root, HEADLESS_SPECS[0]), startTime: 0, endTime: 1500}])
    );
    const firstReport = writeJSON(
      firstDirectory,
      'headless-first.json',
      buildVitestReport([{name: firstSuite, startTime: 0, endTime: 3000}])
    );
    const secondReport = writeJSON(
      secondDirectory,
      'headless-next.json',
      buildVitestReport([{name: firstSuite, startTime: 0, endTime: 4000}])
    );
    writeJSON(
      environmentDirectory,
      'headless-previous.json',
      buildVitestReport([
        // The second suite no longer exists in the checkout that produced the report.
        {name: join(previousCheckout, HEADLESS_SPECS[1]), startTime: 0, endTime: 2500}
      ])
    );
    utimesSync(oldReport, 1000, 1000);
    utimesSync(firstReport, 2000, 2000);
    utimesSync(secondReport, 3000, 3000);
    vi.stubEnv(
      'LUMA_CONTRIBUTORS_TIMING_REPORTS',
      [environmentDirectory, firstDirectory].join(':')
    );
    const selector = writeSelector(root, {headless: HEADLESS_SPECS});
    const child = invokeCli(
      root,
      selector,
      '--dry-run',
      '--json',
      '--files',
      NODE_SPECS[0],
      '--timings',
      firstDirectory,
      '--timings',
      secondDirectory
    );
    expect(child.status, child.stderr).toBe(0);
    const timingDirectories = [
      defaultDirectory,
      firstDirectory,
      secondDirectory,
      environmentDirectory
    ];
    expect(JSON.parse(child.stdout).estimates).toMatchObject({
      headlessSeconds: 9.5,
      unknownHeadless: 0,
      reportCount: 4,
      filesWithTimings: 2,
      timingDirectories
    });
    expect(child.stderr).toContain('headless ETA: 9.5 s');
    expect(child.stderr).toContain('headless timings: 2 files from 4 reports');
    expect(child.stderr).toContain(`timing directories read: ${timingDirectories.join(', ')}`);
  });

  it('previews ten entries in real plans and prints complete lists in dry runs', async () => {
    const {root} = makeFixture();
    const makePaths = (count: number, suffix: string) =>
      Array.from(
        {length: count},
        (_, index) => `modules/sample/test/family/file-${String(index).padStart(2, '0')}.${suffix}`
      );
    const lists = {
      node: makePaths(12, 'node.spec.ts'),
      headless: makePaths(13, 'spec.ts'),
      typecheckRoots: makePaths(14, 'extra.node.spec.ts'),
      dropped: makePaths(15, 'dropped.spec.ts')
    };
    const selector = writeSelector(root, {
      ...lists,
      explanations: Object.fromEntries(lists.dropped.map(file => [file, ['budget cap']]))
    });
    const plan = await buildPlan(parseArguments(['--root', root, '--files', NODE_SPECS[0]]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const complete = formatPlan({...plan, options: {...plan.options, dryRun: true}});
    const preview = formatPlan(plan);
    for (const [label, files] of [
      ['typecheck roots', plan.typecheckRoots],
      ['node specs', lists.node],
      ['headless specs', lists.headless]
    ] as [string, string[]][]) {
      const header = `${label} (${files.length}):`;
      expect(preview).toContain(
        [
          header,
          ...files.slice(0, 10).map(file => `  ${file}`),
          `  … ${files.length - 10} more`
        ].join('\n')
      );
      expect(complete).toContain([header, ...files.map(file => `  ${file}`)].join('\n'));
    }
    expect(preview).toContain(
      [
        `dropped (${lists.dropped.length}):`,
        ...lists.dropped.map(file => `  ${file} — budget cap`)
      ].join('\n')
    );
  });

  it('locates named families without git and refuses ambiguous or missing directories', async () => {
    const {root} = makeFixture();
    expect(resolveFamilyDirectory(root, 'sample')).toBe('modules/sample/test');
    expect(resolveFamilyDirectory(root, 'family')).toBe('modules/sample/test/family');
    const family = await buildPlan(parseArguments(['--root', root, '--family', 'family']), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: writeSelector(root)
    });
    expect(family).toMatchObject({
      tier: 'family',
      base: {mode: 'family'},
      changed: [],
      node: NODE_SPECS,
      headless: HEADLESS_SPECS
    });
    writeFile(root, 'modules/other/test/family/third.node.spec.ts');
    expect(() => resolveFamilyDirectory(root, 'family')).toThrow(/ambiguous/i);
    expect(() => resolveFamilyDirectory(root, 'missing')).toThrow(/unknown/i);
    expect(resolveFamilyDirectory(root, 'modules/sample/test/family')).toBe(
      'modules/sample/test/family'
    );
  });

  it('uses the slow manifest exactly and normalizes explicit files for the selector override', async () => {
    const {root} = makeFixture();
    const source = 'modules/sample/src/index.ts';
    writeFile(root, source);
    writeJSON(root, 'test/test-tiers.json', {
      schemaVersion: 1,
      slowThresholdSeconds: 8,
      leaveThresholdSeconds: 5,
      slow: [{file: HEADLESS_SPECS[1], project: 'headless', seconds: 10, reason: 'fixture'}]
    });
    const override = {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: writeSelector(root, {node: [NODE_SPECS[0]]})
    };
    const slow = await buildPlan(parseArguments(['--root', root, '--slow']), override);
    expect(slow).toMatchObject({
      tier: 'slow',
      base: {mode: 'slow'},
      node: [],
      headless: [HEADLESS_SPECS[1]]
    });
    const plan = await buildPlan(
      parseArguments([
        '--root',
        root,
        '--files',
        NODE_SPECS[0],
        `./${NODE_SPECS[0]}`,
        'modules/sample/src/missing.ts',
        source
      ]),
      override
    );
    expect(plan).toMatchObject({
      selectionSource: 'override',
      node: [NODE_SPECS[0]],
      changed: [
        {path: source, status: 'M'},
        {path: 'modules/sample/src/missing.ts', status: 'D'},
        {path: NODE_SPECS[0], status: 'M'}
      ]
    });
  });
});

describe('test-changed executable', () => {
  it('clears a dead GPU owner and succeeds if the lock is already absent', () => {
    const {root, lockPath} = makeFixture();
    writeGpuLockOwner(lockPath, findDeadPid());
    const cleared = invokeCli(root, undefined, '--clear-stale-lock');
    expect(cleared.status, cleared.stderr).toBe(0);
    expect(cleared.stdout).toContain(`headless lock: removed ${lockPath}`);
    expect(existsSync(lockPath)).toBe(false);
    const absent = invokeCli(root, undefined, '--clear-stale-lock');
    expect(absent.status, absent.stderr).toBe(0);
    expect(absent.stdout).toContain('no lock present');
    expect(existsSync(join(root, '.typecheck'))).toBe(false);
  });

  it('refuses to clear a live GPU owner even with force', () => {
    const {root, lockPath} = makeFixture();
    const ownerFile = writeGpuLockOwner(lockPath, process.pid);
    for (const flags of [[], ['--force']]) {
      const result = invokeCli(root, undefined, '--clear-stale-lock', ...flags);
      expect(result.status).toBe(1);
      expect(result.stderr).toContain(`pid ${process.pid}`);
      expect(result.stderr).toContain('is alive');
      expect(existsSync(ownerFile)).toBe(true);
    }
  });

  it('refuses a plain GPU lock unless forced and reports its owner text', () => {
    const {root, lockPath} = makeFixture();
    writeFile(lockPath, 'owner', 'manual fixture holder');
    const refused = invokeCli(root, undefined, '--clear-stale-lock');
    expect(refused.status).toBe(1);
    expect(refused.stderr).toContain('manual fixture holder');
    expect(existsSync(lockPath)).toBe(true);
    const forced = invokeCli(root, undefined, '--clear-stale-lock', '--force');
    expect(forced.status, forced.stderr).toBe(0);
    expect(forced.stdout).toContain(`headless lock: removed ${lockPath}`);
    expect(existsSync(lockPath)).toBe(false);
  });

  it('prints one JSON plan from the selector override without writing a receipt', () => {
    expect(existsSync(join(ROOT, SOURCE))).toBe(true);
    const selector = writeSelector(createDirectory(), {
      tier: 'affected',
      reasons: ['required raise from stub'],
      node: NODE_SPECS,
      headless: HEADLESS_SPECS,
      deferredSlow: ['deferred.spec.ts'],
      deferredStructure: ['structure.node.spec.ts'],
      dropped: ['dropped.spec.ts'],
      steps: ['build'],
      explanations: {
        [NODE_SPECS[0]]: ['direct importer\nsecond line'],
        'structure.node.spec.ts': ['structure watcher deferred to affected'],
        'dropped.spec.ts': ['budget cap']
      }
    });
    const before = listReceipts(ROOT);
    const child = invokeCli(ROOT, selector, '--dry-run', '--json', '--files', SOURCE);
    expect(child.status, child.stderr).toBe(0);
    expect(JSON.parse(child.stdout)).toMatchObject({
      tier: 'affected',
      requestedTier: 'focused',
      selectionSource: 'override',
      base: {mode: 'files'},
      changed: [{path: SOURCE, status: 'M'}],
      reasons: ['required raise from stub'],
      selected: {node: NODE_SPECS, headless: HEADLESS_SPECS},
      deferredSlow: ['deferred.spec.ts'],
      deferredStructure: ['structure.node.spec.ts'],
      dropped: ['dropped.spec.ts'],
      steps: ['build']
    });
    expect(child.stderr).toContain(`${NODE_SPECS[0]} — direct importer`);
    expect(child.stderr).toContain('dropped.spec.ts — budget cap');
    expect(child.stderr).toContain(
      'deferred structure (1):\n  structure.node.spec.ts — structure watcher deferred to affected'
    );
    expect(child.stderr).toContain('owed (not run by tiers): build');
    expect(child.stderr).toContain('PARTIAL (tier affected): selected 4 of');
    expect(listReceipts(ROOT)).toEqual(before);
  });

  it('prints selector budget reasons and names selected changed specs even at a zero time limit', () => {
    const {root} = makeFixture();
    const [changed, dropped] = HEADLESS_SPECS;
    const reasons = [
      'Headless duration unknown for 2 specs; estimated 2.5 seconds each (median of known durations)',
      'Changed specs were kept even though they exceed the budget'
    ];
    const selector = writeSelector(root, {
      reasons,
      headless: [changed],
      dropped: [dropped],
      explanations: {[changed]: ['changed spec'], [dropped]: ['budget: headlessSeconds']}
    });
    const child = invokeCli(root, selector, '--files', changed, '--dry-run', '--budget', '0s');
    expect(child.status, child.stderr).toBe(0);
    for (const reason of reasons) expect(child.stdout).toContain(`  ${reason}\n`);
    expect(child.stdout).toContain('budget: headless time limit 0 s');
    expect(child.stdout).toContain(`budget: changed specs kept (1):\n  ${changed}\n`);
    expect(child.stdout).toContain(`  ${dropped} — budget: headlessSeconds`);
  });

  it('builds a real-repository dry-run plan within 30 seconds', () => {
    const selector = writeSelector(createDirectory());
    const started = performance.now();
    const child = invokeCli(ROOT, selector, '--dry-run', '--json', '--files', SOURCE);
    expect(child.status, child.stderr).toBe(0);
    expect(performance.now() - started).toBeLessThan(30_000);
  }, 35_000);

  it.each(['selector', 'rules'])('fails closed when the production %s is absent', missing => {
    const {root} = makeFixture();
    if (missing === 'selector') writeJSON(root, 'scripts/test-selection-rules.json', {});
    else writeFile(root, 'scripts/test-selection/select.mjs', 'export function selectTests() {}');
    const child = invokeCli(root, undefined, '--dry-run', '--files', NODE_SPECS[0]);
    expect(child.status).toBe(1);
    expect(child.stderr).toContain(
      'selection library or rules missing; run yarn verify or restore them'
    );
    expect(invokeCli(root, writeSelector(root), '--dry-run', '--files', NODE_SPECS[0]).status).toBe(
      0
    );
  });

  it('checks heap and disk before loading the dependency graph', () => {
    const {root} = makeFixture();
    const marker = join(root, 'graph-loaded');
    const selector = writeFile(
      root,
      'entry.mjs',
      `
      import {writeFileSync} from 'node:fs';
      export function loadDependencyGraph() { writeFileSync(${JSON.stringify(marker)}, ''); }
      export {selectTests} from ${JSON.stringify(pathToFileURL(writeSelector(root)).href)};
    `
    );
    vi.stubEnv('NODE_OPTIONS', '--max-old-space-size=9000');
    const heap = invokeCli(root, selector, '--dry-run', '--files', NODE_SPECS[0]);
    expect(heap.status).toBe(64);
    expect(heap.stderr).toMatch(/heap/i);
    expect(existsSync(marker)).toBe(false);
    vi.stubEnv('NODE_OPTIONS', undefined);
    const disk = invokeCli(
      root,
      selector,
      '--dry-run',
      '--files',
      NODE_SPECS[0],
      '--minimum-free-disk-gib',
      '1000000000'
    );
    expect(disk.status).toBe(1);
    expect(disk.stderr).toMatch(/Free disk .* below/);
    expect(existsSync(marker)).toBe(false);
  });

  it.each([
    'tiers symlink',
    'verify alias'
  ])('refuses a receipt directory aliased to verify via a %s', alias => {
    const {root} = makeFixture();
    const verification = join(root, '.typecheck/verify');
    const tiers = join(root, '.typecheck/tiers');
    if (alias === 'tiers symlink') {
      writeFile(verification, 'latest.json', 'sentinel');
      symlinkSync(verification, tiers);
    } else {
      writeFile(tiers, 'latest.json', 'sentinel');
      symlinkSync(tiers, verification);
    }
    const child = invokeCli(
      root,
      writeSelector(root),
      '--files',
      NODE_SPECS[0],
      '--no-lint',
      '--no-typecheck'
    );
    expect(child.status).toBe(1);
    expect(child.stderr).toMatch(/tier receipt directory.*(?:symlink|inside)/);
    expect(readFileSync(join(verification, 'latest.json'), 'utf8')).toBe('sentinel');
  });

  it('returns 3 on full escalation and keeps --explain informational', () => {
    const {root} = makeFixture();
    const selector = writeSelector(root, {
      reasons: ['gate inputs changed'],
      escalation: {tier: 'full'},
      dropped: NODE_SPECS,
      explanations: {[NODE_SPECS[0]]: ['budget cap']}
    });
    const full = invokeCli(root, selector, '--dry-run', '--files', NODE_SPECS[0]);
    expect(full.status).toBe(3);
    expect(full.stdout).toContain('escalation: run yarn verify (gate inputs changed)');
    expect(
      invokeCli(root, selector, '--dry-run', '--run-full', '--files', NODE_SPECS[0]).status
    ).toBe(3);
    const explanation = invokeCli(
      root,
      selector,
      '--explain',
      NODE_SPECS[0],
      '--json',
      '--files',
      NODE_SPECS[0]
    );
    expect(explanation.status).toBe(0);
    expect(JSON.parse(explanation.stdout)).toEqual({
      path: NODE_SPECS[0],
      disposition: 'dropped',
      reasons: ['budget cap']
    });
    expect(listReceipts(root)).toEqual([]);
  });

  it('prints suggested escalation and keeps the requested tier and lists', () => {
    const {root} = makeFixture();
    const selector = writeSelector(root, {
      escalation: {tier: 'broad', reasons: ['many files'], suggested: true},
      node: NODE_SPECS
    });
    const child = invokeCli(root, selector, '--plan', '--files', NODE_SPECS[0]);
    expect(child.status).toBe(0);
    expect(child.stdout).toContain('escalation: suggested broad (many files)');
    expect(child.stdout).toContain(
      'PARTIAL (tier focused): selected 2 of 4 specs; not a merge gate'
    );
    expect(listReceipts(root)).toEqual([]);
  });

  it('exits 64 for unknown arguments and files outside the root', () => {
    const root = createDirectory();
    const selector = writeSelector(root);
    expect(invokeCli(root, selector, '--unknown').status).toBe(64);
    expect(invokeCli(root, selector, '--dry-run', '--files', '../outside.ts').status).toBe(64);
  });

  it('defaults an absent structure deferral list to empty in JSON and human plans', () => {
    const {root} = makeFixture();
    const selector = writeSelector(root);
    const child = invokeCli(root, selector, '--dry-run', '--json', '--files', NODE_SPECS[0]);
    expect(child.status, child.stderr).toBe(0);
    expect(JSON.parse(child.stdout).deferredStructure).toEqual([]);
    expect(child.stderr).toContain('deferred structure (0):');
  });
});

describe('test-changed execution', () => {
  it.each([false, true])('records zero-pass Node files (one file passes: %s)', async somePass => {
    const {root} = makeFixture();
    const plan = await planFixture(root, {node: NODE_SPECS});
    const result = await runPlan(plan, {
      write: () => {},
      runCommand: async command => {
        writeJSON(
          root,
          command.reportFile ?? '',
          buildVitestReport(
            NODE_SPECS.map((file, index) => ({
              name: join(root, file),
              assertionResults: [
                {status: index === 0 && somePass ? 'passed' : index === 0 ? 'skipped' : 'todo'}
              ]
            }))
          )
        );
        return commandResult();
      }
    });
    const receipt = readLatestReceipt(root);
    expect(result.exitCode).toBe(0);
    expect(receipt.notRunCount).toBe(somePass ? 1 : 2);
    expect(receipt.results).toContainEqual(
      expect.objectContaining({
        step: 'node',
        outcome: somePass ? 'passed' : 'skipped',
        zeroPassFiles: somePass ? NODE_SPECS.slice(1) : NODE_SPECS
      })
    );
    if (somePass) {
      expect(result.summary).toContain('node: PASS (1 files ran no passing test)');
      expect(result.summary).toContain('PASS (with NOT RUN selections: 1 node files)');
    } else {
      expect(result.summary).toContain('node: SKIPPED (no passing tests)');
      expect(result.summary).not.toContain('PASS');
      expect(receipt.outcome).toBe('nothing-ran');
    }
  });

  it('fails when an exact stale report is the only evidence for a Node chunk', async () => {
    const {root} = makeFixture();
    const plan = await planFixture(root, {node: [NODE_SPECS[0]]});
    const id = 'stale-node';
    const report = `.typecheck/tiers/${id}-node-1.json`;
    writeJSON(root, report, buildVitestReport([{name: join(root, NODE_SPECS[0])}]));
    const result = await runPlan(plan, {
      id,
      write: () => {},
      runCommand: async command => {
        expect(command.reportFile).toBe(report);
        return commandResult();
      }
    });
    expect(result.exitCode).toBe(1);
    expect(result.summary).toContain('node: FAIL (ENOENT');
  });

  it.each([
    {
      output: 'Checked 0 files in 2ms.',
      outcome: 'skipped',
      summary: 'lint: SKIPPED (no lintable files)'
    },
    {
      output: 'no count reported',
      outcome: 'failed',
      summary: 'lint: FAIL (Biome output has no Checked N files count)'
    }
  ])('reconciles Biome output before crediting lint ($outcome)', async ({
    output,
    outcome,
    summary
  }) => {
    const {root} = makeFixture();
    const path = 'README.md';
    writeFile(root, path);
    const selector = writeSelector(root, {lintFiles: [path]});
    const plan = await buildPlan(
      parseArguments(['--root', root, '--files', path, '--no-typecheck']),
      {LUMA_CONTRIBUTORS_TEST_SELECTOR: selector}
    );
    const result = await runPlan(plan, {
      write: () => {},
      runCommand: async () => commandResult(0, output)
    });
    expect(result.exitCode).toBe(outcome === 'failed' ? 1 : 0);
    expect(result.summary).toContain(summary);
    expect(readLatestReceipt(root).outcome).toBe(outcome === 'failed' ? 'failed' : 'nothing-ran');
  });

  it('reports the requested and checked counts for mixed lint coverage', async () => {
    const {root} = makeFixture();
    const files = ['README.md', 'modules/sample/src/index.ts'];
    for (const file of files) writeFile(root, file);
    const selector = writeSelector(root, {lintFiles: files});
    const plan = await buildPlan(
      parseArguments(['--root', root, '--files', ...files, '--no-typecheck']),
      {
        LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
      }
    );
    const result = await runPlan(plan, {
      write: () => {},
      runCommand: async () => commandResult(0, 'Checked 1 file')
    });
    expect(result.exitCode).toBe(0);
    expect(result.summary).toContain('lint: PASS (checked 1 of 2 files; 1 not handled by biome)');
    expect(result.receipt.results).toContainEqual(
      expect.objectContaining({
        step: 'lint',
        requestedFiles: 2,
        checkedFiles: 1
      })
    );
  });

  it('reconciles --summary-file root drops and zero stages', async () => {
    const {root} = makeFixture();
    const file = NODE_SPECS[0];
    const reason = 'excluded example dependency';
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots'; '--summary-file';");
    const selector = writeSelector(root, {typecheckRoots: [file]});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', file]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const lines: string[] = [];
    const result = await runPlan(plan, {
      write: line => {
        lines.push(line);
      },
      runCommand: async command => {
        const summaryIndex = command.arguments_.indexOf('--summary-file');
        expect(summaryIndex).toBeGreaterThan(0);
        expect(command.arguments_[summaryIndex + 1]).toMatch(
          /\.typecheck\/tiers\/.*-typecheck-summary\.json$/
        );
        writeFileSync(
          command.arguments_[summaryIndex + 1],
          JSON.stringify({
            schemaVersion: 1,
            exitCode: 0,
            mode: 'scoped',
            total: 0,
            skipped: 0,
            passed: 0,
            failed: 0,
            notRun: 0,
            skipEnabled: true,
            stages: [],
            acceptedRoots: [],
            droppedRoots: [{path: file, reason}],
            acceptedSourceRoots: []
          })
        );
        return commandResult();
      }
    });
    expect(result.summary).toContain('typecheck: SKIPPED (W4 accepted no roots)');
    expect(lines).toContain(`typecheck: not typechecked by tiers: ${file} (${reason})`);
    expect(readLatestReceipt(root)).toMatchObject({
      outcome: 'nothing-ran',
      typecheckRoots: [],
      notTypechecked: [file],
      notTypecheckedReasons: {[file]: reason},
      results: expect.arrayContaining([
        expect.objectContaining({
          step: 'typecheck',
          acceptedRoots: [],
          acceptedSourceRoots: [],
          droppedRoots: [{path: file, reason}]
        })
      ])
    });
  });

  it.each([
    false,
    true
  ])('retains mixed W4 stage counts and credits only accepted roots (all dropped: %s)', async allDropped => {
    const {root} = makeFixture();
    const [first, second] = NODE_SPECS;
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots'; '--summary-file';");
    const selector = writeSelector(root, {typecheckRoots: NODE_SPECS});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', first]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const droppedRoots = (allDropped ? NODE_SPECS : [second]).map(path => ({
      path,
      reason: 'excluded'
    }));
    const result = await runPlan(plan, {
      write: () => {},
      runCommand: async command => {
        const file = command.arguments_[command.arguments_.indexOf('--summary-file') + 1];
        writeFileSync(
          file,
          JSON.stringify({
            schemaVersion: 1,
            mode: 'scoped',
            exitCode: 0,
            total: 2,
            passed: 1,
            skipped: 1,
            failed: 0,
            notRun: 0,
            stages: [
              {name: 'fresh', status: 'passed'},
              {name: 'cached', status: 'skipped'}
            ],
            acceptedRoots: allDropped ? [] : [first],
            acceptedSourceRoots: [],
            droppedRoots
          })
        );
        return commandResult();
      }
    });
    expect(result.exitCode).toBe(0);
    expect(result.summary).toContain(
      allDropped ? 'typecheck: SKIPPED (W4 accepted no roots)' : 'typecheck: PASS'
    );
    expect(result.summary).toContain('(stages: 1 passed, 1 skipped, 0 failed)');
    expect(result.receipt.outcome).toBe(allDropped ? 'nothing-ran' : 'passed');
    expect(result.receipt.results).toContainEqual(
      expect.objectContaining({
        step: 'typecheck',
        stages: {passed: 1, skipped: 1, failed: 0},
        droppedRoots
      })
    );
  });

  it.each([
    'no compiler launched',
    '0 roots in 0 stages'
  ])('skips legacy W4 invocations that report %s', async text => {
    const {root} = makeFixture();
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots'; '--summary';");
    const selector = writeSelector(root, {typecheckRoots: NODE_SPECS});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', NODE_SPECS[0]]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const result = await runPlan(plan, {
      write: () => {},
      runCommand: async command => {
        expect(command.arguments_).not.toContain('--summary');
        expect(command.arguments_).not.toContain('--summary-file');
        return commandResult(0, text);
      }
    });
    expect(result.summary).toContain('typecheck: SKIPPED (W4 accepted no roots)');
    expect(readLatestReceipt(root).outcome).toBe('nothing-ran');
  });

  it('parses legacy W4 stdout drops only without --summary-file', async () => {
    const {root} = makeFixture();
    const [dropped, accepted] = NODE_SPECS;
    const reason = 'fixture typecheck exclusion';
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots';");
    writeJSON(root, 'test/spec-exclusions.json', {
      excludedFromTypecheck: {[dropped]: reason}
    });
    const selector = writeSelector(root, {typecheckRoots: NODE_SPECS});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', NODE_SPECS[0]]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const result = await runPlan(plan, {
      write: () => {},
      runCommand: async () =>
        commandResult(
          0,
          `typecheck-tests: excluded from typecheck: ${dropped}\n` +
            'typecheck-tests: skipped 1 of 1 stages (unchanged)\n'
        )
    });
    expect(result.exitCode).toBe(0);
    expect(result.summary).toContain('typecheck: SKIPPED (W4 reported no passing stages)');
    expect(readLatestReceipt(root)).toMatchObject({
      outcome: 'nothing-ran',
      typecheckRoots: [accepted],
      notTypecheckedReasons: {[dropped]: reason}
    });
  });

  it.each([
    '',
    'typecheck-tests: skipped 1 of 1 families (unchanged by recorded inputs; not a certification)'
  ])('skips older W4 commands without positive execution evidence (%j)', async stdout => {
    const {root} = makeFixture();
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots';");
    const selector = writeSelector(root, {typecheckRoots: NODE_SPECS});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', NODE_SPECS[0]]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const result = await runPlan(plan, {
      write: () => {},
      runCommand: async () => commandResult(0, stdout)
    });
    expect(result.summary).toContain('typecheck: SKIPPED (W4 reported no passing stages)');
    expect(result.receipt.outcome).toBe('nothing-ran');
  });

  it.each([
    {rootEvidence: {}, reason: 'scoped typecheck summary is missing acceptedRoots'},
    {
      rootEvidence: {acceptedRoots: [NODE_SPECS[0]], droppedRoots: []},
      reason: 'scoped typecheck summary is missing acceptedSourceRoots'
    },
    {
      rootEvidence: {acceptedRoots: [NODE_SPECS[0]], acceptedSourceRoots: []},
      reason: 'scoped typecheck summary is missing droppedRoots'
    },
    {
      rootEvidence: {
        acceptedRoots: [NODE_SPECS[1]],
        acceptedSourceRoots: ['modules/sample/src/source.ts'],
        droppedRoots: []
      },
      reason: 'scoped typecheck root evidence does not match the requested roots'
    },
    {
      rootEvidence: {
        acceptedRoots: [NODE_SPECS[0]],
        acceptedSourceRoots: [],
        droppedRoots: []
      },
      reason: 'scoped typecheck root evidence does not match the requested roots'
    },
    {
      rootEvidence: {
        acceptedRoots: [],
        acceptedSourceRoots: ['modules/sample/src/source.ts', NODE_SPECS[0]],
        droppedRoots: []
      },
      reason: `scoped typecheck summary accepted an invalid source root: ${NODE_SPECS[0]}`
    }
  ])('rejects incomplete or mismatched W4 evidence ($rootEvidence)', async ({
    rootEvidence,
    reason
  }) => {
    const {root} = makeFixture();
    const source = 'modules/sample/src/source.ts';
    writeFile(root, source);
    writeFile(
      root,
      'scripts/typecheck-tests.mjs',
      "'--roots'; '--source-roots'; '--summary-file';"
    );
    const selector = writeSelector(root, {typecheckRoots: [NODE_SPECS[0]]});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', source]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const result = await runPlan(plan, {
      write: () => {},
      runCommand: async command => {
        const summary = command.arguments_[command.arguments_.indexOf('--summary-file') + 1];
        writeFileSync(
          summary,
          JSON.stringify({
            schemaVersion: 1,
            mode: 'scoped',
            exitCode: 0,
            total: 1,
            stages: [{status: 'passed'}],
            ...rootEvidence
          })
        );
        return commandResult();
      }
    });
    expect(result.exitCode).toBe(1);
    expect(result.summary).toContain(`typecheck: FAIL (${reason})`);
    expect(readLatestReceipt(root).results).toContainEqual(
      expect.objectContaining({step: 'typecheck', outcome: 'failed', reason})
    );
  });

  it('uses W4 --wait and credits a passed stage from --summary-file', async () => {
    const {root} = makeFixture();
    const file = 'modules/sample/src/index.ts';
    writeFile(root, file);
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--source-roots'; '--summary-file'; '--wait';");
    const selector = writeSelector(root);
    const plan = await buildPlan(parseArguments(['--root', root, '--files', file]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const write = vi.fn();
    const waitForRetry = vi.fn(async () => {});
    const result = await runPlan(plan, {
      write,
      waitForRetry,
      runCommand: async command => {
        expect(command.arguments_).toContain('--wait');
        expect(command.arguments_).not.toContain('--summary');
        const summary = command.arguments_[command.arguments_.indexOf('--summary-file') + 1];
        writeFileSync(
          summary,
          JSON.stringify({
            schemaVersion: 1,
            mode: 'scoped',
            exitCode: 0,
            total: 1,
            skipped: 0,
            passed: 1,
            failed: 0,
            notRun: 0,
            skipEnabled: true,
            stages: [{name: 'sources', status: 'passed', reason: 'fresh check'}],
            acceptedRoots: [],
            acceptedSourceRoots: [file],
            droppedRoots: []
          })
        );
        return commandResult(0, 'typecheck-tests: no compiler launched');
      }
    });
    expect(result.exitCode).toBe(0);
    expect(result.summary).toContain('typecheck: PASS');
    expect(write).toHaveBeenCalledWith('typecheck: W4 accepted source roots (1):');
    expect(write).toHaveBeenCalledWith(`  ${file}`);
    expect(waitForRetry).not.toHaveBeenCalled();
    expect(readLatestReceipt(root)).toMatchObject({
      typecheckRoots: [file],
      results: expect.arrayContaining([
        expect.objectContaining({step: 'typecheck', outcome: 'passed', acceptedSourceRoots: [file]})
      ])
    });
  });

  it('skips when W4 only reports unchanged stages and still records its accepted tests', async () => {
    const {root} = makeFixture();
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots'; '--summary-file';");
    const selector = writeSelector(root, {typecheckRoots: NODE_SPECS});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', NODE_SPECS[0]]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const write = vi.fn();
    const result = await runPlan(plan, {
      write,
      runCommand: async command => {
        const summaryFile = command.arguments_[command.arguments_.indexOf('--summary-file') + 1];
        writeFileSync(
          summaryFile,
          JSON.stringify({
            schemaVersion: 1,
            exitCode: 0,
            mode: 'scoped',
            total: 1,
            skipEnabled: true,
            passed: 0,
            skipped: 1,
            failed: 0,
            notRun: 0,
            stages: [
              {
                name: 'test family',
                status: 'skipped',
                reason: 'unchanged since its last clean check'
              }
            ],
            acceptedRoots: NODE_SPECS,
            acceptedSourceRoots: [],
            droppedRoots: []
          })
        );
        return commandResult();
      }
    });
    expect(result.exitCode).toBe(0);
    expect(result.summary).toContain('typecheck: SKIPPED (W4 reported no passing stages)');
    expect(write).toHaveBeenCalledWith('typecheck: W4 accepted test roots (2):');
    for (const file of NODE_SPECS) expect(write).toHaveBeenCalledWith(`  ${file}`);
    expect(readLatestReceipt(root)).toMatchObject({
      outcome: 'nothing-ran',
      results: expect.arrayContaining([
        expect.objectContaining({step: 'typecheck', outcome: 'skipped', acceptedRoots: NODE_SPECS})
      ])
    });
  });

  it.each([
    {mode: 'legacy busy', supportsWait: false, busyOutput: 'scoped typecheck busy', retries: true},
    {mode: 'legacy usage error', supportsWait: false, busyOutput: 'invalid root', retries: false},
    {mode: 'native wait', supportsWait: true, busyOutput: 'scoped typecheck busy', retries: false}
  ])('retries only legacy lock contention ($mode)', async ({supportsWait, busyOutput, retries}) => {
    const {root} = makeFixture();
    writeFile(
      root,
      'scripts/typecheck-tests.mjs',
      supportsWait ? "'--roots'; '--wait';" : "'--roots';"
    );
    const selector = writeSelector(root, {typecheckRoots: NODE_SPECS});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', NODE_SPECS[0]]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const write = vi.fn();
    const waitForRetry = vi.fn(async () => {});
    const runCommand = vi
      .fn<RunCommand>()
      .mockResolvedValueOnce({
        ...commandResult(2),
        stderr: `typecheck-tests: ${busyOutput}`
      })
      .mockResolvedValue(commandResult(0, LEGACY_W4_RUNNING));
    const result = await runPlan(plan, {runCommand, waitForRetry, write});
    expect(result.exitCode).toBe(retries ? 0 : 1);
    expect(runCommand).toHaveBeenCalledTimes(retries ? 2 : 1);
    expect(waitForRetry).toHaveBeenCalledTimes(retries ? 1 : 0);
    expect(runCommand.mock.calls[0][0].arguments_.includes('--wait')).toBe(supportsWait);
    if (retries) {
      expect(waitForRetry).toHaveBeenCalledWith(10_000, expect.any(AbortSignal));
      expect(write).toHaveBeenCalledWith(expect.stringContaining('retrying in 10 s'));
      expect(result.summary).toContain('typecheck: PASS');
    }
  });

  it('bounds the legacy busy retry window to ten minutes', async () => {
    const {root} = makeFixture();
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots';");
    const selector = writeSelector(root, {typecheckRoots: NODE_SPECS});
    const plan = await buildPlan(parseArguments(['--root', root, '--files', NODE_SPECS[0]]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const runCommand = vi.fn(async () => commandResult(2, 'scoped typecheck busy'));
    const waitForRetry = vi.fn(async () => {});
    const result = await runPlan(plan, {runCommand, waitForRetry, write: () => {}});
    expect(result.exitCode).toBe(1);
    expect(waitForRetry).toHaveBeenCalledTimes(60);
    expect(runCommand).toHaveBeenCalledTimes(61);
    expect(result.summary).toContain('scoped typecheck busy after waiting up to 10 minutes');
  });

  it.each([true, false])('records structure deferrals in receipts (present: %s)', async present => {
    const {root} = makeFixture();
    const file = NODE_SPECS[0];
    const explanation = 'structure watcher deferred to affected';
    const plan = await planFixture(
      root,
      present
        ? {
            deferredStructure: [file],
            explanations: {[file]: [explanation]}
          }
        : {}
    );
    const runCommand = vi.fn(async () => commandResult());
    const result = await runPlan(plan, {runCommand, write: () => {}});
    expect(result.exitCode).toBe(0);
    expect(runCommand).not.toHaveBeenCalled();
    const receipt = readLatestReceipt(root);
    expect(receipt.deferredStructure).toEqual(present ? [file] : []);
    if (present) expect(receipt.explanations[file]).toEqual([explanation]);
  });

  it.each([
    {
      name: 'missing node suite',
      project: 'node',
      files: NODE_SPECS.slice(0, 1),
      exitCode: 0,
      error: 'inventory mismatch'
    },
    {
      name: 'wholly skipped headless suite',
      project: 'headless',
      files: HEADLESS_SPECS,
      exitCode: 0,
      status: 'skipped',
      error: 'No passing test executed'
    },
    {name: 'empty report', project: 'node', files: [], exitCode: 0, error: 'inventory mismatch'},
    {name: 'nonzero exit', project: 'node', files: NODE_SPECS, exitCode: 7, error: 'exit 7'},
    {name: 'missing report', project: 'node', exitCode: 0, error: 'ENOENT'}
  ])('fails the run for $name', async ({project, files, exitCode, status, error}) => {
    const {root, lockPath} = makeFixture();
    const plan = await planFixture(root, {
      [project]: project === 'node' ? NODE_SPECS : HEADLESS_SPECS
    });
    const result = await runPlan(plan, {
      runCommand: async (command: Command) => {
        expect(readLatestReceipt(root).outcome).toBe('running');
        expect(command.arguments_).toContain('--maxWorkers=1');
        if (files) writeReport(root, command, files, status);
        return commandResult(exitCode);
      },
      write: () => {}
    });
    expect(result.exitCode).toBe(1);
    expect(result.summary).toContain(`${project}: FAIL`);
    expect(result.summary).toContain(error);
    expect(readLatestReceipt(root).outcome).toBe('failed');
    expect(existsSync(lockPath)).toBe(false);
  });

  it('reports every browser omission, and passes only commands that ran', async () => {
    const {root, lockPath} = makeFixture();
    expect(listTestFiles(root, 'node')).toEqual(NODE_SPECS);
    const plan = await planFixture(
      root,
      {node: NODE_SPECS, headless: HEADLESS_SPECS, steps: ['build']},
      ['--node-only']
    );
    vi.stubEnv('LUMA_CONTRIBUTORS_BENCHMARKS', 'true');
    const runner = vi.fn(async (command: Command) => {
      expect(command.env).not.toHaveProperty('LUMA_CONTRIBUTORS_BENCHMARKS');
      writeReport(root, command, NODE_SPECS);
      return commandResult();
    });
    const result = await runPlan(plan, {runCommand: runner, write: () => {}});
    expect(result.exitCode).toBe(0);
    expect(runner).toHaveBeenCalledTimes(1);
    expect(result.summary).toContain('node: PASS');
    expect(result.summary.split('\n')).toContain(
      'PASS (with NOT RUN selections: 2 headless files)'
    );
    expect(result.summary.split('\n')).not.toContain('PASS');
    expect(result.summary).toContain('headless: NOT RUN (2 files)');
    expect(result.summary).not.toContain('headless: PASS');
    expect(result.summary).toContain(
      'PARTIAL (tier focused): selected 4 of 4 specs; not a merge gate'
    );
    expect(result.summary).toContain(
      'qualification: partial (not a merge gate; run yarn verify before merging)'
    );
    const receipt = readLatestReceipt(root);
    expect(receipt).toMatchObject({
      kind: 'partial-tier',
      qualification: 'partial',
      owedSteps: ['build'],
      notRunCount: 2,
      outcome: 'passed'
    });
    expect(receipt.results).toContainEqual(
      expect.objectContaining({step: 'headless', outcome: 'not-run', files: HEADLESS_SPECS})
    );
    expect(isFullQualificationReceipt(receipt, {})).toBe(false);
    expect(listReceipts(root)).toEqual(['latest.json', `run-${receipt.id}.json`]);
    expect(existsSync(join(root, '.typecheck/verify'))).toBe(false);
    expect(existsSync(lockPath)).toBe(false);
  });

  it.each([
    0, 7
  ])('records Node omissions in headless-only runs (headless exit %s)', async exitCode => {
    const {root, lockPath} = makeFixture();
    const plan = await planFixture(root, {node: NODE_SPECS, headless: HEADLESS_SPECS}, [
      '--headless-only'
    ]);
    expect(plan.node).toEqual(NODE_SPECS);
    expect(formatPlan(plan)).toContain('node specs (2):');
    const runCommand = vi.fn(async (command: Command) => {
      expect(command.arguments_.slice(2, 4)).toEqual(['--project', 'headless']);
      if (exitCode === 0) writeReport(root, command, HEADLESS_SPECS);
      return commandResult(exitCode);
    });
    const result = await runPlan(plan, {runCommand, write: () => {}});
    expect(result.exitCode).toBe(exitCode === 0 ? 0 : 1);
    expect(runCommand).toHaveBeenCalledTimes(1);
    expect(result.summary).toContain('node: NOT RUN (2 files)');
    expect(result.summary).not.toContain('node: SKIPPED');
    expect(result.summary.split('\n')).not.toContain('PASS');
    if (exitCode === 0)
      expect(result.summary).toContain('PASS (with NOT RUN selections: 2 node files)');
    const receipt = readLatestReceipt(root);
    expect(receipt.selected.node).toEqual(NODE_SPECS);
    expect(receipt.notRunCount).toBe(2);
    expect(receipt.results.filter((entry: {step: string}) => entry.step === 'node')).toEqual([
      {
        step: 'node',
        label: 'node',
        outcome: 'not-run',
        reason: '--headless-only',
        files: NODE_SPECS
      }
    ]);
    expect(existsSync(lockPath)).toBe(false);
  });

  it('reports no tests selected for docs-only changes and exits 2 for required headless omissions', async () => {
    const {root} = makeFixture();
    const runCommand = vi.fn(async () => commandResult());
    const document = 'docs/readme.md';
    writeFile(root, document);
    const emptyPlan = await buildPlan(parseArguments(['--root', root, '--files', document]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: writeSelector(root)
    });
    const empty = await runPlan(emptyPlan, {runCommand, write: () => {}});
    expect(empty.exitCode).toBe(0);
    expect(empty.receipt.outcome).toBe('nothing-ran');
    expect(empty.receipt.notRunCount).toBe(0);
    expect(empty.summary).toContain('NOTHING RAN');
    expect(empty.summary).toContain('no tests selected');
    expect(empty.summary).not.toContain('PASS');
    const required = await planFixture(root, {headless: HEADLESS_SPECS}, ['--require-headless']);
    vi.stubEnv('LUMA_CONTRIBUTORS_NO_BROWSER', '1');
    const omitted = await runPlan(required, {runCommand, write: () => {}});
    expect(omitted.exitCode).toBe(2);
    expect(omitted.summary).toContain('headless: NOT RUN (2 files)');
    expect(runCommand).not.toHaveBeenCalled();
  });

  it.each([
    'static',
    'focused'
  ])('scopes a selected contributor check in the %s tier', async tier => {
    const {root} = makeFixture();
    const source = 'modules/analysis/src/raster-analysis/fixture.ts';
    const deleted = 'modules/analysis/src/raster-analysis/deleted.ts';
    const otherPackage = 'modules/lenses/src/fixture.ts';
    writeFile(root, source);
    writeFile(root, otherPackage);
    const selector = writeSelector(root, {checks: ['check-upstream-first', CONTRIBUTOR_CHECK]});
    const plan = await buildPlan(
      parseArguments([
        '--root',
        root,
        '--tier',
        tier,
        '--files',
        source,
        deleted,
        otherPackage,
        '--no-lint',
        '--no-typecheck'
      ]),
      {LUMA_CONTRIBUTORS_TEST_SELECTOR: selector}
    );
    const write = vi.fn();
    const runCommand = vi.fn(async (_command: Command) => commandResult());
    const result = await runPlan(plan, {runCommand, write});
    expect(result.exitCode).toBe(0);
    expect(formatPlan(plan)).toContain('check-contributor-contract: scoped (about 3 s)');
    expect(runCommand).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        executable: 'yarn',
        arguments_: ['check-upstream-first']
      })
    );
    expect(runCommand).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        executable: process.execPath,
        arguments_: ['scripts/check-contributor-contract.mjs', '--paths', source]
      })
    );
    expect(result.summary).toContain('check-contributor-contract (scoped: 1 files): PASS');
    expect(write).toHaveBeenCalledWith(SCOPED_CONTRACT_NOTE);
    expect(readLatestReceipt(root).results).toContainEqual(
      expect.objectContaining({
        label: 'check-contributor-contract (scoped: 1 files)',
        scope: 'paths',
        paths: [source],
        note: SCOPED_CONTRACT_NOTE,
        outcome: 'passed'
      })
    );
  });

  it('skips a selected contributor check with no applicable source files', async () => {
    const {root} = makeFixture();
    const plan = await planFixture(root, {checks: [CONTRIBUTOR_CHECK]});
    const runCommand = vi.fn(async () => commandResult());
    const result = await runPlan(plan, {runCommand, write: () => {}});
    const line = 'check-contributor-contract: SKIPPED (not applicable: no source files changed)';
    expect(result.exitCode).toBe(0);
    expect(formatPlan(plan)).toContain(line);
    expect(result.summary).toContain(line);
    expect(result.receipt.outcome).toBe('nothing-ran');
    expect(runCommand).not.toHaveBeenCalled();
    expect(readLatestReceipt(root).results).toContainEqual(
      expect.objectContaining({
        label: CONTRIBUTOR_CHECK,
        scope: 'paths',
        paths: [],
        outcome: 'skipped',
        reason: 'not applicable: no source files changed'
      })
    );
  });

  it.each([
    'scripts/check-contributor-contract.mjs',
    'scripts/contributor-contract-source-inventory.mjs',
    'scripts/contributor-contract-baseline.json',
    'scripts/luma-binding-origins.mjs',
    'dev-docs/contributor-contract.md'
  ])('runs the full contributor check when %s changes', async file => {
    const {root} = makeFixture();
    writeFile(root, file);
    const selector = writeSelector(root);
    const plan = await buildPlan(
      parseArguments(['--root', root, '--files', file, '--no-lint', '--no-typecheck']),
      {LUMA_CONTRIBUTORS_TEST_SELECTOR: selector}
    );
    const runCommand = vi.fn(async () => commandResult());
    const result = await runPlan(plan, {runCommand, write: () => {}});
    expect(result.exitCode).toBe(0);
    expect(formatPlan(plan)).toContain('check-contributor-contract: unscoped (about 6.5 min)');
    expect(runCommand).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        executable: 'yarn',
        arguments_: [CONTRIBUTOR_CHECK]
      })
    );
    expect(readLatestReceipt(root).results).toContainEqual(
      expect.objectContaining({
        label: CONTRIBUTOR_CHECK,
        scope: 'full',
        paths: [],
        outcome: 'passed'
      })
    );
  });

  it.each([
    {tier: 'affected', arguments_: ['--tier', 'affected', '--files', NODE_SPECS[0]]},
    {tier: 'broad', arguments_: ['--tier', 'broad', '--files', NODE_SPECS[0]]}
  ])('always runs the unscoped contributor check in the $tier tier', async ({tier, arguments_}) => {
    const {root} = makeFixture();
    const selector = writeSelector(root);
    const plan = await buildPlan(
      parseArguments(['--root', root, '--no-lint', '--no-typecheck', ...arguments_]),
      {LUMA_CONTRIBUTORS_TEST_SELECTOR: selector}
    );
    const runCommand = vi.fn(async () => commandResult());
    const result = await runPlan(plan, {runCommand, write: () => {}});
    expect(result.exitCode).toBe(0);
    expect(plan.tier).toBe(tier);
    expect(formatPlan(plan)).toContain('check-contributor-contract: unscoped (about 6.5 min)');
    expect(runCommand).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        executable: 'yarn',
        arguments_: [CONTRIBUTOR_CHECK]
      })
    );
    expect(result.summary).toContain('check-contributor-contract: PASS');
    expect(readLatestReceipt(root).results).toContainEqual(
      expect.objectContaining({
        label: CONTRIBUTOR_CHECK,
        scope: 'full',
        paths: [],
        outcome: 'passed'
      })
    );
  });

  it.each([
    {tier: 'family', arguments_: ['--family', 'empty']},
    {tier: 'slow', arguments_: ['--slow']}
  ])('exits 4 without running checks for an empty $tier', async ({tier, arguments_}) => {
    const {root} = makeFixture();
    mkdirSync(join(root, 'modules/sample/test/empty'), {recursive: true});
    const selector = writeSelector(root);
    const plan = await buildPlan(parseArguments(['--root', root, ...arguments_]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const runCommand = vi.fn(async () => commandResult());
    const result = await runPlan(plan, {runCommand, write: () => {}});
    expect(plan.tier).toBe(tier);
    expect(result.exitCode).toBe(4);
    expect(result.summary).toContain('no tests selected');
    expect(result.summary).not.toContain('PASS');
    expect(runCommand).not.toHaveBeenCalled();
    expect(readLatestReceipt(root).results).toContainEqual(
      expect.objectContaining({
        label: CONTRIBUTOR_CHECK,
        outcome: 'skipped',
        reason: 'not applicable: no source files changed'
      })
    );
    const child = invokeCli(root, selector, ...arguments_, '--dry-run');
    expect(child.status, child.stderr).toBe(4);
    expect(child.stdout).toContain('no tests selected');
  });

  it.each([
    {tier: 'family', arguments_: ['--family', 'family']},
    {tier: 'slow', arguments_: ['--slow']}
  ])('skips the contributor check in a nonempty $tier run', async ({tier, arguments_}) => {
    const {root} = makeFixture();
    writeJSON(root, 'test/test-tiers.json', {
      schemaVersion: 1,
      slowThresholdSeconds: 8,
      leaveThresholdSeconds: 5,
      slow: [{file: NODE_SPECS[0], project: 'node', seconds: 20, reason: 'fixture'}]
    });
    const selector = writeSelector(root);
    const plan = await buildPlan(
      parseArguments(['--root', root, '--node-only', '--no-typecheck', ...arguments_]),
      {LUMA_CONTRIBUTORS_TEST_SELECTOR: selector}
    );
    const runCommand = vi.fn(async (command: Command) => {
      writeReport(root, command, command.files ?? []);
      return commandResult();
    });
    const result = await runPlan(plan, {runCommand, write: () => {}});
    expect(plan.tier).toBe(tier);
    expect(result.exitCode).toBe(0);
    expect(runCommand).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({step: 'node'}));
    expect(result.summary).toContain(
      'check-contributor-contract: SKIPPED (not applicable: no source files changed)'
    );
  });

  it('reports exit 4 for the real cell-cover fixtures directory', () => {
    const arguments_ = [
      '--family',
      'modules/analysis/test/gpu-spatial-analysis/cell-cover/fixtures',
      '--dry-run'
    ];
    const child = invokeCli(ROOT, undefined, ...arguments_);
    expect(child.status, child.stderr).toBe(4);
    expect(child.stdout).toContain('no tests selected');
    expect(child.stdout).toContain('PARTIAL (tier family): selected 0 of');
    expect(invokeCli(ROOT, undefined, '--help').stdout).toContain(
      '4  No tests selected by --family or --slow'
    );
  });

  it('passes backed specs to W4 and records owed cross-tree consumer stages', async () => {
    const {root} = makeFixture();
    const exampleConsumer = 'examples/deck/react-spatial-analysis/src/consumer.ts';
    const exampleConfig = 'examples/deck/react-spatial-analysis/tsconfig.json';
    const websiteConsumer = 'website/src/consumer.ts';
    const excludedConsumer = 'website/src/excluded.ts';
    const websiteConfig = 'website/tsconfig.json';
    const exampleSpec = 'test/example.spec.ts';
    const websiteSpec = 'modules/sample/test/family/website.node.spec.tsx';
    const script = 'scripts/tool.mjs';
    writeFile(root, exampleConsumer);
    writeFile(root, websiteConsumer);
    writeFile(root, excludedConsumer);
    writeJSON(root, 'tsconfig.json', {include: ['examples/deck/*/src/**/*.ts']});
    writeJSON(root, exampleConfig, {extends: '../../../tsconfig.json'});
    writeJSON(root, websiteConfig, {
      files: ['src/consumer.ts'],
      include: ['src/**/*.ts'],
      exclude: ['src/**/*.ts']
    });
    writeFile(root, script);
    writeFile(
      root,
      exampleSpec,
      "import '../examples/deck/react-spatial-analysis/src/consumer';\n"
    );
    writeFile(root, websiteSpec, "import '../../../../website/src/consumer';\n");
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots'; '--source-roots';");
    const selector = writeSelector(root, {
      typecheckRoots: [
        exampleConsumer,
        websiteConsumer,
        excludedConsumer,
        exampleSpec,
        websiteSpec,
        script
      ],
      steps: ['typecheck-full']
    });
    const plan = await buildPlan(parseArguments(['--root', root, '--files', script]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const owedSteps = [
      'typecheck-full',
      `${exampleConsumer}: yarn tsc -p ${exampleConfig} --noEmit`,
      `${websiteConsumer}: yarn tsc -p ${websiteConfig} --noEmit`,
      `${excludedConsumer}: not compiled by any gate`
    ];
    const owedLine = `owed (not run by tiers): ${owedSteps.join(', ')}`;
    expect(formatPlan(plan)).toContain(owedLine);
    const runCommand = vi.fn(async (command: Command) => {
      const rootsFile = command.arguments_[command.arguments_.indexOf('--roots') + 1];
      expect(JSON.parse(readFileSync(rootsFile, 'utf8'))).toEqual([websiteSpec, exampleSpec]);
      expect(command.arguments_).not.toContain('--source-roots');
      return commandResult();
    });
    const result = await runPlan(plan, {runCommand, write: () => {}});
    expect(result.exitCode).toBe(0);
    expect(runCommand).toHaveBeenCalledTimes(1);
    expect(result.summary).toContain(owedLine);
    expect(readLatestReceipt(root)).toMatchObject({
      typecheckRoots: [websiteSpec, exampleSpec],
      owedSteps,
      notTypecheckedReasons: {
        [exampleConsumer]: `requires yarn tsc -p ${exampleConfig} --noEmit`,
        [websiteConsumer]: `requires yarn tsc -p ${websiteConfig} --noEmit`,
        [excludedConsumer]: 'not compiled by any gate',
        [script]: 'outside spec and module source roots'
      }
    });
  });

  it('runs scoped checks before Node and headless and only delegates full escalation explicitly', async () => {
    const {root, lockPath} = makeFixture();
    const changedSource = 'modules/analysis/src/index.ts';
    const selectedSource = 'modules/analysis/src/nested/widget.tsx';
    const additionalSpec = 'modules/sample/test/extra.node.spec.ts';
    const changedHelper = 'modules/sample/test/family/changed-helper.ts';
    const selectedHelper = 'modules/sample/test/family/selected-helper.mjs';
    const changedDocument = 'docs/readme.md';
    for (const file of [
      changedSource,
      selectedSource,
      additionalSpec,
      changedHelper,
      selectedHelper,
      changedDocument,
      ...OUTSIDE_TYPECHECK_ROOTS
    ])
      writeFile(root, file);
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--roots'; '--source-roots';");
    const selector = writeSelector(root, {
      node: NODE_SPECS,
      headless: HEADLESS_SPECS,
      lintFiles: [changedSource, 'deleted.ts'],
      typecheckRoots: [selectedSource, additionalSpec, selectedHelper, ...OUTSIDE_TYPECHECK_ROOTS],
      checks: ['check-upstream-first', 'check-contributor-contract']
    });
    const plan = await buildPlan(
      parseArguments(['--root', root, '--files', changedSource, changedDocument, changedHelper]),
      {
        LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
      }
    );
    const calls: string[] = [];
    const lines: string[] = [];
    const runCommand = async (command: Command) => {
      calls.push(command.arguments_[0]);
      if (command.arguments_[0] === 'scripts/typecheck-tests.mjs') {
        expect(command.arguments_.slice(1).filter(argument => argument.startsWith('--'))).toEqual([
          '--roots',
          '--source-roots'
        ]);
        expect(JSON.parse(readFileSync(resolve(root, command.arguments_[2]), 'utf8'))).toEqual(
          [...NODE_SPECS, ...HEADLESS_SPECS, additionalSpec].sort()
        );
        expect(JSON.parse(readFileSync(resolve(root, command.arguments_[4]), 'utf8'))).toEqual([
          changedSource,
          selectedSource
        ]);
      }
      if (command.reportFile) writeReport(root, command, command.files ?? []);
      return commandResult(
        0,
        command.arguments_[0] === 'biome' ? 'Checked 1 file in 2ms.' : undefined
      );
    };
    expect(
      (
        await runPlan(plan, {
          runCommand,
          write: line => {
            lines.push(line);
          }
        })
      ).exitCode
    ).toBe(0);
    const receipt = readLatestReceipt(root);
    expect(receipt.notTypechecked).toEqual([...OUTSIDE_TYPECHECK_ROOTS, changedDocument].sort());
    expect(receipt.typecheckHelperFiles).toEqual([changedHelper, selectedHelper]);
    expect(lines).toContain('typecheck: helper files checked only through importing specs: 2');
    expect(receipt.typecheckRoots).toEqual(
      [...NODE_SPECS, ...HEADLESS_SPECS, changedSource, selectedSource, additionalSpec].sort()
    );
    expect(lines).toContain(
      'typecheck: not typechecked by tiers: scripts/packed-consumer.cts (outside spec and module source roots)'
    );
    expect(lines.some(line => line.includes('FALLBACK'))).toBe(false);
    expect(calls).toEqual([
      'biome',
      'scripts/typecheck-tests.mjs',
      'check-upstream-first',
      'scripts/check-contributor-contract.mjs',
      'vitest',
      'vitest'
    ]);
    expect(existsSync(lockPath)).toBe(false);
    const full = {...plan, escalation: {tier: 'full', reasons: ['fixture']}};
    const verify = vi.fn(async () => commandResult(7));
    expect((await runPlan(full, {runCommand: verify, write: () => {}})).exitCode).toBe(3);
    expect(verify).not.toHaveBeenCalled();
    full.options = {...full.options, runFull: true};
    expect((await runPlan(full, {runCommand: verify, write: () => {}})).exitCode).toBe(7);
    expect(verify).toHaveBeenCalledWith(expect.objectContaining({arguments_: ['verify']}));
  });

  it('scopes the fallback tsconfig and preserves inherited ambient types', async () => {
    const {root} = makeFixture();
    const source = 'modules/sample/src/index.ts';
    for (const file of [source, ...OUTSIDE_TYPECHECK_ROOTS]) writeFile(root, file);
    writeJSON(root, 'base.json', {compilerOptions: {types: ['node']}});
    writeFile(
      root,
      'tsconfig.json',
      '{/* fixture */ "extends": "./base.json", "include": ["modules"]}'
    );
    const selector = writeSelector(root, {
      node: NODE_SPECS,
      typecheckRoots: OUTSIDE_TYPECHECK_ROOTS
    });
    const plan = await buildPlan(parseArguments(['--root', root, '--files', source]), {
      LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
    });
    const lines: string[] = [];
    const result = await runPlan(plan, {
      write: line => {
        lines.push(line);
      },
      runCommand: async (command: Command) => {
        if (command.arguments_[0] === 'tsc') {
          const config = JSON.parse(readFileSync(resolve(root, command.arguments_[2]), 'utf8'));
          expect(config).toEqual({
            extends: '../../tsconfig.json',
            include: [],
            files: [source, ...NODE_SPECS].map(file => `../../${file}`),
            compilerOptions: {noEmit: true, incremental: false, types: ['node', 'vite/client']}
          });
        } else {
          writeReport(root, command, NODE_SPECS);
        }
        return commandResult();
      }
    });
    expect(result.exitCode).toBe(0);
    expect(readLatestReceipt(root).notTypechecked).toEqual(OUTSIDE_TYPECHECK_ROOTS);
    expect(lines).toContain(
      'typecheck: FALLBACK scoped tsconfig (typecheck-tests --roots not available)'
    );
  });

  it.each([
    {flags: "'--roots';", source: true, arguments_: ['--roots'], excludedSource: true},
    {
      flags: "'--roots'; '--source-roots';",
      source: false,
      arguments_: ['--roots'],
      excludedSource: false
    }
  ])('sends only supported flags with nonempty lists ($flags)', async ({
    flags,
    source,
    arguments_,
    excludedSource
  }) => {
    const {root} = makeFixture();
    const moduleSource = 'modules/sample/src/index.ts';
    writeFile(root, moduleSource);
    writeFile(root, 'scripts/typecheck-tests.mjs', flags);
    const selector = writeSelector(root, {typecheckRoots: NODE_SPECS});
    const plan = await buildPlan(
      parseArguments(['--root', root, '--files', source ? moduleSource : NODE_SPECS[0]]),
      {LUMA_CONTRIBUTORS_TEST_SELECTOR: selector}
    );
    const runner = vi.fn(async (command: Command) => {
      expect(command.arguments_[0]).toBe('scripts/typecheck-tests.mjs');
      expect(command.arguments_.filter(argument => argument.startsWith('--'))).toEqual(arguments_);
      return commandResult();
    });
    const result = await runPlan(plan, {runCommand: runner, write: () => {}});
    expect(result.exitCode).toBe(0);
    expect(runner).toHaveBeenCalledTimes(1);
    expect(readLatestReceipt(root).notTypechecked).toEqual(excludedSource ? [moduleSource] : []);
  });

  it('lists later typechecks, checks and all 25 Node files when scoped typechecking fails', async () => {
    const {root, lockPath} = makeFixture();
    const source = 'modules/analysis/src/index.ts';
    writeFile(root, source);
    writeFile(root, 'scripts/typecheck-tests.mjs', "'--source-roots';");
    const node = Array.from(
      {length: 25},
      (_, index) =>
        `modules/sample/test/family/fixture-${String(index).padStart(2, '0')}.node.spec.ts`
    );
    for (const file of node) writeFile(root, file);
    const checks = ['check-upstream-first', 'check-contributor-contract'];
    const selector = writeSelector(root, {node, headless: HEADLESS_SPECS, checks});
    const plan = await buildPlan(
      parseArguments(['--root', root, '--files', source, '--node-only']),
      {
        LUMA_CONTRIBUTORS_TEST_SELECTOR: selector
      }
    );
    const runner = vi.fn(async (command: Command) => {
      expect(command.arguments_[0]).toBe('scripts/typecheck-tests.mjs');
      expect(command.arguments_.filter(argument => argument.startsWith('--'))).toEqual([
        '--source-roots'
      ]);
      return commandResult(2);
    });
    const result = await runPlan(plan, {runCommand: runner, write: () => {}});
    expect(result.exitCode).toBe(1);
    expect(runner).toHaveBeenCalledTimes(1);
    expect(result.summary).toContain('node: NOT RUN (25 files)');
    expect(result.summary).toContain('typecheck fallback: NOT RUN (27 files)');
    expect(result.summary).toContain('check-upstream-first: NOT RUN (a preceding step failed)');
    const receipt = readLatestReceipt(root);
    expect(receipt.notRunCount).toBe(27);
    expect(
      receipt.results.filter((entry: {outcome: string}) => entry.outcome === 'not-run')
    ).toEqual(
      [
        {
          step: 'typecheck',
          label: 'typecheck fallback',
          files: [...HEADLESS_SPECS, ...node].sort()
        },
        {step: 'check', label: 'check-upstream-first'},
        {
          step: 'check',
          label: 'check-contributor-contract (scoped: 1 files)',
          scope: 'paths',
          paths: [source],
          note: SCOPED_CONTRACT_NOTE
        },
        {step: 'node', label: 'node', files: node},
        {step: 'headless', label: 'headless', files: HEADLESS_SPECS}
      ].map(entry => ({...entry, outcome: 'not-run', reason: 'a preceding step failed'}))
    );
    expect(existsSync(lockPath)).toBe(false);
  });

  it('records only Node files in unattempted chunks after a Node command fails', async () => {
    const {root} = makeFixture();
    const node = Array.from(
      {length: 151},
      (_, index) =>
        `modules/sample/test/family/fixture-${String(index).padStart(3, '0')}.node.spec.ts`
    );
    const plan = await planFixture(root, {node, headless: HEADLESS_SPECS});
    const runner = vi.fn(async (command: Command) => {
      expect(command.files).toEqual(node.slice(0, 150));
      return commandResult(1);
    });
    const result = await runPlan(plan, {runCommand: runner, write: () => {}});
    expect(result.exitCode).toBe(1);
    expect(runner).toHaveBeenCalledTimes(1);
    expect(result.summary).toContain('node: NOT RUN (1 files)');
    expect(readLatestReceipt(root)).toMatchObject({
      notRunCount: 3,
      results: expect.arrayContaining([
        {
          step: 'node',
          label: 'node',
          files: node.slice(150),
          outcome: 'not-run',
          reason: 'a preceding step failed'
        }
      ])
    });
  });

  it('fails the headless step for a stale GPU lock and records the unattempted files', async () => {
    const {root, lockPath} = makeFixture();
    const deadPid = findDeadPid();
    const ownerFile = writeGpuLockOwner(lockPath, deadPid);
    const plan = await planFixture(root, {headless: HEADLESS_SPECS}, ['--lock-wait', '1s']);
    const runCommand = vi.fn(async () => commandResult());
    const result = await runPlan(plan, {runCommand, write: () => {}});
    expect(result.exitCode).toBe(1);
    expect(result.summary).toContain(
      `headless lock: FAIL (stale headless lock at ${lockPath} held by dead pid ${deadPid}`
    );
    expect(result.summary).toContain(CLEAR_STALE_LOCK_COMMAND);
    expect(runCommand).not.toHaveBeenCalled();
    expect(readLatestReceipt(root)).toMatchObject({
      outcome: 'failed',
      notRunCount: HEADLESS_SPECS.length,
      results: expect.arrayContaining([
        expect.objectContaining({step: 'headless', label: 'headless lock', outcome: 'failed'}),
        expect.objectContaining({
          step: 'headless',
          outcome: 'not-run',
          files: HEADLESS_SPECS,
          reason: 'a preceding step failed'
        })
      ])
    });
    expect(existsSync(ownerFile)).toBe(true);
  });

  it('includes a plain GPU holder description when waiting', async () => {
    const {root, lockPath} = makeFixture();
    const ownerFile = writeFile(lockPath, 'owner', 'manual GPU fixture');
    const plan = await planFixture(root, {headless: HEADLESS_SPECS});
    const lines: string[] = [];
    const result = await runPlan(plan, {
      write: line => {
        lines.push(line);
        if (line.startsWith('headless lock: waiting')) {
          rmSync(ownerFile);
          rmSync(lockPath, {recursive: true});
        }
      },
      runCommand: async command => {
        writeReport(root, command, HEADLESS_SPECS);
        return commandResult();
      }
    });
    expect(result.exitCode).toBe(0);
    expect(lines).toContainEqual(
      expect.stringContaining('a plain mkdir holder ("manual GPU fixture"; no owner.json)')
    );
    expect(existsSync(lockPath)).toBe(false);
  }, 10_000);

  it('releases the GPU lock when the command runner throws', async () => {
    const {root, lockPath} = makeFixture();
    const plan = await planFixture(root, {headless: HEADLESS_SPECS});
    const result = await runPlan(plan, {
      runCommand: async () => {
        expect(existsSync(lockPath)).toBe(true);
        throw new Error('fixture command threw');
      },
      write: () => {}
    });
    expect(result.exitCode).toBe(1);
    expect(result.summary).toContain('headless: FAIL (fixture command threw)');
    expect(existsSync(lockPath)).toBe(false);
  });

  it.each([
    'successful command',
    'failed command',
    'interrupted command'
  ])('records a release error separately after a %s and leaves the exit retry armed', mode => {
    const {root, lockPath} = makeFixture();
    const child = runInstrumentedFixture(
      root,
      {headless: HEADLESS_SPECS},
      `
        const rename = fs.renameSync;
        let injected = false;
        fs.renameSync = (from, to) => {
          if (!injected && from === ${JSON.stringify(lockPath)}) {
            injected = true;
            throw Object.assign(new Error('fixture release EIO'), {code: 'EIO'});
          }
          return rename(from, to);
        };
      `,
      mode === 'successful command'
        ? `
        fs.writeFileSync(resolve(root, command.reportFile), JSON.stringify(
          buildVitestReport(command.files.map(name => ({name})))
        ));
        return {exitCode: 0};
      `
        : mode === 'failed command'
          ? "throw new Error('fixture command failed');"
          : `
        process.kill(process.pid, 'SIGHUP');
        await new Promise(resolveWait => setTimeout(resolveWait, 1000));
      `
    );
    expect(child.status, child.stderr).toBe(1);
    const receipt = readLatestReceipt(root);
    expect(receipt.outcome).toBe('failed');
    expect(receipt.results.filter((result: {step: string}) => result.step === 'lock')).toEqual([
      {
        step: 'lock',
        label: 'headless lock release',
        outcome: 'failed',
        reason: 'fixture release EIO'
      }
    ]);
    if (mode === 'interrupted command') {
      expect(receipt.interruptedBy).toBe('SIGHUP');
      expect(receipt.results).toContainEqual(
        expect.objectContaining({step: 'headless', outcome: 'interrupted'})
      );
    } else {
      const expected =
        mode === 'failed command'
          ? {step: 'headless', outcome: 'failed', reason: 'fixture command failed'}
          : {step: 'headless', outcome: 'passed'};
      expect(receipt.results).toContainEqual(expect.objectContaining(expected));
    }
    expect(existsSync(lockPath)).toBe(false);
  });

  it('records a publication error separately from the completed chunk', () => {
    const {root, lockPath} = makeFixture();
    const child = runInstrumentedFixture(
      root,
      {headless: HEADLESS_SPECS},
      `
      const rename = fs.renameSync;
      let injected = false;
      fs.renameSync = (from, to) => {
        if (!injected && to.endsWith('/latest.json')) {
          const receipt = JSON.parse(fs.readFileSync(from, 'utf8'));
          if (receipt.results.some(result => result.step === 'headless' && result.outcome === 'passed')) {
            injected = true;
            throw new Error('fixture ENOSPC');
          }
        }
        return rename(from, to);
      };
    `,
      `
      fs.writeFileSync(resolve(root, command.reportFile), JSON.stringify(
        buildVitestReport(command.files.map(name => ({name})))
      ));
      return {exitCode: 0};
    `
    );
    expect(child.status, child.stderr).toBe(1);
    const receipt = readLatestReceipt(root);
    expect(receipt.results.filter((result: {step: string}) => result.step === 'headless')).toEqual([
      expect.objectContaining({outcome: 'passed'})
    ]);
    expect(receipt.results).toContainEqual(
      expect.objectContaining({
        step: 'receipt',
        outcome: 'failed',
        reason: expect.stringContaining('fixture ENOSPC')
      })
    );
    expect(existsSync(lockPath)).toBe(false);
  });

  it.each([
    ['SIGINT', 130],
    ['SIGTERM', 143]
  ] as const)('captures %s during initial receipt publication before starting selected work', (signal, exitCode) => {
    const {root} = makeFixture();
    const child = runInstrumentedFixture(
      root,
      {
        node: NODE_SPECS,
        headless: HEADLESS_SPECS,
        checks: ['check-upstream-first']
      },
      `
      const rename = fs.renameSync;
      let injected = false;
      fs.renameSync = (from, to) => {
        rename(from, to);
        if (!injected && to.endsWith('/latest.json')) {
          injected = true;
          process.kill(process.pid, ${JSON.stringify(signal)});
        }
      };
    `,
      "throw new Error('no work should have started');"
    );
    expect(child.status, child.stderr).toBe(exitCode);
    expect(readLatestReceipt(root)).toMatchObject({
      outcome: 'interrupted',
      notRunCount: 4,
      results: [
        {step: 'check', outcome: 'not-run', reason: 'interrupted'},
        {step: 'node', outcome: 'not-run', reason: 'interrupted', files: NODE_SPECS},
        {step: 'headless', outcome: 'not-run', reason: 'interrupted', files: HEADLESS_SPECS}
      ]
    });
  });

  it('delivers a pending signal from the final report read before committing success', () => {
    const {root} = makeFixture();
    const child = runInstrumentedFixture(
      root,
      {node: NODE_SPECS},
      `
      const read = fs.readFileSync;
      const rename = fs.renameSync;
      fs.readFileSync = (path, ...options) => {
        const contents = read(path, ...options);
        if (String(path).endsWith('-node-1.json')) process.kill(process.pid, 'SIGTERM');
        return contents;
      };
      fs.renameSync = (from, to) => {
        if (to.endsWith('/latest.json') && JSON.parse(read(from, 'utf8')).outcome === 'passed')
          fs.writeFileSync(resolve(root, 'premature-pass'), '');
        return rename(from, to);
      };
    `,
      `
      fs.writeFileSync(resolve(root, command.reportFile), JSON.stringify(
        buildVitestReport(command.files.map(name => ({name})))
      ));
      return {exitCode: 0};
    `
    );
    expect(child.status, child.stderr).toBe(143);
    expect(readLatestReceipt(root).outcome).toBe('interrupted');
    expect(existsSync(join(root, 'premature-pass'))).toBe(false);
    expect(child.stdout.split('\n')).not.toContain('PASS');
  });

  it.each([
    'publication',
    'summary output'
  ])('ignores SIGHUP after the terminal receipt during %s', boundary => {
    const {root} = makeFixture();
    const child = runInstrumentedFixture(
      root,
      {node: NODE_SPECS},
      boundary === 'publication'
        ? `
      const rename = fs.renameSync;
      fs.renameSync = (from, to) => {
        const passed = to.endsWith('/latest.json') && JSON.parse(fs.readFileSync(from, 'utf8')).outcome === 'passed';
        rename(from, to);
        if (passed) process.kill(process.pid, 'SIGHUP');
      };
    `
        : `
      const write = process.stdout.write;
      process.stdout.write = (chunk, ...options) => {
        if (String(chunk).includes('qualification: partial')) process.kill(process.pid, 'SIGHUP');
        return write.call(process.stdout, chunk, ...options);
      };
    `,
      `
      fs.writeFileSync(resolve(root, command.reportFile), JSON.stringify(
        buildVitestReport(command.files.map(name => ({name})))
      ));
      return {exitCode: 0};
    `
    );
    expect(child.status, child.stderr).toBe(0);
    expect(readLatestReceipt(root).outcome).toBe('passed');
  });

  it.each([
    {
      mode: 'sampled detached descendant',
      visibility: 'sampled',
      resident: 8,
      reason: 'descendants outlived the command'
    },
    {
      mode: 'late original-group descendant',
      visibility: 'after exit',
      resident: 8,
      reason: 'descendants outlived the command'
    },
    {
      mode: 'RSS limit',
      visibility: 'sampled',
      resident: 14 * 1024 * 1024,
      reason: 'process-tree RSS exceeded'
    },
    {
      mode: 'inherited pipe',
      visibility: 'invisible',
      resident: 8,
      reason: 'command output streams did not close'
    },
    {mode: 'reused leader and descendant PIDs', visibility: 'reused', resident: 8, reason: null}
  ])('handles child resource cleanup and the headless lock during $mode', async ({
    visibility,
    resident,
    reason
  }) => {
    const {root, lockPath} = makeFixture();
    const plan = await planFixture(root, {headless: HEADLESS_SPECS});
    const pidPath = join(root, 'observed-processes.json');
    const escaped = join(root, 'escaped');
    const worker = `
      setTimeout(() => require('node:fs').writeFileSync(${JSON.stringify(escaped)}, ''), 3500);
    `;
    writeExecutable(
      root,
      'yarn',
      `
      const {spawn} = require('node:child_process');
      const fs = require('node:fs');
      const worker = spawn(process.execPath, ['-e', ${JSON.stringify(worker)}], {
        detached: ${visibility !== 'after exit'},
        stdio: ${JSON.stringify(
          visibility === 'reused'
            ? ['ignore', 'ignore', 'ignore']
            : ['ignore', 'inherit', 'inherit']
        )}
      });
      fs.writeFileSync(${JSON.stringify(pidPath)}, JSON.stringify([process.pid, worker.pid, process.ppid]));
      const report = process.argv.find(argument => argument.startsWith('--outputFile.json=')).split('=')[1];
      fs.writeFileSync(report, ${JSON.stringify(
        JSON.stringify(buildVitestReport(HEADLESS_SPECS.map(name => ({name}))))
      )});
      setTimeout(() => process.exit(0), 1500);
    `
    );
    writeExecutable(
      root,
      'ps',
      `
      const fs = require('node:fs');
      if (fs.existsSync(${JSON.stringify(pidPath)})) {
        const [parent, worker, launcher] = JSON.parse(fs.readFileSync(${JSON.stringify(pidPath)}, 'utf8'));
        const visibility = ${JSON.stringify(visibility)};
        function running(pid) {
          try {
            process.kill(pid, 0);
            const stat = '/proc/' + pid + '/stat';
            const state = fs.existsSync(stat) ? fs.readFileSync(stat, 'utf8').split(') ').at(-1)[0] : 'S';
            return state !== 'Z';
          } catch { return false; }
        }
        function print(pid, ppid, pgid, rss, started) {
          process.stdout.write([pid, ppid, pgid, rss, started].join(' ') + '\\n');
        }
        const parentRunning = running(parent);
        if (parentRunning) print(parent, launcher, parent, ${resident}, 'Fri Jan  1 00:00:00 2021');
        if (!parentRunning && visibility === 'reused') {
          print(parent, 1, parent, 8, 'Thu Jan  1 00:00:00 2099');
          print(worker, 1, worker, 8, 'Thu Jan  1 00:00:01 2099');
        } else if (running(worker) && visibility !== 'invisible' && (visibility !== 'after exit' || !parentRunning)) {
          print(worker, parentRunning ? parent : 1, visibility === 'after exit' ? parent : worker, 8, 'Fri Jan  1 00:00:01 2021');
        }
      }
    `
    );
    vi.stubEnv('PATH', `${join(root, 'bin')}:${process.env['PATH']}`);
    const signal = vi.spyOn(process, 'kill');
    const write = vi.fn();
    try {
      const result = await runPlan(plan, {write});
      expect(result.exitCode).toBe(reason ? 1 : 0);
      if (reason) expect(result.summary).toContain(`headless: FAIL (${reason}`);
      expect(existsSync(escaped)).toBe(false);
      if (visibility === 'invisible') {
        const retentionReason = `headless GPU lock retained: process sweep failed (${reason}); clear it with ${CLEAR_STALE_LOCK_COMMAND} after checking that no test browser survives`;
        expect(write).toHaveBeenCalledWith(retentionReason);
        expect(JSON.parse(readFileSync(join(lockPath, 'owner.json'), 'utf8'))).toMatchObject({
          pid: process.pid,
          retainedReason: retentionReason
        });
      } else {
        expect(existsSync(lockPath)).toBe(false);
      }
      if (visibility === 'reused') {
        const [parent, worker] = JSON.parse(readFileSync(pidPath, 'utf8'));
        for (const processId of [parent, -parent, worker])
          expect(signal).not.toHaveBeenCalledWith(processId, 'SIGKILL');
      } else if (visibility !== 'invisible') {
        const [, processId] = JSON.parse(readFileSync(pidPath, 'utf8'));
        const stat = `/proc/${processId}/stat`;
        if (existsSync(stat)) expect(readFileSync(stat, 'utf8')).toMatch(/\) Z /);
        else expect(() => process.kill(processId, 0)).toThrow(/ESRCH/);
      }
    } finally {
      signal.mockRestore();
      if (existsSync(pidPath)) {
        const [, processId] = JSON.parse(readFileSync(pidPath, 'utf8'));
        try {
          process.kill(processId, 'SIGKILL');
        } catch {}
      }
    }
  }, 10_000);

  it.each([
    {project: 'headless', signal: 'SIGINT', exitCode: 130},
    {project: 'headless', signal: 'SIGTERM', exitCode: 143},
    {project: 'headless', signal: 'SIGHUP', exitCode: 129},
    {project: 'headless', signal: null, exitCode: 1},
    {project: 'node', signal: null, exitCode: 1}
  ])('records a failed $project post-exit sweep (signal: $signal)', async ({
    project,
    signal,
    exitCode
  }) => {
    const {root, lockPath} = makeFixture();
    const selector = writeSelector(root, {
      [project]: project === 'headless' ? HEADLESS_SPECS : NODE_SPECS
    });
    const processFile = join(root, 'sweep-process.json');
    const reason = 'ps failed: fixture process table unavailable after exit';
    writeExecutable(
      root,
      'yarn',
      `
      const fs = require('node:fs');
      fs.writeFileSync(${JSON.stringify(processFile)}, JSON.stringify([process.pid, process.ppid]));
      const signal = ${JSON.stringify(signal)};
      if (signal) process.kill(process.ppid, signal);
      setTimeout(() => process.exit(0), signal ? 2000 : 50);
    `
    );
    writeExecutable(
      root,
      'ps',
      `
      const fs = require('node:fs');
      if (!fs.existsSync(${JSON.stringify(processFile)})) process.exit(0);
      const [pid, parent] = JSON.parse(fs.readFileSync(${JSON.stringify(processFile)}, 'utf8'));
      try {
        process.kill(pid, 0);
        const stat = '/proc/' + pid + '/stat';
        if (fs.existsSync(stat) && fs.readFileSync(stat, 'utf8').split(') ').at(-1)[0] === 'Z')
          throw new Error('child exited');
        process.stdout.write([pid, parent, pid, 8, 'Fri Jan  1 00:00:00 2021'].join(' ') + '\\n');
      } catch {
        process.stderr.write('fixture process table unavailable after exit\\n');
        process.exitCode = 1;
      }
    `
    );
    vi.stubEnv('PATH', `${join(root, 'bin')}:${process.env['PATH']}`);
    const child = invokeCli(
      root,
      selector,
      '--files',
      NODE_SPECS[0],
      '--no-lint',
      '--no-typecheck'
    );
    expect(child.status, child.stderr).toBe(exitCode);
    const receipt = readLatestReceipt(root);
    if (signal) {
      expect(receipt).toMatchObject({
        outcome: 'interrupted',
        interruptedBy: signal,
        results: expect.arrayContaining([
          expect.objectContaining({step: 'cleanup', outcome: 'failed', reason}),
          expect.objectContaining({step: project, outcome: 'interrupted', exitCode})
        ])
      });
    } else {
      expect(receipt).toMatchObject({
        outcome: 'failed',
        results: expect.arrayContaining([
          expect.objectContaining({step: project, outcome: 'failed', reason})
        ])
      });
    }
    const warning = `headless GPU lock retained: process sweep failed (${reason}); clear it with ${CLEAR_STALE_LOCK_COMMAND} after checking that no test browser survives`;
    if (project === 'headless') {
      expect(child.stdout.split('\n')).toContain(warning);
      expect(existsSync(lockPath)).toBe(true);
      expect(JSON.parse(readFileSync(join(lockPath, 'owner.json'), 'utf8'))).toMatchObject({
        retainedReason: warning,
        retainedAt: expect.any(String)
      });
      await expect(acquireHeadlessLock({lockPath, waitMilliseconds: 0})).rejects.toMatchObject({
        code: 'HEADLESS_LOCK_STALE',
        message: expect.stringContaining(warning),
        owner: expect.objectContaining({retainedReason: warning})
      });
      const cleared = invokeCli(root, undefined, '--clear-stale-lock');
      expect(cleared.status, cleared.stderr).toBe(0);
      expect(cleared.stdout).toContain(`headless lock: removed ${lockPath}`);
      expect(existsSync(lockPath)).toBe(false);
    } else {
      expect(child.stdout).not.toContain('headless GPU lock retained');
      expect(existsSync(lockPath)).toBe(false);
    }
  });

  it('records a retention error separately from the failed headless sweep', () => {
    const {root, lockPath} = makeFixture();
    const child = runInstrumentedFixture(
      root,
      {headless: HEADLESS_SPECS},
      `
        const rename = fs.renameSync;
        fs.renameSync = (from, to) => {
          if (from.endsWith('.retain.tmp') && to === ${JSON.stringify(join(lockPath, 'owner.json'))})
            throw new Error('fixture retention EIO');
          return rename(from, to);
        };
      `,
      "return {exitCode: 1, cleanupFailure: 'fixture sweep failed'};"
    );
    expect(child.status, child.stderr).toBe(1);
    expect(readLatestReceipt(root)).toMatchObject({
      outcome: 'failed',
      results: expect.arrayContaining([
        expect.objectContaining({
          step: 'headless',
          outcome: 'failed',
          reason: 'fixture sweep failed'
        }),
        {
          step: 'lock',
          label: 'headless lock retention',
          outcome: 'failed',
          reason: 'fixture retention EIO'
        }
      ])
    });
    expect(existsSync(lockPath)).toBe(true);
  });

  it.each([
    ['SIGINT', 130],
    ['SIGTERM', 143],
    ['SIGHUP', 129]
  ] as const)('releases the GPU lock on %s and writes an interrupted receipt', async (signal, exitCode) => {
    const {root, lockPath} = makeFixture();
    const headless = Array.from(
      {length: 61},
      (_, index) => `modules/sample/test/family/file-${String(index).padStart(2, '0')}.spec.ts`
    );
    const selector = writeSelector(root, {headless});
    const processFile = join(root, 'signal-process.json');
    writeExecutable(
      root,
      'ps',
      `
      const fs = require('node:fs');
      if (fs.existsSync(${JSON.stringify(processFile)})) {
        const [pid, parent] = JSON.parse(fs.readFileSync(${JSON.stringify(processFile)}, 'utf8'));
        try {
          process.kill(pid, 0);
          const stat = '/proc/' + pid + '/stat';
          if (!fs.existsSync(stat) || fs.readFileSync(stat, 'utf8').split(') ').at(-1)[0] !== 'Z') {
            process.stdout.write([pid, parent, pid, 8, 'Fri Jan  1 00:00:00 2021'].join(' ') + '\\n');
          }
        } catch {}
      }
    `
    );
    vi.stubEnv('PATH', `${join(root, 'bin')}:${process.env['PATH']}`);
    const workerSource = `
      require('node:fs').writeFileSync(${JSON.stringify(processFile)}, JSON.stringify([process.pid, process.ppid]));
      process.stdout.write('READY\\n');
      setTimeout(() => {
        require('node:fs').writeFileSync('worker-still-running', '');
      }, 2000);
    `;
    const childSource = `
      import {spawn} from 'node:child_process';
      import {buildPlan, parseArguments, runPlan} from ${JSON.stringify(SCRIPT.href)};
      const root = ${JSON.stringify(root)};
      const plan = await buildPlan(parseArguments([
        '--root', root, '--files', ${JSON.stringify(HEADLESS_SPECS[0])}, '--no-lint', '--no-typecheck'
      ]));
      await runPlan(plan, {runCommand: async ({setChild}) => {
        const worker = spawn(process.execPath, ['--input-type=commonjs', '-e', ${JSON.stringify(workerSource)}], {
          cwd: root, detached: true, stdio: ['ignore', 'inherit', 'inherit']
        });
        setChild(worker);
        return new Promise(resolveClose => worker.once('close', status => resolveClose({exitCode: status})));
      }});
    `;
    const child = spawn(process.execPath, ['--input-type=module', '-e', childSource], {
      env: {...process.env, LUMA_CONTRIBUTORS_TEST_SELECTOR: selector},
      stdio: ['ignore', 'pipe', 'pipe']
    });
    const closed = new Promise<number | null>(resolveClose => child.once('close', resolveClose));
    children.push({child, closed});
    await new Promise<void>((resolveReady, rejectReady) => {
      let output = '';
      child.stderr.on('data', chunk => {
        output += chunk;
      });
      child.stdout.on('data', chunk => {
        output += chunk;
        if (output.includes('READY\n')) resolveReady();
      });
      child.once('error', rejectReady);
      child.once('close', code =>
        rejectReady(new Error(`Child exited ${code} before readiness: ${output}`))
      );
    });
    expect(existsSync(lockPath)).toBe(true);
    child.kill(signal);
    expect(await closed).toBe(exitCode);
    // The detached worker inherits the pipe, so close also confirms it has exited.
    expect(existsSync(join(root, 'worker-still-running'))).toBe(false);
    expect(existsSync(lockPath)).toBe(false);
    expect(readLatestReceipt(root)).toMatchObject({
      outcome: 'interrupted',
      notRunCount: 1,
      finishedAt: expect.any(String),
      results: expect.arrayContaining([
        expect.objectContaining({step: 'headless', outcome: 'interrupted', exitCode}),
        expect.objectContaining({
          step: 'headless',
          outcome: 'not-run',
          reason: 'interrupted',
          files: headless.slice(60)
        })
      ])
    });
  });
});
