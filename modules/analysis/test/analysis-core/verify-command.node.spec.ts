// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawn, spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync
} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {runInNewContext} from 'node:vm';
import {setTimeout as delay} from 'node:timers/promises';
import {transformSync} from 'esbuild';
import {afterEach, expect, it} from 'vitest';
import {
  HEADLESS_LOCK_ENV,
  isProcessAlive
} from '../../../../scripts/test-selection/headless-lock.mjs';
import {
  getChildNodeOptions,
  getIsolatedNodeHeapArguments,
  getOptInBrowserDefines,
  getOptInTestExclusions,
  listTestFiles,
  mapWithConcurrency
} from '../../../../scripts/verification-policy.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const directories: string[] = [];

function write(directory: string, path: string, contents: string) {
  mkdirSync(dirname(join(directory, path)), {recursive: true});
  writeFileSync(join(directory, path), contents);
}

function fixture(script: string) {
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'verify-command-')));
  directories.push(directory);
  mkdirSync(join(directory, 'scripts'));
  copyFileSync(join(ROOT, 'scripts', script), join(directory, 'scripts', script));
  if (script === 'verify.mjs' || script === 'typecheck-tests.mjs') {
    const selectionDirectory = 'scripts/test-selection';
    mkdirSync(join(directory, selectionDirectory));
    for (const file of readdirSync(join(ROOT, selectionDirectory)).filter(file =>
      file.endsWith('.mjs')
    )) {
      copyFileSync(join(ROOT, selectionDirectory, file), join(directory, selectionDirectory, file));
    }
  }
  if (script === 'typecheck-tests.mjs') {
    copyFileSync(join(ROOT, 'tsconfig.json'), join(directory, 'tsconfig.json'));
    write(
      directory,
      'examples/deck/react-spatial-analysis/tsconfig.json',
      '{"extends":"../../../tsconfig.json"}'
    );
    write(directory, 'website/tsconfig.json', '{}');
    write(directory, 'website/src/env.d.ts', 'export {};');
    mkdirSync(join(directory, 'node_modules'));
    symlinkSync(
      join(ROOT, 'node_modules/typescript'),
      join(directory, 'node_modules/typescript'),
      'dir'
    );
  }
  for (const helper of [
    'verification-policy.mjs',
    'typescript-project-inputs.mjs',
    'build-record.mjs'
  ]) {
    if (existsSync(join(ROOT, 'scripts', helper))) {
      copyFileSync(join(ROOT, 'scripts', helper), join(directory, 'scripts', helper));
    }
  }
  return directory;
}

function run(directory: string, script: string, arguments_: string[] = [], environment = {}) {
  const diskFixture = join(directory, 'fixture-disk.cjs');
  const nodeArguments = existsSync(diskFixture) ? ['--require', diskFixture] : [];
  const result = spawnSync(
    process.execPath,
    [...nodeArguments, join(directory, 'scripts', script), ...arguments_],
    {
      cwd: directory,
      encoding: 'utf8',
      timeout: 15000,
      env: {...process.env, ...environment}
    }
  );
  return {status: result.status, output: `${result.stdout}${result.stderr}`};
}

afterEach(() => {
  for (const directory of directories.splice(0)) rmSync(directory, {recursive: true, force: true});
});

it('preserves caller heap and other NODE_OPTIONS in every test typecheck child', () => {
  const directory = fixture('typecheck-tests.mjs');
  write(directory, 'test/spec-exclusions.json', '{"excludedFromRuns":{}}');
  mkdirSync(join(directory, 'modules'));
  write(directory, 'test/ordinary.node.spec.ts', 'export {};');
  write(
    directory,
    'node_modules/.bin/tsc',
    `#!${process.execPath}\nprocess.stdout.write(process.env.NODE_OPTIONS + '\\n');`
  );
  chmodSync(join(directory, 'node_modules/.bin/tsc'), 0o755);
  const result = run(directory, 'typecheck-tests.mjs', [], {
    NODE_OPTIONS: '--max-old-space-size=256 --trace-warnings'
  });
  expect(result.status, result.output).toBe(0);
  expect(result.output.match(/--max-old-space-size=256 --trace-warnings/g)).toHaveLength(6);
  expect(result.output).not.toContain('16384');
  const defaults = run(directory, 'typecheck-tests.mjs', [], {NODE_OPTIONS: '--trace-warnings'});
  expect(defaults.status, defaults.output).toBe(0);
  expect(defaults.output.match(/--trace-warnings --max-old-space-size=8192/g)).toHaveLength(6);
  const signed = run(directory, 'typecheck-tests.mjs', [], {
    NODE_OPTIONS: '--max_old_space_size=+256 --trace-warnings'
  });
  expect(signed.status, signed.output).toBe(0);
  expect(signed.output.match(/--max_old_space_size=\+256 --trace-warnings/g)).toHaveLength(6);
  write(directory, 'node_modules/.bin/tsc', `#!${process.execPath}\nprocess.exit(4);`);
  const failed = run(directory, 'typecheck-tests.mjs', [], {NODE_OPTIONS: ''});
  expect(failed.status, failed.output).toBe(4);
  expect(failed.output).not.toContain('example-backed specs');
  expect(failed.output).not.toContain('website-backed specs');
  for (const name of ['example-specs', 'website-specs']) {
    const configuration = JSON.parse(
      readFileSync(join(directory, `.typecheck/tsconfig.${name}.json`), 'utf8')
    );
    expect(configuration.compilerOptions.incremental).toBe(true);
    expect(configuration.compilerOptions.tsBuildInfoFile).toBe(`./${name}.tsbuildinfo`);
  }
});

it('excludes every benchmark suffix from correctness runs and activates the full benchmark inventory', () => {
  const config = readFileSync(join(ROOT, 'vitest.config.ts'), 'utf8');
  expect(config).toContain('BENCHMARK_PATTERNS');
  expect(config).toContain('maxWorkers: 1');
  const manifest = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'));
  expect(manifest.scripts['test-benchmarks']).toBe('node scripts/test-benchmarks.mjs');
});

it('keeps warm build state and bounds concurrent CommonJS work', () => {
  const source = readFileSync(join(ROOT, 'scripts/build.mjs'), 'utf8');
  expect(source).not.toContain('await rm(new URL(`modules/${moduleName}/tsconfig.tsbuildinfo`');
  expect(source).not.toContain('files.map(async file');
  expect(source).toContain('mapWithConcurrency');
});

it('provides a resumable sequential verification command', () => {
  expect(existsSync(join(ROOT, 'scripts/verify.mjs'))).toBe(true);
  const manifest = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'));
  expect(manifest.scripts.verify).toBe('node scripts/verify.mjs');
});

it('final2 G8 forwards a CLI heap override through verify instead of the larger environment heap', () => {
  const directory = verificationFixture();
  const result = spawnSync(
    process.execPath,
    ['--max-old-space-size=256', join(directory, 'scripts/verify.mjs'), '--only', 'lint'],
    {
      cwd: directory,
      encoding: 'utf8',
      timeout: 10000,
      env: {
        ...process.env,
        NODE_OPTIONS: '--max-old-space-size=512',
        PATH: `${join(directory, 'node_modules/.bin')}:${process.env['PATH']}`
      }
    }
  );
  const output = `${result.stdout}${result.stderr}`;
  expect(result.status, output).toBe(0);
  const heap = Number(output.match(/heap-mib=([\d.]+)/)?.[1]);
  expect(heap).toBeGreaterThan(256);
  expect(heap).toBeLessThan(384);
});

it('TOOL-103 accepts a lower CLI heap that overrides an environment heap above the ceiling', () => {
  // Node applies the last heap option and command-line options follow NODE_OPTIONS (AGENTS.md).
  expect(
    getIsolatedNodeHeapArguments('--max-old-space-size=16384 "--max-old-space-size=256"')
  ).toEqual(['--max-old-space-size=256']);
  expect(getChildNodeOptions('--max-old-space-size=16384', ['--max-old-space-size=256'])).toBe(
    '--max-old-space-size=16384 --max-old-space-size=256'
  );
  // The effective value still meets the ceiling, and percentages are refused anywhere.
  expect(() =>
    getChildNodeOptions('--max-old-space-size=256', ['--max-old-space-size=16384'])
  ).toThrow('at most 8192 MiB');
  expect(() =>
    getChildNodeOptions('--max-old-space-size-percentage=50', ['--max-old-space-size=256'])
  ).toThrow('at most 8192 MiB');
  expect(() =>
    getChildNodeOptions('--max-old-space-size=abc', ['--max-old-space-size=256'])
  ).toThrow('at most 8192 MiB');

  const directory = verificationFixture();
  const result = spawnSync(
    process.execPath,
    ['--max-old-space-size=256', join(directory, 'scripts/verify.mjs'), '--only', 'lint'],
    {
      cwd: directory,
      encoding: 'utf8',
      timeout: 10000,
      env: {
        ...process.env,
        NODE_OPTIONS: '--max-old-space-size=16384',
        PATH: `${join(directory, 'node_modules/.bin')}:${process.env['PATH']}`
      }
    }
  );
  const output = `${result.stdout}${result.stderr}`;
  expect(result.status, output).toBe(0);
  const heap = Number(output.match(/heap-mib=([\d.]+)/)?.[1]);
  expect(heap).toBeGreaterThan(256);
  expect(heap).toBeLessThan(384);
});

function verificationFixture() {
  const directory = fixture('verify.mjs');
  // These commands are tiny stand-ins; test disk policy independently of host free space.
  write(
    directory,
    'fixture-disk.cjs',
    `const fs = require('node:fs');
let diskChecks = 0;
fs.statfsSync = () => {
  diskChecks++;
  const chunkDisk = diskChecks > 1 ? process.env.FIXTURE_CHUNK_FREE_DISK_GIB : undefined;
  const available = Number(chunkDisk ?? process.env.FIXTURE_FREE_DISK_GIB ?? 16);
  return {bsize: 1024, bavail: available * 1024 ** 2};
};
const append = fs.appendFileSync;
fs.appendFileSync = function (file, contents, ...options) {
  if (process.env.FAIL_COMMAND_LOG && /-command-\\d+\\.log$/.test(String(file)) &&
      String(contents).includes('fixture trigger command log failure'))
    throw Object.assign(new Error('ENOSPC: fixture command log is full'), {code: 'ENOSPC'});
  return append.call(this, file, contents, ...options);
};
const kill = process.kill;
process.kill = function (pid, signal) {
  const file = '.typecheck/worker-helper.json';
  if (process.env.DETACHED_HEADLESS === 'unkillable-helper' && signal === 'SIGKILL' &&
      fs.existsSync(file) && JSON.parse(fs.readFileSync(file, 'utf8')).pid === pid)
    throw Object.assign(new Error('fixture helper cannot be killed'), {code: 'EPERM'});
  return kill.call(this, pid, signal);
};
require('node:module').syncBuiltinESMExports();`
  );
  // The shared sandbox forbids ps. A deterministic stand-in exercises enforcement without
  // inspecting unrelated processes or starting any real verification command.
  write(
    directory,
    'node_modules/.bin/ps',
    `#!${process.execPath}
const fs = require('node:fs');
function processIsAlive(pid) {
  try { process.kill(pid, 0); return true; } catch { return false; }
}
function row(pid, parent, group, rss, startTime) {
  process.stdout.write([pid, parent, group, rss, startTime].join(' ') + '\\n');
}
row(process.ppid, 1, process.ppid, process.env.RSS_KIB ?? '10240', 'Fri Nov 20 00:00:00 2026');
const wrapperFile = '.typecheck/verification-process.json';
if (fs.existsSync(wrapperFile)) {
  const {pid, parent, startTime, step} = JSON.parse(fs.readFileSync(wrapperFile, 'utf8'));
  if (parent === process.ppid) {
    if (processIsAlive(pid)) row(pid, parent, pid, 100, startTime);
    else if (process.env.FAIL_SWEEP === step) {
      process.stderr.write('fixture ps failure after exit\\n');
      process.exit(4);
    }
  }
}
const observationFile = '.typecheck/detached-process.json';
if (process.env.DETACHED_HEADLESS && fs.existsSync(observationFile)) {
  const {wrapper, grandchild, group, startTime} = JSON.parse(fs.readFileSync(observationFile, 'utf8'));
  const wrapperAlive = processIsAlive(wrapper);
  const sampled = fs.existsSync('.typecheck/worker-sampled');
  const mode = process.env.DETACHED_HEADLESS;
  const hasHelper = ['helper-sampled', 'helper-sweep', 'unkillable-helper'].includes(mode);
  if (processIsAlive(grandchild)) {
    const currentStart = !wrapperAlive && mode === 'reused-start'
      ? 'Fri Nov 20 00:00:01 2026' : startTime;
    row(grandchild, wrapperAlive && (!hasHelper || !sampled) ? wrapper : 1, group, 100, currentStart);
    if (wrapperAlive) fs.writeFileSync('.typecheck/worker-sampled', '');
  }
  const helperFile = '.typecheck/worker-helper.json';
  if (hasHelper && (mode === 'helper-sampled' || !wrapperAlive) && fs.existsSync(helperFile)) {
    const helper = JSON.parse(fs.readFileSync(helperFile, 'utf8'));
    if (processIsAlive(helper.pid)) {
      row(helper.pid, processIsAlive(grandchild) ? grandchild : 1, group, 1024, helper.startTime);
      if (wrapperAlive) fs.writeFileSync('.typecheck/helper-sampled', '');
    }
  }
}`
  );
  chmodSync(join(directory, 'node_modules/.bin/ps'), 0o755);
  write(
    directory,
    'node_modules/.bin/yarn',
    `#!/bin/sh\nexec "${process.execPath}" "${join(directory, 'fake-yarn.cjs')}" "$@"\n`
  );
  chmodSync(join(directory, 'node_modules/.bin/yarn'), 0o755);
  write(
    directory,
    'node_modules/.bin/npm',
    `#!${process.execPath}\nprocess.stdout.write('10.0.0');`
  );
  chmodSync(join(directory, 'node_modules/.bin/npm'), 0o755);
  write(
    directory,
    'fixture-worker.cjs',
    `
const fs = require('node:fs');
const {spawn} = require('node:child_process');
const waiting = setInterval(() => {
  if (!fs.existsSync('.typecheck/worker-sampled')) return;
  clearInterval(waiting);
  const helper = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], {stdio: 'ignore'});
  helper.unref();
  const file = '.typecheck/worker-helper.json';
  fs.writeFileSync(file + '.tmp', JSON.stringify({
    pid: helper.pid, startTime: new Date().toUTCString().replace(/ GMT$/, '')
  }));
  fs.renameSync(file + '.tmp', file);
  setInterval(() => {}, 1000);
}, 20);
`
  );
  write(
    directory,
    'fake-yarn.cjs',
    `
const fs = require('node:fs');
const path = require('node:path');
const arguments_ = process.argv.slice(2);
if (arguments_[0] === '--version') { process.stdout.write('1.22.22\\n'); process.exit(0); }
function writeObservation(file, record) {
  const temporary = file + '.' + process.pid + '.tmp';
  fs.writeFileSync(temporary, JSON.stringify(record));
  fs.renameSync(temporary, file);
}
const startTime = new Date().toUTCString().replace(/ GMT$/, '');
if (process.pid) writeObservation('.typecheck/verification-process.json', {
  pid: process.pid, parent: process.ppid, startTime, step: arguments_[0]
});
fs.appendFileSync('.typecheck/commands.jsonl', JSON.stringify(arguments_) + '\\n');
process.stdout.write('heap-mib=' + require('node:v8').getHeapStatistics().heap_size_limit / 1024 ** 2 + '\\n');
if (arguments_[0] === process.env.FAIL_STEP) process.exit(7);
if (arguments_[0] === 'vitest') {
  const kind = arguments_[arguments_.indexOf('--project') + 1];
  const files = require('./scripts/verification-policy.mjs').listTestFiles(process.cwd(), kind, process.env);
  if (process.env.DISCOVERY_EXTRA_KIND === kind)
    files.push('modules/analysis/test/dist/unlisted' + (kind === 'node' ? '.node' : '') + '.spec.ts');
  if (process.env.DISCOVERY_DUPLICATE) files.push(files[0]);
  const projectName = kind === 'node' ? 'node' : 'headless (chromium)';
  const output = arguments_.find(argument => argument.startsWith('--json=')).slice('--json='.length);
  fs.writeFileSync(output, JSON.stringify(files.map(file => ({
    file: path.resolve(file), projectName: process.env.DISCOVERY_WRONG_PROJECT || projectName
  }))));
}
if (arguments_[0] === 'typecheck-tests' && process.env.SUMMARY_MODE !== 'missing') {
  const summaryFile = arguments_[arguments_.indexOf('--summary-file') + 1];
  const noSkip = arguments_.includes('--no-skip');
  const mode = process.env.SUMMARY_MODE;
  const ordinary = 'modules/analysis/test/ordinary.node.spec.ts';
  const example = 'examples/test/example.node.spec.ts';
  const website = 'website/test/website.node.spec.ts';
  const inventory = [{label: 'tests: analysis', configuration: '.typecheck/test-families/analysis.json', files: [ordinary]}];
  const inventoryFile = '.typecheck/test-family-stages.json';
  if (mode === 'missing-inventory') fs.rmSync(inventoryFile, {force: true});
  else fs.writeFileSync(inventoryFile, JSON.stringify(inventory));
  fs.writeFileSync('.typecheck/tsconfig.example-specs.json', JSON.stringify({
    include: ['../website/src/env.d.ts', '../' + example]
  }));
  fs.writeFileSync('.typecheck/tsconfig.website-specs.json', JSON.stringify({
    include: ['../website/src/env.d.ts', '../' + website]
  }));
  const stages = [
    [inventory[0].label, inventory[0].configuration],
    ['example-backed specs', '.typecheck/tsconfig.example-specs.json'],
    ['website-backed specs', '.typecheck/tsconfig.website-specs.json']
  ].map(([name, configuration]) => ({name, configuration, seconds: 0, status: 'passed', reason: null}));
  if (mode === 'failed') stages[0].status = 'failed';
  if (mode === 'skipped') stages[0].status = 'skipped';
  if (mode === 'duplicate') stages[1].name = stages[0].name;
  if (mode === 'wrong-configuration') stages[0].configuration = '.typecheck/test-families/other.json';
  if (mode === 'truncated') stages.pop();
  const exclusionFile = 'test/spec-exclusions.json';
  const exclusions = fs.existsSync(exclusionFile)
    ? JSON.parse(fs.readFileSync(exclusionFile, 'utf8')).excludedFromTypecheck ?? {} : {};
  const expectedDrops = Object.keys(exclusions).map(path => ({path, reason: 'excluded from typecheck'}));
  if (mode === 'omit-drop') expectedDrops.pop();
  const accounting = {
    acceptedRoots: mode === 'zero-roots' ? [] : mode === 'missing-root' ? [example, ordinary] : [example, ordinary, website],
    acceptedSourceRoots: [],
    droppedRoots: mode === 'unlisted-drop' ? [{path: 'modules/not-excluded.spec.ts', reason: 'excluded from typecheck'}]
      : mode === 'omit-all-drops' ? [] : expectedDrops
  };
  fs.writeFileSync(summaryFile, mode === 'corrupt' ? '{' : JSON.stringify({
    schemaVersion: 1, mode: mode === 'scoped' ? 'scoped' : 'full',
    noSkip, skipEnabled: !noSkip || mode === 'skip-enabled', exitCode: Number(mode === 'failed'), total: stages.length,
    skipped: stages.filter(stage => stage.status === 'skipped').length,
    passed: stages.filter(stage => stage.status === 'passed').length,
    failed: Number(mode === 'failed'), notRun: 0, stages,
    ...(mode === 'missing-accounting' ? {} : accounting)
  }));
  if (mode === 'nonzero') process.exit(7);
}
if (arguments_[0] === 'test-headless' || arguments_[0] === 'test-node') {
  if (process.env.RECORD_WORKER_ENV) {
    fs.writeFileSync('.typecheck/worker-environment.json', JSON.stringify({
      maxWorkers: process.env.VITEST_MAX_WORKERS, minWorkers: process.env.VITEST_MIN_WORKERS
    }));
  }
  const lockPath = process.env.${HEADLESS_LOCK_ENV};
  if (lockPath) {
    const ownerFile = path.join(lockPath, 'owner.json');
    const owner = fs.existsSync(ownerFile) ? JSON.parse(fs.readFileSync(ownerFile, 'utf8')) : null;
    const held = owner?.pid === process.ppid && owner.command.startsWith('verify test-headless ');
    process.stdout.write('fixture GPU lock=' + (held ? 'owned' : fs.existsSync(lockPath) ? 'other' : 'absent') + '\\n');
  }
  if (arguments_[0] === 'test-headless' && process.env.INTERRUPT_HEADLESS) {
    process.kill(process.ppid, 'SIGTERM');
    setInterval(() => {}, 1000);
  } else {
    const files = arguments_.slice(1).filter(argument => /\\.spec\\.(?:ts|js)$/.test(argument));
    if (process.env.OMIT_FILE) files.pop();
    const skipped = Boolean(process.env.ALL_SKIPPED);
    const report = {
      success: true, numTotalTestSuites: files.length, numTotalTests: files.length,
      numPassedTests: skipped ? 0 : files.length, numFailedTests: 0,
      numPendingTests: skipped ? files.length : 0, numTodoTests: 0,
      testResults: files.map(file => ({name: path.resolve(file), startTime: 1000, endTime: 3500, assertionResults: [{status: skipped ? 'skipped' : 'passed'}]}))
    };
    fs.writeFileSync(arguments_.find(argument => argument.startsWith('--outputFile.json=')).slice('--outputFile.json='.length), JSON.stringify(report));
  }
  if (arguments_[0] === 'test-headless' && process.env.DETACHED_HEADLESS) {
    const {spawn} = require('node:child_process');
    const mode = process.env.DETACHED_HEADLESS;
    const detached = mode !== 'same-group';
    const hasHelper = ['helper-sampled', 'helper-sweep', 'unkillable-helper'].includes(mode);
    const workerArguments = hasHelper ? ['fixture-worker.cjs'] : ['-e', 'setInterval(() => {}, 1000)'];
    const grandchild = spawn(process.execPath, workerArguments, {
      detached, stdio: 'ignore'
    });
    grandchild.unref();
    writeObservation('.typecheck/detached-process.json', {
      wrapper: process.pid, grandchild: grandchild.pid,
      group: detached ? grandchild.pid : process.pid,
      startTime: new Date().toUTCString().replace(/ GMT$/, '')
    });
    if (mode === 'interrupt') {
      setTimeout(() => {
        process.kill(process.ppid, 'SIGTERM');
        setInterval(() => {}, 1000);
      }, 150);
    } else {
      const deadline = Date.now() + 4000;
      const marker = mode === 'helper-sampled' ? '.typecheck/helper-sampled'
        : hasHelper ? '.typecheck/worker-helper.json' : '.typecheck/worker-sampled';
      const waitForSample = setInterval(() => {
        if (fs.existsSync(marker)) {
          clearInterval(waitForSample);
          if (mode === 'log-failure') {
            process.stdout.write('fixture trigger command log failure\\n');
            setInterval(() => {}, 1000);
          }
        }
        else if (Date.now() >= deadline) {
          clearInterval(waitForSample);
          process.exitCode = 8;
        }
      }, 20);
    }
  }
}
`
  );
  write(directory, 'modules/analysis/test/ordinary.node.spec.ts', 'export {};');
  write(directory, 'modules/analysis/test/first/one.spec.ts', '');
  write(directory, 'modules/analysis/test/second/two.spec.ts', '');
  write(directory, 'modules/analysis/test/second/timing-bench.spec.ts', '');
  return directory;
}

function verificationEnvironment(directory: string, environment = {}) {
  return {
    npm_execpath: join(directory, 'fake-yarn.cjs'),
    PATH: `${join(directory, 'node_modules/.bin')}:${process.env['PATH']}`,
    [HEADLESS_LOCK_ENV]: join(directory, '.typecheck/headless.lock'),
    ...environment
  };
}

function runVerification(directory: string, arguments_: string[], environment = {}) {
  return run(directory, 'verify.mjs', arguments_, verificationEnvironment(directory, environment));
}

function readVerificationReceipt(directory: string) {
  return JSON.parse(readFileSync(join(directory, '.typecheck/verify/latest.json'), 'utf8'));
}

function readCommands(directory: string): string[][] {
  const file = join(directory, '.typecheck/commands.jsonl');
  return existsSync(file)
    ? readFileSync(file, 'utf8')
        .trim()
        .split('\n')
        .map(line => JSON.parse(line))
    : [];
}

it('runs steps in order, stops on the first failure, and resumes only the requested steps', () => {
  const directory = verificationFixture();
  const failed = runVerification(directory, [], {FAIL_STEP: 'check-contributor-contract'});
  expect(failed.status, failed.output).toBe(1);
  expect(readCommands(directory).map(command => command[0])).toEqual([
    'lint',
    'check-upstream-first',
    'check-format-parser-imports',
    'check-contributor-contract'
  ]);
  rmSync(join(directory, '.typecheck/commands.jsonl'));
  const resumed = runVerification(directory, ['--from', 'test-node']);
  expect(resumed.status, resumed.output).toBe(0);
  const commands = readCommands(directory);
  expect(commands.map(command => command[0])).toEqual([
    'vitest',
    'test-node',
    'vitest',
    'test-headless'
  ]);
  const receipt = readVerificationReceipt(directory);
  expect(commands[0]).toEqual([
    'vitest',
    'list',
    '--project',
    'node',
    '--filesOnly',
    `--json=${join(directory, '.typecheck/verify', `${receipt.id}-node-discovery.json`)}`
  ]);
  expect(commands[1]).toEqual([
    'test-node',
    'modules/analysis/test/ordinary.node.spec.ts',
    '--maxWorkers=1',
    '--reporter=default',
    '--reporter=json',
    `--outputFile.json=${join(directory, '.typecheck/verify', `${receipt.id}-node-1.json`)}`
  ]);
  expect(receipt.inventories.node.selected).toEqual([
    'modules/analysis/test/ordinary.node.spec.ts'
  ]);
  expect(receipt.inputChanges).toEqual([]);
  expect(resumed.output).toContain('matched 2 files in 1 packed chunks');
  expect(resumed.output).toContain('(partial)');
  rmSync(join(directory, '.typecheck/commands.jsonl'));
  expect(runVerification(directory, ['--only', 'lint']).status).toBe(0);
  expect(readCommands(directory)).toEqual([['lint']]);
});

it('R1 launches the Yarn shell shim through PATH and runs lint exactly once', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'lint'], {
    npm_execpath: join(directory, 'node_modules/.bin/yarn')
  });
  expect(result.status, result.output).toBe(0);
  expect(readCommands(directory)).toEqual([['lint']]);
});

it('R2 excludes four opt-in jobs by default and keeps explicitly enabled jobs eligible', () => {
  const directory = verificationFixture();
  const jobs = [
    [
      'modules/analysis/test/gpu-spatial-analysis/delaunay-tessellation/ab/delaunay-ab.spec.ts',
      'A5_AB',
      '1'
    ],
    [
      'modules/analysis/test/gpu-spatial-analysis/polygon-overlay/ab/overlay-ab.spec.ts',
      'A5_AB',
      '1'
    ],
    [
      'modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/vecchia-float32-gpu-study.spec.ts',
      'VITE_VECCHIA_FLOAT32_STUDY',
      '1'
    ],
    [
      'modules/lenses/test/computation-lenses/capture-records.spec.ts',
      'VITE_CAPTURE_LENS_RECORDS',
      '1'
    ]
  ];
  for (const [file] of jobs) write(directory, file, '');
  expect(listTestFiles(directory, 'headless', {})).toEqual([
    'modules/analysis/test/first/one.spec.ts',
    'modules/analysis/test/second/two.spec.ts'
  ]);
  for (const [file, flag, value] of jobs)
    expect(listTestFiles(directory, 'headless', {[flag]: value})).toContain(file);
  for (const [file, flag, value] of jobs) {
    expect(getOptInTestExclusions({})).toContain(file);
    expect(getOptInTestExclusions({[flag]: value})).not.toContain(file);
  }
  const skipped = runVerification(directory, ['--only', 'test-headless'], {ALL_SKIPPED: 'true'});
  expect(skipped.status).toBe(1);
  expect(skipped.output).toContain('No passing test executed');
});

it.each([
  ['smolvlm', 'VITE_SMOLVLM_WEIGHTS'],
  ['florence2', 'VITE_FLORENCE2_WEIGHTS']
])('includes the %s checkpoint in both projects only when its own flag is nonempty', (model, flag) => {
  const directory = verificationFixture();
  const suites = ['smolvlm', 'florence2'].flatMap(contributor =>
    (['node', 'headless'] as const).map(project => {
      const suffix = project === 'node' ? '.node.spec.ts' : '.spec.ts';
      const file = `modules/analysis/test/gpu-raster/${contributor}/gpu-${contributor}-checkpoint${suffix}`;
      write(directory, file, '');
      return {contributor, project, file};
    })
  );
  const enabled = {[flag]: join(directory, 'weights', model)};
  for (const {contributor, project, file} of suites) {
    for (const environment of [{}, {[flag]: ''}]) {
      expect(getOptInTestExclusions(environment)).toContain(file);
      expect(listTestFiles(directory, project, environment)).not.toContain(file);
    }
    expect(getOptInTestExclusions(enabled).includes(file)).toBe(contributor !== model);
    expect(listTestFiles(directory, project, enabled).includes(file)).toBe(contributor === model);
  }
});

it('R2 forwards only A5_AB to both direct and reflective browser gates', () => {
  const source = readFileSync(join(ROOT, 'test/utils/verification-opt-in-env.mjs'), 'utf8');
  for (const value of ['', '1']) {
    const define = getOptInBrowserDefines({A5_AB: value, SECRET: 'must not be forwarded'});
    expect(JSON.stringify(define)).not.toContain('must not be forwarded');
    const compiled = transformSync(source, {define}).code;
    const context = {process: {env: {A5_AB: undefined as string | undefined}}};
    runInNewContext(compiled, context);
    expect(context.process.env.A5_AB).toBe(value);
    expect(Reflect.get(context.process.env, 'A5_AB')).toBe(value);
  }
});

it('R6 rejects underscore percentage heaps and preserves signed lower heaps in child Node', () => {
  const directory = verificationFixture();
  const percentage = runVerification(directory, ['--only', 'lint'], {
    NODE_OPTIONS: '--max_old_space_size_percentage=90'
  });
  expect(percentage.status, percentage.output).toBe(1);
  expect(percentage.output).toContain('at most 8192 MiB');
  expect(readCommands(directory)).toEqual([]);
  const signed = runVerification(directory, ['--only', 'lint'], {
    NODE_OPTIONS: '--max-old-space-size=+256'
  });
  expect(signed.status, signed.output).toBe(0);
  const heap = Number(signed.output.match(/heap-mib=([\d.]+)/)?.[1]);
  expect(heap).toBeGreaterThan(256);
  expect(heap).toBeLessThan(384);
  expect(signed.output).not.toContain('--max-old-space-size=8192');
});

it('fails and terminates the command when sampled RSS exceeds the documented ceiling', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'lint'], {
    RSS_KIB: String(13 * 1024 * 1024)
  });
  expect(result.status, result.output).toBe(1);
  expect(result.output).toContain('RSS exceeded 12 GiB');
});

it('refuses low-disk heavy steps before spawning them and rejects unknown resume steps', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'build'], {FIXTURE_FREE_DISK_GIB: '4'});
  expect(result.status).toBe(1);
  expect(result.output).toContain('Free disk 4.00 GiB is below the 8 GiB floor');
  expect(result.output).toContain('no heavy command started');
  expect(readCommands(directory)).toEqual([]);
  expect(runVerification(directory, ['--only', 'typo']).status).toBe(1);
  expect(runVerification(directory, ['--from', 'lint', '--only', 'build']).status).toBe(1);
});

it('rejects a successful browser process that omitted a file or executed no tests', () => {
  const directory = verificationFixture();
  for (const [environment, message] of [
    [{OMIT_FILE: 'true'}, 'Headless inventory mismatch'],
    [{ALL_SKIPPED: 'true'}, 'No passing test executed']
  ] as const) {
    const result = runVerification(directory, ['--only', 'test-headless'], environment);
    expect(result.status, result.output).toBe(1);
    expect(result.output).toContain(message);
    const record = readVerificationReceipt(directory);
    expect(record.inventories.headless.plan[0].files).toHaveLength(2);
    const directories = ['modules/analysis/test/first', 'modules/analysis/test/second'];
    expect(record.inventories.headless.plan[0].directories).toEqual(directories);
    const hint = `; to tell a cross-file interaction from a real failure, rerun these directories one per process: yarn verify --only test-headless --chunking directory (directories: ${directories.join(', ')})`;
    expect(record.commands.at(-1).failure.endsWith(hint)).toBe(true);
    expect(record.failure.endsWith(hint)).toBe(true);
    expect(result.output).toContain(hint);
  }
});

it('requires a passing assertion in every Node area', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-node'], {ALL_SKIPPED: 'true'});
  expect(result.status, result.output).toBe(1);
  expect(result.output).toContain(
    'Node report for analysis-terrain-utils has no passing assertion'
  );
  expect(readVerificationReceipt(directory).commands.at(-1).outcome).toBe('failed');
});

it.each([
  'node',
  'headless'
])('refuses to start %s chunks when Vitest discovers a pruned spec', kind => {
  const directory = verificationFixture();
  const omitted = `modules/analysis/test/dist/unlisted${kind === 'node' ? '.node' : ''}.spec.ts`;
  write(directory, omitted, '');
  const result = runVerification(directory, ['--only', `test-${kind}`], {
    DISCOVERY_EXTRA_KIND: kind
  });
  expect(result.status, result.output).toBe(1);
  const label = kind === 'node' ? 'Node' : 'Headless';
  expect(result.output).toContain(
    `${label} discovery mismatch: vitest-only [${omitted}]; inventory-only []`
  );
  expect(readCommands(directory).map(command => command[0])).toEqual(['vitest']);
  expect(readVerificationReceipt(directory)).toMatchObject({
    qualification: 'failed',
    commands: [{label: `test-${kind} discovery`, outcome: 'failed'}]
  });
  expect(existsSync(join(directory, '.typecheck/headless.lock'))).toBe(false);
});

it('records the packed rerun hint when the chunk disk check fails before spawn', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-headless'], {
    FIXTURE_CHUNK_FREE_DISK_GIB: '4'
  });
  expect(result.status, result.output).toBe(1);
  expect(readCommands(directory).map(command => command[0])).toEqual(['vitest']);
  expect(existsSync(join(directory, '.typecheck/headless.lock'))).toBe(false);
  const record = readVerificationReceipt(directory);
  expect(record.commands.at(-1)).toMatchObject({
    exitCode: null,
    outcome: 'failed',
    failure: expect.stringMatching(/^Free disk .*; to tell a cross-file interaction/)
  });
  expect(record.failure).toContain(record.commands.at(-1).failure);
});

it.each([
  ['missing', 'cannot read typecheck-tests summary'],
  ['corrupt', 'cannot read typecheck-tests summary'],
  ['failed', 'invalid typecheck-tests summary'],
  ['skipped', 'invalid typecheck-tests summary'],
  ['skip-enabled', 'invalid typecheck-tests summary'],
  ['scoped', 'invalid typecheck-tests summary'],
  ['duplicate', 'invalid typecheck-tests summary: duplicate stage names'],
  ['missing-inventory', 'cannot read typecheck-tests stage inventory'],
  ['truncated', 'typecheck-tests stage inventory mismatch'],
  ['wrong-configuration', 'typecheck-tests stage inventory mismatch'],
  ['zero-roots', 'invalid typecheck-tests root accounting'],
  ['missing-accounting', 'invalid typecheck-tests root accounting'],
  ['unlisted-drop', 'invalid typecheck-tests dropped root accounting'],
  ['missing-root', 'typecheck-tests accepted roots do not match the stage inventory'],
  ['omit-all-drops', 'typecheck-tests dropped roots do not match the exclusions'],
  ['omit-drop', 'typecheck-tests dropped roots do not match the exclusions']
])('rejects a %s typecheck-tests summary after a zero exit', (mode, message) => {
  const directory = verificationFixture();
  if (mode.startsWith('omit-')) {
    write(
      directory,
      'test/spec-exclusions.json',
      JSON.stringify({
        excludedFromTypecheck: {
          'modules/analysis/test/excluded-first.spec.ts': 'fixture',
          'modules/analysis/test/excluded-second.spec.ts': 'fixture'
        }
      })
    );
  }
  const result = runVerification(directory, ['--only', 'typecheck-tests'], {SUMMARY_MODE: mode});
  expect(result.status, result.output).toBe(1);
  expect(result.output).toContain(message);
  const record = readVerificationReceipt(directory);
  expect(record).toMatchObject({
    qualification: 'failed',
    executedSteps: [],
    commands: [{label: 'typecheck-tests', exitCode: 0, outcome: 'failed'}]
  });
  expect(record).not.toHaveProperty('typecheckTests');
});

it('always forwards --no-skip and records the exact typecheck-tests evidence', () => {
  const directory = verificationFixture();
  const obsolete = runVerification(directory, ['--typecheck-no-skip']);
  expect(obsolete.status, obsolete.output).toBe(1);
  expect(obsolete.output).toContain('Invalid option: --typecheck-no-skip');
  const result = runVerification(directory, ['--only', 'typecheck-tests']);
  expect(result.status, result.output).toBe(0);
  expect(result.output).toMatch(/typecheck-tests: PASS .*; checked all 3 stages \(--no-skip\);/);
  const record = readVerificationReceipt(directory);
  const summaryFile = join(
    directory,
    '.typecheck/verify',
    `${record.id}-typecheck-tests-summary.json`
  );
  expect(readCommands(directory)).toEqual([
    ['typecheck-tests', '--summary-file', summaryFile, '--no-skip']
  ]);
  expect(record.options.typecheckNoSkip).toBe(true);
  expect(record.typecheckTests).toEqual({
    summaryFile,
    sha256: createHash('sha256').update(readFileSync(summaryFile)).digest('hex'),
    byteLength: readFileSync(summaryFile).byteLength,
    noSkip: true,
    total: 3,
    skipped: 0,
    passed: 3,
    skippedStages: []
  });
});

it('fails a nonzero typecheck-tests exit even when its summary claims a full pass', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'typecheck-tests'], {
    SUMMARY_MODE: 'nonzero'
  });
  expect(result.status, result.output).toBe(1);
  expect(readVerificationReceipt(directory)).toMatchObject({
    qualification: 'failed',
    commands: [{label: 'typecheck-tests', exitCode: 7, outcome: 'failed', failure: 'exit 7'}]
  });
  expect(readVerificationReceipt(directory)).not.toHaveProperty('typecheckTests');
});

it('prints both chunk counts and the selected plan without starting commands or writing receipts', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--plan', '--chunking', 'directory']);
  expect(result.status, result.output).toBe(0);
  expect(result.output).toContain('Node 1 files in 1 area chunks');
  expect(result.output).toContain('headless 2 files in 2 directory chunks');
  expect(result.output).toContain('1 packed, 2 directory');
  expect(result.output).toContain(
    'test-headless modules/analysis/test/first: 1 files, 1.00 s predicted'
  );
  expect(result.output).not.toMatch(/^  modules\//m);
  const verbose = runVerification(directory, ['--plan', '--verbose', '--chunking', 'directory']);
  expect(verbose.status, verbose.output).toBe(0);
  expect(verbose.output.split('\n').filter(line => line.startsWith('  '))).toEqual([
    '  modules/analysis/test/ordinary.node.spec.ts',
    '  modules/analysis/test/first/one.spec.ts',
    '  modules/analysis/test/second/two.spec.ts'
  ]);
  const invalid = runVerification(directory, ['--verbose']);
  expect(invalid.status, invalid.output).toBe(1);
  expect(invalid.output).toContain('--verbose requires --plan');
  expect(readCommands(directory)).toEqual([]);
  expect(existsSync(join(directory, '.typecheck/verify'))).toBe(false);
  expect(existsSync(join(directory, '.typecheck/headless.lock'))).toBe(false);
});

it('rejects invalid chunking and malformed tier manifests before running anything', () => {
  const directory = verificationFixture();
  const invalidMode = runVerification(directory, ['--chunking', 'unknown']);
  expect(invalidMode.status, invalidMode.output).toBe(1);
  expect(invalidMode.output).toContain('Invalid --chunking value: unknown');
  write(directory, 'test/test-tiers.json', '{}');
  const invalidManifest = runVerification(directory, ['--only', 'lint']);
  expect(invalidManifest.status, invalidManifest.output).toBe(1);
  expect(invalidManifest.output).toContain('test/test-tiers.json is invalid');
  expect(readCommands(directory)).toEqual([]);
  expect(existsSync(join(directory, '.typecheck/verify'))).toBe(false);
});

it('prefers report durations, then manifest seconds, then one second in packed mode', () => {
  const directory = verificationFixture();
  const ordinary = 'modules/analysis/test/first/one.spec.ts';
  const slowFile = 'modules/analysis/test/second/two.spec.ts';
  write(
    directory,
    'test/test-tiers.json',
    JSON.stringify({
      schemaVersion: 1,
      slowThresholdSeconds: 8,
      leaveThresholdSeconds: 5,
      slow: [{file: slowFile, project: 'headless', seconds: 10, reason: 'fixture'}]
    })
  );
  const initial = runVerification(directory, ['--only', 'test-headless']);
  expect(initial.status, initial.output).toBe(0);
  const previous = readVerificationReceipt(directory);
  expect(previous.inventories.headless.planSource).toEqual({
    durationsFromReceipt: null,
    filesWithDurations: 0,
    filesWithManifestSeconds: 1,
    slowFiles: [slowFile],
    durations: {[ordinary]: 1, [slowFile]: 10}
  });
  expect(previous.inventories.headless.plan[1].predictedSeconds).toBe(10);
  const result = runVerification(directory, ['--only', 'test-headless']);
  expect(result.status, result.output).toBe(0);
  const {plan, planSource} = readVerificationReceipt(directory).inventories.headless;
  expect(planSource).toEqual({
    durationsFromReceipt: previous.id,
    filesWithDurations: 2,
    filesWithManifestSeconds: 0,
    slowFiles: [slowFile],
    durations: {[ordinary]: 2.5, [slowFile]: 2.5}
  });
  expect(plan.map((chunk: {predictedSeconds: number}) => chunk.predictedSeconds)).toEqual([
    2.5, 2.5
  ]);
  expect(plan[1].files).toEqual([slowFile]);
});

it.each([
  {environment: {}, code: 0},
  {environment: {OMIT_FILE: 'true'}, code: 1},
  {environment: {INTERRUPT_HEADLESS: 'true'}, code: 1}
])('holds the GPU lock during a headless command and releases it on exit ($environment)', ({
  environment,
  code
}) => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-headless'], environment);
  expect(result.status, result.output).toBe(code);
  expect(result.output).toContain('fixture GPU lock=owned');
  const lockPath = join(directory, '.typecheck/headless.lock');
  expect(existsSync(lockPath)).toBe(false);
  const record = readVerificationReceipt(directory);
  expect(record.commands.at(-1).headlessLock).toEqual({
    path: lockPath,
    waitedSeconds: expect.any(Number)
  });
  if ('INTERRUPT_HEADLESS' in environment) {
    expect(record.qualification).toBe('failed');
    expect(record.commands.at(-1).failure).toMatch(
      /^interrupted \(SIGTERM\); to tell a cross-file interaction/
    );
  }
});

it.each([
  {mode: 'interrupt', status: 1, alive: false},
  {mode: 'reparented', status: 0, alive: false},
  {mode: 'reused-start', status: 0, alive: true},
  {mode: 'same-group', status: 0, alive: false}
])('cleans up verified command processes before releasing the lock ($mode)', ({
  mode,
  status,
  alive
}) => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-headless'], {DETACHED_HEADLESS: mode});
  const {grandchild, startTime} = JSON.parse(
    readFileSync(join(directory, '.typecheck/detached-process.json'), 'utf8')
  );
  try {
    expect(result.status, result.output).toBe(status);
    expect(result.output).toContain('fixture GPU lock=owned');
    expect(isProcessAlive(grandchild)).toBe(alive);
    expect(existsSync(join(directory, '.typecheck/headless.lock'))).toBe(false);
    const command = readVerificationReceipt(directory).commands.at(-1);
    expect(command.observedProcesses).toBeGreaterThanOrEqual(2);
    expect(command.sweepFailure).toBeNull();
    expect(command.lockRetained).toBe(false);
    if (mode === 'same-group' || mode === 'reparented') {
      expect(command).toMatchObject({
        outcome: 'passed',
        cleanedProcesses: [{pid: grandchild, startTime}]
      });
    }
    if (mode === 'reused-start') {
      expect(command.cleanedProcesses).toEqual([]);
    }
  } finally {
    if (isProcessAlive(grandchild)) process.kill(grandchild, 'SIGKILL');
  }
});

it.each([
  {supportsRetention: true, skips: false},
  {supportsRetention: true, skips: true},
  {supportsRetention: false, skips: false}
])('retains the GPU lock after ps fails during the sweep ($supportsRetention, $skips)', ({
  supportsRetention,
  skips
}) => {
  const directory = verificationFixture();
  const lockModule = join(directory, 'scripts/test-selection/headless-lock.mjs');
  writeFileSync(
    lockModule,
    readFileSync(lockModule, 'utf8').replace(
      'export async function acquireHeadlessLock(',
      `export async function acquireHeadlessLock(options) {
       const release = await acquireRealHeadlessLock(options);
       const {appendFileSync} = await import('node:fs');
       const record = event => appendFileSync('.typecheck/lock-events.jsonl', JSON.stringify(event) + '\\n');
       const wrapped = () => { record({operation: 'release'}); release(); };
       if (${supportsRetention}) wrapped.retain = reason => {
         record({operation: 'retain', reason});
         release.retain(reason);
       };
       return wrapped;
     }
     async function acquireRealHeadlessLock(`
    )
  );
  const result = runVerification(directory, ['--only', 'test-headless'], {
    FAIL_SWEEP: 'test-headless',
    ...(skips ? {ALL_SKIPPED: 'true'} : {})
  });
  expect(result.status, result.output).toBe(1);
  const record = readVerificationReceipt(directory);
  const command = record.commands.at(-1);
  expect(command).toMatchObject({
    outcome: 'failed',
    sweepFailure: 'ps failed: fixture ps failure after exit',
    lockRetained: supportsRetention,
    cleanedProcesses: []
  });
  const reason = `process sweep failed after ${command.label}: ${command.sweepFailure}; check that no test browser survives, then run node scripts/test-changed.mjs --clear-stale-lock`;
  expect(result.output).toContain(reason);
  const events = join(directory, '.typecheck/lock-events.jsonl');
  if (supportsRetention) {
    expect(JSON.parse(readFileSync(events, 'utf8'))).toEqual({operation: 'retain', reason});
    const owner = join(directory, '.typecheck/headless.lock/owner.json');
    expect(JSON.parse(readFileSync(owner, 'utf8')).retainedReason).toBe(reason);
  } else {
    expect(existsSync(events)).toBe(false);
    expect(command.lockRetainUnsupported).toBe(true);
    expect(result.output).toContain(
      'headless lock retention unsupported; the exit hook may release the lock'
    );
  }
  expect(record.failure).toContain(skips ? 'No passing test executed' : 'process sweep failed');
  if (skips) expect(command.failure).not.toContain('process sweep failed');
});

it('fails a Node chunk when its process sweep cannot be verified', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-node'], {FAIL_SWEEP: 'test-node'});
  expect(result.status, result.output).toBe(1);
  expect(readVerificationReceipt(directory).commands.at(-1)).toMatchObject({
    outcome: 'failed',
    sweepFailure: 'ps failed: fixture ps failure after exit',
    lockRetained: false
  });
  expect(existsSync(join(directory, '.typecheck/headless.lock'))).toBe(false);
});

it.each([
  {mode: 'helper-sampled', retained: false},
  {mode: 'helper-sweep', retained: false},
  {mode: 'unkillable-helper', retained: true}
])('sweeps helpers of remembered reparented workers ($mode)', ({mode, retained}) => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-headless'], {DETACHED_HEADLESS: mode});
  const {grandchild} = JSON.parse(
    readFileSync(join(directory, '.typecheck/detached-process.json'), 'utf8')
  );
  const helper = JSON.parse(readFileSync(join(directory, '.typecheck/worker-helper.json'), 'utf8'));
  try {
    expect(result.status, result.output).toBe(retained ? 1 : 0);
    expect(isProcessAlive(grandchild)).toBe(false);
    expect(isProcessAlive(helper.pid)).toBe(retained);
    const command = readVerificationReceipt(directory).commands.at(-1);
    expect(command.observedProcesses).toBeGreaterThanOrEqual(3);
    expect(command.lockRetained).toBe(retained);
    const lockPath = join(directory, '.typecheck/headless.lock');
    if (retained) {
      expect(command.sweepFailure).toBe(`descendant processes survived: ${helper.pid}`);
      expect(
        JSON.parse(readFileSync(join(lockPath, 'owner.json'), 'utf8')).retainedReason
      ).toContain(command.sweepFailure);
    } else {
      expect(command.sweepFailure).toBeNull();
      expect(command.cleanedProcesses).toContainEqual(helper);
      expect(existsSync(lockPath)).toBe(false);
    }
    if (mode === 'helper-sampled')
      expect(command.peakRSSBytes).toBe((10240 + 100 + 100 + 1024) * 1024);
  } finally {
    for (const processId of [grandchild, helper.pid])
      if (isProcessAlive(processId)) process.kill(processId, 'SIGKILL');
  }
}, 19_000);

it('terminates and sweeps the headless worker when appending to the command log fails', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-headless'], {
    DETACHED_HEADLESS: 'log-failure',
    FAIL_COMMAND_LOG: 'true'
  });
  const {grandchild} = JSON.parse(
    readFileSync(join(directory, '.typecheck/detached-process.json'), 'utf8')
  );
  try {
    expect(result.status, result.output).toBe(1);
    expect(result.output).toContain('fixture trigger command log failure');
    const record = readVerificationReceipt(directory);
    const command = record.commands.at(-1);
    expect(record.failure).toContain(
      `cannot write command log ${command.outputFile}: ENOSPC: fixture command log is full`
    );
    expect(command.sweepFailure).toBeNull();
    expect(command.lockRetained).toBe(false);
    expect(isProcessAlive(grandchild)).toBe(false);
    expect(existsSync(join(directory, '.typecheck/headless.lock'))).toBe(false);
  } finally {
    if (isProcessAlive(grandchild)) process.kill(grandchild, 'SIGKILL');
  }
});

it('rejects a stale GPU lock and leaves its owner record in place', () => {
  const directory = verificationFixture();
  const owner = {pid: 2 ** 31 - 1, command: 'stale fixture', startedAt: new Date().toISOString()};
  expect(isProcessAlive(owner.pid)).toBe(false);
  const ownerFile = '.typecheck/headless.lock/owner.json';
  write(directory, ownerFile, JSON.stringify(owner));
  const result = runVerification(directory, ['--only', 'test-headless']);
  expect(result.status, result.output).toBe(1);
  expect(result.output).toContain('--clear-stale-lock');
  expect(readCommands(directory).map(command => command[0])).toEqual(['vitest']);
  expect(JSON.parse(readFileSync(join(directory, ownerFile), 'utf8'))).toEqual(owner);
  expect(readVerificationReceipt(directory).commands.at(-1).failure).toContain(
    '--clear-stale-lock'
  );
});

it.each([
  ['', 0],
  ['true', 7]
])('fails the run when the GPU lock release throws (failing chunk %s), keeping the chunk error first', (failStep, chunkExit) => {
  const directory = verificationFixture();
  // Stub only release(): acquisition still uses the real module, release throws as an EACCES read would.
  const lockModule = join(directory, 'scripts/test-selection/headless-lock.mjs');
  writeFileSync(
    lockModule,
    readFileSync(lockModule, 'utf8').replace(
      'export async function acquireHeadlessLock(',
      'export async function acquireHeadlessLock(options) { const release = await acquireRealHeadlessLock(options); return () => { release(); throw Object.assign(new Error("EACCES: permission denied, open owner.json"), {code: "EACCES"}); }; }\nasync function acquireRealHeadlessLock('
    )
  );
  const result = runVerification(
    directory,
    ['--only', 'test-headless'],
    failStep ? {FAIL_STEP: 'test-headless'} : {}
  );
  expect(result.status, result.output).toBe(1);
  expect(result.output).toContain('headless GPU lock release failed');
  expect(result.output).toContain('EACCES');
  const receipt = readVerificationReceipt(directory);
  expect(receipt.qualification).toBe('failed');
  expect(receipt.lockReleaseFailures.length).toBeGreaterThan(0);
  const chunkCommand = receipt.commands.find((command: {label: string}) =>
    command.label.startsWith('test-headless packed')
  );
  expect(chunkCommand.outcome).toBe('failed');
  expect(chunkCommand.lockReleaseFailure).toContain('EACCES');
  if (chunkExit) {
    // The chunk's own failure stays the recorded failure and the run's failure.
    expect(chunkCommand.failure).not.toContain('lock release failed');
    expect(receipt.failure).not.toContain('lock release failed');
  } else {
    expect(chunkCommand.failure).toContain('lock release failed');
    expect(receipt.failure).toContain('lock release failed');
  }
});

it.each([
  [{DISCOVERY_WRONG_PROJECT: 'headless'}, 'Invalid Headless discovery report'],
  [{DISCOVERY_WRONG_PROJECT: 'headless (firefox)'}, 'Invalid Headless discovery report'],
  [{DISCOVERY_DUPLICATE: '1'}, 'Headless discovery duplicate file:']
])('rejects wrong browser project names and duplicate discovery rows (%j)', (environment, message) => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-headless'], environment);
  expect(result.status, result.output).toBe(1);
  expect(result.output).toContain(message);
  expect(readCommands(directory).map(command => command[0])).toEqual(['vitest']);
});

it('clears worker overrides and gives only the lenses area two workers', () => {
  const directory = verificationFixture();
  const acousticsFile = 'modules/acoustics/test/package-root.node.spec.ts';
  const lensesFile = 'modules/lenses/test/lens.node.spec.ts';
  write(directory, acousticsFile, '');
  write(directory, lensesFile, '');
  const result = runVerification(directory, ['--only', 'test-node'], {
    VITEST_MAX_WORKERS: '3',
    VITEST_MIN_WORKERS: '3',
    RECORD_WORKER_ENV: 'true'
  });
  expect(result.status, result.output).toBe(0);
  expect(
    JSON.parse(readFileSync(join(directory, '.typecheck/worker-environment.json'), 'utf8'))
  ).toEqual({});
  const chunks = readCommands(directory).filter(command => command[0] === 'test-node');
  expect(
    chunks.map(command => command.find(argument => argument.startsWith('--maxWorkers=')))
  ).toEqual(['--maxWorkers=1', '--maxWorkers=1', '--maxWorkers=2']);
  expect(chunks[0]).toContain(acousticsFile);
  expect(chunks[2]).toContain(lensesFile);
  expect(readVerificationReceipt(directory).options.clearedVitestWorkerOverrides).toEqual([
    'VITEST_MAX_WORKERS',
    'VITEST_MIN_WORKERS'
  ]);
});

it('runs Node chunks without acquiring the GPU lock', () => {
  const directory = verificationFixture();
  const result = runVerification(directory, ['--only', 'test-node']);
  expect(result.status, result.output).toBe(0);
  expect(result.output).toContain('fixture GPU lock=absent');
  expect(existsSync(join(directory, '.typecheck/headless.lock'))).toBe(false);
  expect(readVerificationReceipt(directory).commands.at(-1)).not.toHaveProperty('headlessLock');
});

it.each(['release', 'interrupt'])('waits for a plain mkdir holder and handles %s', async action => {
  const directory = verificationFixture();
  const lockPath = join(directory, '.typecheck/headless.lock');
  write(directory, '.typecheck/headless.lock/owner', 'fixture mkdir holder');
  const child = spawn(
    process.execPath,
    [
      '--require',
      join(directory, 'fixture-disk.cjs'),
      join(directory, 'scripts/verify.mjs'),
      '--only',
      'test-headless'
    ],
    {
      cwd: directory,
      env: {...process.env, ...verificationEnvironment(directory)},
      timeout: 10_000,
      killSignal: 'SIGKILL'
    }
  );
  let output = '';
  let announceWaiting: () => void = () => {};
  const waiting = new Promise<void>(resolveWaiting => {
    announceWaiting = resolveWaiting;
  });
  child.stdout.on('data', (chunk: Buffer) => {
    output += chunk.toString();
    if (output.includes('waiting for headless GPU lock')) announceWaiting();
  });
  child.stderr.on('data', (chunk: Buffer) => {
    output += chunk.toString();
  });
  const closed = new Promise<number | null>((resolveClose, reject) => {
    child.once('error', reject);
    child.once('close', resolveClose);
  });
  try {
    const startedWaiting = await Promise.race([waiting.then(() => true), closed.then(() => false)]);
    expect(startedWaiting, output).toBe(true);
    expect(output).toContain('a plain mkdir holder ("fixture mkdir holder"; no owner.json)');
    expect(readCommands(directory).map(command => command[0])).toEqual(['vitest']);
    if (action === 'interrupt') {
      child.kill('SIGINT');
      expect(await closed, output).toBe(1);
      expect(readVerificationReceipt(directory)).toMatchObject({
        qualification: 'failed',
        failure: 'interrupted (SIGINT)',
        commands: [{label: 'test-headless discovery', outcome: 'passed'}]
      });
      expect(existsSync(lockPath)).toBe(true);
    } else {
      await delay(1000);
      rmSync(lockPath, {recursive: true});
      expect(await closed, output).toBe(0);
      expect(output).toContain('fixture GPU lock=owned');
      expect(
        readVerificationReceipt(directory).commands.at(-1).headlessLock.waitedSeconds
      ).toBeGreaterThanOrEqual(1);
      expect(existsSync(lockPath)).toBe(false);
    }
  } finally {
    if (child.exitCode === null && child.signalCode === null) {
      child.kill('SIGINT');
      await closed;
    }
  }
}, 14_000);

it('selects new benchmark files by suffix and activates their boolean gates without changing size options', () => {
  const directory = fixture('test-benchmarks.mjs');
  write(
    directory,
    'modules/analysis/test/new/new-bench.spec.ts',
    `const run = environment?.['VITE_NEW_BENCHMARK'] === 'true';`
  );
  write(
    directory,
    'modules/analysis/test/new/profile-benchmark.spec.ts',
    `const run = environment?.[\n'VITE_NEW_PROFILE'\n] !== 'true';`
  );
  write(directory, 'modules/analysis/test/new/correctness.spec.ts', '');
  write(
    directory,
    'node_modules/vitest/vitest.mjs',
    `process.stdout.write(JSON.stringify({args: process.argv.slice(2), enabled: process.env.VITE_NEW_BENCHMARK, profile: process.env.VITE_NEW_PROFILE, rows: process.env.VITE_POINTCLOUD_MAX_ROWS}));`
  );
  expect(listTestFiles(directory, 'headless')).toEqual([
    'modules/analysis/test/new/correctness.spec.ts'
  ]);
  expect(listTestFiles(directory, 'benchmarks')).toHaveLength(2);
  const result = run(directory, 'test-benchmarks.mjs', [], {VITE_POINTCLOUD_MAX_ROWS: '12'});
  expect(result.status, result.output).toBe(0);
  expect(result.output).toContain('"enabled":"true"');
  expect(result.output).toContain('"profile":"true"');
  expect(result.output).toContain('"rows":"12"');
});

it('limits the number of simultaneous transforms even when all inputs are ready', async () => {
  let activeCount = 0;
  let peakCount = 0;
  const completed: number[] = [];
  await mapWithConcurrency([1, 2, 3, 4, 5, 6], 2, async (value: number) => {
    activeCount++;
    peakCount = Math.max(activeCount, peakCount);
    await new Promise(resolveDelay => setTimeout(resolveDelay, 5));
    completed.push(value);
    activeCount--;
  });
  expect(peakCount).toBe(2);
  expect(completed.sort()).toEqual([1, 2, 3, 4, 5, 6]);
});

it('preserves warm compiler caches, prunes removed-source outputs, and skips unchanged CommonJS transforms', () => {
  const directory = fixture('build.mjs');
  const moduleNames = ['analysis', 'acoustics', 'lenses'];
  write(
    directory,
    'scripts/build-commonjs.mjs',
    `export async function transformCommonJSModule(source) { return {code: source}; }`
  );
  // Use the production planner/freshness API; only compilation and transformation are fake.
  mkdirSync(join(directory, 'node_modules'), {recursive: true});
  for (const dependency of ['typescript', 'esbuild']) {
    symlinkSync(
      join(ROOT, 'node_modules', dependency),
      join(directory, 'node_modules', dependency),
      'dir'
    );
  }
  write(
    directory,
    'node_modules/.bin/tspc',
    `#!${process.execPath}\nconst fs = require('node:fs'); fs.appendFileSync('compiler-args.jsonl', JSON.stringify(process.argv.slice(2)) + '\\n'); for (const moduleName of ${JSON.stringify(moduleNames)}) { const cache = 'modules/' + moduleName + '/tsconfig.tsbuildinfo'; const cached = fs.existsSync(cache); fs.appendFileSync('cache-state.jsonl', JSON.stringify({moduleName, cached}) + '\\n'); if (cached && fs.readFileSync(cache, 'utf8') !== 'warm') process.exit(9); fs.writeFileSync(cache, 'warm'); const target = 'modules/' + moduleName + '/dist/index.js'; if (!fs.existsSync(target) && process.argv.includes('--force')) fs.writeFileSync(target, 'export const value = 1;'); }`
  );
  chmodSync(join(directory, 'node_modules/.bin/tspc'), 0o755);
  for (const moduleName of moduleNames) {
    write(
      directory,
      `modules/${moduleName}/tsconfig.json`,
      JSON.stringify({
        compilerOptions: {rootDir: 'src', outDir: 'dist', declaration: true, types: []},
        include: ['src/**/*']
      })
    );
    write(directory, `modules/${moduleName}/package.json`, '{"type":"module"}');
    write(directory, `modules/${moduleName}/tsconfig.tsbuildinfo`, 'warm');
    write(directory, `modules/${moduleName}/src/index.ts`, 'export const value = 1;');
    write(directory, `modules/${moduleName}/dist/index.js`, 'export const value = 1;');
    write(directory, `modules/${moduleName}/dist/index.d.ts`, 'export declare const value = 1;');
    write(directory, `modules/${moduleName}/dist/removed.js`, 'old');
    write(directory, `modules/${moduleName}/dist/removed.cjs`, 'old');
    write(directory, `modules/${moduleName}/dist/removed.d.ts`, 'old');
  }
  const cold = run(directory, 'build.mjs');
  expect(cold.status, cold.output).toBe(0);
  expect(cold.output.match(/wrote 1 CommonJS/g)).toHaveLength(moduleNames.length);
  for (const moduleName of moduleNames) {
    for (const extension of ['js', 'd.ts', 'cjs']) {
      expect(existsSync(join(directory, `modules/${moduleName}/dist/index.${extension}`))).toBe(
        true
      );
      expect(existsSync(join(directory, `modules/${moduleName}/dist/removed.${extension}`))).toBe(
        false
      );
    }
  }
  const warm = run(directory, 'build.mjs');
  expect(warm.status, warm.output).toBe(0);
  expect(warm.output.match(/wrote 0 CommonJS/g)).toHaveLength(moduleNames.length);
  const cacheStates = readFileSync(join(directory, 'cache-state.jsonl'), 'utf8')
    .trim()
    .split('\n')
    .map(line => JSON.parse(line));
  expect(cacheStates.slice(0, moduleNames.length).map(state => state.cached)).toEqual(
    moduleNames.map(() => false)
  );
  expect(cacheStates.slice(moduleNames.length).map(state => state.cached)).toEqual(
    moduleNames.map(() => true)
  );
  expect(readFileSync(join(directory, 'compiler-args.jsonl'), 'utf8')).not.toContain('--force');
  rmSync(join(directory, 'modules/analysis/dist/index.js'));
  const repaired = run(directory, 'build.mjs');
  expect(repaired.status, repaired.output).toBe(0);
  expect(existsSync(join(directory, 'modules/analysis/dist/index.js'))).toBe(true);
  expect(readFileSync(join(directory, 'compiler-args.jsonl'), 'utf8')).toContain('--force');
});

it.each([
  'test-node',
  'test-headless'
])('review B5 preserves equals signs in the %s report path', step => {
  const directory = verificationFixture();
  const reportFile = join(directory, 'r19=a', '.typecheck/verify/run=node.json');
  const writes: string[] = [];
  // Run the actual fake-runner text with captured filesystem writes: the old split would
  // otherwise write outside the requested report directory. No probe writes reach disk.
  runInNewContext(readFileSync(join(directory, 'fake-yarn.cjs'), 'utf8'), {
    require(name: string) {
      if (name === 'node:fs')
        return {
          appendFileSync() {},
          writeFileSync(destination: string) {
            writes.push(destination);
          }
        };
      if (name === 'node:path') return {resolve};
      if (name === 'node:v8')
        return {getHeapStatistics: () => ({heap_size_limit: 256 * 1024 ** 2})};
      throw new Error(`unexpected fake-runner import ${name}`);
    },
    process: {
      argv: [
        'node',
        'fake-yarn.cjs',
        step,
        'modules/analysis/test/first/one.spec.ts',
        `--outputFile.json=${reportFile}`
      ],
      env: {},
      stdout: {write() {}}
    }
  });
  expect(writes).toEqual([reportFile]);
});
