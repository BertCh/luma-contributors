// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {
  chmodSync,
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync
} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {afterEach, expect, it} from 'vitest';
import {HEADLESS_LOCK_ENV} from '../../../../scripts/test-selection/headless-lock.mjs';
import * as policy from '../../../../scripts/verification-policy.mjs';
import {CHECKED_TARBALL_BASE64} from '../analysis-core/checked-release-archive-fixture';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const directories: string[] = [];
function write(root: string, file: string, contents: string) {
  mkdirSync(dirname(join(root, file)), {recursive: true});
  writeFileSync(join(root, file), contents);
}
function fixture() {
  const parent = join(ROOT, '.typecheck/r19/scratch/tooling-tests-release-qualification-receipt');
  mkdirSync(parent, {recursive: true});
  const root = mkdtempSync(join(parent, 'fixture-'));
  directories.push(root);
  write(
    root,
    'package.json',
    '{"type":"module","peerDependencies":{"@luma.gl/core":"~10.0.0-alpha.16"}}'
  );
  write(root, 'yarn.lock', 'original lock');
  write(root, 'modules/analysis/src/value.ts', 'export const value = 1;');
  write(root, 'modules/analysis/test/value.node.spec.ts', '// node fixture');
  write(root, 'modules/analysis/test/value.spec.ts', '// browser fixture');
  write(
    root,
    'node_modules/@luma.gl/core/package.json',
    '{"name":"@luma.gl/core","version":"10.0.0-alpha.16","main":"index.js"}'
  );
  write(root, 'node_modules/@luma.gl/core/index.js', '');
  return root;
}
afterEach(() => {
  for (const root of directories.splice(0)) rmSync(root, {recursive: true, force: true});
});
const nodeFile = 'modules/analysis/test/value.node.spec.ts';
const headlessFile = 'modules/analysis/test/value.spec.ts';
function report(root: string, statuses = ['passed']) {
  return {
    success: true,
    numTotalTestSuites: 1,
    numTotalTests: statuses.length,
    numPassedTests: statuses.filter(status => status === 'passed').length,
    numFailedTests: statuses.filter(status => status === 'failed').length,
    numPendingTests: statuses.filter(status => status === 'skipped').length,
    numTodoTests: statuses.filter(status => status === 'todo').length,
    testResults: [
      {
        name: join(root, nodeFile),
        status: 'passed',
        assertionResults: statuses.map(status => ({title: status, status}))
      }
    ]
  };
}

it.each([
  'missing',
  'unexpected',
  'duplicate',
  'failed',
  'empty',
  'unknown',
  'failed assertion'
])('TOOL-111 rejects a %s Node report', mutation => {
  const root = fixture();
  const result = report(root);
  if (mutation === 'missing') result.testResults = [];
  if (mutation === 'unexpected') {
    write(root, 'other.node.spec.ts', '');
    result.testResults.push({...result.testResults[0]!, name: join(root, 'other.node.spec.ts')});
    expect(() => policy.reconcileTestReport(root, [nodeFile], result, 'node')).toThrow(
      'Node inventory mismatch: missing []; unexpected [other.node.spec.ts]'
    );
    return;
  }
  if (mutation === 'duplicate') result.testResults.push(result.testResults[0]!);
  if (mutation === 'failed') result.testResults[0]!.status = 'failed';
  if (mutation === 'empty') result.testResults[0]!.assertionResults = [];
  if (mutation === 'unknown') result.testResults[0]!.assertionResults[0]!.status = 'mystery';
  if (mutation === 'failed assertion')
    result.testResults[0]!.assertionResults[0]!.status = 'failed';
  expect(policy.reconcileTestReport).toBeTypeOf('function');
  expect(() => policy.reconcileTestReport(root, [nodeFile], result, 'node')).toThrow();
});
it('TOOL-111 records explicit Node skips but requires a passing case in every headless file', () => {
  const root = fixture();
  const reconciled = policy.reconcileTestReport(
    root,
    [nodeFile],
    report(root, ['skipped', 'todo']),
    'node'
  );
  expect(reconciled.suites[0].skipped).toHaveLength(2);
  expect(() =>
    policy.reconcileTestReport(root, [nodeFile], report(root, ['skipped', 'todo']), 'headless')
  ).toThrow('No passing test');
});

it('requires explicit success and rejects contradictory pass counts and pending suites', () => {
  const root = fixture();
  const {testResults} = report(root);
  expect(() => policy.reconcileTestReport(root, [nodeFile], {testResults}, 'headless')).toThrow(
    'failed run'
  );
  expect(() =>
    policy.reconcileTestReport(
      root,
      [nodeFile],
      {
        success: true,
        testResults,
        numPassedTests: 0
      },
      'headless'
    )
  ).toThrow('passed count does not match');
  testResults[0].status = 'pending';
  expect(() =>
    policy.reconcileTestReport(
      root,
      [nodeFile],
      {
        success: true,
        testResults
      },
      'headless'
    )
  ).toThrow('pending suite records passed tests');
});

it('requires Vitest totals to match every file and assertion row', () => {
  const root = fixture();
  const valid = report(root, ['passed', 'skipped', 'todo']);
  expect(policy.reconcileTestReport(root, [nodeFile], valid, 'node').suites[0].passed).toBe(1);
  for (const mismatch of [{numTotalTests: 0}, {numPendingTests: 2, numTodoTests: 0}]) {
    expect(() =>
      policy.reconcileTestReport(root, [nodeFile], {...valid, ...mismatch}, 'node')
    ).toThrow(/count.*does not match|counts do not match/);
  }
});
it.each([
  'source',
  'test',
  'lock',
  'installed version'
])('TOOL-105 independently identifies a %s edit', change => {
  const root = fixture();
  const before = policy.captureQualificationIdentity(root);
  const files: Record<string, string> = {
    source: 'modules/analysis/src/value.ts',
    test: nodeFile,
    lock: 'yarn.lock',
    'installed version': 'node_modules/@luma.gl/core/package.json'
  };
  write(
    root,
    files[change]!,
    change === 'installed version'
      ? '{"name":"@luma.gl/core","version":"10.0.0-alpha.17","main":"index.js"}'
      : 'changed bytes'
  );
  const after = policy.captureQualificationIdentity(root);
  expect(after.identitySha256).not.toBe(before.identitySha256);
  if (change === 'lock') expect(after.lockfileSha256).not.toBe(before.lockfileSha256);
  if (change === 'installed version') {
    expect(after.resolvedDependencies['@luma.gl/core']).toBe('10.0.0-alpha.17');
    expect(readFileSync(join(root, 'package.json'), 'utf8')).toContain('~10.0.0-alpha.16');
  }
});
function verificationFixture() {
  const root = fixture();
  for (const file of ['verify.mjs', 'verification-policy.mjs']) {
    write(root, `scripts/${file}`, '');
    copyFileSync(join(ROOT, 'scripts', file), join(root, 'scripts', file));
  }
  const selectionDirectory = 'scripts/test-selection';
  mkdirSync(join(root, selectionDirectory));
  for (const file of readdirSync(join(ROOT, selectionDirectory)).filter(file =>
    file.endsWith('.mjs')
  )) {
    copyFileSync(join(ROOT, selectionDirectory, file), join(root, selectionDirectory, file));
  }
  write(
    root,
    'disk.cjs',
    "require('node:fs').statfsSync = () => ({bsize:1024,bavail:16*1024**2}); require('node:module').syncBuiltinESMExports();"
  );
  write(
    root,
    'node_modules/.bin/ps',
    `#!${process.execPath}
const fs = require('node:fs');
process.stdout.write(process.ppid + ' 1 ' + process.ppid + ' 1024 Fri Nov 20 00:00:00 2026\\n');
const file = '.typecheck/verification-process.json';
if (fs.existsSync(file)) {
 const {pid, parent, startTime} = JSON.parse(fs.readFileSync(file, 'utf8'));
 if (parent === process.ppid) {
   try {
     process.kill(pid, 0);
     process.stdout.write(pid + ' ' + parent + ' ' + pid + ' 100 ' + startTime + '\\n');
   } catch {}
 }
}`
  );
  write(
    root,
    'node_modules/.bin/yarn',
    `#!/bin/sh\nexec "${process.execPath}" "${join(root, 'runner.cjs')}" "$@"\n`
  );
  write(root, 'node_modules/.bin/npm', `#!${process.execPath}\nprocess.stdout.write('10.0.0');`);
  for (const file of ['ps', 'yarn', 'npm']) chmodSync(join(root, 'node_modules/.bin', file), 0o755);
  write(
    root,
    'runner.cjs',
    `
const fs = require('node:fs'); const path = require('node:path'); const arguments_ = process.argv.slice(2);
const step = arguments_[0];
if (step === '--version') { process.stdout.write('4.13.0'); process.exit(0); }
if (fs.existsSync('.typecheck/verify')) {
 const file = '.typecheck/verification-process.json';
 const temporary = file + '.' + process.pid + '.tmp';
 fs.writeFileSync(temporary, JSON.stringify({
   pid: process.pid, parent: process.ppid, startTime: new Date().toUTCString().replace(/ GMT$/, '')
 }));
 fs.renameSync(temporary, file);
}
if (step === 'lint' && process.env.MODE === 'fail') process.exit(7);
if (step === 'lint' && process.env.MODE === 'interrupt') { process.kill(process.ppid, 'SIGTERM'); setInterval(() => {}, 1000); }
if (step === 'build' && process.env.MODE === 'drift') fs.appendFileSync('modules/analysis/src/value.ts', '// drift');
if (step === 'vitest') {
 const kind = arguments_[arguments_.indexOf('--project') + 1];
 const files = require('./scripts/verification-policy.mjs').listTestFiles(process.cwd(), kind, process.env);
 if (process.env.MODE === kind + '-discovery-extra')
   files.push('modules/analysis/test/dist/unlisted' + (kind === 'node' ? '.node' : '') + '.spec.ts');
 const output = arguments_.find(argument => argument.startsWith('--json=')).slice('--json='.length);
 const projectName = kind === 'node' ? 'node' : 'headless (chromium)';
 fs.writeFileSync(output, JSON.stringify(files.map(file => ({file: path.resolve(file), projectName}))));
}
if (step === 'typecheck-tests' && process.env.MODE !== 'summary-missing') {
 const summaryFile = arguments_[arguments_.indexOf('--summary-file') + 1];
 const noSkip = arguments_.includes('--no-skip');
 const failed = process.env.MODE === 'summary-failed';
 const ordinary = 'modules/analysis/test/value.node.spec.ts';
 const example = 'examples/test/example.node.spec.ts';
 const website = 'website/test/website.node.spec.ts';
 const inventory = [{label: 'tests: analysis', configuration: '.typecheck/test-families/analysis.json', files: [ordinary]}];
 fs.writeFileSync('.typecheck/test-family-stages.json', JSON.stringify(inventory));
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
 if (failed) stages[0].status = 'failed';
 const exclusionFile = 'test/spec-exclusions.json';
 const exclusions = fs.existsSync(exclusionFile)
   ? JSON.parse(fs.readFileSync(exclusionFile, 'utf8')).excludedFromTypecheck ?? {} : {};
 const droppedRoots = Object.keys(exclusions).map(path => ({path, reason: 'excluded from typecheck'}));
 fs.writeFileSync(summaryFile, process.env.MODE === 'summary-corrupt' ? '{' : JSON.stringify({
   schemaVersion: 1, mode: 'full', noSkip, skipEnabled: !noSkip,
   exitCode: Number(failed), total: stages.length, skipped: 0,
   passed: stages.length - Number(failed), failed: Number(failed), notRun: 0, stages,
   acceptedRoots: [example, ordinary, website], acceptedSourceRoots: [], droppedRoots
 }));
}
if (step === 'test-node' || step === 'test-headless') {
 const files = arguments_.slice(1).filter(value => /\\.spec\\.(?:ts|js)$/.test(value));
 const suites = files.map(file => ({name:path.resolve(file), status:process.env.MODE === 'failed-report' ? 'failed' : 'passed', assertionResults:[{title:'fixture',status:process.env.MODE === 'failed-report' ? 'failed' : 'passed'}]}));
 const output = arguments_.find(value => value.startsWith('--outputFile.json='));
 if (output && process.env.MODE !== 'stale') {
   const passed = process.env.MODE !== 'failed-report';
   fs.writeFileSync(output.slice('--outputFile.json='.length), JSON.stringify({
     success: passed, numTotalTestSuites: suites.length, numTotalTests: suites.length,
     numPassedTests: passed ? suites.length : 0, numFailedTests: passed ? 0 : suites.length,
     numPendingTests: 0, numTodoTests: 0, testResults: suites
   }));
 }
 if (step === 'test-node' && process.env.MODE === 'failed-report') process.exit(1);
 if (step === 'test-node' && process.env.MODE === 'edit-restore') fs.writeFileSync('modules/analysis/src/value.ts', 'temporary edit');
 if (step === 'test-headless' && process.env.MODE === 'edit-restore') fs.writeFileSync('modules/analysis/src/value.ts', 'export const value = 1;');
 if (step === 'test-node' && process.env.MODE === 'restore-mtime') {
   const source = 'modules/analysis/src/value.ts';
   const original = fs.statSync(source);
   fs.writeFileSync(source, 'export const value = 2;');
   fs.utimesSync(source, original.atime, original.mtime);
 }
 if (step === 'test-node' && process.env.MODE === 'membership') fs.writeFileSync('modules/analysis/test/added.node.spec.ts', '');
}
`
  );
  return root;
}
function run(root: string, mode = '', arguments_: string[] = []) {
  return spawnSync(process.execPath, [join(root, 'scripts/verify.mjs'), ...arguments_], {
    cwd: root,
    encoding: 'utf8',
    timeout: 15000,
    env: {
      ...process.env,
      NODE_OPTIONS: `--require=${join(root, 'disk.cjs')} --max-old-space-size=256`,
      PATH: `${join(root, 'node_modules/.bin')}:${process.env['PATH']}`,
      MODE: mode,
      [HEADLESS_LOCK_ENV]: join(root, '.typecheck/headless.lock')
    }
  });
}
function receipt(root: string) {
  return JSON.parse(readFileSync(join(root, '.typecheck/verify/latest.json'), 'utf8'));
}
it.each([
  '',
  'fail',
  'interrupt',
  'drift',
  'partial'
])('TOOL-105 publishes durable evidence for %s runs', mode => {
  const root = verificationFixture();
  const result = run(root, mode, mode === 'partial' ? ['--only', 'lint'] : []);
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(
    mode === '' || mode === 'partial' ? 0 : 1
  );
  const record = receipt(root);
  expect(record.qualification).toBe(
    mode === '' ? 'full' : mode === 'partial' ? 'partial' : 'failed'
  );
  expect(record.options.maxWorkers).toBe(1);
  expect(record.commands.length).toBeGreaterThan(0);
  expect(Number.isFinite(record.commands[0].peakRSSBytes)).toBe(true);
  if (mode === '') {
    expect(record.inventories.node.selected).toEqual([nodeFile]);
    expect(record.inventories.headless.selected).toEqual(['modules/analysis/test/value.spec.ts']);
    expect(record.executedSteps).toEqual(policy.VERIFICATION_STEPS);
    const contractCommand = record.commands.find(
      (command: {label: string}) => command.label === 'check-contributor-contract'
    );
    expect(contractCommand.arguments).toEqual(['check-contributor-contract', '--no-cache']);
    expect(policy.isFullQualificationReceipt(record, record.startedIdentity)).toBe(true);
    for (const arguments_ of [
      ['check-contributor-contract'],
      [...contractCommand.arguments, '--all']
    ]) {
      const invalid = structuredClone(record);
      invalid.commands.find(
        (command: {label: string}) => command.label === 'check-contributor-contract'
      ).arguments = arguments_;
      expect(policy.isFullQualificationReceipt(invalid, record.startedIdentity)).toBe(false);
    }
    const association = policy.associateReleaseQualification(record, record.startedIdentity, {
      sha256: 'abc',
      byteLength: 13
    });
    expect(association).toMatchObject({kind: 'full', tarballSha256: 'abc', tarballByteLength: 13});
    for (const qualification of ['running', 'partial', 'failed']) {
      const unfinished = {...record, qualification};
      expect(
        policy.associateReleaseQualification(unfinished, record.startedIdentity, {
          sha256: 'abc',
          byteLength: 13
        })
      ).toEqual({kind: 'build-package'});
    }
    for (const mutation of [
      'missing command',
      'empty headless',
      'duplicate suite',
      'nonfinite count',
      'missing finish'
    ]) {
      const incomplete = structuredClone(record);
      if (mutation === 'missing command') incomplete.commands.splice(1, 1);
      if (mutation === 'empty headless') incomplete.inventories.headless.suites[0].passed = 0;
      if (mutation === 'duplicate suite')
        incomplete.inventories.node.suites.push(incomplete.inventories.node.suites[0]);
      if (mutation === 'nonfinite count') incomplete.inventories.node.suites[0].passed = Number.NaN;
      if (mutation === 'missing finish') incomplete.finishedAt = null;
      expect(policy.isFullQualificationReceipt(incomplete, record.startedIdentity), mutation).toBe(
        false
      );
    }
    const previous = structuredClone(record);
    previous.commands[0].outcome = 'failed';
    expect(policy.isFullQualificationReceipt(previous, record.startedIdentity)).toBe(false);
    write(root, 'modules/analysis/src/value.ts', 'different stage');
    const differentStage = policy.captureQualificationIdentity(root);
    expect(policy.isFullQualificationReceipt(record, differentStage)).toBe(false);
    expect(
      policy.associateReleaseQualification(record, differentStage, {sha256: 'def', byteLength: 14})
    ).toEqual({kind: 'build-package'});
  }
});
it.each([
  'membership',
  'stale'
])('TOOL-111 rejects %s Node evidence despite process success', mode => {
  const root = verificationFixture();
  write(root, '.typecheck/verify/node.json', JSON.stringify(report(root)));
  const result = run(root, mode, ['--only', 'test-node']);
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(1);
  if (mode === 'membership')
    expect(`${result.stdout}${result.stderr}`).toContain(
      'Node files changed during verification; rerun test-node'
    );
});

function releaseFixture() {
  const root = verificationFixture();
  copyFileSync(join(ROOT, 'scripts/build-release.mjs'), join(root, 'scripts/build-release.mjs'));
  copyFileSync(
    join(ROOT, 'scripts/packed-file-inventory.mjs'),
    join(root, 'scripts/packed-file-inventory.mjs')
  );
  for (const file of ['tsconfig.json', 'tsconfig.build.json']) write(root, file, '{}');
  for (const name of ['analysis', 'acoustics', 'lenses']) {
    write(
      root,
      `modules/${name}/package.json`,
      JSON.stringify({name: `@luma-contributors/${name}`})
    );
    write(root, `modules/${name}/src/index.ts`, 'export const value = 1;');
  }
  write(
    root,
    'scripts/build.mjs',
    `
import {mkdirSync, writeFileSync} from 'node:fs'; import {join} from 'node:path';
export async function buildPackages(root) {
 for (const name of ['analysis', 'acoustics', 'lenses']) {
  const output = join(root, 'modules', name, 'dist'); mkdirSync(output, {recursive:true});
  writeFileSync(join(output, 'index.js'), 'export const value = 1;');
 }
}`
  );
  write(
    root,
    'scripts/build-record.mjs',
    `import {writeFileSync,renameSync} from 'node:fs'; export function writeFileAtomic(file, text) {writeFileSync(file+'.tmp',text);renameSync(file+'.tmp',file);}`
  );
  write(root, 'scripts/typescript-project-inputs.mjs', '');
  write(root, 'scripts/verify-package-exports.mjs', '');
  write(
    root,
    'scripts/check-packed-consumer.mjs',
    `
import {createHash} from 'node:crypto';
import {writeFileSync} from 'node:fs';
import {join} from 'node:path';
const file = join(process.env.TMPDIR, 'checked.tgz');
const archive = Buffer.from(${JSON.stringify(CHECKED_TARBALL_BASE64)}, 'base64');
writeFileSync(file, archive);
console.log('checked tarball: ' + file);
if (process.env.MODE !== 'path-only') {
  const sha256 = createHash('sha256').update(archive).digest('hex');
  console.log('checked tarball identity: ' + JSON.stringify({path: file, sha256, byteLength: archive.byteLength}));
}
if (process.env.MODE === 'tamper-handoff') writeFileSync(file, 'replacement bytes');
`
  );
  return root;
}
function runRelease(root: string, mode = '') {
  return spawnSync(process.execPath, [join(root, 'scripts/build-release.mjs')], {
    cwd: root,
    encoding: 'utf8',
    timeout: 15000,
    env: {
      ...process.env,
      NODE_OPTIONS: '--max-old-space-size=256',
      MODE: mode,
      PATH: `${join(root, 'node_modules/.bin')}:${process.env['PATH']}`
    }
  });
}
it('TOOL-105 retains matching full receipt and archive identity, and leaves a different stage unqualified', () => {
  const root = releaseFixture();
  const verification = run(root);
  expect(verification.status, `${verification.stdout}${verification.stderr}`).toBe(0);
  const qualified = runRelease(root);
  expect(qualified.status, `${qualified.stdout}${qualified.stderr}`).toBe(0);
  const stage = JSON.parse(
    readFileSync(join(root, '.typecheck/release-build-latest.json'), 'utf8')
  );
  expect(stage.qualification.kind).toBe('full');
  // SHA-256 and byte length of the fixed gzip/ustar fixture.
  expect(stage.tarballSha256).toBe(
    'bba5a593cacca1cb5c321154c4d29c33c91f6f8cd1e1d14b04af301adc296874'
  );
  expect(stage.tarballByteLength).toBe(129);
  expect(stage.qualification.tarballSha256).toBe(stage.tarballSha256);
  expect(stage.qualification.tarballByteLength).toBe(stage.tarballByteLength);
  const retained = JSON.parse(readFileSync(stage.qualification.receipt.path, 'utf8'));
  expect(retained.id).toBe(receipt(root).id);
  write(root, 'modules/analysis/src/index.ts', 'export const value = 2;');
  const independent = runRelease(root);
  expect(independent.status, `${independent.stdout}${independent.stderr}`).toBe(0);
  const different = JSON.parse(
    readFileSync(join(root, '.typecheck/release-build-latest.json'), 'utf8')
  );
  expect(different.directory).not.toBe(stage.directory);
  expect(different.qualification).toEqual({kind: 'build-package'});
});

it('TOOL-111 preserves deliberate runtime exclusion opt-ins for Node membership', () => {
  const root = fixture();
  write(
    root,
    'test/spec-exclusions.json',
    JSON.stringify({excludedFromRuns: {[nodeFile]: 'optional integration'}})
  );
  expect(policy.listTestFiles(root, 'node', {})).toEqual([]);
  expect(
    policy.listTestFiles(root, 'node', {LUMA_CONTRIBUTORS_RUN_EXCLUDED_SPECS: 'true'})
  ).toEqual([nodeFile]);
});

it('TOOL-105 records a revision independently of same-name working-tree input bytes', () => {
  const root = fixture();
  const revision = '1111111111111111111111111111111111111111';
  write(
    root,
    'node_modules/.bin/git',
    `#!${process.execPath}\nconst args=process.argv.slice(2); process.stdout.write(args.includes('--show-toplevel') ? ${JSON.stringify(root)}+'\\n' : args.includes('HEAD') ? '${revision}\\n' : ${JSON.stringify(['package.json', 'yarn.lock', 'modules/analysis/src/value.ts', nodeFile].join('\0'))});`
  );
  chmodSync(join(root, 'node_modules/.bin/git'), 0o755);
  const originalPath = process.env['PATH'];
  process.env['PATH'] = `${join(root, 'node_modules/.bin')}:${originalPath}`;
  try {
    const before = policy.captureQualificationIdentity(root);
    expect(before.revision).toBe(revision);
    write(root, 'modules/analysis/src/value.ts', 'export const value = 7;');
    const after = policy.captureQualificationIdentity(root);
    expect(after.revision).toBe(revision);
    expect(after.contentSha256).not.toBe(before.contentSha256);
  } finally {
    process.env['PATH'] = originalPath;
  }
});

it('B1 rejects pending assertions that the installed reporter uses for unexecuted tests', () => {
  const root = fixture();
  expect(() =>
    policy.reconcileTestReport(root, [nodeFile], report(root, ['pending']), 'node')
  ).toThrow('nonpassing assertion');
});
function installGitStandIn(root: string, files: string[]) {
  write(
    root,
    'node_modules/.bin/git',
    `#!${process.execPath}\nconst argumentsList=process.argv.slice(2); process.stdout.write(argumentsList.includes('--show-toplevel') ? ${JSON.stringify(root)}+'\\n' : argumentsList.includes('HEAD') ? '1111111111111111111111111111111111111111\\n' : ${JSON.stringify(files.join('\0'))});`
  );
  chmodSync(join(root, 'node_modules/.bin/git'), 0o755);
}
function withFixturePath<T>(root: string, callback: () => T): T {
  const originalPath = process.env['PATH'];
  process.env['PATH'] = `${join(root, 'node_modules/.bin')}:${originalPath}`;
  try {
    return callback();
  } finally {
    process.env['PATH'] = originalPath;
  }
}
it.each([
  'cached Arrow',
  'excluded source',
  'excluded spec'
])('B2 identities include %s bytes omitted by Git', input => {
  const root = fixture();
  installGitStandIn(root, ['package.json', 'yarn.lock']);
  const files: Record<string, string> = {
    'cached Arrow': 'examples/deck/react-spatial-analysis/fixtures/sample.arrow',
    'excluded source': 'modules/analysis/src/value.ts',
    'excluded spec': nodeFile
  };
  write(root, files[input]!, 'before');
  withFixturePath(root, () => {
    const before = policy.captureQualificationIdentity(root);
    write(root, files[input]!, 'after');
    expect(policy.captureQualificationIdentity(root).identitySha256).not.toBe(
      before.identitySha256
    );
  });
});
it('B3 refuses an edit later restored by the next test project', () => {
  const root = verificationFixture();
  const result = run(root, 'edit-restore');
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(1);
  expect(`${result.stdout}${result.stderr}`).toContain('inputs changed');
  expect(receipt(root).qualification).toBe('failed');
});
it('detects a same-length source edit during a Node chunk even when its mtime is restored', () => {
  const root = verificationFixture();
  const source = join(root, 'modules/analysis/src/value.ts');
  const originalTime = new Date('2026-11-01T00:00:00Z');
  utimesSync(source, originalTime, originalTime);
  const original = statSync(source, {bigint: true});
  const result = run(root, 'restore-mtime');
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(1);
  expect(`${result.stdout}${result.stderr}`).toContain('inputs changed');
  expect(statSync(source, {bigint: true})).toMatchObject({
    size: original.size,
    mtimeNs: original.mtimeNs
  });
  const record = receipt(root);
  expect(record.qualification).toBe('failed');
  expect(record.inputChanges).toEqual([
    expect.objectContaining({checkpoint: 'after test-node analysis-terrain-utils'})
  ]);
  expect(record.finishedIdentity.identitySha256).not.toBe(record.startedIdentity.identitySha256);
});
it.each([
  '@vis.gl/dev-tools',
  'adapter playwright',
  'npm'
])('B4 identities include the actually invoked %s version', tool => {
  const root = fixture();
  const packagePath =
    tool === 'adapter playwright'
      ? 'node_modules/@vitest/browser-playwright/node_modules/playwright'
      : 'node_modules/@vis.gl/dev-tools';
  write(
    root,
    'node_modules/@vitest/browser-playwright/package.json',
    '{"name":"@vitest/browser-playwright","version":"5.0.2","main":"index.js"}'
  );
  write(root, 'node_modules/@vitest/browser-playwright/index.js', '');
  write(root, `${packagePath}/index.js`, '');
  const packageName = tool === 'adapter playwright' ? 'playwright' : '@vis.gl/dev-tools';
  write(
    root,
    `${packagePath}/package.json`,
    JSON.stringify({name: packageName, version: '1.0.0', main: 'index.js'})
  );
  write(root, '.typecheck/npm-version', '10.0.0');
  write(
    root,
    'node_modules/.bin/npm',
    `#!${process.execPath}\nprocess.stdout.write(require('node:fs').readFileSync(${JSON.stringify(join(root, '.typecheck/npm-version'))},'utf8'));`
  );
  chmodSync(join(root, 'node_modules/.bin/npm'), 0o755);
  withFixturePath(root, () => {
    const before = policy.captureQualificationIdentity(root);
    if (tool === 'npm') write(root, '.typecheck/npm-version', '10.0.1');
    else
      write(
        root,
        `${packagePath}/package.json`,
        JSON.stringify({name: packageName, version: '1.0.1', main: 'index.js'})
      );
    const after = policy.captureQualificationIdentity(root);
    expect(after.lockfileSha256).toBe(before.lockfileSha256);
    expect(after.identitySha256).not.toBe(before.identitySha256);
  });
});
it('B5 refuses full qualification when staged packages resolve a different local peer', () => {
  const root = releaseFixture();
  write(
    root,
    'modules/analysis/node_modules/@luma.gl/core/package.json',
    '{"name":"@luma.gl/core","version":"10.0.0-alpha.17","main":"index.js"}'
  );
  write(root, 'modules/analysis/node_modules/@luma.gl/core/index.js', '');
  expect(run(root).status).toBe(0);
  const result = runRelease(root);
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0);
  const stage = JSON.parse(
    readFileSync(join(root, '.typecheck/release-build-latest.json'), 'utf8')
  );
  expect(stage.qualification.kind).toBe('build-package');
  expect(stage.stagedResolvedWorkspaceDependencies.analysis['@luma.gl/core']).toBe(
    '10.0.0-alpha.16'
  );
});
it('B6 requires every headless chunk and safely rejects malformed nested receipt evidence', () => {
  const root = verificationFixture();
  write(root, 'modules/analysis/test/second/second.spec.ts', '');
  expect(run(root).status).toBe(0);
  const valid = receipt(root);
  for (const mutation of [
    'missing chunk',
    'null suite',
    'null command',
    'missing id',
    'wrong files'
  ]) {
    const broken = structuredClone(valid);
    if (mutation === 'missing chunk') broken.commands.pop();
    if (mutation === 'null suite') broken.inventories.node.suites[0] = null;
    if (mutation === 'null command') broken.commands[0] = null;
    if (mutation === 'missing id') delete broken.id;
    if (mutation === 'wrong files') broken.commands.at(-1).arguments[1] = 'unselected.spec.ts';
    expect(
      policy.associateReleaseQualification(broken, valid.startedIdentity, {
        sha256: 'abc',
        byteLength: 13
      }),
      mutation
    ).toEqual({kind: 'build-package'});
  }
});

it('qualifies analysis and React Node areas and packed headless chunks from recorded membership', () => {
  const root = verificationFixture();
  const networkFile = 'modules/analysis/test/gpu-network/example.node.spec.js';
  const reactFile = 'modules/react/test/example.node.spec.ts';
  const reactExample = 'examples/deck/react-spatial-analysis/src/example.node.spec.ts';
  for (const file of [networkFile, reactFile, reactExample]) write(root, file, '');
  const smallFiles = ['first', 'second', 'third'].map(
    directory => `modules/analysis/test/${directory}/example.spec.ts`
  );
  for (const file of smallFiles) write(root, file, '');
  const [slowFile, ...ordinaryFiles] = smallFiles;
  const unselectedSlowFile = 'modules/analysis/test/dist/slow.spec.ts';
  ordinaryFiles.push(headlessFile);
  write(
    root,
    'test/test-tiers.json',
    JSON.stringify({
      schemaVersion: 1,
      slowThresholdSeconds: 8,
      leaveThresholdSeconds: 5,
      slow: [slowFile, unselectedSlowFile].map(file => ({
        file,
        project: 'headless',
        seconds: 10,
        reason: 'fixture'
      }))
    })
  );
  const result = run(root);
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0);
  expect(result.stdout).toContain('matched 4 files in 2 packed chunks');
  expect(result.stdout).toMatch(/typecheck-tests: PASS .*; checked all 3 stages \(--no-skip\);/);
  const valid = receipt(root);
  expect(valid.qualification).toBe('full');
  expect(valid.options).toMatchObject({
    headlessChunking: 'packed',
    typecheckNoSkip: true,
    nodeAreas: policy.NODE_TEST_AREAS,
    identityCheckpoints: 'stat-memo',
    identityStartFinish: 'exact'
  });
  const nodePlan = [
    {name: 'analysis-network-raster', files: [networkFile], maxWorkers: 1},
    {name: 'analysis-terrain-utils', files: [nodeFile], maxWorkers: 1},
    {name: 'react', files: [reactExample, reactFile], maxWorkers: 1}
  ];
  expect(valid.inventories.node.plan).toEqual(nodePlan);
  // The chart-field gate extends the standalone steps before test discovery.
  const standaloneSteps = policy.VERIFICATION_STEPS.slice(0, -2);
  const nodeDiscoveryIndex = standaloneSteps.length;
  const headlessDiscoveryIndex = nodeDiscoveryIndex + 1 + nodePlan.length;
  const typecheckIndex = standaloneSteps.indexOf('typecheck-tests');
  expect(
    valid.commands.slice(0, nodeDiscoveryIndex).map(({label}: {label: string}) => label)
  ).toEqual(standaloneSteps);
  for (const [index, {name, files}] of nodePlan.entries()) {
    expect(valid.commands[nodeDiscoveryIndex + 1 + index]).toMatchObject({
      label: `test-node ${name}`,
      selectedFiles: files,
      arguments: [
        'test-node',
        ...files,
        '--maxWorkers=1',
        '--reporter=default',
        '--reporter=json',
        `--outputFile.json=${join(root, '.typecheck/verify', `${valid.id}-node-${index + 1}.json`)}`
      ]
    });
  }
  expect(valid.inventories.headless.plan).toMatchObject([
    {files: ordinaryFiles, directories: ordinaryFiles.map(file => dirname(file)).sort()},
    {label: `slow 1: ${slowFile}`, files: [slowFile], directories: [dirname(slowFile)]}
  ]);
  expect(valid.inventories.headless.selected).toEqual([...ordinaryFiles, slowFile]);
  expect(valid.typecheckTests).toMatchObject({
    noSkip: true,
    total: 3,
    skipped: 0,
    passed: 3,
    skippedStages: []
  });
  for (const [kind, index, count] of [
    ['node', nodeDiscoveryIndex, 4],
    ['headless', headlessDiscoveryIndex, 4]
  ] as const) {
    const file = join(root, '.typecheck/verify', `${valid.id}-${kind}-discovery.json`);
    expect(valid.commands[index]).toMatchObject({
      label: `test-${kind} discovery`,
      arguments: ['vitest', 'list', '--project', kind, '--filesOnly', `--json=${file}`]
    });
    expect(valid.inventories[kind].discovery).toEqual({
      file,
      count,
      sha256: createHash('sha256').update(readFileSync(file)).digest('hex')
    });
  }
  expect(policy.isFullQualificationReceipt(valid, valid.startedIdentity)).toBe(true);
  for (const mutation of [
    'dropped plan chunk',
    'file moved between chunks',
    'reordered plan',
    'wrong directories',
    'multi-file slow chunk',
    'missing discovery evidence',
    'wrong discovery count',
    'extra discovery argument',
    'contradictory report summary',
    'wrong report byte length',
    'passed command with a failure',
    'contradictory device evidence',
    'contradictory backend evidence',
    'relabeled Node command',
    'changed Node workers',
    'extra Node workers',
    'Node test name filter',
    'missing headless JSON reporter',
    'wrong Node plan',
    'wrong Node policy',
    'wrong slow-file policy',
    'unbound slow-file policy',
    'duplicate slow-file policy',
    'arbitrary packed label',
    'wrong packed duration',
    'missing typecheck summary',
    'inconsistent typecheck counts',
    'forged typecheck counts',
    'extra typecheck argument',
    'missing no-skip argument',
    'low disk floor',
    'high RSS ceiling',
    'wrong RSS sampling interval',
    'invalid heap',
    'high sampled RSS',
    'missing GPU lock',
    'invalid GPU lock wait',
    'tier kind',
    'focused tier',
    'null tier',
    'undefined tier'
  ]) {
    const broken = structuredClone(valid);
    const plan = broken.inventories.headless.plan;
    const headlessCommand = broken.commands[headlessDiscoveryIndex + 1];
    const nodeCommand = broken.commands[nodeDiscoveryIndex + 1];
    if (mutation === 'dropped plan chunk') plan.pop();
    if (mutation === 'file moved between chunks') plan[1].files.unshift(plan[0].files.pop());
    if (mutation === 'reordered plan') plan.reverse();
    if (mutation === 'wrong directories') plan[0].directories.reverse();
    if (mutation === 'multi-file slow chunk') {
      plan[0].label = 'slow 0: ordinary files';
      headlessCommand.label = `test-headless ${plan[0].label}`;
    }
    if (mutation === 'missing discovery evidence') delete broken.inventories.node.discovery;
    if (mutation === 'wrong discovery count') broken.inventories.headless.discovery.count--;
    if (mutation === 'extra discovery argument')
      broken.commands[nodeDiscoveryIndex].arguments.push('--testNamePattern=one');
    if (mutation === 'contradictory report summary')
      broken.inventories.headless.reports[0].summary.success = false;
    if (mutation === 'wrong report byte length') broken.inventories.node.reports[0].byteLength++;
    if (mutation === 'passed command with a failure')
      headlessCommand.failure = 'RSS ceiling exceeded';
    if (mutation === 'contradictory device evidence')
      broken.inventories.headless.reports[0].deviceEvidence = {adapter: 'invented'};
    if (mutation === 'contradictory backend evidence')
      broken.inventories.headless.reports[0].backendEvidence = 'invented';
    if (mutation === 'relabeled Node command') nodeCommand.label = 'test-node';
    if (mutation === 'changed Node workers') nodeCommand.arguments[2] = '--maxWorkers=2';
    if (mutation === 'extra Node workers') nodeCommand.arguments.push('--maxWorkers=2');
    if (mutation === 'Node test name filter') nodeCommand.arguments.push('--testNamePattern=one');
    if (mutation === 'missing headless JSON reporter')
      headlessCommand.arguments = headlessCommand.arguments.filter(
        (argument: string) => argument !== '--reporter=json'
      );
    if (mutation === 'wrong Node plan') broken.inventories.node.plan = [];
    if (mutation === 'wrong Node policy') broken.options.nodeAreas = [];
    if (mutation === 'wrong slow-file policy')
      broken.inventories.headless.planSource.slowFiles = [ordinaryFiles[0]];
    if (mutation === 'unbound slow-file policy')
      broken.inventories.headless.planSource.slowFiles = [slowFile];
    if (mutation === 'duplicate slow-file policy')
      broken.inventories.headless.planSource.slowFiles.push(slowFile);
    if (mutation === 'arbitrary packed label') {
      plan[0].label = 'arbitrary';
      headlessCommand.label = 'test-headless arbitrary';
    }
    if (mutation === 'wrong packed duration') plan[0].predictedSeconds = 200;
    if (mutation === 'missing typecheck summary') delete broken.typecheckTests;
    if (mutation === 'inconsistent typecheck counts') broken.typecheckTests.passed++;
    if (mutation === 'forged typecheck counts') {
      broken.typecheckTests.total = 2;
      broken.typecheckTests.passed = 2;
    }
    if (mutation === 'extra typecheck argument')
      broken.commands[typecheckIndex].arguments.push('--no-skip');
    if (mutation === 'missing no-skip argument') broken.commands[typecheckIndex].arguments.pop();
    if (mutation === 'low disk floor') broken.options.minimumFreeDiskGiB = 0;
    if (mutation === 'high RSS ceiling') broken.options.maximumRSSGiB = 99;
    if (mutation === 'wrong RSS sampling interval') broken.options.rssSamplingMilliseconds = 2000;
    if (mutation === 'invalid heap') broken.options.nodeOptions = '--max-old-space-size=64000';
    if (mutation === 'high sampled RSS') headlessCommand.peakRSSBytes = 13 * 1024 ** 3;
    if (mutation === 'missing GPU lock') delete headlessCommand.headlessLock;
    if (mutation === 'invalid GPU lock wait') headlessCommand.headlessLock.waitedSeconds = -1;
    if (mutation === 'tier kind') broken.kind = policy.PARTIAL_TIER_RECEIPT_KIND;
    if (mutation === 'focused tier') broken.tier = 'focused';
    if (mutation === 'null tier') broken.tier = null;
    if (mutation === 'undefined tier') broken.tier = undefined;
    expect(policy.isFullQualificationReceipt(broken, valid.startedIdentity), mutation).toBe(false);
  }

  for (const kind of ['node', 'headless']) {
    const incomplete = structuredClone(valid);
    const inventory = incomplete.inventories[kind];
    const dropped = inventory.plan.pop();
    const files = new Set(dropped.files);
    inventory.selected = inventory.selected.filter((file: string) => !files.has(file));
    inventory.suites = inventory.suites.filter((suite: {file: string}) => !files.has(suite.file));
    const removedReport = inventory.reports.pop().file;
    incomplete.commands = incomplete.commands.filter(
      (command: {reportFile?: string}) => command.reportFile !== removedReport
    );
    if (kind === 'headless') {
      for (const file of files) delete inventory.planSource.durations[String(file)];
    }
    const discovery = inventory.discovery;
    const original = readFileSync(discovery.file);
    const remaining = Buffer.from(
      JSON.stringify(
        inventory.selected.map((file: string) => ({
          file: join(root, file),
          projectName: kind === 'node' ? 'node' : 'headless (chromium)'
        }))
      )
    );
    try {
      writeFileSync(discovery.file, remaining);
      discovery.count = inventory.selected.length;
      discovery.sha256 = createHash('sha256').update(remaining).digest('hex');
      expect(
        policy.isFullQualificationReceipt(incomplete, valid.startedIdentity),
        `removed complete ${kind} chunk`
      ).toBe(false);
    } finally {
      writeFileSync(discovery.file, original);
    }
  }
});

it('requires original discovery, test reports, and typecheck bytes and reconciles matching-digest reports', () => {
  const root = verificationFixture();
  write(
    root,
    'test/spec-exclusions.json',
    JSON.stringify({
      excludedFromTypecheck: {
        'modules/analysis/test/excluded-first.spec.ts': 'fixture',
        'modules/analysis/test/excluded-second.spec.ts': 'fixture'
      }
    })
  );
  const result = run(root);
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0);
  const valid = receipt(root);
  const identity = valid.startedIdentity;
  expect(policy.isFullQualificationReceipt(valid, identity)).toBe(true);
  const wrongIdentityFields = structuredClone(valid);
  wrongIdentityFields.startedIdentity.revision = 'contradictory revision';
  wrongIdentityFields.finishedIdentity.slowHeadlessFilesSha256 = 'contradictory slow-file hash';
  expect(policy.isFullQualificationReceipt(wrongIdentityFields, identity)).toBe(false);
  const forgedIdentity = {...identity, identitySha256: '0'.repeat(64)};
  const forgedReceipt = structuredClone(valid);
  forgedReceipt.startedIdentity = forgedIdentity;
  forgedReceipt.finishedIdentity = forgedIdentity;
  for (const command of forgedReceipt.commands) {
    command.inputIdentityBefore = forgedIdentity.identitySha256;
    command.inputIdentityAfter = forgedIdentity.identitySha256;
  }
  expect(policy.isFullQualificationReceipt(forgedReceipt, forgedIdentity)).toBe(false);
  for (const file of [
    valid.inventories.node.discovery.file,
    valid.inventories.headless.reports[0].file,
    valid.typecheckTests.summaryFile
  ]) {
    const original = readFileSync(file);
    try {
      rmSync(file);
      expect(policy.isFullQualificationReceipt(valid, identity)).toBe(false);
      writeFileSync(file, Buffer.concat([original, Buffer.from('\n')]));
      expect(policy.isFullQualificationReceipt(valid, identity)).toBe(false);
    } finally {
      writeFileSync(file, original);
    }
  }

  const wrongReport = structuredClone(valid);
  const evidence = wrongReport.inventories.headless.reports[0];
  const originalReport = readFileSync(evidence.file);
  const reportBytes = JSON.parse(originalReport.toString('utf8'));
  for (const mutation of [{testResults: []}, {numTotalTests: 0}]) {
    const mutated = {...reportBytes, ...mutation};
    const changed = Buffer.from(JSON.stringify(mutated));
    try {
      writeFileSync(evidence.file, changed);
      Object.assign(evidence, {
        sha256: createHash('sha256').update(changed).digest('hex'),
        byteLength: changed.byteLength,
        summary: policy.getTestReportSummary(mutated)
      });
      expect(
        policy.isFullQualificationReceipt(wrongReport, identity),
        JSON.stringify(mutation)
      ).toBe(false);
    } finally {
      writeFileSync(evidence.file, originalReport);
    }
  }

  const skippedNode = structuredClone(valid);
  const nodeEvidence = skippedNode.inventories.node.reports[0];
  const originalNodeReport = readFileSync(nodeEvidence.file);
  const skippedReport = JSON.parse(originalNodeReport.toString('utf8'));
  skippedReport.testResults[0].assertionResults = [
    {title: 'explicit skip', status: 'skipped'},
    {title: 'explicit todo', status: 'todo'}
  ];
  Object.assign(skippedReport, {
    numPassedTests: 0,
    numTotalTests: 2,
    numPendingTests: 1,
    numTodoTests: 1
  });
  const skippedBytes = Buffer.from(JSON.stringify(skippedReport));
  try {
    writeFileSync(nodeEvidence.file, skippedBytes);
    Object.assign(nodeEvidence, {
      sha256: createHash('sha256').update(skippedBytes).digest('hex'),
      byteLength: skippedBytes.byteLength,
      summary: policy.getTestReportSummary(skippedReport)
    });
    expect(policy.isFullQualificationReceipt(skippedNode, identity)).toBe(false);
    // The default reconciler is also used by tier runs and still permits explicit Node skips.
    skippedNode.inventories.node.suites = policy.reconcileTestReport(
      root,
      [nodeFile],
      skippedReport,
      'node'
    ).suites;
    expect(skippedNode.inventories.node.suites[0].passed).toBe(0);
    expect(policy.isFullQualificationReceipt(skippedNode, identity)).toBe(false);
  } finally {
    writeFileSync(nodeEvidence.file, originalNodeReport);
  }

  for (const mutation of [
    'duplicate',
    'scoped',
    'truncated',
    'zero roots',
    'missing accounting',
    'unlisted drop',
    'missing root',
    'missing one dropped root',
    'missing all dropped roots'
  ]) {
    const broken = structuredClone(valid);
    const {typecheckTests} = broken;
    const originalSummary = readFileSync(typecheckTests.summaryFile);
    const summary = JSON.parse(originalSummary.toString('utf8'));
    if (mutation === 'duplicate') summary.stages.push(summary.stages[0]);
    if (mutation === 'scoped') summary.mode = 'scoped';
    if (mutation === 'truncated') summary.stages.pop();
    if (mutation === 'zero roots') summary.acceptedRoots = [];
    if (mutation === 'missing accounting') {
      delete summary.acceptedRoots;
      delete summary.acceptedSourceRoots;
      delete summary.droppedRoots;
    }
    if (mutation === 'unlisted drop')
      summary.droppedRoots = [
        {path: 'modules/not-excluded.spec.ts', reason: 'excluded from typecheck'}
      ];
    if (mutation === 'missing root') summary.acceptedRoots.pop();
    if (mutation === 'missing one dropped root') summary.droppedRoots.pop();
    if (mutation === 'missing all dropped roots') summary.droppedRoots = [];
    summary.total = summary.passed = summary.stages.length;
    const changedSummary = Buffer.from(JSON.stringify(summary));
    try {
      writeFileSync(typecheckTests.summaryFile, changedSummary);
      Object.assign(typecheckTests, {
        sha256: createHash('sha256').update(changedSummary).digest('hex'),
        byteLength: changedSummary.byteLength,
        total: summary.total,
        passed: summary.passed
      });
      expect(policy.isFullQualificationReceipt(broken, identity), mutation).toBe(false);
    } finally {
      writeFileSync(typecheckTests.summaryFile, originalSummary);
    }
  }
  const discoveryEdit = structuredClone(valid);
  const discovery = discoveryEdit.inventories.headless.discovery;
  const originalDiscovery = readFileSync(discovery.file);
  const rows = JSON.parse(originalDiscovery.toString('utf8'));
  const duplicate = Buffer.from(JSON.stringify([...rows, rows[0]]));
  try {
    writeFileSync(discovery.file, duplicate);
    discovery.sha256 = createHash('sha256').update(duplicate).digest('hex');
    expect(policy.isFullQualificationReceipt(discoveryEdit, identity)).toBe(false);
  } finally {
    writeFileSync(discovery.file, originalDiscovery);
  }

  expect(policy.isFullQualificationReceipt({...valid, id: 'verify'}, identity)).toBe(false);
  const anotherRoot = fixture();
  const wrongLocations = [
    join(anotherRoot, '.typecheck/verify', `${valid.id}-typecheck-tests-summary.json`),
    join(root, '.typecheck/verify', `${valid.id}-unrelated-summary.json`)
  ];
  for (const path of wrongLocations) {
    mkdirSync(dirname(path), {recursive: true});
    copyFileSync(valid.typecheckTests.summaryFile, path);
    const moved = structuredClone(valid);
    moved.typecheckTests.summaryFile = path;
    moved.commands[5].arguments[2] = path;
    expect(policy.isFullQualificationReceipt(moved, identity)).toBe(false);
  }
  const reportDirectory = join(root, '.typecheck/verify');
  const movedDirectory = join(root, '.typecheck/moved-verify');
  renameSync(reportDirectory, movedDirectory);
  try {
    symlinkSync(movedDirectory, reportDirectory);
    expect(policy.isFullQualificationReceipt(valid, identity)).toBe(false);
  } finally {
    rmSync(reportDirectory, {force: true});
    renameSync(movedDirectory, reportDirectory);
  }
  expect(policy.isFullQualificationReceipt(valid, identity)).toBe(true);
});

it('qualifies legacy directory chunks even when child paths interleave with parent files', () => {
  const root = verificationFixture();
  const parentFile = 'modules/analysis/test/a.spec.ts';
  const childFile = 'modules/analysis/test/second/second.spec.ts';
  write(root, parentFile, '');
  write(root, childFile, '');
  const result = run(root, '', ['--chunking', 'directory']);
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0);
  expect(result.stdout).toContain('matched 3 files in 2 directory chunks');
  const valid = receipt(root);
  expect(valid.options.headlessChunking).toBe('directory');
  expect(valid.options.typecheckNoSkip).toBe(true);
  expect(valid.typecheckTests).toMatchObject({noSkip: true, skipped: 0, passed: 3});
  expect(valid.inventories.headless.selected).toEqual([parentFile, headlessFile, childFile]);
  expect(valid.commands.slice(-2)).toMatchObject([
    {label: 'test-headless modules/analysis/test', selectedFiles: [parentFile, headlessFile]},
    {label: 'test-headless modules/analysis/test/second', selectedFiles: [childFile]}
  ]);
  expect(policy.isFullQualificationReceipt(valid, valid.startedIdentity)).toBe(true);
});
it('B7 retains selection, attempted steps and a failed fresh report after a subsequent run', () => {
  const root = verificationFixture();
  expect(run(root, 'failed-report').status).toBe(1);
  const failed = receipt(root);
  expect(failed.attemptedSteps).toContain('test-node');
  expect(failed.inventories.node.selected).toEqual([nodeFile]);
  const failedReport = failed.inventories.node.reports[0].file;
  expect(JSON.parse(readFileSync(failedReport, 'utf8')).success).toBe(false);
  const next = run(root);
  expect(next.status, `${next.stdout}${next.stderr}`).toBe(0);
  expect(receipt(root).inventories.node.reports[0].file).not.toBe(failedReport);
  expect(JSON.parse(readFileSync(failedReport, 'utf8')).success).toBe(false);
});
it('S1 records the configured Linux CI software-renderer request separately from observations', () => {
  const configuration = policy.getVerificationBrowserConfiguration({CI: 'true'}, 'linux');
  expect(configuration.browser).toBe('chromium');
  expect(configuration.launchArguments).toEqual([
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader'
  ]);
  expect(configuration.observedAdapter).toBe(null);
});
it('S2 permits full execution from the first step and documents the exception', () => {
  const root = verificationFixture();
  expect(run(root, '', ['--from', 'lint']).status).toBe(0);
  expect(receipt(root).qualification).toBe('full');
  expect(readFileSync(join(ROOT, 'dev-docs/testing-gates.md'), 'utf8')).toContain('`--from lint`');
});
it('heap parsing refuses an entire malformed value even when a later CLI value overrides it', () => {
  expect(() =>
    policy.getChildNodeOptions('--max-old-space-size=16384=oops', ['--max-old-space-size=256'])
  ).toThrow('at most 8192 MiB');
});
it('explicit partial capture remains successful while changed inputs cannot qualify', () => {
  const root = verificationFixture();
  const result = run(root, 'drift', ['--only', 'build']);
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0);
  expect(receipt(root).qualification).toBe('partial');
  expect(receipt(root).inputChanges.length).toBeGreaterThan(0);
});

it('archive handoff verifies the digest reported for extracted bytes before retaining replacements', () => {
  const root = releaseFixture();
  const result = runRelease(root, 'tamper-handoff');
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(1);
  expect(`${result.stdout}${result.stderr}`).toContain('differs from the checked tarball');
});
it('path-only packed-checker handoffs remain independently usable build-package evidence', () => {
  const root = releaseFixture();
  expect(run(root).status).toBe(0);
  const result = runRelease(root, 'path-only');
  expect(result.status, `${result.stdout}${result.stderr}`).toBe(0);
  const stage = JSON.parse(
    readFileSync(join(root, '.typecheck/release-build-latest.json'), 'utf8')
  );
  expect(stage.qualification.kind).toBe('build-package');
  expect(stage.archiveHandoff.kind).toBe('path-only');
});

it('B7 retains fresh failed headless reports using run-specific paths', () => {
  const root = verificationFixture();
  const failed = run(root, 'failed-report', ['--only', 'test-headless']);
  expect(failed.status).toBe(1);
  const previous = receipt(root);
  expect(previous.attemptedSteps).toEqual(['test-headless']);
  expect(previous.executedSteps).toEqual([]);
  expect(previous.inventories.headless.selected).toEqual(['modules/analysis/test/value.spec.ts']);
  const file = previous.inventories.headless.reports[0].file;
  expect(JSON.parse(readFileSync(file, 'utf8')).success).toBe(false);
  expect(run(root, '', ['--only', 'test-headless']).status).toBe(0);
  expect(receipt(root).inventories.headless.reports[0].file).not.toBe(file);
  expect(JSON.parse(readFileSync(file, 'utf8')).success).toBe(false);
});
