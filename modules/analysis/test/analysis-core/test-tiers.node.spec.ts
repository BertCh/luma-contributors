// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawn, spawnSync, type ChildProcess} from 'node:child_process';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  writeFileSync
} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {afterEach, describe, expect, it} from 'vitest';
import {
  acquireHeadlessLock,
  clearHeadlessLockRecord,
  clearStaleHeadlessLock,
  getHeadlessLockPath,
  HEADLESS_LOCK_ENV,
  readHeadlessLockOwner
} from '../../../../scripts/test-selection/headless-lock.mjs';
import {
  getSlowFiles,
  readTestTiers,
  TEST_TIERS_FILE,
  validateTestTiers
} from '../../../../scripts/test-selection/tiers.mjs';
import {
  getOptInTestExclusions,
  isBenchmark,
  listTestFiles
} from '../../../../scripts/verification-policy.mjs';
import runExclusions from '../../../../test/kepler-compute-example-specs.json';

const ROOT = fileURLToPath(new URL('../../../../', import.meta.url));
const LOCK_MODULE = new URL('../../../../scripts/test-selection/headless-lock.mjs', import.meta.url)
  .href;
const NODE_SPEC = 'modules/sample/test/sample.node.spec.ts';
const HEADLESS_SPEC = 'modules/sample/test/sample.spec.ts';
const ENTRY = {file: HEADLESS_SPEC, project: 'headless', seconds: 12, reason: 'Measured fixture'};
const PROJECTS = ['node', 'headless'];
const directories: string[] = [];
const children: {child: ChildProcess; closed: Promise<number | null>}[] = [];

function createDirectory() {
  const root = mkdtempSync(join(tmpdir(), 'test-tiers-'));
  directories.push(root);
  return root;
}

function writeFile(root: string, path: string, contents = '') {
  const fullPath = join(root, path);
  mkdirSync(dirname(fullPath), {recursive: true});
  writeFileSync(fullPath, contents);
}

function writeManifest(root: string, slow: unknown[]) {
  writeFile(
    root,
    TEST_TIERS_FILE,
    JSON.stringify({
      schemaVersion: 1,
      slowThresholdSeconds: 8,
      leaveThresholdSeconds: 5,
      slow
    })
  );
}

function findDeadPid() {
  for (let processId = 999999; ; processId++) {
    try {
      process.kill(processId, 0);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ESRCH') return processId;
    }
  }
}

function writeOwner(lockPath: string, pid: number, token = 'stale-token') {
  writeFile(
    lockPath,
    'owner.json',
    JSON.stringify({
      pid,
      token,
      startedAt: '2000-01-01T00:00:00.000Z',
      command: 'test owner'
    })
  );
}

function spawnHolder(lockPath: string) {
  const source = `
    import {acquireHeadlessLock} from ${JSON.stringify(LOCK_MODULE)};
    try {
      const release = await acquireHeadlessLock({lockPath: process.argv[1], waitMilliseconds: 0});
      process.stdout.write('holding\\n');
      process.stdin.resume();
      process.stdin.on('end', release);
    } catch (error) {
      process.stdout.write('refused\\n');
      process.exitCode = 1;
    }
  `;
  const child = spawn(process.execPath, ['--input-type=module', '-e', source, lockPath], {
    stdio: ['pipe', 'pipe', 'pipe']
  });
  const closed = new Promise<number | null>(resolveClose => child.once('close', resolveClose));
  children.push({child, closed});
  const outcome = new Promise<string>((resolveOutcome, rejectOutcome) => {
    child.once('error', rejectOutcome);
    let output = '';
    child.stdout.on('data', chunk => {
      output += chunk;
      if (output.includes('\n')) resolveOutcome(output.trim());
    });
    child.once('close', code => rejectOutcome(new Error(`Holder exited ${code} before reporting`)));
  });
  return {child, closed, outcome};
}

afterEach(async () => {
  for (const {child, closed} of children.splice(0)) {
    if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
    await closed;
  }
  for (const directory of directories.splice(0)) rmSync(directory, {recursive: true, force: true});
});

describe('test tier manifest', () => {
  it('reads the checked-in manifest itself, populated for both projects', () => {
    expect(existsSync(join(ROOT, TEST_TIERS_FILE))).toBe(true);
    const manifest = readTestTiers(ROOT);
    // No floor: removing the last slow entry is legal; the projects must still partition the list.
    expect(validateTestTiers({...manifest, slow: []})).toEqual([]);
    expect(getSlowFiles(ROOT, 'headless').size + getSlowFiles(ROOT, 'node').size).toBe(
      manifest.slow.length
    );
  });

  it('classifies the ordinary verification inventories without adding excluded specs', () => {
    const manifest = readTestTiers(ROOT);
    expect(validateTestTiers(manifest)).toEqual([]);
    const inventories = new Map<string, string[]>(
      PROJECTS.map(project => [project, listTestFiles(ROOT, project, {})])
    );
    const optInExclusions = new Set(getOptInTestExclusions({}));
    const files = manifest.slow.map((entry: typeof ENTRY) => entry.file);
    expect(new Set(files).size).toBe(files.length);
    for (const entry of manifest.slow) {
      expect(existsSync(join(ROOT, entry.file)), entry.file).toBe(true);
      expect(inventories.get(entry.project), entry.file).toContain(entry.file);
      expect(isBenchmark(entry.file), entry.file).toBe(false);
      expect(optInExclusions.has(entry.file), entry.file).toBe(false);
      expect(runExclusions.excludedFromRuns, entry.file).not.toHaveProperty([entry.file]);
    }
    for (const [project, inventory] of inventories) {
      const slow = getSlowFiles(ROOT, project);
      const fast = inventory.filter(file => !slow.has(file));
      expect([...slow].sort()).toEqual(inventory.filter(file => slow.has(file)));
      expect([...fast, ...slow].sort()).toEqual(inventory);
    }
  });

  it('follows the two-run removal rule for entries measured below the leave threshold', () => {
    const base = {schemaVersion: 1, slowThresholdSeconds: 8, leaveThresholdSeconds: 5};
    const entry = {...ENTRY, seconds: 4.2};
    expect(validateTestTiers({...base, slow: [entry]}).join('\n')).toContain('belowLeaveRuns: 1');
    expect(validateTestTiers({...base, slow: [{...entry, belowLeaveRuns: 1}]})).toEqual([]);
    expect(
      validateTestTiers({...base, slow: [{...entry, belowLeaveRuns: 2}]}).join('\n')
    ).toContain('remove the entry');
    expect(validateTestTiers({...base, slow: [{...ENTRY, belowLeaveRuns: 0}]})).toEqual([]);
    expect(
      validateTestTiers({...base, slow: [{...ENTRY, belowLeaveRuns: 1}]}).join('\n')
    ).toContain('exceeds leaveThresholdSeconds');
    expect(validateTestTiers({...base, slow: [{...entry, seconds: 5, belowLeaveRuns: 1}]})).toEqual(
      []
    );
    expect(validateTestTiers({...base, slow: [{...entry, seconds: 5}]}).join('\n')).toContain(
      'belowLeaveRuns: 1'
    );
  });

  it('leaves listTestFiles identical with and without a manifest', () => {
    const root = createDirectory();
    writeFile(root, NODE_SPEC);
    writeFile(root, HEADLESS_SPEC);
    const before = PROJECTS.map(project => listTestFiles(root, project, {}));
    expect(before).toEqual([[NODE_SPEC], [HEADLESS_SPEC]]);
    writeManifest(root, [ENTRY]);
    expect([...getSlowFiles(root, 'headless')]).toEqual([HEADLESS_SPEC]);
    expect(PROJECTS.map(project => listTestFiles(root, project, {}))).toEqual(before);
  });

  it('returns the default manifest and empty sets when the manifest is absent', () => {
    const root = createDirectory();
    expect(readTestTiers(root)).toEqual({
      schemaVersion: 1,
      slowThresholdSeconds: 8,
      leaveThresholdSeconds: 5,
      slow: []
    });
    for (const project of PROJECTS) expect(getSlowFiles(root, project)).toEqual(new Set());
  });

  it('rejects invalid JSON, duplicate files and an unknown project', () => {
    const root = createDirectory();
    writeFile(root, TEST_TIERS_FILE, '{');
    expect(() => readTestTiers(root)).toThrow();
    writeManifest(root, [ENTRY, ENTRY]);
    expect(() => getSlowFiles(root, 'headless')).toThrow(/duplicate/);
    writeManifest(root, [{...ENTRY, project: 'browser'}]);
    expect(() => readTestTiers(root)).toThrow(/project must be/);
    expect(() => getSlowFiles(root, 'browser')).toThrow(/project must be/);
  });
});

describe('headless lock', () => {
  it('uses a machine-wide default and honors the override', () => {
    expect(getHeadlessLockPath({}, 'darwin')).toBe('/tmp/luma-contributors-headless-gpu.lock');
    expect(getHeadlessLockPath({}, 'linux')).toBe('/tmp/luma-contributors-headless-gpu.lock');
    expect(getHeadlessLockPath({}, 'win32')).toBe(
      join(tmpdir(), 'luma-contributors-headless-gpu.lock')
    );
    expect(getHeadlessLockPath({[HEADLESS_LOCK_ENV]: 'override'}, 'darwin')).toBe('override');
  });

  it('names the holder on immediate refusal and releases idempotently', async () => {
    const lockPath = join(createDirectory(), 'lock');
    const release = await acquireHeadlessLock({lockPath});
    try {
      await expect(acquireHeadlessLock({lockPath, waitMilliseconds: 0})).rejects.toThrow(
        `pid ${process.pid}`
      );
    } finally {
      release();
      release();
    }
    expect(existsSync(lockPath)).toBe(false);
  });

  it('preserves a lock owned by a different token', async () => {
    const lockPath = join(createDirectory(), 'lock');
    const release = await acquireHeadlessLock({lockPath});
    try {
      writeOwner(lockPath, process.pid, 'replacement');
    } finally {
      release();
    }
    expect(readHeadlessLockOwner(lockPath)?.token).toBe('replacement');
  });

  it('refuses a lock from a missing process with the clearing command, and never takes it over', async () => {
    const lockPath = join(createDirectory(), 'lock');
    const pid = findDeadPid();
    writeOwner(lockPath, pid);
    await expect(acquireHeadlessLock({lockPath, waitMilliseconds: Infinity})).rejects.toThrow(
      `stale headless lock at ${lockPath} held by dead pid ${pid}`
    );
    await expect(acquireHeadlessLock({lockPath})).rejects.toThrow('--clear-stale-lock');
    expect(readHeadlessLockOwner(lockPath)?.pid).toBe(pid);
  });

  it('waits on an ownerless lock without a deadline race, names a plain owner, and refuses an invalid owner', async () => {
    const lockPath = join(createDirectory(), 'lock');
    mkdirSync(lockPath);
    writeFile(lockPath, 'owner', 'luma-contributors-39 W2 sample.spec.ts');
    const events: {owner: unknown; ownerDescription: string}[] = [];
    await expect(
      acquireHeadlessLock({
        lockPath,
        waitMilliseconds: 1000,
        pollMilliseconds: 5,
        onWait: event => events.push(event)
      })
    ).rejects.toThrow(/plain mkdir holder .*luma-contributors-39 W2/);
    // The first blocked poll always notifies, however late the scheduler runs it.
    expect(events.length).toBeGreaterThanOrEqual(1);
    expect(events[0].owner).toBeNull();
    expect(events[0].ownerDescription).toContain('luma-contributors-39 W2');
    expect(existsSync(join(lockPath, 'owner'))).toBe(true);
    rmSync(join(lockPath, 'owner'));
    await expect(acquireHeadlessLock({lockPath})).rejects.toThrow(/owner unknown/);
    writeFile(lockPath, 'owner.json', '{}');
    await expect(acquireHeadlessLock({lockPath})).rejects.toThrow(/is held by/);
    expect(readHeadlessLockOwner(lockPath)).toEqual({});
  });

  it('clears a stale lock only when its dead owner is still recorded', () => {
    const directory = createDirectory();
    const lockPath = join(directory, 'lock');
    expect(clearStaleHeadlessLock({lockPath})).toMatchObject({
      removed: false,
      reason: 'no lock present'
    });
    writeOwner(lockPath, process.pid, 'live');
    expect(clearStaleHeadlessLock({lockPath, force: true}).removed).toBe(false);
    expect(readHeadlessLockOwner(lockPath)?.token).toBe('live');
    rmSync(lockPath, {recursive: true});
    const pid = findDeadPid();
    writeOwner(lockPath, pid, 'dead');
    expect(clearStaleHeadlessLock({lockPath})).toMatchObject({removed: true, owner: {pid}});
    expect(existsSync(lockPath)).toBe(false);
    expect(readdirSync(directory)).toEqual([]);
  });

  it('refuses a plain mkdir holder unless forced', () => {
    const lockPath = join(createDirectory(), 'lock');
    mkdirSync(lockPath);
    expect(clearStaleHeadlessLock({lockPath}).removed).toBe(false);
    writeFile(lockPath, 'owner', 'someone');
    expect(clearStaleHeadlessLock({lockPath}).reason).toContain('someone');
    expect(existsSync(lockPath)).toBe(true);
    expect(clearStaleHeadlessLock({lockPath, force: true}).removed).toBe(true);
    expect(existsSync(lockPath)).toBe(false);
  });

  it('releases automatically on normal child exit', () => {
    const lockPath = join(createDirectory(), 'lock');
    const child = spawnSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `
      import {acquireHeadlessLock} from ${JSON.stringify(LOCK_MODULE)};
      await acquireHeadlessLock({lockPath: process.argv[1]});
    `,
        lockPath
      ],
      {encoding: 'utf8', timeout: 5000}
    );
    expect(child.status, child.stderr).toBe(0);
    expect(existsSync(lockPath)).toBe(false);
  });

  it('reports a lock left by a child killed with SIGKILL as stale until it is cleared', async () => {
    const lockPath = join(createDirectory(), 'lock');
    const {child, closed, outcome} = spawnHolder(lockPath);
    expect(await outcome).toBe('holding');
    child.kill('SIGKILL');
    await closed;
    expect(child.signalCode).toBe('SIGKILL');
    expect(readHeadlessLockOwner(lockPath)?.pid).toBe(child.pid);
    await expect(acquireHeadlessLock({lockPath})).rejects.toThrow(`dead pid ${child.pid}`);
    expect(clearStaleHeadlessLock({lockPath}).removed).toBe(true);
    const release = await acquireHeadlessLock({lockPath});
    try {
      expect(readHeadlessLockOwner(lockPath)?.pid).toBe(process.pid);
    } finally {
      release();
    }
    expect(existsSync(lockPath)).toBe(false);
  });

  it('allows exactly one of two concurrent contenders to acquire a free lock', async () => {
    const lockPath = join(createDirectory(), 'lock');
    const contenders = [spawnHolder(lockPath), spawnHolder(lockPath)];
    const outcomes = await Promise.all(contenders.map(contender => contender.outcome));
    expect([...outcomes].sort()).toEqual(['holding', 'refused']);
    const winner = contenders[outcomes.indexOf('holding')];
    expect(readHeadlessLockOwner(lockPath)?.pid).toBe(winner.child.pid);
    winner.child.stdin?.end();
    expect(await winner.closed).toBe(0);
    expect(existsSync(lockPath)).toBe(false);
  });
  it('never vacates a lock that another acquisition now holds while clearing a judged-dead record', () => {
    const directory = createDirectory();
    const lockPath = join(directory, 'lock');
    const deadRecord = {pid: findDeadPid(), token: 'dead', startedAt: '2000-01-01T00:00:00.000Z'};
    // A second clearer judged `deadRecord` stale, but a fresh holder acquired in between.
    writeOwner(lockPath, process.pid, 'fresh');
    expect(clearHeadlessLockRecord(lockPath, deadRecord).removed).toBe(false);
    expect(readHeadlessLockOwner(lockPath)?.token).toBe('fresh');
    expect(readdirSync(directory)).toEqual(['lock']);
    const liveRecord = readHeadlessLockOwner(lockPath);
    expect(clearHeadlessLockRecord(lockPath, liveRecord).removed).toBe(false);
    expect(readHeadlessLockOwner(lockPath)?.token).toBe('fresh');
  });

  it('refuses to clear unexpected contents or an unreadable owner, even when forced', () => {
    const lockPath = join(createDirectory(), 'lock');
    writeFile(lockPath, 'owner', 'someone');
    writeFile(lockPath, 'data/keep.txt', 'sentinel');
    expect(clearStaleHeadlessLock({lockPath, force: true}).removed).toBe(false);
    expect(existsSync(join(lockPath, 'data/keep.txt'))).toBe(true);
    rmSync(lockPath, {recursive: true});
    writeOwner(lockPath, process.pid, 'live');
    chmodSync(join(lockPath, 'owner.json'), 0o000);
    try {
      expect(clearStaleHeadlessLock({lockPath, force: true})).toMatchObject({removed: false});
      expect(existsSync(join(lockPath, 'owner.json'))).toBe(true);
    } finally {
      chmodSync(join(lockPath, 'owner.json'), 0o644);
    }
    const deadLock = join(createDirectory(), 'lock');
    writeOwner(deadLock, findDeadPid());
    writeFile(deadLock, 'extra.txt', 'x');
    expect(clearStaleHeadlessLock({lockPath: deadLock}).removed).toBe(false);
    expect(existsSync(join(deadLock, 'extra.txt'))).toBe(true);
  });

  it('keeps release armed after a failure so a later call can retry', async () => {
    const lockPath = join(createDirectory(), 'lock');
    const release = await acquireHeadlessLock({lockPath});
    chmodSync(join(lockPath, 'owner.json'), 0o000);
    try {
      expect(() => release()).toThrow(/cannot read/);
      expect(existsSync(lockPath)).toBe(true);
    } finally {
      chmodSync(join(lockPath, 'owner.json'), 0o644);
    }
    release();
    expect(existsSync(lockPath)).toBe(false);
    release();
  });

  it('notifies a blocked caller once even with no wait allowed', async () => {
    const lockPath = join(createDirectory(), 'lock');
    mkdirSync(lockPath);
    const events: unknown[] = [];
    await expect(
      acquireHeadlessLock({lockPath, waitMilliseconds: 0, onWait: event => events.push(event)})
    ).rejects.toThrow(/owner unknown/);
    expect(events).toHaveLength(1);
  });
  it('retains a lock on purpose so it reads as stale, and can still be cleared', () => {
    const lockPath = join(createDirectory(), 'lock');
    const source = `
      import {acquireHeadlessLock} from ${JSON.stringify(LOCK_MODULE)};
      const release = await acquireHeadlessLock({lockPath: process.argv[1]});
      release.retain('process sweep failed (fixture)');
      release();
    `;
    const child = spawnSync(process.execPath, ['--input-type=module', '-e', source, lockPath], {
      encoding: 'utf8',
      timeout: 5000
    });
    expect(child.status, child.stderr).toBe(0);
    const owner = readHeadlessLockOwner(lockPath);
    expect(owner?.pid).toBe(child.pid);
    expect(owner?.retainedReason).toBe('process sweep failed (fixture)');
    expect(typeof owner?.retainedAt).toBe('string');
    return acquireHeadlessLock({lockPath}).then(
      () => {
        throw new Error('acquired a retained lock');
      },
      (error: NodeJS.ErrnoException) => {
        expect(error.code).toBe('HEADLESS_LOCK_STALE');
        expect(error.message).toContain('process sweep failed (fixture)');
        expect(clearStaleHeadlessLock({lockPath}).removed).toBe(true);
        expect(existsSync(lockPath)).toBe(false);
      }
    );
  });
  it('clears a dead owner whose retain rename failed, reporting the pending reason', async () => {
    const lockPath = join(createDirectory(), 'lock');
    const pid = findDeadPid();
    writeOwner(lockPath, pid, 'retained-token');
    const owner = readHeadlessLockOwner(lockPath);
    writeFile(
      lockPath,
      '.owner.json.retained-token.retain.tmp',
      JSON.stringify({...owner, retainedReason: 'sweep failed (fixture)', retainedAt: 'now'})
    );
    await expect(acquireHeadlessLock({lockPath})).rejects.toThrow('sweep failed (fixture)');
    const result = clearStaleHeadlessLock({lockPath});
    expect(result.removed, result.reason).toBe(true);
    expect(result.owner?.retainedReason).toBe('sweep failed (fixture)');
    expect(existsSync(lockPath)).toBe(false);
  });
});
