// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {randomUUID} from 'node:crypto';
import {
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmdirSync,
  rmSync,
  writeFileSync
} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

export const HEADLESS_LOCK_ENV = 'LUMA_CONTRIBUTORS_HEADLESS_LOCK';
const OWNER_FILE = 'owner.json';
// Plain `mkdir` holders (ad-hoc shell runs) may describe themselves in a free-text `owner` file.
const PLAIN_OWNER_FILE = 'owner';
const DEFAULT_POLL_MILLISECONDS = 2000;
const WAIT_NOTICE_MILLISECONDS = 60_000;
export const CLEAR_STALE_LOCK_COMMAND = 'node scripts/test-changed.mjs --clear-stale-lock';

/** One machine-wide lock shared by verify and tier runs; overridable for tests and peer sessions. */
export function getHeadlessLockPath(environment = process.env, platform = process.platform) {
  if (environment[HEADLESS_LOCK_ENV]) return environment[HEADLESS_LOCK_ENV];
  // TMPDIR differs between sessions, sandboxes and shells; a machine-wide lock needs one path.
  return platform === 'win32'
    ? join(tmpdir(), 'luma-contributors-headless-gpu.lock')
    : '/tmp/luma-contributors-headless-gpu.lock';
}

function readJson(path) {
  return readJsonState(path).value ?? null;
}

/** {state: 'absent'|'valid'|'invalid'|'unreadable', value?}; only ENOENT means absent. */
function readJsonState(path) {
  let text;
  try {
    text = readFileSync(path, 'utf8');
  } catch (error) {
    return {state: error.code === 'ENOENT' ? 'absent' : 'unreadable', error: error.code};
  }
  try {
    return {state: 'valid', value: JSON.parse(text)};
  } catch {
    return {state: 'invalid'};
  }
}

/** Owner record, or null when absent or unreadable (a plain mkdir holder or an acquisition in progress). */
export function readHeadlessLockOwner(lockPath = getHeadlessLockPath()) {
  return readJson(join(lockPath, OWNER_FILE));
}

function readPlainOwner(lockPath) {
  try {
    return readFileSync(join(lockPath, PLAIN_OWNER_FILE), 'utf8').trim().slice(0, 500) || null;
  } catch {
    return null;
  }
}

/** Add retainedReason from a retain() whose final rename failed, when it names the same owner. */
function withRetainedReason(lockPath, owner) {
  if (!owner || owner.retainedReason || typeof owner.token !== 'string') return owner;
  const pending = readJson(join(lockPath, `.${OWNER_FILE}.${owner.token}.retain.tmp`));
  return isSameRecord(pending, owner) && typeof pending.retainedReason === 'string'
    ? {...owner, retainedReason: pending.retainedReason, retainedAt: pending.retainedAt}
    : owner;
}

/** Only "no such process" proves a holder is gone; EPERM means it exists under another user. */
export function isProcessAlive(processId) {
  if (!Number.isSafeInteger(processId) || processId < 1) return false;
  try {
    process.kill(processId, 0);
    return true;
  } catch (error) {
    return error.code !== 'ESRCH';
  }
}

function hasRecordedPid(owner) {
  return Number.isSafeInteger(owner?.pid) && owner.pid > 0;
}

/** Human description of whoever holds the lock, including plain-mkdir holders' `owner` text. */
export function describeHeadlessLockOwner(lockPath, owner = readHeadlessLockOwner(lockPath)) {
  if (owner)
    return `pid ${owner.pid}, started ${owner.startedAt}, command ${JSON.stringify(owner.command ?? '')}${owner.retainedReason ? `, retained at ${owner.retainedAt}: ${owner.retainedReason}` : ''}`;
  const plain = readPlainOwner(lockPath);
  return plain
    ? `a plain mkdir holder (${JSON.stringify(plain)}; no owner.json)`
    : 'owner unknown (no readable owner.json; a plain mkdir holder or an acquisition in progress)';
}

function sleep(milliseconds) {
  return new Promise(resolveSleep => setTimeout(resolveSleep, milliseconds));
}

function isSameRecord(left, right) {
  return (
    Boolean(left && right) &&
    left.pid === right.pid &&
    left.token === right.token &&
    left.startedAt === right.startedAt
  );
}

function tryCreate(lockPath, owner) {
  try {
    mkdirSync(lockPath);
  } catch (error) {
    if (error.code === 'EEXIST') return false;
    throw error;
  }
  // mkdir is the exclusive step shared with plain-mkdir peers. A SIGKILL between it and the rename
  // below leaves an ownerless lock, which is never cleared automatically (documented residual).
  const temporary = join(lockPath, `.${OWNER_FILE}.${owner.token}.tmp`);
  try {
    writeFileSync(temporary, `${JSON.stringify(owner, null, 2)}\n`, {flag: 'wx'});
    renameSync(temporary, join(lockPath, OWNER_FILE));
  } catch (error) {
    // Undo only this acquisition's own files, never anything else in the directory.
    rmSync(temporary, {force: true});
    if (isSameRecord(readJson(join(lockPath, OWNER_FILE)), owner))
      rmSync(join(lockPath, OWNER_FILE), {force: true});
    try {
      rmdirSync(lockPath);
    } catch {
      /* Leave a nonempty directory for inspection. */
    }
    throw error;
  }
  return true;
}

function listEntries(directory) {
  try {
    return readdirSync(directory);
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
}

/**
 * Release by the live owner: move the whole directory aside in one step (never leaving an
 * ownerless canonical lock), re-check the moved record, and restore it on a mismatch. Only known
 * lock files are deleted; nothing is removed recursively.
 */
function releaseRecorded(lockPath, expected) {
  const graveyard = `${lockPath}.released-${process.pid}-${randomUUID()}`;
  try {
    renameSync(lockPath, graveyard);
  } catch (error) {
    if (error.code === 'ENOENT') return;
    throw error;
  }
  if (!isSameRecord(readJson(join(graveyard, OWNER_FILE)), expected)) {
    try {
      renameSync(graveyard, lockPath);
    } catch (error) {
      throw new Error(
        `headless lock: moved a changed lock from ${lockPath} to ${graveyard} and could not restore it (${error.code}); inspect both paths`
      );
    }
    return;
  }
  rmSync(join(graveyard, OWNER_FILE), {force: true});
  try {
    rmdirSync(graveyard);
  } catch {
    process.stderr.write(`headless lock: released; left unexpected files in ${graveyard}\n`);
  }
}

/**
 * Manual clearing never vacates the canonical directory while a record is in doubt: it moves
 * only owner.json aside (to a sibling file), re-checks it, restores it on a mismatch, and removes
 * the then-empty directory with a non-recursive rmdir. A concurrent acquisition therefore cannot
 * claim the path until the dead owner's directory is gone.
 */
export function clearHeadlessLockRecord(lockPath, expected) {
  // Public entry point: never clear a record whose pid is alive or unidentifiable.
  if (!hasRecordedPid(expected) || isProcessAlive(expected.pid))
    return {removed: false, reason: 'the expected owner is alive or unidentifiable'};
  // The owner's own leftovers: an unpublished owner write, or a retain() whose rename failed.
  const ownTemporaries = [
    `.${OWNER_FILE}.${expected.token}.tmp`,
    `.${OWNER_FILE}.${expected.token}.retain.tmp`
  ];
  const extra = (listEntries(lockPath) ?? []).filter(
    name => name !== OWNER_FILE && !ownTemporaries.includes(name)
  );
  if (extra.length)
    return {removed: false, reason: `lock directory holds unexpected files: ${extra.join(', ')}`};
  const aside = `${lockPath}.clearing-${process.pid}-${randomUUID()}.json`;
  try {
    renameSync(join(lockPath, OWNER_FILE), aside);
  } catch (error) {
    if (error.code === 'ENOENT') return {removed: false, reason: 'the owner record changed'};
    throw error;
  }
  if (!isSameRecord(readJson(aside), expected)) {
    try {
      renameSync(aside, join(lockPath, OWNER_FILE));
    } catch (error) {
      rmSync(aside, {force: true});
      return {
        removed: false,
        reason: `the owner record changed and its holder released (${error.code})`
      };
    }
    return {removed: false, reason: 'the lock changed owner while it was being cleared'};
  }
  rmSync(aside, {force: true});
  for (const name of ownTemporaries) rmSync(join(lockPath, name), {force: true});
  try {
    rmdirSync(lockPath);
  } catch (error) {
    return {
      removed: false,
      reason: `removed the dead owner record but the directory could not be removed (${error.code}); it is now ownerless`
    };
  }
  return {removed: true};
}

function clearPlain(lockPath) {
  const entries = listEntries(lockPath);
  if (entries === null) return {removed: false, reason: 'no lock present'};
  const extra = entries.filter(name => name !== PLAIN_OWNER_FILE);
  if (extra.length)
    return {removed: false, reason: `lock directory holds unexpected files: ${extra.join(', ')}`};
  rmSync(join(lockPath, PLAIN_OWNER_FILE), {force: true});
  try {
    rmdirSync(lockPath);
  } catch (error) {
    return {removed: false, reason: `could not remove the lock directory (${error.code})`};
  }
  return {removed: true};
}

function staleLockError(lockPath, owner) {
  const error = new Error(
    `stale headless lock at ${lockPath} held by dead pid ${owner.pid} (${JSON.stringify(owner.command ?? '')}, started ${owner.startedAt}${owner.retainedReason ? `; retained at ${owner.retainedAt}: ${owner.retainedReason}` : ''}); clear it with \`${CLEAR_STALE_LOCK_COMMAND}\``
  );
  error.code = 'HEADLESS_LOCK_STALE';
  error.owner = owner;
  return error;
}

/**
 * Acquire the machine-wide headless GPU lock (mkdir-based, owner.json with pid, command, start
 * time and token). waitMilliseconds 0 refuses at once; Infinity waits forever. onWait({lockPath,
 * owner, ownerDescription, waitedMilliseconds}) is called when first blocked and then about once
 * a minute. A lock whose recorded pid is gone is never taken over: acquisition throws a
 * HEADLESS_LOCK_STALE error naming the clearing command. Returns an idempotent release() that
 * removes the lock only while it still records this acquisition; it also runs on process exit.
 * Callers handle SIGINT/SIGTERM so the process leaves through 'exit'.
 * @param {{
 *   lockPath?: string, waitMilliseconds?: number,
 *   onWait?: (event: {lockPath: string, owner: any, ownerDescription: string, waitedMilliseconds: number}) => void,
 *   command?: string, pollMilliseconds?: number
 * }} [options]
 */
export async function acquireHeadlessLock({
  lockPath = getHeadlessLockPath(),
  waitMilliseconds = 0,
  onWait,
  command = process.argv.slice(1).join(' '),
  pollMilliseconds = DEFAULT_POLL_MILLISECONDS
} = {}) {
  const owner = {
    pid: process.pid,
    command,
    startedAt: new Date().toISOString(),
    token: randomUUID()
  };
  const started = Date.now();
  let lastNotice = -Infinity;
  for (;;) {
    if (tryCreate(lockPath, owner)) break;
    const current = readHeadlessLockOwner(lockPath);
    if (hasRecordedPid(current) && !isProcessAlive(current.pid))
      throw staleLockError(lockPath, withRetainedReason(lockPath, current));
    const waitedMilliseconds = Date.now() - started;
    const ownerDescription = describeHeadlessLockOwner(lockPath, current);
    // Notify before the deadline check, so a blocked caller always hears at least once.
    if (Date.now() - lastNotice >= WAIT_NOTICE_MILLISECONDS) {
      lastNotice = Date.now();
      onWait?.({lockPath, owner: current, ownerDescription, waitedMilliseconds});
    }
    if (waitedMilliseconds >= waitMilliseconds)
      throw new Error(
        `headless lock ${lockPath} is held by ${ownerDescription}; waited ${Math.round(waitedMilliseconds / 1000)} s`
      );
    await sleep(Math.min(pollMilliseconds, Math.max(1, waitMilliseconds - waitedMilliseconds)));
  }
  let released = false;
  // Idempotent once it succeeds. On an error it stays armed (including the exit hook) and throws,
  // so callers can record the failure and a later call can retry.
  const release = () => {
    if (released) return;
    const current = readJsonState(join(lockPath, OWNER_FILE));
    if (current.state === 'unreadable')
      throw new Error(
        `headless lock: cannot read ${join(lockPath, OWNER_FILE)} (${current.error})`
      );
    if (isSameRecord(current.value, owner)) releaseRecorded(lockPath, owner);
    released = true;
    process.off('exit', releaseOnExit);
  };
  const releaseOnExit = () => {
    try {
      release();
    } catch (error) {
      process.stderr.write(`${error.message}\n`);
    }
  };
  /**
   * Keep the lock on purpose (for example when a GPU worker may have survived): disarm the exit
   * hook, record the reason in owner.json with the same pid and token (so the lock reads as stale
   * once this process exits), and make later release() calls no-ops.
   */
  release.retain = reason => {
    if (released) return;
    released = true;
    process.off('exit', releaseOnExit);
    if (!isSameRecord(readJson(join(lockPath, OWNER_FILE)), owner)) return;
    const retained = {
      ...owner,
      retainedReason: String(reason),
      retainedAt: new Date().toISOString()
    };
    const temporary = join(lockPath, `.${OWNER_FILE}.${owner.token}.retain.tmp`);
    writeFileSync(temporary, `${JSON.stringify(retained, null, 2)}\n`, {flag: 'wx'});
    renameSync(temporary, join(lockPath, OWNER_FILE));
  };
  process.on('exit', releaseOnExit);
  return release;
}

/**
 * Clear a stale lock by hand. Removes it only when owner.json names a pid that no longer exists
 * and still names it at removal time. A lock without owner.json (a plain mkdir holder) is refused
 * unless force is set; a live owner is always refused.
 * @returns {{removed: boolean, reason?: string, owner?: any}}
 */
export function clearStaleHeadlessLock({lockPath = getHeadlessLockPath(), force = false} = {}) {
  if (listEntries(lockPath) === null) return {removed: false, reason: 'no lock present'};
  const record = readJsonState(join(lockPath, OWNER_FILE));
  if (record.state === 'absent') {
    if (!force)
      return {
        removed: false,
        reason: `lock is held by ${describeHeadlessLockOwner(lockPath, null)}; use --force only if you know that holder is gone`
      };
    return clearPlain(lockPath);
  }
  if (record.state !== 'valid')
    return {removed: false, reason: `owner.json is ${record.state}; inspect ${lockPath} by hand`};
  const owner = record.value;
  if (!hasRecordedPid(owner) || isProcessAlive(owner.pid))
    return {
      removed: false,
      reason: `lock owner ${describeHeadlessLockOwner(lockPath, owner)} is alive or unidentifiable`,
      owner
    };
  const described = withRetainedReason(lockPath, owner);
  return {...clearHeadlessLockRecord(lockPath, owner), owner: described};
}
