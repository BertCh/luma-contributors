// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {randomUUID} from 'node:crypto';
import {mkdtemp, readFile, readdir, rename, rm, rmdir, writeFile} from 'node:fs/promises';
import {hostname} from 'node:os';
import {join} from 'node:path';
import {setTimeout} from 'node:timers/promises';

const WAIT_MILLISECONDS = 15 * 60_000;
const OWNER_FILENAME = /^owner-[a-f0-9-]+\.json$/;

async function releaseOwner(lock, filename) {
  await rm(join(lock, filename), {force: true});
  try {
    await rmdir(lock);
  } catch (error) {
    // A new holder can replace the empty directory between removing the marker and rmdir.
    if (!['ENOENT', 'EEXIST', 'ENOTEMPTY'].includes(error.code)) throw error;
  }
}

async function recoverDeadOwner(lock, host) {
  try {
    const [filename, ...other] = await readdir(lock);
    if (!filename || other.length || !OWNER_FILENAME.test(filename)) return false;
    const owner = JSON.parse(await readFile(join(lock, filename), 'utf8'));
    if (owner.host !== host || !Number.isSafeInteger(owner.pid) || owner.pid < 1) return false;
    try {
      process.kill(owner.pid, 0);
    } catch (error) {
      if (error.code === 'ESRCH') {
        await releaseOwner(lock, filename);
        return true;
      }
      if (error.code !== 'EPERM') throw error;
    }
    return false;
  } catch (error) {
    if (error.code === 'ENOENT') return true;
    throw error;
  }
}

/** Acquire a BIXI cache lock with an owner record already in place at acquisition. */
export async function withBixiFlowLock(
  lock,
  operation,
  {waitMilliseconds = WAIT_MILLISECONDS} = {}
) {
  const host = hostname();
  const filename = `owner-${randomUUID()}.json`;
  const candidate = await mkdtemp(`${lock}.candidate-`);
  const deadline = Date.now() + waitMilliseconds;
  try {
    await writeFile(join(candidate, filename), JSON.stringify({host, pid: process.pid}));
    for (;;) {
      try {
        // A directory rename cannot replace another holder's nonempty directory.
        await rename(candidate, lock);
        break;
      } catch (error) {
        if (!['EEXIST', 'ENOTEMPTY'].includes(error.code)) throw error;
        if (await recoverDeadOwner(lock, host)) continue;
        if (Date.now() >= deadline)
          throw new Error(`Timed out waiting for BIXI cache lock ${lock}`);
        await setTimeout(250);
      }
    }
    try {
      return await operation();
    } finally {
      await releaseOwner(lock, filename);
    }
  } finally {
    await rm(candidate, {recursive: true, force: true});
  }
}
