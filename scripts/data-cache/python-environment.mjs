// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {execFile} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdir, readFile, readdir, rmdir, writeFile} from 'node:fs/promises';
import {delimiter, join} from 'node:path';
import {setTimeout} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';

const run = promisify(execFile);
const REQUIREMENTS = fileURLToPath(new URL('./requirements.txt', import.meta.url));
const environments = new Map();

export async function withDataCacheLock(lock, operation) {
  const deadline = Date.now() + 15 * 60_000;
  for (;;) {
    try {
      await mkdir(lock);
      break;
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
      if (Date.now() >= deadline) throw new Error(`Timed out waiting for cache lock ${lock}`);
      await setTimeout(250);
    }
  }
  try {
    return await operation();
  } finally {
    await rmdir(lock);
  }
}

async function readPythonVersion(interpreter) {
  try {
    const {stdout} = await run(interpreter, [
      '-c',
      'import sys; print(sys.version_info.major, sys.version_info.minor)'
    ]);
    const [major, minor] = stdout.trim().split(' ').map(Number);
    return major === 3 && minor >= 12 ? minor : 0;
  } catch {
    return 0;
  }
}

async function findPython() {
  const directories = new Set([
    ...(process.env.PATH || '').split(delimiter).filter(Boolean),
    '/opt/homebrew/bin'
  ]);
  for (const directory of directories) {
    const interpreter = join(directory, 'python3.12');
    if ((await readPythonVersion(interpreter)) === 12) return interpreter;
  }

  let newest = {minor: 0, interpreter: ''};
  for (const directory of directories) {
    const files = await readdir(directory).catch(() => []);
    for (const file of files.filter(name => /^python3(?:\.\d+)?$/.test(name))) {
      const interpreter = join(directory, file);
      const minor = await readPythonVersion(interpreter);
      if (minor > newest.minor) newest = {minor, interpreter};
    }
  }
  if (newest.interpreter) return newest.interpreter;
  throw new Error('Python 3.12 or later is required to build showcase data');
}

async function hasPinnedPackages(interpreter, pins) {
  try {
    await run(interpreter, [
      '-c',
      [
        'import sys',
        'from importlib.metadata import version',
        'import rasterio',
        'assert sys.version_info >= (3, 12) and sys.prefix != sys.base_prefix',
        'assert tuple(map(int, rasterio.__gdal_version__.split(".")[:2])) >= (3, 12), rasterio.__gdal_version__',
        'for pin in sys.argv[1:]:',
        '    name, expected = pin.split("==")',
        '    assert version(name) == expected, pin'
      ].join('\n'),
      ...pins
    ]);
    return true;
  } catch {
    return false;
  }
}

async function preparePython(cacheRoot) {
  await mkdir(cacheRoot, {recursive: true});
  const directory = join(cacheRoot, 'python');
  const interpreter = join(directory, 'bin', 'python');
  const marker = join(directory, 'requirements.sha256');
  const requirements = await readFile(REQUIREMENTS);
  const pins = requirements
    .toString()
    .split('\n')
    .map(line => line.trim())
    .filter(line => line && !line.startsWith('#'));
  const fingerprint = createHash('sha256').update(requirements).digest('hex') + '\n';

  return withDataCacheLock(join(cacheRoot, '.python.lock'), async () => {
    if (!(await hasPinnedPackages(interpreter, pins))) {
      if (!(await readPythonVersion(interpreter))) {
        const systemPython = await findPython();
        await run(systemPython, ['-m', 'venv', directory]);
      }
      try {
        await run(interpreter, [
          '-m',
          'pip',
          'install',
          '--disable-pip-version-check',
          '--only-binary=rasterio',
          '-r',
          REQUIREMENTS
        ]);
      } catch (error) {
        throw new Error(
          `Could not install showcase Python requirements: ${error.stderr || error.message}`,
          {
            cause: error
          }
        );
      }
      if (!(await hasPinnedPackages(interpreter, pins))) {
        throw new Error(`Showcase Python packages do not match ${REQUIREMENTS}`);
      }
    }
    if ((await readFile(marker, 'utf8').catch(() => '')) !== fingerprint) {
      await writeFile(marker, fingerprint);
    }
    return interpreter;
  });
}

export function getShowcasePython(cacheRoot) {
  if (!environments.has(cacheRoot)) {
    environments.set(
      cacheRoot,
      preparePython(cacheRoot).catch(error => {
        environments.delete(cacheRoot);
        throw error;
      })
    );
  }
  return environments.get(cacheRoot);
}
