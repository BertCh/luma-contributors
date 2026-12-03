// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {execFile, spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {copyFile, mkdir, mkdtemp, readFile, readdir, rename, rm, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {parseArgs, promisify} from 'node:util';
import {withBixiFlowLock} from './bixi-flow-lock.mjs';
import {BIXI_FLOWS_ID, rebuildBixiFlows} from './bixi-flows.mjs';
import {getShowcasePython, withDataCacheLock} from './python-environment.mjs';

const run = promisify(execFile);
const IMAGE_FINGERPRINT = fileURLToPath(new URL('./image-fingerprint.py', import.meta.url));
const MANIFEST = 'manifest.json';
const REPOSITORY = fileURLToPath(new URL('../../', import.meta.url));
const SHOWCASE = join(REPOSITORY, 'examples/deck/spatial-analysis-showcase');
const FIXTURES = join(REPOSITORY, 'test/data/showcase');
const PUBLISHED_BIXI = join(SHOWCASE, 'public/data', BIXI_FLOWS_ID);
const {showcase: LOCK, testFixtures} = JSON.parse(
  readFileSync(new URL('./data-lock.json', import.meta.url), 'utf8')
);

async function fingerprintImage(cacheRoot, path) {
  const python = await getShowcasePython(cacheRoot);
  const {stdout} = await run(python, [IMAGE_FINGERPRINT, path]);
  const [fingerprint] = JSON.parse(stdout);
  return fingerprint;
}

async function checkFiles(cacheRoot, directory, expectedFiles) {
  const differences = [];
  const images = [];
  const files = {};
  const filenames = await readdir(directory).catch(error => {
    if (error.code === 'ENOENT') return null;
    throw error;
  });
  if (!filenames) return null;
  const actualFiles = new Set(filenames);
  if (!Object.hasOwn(expectedFiles, MANIFEST)) actualFiles.delete(MANIFEST);
  for (const [file, expected] of Object.entries(expectedFiles)) {
    if (!actualFiles.delete(file)) {
      differences.push(`${file}: missing`);
      continue;
    }
    const contents = await readFile(join(directory, file));
    const actual = fingerprint(contents);
    if (actual.bytes === expected.bytes && actual.sha256 === expected.sha256) continue;
    if (expected.pixels) {
      images.push({file, expected, actual});
    } else {
      differences.push(describeMismatch(file, expected, actual));
    }
  }
  if (images.length) {
    // Decode only if the encoded bytes differ. Decode one file at a time so an invalid
    // image can be reported alongside the other mismatches.
    for (const {file, expected, actual} of images) {
      try {
        const pixels = await fingerprintImage(cacheRoot, join(directory, file));
        if (pixels.sha256 === expected.pixels.sha256) {
          files[file] = {...actual, pixelSha256: pixels.sha256, fileBytesDiffer: true};
          continue;
        }
        differences.push(
          `${describeMismatch(file, expected, actual)}. Expected pixels ${expected.pixels.sha256}, got ${pixels.sha256}.`
        );
      } catch (error) {
        differences.push(`${describeMismatch(file, expected, actual)}. ${error.message}`);
      }
    }
  }
  for (const file of actualFiles) differences.push(`${file}: unexpected`);
  return {differences, files};
}

function fingerprint(contents) {
  return {bytes: contents.length, sha256: createHash('sha256').update(contents).digest('hex')};
}

function describeMismatch(file, expected, actual) {
  return `${file}: expected ${expected.bytes} bytes / ${expected.sha256}, got ${actual.bytes} bytes / ${actual.sha256}`;
}

async function recordVerification(cacheRoot, datasetId, {files}) {
  const directory = join(cacheRoot, 'verification');
  await mkdir(directory, {recursive: true});
  const temporary = await mkdtemp(join(directory, `.${datasetId}-`));
  try {
    const record = join(temporary, 'verification.json');
    await writeFile(record, JSON.stringify({datasetId, files}, null, 2) + '\n');
    await rename(record, join(directory, `${datasetId}.json`));
  } finally {
    await rm(temporary, {recursive: true, force: true});
  }
}

function mismatch(datasetId, directory, differences) {
  return new Error(
    `${datasetId}: data lock mismatch in ${directory} (upstream data may have changed).\n  ${differences.join('\n  ')}`
  );
}

async function runBuild(cacheRoot, datasetId, output, raw) {
  if (datasetId === BIXI_FLOWS_ID) {
    await rebuildBixiFlows({output, raw});
    return;
  }
  const shell = datasetId === 'swissimage-zermatt';
  const python = await getShowcasePython(cacheRoot);
  const interpreter = shell ? 'bash' : python;
  const script = join(SHOWCASE, 'scripts/data', datasetId, shell ? 'build.sh' : 'build.py');
  return new Promise((complete, fail) => {
    const child = spawn(interpreter, [script], {
      cwd: REPOSITORY,
      env: {
        ...process.env,
        PATH: `${join(cacheRoot, 'python/bin')}:${process.env.PATH || ''}`,
        OUT: output,
        RAW: raw
      },
      stdio: ['ignore', 'pipe', 'pipe']
    });
    child.stdout.pipe(process.stderr, {end: false});
    child.stderr.pipe(process.stderr, {end: false});
    child.on('error', fail);
    child.on('close', (code, signal) => {
      if (code === 0) complete();
      else fail(new Error(`${interpreter} ${script} exited with ${signal || code}`));
    });
  });
}

async function refreshDataset(cacheRoot, datasetId, directory) {
  const showcaseDirectory = join(cacheRoot, 'showcase');
  const staged = await mkdtemp(join(showcaseDirectory, `.${datasetId}-`));
  const raw = await mkdtemp(join(showcaseDirectory, `.${datasetId}-raw-`));
  try {
    await runBuild(cacheRoot, datasetId, staged, raw);
  } catch (error) {
    throw new Error(`${datasetId}: build failed in ${staged}: ${error.message}`, {cause: error});
  } finally {
    await rm(raw, {recursive: true, force: true});
  }
  return publishVerifiedShowcaseDataset({cacheRoot, datasetId, directory, staged});
}

/** Check the staged payload before replacing the active cache directory. */
export async function publishVerifiedShowcaseDataset({
  cacheRoot,
  datasetId,
  directory,
  staged,
  expectedFiles = LOCK[datasetId]
}) {
  const verification = await checkFiles(cacheRoot, staged, expectedFiles);
  if (!verification) throw new Error(`${datasetId}: build left no output in ${staged}`);
  if (verification.differences.length) throw mismatch(datasetId, staged, verification.differences);

  if (!Object.hasOwn(expectedFiles, MANIFEST)) {
    await rm(join(staged, MANIFEST), {force: true});
  }

  await installVerifiedShowcaseDataset({cacheRoot, datasetId, directory, staged, verification});
  return verification;
}

async function installVerifiedShowcaseDataset({cacheRoot, datasetId, directory, staged, verification}) {
  const backup = await mkdtemp(join(cacheRoot, 'showcase', `.${datasetId}-previous-`));
  const previous = join(backup, datasetId);
  const backedUp = await rename(directory, previous).then(
    () => true,
    error => {
      if (error.code === 'ENOENT') return false;
      throw error;
    }
  );
  try {
    await rename(staged, directory);
  } catch (error) {
    if (backedUp) await rename(previous, directory);
    await rm(backup, {recursive: true});
    throw error;
  }
  await rm(backup, {recursive: true});
  await recordVerification(cacheRoot, datasetId, verification);
}

function getCacheRoot() {
  return resolve(process.env.LUMA_CONTRIBUTORS_DATA_CACHE || join(REPOSITORY, '.data-cache'));
}

function withShowcaseDatasetLock(showcaseDirectory, datasetId, operation) {
  return datasetId === BIXI_FLOWS_ID
    ? withBixiFlowLock(join(showcaseDirectory, `.${datasetId}.prepare.lock`), operation)
    : withDataCacheLock(join(showcaseDirectory, `.${datasetId}.lock`), operation);
}

async function seedPublishedBixiFlows(cacheRoot, directory, published, expectedFiles) {
  const staged = await mkdtemp(join(cacheRoot, 'showcase', `.${BIXI_FLOWS_ID}-seed-`));
  try {
    try {
      for (const filename of Object.keys(expectedFiles)) {
        await copyFile(join(published, filename), join(staged, filename));
      }
    } catch (error) {
      // The public directory will contain only the manifest after cutover.
      if (error.code === 'ENOENT') return false;
      throw error;
    }
    const verification = await checkFiles(cacheRoot, staged, expectedFiles);
    if (!verification || verification.differences.length) return false;
    await installVerifiedShowcaseDataset({
      cacheRoot, datasetId: BIXI_FLOWS_ID, directory, staged, verification
    });
    return true;
  } finally {
    await rm(staged, {recursive: true, force: true});
  }
}

/** Prepare the attributed flow table and read a verified snapshot before releasing the lock. */
export async function prepareShowcaseBixiFlows({
  cacheRoot = getCacheRoot(),
  publishedDirectory = PUBLISHED_BIXI,
  allowProvider = true
} = {}) {
  const showcaseDirectory = join(cacheRoot, 'showcase');
  const directory = join(showcaseDirectory, BIXI_FLOWS_ID);
  await mkdir(showcaseDirectory, {recursive: true});
  return withShowcaseDatasetLock(showcaseDirectory, BIXI_FLOWS_ID, async () => {
    const expectedFiles = LOCK[BIXI_FLOWS_ID];
    const expected = expectedFiles[MANIFEST];
    const manifestBytes = await readFile(join(publishedDirectory, MANIFEST));
    const actual = fingerprint(manifestBytes);
    if (actual.bytes !== expected.bytes || actual.sha256 !== expected.sha256) {
      throw mismatch(BIXI_FLOWS_ID, publishedDirectory, [
        describeMismatch(MANIFEST, expected, actual)
      ]);
    }
    const cached = await checkFiles(cacheRoot, directory, expectedFiles);
    const seeded = !cached && await seedPublishedBixiFlows(
      cacheRoot, directory, publishedDirectory, expectedFiles
    );
    if (!seeded && (!cached || cached.differences.length)) {
      if (!allowProvider) {
        throw new Error(`${BIXI_FLOWS_ID}: no verified local data. Run yarn fetch-data --refresh bixi-flows.`);
      }
      await refreshDataset(cacheRoot, BIXI_FLOWS_ID, directory);
    }
    // Snapshot the verified bytes under the lock so a simultaneous refresh cannot interrupt
    // serving or static emission while it replaces the cache directory.
    const columns = new Map();
    for (const filename of Object.keys(expectedFiles)) {
      if (filename !== MANIFEST) columns.set(filename, await readFile(join(directory, filename)));
    }
    return {manifest: JSON.parse(manifestBytes), columns};
  });
}

async function updateFixture(cacheRoot, datasetId, source) {
  const destination = join(FIXTURES, datasetId);
  const expectedFiles = LOCK[datasetId];
  const verification = await checkFiles(cacheRoot, source, expectedFiles);
  if (!verification) {
    throw new Error(
      `${datasetId}: cache missing. Run yarn fetch-data --refresh ${datasetId} first.`
    );
  }
  if (verification.differences.length) throw mismatch(datasetId, source, verification.differences);

  // Verify the actual copies before moving any file into the fixture directory.
  await mkdir(FIXTURES, {recursive: true});
  const staged = await mkdtemp(join(FIXTURES, `.${datasetId}-`));
  try {
    const files = Object.keys(expectedFiles);
    for (const file of files) await copyFile(join(source, file), join(staged, file));
    const copied = await checkFiles(cacheRoot, staged, expectedFiles);
    if (copied.differences.length) throw mismatch(datasetId, staged, copied.differences);
    await mkdir(destination, {recursive: true});
    for (const file of files) await rename(join(staged, file), join(destination, file));
    await recordVerification(cacheRoot, datasetId, copied);
    return copied;
  } finally {
    await rm(staged, {recursive: true, force: true});
  }
}

async function main() {
  const {values, positionals} = parseArgs({
    options: {
      refresh: {type: 'boolean'},
      'update-fixtures': {type: 'boolean'},
      help: {type: 'boolean'}
    },
    allowPositionals: true
  });
  const refresh = values.refresh;
  const update = values['update-fixtures'];
  const usage = 'Usage: yarn fetch-data [--refresh] [--update-fixtures] [ids...]';
  if (values.help) {
    console.log(usage);
    return;
  }
  if (!refresh && !update) throw new Error(usage);
  const datasets = positionals.length
    ? [...new Set(positionals)]
    : update
      ? testFixtures
      : Object.keys(LOCK);
  for (const datasetId of datasets) {
    if (!Object.hasOwn(LOCK, datasetId)) throw new Error(`Unknown dataset: ${datasetId}`);
    if (update && !testFixtures.includes(datasetId)) {
      throw new Error(`${datasetId} is live-only and cannot be installed as a test fixture`);
    }
  }

  const cacheRoot = getCacheRoot();
  const showcaseDirectory = join(cacheRoot, 'showcase');
  await mkdir(showcaseDirectory, {recursive: true});
  for (const datasetId of datasets) {
    const directory = join(showcaseDirectory, datasetId);
    try {
      const verification = await withShowcaseDatasetLock(
        showcaseDirectory,
        datasetId,
        async () => {
          const rebuilt = refresh
            ? await refreshDataset(cacheRoot, datasetId, directory)
            : undefined;
          return update ? await updateFixture(cacheRoot, datasetId, directory) : rebuilt;
        }
      );
      console.log(
        `${datasetId}: ${update ? 'updated' : 'verified'} ${Object.keys(LOCK[datasetId]).length} files`
      );
      for (const file of Object.keys(verification.files)) {
        console.log(`  ${file}: decoded pixels match (fileBytesDiffer: true)`);
      }
    } catch (error) {
      console.error(error.message);
      process.exitCode = 1;
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
