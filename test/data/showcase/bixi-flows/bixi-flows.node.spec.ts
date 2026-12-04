// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {deepStrictEqual, equal, rejects} from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdir, mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {hostname, tmpdir} from 'node:os';
import {join} from 'node:path';
import {promisify} from 'node:util';
import {test} from 'vitest';
import {withBixiFlowLock} from '../../../../scripts/data-cache/bixi-flow-lock.mjs';
import {buildBixiFlowColumns} from '../../../../scripts/data-cache/bixi-flows.mjs';
import {
  prepareShowcaseBixiFlows,
  publishVerifiedShowcaseDataset
} from '../../../../scripts/data-cache/fetch-data.mjs';

const run = promisify(execFile);
const STATIONS = {
  maple: ['Érable, nord', 'A', 45.5, -73.5],
  alpha: ['Alpha', 'Z', 45.25, -73.25],
  beta: ['Bêta', 'Z', 45.75, -73.75]
} as const;
const TRIP_GROUPS = [
  ['2024-08-03T00:00:00-04:00', 'beta', 'maple', 3, 60_000],
  ['2024-08-03T00:00:00-04:00', 'maple', 'alpha', 3, 60_000],
  ['2024-08-02T23:59:00-04:00', 'alpha', 'maple', 7, 60_000],
  ['2024-08-01T00:00:00-04:00', 'maple', 'alpha', 6, 60_000],
  ['2024-08-02T23:59:00-04:00', 'maple', 'alpha', 1, 60_000],
  ['2024-08-03T00:00:00-04:00', 'alpha', 'maple', 2, 60_000],
  ['2024-08-31T23:59:30-04:00', 'alpha', 'maple', 1, 60_000],
  ['2024-08-03T00:00:00-04:00', 'maple', 'beta', 3, 60_000],
  ['2024-08-03T00:00:00-04:00', 'alpha', 'beta', 2, 60_000],
  ['2024-08-03T00:00:00-04:00', 'maple', 'maple', 1, 60_000],
  ['2024-07-31T23:59:59-04:00', 'beta', 'alpha', 1, 60_000],
  ['2024-09-01T00:00:00-04:00', 'beta', 'alpha', 1, 60_000],
  ['2024-08-01T00:00:00-04:00', 'beta', 'alpha', 1, 59_999]
] as const;

async function writeTripArchive(directory: string) {
  const csv = join(directory, 'trips.csv');
  const archive = join(directory, 'trips.zip');
  const stationFields = [
    'STATIONNAME',
    'STATIONARRONDISSEMENT',
    'STATIONLATITUDE',
    'STATIONLONGITUDE'
  ];
  const lines = [
    [
      'STARTTIMEMS',
      'ENDTIMEMS',
      ...stationFields.map(field => `START${field}`),
      ...stationFields.map(field => `END${field}`)
    ].join(',')
  ];
  for (const [time, origin, destination, count, duration] of TRIP_GROUPS) {
    const start = Date.parse(time);
    const values = [start, start + duration, ...STATIONS[origin], ...STATIONS[destination]];
    const row = values.map(value => (typeof value === 'string' ? `"${value}"` : value)).join(',');
    for (let ride = 0; ride < count; ride++) lines.push(row);
  }
  await writeFile(csv, `${lines.join('\n')}\n`);
  await run(process.env['SHOWCASE_BIXI_PYTHON'] || 'python3', [
    '-I',
    '-m',
    'zipfile',
    '-c',
    archive,
    csv
  ]);
  return archive;
}

test('BIXI rebuild preserves directed thresholds, ordering and Montreal time buckets', async context => {
  const directory = await mkdtemp(join(tmpdir(), 'bixi-flow-spec-'));
  context.onTestFinished(() => rm(directory, {recursive: true, force: true}));
  const archive = await writeTripArchive(directory);
  const output = join(directory, 'build');
  await buildBixiFlowColumns(archive, output);

  async function readColumn(name: string, width: 1 | 2 | 4, isFloat = false) {
    const bytes = await readFile(join(output, `${name}.bin`));
    equal(bytes.length % width, 0, name);
    return Array.from({length: bytes.length / width}, (_, index) => {
      const offset = index * width;
      return isFloat ? bytes.readFloatLE(offset) : bytes.readUIntLE(offset, width);
    });
  }

  const manifest = JSON.parse(await readFile(join(output, 'manifest.json'), 'utf8'));
  deepStrictEqual(manifest.properties.stationNames, ['Érable, nord', 'Alpha', 'Bêta']);
  deepStrictEqual(manifest.columns.stationBorough.categories, ['A', 'Z']);
  equal(manifest.properties.sentinelZone, 3);
  equal(manifest.properties.totalRides, 29);
  equal(manifest.properties.sameStationRides, 1);
  equal(manifest.properties.droppedShortRides, 1);
  deepStrictEqual(await readColumn('stationBorough', 1), [0, 1, 1]);
  deepStrictEqual(
    await readColumn('locations', 4, true),
    [-73.5, 45.5, -73.25, 45.25, -73.75, 45.75]
  );
  deepStrictEqual(await readColumn('stationDepartures', 4), [13, 12, 3]);
  deepStrictEqual(await readColumn('stationArrivals', 4), [13, 10, 5]);

  // Monthly ties break by descending name even when the corresponding station IDs ascend.
  deepStrictEqual(await readColumn('origin', 2), [0, 1, 0, 2]);
  deepStrictEqual(await readColumn('destination', 2), [1, 0, 2, 0]);
  deepStrictEqual(await readColumn('count', 2), [10, 10, 3, 3]);
  deepStrictEqual(await readColumn('hourlyOrigin', 2), [0, 0, 0, 1, 1, 1]);
  deepStrictEqual(await readColumn('hourlyDestination', 2), [1, 1, 1, 0, 0, 0]);
  deepStrictEqual(await readColumn('hourlyDaytype', 1), [0, 0, 1, 0, 1, 1]);
  deepStrictEqual(await readColumn('hourlyHour', 1), [0, 23, 0, 23, 0, 23]);
  deepStrictEqual(await readColumn('hourlyCount', 1), [6, 1, 3, 7, 2, 1]);
  deepStrictEqual(await readColumn('residualOrigin', 2), [0, 1, 2, 3, 3]);
  deepStrictEqual(await readColumn('residualDestination', 2), [3, 3, 3, 0, 2]);
  deepStrictEqual(await readColumn('residualDaytype', 1), [1, 1, 1, 1, 1]);
  deepStrictEqual(await readColumn('residualHour', 1), [0, 0, 0, 0, 0]);
  deepStrictEqual(await readColumn('residualCount', 2), [3, 2, 3, 3, 5]);

  const month = await readColumn('monthHourly', 4);
  equal(month.length, 744);
  deepStrictEqual(
    Object.entries(month).filter(([, count]) => count !== 0),
    [
      ['0', 6],
      ['47', 8],
      ['48', 14],
      ['743', 1]
    ]
  );
});

test('BIXI preparation refuses archive drift without replacing the existing cache', async context => {
  const cacheRoot = await mkdtemp(join(tmpdir(), 'bixi-cache-spec-'));
  context.onTestFinished(() => rm(cacheRoot, {recursive: true, force: true}));
  const archive = await writeTripArchive(cacheRoot);
  const cachedDirectory = join(cacheRoot, 'showcase', 'bixi-flows');
  await mkdir(cachedDirectory, {recursive: true});
  const cachedColumn = join(cachedDirectory, 'count.bin');
  const previousBytes = Buffer.from([1, 0]);
  await writeFile(cachedColumn, previousBytes);

  const previousArchive = process.env['SHOWCASE_BIXI_ARCHIVE'];
  process.env['SHOWCASE_BIXI_ARCHIVE'] = archive;
  try {
    await rejects(
      prepareShowcaseBixiFlows({cacheRoot}),
      /bixi-flows: build failed .*rebuilt metadata differs from the showcase manifest/
    );
    deepStrictEqual(await readFile(cachedColumn), previousBytes);
  } finally {
    if (previousArchive === undefined) delete process.env['SHOWCASE_BIXI_ARCHIVE'];
    else process.env['SHOWCASE_BIXI_ARCHIVE'] = previousArchive;
  }
});

test('BIXI publication rejects a same-length count change with valid staged metadata', async context => {
  const cacheRoot = await mkdtemp(join(tmpdir(), 'bixi-publish-spec-'));
  context.onTestFinished(() => rm(cacheRoot, {recursive: true, force: true}));
  const directory = join(cacheRoot, 'showcase', 'bixi-flows');
  const staged = join(cacheRoot, 'showcase', '.bixi-stage');
  const manifest = Buffer.from(
    JSON.stringify({
      id: 'bixi-flows',
      columns: {count: {file: 'count.bin', dtype: 'uint16', length: 2}}
    })
  );
  const counts = Buffer.from([10, 0, 3, 0]);
  const files = [
    ['manifest.json', manifest],
    ['count.bin', counts]
  ] as const;
  const expectedFiles = Object.fromEntries(
    files.map(([filename, bytes]) => [
      filename,
      {
        bytes: bytes.length,
        sha256: createHash('sha256').update(bytes).digest('hex')
      }
    ])
  );
  await mkdir(directory, {recursive: true});
  await mkdir(staged);
  await writeFile(join(directory, 'manifest.json'), manifest);
  await writeFile(join(directory, 'count.bin'), counts);
  await writeFile(join(staged, 'manifest.json'), manifest);
  await writeFile(join(staged, 'count.bin'), Buffer.from([11, 0, 3, 0]));

  const publication = {cacheRoot, datasetId: 'bixi-flows', directory, staged, expectedFiles};
  await rejects(publishVerifiedShowcaseDataset(publication), /count\.bin: expected 4 bytes/);
  deepStrictEqual(await readFile(join(directory, 'count.bin')), counts);
  deepStrictEqual(await readFile(join(directory, 'manifest.json')), manifest);

  await writeFile(join(staged, 'count.bin'), counts);
  const verified = await publishVerifiedShowcaseDataset(publication);
  deepStrictEqual(verified.differences, []);
  deepStrictEqual(await readFile(join(directory, 'count.bin')), counts);
});

test('BIXI locking recovers a dead owner and preserves a live owner', async context => {
  const directory = await mkdtemp(join(tmpdir(), 'bixi-lock-spec-'));
  context.onTestFinished(() => rm(directory, {recursive: true, force: true}));
  const lock = join(directory, '.bixi-flows.prepare.lock');
  const {stdout} = await run(process.execPath, ['-p', 'process.pid']);
  await mkdir(lock);
  await writeFile(
    join(lock, 'owner-0000.json'),
    JSON.stringify({
      host: hostname(),
      pid: Number(stdout.trim())
    })
  );

  const result = await withBixiFlowLock(
    lock,
    async () => {
      await rejects(
        withBixiFlowLock(lock, () => 'second holder ran', {waitMilliseconds: 0}),
        /Timed out waiting for BIXI cache lock/
      );
      return 'recovered';
    },
    {waitMilliseconds: 0}
  );
  equal(result, 'recovered');
  equal(await withBixiFlowLock(lock, () => 'released', {waitMilliseconds: 0}), 'released');
});
