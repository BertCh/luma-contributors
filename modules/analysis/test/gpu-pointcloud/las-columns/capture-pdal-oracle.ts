// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Standalone fixture qualification. Keep filesystem and PDAL dependencies out of the specs.
import {deepStrictEqual} from 'node:assert';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {LASColumnLoader} from '@loaders.gl/pointclouds/las/bundled';
import {LASPointCloud} from '../../../src/pointcloud-analysis/las-columns/index';
import {
  LAS_CLOUD_OPTIONS,
  LAS_LOAD_OPTIONS,
  makeLASFixture,
  readLASGPSWords
} from './las-point-cloud-reference';

const DIMENSIONS = [
  'X',
  'Y',
  'Z',
  'Classification',
  'Intensity',
  'ReturnNumber',
  'NumberOfReturns',
  'GpsTime'
];
const FRACTIONAL_DIMENSIONS = new Set(['X', 'Y', 'Z', 'GpsTime']);

const pdalVersion = execFileSync('pdal', ['--version'], {encoding: 'utf8'}).trim();
const directory = mkdtempSync(join(tmpdir(), 'las-point-cloud-pdal-'));
try {
  const filename = join(directory, 'close-points.las');
  const outputFilename = join(directory, 'close-points.pdal.csv');
  const fixture = makeLASFixture();
  const fixtureBytes = new Uint8Array(fixture);
  writeFileSync(filename, fixtureBytes);
  const pipeline = [
    {type: 'readers.las', filename},
    {
      type: 'writers.text',
      filename: outputFilename,
      format: 'csv',
      order: DIMENSIONS.map(
        dimension => `${dimension}:${FRACTIONAL_DIMENSIONS.has(dimension) ? 16 : 0}`
      ).join(','),
      keep_unspecified: false,
      quote_header: false
    }
  ];
  execFileSync('pdal', ['pipeline', '--stdin'], {input: JSON.stringify(pipeline)});
  const [header, ...rows] = readFileSync(outputFilename, 'utf8').trim().split(/\r?\n/);
  deepStrictEqual(header.split(','), DIMENSIONS);
  const points = rows.map(row => row.split(',').map(Number));
  const cloud = new LASPointCloud(
    LASColumnLoader.parseSync(fixture, LAS_LOAD_OPTIONS),
    LAS_CLOUD_OPTIONS
  );
  const {positions, classifications, intensity, returnNumber, numberOfReturns, gpsTime} =
    cloud.data;
  if (!classifications || !intensity || !returnNumber || !numberOfReturns || !gpsTime) {
    throw new Error('The LAS fixture must publish all oracle dimensions');
  }
  const times = readLASGPSWords(gpsTime);
  const {origin} = cloud.frame;
  const mapped = Array.from({length: cloud.pointCount}, (_, row) => [
    positions[row * 3] + origin[0],
    positions[row * 3 + 1] + origin[1],
    positions[row * 3 + 2] + origin[2],
    classifications[row],
    intensity[row],
    returnNumber[row],
    numberOfReturns[row],
    times[row]
  ]);
  deepStrictEqual(mapped, points);
  const result = {
    pdalVersion,
    fixtureSHA256: createHash('sha256').update(fixtureBytes).digest('hex'),
    dimensions: DIMENSIONS,
    points
  };
  process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
} finally {
  rmSync(directory, {recursive: true, force: true});
}
