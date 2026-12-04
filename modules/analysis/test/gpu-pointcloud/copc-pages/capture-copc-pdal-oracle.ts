// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Standalone cross-reader qualification. The Vitest specs do not need filesystem access or PDAL.
import {deepStrictEqual, ok, strictEqual} from 'node:assert';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {projectionEngine} from '@math.gl/geospatial/projection';
import {COPCPointCloudPages} from '../../../src/pointcloud-analysis/copc-pages/index';
import {
  PROJECTED_POSITION_TOLERANCE_METERS,
  PROJECTED_WKT,
  REFERENCE_BOUNDS,
  REFERENCE_PAGES,
  REFERENCE_ROWS,
  SPATIAL_CONTEXT,
  getAbsoluteBounds,
  makeCOPCFixture,
  makeCOPCSource,
  readCOPCRows,
  sortedFixtureRows,
  toAbsolute
} from './copc-page-reference';

const dimensions = [
  'X',
  'Y',
  'Z',
  'Classification',
  'Intensity',
  'ReturnNumber',
  'NumberOfReturns',
  'GpsTime'
];

type IdentifiedPoint = {nodeId: string; ordinal: number; point: number[]};

const identityByIntensity = new Map(
  REFERENCE_PAGES.flatMap(({nodeId, nodeRowOffset, rows}) =>
    rows.map(
      (row, rowIndex) => [Number(row[4]), {nodeId, ordinal: nodeRowOffset + rowIndex}] as const
    )
  )
);

function compareCoordinates(actual: readonly number[], expected: readonly number[]): void {
  for (const [axis, value] of expected.entries()) {
    const difference = Math.abs(actual[axis] - value);
    ok(
      Number.isFinite(difference) && difference <= PROJECTED_POSITION_TOLERANCE_METERS,
      `${dimensions[axis]} differs from PDAL by ${difference} metres (actual ${actual[axis]}, expected ${value})`
    );
  }
}

async function capture(): Promise<void> {
  const pdalVersion = execFileSync('pdal', ['--version'], {encoding: 'utf8'}).trim();
  const directory = mkdtempSync(join(tmpdir(), 'copc-page-pdal-'));
  try {
    const filename = join(directory, 'two-nodes.copc.laz');
    const csvFilename = join(directory, 'pdal-points.csv');
    const bytes = makeCOPCFixture(PROJECTED_WKT);
    writeFileSync(filename, new Uint8Array(bytes));
    execFileSync('pdal', ['pipeline', '--stdin'], {
      input: JSON.stringify([
        {type: 'readers.copc', filename},
        {
          type: 'writers.text',
          filename: csvFilename,
          format: 'csv',
          order: dimensions.join(','),
          precision: 16,
          keep_unspecified: false,
          quote_header: false
        }
      ])
    });
    const [header, ...lines] = readFileSync(csvFilename, 'utf8').trim().split(/\r?\n/);
    deepStrictEqual(header.split(','), dimensions);
    const points = sortedFixtureRows(lines.map(line => line.split(',').map(Number)));
    deepStrictEqual(points, sortedFixtureRows(REFERENCE_ROWS.map(row => toAbsolute(row))));
    const bounds = getAbsoluteBounds(points);
    deepStrictEqual(bounds, REFERENCE_BOUNDS);
    // PDAL does not report COPC node ordinals. Intensity uniquely labels each fixture record,
    // including the two coincident points, so attach the hand-derived ID to each PDAL row.
    const pdalRecords = points.map(point => {
      const identity = identityByIntensity.get(point[4]);
      ok(identity, `No fixture ID for intensity ${point[4]}`);
      return {...identity, point};
    });

    const source = makeCOPCSource(bytes);
    try {
      const inverse = projectionEngine.createProjection({from: 'EPSG:3857', to: 'WGS84'});
      let inverseCalls = 0;
      const paging = await COPCPointCloudPages.create({
        source,
        spatialContext: SPATIAL_CONTEXT,
        batchSize: 2,
        unprojectPosition: position => {
          inverseCalls++;
          return inverse.unprojectSync(position);
        }
      });
      strictEqual(paging.frame.sourceWKT, PROJECTED_WKT);
      const root = await source.getRootTile();
      const rootContent = source.loadTileContentInBatches(root, {batchSize: 2});
      let sawProjectedRoot = false;
      for await (const content of rootContent) {
        strictEqual(content.coordinateSystem, 'lnglat-offsets');
        sawProjectedRoot = true;
      }
      ok(sawProjectedRoot, 'The loader did not decode a projected root batch');
      const nodes = [root, ...(await source.getChildren(root))];
      deepStrictEqual(
        nodes.map(({id, pointCount}) => [id, pointCount]),
        [
          ['0-0-0-0', 2],
          ['1-1-1-1', 3]
        ]
      );
      deepStrictEqual(await source.getChildren(nodes[1]), []);
      const pagedRecords: IdentifiedPoint[] = [];
      const pointIds = new Set<string>();
      for (const node of nodes) {
        for await (const {nodeId, cloud} of paging.readNode(node)) {
          for (const [rowIndex, row] of readCOPCRows(cloud.data).entries()) {
            const ordinal = cloud.data.sourceRows[rowIndex];
            pagedRecords.push({nodeId, ordinal, point: toAbsolute(row, cloud.frame.origin)});
            pointIds.add(`${nodeId}:${ordinal}`);
          }
        }
      }
      // Five point inverses and one origin inverse per page, across the three fixture pages.
      strictEqual(inverseCalls, 8);
      strictEqual(pagedRecords.length, pdalRecords.length);
      strictEqual(pointIds.size, points.length);
      const pagedBounds = getAbsoluteBounds(pagedRecords.map(({point}) => point));
      bounds.forEach((bound, index) => compareCoordinates(pagedBounds[index], bound));
      pagedRecords.sort((first, second) => first.point[4] - second.point[4]);
      for (const [index, expected] of pdalRecords.entries()) {
        const actual = pagedRecords[index];
        deepStrictEqual(
          [actual.nodeId, actual.ordinal],
          [expected.nodeId, expected.ordinal],
          `Original ID differs for PDAL intensity ${expected.point[4]}`
        );
        compareCoordinates(actual.point, expected.point.slice(0, 3));
        deepStrictEqual(actual.point.slice(3), expected.point.slice(3));
      }
      process.stdout.write(
        `${JSON.stringify(
          {
            pdalVersion,
            fixtureSHA256: createHash('sha256').update(new Uint8Array(bytes)).digest('hex'),
            dimensions,
            bounds,
            records: pdalRecords
          },
          null,
          2
        )}\n`
      );
    } finally {
      await source.close();
    }
  } finally {
    rmSync(directory, {recursive: true, force: true});
  }
}

void capture().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
