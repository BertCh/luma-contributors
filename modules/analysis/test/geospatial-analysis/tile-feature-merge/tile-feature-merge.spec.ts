// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphBufferHandle as GraphBufferHandle} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUTileFeatureMerge,
  type GPUTileFeatureMergeOutput
} from '../../../src/gpu-spatial-analysis/tile-feature-merge/gpu-tile-feature-merge';
import {materializeTileFeatureMerge} from '../../../src/gpu-spatial-analysis/tile-feature-merge/materialize-tile-feature-merge';
import {
  TileFeatureMergePlan,
  type TileFeatureMergePlanProps
} from '../../../src/geospatial-analysis/tile-feature-merge/tile-feature-merge-plan';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeMergeDestinations} from './tile-feature-merge-gpu-fixture';
import {
  CLIPPED_CONCAVE_FOOTPRINT,
  OBLIQUE_HOT_PIXEL_FOOTPRINT,
  footprintArea,
  makeConcaveTileFixture,
  makeObliqueHotPixelFixture,
  makeObliqueSeamFixture,
  makeRectangleTile,
  makeTileFootprintFixture,
  measureFootprint,
  readMultiPolygon,
  readWholeFootprintGeoParquet
} from './tile-feature-merge-reference';

async function runMerge(
  device: Device,
  props: TileFeatureMergePlanProps,
  {ringCapacity = 16, reverse = false, reuseOutput = false} = {}
) {
  const plan = new TileFeatureMergePlan(props);
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphBufferHandle, Buffer>();
  const merges: GPUTileFeatureMerge[] = [];
  const groupOrder = plan.groups.map((_, groupIndex) => groupIndex);
  if (reverse) groupOrder.reverse();
  let previousOutput: GPUTileFeatureMergeOutput | undefined;
  try {
    for (const groupIndex of groupOrder) {
      const output: GPUTileFeatureMergeOutput =
        reuseOutput && previousOutput
          ? previousOutput
          : makeMergeDestinations(graph, buffers, `group-${groupIndex}`, ringCapacity).output;
      previousOutput = output;
      const merge = new GPUTileFeatureMerge(graph, {
        plan,
        groupIndex,
        capacity: {intersections: 128, nodedSegments: 128},
        output
      });
      merges.push(merge);
      graph.add(merge);
    }
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      return await materializeTileFeatureMerge(plan, {
        merges,
        resolveBuffer: handle => buffers.get(handle)
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const merge of merges) merge.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  }
}

it('reconciles the buffered tile footprint to the complete GeoParquet geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const expected = measureFootprint(await readWholeFootprintGeoParquet());
  const result = await runMerge(device, makeTileFootprintFixture());
  expect(result.status).toEqual({
    count: 1,
    complete: 1,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 0,
    approximation: 0
  });
  expect(result.groups).toEqual([{count: 2, overflow: 0, candidateOverflow: 0, approximation: 0}]);
  expect(result.table.numRows).toBe(1);
  expect(result.features[0].identity).toEqual({
    provider: 'reference',
    layer: 'buildings',
    featureId: 'parcel/42'
  });
  expect(
    result.features[0].sources.map(({tileId, sourceFeatureRow}) => [tileId, sourceFeatureRow])
  ).toEqual([
    ['left', 1],
    ['right', 0],
    ['right', 1]
  ]);
  expect(measureFootprint(readMultiPolygon(result.table, 'geoarrow.multipolygon'))).toEqual(
    expected
  );
});

it('dissolves retraced clip connectors and publishes a missing identity with the retained geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runMerge(device, makeConcaveTileFixture());
  expect(result.status).toEqual({
    count: 1,
    complete: 0,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 1,
    approximation: 0
  });
  expect(result.groups).toEqual([{count: 2, overflow: 0, candidateOverflow: 0, approximation: 0}]);
  expect(result.features[0].identity).toBeNull();
  expect(result.features[0].sources).toEqual([
    {provider: 'reference', tileId: 'concave', sourceFeatureRow: 0, layer: null, featureId: null}
  ]);
  expect(measureFootprint(readMultiPolygon(result.table, 'geoarrow.multipolygon'))).toEqual(
    measureFootprint(CLIPPED_CONCAVE_FOOTPRINT)
  );
});

it('withholds the whole group when the polygon ring capacity overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runMerge(device, makeTileFootprintFixture(), {ringCapacity: 1});
  expect(result.groups[0].overflow).toBe(1);
  expect(result.status).toMatchObject({count: 0, complete: 0, overflow: 1, unresolvedCount: 0});
  expect(result.table.numRows).toBe(0);
  expect(result.features).toHaveLength(0);
});

it('flags the area change when an oblique edge acquires an off-grid seam vertex', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const whole = await runMerge(device, makeObliqueSeamFixture(false));
  const split = await runMerge(device, makeObliqueSeamFixture(true));
  expect(whole.status).toMatchObject({count: 1, complete: 0, approximation: 1});
  expect(split.status).toEqual({
    count: 1,
    complete: 0,
    approximation: 1,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 0
  });
  expect(split.groups[0].approximation).toBe(1);
  expect(footprintArea(readMultiPolygon(whole.table, 'geoarrow.multipolygon'))).toBe(10);
  expect(footprintArea(readMultiPolygon(split.table, 'geoarrow.multipolygon'))).toBe(11);
});

it('withholds exactness when an on-grid oblique edge is rerouted through a hot pixel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The original shoelace sum is 1 + 4. Routing the first edge through (2, 1)
  // retraces the spike to (5, 2), leaving the triangle with shoelace sum 4.
  expect(footprintArea(OBLIQUE_HOT_PIXEL_FOOTPRINT)).toBe(2.5);
  const result = await runMerge(device, makeObliqueHotPixelFixture());
  expect(result.status).toEqual({
    count: 1,
    complete: 0,
    approximation: 1,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 0
  });
  expect(result.groups[0].approximation).toBe(1);
  expect(footprintArea(readMultiPolygon(result.table, 'geoarrow.multipolygon'))).toBe(2);
});

it('preserves separate snap cells for coordinates that would round to the same cell in float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runMerge(device, {
    vertexTolerance: 1,
    tiles: [makeRectangleTile('half-cell', 7, [10.4999999, 0, 10.75, 2])]
  });
  expect(result.status).toMatchObject({
    count: 1,
    approximation: 1,
    overflow: 0,
    candidateOverflow: 0
  });
  expect(footprintArea(readMultiPolygon(result.table, 'geoarrow.multipolygon'))).toBe(2);
});

it('keeps unresolved diagnostics for empty-on-grid and overflowed groups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const collapsed = await runMerge(device, {
    vertexTolerance: 1,
    tiles: [makeRectangleTile('unkeyed', 7, [0.1, 0.1, 0.2, 0.2], false)]
  });
  expect(collapsed.status).toEqual({
    count: 0,
    complete: 0,
    approximation: 1,
    unresolvedCount: 1,
    overflow: 0,
    candidateOverflow: 0
  });
  const overflowed = await runMerge(device, makeConcaveTileFixture(), {ringCapacity: 1});
  expect(overflowed.status).toMatchObject({count: 0, complete: 0, overflow: 1, unresolvedCount: 1});
});

it('preserves identity in reversed submission order and rejects reused physical output ranges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: TileFeatureMergePlanProps = {
    vertexTolerance: 1,
    tiles: [
      makeRectangleTile('first', 7, [0, 0, 1, 1]),
      makeRectangleTile('second', 8, [3, 0, 4, 1])
    ]
  };
  const result = await runMerge(device, props, {reverse: true});
  expect(result.features.map(feature => feature.identity?.featureId)).toEqual([7, 8]);
  const first = readMultiPolygon(result.table, 'geoarrow.multipolygon', 0);
  const second = readMultiPolygon(result.table, 'geoarrow.multipolygon', 1);
  expect(
    Math.min(
      ...first.flatMap(polygon => polygon.flatMap(ring => ring.map(position => position[0])))
    )
  ).toBe(0);
  expect(
    Math.min(
      ...second.flatMap(polygon => polygon.flatMap(ring => ring.map(position => position[0])))
    )
  ).toBe(3);
  await expect(runMerge(device, props, {reverse: true, reuseOutput: true})).rejects.toThrow(
    /merges groups 0 and 1 output ranges must be disjoint/
  );
});
