// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {RecipeTestFixture} from '../gpu-spatial-analysis/recipes/recipe-harness';
import {requireTestDevice} from '../utils/require-test-device';
import {createWGSLKernelNode} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addExposureByZoneRecipe,
  addRegionalRasterChangeRecipe
} from '../../src/gpu-spatial-analysis/recipes/raster-summary-recipes';
import {
  addTrackQualityRecipe,
  GPU_TRACK_QUALITY_FLAGS
} from '../../src/gpu-network/recipes/track-quality-recipe';
import {getGPUChangeDetectionParameterValues} from '../../src/raster-analysis/change-detection/index';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

const grid: GPURasterMetadata = {
  width: 2,
  height: 1,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'area'
};
function publish<Format extends 'float32' | 'uint32'>(
  fixture: RecipeTestFixture,
  name: string,
  source: GraphDataView<Format>
) {
  const output = fixture.output(name, source.format, source.length);
  const type = source.format === 'float32' ? 'f32' : 'u32';
  fixture.graph.add(
    createWGSLKernelNode(fixture.graph, {
      id: name,
      operation: 'review-copy',
      invocationCount: source.length,
      bindings: [
        {name: 'source', view: source, type, access: 'read'},
        {name: 'destination', view: output.view, type, access: 'read_write'}
      ],
      body: 'destination[destinationOffset+index]=source[sourceOffset+index];'
    })
  );
  return output;
}
async function fixture(name: string) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  return new RecipeTestFixture(device, name);
}

it('unknown exposure cutoff preserves observed support and publishes unknown classification', async () => {
  const setup = await fixture('review-exposure');
  try {
    const result = addExposureByZoneRecipe(setup.graph, {
      grid,
      zones: setup.input('zones', new Uint32Array([0, 0]), 'uint32', 2),
      zoneCount: 1,
      hazard: {
        id: 'hazard',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: setup.input('hazard', new Float32Array([4, NaN]), 'float32', 2)
        }
      },
      population: {
        id: 'population',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: setup.input('population', new Float32Array([10, 20]), 'float32', 2)
        }
      },
      weightMeaning: 'count',
      threshold: setup.input('threshold', new Float32Array([NaN]), 'float32', 1)
    });
    const observed = publish(setup, 'observed-out', result.outputs.observedPopulation),
      coverage = publish(setup, 'coverage-out', result.outputs.coverage),
      exposed = publish(setup, 'exposed-out', result.outputs.exposedPopulation),
      share = publish(setup, 'share-out', result.outputs.exposedShare),
      invalid = publish(setup, 'invalid-out', result.outputs.thresholdInvalidCount);
    setup.run();
    expect(await setup.readFloat32(observed, 1)).toEqual([10]);
    expect((await setup.readFloat32(coverage, 1))[0]).toBeCloseTo(1 / 3, 6);
    expect(await setup.readFloat32(exposed, 1)).toEqual([NaN]);
    expect(await setup.readFloat32(share, 1)).toEqual([NaN]);
    expect(await setup.readUint32(invalid, 1)).toEqual([1]);
  } finally {
    setup.destroy();
  }
});

it('invalid regional change cutoff is unknown rather than zero changed area', async () => {
  const setup = await fixture('review-change');
  try {
    const result = addRegionalRasterChangeRecipe(setup.graph, {
      grid,
      change: {
        slices: setup.input('slices', new Float32Array([1, 3, 4, 8]), 'float32', 4),
        sliceCount: 2,
        parameters: setup.parameters(
          'parameters',
          'float32',
          getGPUChangeDetectionParameterValues({beforeSlice: 0, afterSlice: 1})
        )
      },
      zones: setup.input('zones', new Uint32Array([0, 0]), 'uint32', 2),
      zoneCount: 1,
      cellAreas: setup.input('areas', new Float32Array([1, 1]), 'float32', 2),
      threshold: setup.input('threshold', new Float32Array([-1]), 'float32', 1)
    });
    const changed = publish(setup, 'changed-out', result.outputs.changedArea),
      coverage = publish(setup, 'coverage-out', result.outputs.coverage),
      invalid = publish(setup, 'invalid-out', result.outputs.thresholdInvalidCount);
    setup.run();
    expect(await setup.readFloat32(changed, 1)).toEqual([NaN]);
    expect(await setup.readFloat32(coverage, 1)).toEqual([1]);
    expect(await setup.readUint32(invalid, 1)).toEqual([1]);
  } finally {
    setup.destroy();
  }
});

it('defaults to point-centred speed flags and retains explicit step auditing', async () => {
  const speed = GPU_TRACK_QUALITY_FLAGS.excessiveSpeed;
  const tracks = [
    {
      positions: [0, 1, 502, 3, 4],
      pointCentred: [0, 0, speed, 0, 0],
      step: [0, 0, speed, speed, 0]
    },
    // A displaced endpoint, followed by a track with an outlier next to its first fix.
    {positions: [500, 1, 2, 3], pointCentred: [speed, 0, 0, 0], step: [0, speed, 0, 0]},
    {positions: [0, 500, 2, 3], pointCentred: [0, speed, 0, 0], step: [0, speed, speed, 0]},
    {positions: [0, 1, 2, 900], pointCentred: [0, 0, 0, speed], step: [0, 0, 0, speed]},
    {positions: [0, 1, 900, 3], pointCentred: [0, 0, speed, 0], step: [0, 0, speed, speed]},
    // One fast step cannot distinguish the endpoints of a two-fix track.
    {positions: [0, 500], pointCentred: [speed, speed], step: [0, speed]},
    {positions: [1234], pointCentred: [0], step: [0]},
    // The two displaced interior fixes have a slow step between them.
    {
      positions: [0, 1, 502, 503, 4, 5],
      pointCentred: [0, 0, 0, 0, 0, 0],
      step: [0, 0, speed, 0, speed, 0]
    }
  ];
  const positions = tracks.flatMap(track => track.positions.flatMap(position => [position, 0]));
  const timestamps = tracks.flatMap(track => track.positions.map((_, row) => row));
  const offsets = [0];
  for (const track of tracks) offsets.push(offsets.at(-1)! + track.positions.length);
  const run = async (speedOutlierMode?: 'step' | 'point-centred') => {
    const setup = await fixture('review-point-centred');
    try {
      const count = timestamps.length;
      const result = addTrackQualityRecipe(setup.graph, {
        ...(speedOutlierMode ? {speedOutlierMode} : {}),
        trajectory: {
          positions: setup.input('positions', Float32Array.from(positions), 'float32x2', count),
          timestamps: setup.input('times', Float32Array.from(timestamps), 'float32', count),
          trackOffsets: setup.input('offsets', Uint32Array.from(offsets), 'uint32', offsets.length)
        },
        thresholds: setup.input('thresholds', new Float32Array([5, 100]), 'float32', 2)
      });
      const flags = publish(setup, 'flags-out', result.outputs.flags);
      const counts = publish(setup, 'counts-out', result.outputs.flaggedCounts);
      setup.run();
      return {
        flags: await setup.readUint32(flags, count),
        counts: await setup.readUint32(counts, tracks.length)
      };
    } finally {
      setup.destroy();
    }
  };
  const pointCentred = {
    flags: tracks.flatMap(track => track.pointCentred),
    counts: [1, 1, 1, 1, 1, 2, 0, 0]
  };
  expect(await run()).toEqual(pointCentred);
  expect(await run('point-centred')).toEqual(pointCentred);
  expect(await run('step')).toEqual({
    flags: tracks.flatMap(track => track.step),
    counts: [2, 1, 2, 1, 2, 1, 0, 2]
  });
});

it('track quality reports invalid initial timestamps and invalid thresholds', async () => {
  const setup = await fixture('review-track');
  try {
    const result = addTrackQualityRecipe(setup.graph, {
      trajectory: {
        positions: setup.input('positions', new Float32Array([0, 0, 1, 0]), 'float32x2', 2),
        timestamps: setup.input('times', new Float32Array([NaN, 1]), 'float32', 2),
        trackOffsets: setup.input('offsets', new Uint32Array([0, 2]), 'uint32', 2)
      },
      thresholds: setup.input('thresholds', new Float32Array([NaN, 1]), 'float32', 2)
    });
    const flags = publish(setup, 'flags-out', result.outputs.flags);
    setup.run();
    expect(await setup.readUint32(flags, 2)).toEqual([
      GPU_TRACK_QUALITY_FLAGS.invalidTime | GPU_TRACK_QUALITY_FLAGS.invalidThreshold,
      GPU_TRACK_QUALITY_FLAGS.invalidTime | GPU_TRACK_QUALITY_FLAGS.invalidThreshold
    ]);
  } finally {
    setup.destroy();
  }
});
