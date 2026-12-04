// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_RASTER_GCP_WARP_PARAMETER_LENGTH,
  GPURasterGCPWarp,
  type GPURasterGCPWarpProps,
  type RasterGroundControlPoint
} from '../../../src/raster-analysis/gcp-warp/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  CONTROL_POINTS,
  DESTINATION_GRID,
  getShearedWarpReference,
  GROUND_ORIGIN_X,
  GROUND_ORIGIN_Y,
  makeSourceValues,
  ORDER_ONE_NEAREST,
  sampleSourceSurface,
  SOURCE_HEIGHT,
  SOURCE_WIDTH
} from './gcp-warp-reference';

const POINT_SOURCE_GRID = {
  width: SOURCE_WIDTH,
  height: SOURCE_HEIGHT,
  pixelInterpretation: 'point'
} as const;
const POINT_DESTINATION_GRID: GPURasterMetadata = {
  width: 1,
  height: 1,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'point'
};
const IDENTITY_CONTROLS = [
  {image: [0, 0], ground: [0, 0]},
  {image: [2, 0], ground: [2, 0]},
  {image: [0, 2], ground: [0, 2]},
  {image: [2, 2], ground: [2, 2]}
] as const;

async function withWarp(
  device: Device,
  options: Pick<
    GPURasterGCPWarpProps,
    'controlPoints' | 'sourceGrid' | 'destinationGrid' | 'method' | 'noDataPolicy'
  > & {useParameters?: boolean},
  sourceFlags: Uint32Array,
  check: (
    run: () => Promise<{values: number[]; validity: number[]}>,
    writeSourceValidity: (flags: Uint32Array) => void,
    writeDestinationAffine: (affine: GPURasterMetadata['affine']) => void
  ) => Promise<void>
): Promise<void> {
  const graph = new GPUCommandGraph(device);
  const sourceCount = SOURCE_WIDTH * SOURCE_HEIGHT;
  const destinationCount = options.destinationGrid.width * options.destinationGrid.height;
  const source = createInputBuffer(device, makeSourceValues());
  const sourceValidity = createInputBuffer(device, sourceFlags);
  const values = createOutputBuffer(device, destinationCount);
  const validity = createOutputBuffer(device, destinationCount);
  const {useParameters, ...warpOptions} = options;
  const parameters = useParameters
    ? createInputBuffer(device, new Float32Array(GPU_RASTER_GCP_WARP_PARAMETER_LENGTH))
    : undefined;
  let contributor: GPURasterGCPWarp | undefined;
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const warp = new GPURasterGCPWarp({
      ...warpOptions,
      parameters:
        parameters &&
        importGraphBuffer(
          graph,
          'parameters',
          parameters,
          'float32',
          GPU_RASTER_GCP_WARP_PARAMETER_LENGTH
        ),
      input: {
        id: 'source',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'source', source, 'float32', sourceCount)
        },
        validity: importGraphBuffer(graph, 'source-validity', sourceValidity, 'uint32', sourceCount)
      },
      output: {
        values: importGraphBuffer(graph, 'values', values, 'float32', destinationCount),
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32', destinationCount)
      }
    });
    contributor = warp;
    parameters?.write(warp.getParameterValues());
    graph.add(warp);
    const executable = graph.compile();
    compiled = executable;
    await check(
      async () => {
        submitGraph(device, executable);
        return {
          values: await readFloat32(values),
          validity: await readUint32(validity)
        };
      },
      flags => sourceValidity.write(flags),
      affine => {
        if (!parameters)
          throw new Error('The warp fixture requires a parameters buffer for replay');
        parameters.write(warp.getParameterValues(affine));
      }
    );
  } finally {
    compiled?.destroy();
    contributor?.destroy();
    source.destroy();
    sourceValidity.destroy();
    values.destroy();
    validity.destroy();
    parameters?.destroy();
  }
}

it.each([
  {method: 'nearest', pixelInterpretation: 'area'},
  {method: 'nearest', pixelInterpretation: 'point'},
  {method: 'bilinear', pixelInterpretation: 'area'}
] as const)('matches the sheared CPU grid with $method and $pixelInterpretation pixels', async ({
  method,
  pixelInterpretation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const controlPoints: readonly RasterGroundControlPoint[] =
    pixelInterpretation === 'area'
      ? CONTROL_POINTS
      : CONTROL_POINTS.map(({image: [column, row], ground}) => ({
          image: [column - 0.5, row - 0.5] as const,
          ground
        }));
  await withWarp(
    device,
    {
      controlPoints,
      sourceGrid: {width: SOURCE_WIDTH, height: SOURCE_HEIGHT, pixelInterpretation},
      destinationGrid: DESTINATION_GRID,
      method
    },
    new Uint32Array(SOURCE_WIDTH * SOURCE_HEIGHT).fill(1),
    async run => {
      const expected = getShearedWarpReference(method);
      const result = await run();
      expect(result.validity).toEqual([1, 1, 1, 1, 1, 1]);
      if (method === 'nearest') {
        expect(expected).toEqual(ORDER_ONE_NEAREST);
        expect(result.values).toEqual(expected);
      } else {
        for (const [index, value] of result.values.entries()) {
          expect(Math.abs(value - expected[index])).toBeLessThan(5e-5);
        }
      }
    }
  );
});

it('inverts the noisy forward fit instead of regressing the ground coordinates back to the image', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const errors = [1, -1, -1, 1];
  const controls = IDENTITY_CONTROLS.map(({image: [column, row]}, index) => ({
    image: [column, row] as const,
    ground: [column + errors[index], row] as const
  }));
  // The forward checkerboard errors sum to zero against both axes. The forward fit is
  // identity, while the reverse fit has column = (groundX + 1) / 2 and selects pixel 1.
  await withWarp(
    device,
    {
      controlPoints: controls,
      sourceGrid: POINT_SOURCE_GRID,
      destinationGrid: POINT_DESTINATION_GRID,
      method: 'nearest'
    },
    new Uint32Array(SOURCE_WIDTH * SOURCE_HEIGHT).fill(1),
    async run => {
      expect(await run()).toEqual({values: [sampleSourceSurface(0, 0)], validity: [1]});
    }
  );
});

it('repacks a destination pan using the same fitted source and compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withWarp(
    device,
    {
      controlPoints: IDENTITY_CONTROLS,
      sourceGrid: POINT_SOURCE_GRID,
      destinationGrid: POINT_DESTINATION_GRID,
      method: 'nearest',
      useParameters: true
    },
    new Uint32Array(SOURCE_WIDTH * SOURCE_HEIGHT).fill(1),
    async (run, _writeSourceValidity, writeDestinationAffine) => {
      expect(await run()).toEqual({values: [sampleSourceSurface(0, 0)], validity: [1]});
      writeDestinationAffine([1, 0, 1, 0, 1, 0]);
      expect(await run()).toEqual({values: [sampleSourceSurface(1, 0)], validity: [1]});
    }
  );
});

it.each([
  'propagate',
  'renormalize'
] as const)('preserves the tiny positive outside bilinear tap under %s', async noDataPolicy => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withWarp(
    device,
    {
      controlPoints: IDENTITY_CONTROLS,
      sourceGrid: POINT_SOURCE_GRID,
      destinationGrid: {...POINT_DESTINATION_GRID, affine: [1, 0, -(2 ** -26), 0, 1, 0]},
      noDataPolicy
    },
    new Uint32Array(SOURCE_WIDTH * SOURCE_HEIGHT).fill(1),
    async run => {
      // The tap at column -1 has weight 2^-26. Only renormalize may omit that tap.
      expect(await run()).toEqual(
        noDataPolicy === 'propagate'
          ? {values: [NaN], validity: [0]}
          : {values: [sampleSourceSurface(0, 0)], validity: [1]}
      );
    }
  );
});

it('overwrites nodata and validity on replay, including outside the source footprint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sourceFlags = new Uint32Array(SOURCE_WIDTH * SOURCE_HEIGHT).fill(1);
  sourceFlags[0] = 0;
  const destinationGrid: GPURasterMetadata = {
    width: 3,
    height: 1,
    // Move the output one source pixel left along the sheared image column axis.
    affine: [2, 1, GROUND_ORIGIN_X - 2, -1, -2, GROUND_ORIGIN_Y + 1],
    pixelInterpretation: 'area'
  };
  await withWarp(
    device,
    {
      controlPoints: CONTROL_POINTS,
      sourceGrid: {width: SOURCE_WIDTH, height: SOURCE_HEIGHT, pixelInterpretation: 'area'},
      destinationGrid,
      method: 'nearest'
    },
    sourceFlags,
    async (run, writeSourceValidity) => {
      const initial = await run();
      expect(initial.validity).toEqual([0, 0, 1]);
      expect(initial.values).toEqual([NaN, NaN, sampleSourceSurface(1, 0)]);
      sourceFlags.set([1, 0]);
      writeSourceValidity(sourceFlags);
      const replay = await run();
      expect(replay.validity).toEqual([0, 1, 0]);
      expect(replay.values).toEqual([NaN, sampleSourceSurface(0, 0), NaN]);
    }
  );
});
