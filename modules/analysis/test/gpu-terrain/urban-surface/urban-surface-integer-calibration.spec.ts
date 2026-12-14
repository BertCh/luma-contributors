// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUElementwise} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {addUrbanSurfaceRecipe} from '../../../src/gpu-terrain/urban-surface/index';
import {getGPUPolygonRasterizationParameterValues} from '../../../src/raster-analysis/polygon-rasterization/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

const GRID: GPURasterMetadata = {
  width: 2,
  height: 1,
  affine: [1, 0, 0, 0, -1, 1],
  pixelInterpretation: 'area'
};
// Same signed DEM and calibration as the static inundation one-metre regression.
const ORIGIN = 16_777_216;
const ONE_METRE_DEM = new Int32Array([16_777_217, 16_777_216]);
const NATIVE_NO_DATA = -2;

it.each([
  'buffer',
  'texture'
] as const)('rebases native %s observations for both DEM and optional canopy, with per-cell validity', async storageKind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const resources: {destroy(): void}[] = [];
  let compiled: ReturnType<GPUCommandGraph['compile']> | undefined;
  try {
    const input = <Format extends 'float32' | 'sint32' | 'uint32'>(
      id: string,
      format: Format,
      data: Float32Array | Int32Array | Uint32Array
    ) => {
      const buffer = createInputBuffer(device, data);
      resources.push(buffer);
      return {buffer, view: importGraphBuffer(graph, id, buffer, format)};
    };
    const destination = <Format extends 'float32' | 'uint32'>(
      id: string,
      format: Format,
      length: number
    ) => {
      const buffer = createOutputBuffer(device, length);
      resources.push(buffer);
      return {buffer, view: importGraphBuffer(graph, id, buffer, format)};
    };
    const createNativeSource = (): {
      band: GPURasterBand<'sint32'>;
      write(values: Int32Array): void;
    } => {
      const metadata = {
        id: 'native',
        format: 'sint32' as const,
        scale: 1,
        offset: -ORIGIN,
        noDataValue: NATIVE_NO_DATA
      };
      if (storageKind === 'buffer') {
        const source = input('native-values', 'sint32', ONE_METRE_DEM);
        return {
          band: {...metadata, storage: {kind: 'buffer', values: source.view}},
          write: values => source.buffer.write(values)
        };
      }
      const texture = device.createTexture({
        width: GRID.width,
        height: GRID.height,
        format: 'r32sint',
        usage: Texture.SAMPLE | Texture.COPY_DST
      });
      resources.push(texture);
      texture.writeData(ONE_METRE_DEM);
      const handle = graph.importTexture(
        {
          id: 'native-values',
          width: GRID.width,
          height: GRID.height,
          format: 'r32sint',
          usage: texture.props.usage
        },
        texture
      );
      return {
        band: {...metadata, storage: {kind: 'texture', view: graph.createTextureView(handle)}},
        write: values => texture.writeData(values)
      };
    };
    const native = createNativeSource();
    const flatBand: GPURasterBand<'float32'> = {
      id: 'flat',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: input('flat', 'float32', new Float32Array([10, 10])).view
      }
    };
    const footprints = {
      heightReference: 'ground' as const,
      heights: createTransientView(graph, 'empty-heights', 'float32', 0),
      parameters: input('placement', 'float32', getGPUPolygonRasterizationParameterValues(GRID))
        .view,
      crossingCapacity: 2,
      polygons: {
        positions: createTransientView(graph, 'empty-positions', 'float32x2', 0),
        featureOffsets: input('feature-offsets', 'uint32', new Uint32Array([0])).view,
        polygonOffsets: input('polygon-offsets', 'uint32', new Uint32Array([0])).view,
        ringOffsets: input('ring-offsets', 'uint32', new Uint32Array([0])).view
      }
    };
    const declare = (id: string, elevation: GPURasterBand, canopyHeight?: GPURasterBand) => {
      const values = destination(`${id}-dsm`, 'float32', 2);
      const validity = destination(`${id}-validity`, 'uint32', 2);
      const complete = destination(`${id}-complete`, 'uint32', 1);
      const overflow = destination(`${id}-overflow`, 'uint32', 1);
      const calibration = destination(`${id}-calibration`, 'uint32', 1);
      const result = addUrbanSurfaceRecipe(graph, {
        id,
        grid: GRID,
        elevation,
        canopyHeight,
        footprints,
        output: {
          values: values.view,
          validity: validity.view,
          status: {complete: complete.view, candidateOverflow: overflow.view}
        }
      });
      const stage = canopyHeight ? 'canopy-calibration' : 'elevation-calibration';
      const certificate = result.status.stages.find(entry => entry.stage === stage)?.status
        .complete;
      if (!certificate) throw new Error(`Missing ${stage} certificate`);
      graph.add(
        new GPUElementwise({
          id: `${id}-copy-calibration`,
          operation: 'copy',
          input: certificate,
          output: calibration.view
        })
      );
      return async () => ({
        values: await readFloat32(values.buffer),
        validity: await readUint32(validity.buffer),
        complete: await readUint32(complete.buffer),
        calibrationComplete: await readUint32(calibration.buffer)
      });
    };
    const readGround = declare('integer-ground', native.band);
    const readCanopy = declare('integer-canopy', flatBand, native.band);
    const execution = graph.compile();
    compiled = execution;
    const verify = async (
      ground: number[],
      canopy: number[],
      flags: number[],
      certificate: number
    ) => {
      submitGraph(device, execution);
      expect(await readGround()).toEqual({
        values: ground,
        validity: flags,
        complete: [1],
        calibrationComplete: [certificate]
      });
      expect(await readCanopy()).toEqual({
        values: canopy,
        validity: [1, 1],
        complete: [1],
        calibrationComplete: [certificate]
      });
    };

    await verify([1, 0], [11, 10], [1, 1], 1);
    // -1 is observed but rebases to -16,777,217, just beyond the supported exact range.
    native.write(new Int32Array([-1, ORIGIN]));
    await verify([NaN, 0], [10, 10], [0, 1], 0);
    // The raw sentinel is farther out of range and must be excluded before calibration.
    native.write(new Int32Array([NATIVE_NO_DATA, ORIGIN]));
    await verify([NaN, 0], [10, 10], [0, 1], 1);
    native.write(ONE_METRE_DEM);
    await verify([1, 0], [11, 10], [1, 1], 1);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const resource of resources) resource.destroy();
    }
  }
});
