// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineCommandPipeline, type CommandPipelineContext} from '../../../core/command-graph';
import {destroyResources, rollbackResources} from '../../../core/resources';
import type {MapDataset} from '../../session';
import type {RasterGrid} from '../raster-grid';
import type {ToolRun} from '../types';
import {submitSurface, surfaceLink} from './surface';

/** Atlas stores measurements as doubles. Reject overflow before it becomes indistinguishable from a gap. */
export function packRasterValues(values: Float32Array | Float64Array) {
  return Float32Array.from(values, value => {
    const rounded = Math.fround(value);
    if (Number.isFinite(value) && !Number.isFinite(rounded))
      throw new Error('Choose CPU or reduce grid values to fit float32 precision.');
    return rounded;
  });
}

export function gridMetadata(layout: RasterGrid) {
  return {
    width: layout.width,
    height: layout.height,
    affine: [layout.spacing[0], 0, layout.origin[0], 0, -layout.spacing[1], layout.origin[1]],
    pixelInterpretation: 'area'
  } as const;
}

export function createRasterStorage(
  {device, graph, own}: CommandPipelineContext,
  grid: GPURasterMetadata,
  prefix = ''
) {
  const cellCount = grid.width * grid.height;
  function storage<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    data?: Float32Array | Uint32Array
  ) {
    id = prefix + id;
    const length = data?.length ?? cellCount;
    const byteLength = length * 4;
    const usage = Buffer.STORAGE | Buffer.COPY_SRC;
    const buffer = own(device.createBuffer({id, byteLength, usage, data}));
    const view = graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
      format,
      length
    });
    return {buffer, view};
  }
  function parameters(id: string, data: Float32Array) {
    return storage(id, 'float32', data).view;
  }
  function temporary(id: string) {
    return createTransientView(graph, prefix + id, 'float32', cellCount);
  }
  return {graph, grid, cellCount, storage, parameters, temporary, prefix};
}

/** Submit the complete calculation before reading only published bands. */
export async function runRasterGraph<Outputs extends object>(
  input: ToolRun,
  id: string,
  grid: RasterGrid,
  build: (storage: ReturnType<typeof createRasterStorage>) => Outputs,
  publish: (outputs: Readonly<Outputs>) => MapDataset | Promise<MapDataset>,
  elevation?: (outputs: Readonly<Outputs>) => Buffer
) {
  input.signal.throwIfAborted();
  if (!input.device) throw new Error('A WebGPU device is required for raster analysis.');
  const pipeline = defineCommandPipeline<void, void, Outputs>({
    id,
    build(context) {
      return {
        outputs: build(createRasterStorage(context, gridMetadata(grid))),
        bind: () => ({parameters: undefined})
      };
    }
  });
  const session = await pipeline.create(input.device);
  const link = input[surfaceLink];
  let dataset: MapDataset;
  try {
    input.signal.throwIfAborted();
    if (
      link &&
      elevation &&
      grid.width >= 3 &&
      grid.height >= 3 &&
      grid.rows.every(row => row >= 0)
    ) {
      const source = await submitSurface(link, input.device, input.signal, encoder => {
        const {outputs, retain} = session.encode(encoder);
        return {outputs, retain, values: elevation(outputs), grid: gridMetadata(grid)};
      });
      dataset = await publish(source.outputs);
    } else {
      dataset = await publish(session.run().outputs);
    }
  } catch (error) {
    if (link) delete link.bands;
    rollbackResources(id, [session], error, 'execution');
  }
  destroyResources(id, [session]);
  return dataset;
}
