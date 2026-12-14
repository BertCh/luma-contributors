// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUContiguityWeights,
  GPUSpatialWeightsTransform
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {destroyResources, type OwnedResource, rollbackResources} from '../core/resources';
import {type Criterion, type PolygonDataset, validatePolygonDataset} from './types';

/** Track only session allocations. Device and borrowed columns stay caller-owned. */
export function allocate(
  device: Device,
  owned: Buffer[],
  id: string,
  source: number | Float32Array | Uint32Array
): Buffer {
  const buffer = device.createBuffer({
    id: `moran-${id}`,
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST | Buffer.VERTEX,
    ...(typeof source === 'number' ? {byteLength: source * 4} : {data: source})
  });
  owned.push(buffer);
  return buffer;
}

export function bind<Format extends 'float32' | 'float32x2' | 'uint32'>(
  graph: GPUCommandGraph,
  buffer: Buffer,
  format: Format
) {
  const {id, byteLength, usage} = buffer;
  return graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
    format,
    length: byteLength / (format === 'float32x2' ? 8 : 4)
  });
}

export function submitMoranCommands(
  device: Device,
  encode: (encoder: CommandEncoder) => void
): void {
  const encoder = device.createCommandEncoder();
  try {
    encode(encoder);
    device.submit(encoder.finish());
  } catch (cause) {
    rollbackResources('Statistics commands', [encoder], cause, 'submission');
  }
}

/** Gather one word per column with one submission and one mapping, independent of table size. */
export async function readScalars(device: Device, buffers: Buffer[], index: number) {
  const staging = device.createBuffer({
    byteLength: 4 * buffers.length,
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  let scalars: DataView;
  try {
    submitMoranCommands(device, encoder => {
      buffers.forEach((sourceBuffer, column) =>
        encoder.copyBufferToBuffer({
          sourceBuffer,
          sourceOffset: 4 * index,
          destinationBuffer: staging,
          destinationOffset: 4 * column,
          size: 4
        })
      );
    });
    const bytes = await staging.readAsync();
    scalars = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  } catch (cause) {
    rollbackResources('Statistics scalars', [staging], cause, 'readback');
  }
  staging.destroy();
  return scalars;
}

/** Build and row-standardize once. Geometry and sort scratch can be retired after this pass. */
export async function buildWeights(
  device: Device,
  owned: Buffer[],
  data: PolygonDataset,
  criterion: Criterion
) {
  if (device.type !== 'webgpu') throw new Error('Contiguity weights require WebGPU');
  validatePolygonDataset(data);
  const temporary: Buffer[] = [];
  const {count, vertices, ringOffsets, polygonOffsets, featureOffsets} = data;
  if (count < 1) throw new Error('Contiguity weights require a nonempty packed polygon dataset');

  const graph = new GPUCommandGraph(device, {id: 'moran-contiguity'});
  let graphResource: OwnedResource = graph;
  const upload = (name: string, values: Float32Array | Uint32Array) =>
    allocate(device, temporary, name, values);
  // Reserve room for irregular boundaries and duplicated pairs along shared edges. Refuse
  // truncated results even when candidate loss did not cause a final slot overflow.
  const capacity = Math.max(1, Math.min(count - 1, 24) * count);
  let result;
  try {
    const offsets = allocate(device, owned, 'offsets', count + 1);
    const neighbors = allocate(device, owned, 'neighbors', capacity);
    const weights = allocate(device, owned, 'weights', capacity);
    const overflow = allocate(device, temporary, 'overflow', 1);
    const candidateOverflow = allocate(device, temporary, 'candidate-overflow', 1);
    const contiguity = new GPUContiguityWeights({
      criterion,
      pairCapacity: Math.max(4 * capacity, vertices.length),
      polygons: {
        kind: 'polygons',
        positions: bind(graph, upload('vertices', vertices), 'float32x2'),
        ringOffsets: bind(graph, upload('rings', ringOffsets), 'uint32'),
        polygonOffsets: bind(graph, upload('polygons', polygonOffsets), 'uint32'),
        featureOffsets: bind(graph, upload('features', featureOffsets), 'uint32')
      },
      output: {
        offsets: bind(graph, offsets, 'uint32'),
        neighbors: bind(graph, neighbors, 'uint32'),
        weights: bind(graph, weights, 'float32'),
        status: {
          overflow: bind(graph, overflow, 'uint32'),
          candidateOverflow: bind(graph, candidateOverflow, 'uint32')
        }
      }
    });
    graph.add(contiguity);
    const transform = new GPUSpatialWeightsTransform({
      weights: contiguity.outputWeights,
      operation: 'row'
    });
    graph.add(transform);
    const executable = await graph.compileAsync();
    graphResource = executable;
    submitMoranCommands(device, encoder => executable.encode(encoder, {parameters: undefined}));
    const status = await readScalars(device, [overflow, candidateOverflow], 0);
    if (status.getUint32(4, true)) {
      throw new Error(`Moran candidate pair capacity exceeded (${contiguity.getPairCapacity()})`);
    }
    if (status.getUint32(0, true)) {
      throw new Error(`Moran neighbor capacity exceeded (${capacity})`);
    }
    result = {offsets, neighbors, weights, information: transform.outputWeights.information};
  } catch (cause) {
    rollbackResources('Contiguity weights', [...temporary, graphResource], cause);
  }
  destroyResources('Contiguity weights', [...temporary, graphResource]);
  return result;
}
