// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {createTransientView, GPUCommandGraph, type GPUGraphDataView} from '@luma.gl/graph/api';
import {GPUGroupStatistics} from '@luma-contributors/analysis/dataframe-analysis';
import type {MapFeature} from '../../../map/features';
import {allocate, bind, submitMoranCommands} from '../../../statistics/commands';
import type {MapLayer} from '../../session';
import type {ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';
import {checkStatusWord, readUint32Buffer} from './pack';

const MAXIMUM_ROWS = 100_000;
const MAXIMUM_PAIRS = 1_000_000;
const SPATIAL_BYTE_BUDGET = 256 * 1024 ** 2;

type SpatialLimits = Pick<Device['limits'], 'maxBufferSize' | 'maxStorageBufferBindingSize'>;

export function getSpatialRowIssue(operation: string, firstCount: number, secondCount: number) {
  if (Math.max(firstCount, secondCount) > MAXIMUM_ROWS)
    return `${operation} exceeds 100,000 rows per input. Filter the input or choose CPU.`;
  return undefined;
}

export function getPolygonWorkIssue(pointCount: number, polygonCount: number) {
  if (pointCount > MAXIMUM_ROWS)
    return 'Polygon membership exceeds 100,000 point locations. Filter the input or choose CPU.';
  if (pointCount * polygonCount > 25_000_000)
    return 'Polygon membership exceeds 25 million possible point–polygon pairs. Filter the input or choose CPU.';
  return undefined;
}

export function supportsSpatialLimits({engine}: Pick<ToolRun, 'engine'>, issue?: string) {
  // The dispatcher supplies an explicit engine when the caller requested one.
  if (issue && engine === 'WebGPU') throw new RangeError(issue);
  return !issue;
}

export function checkSpatialOutputBudget(
  outputLimits: ToolRun['outputLimits'],
  layer: MapLayer,
  rowCount: number,
  addedFields: number,
  getFeatures: () => Iterable<MapFeature>
) {
  if (!outputLimits || !rowCount) return;
  // Match workflow publication, which counts both the property and column slots.
  const cellCount = (columns: number) => rowCount * (1 + 2 * (columns + addedFields));
  createWorkflowBudget(outputLimits).check(rowCount, cellCount(layer.keys.length), () => {
    const keys = new Set<string>();
    for (const feature of getFeatures()) {
      for (const key of Object.keys(feature.properties)) keys.add(key);
    }
    return cellCount(keys.size);
  });
}

export function checkSpatialBuffer(limits: SpatialLimits, bytes: number, label: string) {
  if (bytes > Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize))
    throw new RangeError(`${label} exceeds the WebGPU device buffer limit. Choose CPU.`);
}

/** Allow room for robust predicates, pair expansion and the grouping/sort scratch. */
export function getSpatialPairLimit(limits: SpatialLimits, geometryBytes: number) {
  const limit = Math.min(
    MAXIMUM_PAIRS,
    Math.floor((SPATIAL_BYTE_BUDGET - geometryBytes) / 224),
    Math.floor(Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) / 32)
  );
  if (limit < 1)
    throw new RangeError('WebGPU polygon or center data exceeds the byte budget. Choose CPU.');
  return limit;
}

export function requireSpatialDevice(device: Device | undefined, operation: string): Device {
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error(`${operation} requires a live WebGPU device.`);
  return device;
}

type SpatialGraph = ReturnType<typeof createSpatialGraph>;

export function createSpatialGraph(device: Device, signal: AbortSignal, id: string) {
  const graph = new GPUCommandGraph(device, {id});
  const owned: Buffer[] = [];
  const outputs: Buffer[] = [];
  let words = 0;
  let compiled: Awaited<ReturnType<typeof graph.compileAsync>> | undefined;

  function upload<Format extends 'uint32' | 'float32x2' | 'float32'>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) {
    return bind(graph, allocate(device, owned, name, data), format);
  }

  function output<Format extends 'uint32' | 'float32'>(name: string, format: Format, length = 1) {
    const buffer = allocate(device, owned, name, length);
    outputs.push(buffer);
    const offset = words;
    words += length;
    return {view: bind(graph, buffer, format), offset};
  }

  function scratch(name: string, length = 1) {
    return createTransientView(graph, name, 'uint32', length);
  }

  async function submit() {
    signal.throwIfAborted();
    compiled = await graph.compileAsync();
    signal.throwIfAborted();
    const executable = compiled;
    const staging = device.createBuffer({
      byteLength: words * 4,
      usage: Buffer.MAP_READ | Buffer.COPY_DST
    });
    owned.push(staging);
    submitMoranCommands(device, encoder => {
      executable.encode(encoder, {parameters: undefined});
      let destinationOffset = 0;
      for (const sourceBuffer of outputs) {
        encoder.copyBufferToBuffer({
          sourceBuffer,
          destinationBuffer: staging,
          sourceOffset: 0,
          destinationOffset,
          size: sourceBuffer.byteLength
        });
        destinationOffset += sourceBuffer.byteLength;
      }
    });
    const integers = await readUint32Buffer(staging, signal, words);
    if (device.isLost) throw new Error('The WebGPU device was lost during spatial analysis.');
    const floats = new Float32Array(integers.buffer, integers.byteOffset, words);
    return {integers, floats};
  }

  function destroy() {
    try {
      compiled?.destroy();
    } finally {
      try {
        graph.destroy();
      } finally {
        for (const buffer of owned) buffer.destroy();
      }
    }
  }

  return {graph, upload, output, scratch, submit, destroy};
}

/** Dense groups retain output rows with no pairs. Invalid and unused pair rows have no group. */
export function addSpatialGroups(
  {graph, output, scratch, upload}: SpatialGraph,
  keys: ReturnType<SpatialGraph['scratch']>,
  samples: GPUGraphDataView<'float32'>,
  size: number,
  probabilities?: Float32Array
) {
  const counts = output('group-rows', 'uint32', size);
  const valid = output('valid', 'uint32', size);
  const measures = probabilities
    ? undefined
    : {
        sum: output('sum', 'float32', size),
        mean: output('mean', 'float32', size),
        minimum: output('minimum', 'float32', size),
        maximum: output('maximum', 'float32', size)
      };
  const quantiles = probabilities && output('quantiles', 'float32', size * probabilities.length);
  const loss = output('group-loss', 'uint32');
  graph.add(
    new GPUGroupStatistics({
      keys,
      keyCount: size,
      probabilities: probabilities && upload('probabilities', 'float32', probabilities),
      columns: [
        measures
          ? {
              values: samples,
              statistics: ['count', 'sum', 'mean', 'minimum', 'maximum'],
              output: {
                validCount: valid.view,
                sum: measures.sum.view,
                mean: measures.mean.view,
                minimum: measures.minimum.view,
                maximum: measures.maximum.view
              }
            }
          : {
              values: samples,
              statistics: ['count', 'percentiles'],
              output: {validCount: valid.view, quantiles: quantiles!.view}
            }
      ],
      output: {
        keys: scratch('groups', size),
        rowCount: counts.view,
        status: {count: scratch('group-count'), overflow: loss.view}
      }
    })
  );

  return ({integers, floats}: Awaited<ReturnType<SpatialGraph['submit']>>) => {
    checkStatusWord(integers[loss.offset], 'GPUGroupStatistics');
    return Array.from({length: size}, (_, row) => {
      const count = integers[counts.offset + row];
      const validCount = integers[valid.offset + row];
      const measure = (offset: number) => {
        if (!validCount) return null;
        const value = floats[offset];
        if (!Number.isFinite(value))
          throw new RangeError('A numeric summary exceeds float32 range. Choose CPU.');
        return value;
      };
      if (measures)
        return {
          count,
          validCount,
          sum: measure(measures.sum.offset + row),
          mean: measure(measures.mean.offset + row),
          min: measure(measures.minimum.offset + row),
          max: measure(measures.maximum.offset + row)
        };
      const first = quantiles!.offset + row * probabilities!.length;
      return {
        count,
        validCount,
        lowerQuantile: measure(first),
        median: measure(first + 1),
        upperQuantile: measure(first + 2)
      };
    });
  };
}
