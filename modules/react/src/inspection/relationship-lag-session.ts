// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {GPUCrossfilterSelection} from '@luma.gl/graph/gpu-crossfilter';
import {GPUMask, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {GPUSpatialLag} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineCommandPipeline} from '../core/command-graph';
import {divideFloat64Units, getFloat64Units} from '../statistics/numeric';
import type {HostSpatialWeights} from '../statistics/spatial-lag';
import {findBrushMask} from './brush-mask';
import {RelationshipLagUnavailable} from './relationship-lag';

const MAXIMUM_EXACT_FLOAT32_INTEGER = 2 ** 24;

function packNumber(value: number) {
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded) || (value !== 0 && Math.abs(rounded) < 2 ** -126))
    throw new RelationshipLagUnavailable(
      'Relationship lag requires normal float32 values or zero.'
    );
  return rounded;
}

/** Validate once before integer conversion. Self edges and duplicates have host CSR semantics. */
function packLag(source: ArrayLike<number>, {offsets, neighbors, weights}: HostSpatialWeights) {
  const count = source.length;
  if (
    offsets.length !== count + 1 ||
    offsets[0] !== 0 ||
    offsets[count] !== neighbors.length ||
    (weights && weights.length !== neighbors.length)
  )
    throw new RangeError('Relationship lag requires matching offsets, neighbors and weights.');
  const packedOffsets = Uint32Array.from(offsets, (offset, index) => {
    if (
      !Number.isInteger(offset) ||
      offset < 0 ||
      offset > neighbors.length ||
      (index && offset < offsets[index - 1])
    )
      throw new RangeError('Relationship lag requires nondecreasing edge offsets.');
    return offset;
  });
  const packedNeighbors = Uint32Array.from(neighbors, row => {
    if (!Number.isInteger(row) || row < 0 || row >= count)
      throw new RangeError('Relationship lag requires valid neighbor indices.');
    return row;
  });
  const packedWeights = weights
    ? Float32Array.from(weights, weight => {
        if (weight < 0) throw new RangeError('Relationship lag weights cannot be negative.');
        const rounded = packNumber(weight);
        if (rounded !== weight)
          throw new RelationshipLagUnavailable(
            'Relationship lag weights must preserve their values at float32 precision.'
          );
        return rounded;
      })
    : new Float32Array(neighbors.length).fill(1);
  let minimum = Infinity;
  let maximum = -Infinity;
  const finite = new Uint32Array(count);
  for (let row = 0; row < count; row++) {
    const value = source[row];
    if (!Number.isFinite(value)) continue;
    finite[row] = 1;
    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);
  }
  // Nearby same-sign observations subtract exactly in double precision. Add the
  // origin back after readback so a midpoint can fall between two float32 values.
  const canCenter =
    (minimum > 0 && minimum * 2 >= maximum) || (maximum < 0 && maximum * 2 <= minimum);
  const origin = canCenter && Number.isFinite(minimum) ? minimum : 0;
  const scratch = new Float32Array(1);
  const bits = new Uint32Array(scratch.buffer);
  function binaryUnit(value: number) {
    if (!value) return Infinity;
    scratch[0] = value;
    const exponent = (bits[0] >>> 23) & 0xff;
    const significand = (bits[0] & 0x7fffff) | 0x800000;
    const lowestBit = 31 - Math.clz32(significand & -significand);
    return 2 ** (exponent - 150 + lowestBit);
  }
  let observationUnit = Infinity;
  const observations = new Float32Array(2 * count);
  for (let row = 0; row < count; row++) {
    if (!finite[row]) continue;
    const relative = source[row] - origin;
    const rounded = packNumber(relative);
    if (rounded !== relative)
      throw new RelationshipLagUnavailable(
        'Distinct observations can coincide at float32 precision.'
      );
    observationUnit = Math.min(observationUnit, binaryUnit(rounded));
    observations[row * 2] = rounded;
    // The second lane sums the weights of the same visible, finite neighbors.
    observations[row * 2 + 1] = 1;
  }
  if (!Number.isFinite(observationUnit)) observationUnit = 1;
  let weightUnit = Infinity;
  for (const weight of packedWeights) weightUnit = Math.min(weightUnit, binaryUnit(weight));
  if (!Number.isFinite(weightUnit)) weightUnit = 1;

  function exactInteger(value: number) {
    if (Math.abs(value) > MAXIMUM_EXACT_FLOAT32_INTEGER)
      throw new RelationshipLagUnavailable(
        'Relationship lag cannot preserve exact weighted sums in float32.'
      );
    return value;
  }
  for (let row = 0; row < count; row++)
    observations[row * 2] = exactInteger(observations[row * 2] / observationUnit);
  for (let edge = 0; edge < packedWeights.length; edge++)
    packedWeights[edge] = exactInteger(packedWeights[edge] / weightUnit);

  // Bound every subset of edges, including all partial sums the GPU may form.
  for (let row = 0; row < count; row++) {
    let weightSum = 0;
    let magnitude = 0;
    for (let edge = packedOffsets[row]; edge < packedOffsets[row + 1]; edge++) {
      const weight = packedWeights[edge];
      weightSum = exactInteger(weightSum + weight);
      magnitude = exactInteger(
        magnitude + weight * Math.abs(observations[packedNeighbors[edge] * 2])
      );
    }
  }
  return {
    packedOffsets,
    packedNeighbors,
    packedWeights,
    observations,
    finite,
    origin,
    observationUnit
  };
}

/** The source and CSR stay resident across requests. Transfer only changed visibility flags. */
export async function createRelationshipLagSession(
  device: Device,
  source: ArrayLike<number>,
  weights: HostSpatialWeights,
  signal?: AbortSignal
) {
  signal?.throwIfAborted();
  const count = source.length;
  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
  if (
    device.type !== 'webgpu' ||
    !count ||
    !weights.neighbors.length ||
    Math.max(2 * count, weights.neighbors.length) * 4 > limit
  )
    throw new RelationshipLagUnavailable(
      'Relationship lag requires nonempty data within WebGPU storage limits.'
    );
  // Establish the immutable input contract before constructing or submitting a graph.
  const {
    packedOffsets,
    packedNeighbors,
    packedWeights,
    observations,
    finite,
    origin,
    observationUnit
  } = packLag(source, weights);
  type Selection = {horizontal: ArrayLike<number>; brush?: Buffer};
  const pipeline = defineCommandPipeline<void, Selection, {result: Buffer; validCount: Buffer}>({
    id: 'relationship-lag',
    build({graph, own}) {
      function storage<Format extends 'float32' | 'uint32'>(
        id: string,
        format: Format,
        data: Float32Array | Uint32Array | number,
        flags = 0
      ) {
        const length = typeof data === 'number' ? data : data.length;
        const byteLength = length * 4;
        const usage = Buffer.STORAGE | flags;
        const buffer = own(
          device.createBuffer({
            id,
            usage,
            byteLength,
            data: typeof data === 'number' ? undefined : data
          })
        );
        const view = graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
          format,
          length
        });
        return {buffer, view};
      }
      const flags = new Uint32Array(count);
      const selection = graph.importBuffer({
        id: 'lag-selection',
        byteLength: flags.byteLength,
        usage: Buffer.STORAGE
      });
      const visibility = own(
        device.createBuffer({
          id: 'lag-visibility',
          usage: Buffer.STORAGE | Buffer.COPY_DST,
          byteLength: flags.byteLength
        })
      );
      const column = storage('lag-observations', 'float32', observations).view;
      const mask = createTransientView(graph, 'lag-mask', 'uint32', count);
      graph.add(
        new GPUMask({
          id: 'lag-valid-observations',
          operation: 'and',
          inputs: [
            graph.createDataView(selection, {format: 'uint32', length: count}),
            storage('lag-finite-observations', 'uint32', finite).view
          ],
          output: mask
        })
      );
      const result = storage('lag-result', 'float32', 2 * count, Buffer.COPY_SRC | Buffer.COPY_DST);
      graph.add(
        new GPUSpatialLag({
          values: column,
          weights: {
            offsets: storage('lag-offsets', 'uint32', packedOffsets).view,
            neighbors: storage('lag-neighbors', 'uint32', packedNeighbors).view,
            weights: storage('lag-weights', 'float32', packedWeights).view
          },
          mask,
          columnCount: 2,
          normalize: false,
          output: result.view
        })
      );
      const validCount = storage('lag-valid-result-count', 'uint32', 1, Buffer.COPY_SRC);
      const flagsForResult = createTransientView(graph, 'lag-valid-results', 'uint32', 2 * count);
      const validResult = own(
        new GPUCrossfilterSelection(graph, {
          id: 'lag-check-results',
          kind: 'range',
          input: result.view,
          mask: flagsForResult
        })
      );
      validResult.setRange([-MAXIMUM_EXACT_FLOAT32_INTEGER, MAXIMUM_EXACT_FLOAT32_INTEGER]);
      validResult.addToGraph(graph);
      graph.add(
        new GPUReduction({
          operation: 'sum',
          input: flagsForResult,
          output: validCount.view
        })
      );
      let initialized = false;
      return {
        outputs: {result: result.buffer, validCount: validCount.buffer},
        bind({horizontal, brush}) {
          if (horizontal.length !== count) throw new RangeError('Visibility mask length changed.');
          if (brush) return {parameters: undefined, buffers: {[selection.id]: brush}};
          let first = initialized ? count : 0;
          let end = initialized ? 0 : count;
          for (let row = 0; row < count; row++) {
            const visible = Number.isFinite(horizontal[row]) ? 1 : 0;
            if (flags[row] !== visible) {
              first = Math.min(first, row);
              end = Math.max(end, row + 1);
              flags[row] = visible;
            }
          }
          if (first < end) {
            initialized = false;
            visibility.write(flags.subarray(first, end), first * 4);
            initialized = true;
          }
          return {parameters: undefined, buffers: {[selection.id]: visibility}};
        }
      };
    }
  });
  const session = await pipeline.create(device);
  if (signal?.aborted) {
    session.destroy();
    signal.throwIfAborted();
  }
  const originUnits = getFloat64Units(origin);
  const stepUnits = getFloat64Units(observationUnit);
  return {
    destroy: session.destroy,
    async read(horizontal: ArrayLike<number>, rows?: readonly number[], signal?: AbortSignal) {
      signal?.throwIfAborted();
      const brush = rows && findBrushMask(device, rows, count);
      const releaseBrush = brush?.retain();
      let frame;
      try {
        frame = session.run({horizontal, brush: brush?.mask});
      } finally {
        releaseBrush?.();
      }
      const release = frame.retain();
      try {
        const status = await frame.outputs.validCount.readAsync();
        signal?.throwIfAborted();
        if (!frame.isCurrent()) throw new Error('The spatial lag result has changed.');
        if (
          status.byteLength !== 4 ||
          new DataView(status.buffer, status.byteOffset, 4).getUint32(0, true) !== 2 * count
        )
          throw new Error('The GPU spatial lag returned an invalid weighted sum.');
        const bytes = await frame.outputs.result.readAsync();
        signal?.throwIfAborted();
        if (!frame.isCurrent() || bytes.byteLength !== 8 * count)
          throw new Error('The spatial lag result has changed.');
        const aligned = bytes.byteOffset % 4 ? new Uint8Array(bytes) : bytes;
        const pairs = new Float32Array(aligned.buffer, aligned.byteOffset, 2 * count);
        const means = new Float64Array(count);
        for (let row = 0; row < count; row++) {
          const sum = pairs[2 * row];
          const weight = pairs[2 * row + 1];
          if (!weight) {
            means[row] = NaN;
          } else if (!origin || sum % weight === 0) {
            means[row] = origin + (sum / weight) * observationUnit;
          } else {
            // Combine the offset and ratio before rounding back to the source precision.
            const denominator = BigInt(weight);
            means[row] = divideFloat64Units(
              originUnits * denominator + BigInt(sum) * stepUnits,
              denominator
            );
          }
        }
        return means;
      } finally {
        release();
      }
    }
  };
}
