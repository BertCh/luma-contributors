// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {
  GPUA5CellAggregation,
  GPUA5PointToCell
} from '@luma-contributors/analysis/geospatial-analysis';
import {usePipeline, type PipelineOptions} from '../core/analysis';
import {defineCommandPipeline, type CommandPipelineResult} from '../core/command-graph';
import {readScalars} from '../statistics/commands';

export type A5AggregationSetup = {
  count: number;
  resolution: number;
  /** Defaults to the input row count so every distinct cell can fit. */
  cellCapacity?: number;
  masked?: boolean;
  withValues?: boolean;
};

export type A5AggregationInput = {
  /** One longitude/latitude pair in WGS84 degrees per point, packed float32. */
  positions: Buffer;
  /** One uint32 per point. Zero excludes a point. */
  mask?: Buffer;
  /** Optional float32 values. Nonfinite values exclude the entire row. */
  values?: Buffer;
  /** Pin a producer while its inputs are bound. */
  retainInput?: () => () => void;
  /** Increment when externally updating the same buffers. */
  revision?: number;
};

export type A5AggregationOptions = Omit<A5AggregationSetup, 'masked' | 'withValues'> &
  A5AggregationInput &
  PipelineOptions;

export type A5AggregationStatus = {
  invalidPositions: number;
  unresolvedPositions: number;
  lookupComplete: boolean;
  count: number;
  requiredCount: number;
  overflow: boolean;
  excludedRows: number;
  aggregationComplete: boolean;
};

export type A5AggregationOutputs = {
  /** Little-endian (low, high) uint32 pairs. Only the first status.count rows are live. */
  cells: Buffer;
  rowCount: Buffer;
  capacity: number;
  sum?: Buffer;
  minimum?: Buffer;
  maximum?: Buffer;
  status: {[Name in keyof A5AggregationStatus]: Buffer};
};

export type A5AggregationResult = CommandPipelineResult<A5AggregationOutputs>;

/** A5 indexing and stable per-cell reduction in one GPU submission. */
export const a5AggregationPipeline = defineCommandPipeline<
  A5AggregationSetup,
  A5AggregationInput,
  A5AggregationOutputs
>({
  id: 'a5-aggregation',
  setupKey: ({count, resolution, cellCapacity, masked, withValues}) => [
    count,
    resolution,
    cellCapacity ?? count,
    Boolean(masked),
    Boolean(withValues)
  ],
  inputKey: ({positions, mask, values, retainInput, revision}) => [
    positions,
    mask,
    values,
    retainInput,
    revision
  ],
  build({device, graph, own}, {count, resolution, cellCapacity = count, masked, withValues}) {
    if (device.type !== 'webgpu') throw new Error('A5 aggregation requires WebGPU');
    const limit = Math.min(1048576, Math.floor(device.limits.maxStorageBufferBindingSize / 8));
    for (const [name, length] of [
      ['count', count],
      ['cellCapacity', cellCapacity]
    ] as const) {
      if (!Number.isSafeInteger(length) || length < 1 || length > limit)
        throw new RangeError(`A5 ${name} must be an integer in [1, ${limit}]`);
    }
    const destinations = new Set<Buffer['handle']>();
    function output<Format extends 'uint32' | 'uint32x2' | 'float32'>(
      name: string,
      format: Format,
      length = 1
    ) {
      const id = 'a5-' + name;
      const byteLength = length * (format === 'uint32x2' ? 8 : 4);
      const usage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.VERTEX;
      const buffer = own(device.createBuffer({id, byteLength, usage}));
      destinations.add(buffer.handle);
      const view = graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
        format,
        length
      });
      return {buffer, view};
    }
    function input<Format extends 'uint32' | 'float32x2' | 'float32'>(id: string, format: Format) {
      const byteLength = count * (format === 'float32x2' ? 8 : 4);
      return graph.createDataView(graph.importBuffer({id, byteLength, usage: Buffer.STORAGE}), {
        format,
        length: count
      });
    }
    const pointCells = createTransientView(graph, 'point-cells', 'uint32x2', count);
    const validity = createTransientView(graph, 'point-validity', 'uint32', count);
    const invalidPositions = output('invalid-positions', 'uint32');
    const unresolvedPositions = output('unresolved-positions', 'uint32');
    const lookupComplete = output('lookup-complete', 'uint32');
    graph.add(
      new GPUA5PointToCell({
        positions: input('positions', 'float32x2'),
        mask: masked ? input('mask', 'uint32') : undefined,
        resolution,
        output: {
          cells: pointCells,
          validity,
          flags: createTransientView(graph, 'point-flags', 'uint32', count),
          status: {
            invalidCount: invalidPositions.view,
            unresolvedCount: unresolvedPositions.view,
            complete: lookupComplete.view
          }
        }
      })
    );
    const cells = output('cells', 'uint32x2', cellCapacity);
    const rowCount = output('row-count', 'uint32', cellCapacity);
    const sum = withValues ? output('sum', 'float32', cellCapacity) : undefined;
    const minimum = withValues ? output('minimum', 'float32', cellCapacity) : undefined;
    const maximum = withValues ? output('maximum', 'float32', cellCapacity) : undefined;
    const cellCount = output('cell-count', 'uint32');
    const requiredCount = output('required-count', 'uint32');
    const overflow = output('overflow', 'uint32');
    const excludedRows = output('excluded-rows', 'uint32');
    const aggregationComplete = output('aggregation-complete', 'uint32');
    graph.add(
      new GPUA5CellAggregation({
        resolution,
        cells: pointCells,
        mask: validity,
        values: withValues ? input('values', 'float32') : undefined,
        cellCapacity,
        output: {
          cells: cells.view,
          rowCount: rowCount.view,
          sum: sum?.view,
          minimum: minimum?.view,
          maximum: maximum?.view,
          status: {
            count: cellCount.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            invalidCount: excludedRows.view,
            complete: aggregationComplete.view
          }
        }
      })
    );
    function check(buffer: Buffer, name: string, length: number) {
      if (
        buffer.destroyed ||
        buffer.device !== device ||
        !(buffer.usage & Buffer.STORAGE) ||
        buffer.byteLength < length ||
        destinations.has(buffer.handle)
      ) {
        throw new Error(
          `A5 ${name} requires non-aliasing live STORAGE on the graph device with at least ${length} bytes`
        );
      }
    }
    let current: A5AggregationInput['retainInput'];
    let release: (() => void) | undefined;
    own({
      destroy() {
        const previous = release;
        release = undefined;
        current = undefined;
        previous?.();
      }
    });
    return {
      outputs: {
        capacity: cellCapacity,
        cells: cells.buffer,
        rowCount: rowCount.buffer,
        sum: sum?.buffer,
        minimum: minimum?.buffer,
        maximum: maximum?.buffer,
        status: {
          invalidPositions: invalidPositions.buffer,
          unresolvedPositions: unresolvedPositions.buffer,
          lookupComplete: lookupComplete.buffer,
          count: cellCount.buffer,
          requiredCount: requiredCount.buffer,
          overflow: overflow.buffer,
          excludedRows: excludedRows.buffer,
          aggregationComplete: aggregationComplete.buffer
        }
      },
      bind({positions, mask, values, retainInput}) {
        if (Boolean(mask) !== Boolean(masked) || Boolean(values) !== Boolean(withValues))
          throw new Error('A5 mask and values must match masked and withValues');
        check(positions, 'positions', count * 8);
        if (mask) check(mask, 'mask', count * 4);
        if (values) check(values, 'values', count * 4);
        if (current !== retainInput) {
          const next = retainInput?.();
          const previous = release;
          release = next;
          current = retainInput;
          previous?.();
        }
        return {
          parameters: undefined,
          buffers: {positions, ...(mask && {mask}), ...(values && {values})}
        };
      }
    };
  }
});

export function useA5Aggregation(options: A5AggregationOptions) {
  const {count, resolution, cellCapacity, mask, values} = options;
  return usePipeline(
    a5AggregationPipeline,
    {count, resolution, cellCapacity, masked: Boolean(mask), withValues: Boolean(values)},
    options,
    options
  );
}

/** An explicit eight-word inspection, independent of the number of input points and cells. */
export async function readA5Status(result: A5AggregationResult): Promise<A5AggregationStatus> {
  function checkCurrent() {
    if (!result.isCurrent()) throw new Error('A5 aggregation result is no longer current');
  }
  checkCurrent();
  const release = result.retain();
  const {status} = result.outputs;
  try {
    const words = await readScalars(
      status.count.device,
      [
        status.invalidPositions,
        status.unresolvedPositions,
        status.lookupComplete,
        status.count,
        status.requiredCount,
        status.overflow,
        status.excludedRows,
        status.aggregationComplete
      ],
      0
    );
    checkCurrent();
    return {
      invalidPositions: words.getUint32(0, true),
      unresolvedPositions: words.getUint32(4, true),
      lookupComplete: Boolean(words.getUint32(8, true)),
      count: words.getUint32(12, true),
      requiredCount: words.getUint32(16, true),
      overflow: Boolean(words.getUint32(20, true)),
      excludedRows: words.getUint32(24, true),
      aggregationComplete: Boolean(words.getUint32(28, true))
    };
  } finally {
    release();
  }
}
