// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {
  GPUDataFrame,
  type GPUDataFrameAggregationValue,
  type GPUDataFrameQueryParameters
} from '@luma.gl/graph/gpu-dataframe';
import {GPUTable} from '@luma.gl/graph/gpu-tables';
import type {GPUCommandGraph, GraphDataView, GraphVectorView} from '@luma.gl/graph/gpu-core';
import {
  getGraphViewChunks,
  GPU_MAXIMUM_COMMAND_NODE_COUNT
} from '@luma-contributors/analysis/analysis-core';
import {MeteredCommandGraph} from '../session/metered-command-graph';
import type {KeplerGroupByProps, KeplerGroupBySettings} from './kepler-group-by';

type MeasureColumn = `measure${number}`;
type DataFrameColumns = {key: 'uint32'} & Record<MeasureColumn, 'float32'>;

// The published dense query uses 256-wide kernels. A source batch has predicate, identity,
// flag normalization, scatter and at most seven scan dispatches under Kepler's 2^26-row cap.
const DATAFRAME_WORKGROUP_SIZE = 256;
const MAXIMUM_DATAFRAME_VISIBILITY_COMMANDS_PER_BATCH = 16;

/** The outer graph declares all edges that cross into the compiled dataframe query. */
export type KeplerGroupByDataFrame = {
  keys: GraphVectorView<'uint32'>;
  columns: ReadonlyMap<
    string,
    {values: GraphVectorView<'float32'>; validity: GraphVectorView<'uint32'>}
  >;
  count: GraphDataView<'uint32'> | undefined;
  measures: ReadonlyMap<number, GraphDataView<'float32'>>;
  byteLength: number;
  addToGraph(): void;
  destroy(): void;
};

/**
 * Delegates extrema and COUNT(*) through the public dense dataframe query. The table borrows
 * staging buffers written by the outer graph, so graph-local inputs and encoding overrides work.
 * Kepler's normalized key has no nullable sidecar: the null slot is an ordinary dense key.
 */
export function createKeplerGroupByDataFrame<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: KeplerGroupByProps,
  settings: KeplerGroupBySettings,
  capacity: number,
  maximumBytes: number
): KeplerGroupByDataFrame | undefined {
  const chunkLengths = getGraphViewChunks(props.key)
    .filter(chunk => chunk.length > 0)
    .map(chunk => chunk.length);
  if (!maximumBytes || !chunkLengths.length) return undefined;

  const definitions: Record<
    string,
    GPUDataFrameAggregationValue<DataFrameColumns, keyof DataFrameColumns>
  > = {};
  const measureNames = new Map<number, string>();
  const columnNames = new Map<string, MeasureColumn>();
  for (const [measureIndex, {column, operation}] of settings.aggregations.entries()) {
    if (operation === 'count') definitions['rowCount'] = 'count';
    if (operation !== 'min' && operation !== 'max') continue;
    // GPUTable requires aligned batches. Keep the primitive's original layout for other inputs.
    const chunks = getGraphViewChunks(props.columns[column].values).filter(chunk => chunk.length);
    if (
      chunks.length !== chunkLengths.length ||
      chunks.some((chunk, index) => chunk.length !== chunkLengths[index])
    )
      continue;
    let name = columnNames.get(column);
    if (!name) {
      name = `measure${columnNames.size}`;
      columnNames.set(column, name);
    }
    const outputName = `result${measureIndex}`;
    definitions[outputName] = operation === 'min' ? {min: name} : {max: name};
    measureNames.set(measureIndex, outputName);
  }
  const definitionCount = Object.keys(definitions).length;
  if (!definitionCount) return undefined;

  const numericColumnCount = columnNames.size;
  const batchCount = chunkLengths.length;
  // Includes staging, selection/indices/count, dense output columns and numeric validity.
  const persistentByteLength =
    4 *
    (props.key.length * (3 + 2 * numericColumnCount) +
      batchCount +
      capacity * (1 + definitionCount + numericColumnCount));
  // Per source row: identity, offsets, normalized flags, up to two words for the sum of
  // all scan levels' block sums and offsets, and two masks per numeric field. Each successive
  // nontrivial scan level at least halves the preceding length. Count and extrema need no
  // extra reduction arrays. Ignore lifetime reuse to bound peak live WebGPU buffer bytes.
  const transientByteLength = 4 * props.key.length * (5 + 2 * numericColumnCount);
  const estimatedByteLength = persistentByteLength + transientByteLength;
  if (estimatedByteLength > maximumBytes) return undefined;

  // Per field per batch: validity intersection, finite mask and accepted-count aggregation.
  // Per group domain: key identity, count clear and normalize per field, and up to two
  // passes (initialize and finalize) per output. The remainder are per-batch aggregations.
  const commandsPerBatch =
    MAXIMUM_DATAFRAME_VISIBILITY_COMMANDS_PER_BATCH + 3 * numericColumnCount + definitionCount;
  const groupCommands = 1 + 2 * numericColumnCount + 2 * definitionCount;
  const commandCount = batchCount * commandsPerBatch + groupCommands;
  if (commandCount > GPU_MAXIMUM_COMMAND_NODE_COUNT) return undefined;
  // Splitting a linear dispatch over the device's dimension limit can add less than one
  // plane of padding. Doubling the rounded-up group count bounds either padded layout.
  const batchWorkgroups = chunkLengths.reduce(
    (total, length) => total + 2 * Math.ceil(length / DATAFRAME_WORKGROUP_SIZE),
    0
  );
  const maximumWorkgroupCount =
    batchWorkgroups * commandsPerBatch +
    2 * Math.ceil(capacity / DATAFRAME_WORKGROUP_SIZE) * groupCommands;

  const buffers = new Set<Buffer>();
  let destroyQuery: (() => void) | undefined;
  let frame: GPUDataFrame<DataFrameColumns> | undefined;
  let table: GPUTable<DataFrameColumns> | undefined;
  const destroy = () => {
    destroyQuery?.();
    destroyQuery = undefined;
    for (const buffer of buffers) buffer.destroy();
    buffers.clear();
  };
  const createVector = <Format extends 'uint32' | 'float32'>(name: string, format: Format) => {
    const data = chunkLengths.map((length, index) => {
      const buffer = graph.device.createBuffer({
        id: `${id}-dataframe-${name}-${index}`,
        byteLength: length * 4,
        usage: Buffer.STORAGE
      });
      buffers.add(buffer);
      return new GPUData({buffer, format, length, ownsBuffer: false});
    });
    return new GPUVector({name, type: 'data', format, data, ownsData: false});
  };

  try {
    const key = createVector('key', 'uint32');
    const vectors: Record<string, GPUVector> = {key};
    const validity: Record<MeasureColumn, GPUVector<'uint32'>> = {};
    const stagedColumns = new Map<
      string,
      {values: GPUVector<'float32'>; validity: GPUVector<'uint32'>}
    >();
    for (const [field, name] of columnNames) {
      const values = createVector(name, 'float32');
      const mask = createVector(`${name}-validity`, 'uint32');
      vectors[name] = values;
      validity[name] = mask;
      stagedColumns.set(field, {values, validity: mask});
    }
    table = new GPUTable<DataFrameColumns>({vectors});
    for (const schema of [table.schema, ...table.batches.map(batch => batch.schema)]) {
      for (const field of schema.fields) field.nullable = field.name !== 'key';
    }
    frame = new GPUDataFrame<DataFrameColumns>({table, validity});
    const queryGraph = new MeteredCommandGraph<GPUDataFrameQueryParameters>(graph.device, {
      id: `${id}-dataframe`
    });
    const compiledQuery = frame
      .groupBy('key', {groupCount: capacity})
      .aggregate(definitions)
      .compile(queryGraph);
    destroyQuery = () => compiledQuery.destroy();

    const queryBuffers = new Set<Buffer>();
    for (const vector of [
      ...Object.values(compiledQuery.table.gpuVectors),
      ...Object.values(compiledQuery.validity),
      compiledQuery.selectionMask,
      compiledQuery.rowIndices,
      compiledQuery.selectedCounts
    ]) {
      for (const data of vector?.data ?? []) {
        queryBuffers.add(data.buffer instanceof Buffer ? data.buffer : data.buffer.buffer);
      }
    }
    const byteLength =
      [...buffers, ...queryBuffers].reduce((total, buffer) => total + buffer.byteLength, 0) +
      queryGraph.transientByteLength;
    if (byteLength > estimatedByteLength)
      throw new Error(`${id} dataframe buffer bytes exceed the pre-admitted bound`);

    const keys = graph.importGPUVector(`${id}-dataframe-keys`, key);
    const columns = new Map(
      Array.from(
        stagedColumns,
        ([field, column], fieldIndex) =>
          [
            field,
            {
              values: graph.importGPUVector(`${id}-dataframe-values-${fieldIndex}`, column.values),
              validity: graph.importGPUVector(
                `${id}-dataframe-validity-${fieldIndex}`,
                column.validity
              )
            }
          ] as const
      )
    );
    const importOutput = <Format extends 'uint32' | 'float32'>(name: string, format: Format) => {
      const {buffer, byteOffset, length} = compiledQuery.table.gpuVectors[name].data[0];
      const handle = graph.importBuffer(
        {id: `${id}-dataframe-${name}`, usage: Buffer.STORAGE, byteLength: buffer.byteLength},
        buffer
      );
      return graph.createDataView(handle, {format, byteOffset, length});
    };
    const count = definitions['rowCount'] ? importOutput('rowCount', 'uint32') : undefined;
    const measures = new Map(
      Array.from(measureNames, ([index, name]) => [index, importOutput(name, 'float32')] as const)
    );
    const reads = [
      ...keys.data,
      ...Array.from(columns.values()).flatMap(column => [
        ...column.values.data,
        ...column.validity.data
      ])
    ];
    const writes = [...(count ? [count] : []), ...measures.values()];
    return {
      keys,
      columns,
      count,
      measures,
      byteLength,
      addToGraph() {
        graph.addCopyPass({
          id: `${id}-dataframe-aggregate`,
          workload: {
            operation: 'GPUDataFrame group-by',
            commandCount,
            maximumWorkgroupCount,
            maximumInvocationCount: maximumWorkgroupCount * DATAFRAME_WORKGROUP_SIZE
          },
          resources: [
            ...reads.map(buffer => ({buffer, usage: 'storage-read' as const})),
            ...writes.map(buffer => ({buffer, usage: 'storage-write' as const}))
          ],
          compile: () => ({
            encode: ({commandEncoder}) => {
              compiledQuery.encode(commandEncoder);
            },
            destroy
          })
        });
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  } finally {
    frame?.destroy();
    table?.destroy();
  }
}
