// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, CommandEncoder, Device} from '@luma.gl/core/api';
import type {GPUDataFrameQueryParameters} from '@luma.gl/graph/gpu-dataframe';
import type {GPUSQLQuery} from '@luma.gl/graph/gpu-sql';
import type {GPUMaskProps} from '@luma.gl/graph/gpu-primitives';
import {addSelectionQuery, exposeSelection, type SelectionBuffers} from '../dataframe/selection';
import {
  MAXIMUM_MAP_RANGE_RECTANGLES,
  mapRangeBounds,
  packMapRangeValues,
  type MapRangeSettings
} from './gpu-filter-values';

export type {MapRangeSettings};

export type MapRangeSetup = (
  | {
      /** The query, when supplied, must have the same source order as values. */
      selectionQuery?: GPUSQLQuery;
      /** Values in the order to brush. Numeric threshold equality is based on the stored value. */
      values: ArrayLike<number>;
      /** Optional second column in the same order. */
      secondaryValues?: ArrayLike<number>;
    }
  | {
      /** Use only a SQL predicate without uploading a separate brush column. */
      selectionQuery: GPUSQLQuery;
      rowCount: number;
      values?: never;
      secondaryValues?: never;
    }
) & {
  /** Exclude nulls in this projected column using its Arrow validity vector. */
  selectionField?: string;
  /** Optional original row IDs aligned with the packed values. Defaults to 0…length − 1. */
  rows?: ArrayLike<number>;
  /** Borrowed uint32 validity flags in input order. Keep alive until the last submission. */
  mask?: Buffer;
};

const trustedRows = new WeakSet<ArrayLike<number>>();

/** Register an internal row list whose indices were checked against the source layer. */
export function rememberMapRangeRows(rows: number[]) {
  trustedRows.add(Object.freeze(rows));
}

/**
 * Upload one or two numeric or timestamp columns once. Changing a range writes only crossfilter
 * controls. The uint32 mask stays in packed input order, and the first count entries of
 * rows contain matching original IDs in that order. Outputs are overwritten on reuse.
 * Submit a borrowed encoder before reading, rebinding or retiring the session.
 */
export async function createMapRangeSession(
  device: Device,
  setup: MapRangeSetup,
  signal?: AbortSignal
) {
  signal?.throwIfAborted();
  if (device.type !== 'webgpu' || device.isLost) throw new Error('Map ranges require live WebGPU.');
  const length = setup.values === undefined ? setup.rowCount : setup.values.length;
  const maximum = Math.floor(
    Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / 4
  );
  if (!Number.isInteger(length) || length < 1 || length > maximum)
    throw new Error(`Map ranges require between 1 and ${maximum} values.`);
  if (setup.selectionField !== undefined && !setup.selectionQuery)
    throw new Error('A selectionField requires a selectionQuery.');
  if (setup.rows && setup.rows.length !== length)
    throw new Error('Provide a row ID for every range value.');
  if (setup.secondaryValues && setup.secondaryValues.length !== length)
    throw new Error('Provide a secondary value for every range value.');
  const {rows} = setup;
  const identifiers = new Uint32Array(length);
  if (!rows) {
    for (let index = 0; index < length; index++) identifiers[index] = index;
  } else if (trustedRows.has(rows) || rows instanceof Uint32Array) {
    identifiers.set(rows);
  } else {
    for (let index = 0; index < length; index++) {
      const row = rows[index];
      if (!Number.isInteger(row) || row < 0 || row > 0xffffffff)
        throw new Error('Map range row IDs must be unsigned 32-bit integers.');
      identifiers[index] = row;
    }
  }
  const [
    {defineCommandPipeline},
    {Buffer},
    {createTransientView},
    {GPUCrossfilterSelection},
    {GPUCompaction, GPUMask}
  ] = await Promise.all([
    import('../core/command-graph'),
    import('@luma.gl/core/api'),
    import('@luma.gl/graph/api'),
    import('@luma.gl/graph/gpu-crossfilter'),
    import('@luma.gl/graph/gpu-primitives')
  ]);
  signal?.throwIfAborted();
  const pipeline = defineCommandPipeline<
    MapRangeSetup,
    MapRangeSettings,
    SelectionBuffers,
    GPUDataFrameQueryParameters
  >({
    id: 'map-range',
    build({graph, own}, {values, secondaryValues, mask: validity, selectionQuery}) {
      function bindBuffer(id: string, data: Uint32Array | number) {
        const size = typeof data === 'number' ? data : data.length;
        const usage =
          typeof data === 'number'
            ? Buffer.STORAGE | Buffer.COPY_SRC | Buffer.VERTEX
            : Buffer.STORAGE;
        const byteLength = size * 4;
        const buffer = own(
          device.createBuffer({
            id,
            usage,
            byteLength,
            data: typeof data === 'number' ? undefined : data
          })
        );
        const slot = graph.importBuffer({id, usage, byteLength}, buffer);
        return {
          buffer,
          view: graph.createDataView(slot, {format: 'uint32', length: size})
        };
      }

      const input = bindBuffer('identifiers', identifiers).view;
      const mask = bindBuffer('mask', length);
      const selected = bindBuffer('rows', length);
      const count = bindBuffer('count', 1);

      function uploadColumn(prefix: string, column: ArrayLike<number>) {
        const {upper, lower} = packMapRangeValues(column);
        return {
          x: bindBuffer(prefix + '-upper', upper).view,
          y: bindBuffer(prefix + '-lower', lower).view
        };
      }

      function addRange(prefix: string, column: ReturnType<typeof uploadColumn>) {
        const clauses = Array.from({length: MAXIMUM_MAP_RANGE_RECTANGLES}, (_, part) => {
          const id = prefix + '-' + part;
          const flags = createTransientView(graph, id + '-mask', 'uint32', length);
          const selection = own(
            new GPUCrossfilterSelection(graph, {
              id,
              kind: 'bounds',
              ...column,
              mask: flags
            })
          );
          selection.addToGraph(graph);
          return {flags, selection};
        });
        const matching =
          validity || secondaryValues || selectionQuery
            ? createTransientView(graph, prefix + '-matches', 'uint32', length)
            : mask.view;
        // Keep each union below the guaranteed WebGPU storage binding limit.
        const groups = Array.from({length: 3}, (_, index) => {
          const id = prefix + '-group-' + index;
          const output = createTransientView(graph, id, 'uint32', length);
          graph.add(
            new GPUMask({
              id,
              operation: 'or',
              inputs: clauses.slice(index * 3, (index + 1) * 3).map(clause => clause.flags),
              output
            })
          );
          return output;
        });
        graph.add(
          new GPUMask({id: prefix + '-union', operation: 'or', inputs: groups, output: matching})
        );
        let previous: ReturnType<typeof mapRangeBounds> | undefined;
        return {
          matching,
          bind(bounds?: ReturnType<typeof mapRangeBounds>) {
            clauses.forEach(({selection}, index) => {
              const before = previous?.[index];
              const next = bounds?.[index];
              if (!next) {
                if (before) selection.clear();
              } else if (!before || next.some((value, word) => value !== before[word])) {
                selection.setBounds(next);
              }
            });
            previous = bounds;
          }
        };
      }

      const column = values && uploadColumn('primary', values);
      const primary = column && addRange('primary', column);
      const secondary =
        secondaryValues &&
        addRange(
          'secondary',
          column && secondaryValues === values ? column : uploadColumn('secondary', secondaryValues)
        );
      const inputs: Array<GPUMaskProps['inputs'][number]> = [];
      if (selectionQuery)
        inputs.push(...addSelectionQuery(graph, selectionQuery, length, setup.selectionField));
      if (primary) inputs.push(primary.matching);
      if (secondary) inputs.push(secondary.matching);
      if (validity) {
        if (
          validity.device !== device ||
          validity.destroyed ||
          !(validity.usage & Buffer.STORAGE) ||
          validity.byteLength !== length * 4
        )
          throw new Error('Provide one uint32 validity flag per value on the same WebGPU device.');
        const slot = graph.importBuffer(
          {id: 'validity', usage: Buffer.STORAGE, byteLength: validity.byteLength},
          validity
        );
        inputs.push(graph.createDataView(slot, {format: 'uint32', length}));
      }
      if (!primary || inputs.length > 1) {
        graph.add(
          new GPUMask({
            id: 'valid-range',
            operation: 'and',
            inputs,
            output: mask.view
          })
        );
      }
      graph.add(
        new GPUCompaction({
          input,
          flags: mask.view,
          output: selected.view,
          count: count.view
        })
      );
      return {
        outputs: {
          mask: mask.buffer,
          rows: selected.buffer,
          count: count.buffer
        },
        bind(settings) {
          if (settings.secondary && !secondary)
            throw new Error('Provide a secondary column to filter a second range.');
          if (!primary && (settings.minimum !== undefined || settings.maximum !== undefined))
            throw new Error('Provide a range column before setting bounds.');
          if (settings.parameters && !selectionQuery)
            throw new Error('Provide a selectionQuery before binding SQL parameters.');
          const bounds = primary && mapRangeBounds(settings);
          const other = settings.secondary && mapRangeBounds(settings.secondary);
          primary?.bind(bounds);
          secondary?.bind(other);
          return {parameters: settings.parameters ?? {}};
        }
      };
    }
  });
  const session = await pipeline.create(device, setup);
  if (signal?.aborted) {
    session.destroy();
    signal.throwIfAborted();
  }
  function expose(result: ReturnType<typeof session.run>) {
    return exposeSelection(result.outputs, result, length);
  }
  return {
    run: (settings: MapRangeSettings) => expose(session.run(settings)),
    encode: (encoder: CommandEncoder, settings: MapRangeSettings) =>
      expose(session.encode(encoder, settings)),
    destroy: session.destroy
  };
}
