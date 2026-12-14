// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {createLeases} from '../core/resources';
import type {ResidentOverlay} from '../map/deck/resident';
import type {MapLayer, MapDataset} from './session';
import {waitForToolResult} from './processing/execution';
import {acquireSharedDevice} from './processing/gpu/device';
import {getPreservedFieldSummary} from './processing/gpu/gv-7-precision';
import {activeSettings, getToolIssue, withPrimaryLayer} from './processing/parameters';
import type {ProcessingTool, ToolRun} from './processing/types';

/** A tool produces one float per input row. Publication is a separate, explicit host operation. */
export type ResidentToolOutput = {
  field: string;
  buffer: Buffer;
  scale: {domain: readonly [number, number]; colors: readonly [string, string]};
  publish(values: Float32Array): MapDataset;
  destroy(): void;
};

export type ResidentToolResult = {
  readonly name: string;
  readonly field: string;
  readonly device: Device;
  readonly count: number;
  readonly overlay: ResidentOverlay;
  /** One packed float per selected input row, including NaN for missing values. */
  readonly values: Buffer;
  isCurrent(): boolean;
  /** Read a contiguous window. Row numbers refer to the original input layer. */
  readRows(
    offset: number,
    count: number,
    signal?: AbortSignal
  ): Promise<readonly {row: number; value: number | null}[]>;
  /** Read all values for a serializable layer, history or export. */
  materialize(signal?: AbortSignal): Promise<MapDataset>;
  retain(): () => void;
  destroy(): void;
};

function checkResidentGridRows(layer: MapLayer, rows: readonly number[]) {
  if (layer.summary?.some(entry => entry.label === 'grid') && new Set(rows).size !== rows.length)
    throw new Error('Resident grid columns require distinct source rows.');
}

function exposeResult(
  input: Pick<ToolRun, 'layer' | 'rows'>,
  device: Device,
  output: ResidentToolOutput,
  lifetime: {release?: () => void; signal?: AbortSignal; isCurrent?: () => boolean} = {}
): ResidentToolResult {
  const {buffer, field, scale} = output;
  const {layer, rows} = input;
  const count = rows.length;
  const precision = getPreservedFieldSummary(layer, [field]) ?? [];
  const precisionLabels = new Set(precision.map(entry => entry.label));
  if (!(buffer.usage & Buffer.STORAGE) || !(buffer.usage & Buffer.COPY_SRC))
    throw new Error('Resident results require STORAGE and COPY_SRC buffer usage.');
  if (buffer.device !== device || buffer.destroyed || buffer.byteLength !== count * 4)
    throw new Error('Expected one GPU result per input row on the analysis device.');
  const features =
    count === layer.count && rows.every((row, index) => row === index)
      ? layer.features
      : rows.map(row => layer.features[row]);
  let retired = false;
  const leases = createLeases('Workspace result', () => {
    retired = true;
    try {
      output.destroy();
    } finally {
      lifetime.release?.();
    }
  });
  let destroyed = false;
  function isCurrent() {
    return (
      !retired &&
      !lifetime.signal?.aborted &&
      !device.isLost &&
      !buffer.destroyed &&
      (lifetime.isCurrent?.() ?? true)
    );
  }
  function check(signal?: AbortSignal) {
    signal?.throwIfAborted();
    lifetime.signal?.throwIfAborted();
    if (!isCurrent()) throw new Error('The GPU result is no longer available.');
  }
  function retain() {
    check();
    return leases.retain();
  }
  async function read(offset: number, length: number, signal?: AbortSignal) {
    check(signal);
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(length) ||
      offset < 0 ||
      length < 0 ||
      offset + length > count
    )
      throw new RangeError('Choose a row range within the result.');
    if (!length) return new Float32Array();
    const bytes = await buffer.readAsync(offset * 4, length * 4);
    check(signal);
    if (bytes.byteLength !== length * 4) throw new Error('Incomplete GPU result read.');
    const aligned = bytes.byteOffset % 4 ? new Uint8Array(bytes) : bytes;
    return new Float32Array(aligned.buffer, aligned.byteOffset, length);
  }
  async function withRead<Result>(
    signal: AbortSignal | undefined,
    consume: (readSignal: AbortSignal | undefined) => Promise<Result>
  ) {
    const readSignal =
      signal && lifetime.signal
        ? AbortSignal.any([signal, lifetime.signal])
        : (signal ?? lifetime.signal);
    check(readSignal);
    const release = leases.retain();
    return waitForToolResult(consume(readSignal).finally(release), readSignal);
  }
  check();
  return {
    name: field,
    field,
    count,
    device,
    values: buffer,
    overlay: {
      id: layer.id + '-' + field,
      features,
      style: {...layer.style, field},
      fills: [],
      resident: {format: 'float32', buffer, scale, retain}
    },
    isCurrent,
    readRows(offset, length, signal) {
      return withRead(signal, async readSignal => {
        const values = await read(offset, length, readSignal);
        check(readSignal);
        return Array.from(values, (value, index) => ({
          row: rows[offset + index],
          value: Number.isFinite(value) ? value : null
        }));
      });
    },
    materialize(signal) {
      return withRead(signal, async readSignal => {
        const values = await read(0, count, readSignal);
        check(readSignal);
        const dataset = output.publish(values);
        check(readSignal);
        return {
          ...dataset,
          summary: [
            {label: 'Engine', value: 'WebGPU'},
            ...(dataset.summary ?? []).filter(
              entry => entry.label !== 'Engine' && !precisionLabels.has(entry.label)
            ),
            ...precision
          ]
        };
      });
    },
    retain,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      leases.release();
    }
  };
}

/** Require resident output. Use runTool when a host layer or automatic CPU fallback is needed. */
export async function runResidentTool(
  tool: ProcessingTool,
  run: ToolRun,
  deviceSignal?: AbortSignal
): Promise<ResidentToolResult> {
  run.signal.throwIfAborted();
  const implementation = tool.engines?.WebGPU;
  const execute = implementation?.resident;
  if (run.engine === 'CPU' || !execute)
    throw new Error(tool.name + ' requires a resident WebGPU implementation.');
  const input = withPrimaryLayer({
    ...run,
    rows: [...run.rows],
    values: activeSettings(tool, run.values)
  });
  const issue = getToolIssue(tool, input, input.values);
  if (issue) throw new Error(issue);
  checkResidentGridRows(input.layer, input.rows);
  if (implementation.supports?.(input) === false)
    throw new Error(tool.name + ' does not support these inputs on WebGPU.');
  const lease = run.device
    ? {device: run.device, signal: deviceSignal, release: undefined}
    : await acquireSharedDevice(run.signal);
  const {device} = lease;
  const signal = lease.signal ? AbortSignal.any([run.signal, lease.signal]) : run.signal;
  const pending = (async () => {
    let output: ResidentToolOutput | undefined;
    try {
      signal.throwIfAborted();
      if (device.type !== 'webgpu' || device.isLost)
        throw new Error('Choose a live WebGPU device.');
      output = await execute.call(implementation, {...input, device, signal, engine: 'WebGPU'});
      signal.throwIfAborted();
      if (device.isLost) throw new Error('The GPU device was lost during analysis.');
      return exposeResult(input, device, output, lease);
    } catch (cause) {
      try {
        output?.destroy();
      } finally {
        lease.release?.();
      }
      throw cause;
    }
  })();
  return waitForToolResult(pending, signal, late => late.destroy());
}

/** Bind a row-aligned domain output to existing feature geometry. The producer retains ownership. */
export type ResidentMapColumn = Pick<ResidentToolOutput, 'field' | 'scale'> & {
  values: Buffer;
  retain(): () => void;
  /** Supply the producer's revision check. Omit it to bind the live contents of the buffer. */
  isCurrent?(): boolean;
  /** Row order of the result, defaulting to the whole layer. */
  rows?: readonly number[];
};

export function bindResidentMapColumn(
  layer: MapLayer,
  column: ResidentMapColumn
): ResidentToolResult {
  const {field, values, scale} = column;
  const isCurrent = column.isCurrent?.bind(column);
  if (!field.trim() || layer.keys.includes(field))
    throw new Error('Choose a new field name for the resident column.');
  const rows = column.rows
    ? [...column.rows]
    : Array.from({length: layer.count}, (_, index) => index);
  if (!rows.length || rows.some(row => !Number.isInteger(row) || row < 0 || row >= layer.count))
    throw new Error('Choose rows within the source layer.');
  if (column.rows) checkResidentGridRows(layer, rows);
  const device = values.device;
  if (device.type !== 'webgpu' || device.isLost) throw new Error('Choose a live WebGPU device.');
  if (isCurrent?.() === false) throw new Error('The GPU result is no longer available.');
  const release = column.retain();
  try {
    return exposeResult(
      {layer, rows},
      device,
      {
        field,
        scale,
        buffer: values,
        publish(data) {
          return {
            name: field,
            source: layer.name,
            style: {...layer.style, field},
            features: rows.map((row, index) => {
              const feature = layer.features[row];
              const value = data[index];
              return {
                ...feature,
                properties: {...feature.properties, [field]: Number.isFinite(value) ? value : null}
              };
            })
          };
        },
        destroy: release
      },
      {isCurrent}
    );
  } catch (error) {
    release();
    throw error;
  }
}
