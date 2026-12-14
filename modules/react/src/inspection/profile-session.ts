// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {
  GPUColumnProfile,
  GPUColumnQuantiles,
  GPU_COLUMN_PROFILE_STATISTIC as FIELD,
  GPU_COLUMN_PROFILE_STATISTIC_COUNT,
  getGPUColumnQuantilesParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineCommandPipeline} from '../core/command-graph';
import {interpolate} from '../statistics/numeric';
import {findBrushMask, validateProfileRows} from './brush-mask';

const QUARTILES = [0.25, 0.5, 0.75];
const PROFILE_LENGTH = GPU_COLUMN_PROFILE_STATISTIC_COUNT;
const READ_BYTES = (PROFILE_LENGTH + 2 * QUARTILES.length) * Float32Array.BYTES_PER_ELEMENT;

type ProfileOutputs = {profile: Buffer; lower: Buffer; higher: Buffer; staging: Buffer};

const pipeline = defineCommandPipeline<Float32Array, Buffer, ProfileOutputs>({
  id: 'linked-inspector',
  build({device, graph, own}, column) {
    function bindFloats(id: string, data: Float32Array | number) {
      const length = typeof data === 'number' ? data : data.length;
      const byteLength = length * 4;
      const usage = Buffer.STORAGE | (typeof data === 'number' ? Buffer.COPY_SRC : 0);
      const buffer = own(
        device.createBuffer({
          id,
          usage,
          byteLength,
          data: typeof data === 'number' ? undefined : data
        })
      );
      const slot = graph.importBuffer({id, byteLength, usage}, buffer);
      return {buffer, view: graph.createDataView(slot, {format: 'float32', length})};
    }
    const values = bindFloats('inspector-values', column).view;
    const selection = graph.importBuffer({
      id: 'inspector-selection',
      byteLength: column.byteLength,
      usage: Buffer.STORAGE
    });
    const mask = graph.createDataView(selection, {format: 'uint32', length: column.length});
    const profile = bindFloats('inspector-profile', PROFILE_LENGTH);
    graph.add(
      new GPUColumnProfile({
        columns: [{values}],
        mask,
        histogramBinCount: 1,
        hyperLogLogPrecision: 4,
        output: {statistics: profile.view}
      })
    );
    // Read the brackets rather than rounded linear quantiles. A half-step between
    // adjacent large float32 values must remain selectable at double precision.
    function brackets(interpolation: 'lower' | 'higher') {
      const id = 'inspector-' + interpolation;
      const parameters = getGPUColumnQuantilesParameterValues({
        quantiles: QUARTILES,
        interpolation
      });
      const result = bindFloats(id + '-values', QUARTILES.length);
      graph.add(
        new GPUColumnQuantiles({
          id,
          values,
          mask,
          quantileCount: QUARTILES.length,
          parameters: bindFloats(id + '-parameters', parameters).view,
          output: {
            quantiles: result.view,
            validCount: createTransientView(graph, id + '-count', 'uint32', 1)
          }
        })
      );
      return result.buffer;
    }
    const lower = brackets('lower');
    const higher = brackets('higher');
    const staging = own(
      device.createBuffer({
        id: 'inspector-summary',
        byteLength: READ_BYTES,
        usage: Buffer.COPY_DST | Buffer.MAP_READ
      })
    );
    return {
      outputs: {profile: profile.buffer, lower, higher, staging},
      bind: buffer => ({parameters: undefined, buffers: {[selection.id]: buffer}})
    };
  }
});

function unpackSummary(data: Float32Array) {
  const count = data[FIELD.count];
  function bracket(index: number) {
    return {
      lower: data[PROFILE_LENGTH + index],
      higher: data[PROFILE_LENGTH + QUARTILES.length + index],
      quarters: ((count - 1) * (index + 1)) % 4
    };
  }
  function quartile(index: number) {
    if (!count) return NaN;
    const {lower, higher, quarters} = bracket(index);
    return interpolate(lower, higher, quarters / 4);
  }
  const firstQuartile = quartile(0);
  const thirdQuartile = quartile(2);
  return {
    count,
    missingCount: data[FIELD.nullCount],
    min: data[FIELD.minimum],
    max: data[FIELD.maximum],
    mean: data[FIELD.mean],
    standardDeviation: data[FIELD.standardDeviation],
    firstQuartile,
    median: quartile(1),
    thirdQuartile,
    interquartileRange: thirdQuartile - firstQuartile,
    quartileBrackets: [bracket(0), bracket(2)] as const
  };
}

/** Fixed graph, one immutable column upload, and a reusable 68-byte mapping for any selection. */
export async function createInspectorSession(
  device: Device,
  column: Float32Array,
  signal?: AbortSignal
) {
  signal?.throwIfAborted();
  const session = await pipeline.create(device, column);
  if (signal?.aborted) {
    session.destroy();
    signal.throwIfAborted();
  }
  let hostMask: Buffer | undefined;
  let flags: Uint32Array | undefined;
  let uploadedRows: readonly number[] | undefined;
  let pending = Promise.resolve();
  let destroyed = false;

  function uploadMask(rows: readonly number[]) {
    if (rows === uploadedRows && hostMask) return hostMask;
    flags ??= new Uint32Array(column.length);
    flags.fill(0);
    for (const row of rows) flags[row] = 1;
    hostMask ??= device.createBuffer({
      id: 'inspector-row-mask',
      usage: Buffer.STORAGE | Buffer.COPY_DST,
      byteLength: flags.byteLength
    });
    uploadedRows = undefined;
    hostMask.write(flags);
    uploadedRows = rows;
    return hostMask;
  }

  async function read(rows: readonly number[], signal: AbortSignal) {
    signal.throwIfAborted();
    if (destroyed || device.isLost) throw new Error('Inspector session unavailable.');
    const brush = findBrushMask(device, rows, column.length);
    const mask = brush?.mask ?? uploadMask(rows);
    const encoder = device.createCommandEncoder();
    const release = brush?.retain();
    let output: ProfileOutputs;
    try {
      output = session.encode(encoder, mask).outputs;
      let destinationOffset = 0;
      for (const sourceBuffer of [output.profile, output.lower, output.higher]) {
        encoder.copyBufferToBuffer({
          sourceBuffer,
          destinationBuffer: output.staging,
          destinationOffset,
          size: sourceBuffer.byteLength
        });
        destinationOffset += sourceBuffer.byteLength;
      }
      device.submit(encoder.finish());
    } catch (error) {
      encoder.destroy();
      throw error;
    } finally {
      release?.();
    }
    const summary = await output.staging.mapAndReadAsync(bytes =>
      unpackSummary(new Float32Array(bytes))
    );
    signal.throwIfAborted();
    if (destroyed || device.isLost || summary.count + summary.missingCount !== rows.length)
      throw new Error('Inspector summary does not match the selected rows.');
    return summary;
  }

  return {
    /** Row selections are immutable snapshots. */
    read(rows: readonly number[], signal: AbortSignal) {
      try {
        signal.throwIfAborted();
        validateProfileRows(rows, column.length);
      } catch (cause) {
        return Promise.reject(cause);
      }
      // Serialize maps and skip superseded brushes before encoding them.
      const result = pending.then(() => read(rows, signal));
      pending = result.then(
        () => {},
        () => {}
      );
      return result;
    },
    async destroy() {
      if (destroyed) return;
      destroyed = true;
      await pending;
      try {
        session.destroy();
      } finally {
        hostMask?.destroy();
      }
    }
  };
}
