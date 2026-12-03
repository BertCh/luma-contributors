// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {GPUCommandGraph, GPUMask, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUColumnProfile,
  GPU_COLUMN_PROFILE_STATISTIC,
  GPU_COLUMN_PROFILE_STATISTIC_COUNT
} from '@luma-contributors/analysis/dataframe-analysis';

/** Largest column the fused GPU profile accepts: row counts are exact in float32 up to 2^24. */
export const MAXIMUM_GPU_COLUMN_STATISTICS_ROWS = 2 ** 24;
/** Maximum number of individual strided-row copies recorded in one profile. */
export const MAXIMUM_GPU_COLUMN_STATISTICS_STRIDED_ROWS = 65_536;
export const DEFAULT_GPU_COLUMN_STATISTICS_BINS = 20;

/** Exact moments plus an equal-width histogram of one Float32 column, reduced on the GPU. */
export type GPUColumnStatistics = {
  /** Rows in the population (masked-in before null removal). */
  populationRows: number;
  /** Non-null rows. */
  count: number;
  nullCount: number;
  minimum: number;
  maximum: number;
  sum: number;
  mean: number;
  standardDeviation: number;
  sampleVariance: number;
  /** HyperLogLog estimate (about 1.6% standard error at the default precision). */
  distinctEstimate: number;
  /** Equal-width counts between minimum and maximum of the finite values; the last bin is closed. */
  histogram: Uint32Array;
};

export type GPUColumnStatisticsRoute = {supported: true} | {supported: false; reason: string};

const VALUE_BYTE_LENGTH = Float32Array.BYTES_PER_ELEMENT;

type GPUColumnStatisticsPlanProps = {
  format: string | undefined;
  rowCount: number;
  values?: GPUVector;
  validity?: GPUVector<'uint32'>;
  selection?: GPUVector<'uint32'>;
};

type ColumnCopy = {
  sourceBuffer: Buffer;
  sourceOffset: number;
  byteStride: number;
  length: number;
};

type ProfileLayout =
  | {supported: true; copies: ColumnCopy[]}
  | Extract<GPUColumnStatisticsRoute, {supported: false}>;

function hasUnsupportedMaskLayout(chunk: GPUData<'uint32'>): boolean {
  return (
    chunk.byteOffset % VALUE_BYTE_LENGTH !== 0 ||
    chunk.byteStride !== VALUE_BYTE_LENGTH ||
    chunk.rowByteLength !== VALUE_BYTE_LENGTH
  );
}

function planColumnStatisticsLayout(props: GPUColumnStatisticsPlanProps): ProfileLayout {
  const {format, rowCount, values} = props;
  if (format !== 'float32')
    return {
      supported: false,
      reason: 'GPU statistics reduce Float32 columns; this column format uses the bounded CPU path.'
    };
  if (rowCount < 1) return {supported: false, reason: 'The table has no rows.'};
  if (rowCount > MAXIMUM_GPU_COLUMN_STATISTICS_ROWS)
    return {
      supported: false,
      reason: 'GPU statistics support at most 16,777,216 rows; narrow the selection.'
    };

  for (const [label, mask] of [
    ['validity', props.validity],
    ['selection', props.selection]
  ] as const) {
    if (!mask) continue;
    if (mask.data.some(chunk => chunk.length > 0 && hasUnsupportedMaskLayout(chunk)))
      return {
        supported: false,
        reason: `GPU statistics ${label} mask must be packed and 32-bit-aligned.`
      };
    if (mask.length !== rowCount)
      return {supported: false, reason: `GPU statistics require a ${label} mask for every row.`};
  }

  const attributes = values?.bufferLayout?.attributes ?? [];
  const named = attributes.find(attribute => attribute.attribute === values?.name);
  const scalarAttributes = attributes.filter(attribute => attribute.format === 'float32');
  if (!named && scalarAttributes.length > 1)
    return {
      supported: false,
      reason: 'GPU statistics cannot resolve an ambiguous Float32 attribute.'
    };
  if (named && named.format !== values?.format)
    return {
      supported: false,
      reason: 'GPU statistics require the named attribute to match the column format.'
    };
  const attributeOffset = (named ?? scalarAttributes[0])?.byteOffset ?? 0;
  const copies: ColumnCopy[] = [];
  let stridedRows = 0;
  for (const data of values?.data ?? []) {
    if (!data.length) continue;
    const sourceBuffer = data.buffer instanceof Buffer ? data.buffer : data.buffer.buffer;
    const sourceOffset = data.byteOffset + attributeOffset;
    const byteStride = data.length === 1 ? VALUE_BYTE_LENGTH : data.byteStride;
    if (
      sourceOffset % VALUE_BYTE_LENGTH !== 0 ||
      byteStride < VALUE_BYTE_LENGTH ||
      byteStride % VALUE_BYTE_LENGTH !== 0
    )
      return {
        supported: false,
        reason: 'GPU statistics require 32-bit-aligned Float32 attribute starts and row strides.'
      };
    const sourceEnd = sourceOffset + (data.length - 1) * byteStride + VALUE_BYTE_LENGTH;
    if (sourceOffset < 0 || sourceEnd > sourceBuffer.byteLength)
      return {
        supported: false,
        reason: 'GPU statistics attribute range is outside the source buffer.'
      };
    if (byteStride !== VALUE_BYTE_LENGTH) stridedRows += data.length;
    copies.push({sourceBuffer, sourceOffset, byteStride, length: data.length});
  }
  if (stridedRows > MAXIMUM_GPU_COLUMN_STATISTICS_STRIDED_ROWS)
    return {
      supported: false,
      reason: `GPU statistics limit strided packing to ${MAXIMUM_GPU_COLUMN_STATISTICS_STRIDED_ROWS.toLocaleString('en-US')} rows.`
    };
  return {supported: true, copies};
}

/** Decides, without touching the GPU, whether the fused profile can reduce this column. */
export function planGPUColumnStatistics(
  props: GPUColumnStatisticsPlanProps
): GPUColumnStatisticsRoute {
  const plan = planColumnStatisticsLayout(props);
  return plan.supported ? {supported: true} : plan;
}

/** Bytes the profile needs: packed values, combined mask, and small outputs. */
export function getGPUColumnStatisticsByteLength(rowCount: number, histogramBinCount: number) {
  return (
    rowCount * 8 +
    (GPU_COLUMN_PROFILE_STATISTIC_COUNT + 2 + histogramBinCount) * 4 +
    // hyperloglog registers at the default precision of 12, plus slack for transient buffers
    4096 * 4 +
    1024 * 1024
  );
}

/** Copies chunked vector bytes into one packed buffer (explicit packing, owned by the caller). */
function packVector(
  device: Device,
  encoder: CommandEncoder,
  copies: readonly ColumnCopy[],
  rowCount: number,
  id: string
): Buffer {
  const destination = device.createBuffer({
    id,
    byteLength: Math.max(1, rowCount) * VALUE_BYTE_LENGTH,
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  let offset = 0;
  try {
    for (const {sourceBuffer, sourceOffset, byteStride, length} of copies) {
      const rowsPerCopy = byteStride === VALUE_BYTE_LENGTH ? length : 1;
      const size = rowsPerCopy * VALUE_BYTE_LENGTH;
      for (let row = 0; row < length; row += rowsPerCopy) {
        encoder.copyBufferToBuffer({
          sourceBuffer,
          sourceOffset: sourceOffset + row * byteStride,
          destinationBuffer: destination,
          destinationOffset: offset,
          size
        });
        offset += size;
      }
    }
  } catch (error) {
    destination.destroy();
    throw error;
  }
  return destination;
}

/**
 * One fused GPU profile of a Float32 column. `selection` limits the population; `validity` (zero is
 * null) is folded into the mask, so nulls are counted as population rows minus counted rows.
 * Only the small statistics, count and histogram buffers return to the CPU. The values are packed
 * into one temporary buffer explicitly; source buffers are borrowed and never modified.
 */
export async function readGPUColumnStatistics(props: {
  device: Device;
  values: GPUVector<'float32'>;
  validity?: GPUVector<'uint32'>;
  /** Selected-row mask; omit for the whole table. */
  selection?: GPUVector<'uint32'>;
  /** Population row count (selected count or table rows); used to derive nulls from validity. */
  populationRows: number;
  histogramBinCount?: number;
  isCurrent(): boolean;
  onSubmitted?(): void;
}): Promise<GPUColumnStatistics | null> {
  const {device, values} = props;
  const histogramBinCount = props.histogramBinCount ?? DEFAULT_GPU_COLUMN_STATISTICS_BINS;
  const rowCount = values.data.reduce((total, data) => total + data.length, 0);
  const route = planColumnStatisticsLayout({
    format: values.format,
    rowCount,
    values,
    validity: props.validity,
    selection: props.selection
  });
  if (!route.supported) throw new Error(route.reason);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  let encoder: CommandEncoder | undefined;
  try {
    encoder = device.createCommandEncoder();
    const packed = packVector(device, encoder, route.copies, rowCount, 'column-statistics-values');
    buffers.push(packed);
    const makeOutput = (id: string, length: number) => {
      const buffer = device.createBuffer({
        id,
        byteLength: length * 4,
        usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
      });
      buffers.push(buffer);
      return buffer;
    };
    const graph = new GPUCommandGraph(device, {id: 'kepler-column-statistics'});
    const valueView = graph.importGPUData(
      'values',
      new GPUData({buffer: packed, format: 'float32', length: rowCount, ownsBuffer: false})
    );
    const importMask = (name: string, vector: GPUVector<'uint32'>) => {
      // GPUMask validates empty chunk layouts too. Preserve the topology with an aligned empty view.
      const chunks = vector.data.map(chunk =>
        chunk.length === 0 && hasUnsupportedMaskLayout(chunk)
          ? new GPUData({format: 'uint32', buffer: chunk.buffer, length: 0, ownsBuffer: false})
          : chunk
      );
      return graph.importGPUVector(
        name,
        chunks.every((chunk, index) => chunk === vector.data[index])
          ? vector
          : new GPUVector({
              name: vector.name,
              format: 'uint32',
              type: 'data',
              data: chunks,
              ownsData: false
            })
      );
    };
    const maskInputs = [
      props.selection && importMask('selection', props.selection),
      props.validity && importMask('validity', props.validity)
    ].filter(input => input !== undefined);
    let mask;
    if (maskInputs.length) {
      const maskBuffer = makeOutput('column-statistics-mask', rowCount);
      mask = graph.importGPUData(
        'mask',
        new GPUData({buffer: maskBuffer, format: 'uint32', length: rowCount, ownsBuffer: false})
      );
      graph.add(new GPUMask({id: 'column-statistics-mask', inputs: maskInputs, output: mask}));
    }
    const statisticsBuffer = makeOutput('column-statistics', GPU_COLUMN_PROFILE_STATISTIC_COUNT);
    const countsBuffer = makeOutput('column-statistics-counts', 2);
    const histogramBuffer = makeOutput('column-statistics-histogram', histogramBinCount);
    const importOutput = <Format extends 'float32' | 'uint32'>(
      id: string,
      buffer: Buffer,
      format: Format,
      length: number
    ) => graph.importGPUData(id, new GPUData({buffer, format, length, ownsBuffer: false}));
    graph.add(
      new GPUColumnProfile({
        id: 'column-statistics',
        columns: [{values: valueView}],
        ...(mask ? {mask} : {}),
        histogramBinCount,
        output: {
          statistics: importOutput(
            'statistics',
            statisticsBuffer,
            'float32',
            GPU_COLUMN_PROFILE_STATISTIC_COUNT
          ),
          counts: importOutput('counts', countsBuffer, 'uint32', 2),
          histograms: importOutput('histograms', histogramBuffer, 'uint32', histogramBinCount)
        }
      })
    );
    // Starts every pipeline compile before waiting, instead of compiling them one by one.
    compiled = await graph.compileAsync();
    if (!props.isCurrent()) return null;
    compiled.encode(encoder, {parameters: undefined});
    if (!props.isCurrent()) return null;
    device.submit(encoder.finish());
    props.onSubmitted?.();
    const [statisticsBytes, countsBytes, histogramBytes] = await Promise.all([
      statisticsBuffer.readAsync(0, GPU_COLUMN_PROFILE_STATISTIC_COUNT * 4),
      countsBuffer.readAsync(0, 8),
      histogramBuffer.readAsync(0, histogramBinCount * 4)
    ]);
    if (!props.isCurrent()) return null;
    const statistics = new Float32Array(
      statisticsBytes.buffer,
      statisticsBytes.byteOffset,
      GPU_COLUMN_PROFILE_STATISTIC_COUNT
    );
    const counts = new Uint32Array(countsBytes.buffer, countsBytes.byteOffset, 2);
    const count = counts[0];
    return {
      populationRows: props.populationRows,
      count,
      nullCount: Math.max(0, props.populationRows - count),
      minimum: statistics[GPU_COLUMN_PROFILE_STATISTIC.minimum],
      maximum: statistics[GPU_COLUMN_PROFILE_STATISTIC.maximum],
      sum: statistics[GPU_COLUMN_PROFILE_STATISTIC.sum],
      mean: statistics[GPU_COLUMN_PROFILE_STATISTIC.mean],
      standardDeviation: statistics[GPU_COLUMN_PROFILE_STATISTIC.standardDeviation],
      sampleVariance: statistics[GPU_COLUMN_PROFILE_STATISTIC.sampleVariance],
      distinctEstimate: statistics[GPU_COLUMN_PROFILE_STATISTIC.distinctEstimate],
      histogram: new Uint32Array(histogramBytes.slice().buffer)
    };
  } finally {
    encoder?.destroy();
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}
