// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {GPUSQLQuery} from '@luma.gl/graph/gpu-sql';
import type {GPUDataFrameQueryParameters} from '@luma.gl/graph/gpu-dataframe';
import type {SelectionBuffers, ResidentSelection} from './selection';
import type {GPUGroupStatistic} from '@luma-contributors/analysis/dataframe-analysis';

/** A fixed-shape table. Change the input to rebind columns without recompilation. */
export type DataframeSetup = {
  rowCount: number;
  /** Up to 16 numeric columns, or four with grouped statistics. */
  columnCount: number;
  /** Request profiles alongside grouped statistics. Defaults to 32 for ungrouped tables. */
  histogramBinCount?: number;
  /** Dense group key domain [0, groupCount). A group can be a map feature ID. */
  groupCount?: number;
  /** One set applied to every numeric column. Defaults to mean. */
  statistics?: readonly GPUGroupStatistic[];
  /** Required for the percentiles statistic. */
  percentileCount?: number;
  variance?: 'sample' | 'population';
  /** A borrowed SQL projection in the same physical source order as the input columns. */
  selectionQuery?: GPUSQLQuery;
  /** Exclude nulls in this projected column using its Arrow validity vector. */
  selectionField?: string;
  /** Enable the input mask, with zero excluding a row. */
  masked?: boolean;
  /** Enable filtering by inclusive endpoints on a separate timestamps column. */
  timeWindow?: boolean;
};

export type DataframeInput = {
  /** Override the bound SQL parameter defaults for this encoding. */
  parameters?: GPUDataFrameQueryParameters;
  /** Borrowed storage buffers of packed float32 values. */
  columns: readonly Buffer[];
  /** Packed uint32 IDs. Invalid keys are excluded from groups only. */
  groups?: Buffer;
  /** Packed uint32 selection. Combined with the time window when both are present. */
  mask?: Buffer;
  /** Packed float32 times relative to an application epoch. */
  timestamps?: Buffer;
  /** Inclusive endpoints in timestamp units. Endpoints must round to finite float32 values. */
  window?: readonly [start: number, end: number];
  /** Supply a fraction in [0, 1] at each of the configured percentile positions. */
  probabilities?: readonly number[];
  /** Optional histogram bounds in column order. Undefined means automatic. */
  domains?: readonly (readonly [number, number] | undefined)[];
  /** Increment when a GPU producer writes into the same buffers. */
  revision?: number;
};

export type DataframeGroupColumn = Readonly<Partial<Record<GPUGroupStatistic, Buffer>>>;

export type DataframeOutputs = {
  /** Compact source row indices, accepted count and the source-aligned mask. */
  selection?: SelectionBuffers;
  /** Combined SQL and optional caller/time filters, suitable for downstream contributors. */
  selectionMask?: Buffer;
  /** Numeric column-major buffers. Counts are exact [valid, null] uint32 pairs. */
  profile?: {statistics: Buffer; counts: Buffer; histograms: Buffer; histogramBinCount: number};
  /** Grouped results aligned by dense key. zScore alone is source-aligned. */
  groups?: {
    groupCount: number;
    rowCount: Buffer;
    columns: readonly DataframeGroupColumn[];
    percentileCount: number;
  };
};

export type DataframeProfile = Readonly<{
  count: number;
  nullCount: number;
  minimum: number;
  maximum: number;
  sum: number;
  mean: number;
  variance: number;
  sampleVariance: number;
  standardDeviation: number;
  distinctEstimate: number;
}>;

export type DataframeGroup = Readonly<
  Partial<Record<Exclude<GPUGroupStatistic, 'percentiles' | 'zScore'>, number>> & {
    rowCount: number;
    percentiles?: readonly number[];
  }
>;

export type DataframeResult = Readonly<Omit<DataframeOutputs, 'selection'>> & {
  readonly selection?: ResidentSelection;
  revision: number;
  /** Whether this result can still be inspected, independent of retained storage. */
  isCurrent(): boolean;
  /** Keep owned allocations alive until the returned release function runs. */
  retain(): () => void;
  /** Read 52 bytes of statistics for one column. No histogram download. */
  readProfile(column: number): Promise<DataframeProfile>;
  /** Read one group's requested statistics for a single column. */
  readGroup(group: number, column: number): Promise<DataframeGroup>;
};
