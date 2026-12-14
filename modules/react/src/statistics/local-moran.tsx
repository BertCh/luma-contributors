// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {usePipeline, type PipelineOptions, type PipelineState} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {toError} from '../core/resources';
import {columnPipeline} from './columns';
import {
  type GlobalSpatialResult,
  type GlobalSpatialSummary,
  globalSpatialStatisticsPipeline
} from './global';
import {acquireContiguityWeights, type ContiguityWeights} from './weights';
import {createMoranSession} from './gpu';
import type {Criterion, MoranInput, MoranResult, MoranRow, PolygonDataset} from './types';

export type ContiguitySetup = {data: PolygonDataset; criterion: Criterion};
export type MoranSetup = ContiguitySetup & {permutations?: number};

export const contiguityPipeline = definePipeline<ContiguitySetup, void, ContiguityWeights>({
  setupKey: ({data, criterion}) => [data, criterion],
  create: (device, {data, criterion}) => acquireContiguityWeights(device, data, criterion)
});

/** Borrow the same row-standardized topology as all mounted Local Moran analyses. */
export function useContiguityWeights(data: PolygonDataset, criterion: Criterion = 'queen') {
  const setup = React.useMemo(() => ({data, criterion}), [data, criterion]);
  return usePipeline(contiguityPipeline, setup, undefined);
}

/** Geometry and contiguity determine the graph. A column is an input to the compiled graph. */
export const localMoranPipeline = definePipeline<MoranSetup, MoranInput, MoranResult>({
  setupKey: ({data, criterion, permutations}) => [data, criterion, permutations ?? 0],
  create: (device, {data, criterion, permutations}) =>
    createMoranSession(device, data, criterion, permutations)
});

export type LocalMoranOptions = PipelineOptions & {
  data: PolygonDataset;
  /** Named dataset column, host array or borrowed storage buffer. Call run() after in-place edits. */
  column: string | MoranInput;
  criterion?: Criterion;
  /** Positive for a seeded, two-sided permutation test. Omit or pass zero for analytic inference. */
  permutations?: number;
};

/** Subscribe once above a set of linked views or independently with the same data and column. */
export function useLocalMoran({
  data,
  column,
  criterion = 'queen',
  permutations = 0,
  ...options
}: LocalMoranOptions) {
  const setup = React.useMemo(
    () => ({data, criterion, permutations}),
    [data, criterion, permutations]
  );
  const values = typeof column === 'string' ? data.columns[column] : column;
  if (typeof column === 'string' && !(values instanceof Float32Array)) {
    throw new Error(`Unknown Local Moran column: ${column}`);
  }
  return usePipeline(localMoranPipeline, setup, values, options);
}

export type LocalMoranProps = LocalMoranOptions & {
  children: (state: PipelineState<MoranResult>) => React.ReactNode;
};

/** Keep the Deck root mounted while waiting for the device and subsequent results. */
export function LocalMoran({children, ...options}: LocalMoranProps) {
  return <>{children(useLocalMoran(options))}</>;
}

type RowSource<Row> = {readRow(index: number): Promise<Row>};
type RowSnapshot<Row> = {
  result: RowSource<Row>;
  index: number;
  row?: Row;
  error?: Error;
};

/** An explicit inspector tap. No reads during camera changes, styling or an empty selection. */
export function useMoranRow(result: MoranResult | undefined, index: number | null) {
  return useAnalysisRow<MoranRow>(result, index);
}

export function useAnalysisRow<Row>(result: RowSource<Row> | undefined, index: number | null) {
  const [snapshot, setSnapshot] = React.useState<RowSnapshot<Row>>();
  React.useEffect(() => {
    if (!result || index === null) return;
    let active = true;
    // Strict Mode can detach an observer before a queued read needs to start.
    queueMicrotask(async () => {
      if (!active) return;
      try {
        const row = await result.readRow(index);
        if (active) setSnapshot({result, index, row});
      } catch (cause) {
        if (active) setSnapshot({result, index, error: toError(cause)});
      }
    });
    return () => {
      active = false;
    };
  }, [result, index]);
  return snapshot && snapshot.result === result && snapshot.index === index ? snapshot : undefined;
}

/** Pin a column across changes to the active analyses. Call run() only after in-place edits. */
export function useResidentColumn(input: MoranInput, count: number, options?: PipelineOptions) {
  return usePipeline(columnPipeline, count, input, options);
}

export type GlobalSpatialStatisticsOptions = PipelineOptions & {
  data: PolygonDataset;
  column: string | MoranInput;
  criterion?: Criterion;
};

/** Subscribe to GPU output. Mount useGlobalSpatialSummary only where CPU numbers are needed. */
export function useGlobalSpatialStatistics({
  data,
  column,
  criterion = 'queen',
  ...options
}: GlobalSpatialStatisticsOptions) {
  const setup = React.useMemo(() => ({data, criterion}), [data, criterion]);
  const values = typeof column === 'string' ? data.columns[column] : column;
  if (typeof column === 'string' && !(values instanceof Float32Array)) {
    throw new Error(`Unknown global statistics column: ${column}`);
  }
  return usePipeline(globalSpatialStatisticsPipeline, setup, values, options);
}

export type GlobalSpatialStatisticsProps = GlobalSpatialStatisticsOptions & {
  children: (state: PipelineState<GlobalSpatialResult>) => React.ReactNode;
};

/** Declarative subscription. Children choose whether to read the summary. */
export function GlobalSpatialStatistics({children, ...options}: GlobalSpatialStatisticsProps) {
  return children(useGlobalSpatialStatistics(options));
}

type SummarySnapshot = {
  result: GlobalSpatialResult;
  summary?: GlobalSpatialSummary;
  error?: Error;
};

/** Opt into a single 96-byte read per result, shared by simultaneous inspectors. */
export function useGlobalSpatialSummary(result: GlobalSpatialResult | undefined) {
  const [snapshot, setSnapshot] = React.useState<SummarySnapshot>();
  React.useEffect(() => {
    if (!result) return;
    let active = true;
    queueMicrotask(async () => {
      if (!active) return;
      try {
        const summary = await result.readSummary();
        if (active) setSnapshot({result, summary});
      } catch (cause) {
        if (active) setSnapshot({result, error: toError(cause)});
      }
    });
    return () => {
      active = false;
    };
  }, [result]);
  return snapshot?.result === result ? snapshot : undefined;
}
