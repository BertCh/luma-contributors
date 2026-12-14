// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {usePipeline, type PipelineOptions, type PipelineState} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {createHotSpotSession, type HotSpotResult, type HotSpotRow} from './gpu';
import {useAnalysisRow, type ContiguitySetup} from './local-moran';
import type {Criterion, MoranInput, PolygonDataset} from './types';

export {
  createHotSpotSession,
  type HotSpotResult,
  type HotSpotRow,
  type HotSpotSession
} from './gpu';

export type HotSpotSetup = ContiguitySetup & {permutations?: number};

export const hotSpotPipeline = definePipeline<HotSpotSetup, MoranInput, HotSpotResult>({
  setupKey: ({data, criterion, permutations}) => [data, criterion, permutations ?? 0],
  create: (device, {data, criterion, permutations}) =>
    createHotSpotSession(device, data, criterion, permutations)
});

export type HotSpotOptions = PipelineOptions & {
  data: PolygonDataset;
  /** Named dataset column, packed float32 values or a borrowed STORAGE buffer. */
  column: string | MoranInput;
  criterion?: Criterion;
  /** Positive for a seeded two-sided test on nonnegative data. Zero uses analytic inference. */
  permutations?: number;
};

/**
 * Compute local Getis-Ord Gi* on the GPU. Analytic inference requires four active neighbors.
 * Permutation inference includes rows with a single neighbor. Neither includes islands.
 * Call run() after changing a column in place.
 */
export function useHotSpots({
  data,
  column,
  criterion = 'queen',
  permutations = 0,
  ...options
}: HotSpotOptions) {
  const setup = React.useMemo(
    () => ({data, criterion, permutations}),
    [data, criterion, permutations]
  );
  const values = typeof column === 'string' ? data.columns[column] : column;
  if (typeof column === 'string' && !(values instanceof Float32Array)) {
    throw new Error(`Unknown Getis-Ord Gi* column: ${column}`);
  }
  return usePipeline(hotSpotPipeline, setup, values, options);
}

export type HotSpotsProps = HotSpotOptions & {
  children: (state: PipelineState<HotSpotResult>) => React.ReactNode;
};

export function HotSpots({children, ...options}: HotSpotsProps) {
  return <>{children(useHotSpots(options))}</>;
}

/** Inspect four scalar values only when a row is selected. */
export function useHotSpotRow(result: HotSpotResult | undefined, index: number | null) {
  return useAnalysisRow<HotSpotRow>(result, index);
}
