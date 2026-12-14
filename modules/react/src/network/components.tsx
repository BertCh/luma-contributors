// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ScatterplotLayer} from '@deck.gl/react/layers';
import type {Buffer} from '@luma.gl/core/api';
import * as React from 'react';
import {getAnalysisLayerId, useRetainedAnalysis} from '../cartography/retained';
import {usePipeline, type PipelineOptions, type PipelineState} from '../core/analysis';
import {
  getNetworkPositions,
  REACHABILITY_EXTENSIONS,
  type ReachabilityStyleProps
} from './extension';
import {
  networkReachabilityPipeline,
  type NetworkReachabilitySetup,
  type NetworkReachabilityResult
} from './gpu';

export type NetworkReachabilityOptions = NetworkReachabilitySetup &
  PipelineOptions & {
    startNode: number;
  };

/** Compute minimum travel costs from the selected origin on the shared WebGPU device. */
export function useNetworkReachability({
  network: {offsets, neighbors, weights},
  startNode,
  maximumIterations,
  ...options
}: NetworkReachabilityOptions) {
  const setup = React.useMemo(
    () => ({network: {offsets, neighbors, weights}, maximumIterations}),
    [offsets, neighbors, weights, maximumIterations]
  );
  return usePipeline(networkReachabilityPipeline, setup, startNode, options);
}

export type NetworkReachabilityProps = NetworkReachabilityOptions & {
  children: (state: PipelineState<NetworkReachabilityResult>) => React.ReactNode;
};

export function NetworkReachability({children, ...options}: NetworkReachabilityProps) {
  return <>{children(useNetworkReachability(options))}</>;
}

export type ReachabilityMapProps = {
  id?: string;
  result: NetworkReachabilityResult;
  /** Packed x,y pairs in CSR node order. GPU inputs must have VERTEX usage. */
  positions: Float32Array | Buffer;
  /** Inclusive display threshold in the same units as edge weights. */
  maximumCost: number;
  /** Radius in pixels. */
  radius?: number;
  onSelect?: (node: number) => void;
};

/** A travel-time point map. Budget changes update the shader uniform only. */
export function ReachabilityMap({
  id,
  result,
  positions,
  maximumCost,
  radius = 4,
  onSelect
}: ReachabilityMapProps) {
  const generatedId = React.useId();
  const {costs, count, startNode, retain} = result;
  const retainForLayer = useRetainedAnalysis(retain);
  const data = React.useMemo(
    () => getNetworkPositions(positions, count, costs),
    [positions, count, costs]
  );
  if (!Number.isFinite(Math.fround(maximumCost)) || Math.fround(maximumCost) <= 0) {
    throw new RangeError('ReachabilityMap maximumCost must be a positive finite float32');
  }
  return (
    <ScatterplotLayer<unknown, ReachabilityStyleProps>
      id={getAnalysisLayerId(id ?? generatedId, 'reachability')}
      data={data}
      getRadius={radius}
      radiusUnits="pixels"
      extensions={REACHABILITY_EXTENSIONS}
      reachability={{nodeCosts: costs, maximumCost, startNode}}
      retainAnalysis={retainForLayer}
      pickable={Boolean(onSelect)}
      onClick={({index}) => {
        if (index >= 0 && index < count) onSelect?.(index);
      }}
    />
  );
}
