// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getGPUSyntheticRoadSceneShape,
  GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH,
  type GPUSyntheticRoadSceneProps
} from '../../../src/gpu-network/synthetic-scenes/index';

type Format = 'uint32' | 'uint32x2' | 'float32' | 'float32x2';
type Allocate = <ViewFormat extends Format>(
  name: string,
  format: ViewFormat,
  length: number
) => GraphDataView<ViewFormat>;

export function getRoadSceneFixture(
  allocate: Allocate,
  columns = 3,
  rows = 2,
  stepsPerTrack = 7,
  trackCount = 3,
  parameters?: GraphDataView<'uint32'>
): GPUSyntheticRoadSceneProps {
  const {nodeCount, edgeCount, pointCount, traversedEdgeCount} = getGPUSyntheticRoadSceneShape(
    columns,
    rows,
    trackCount,
    stepsPerTrack
  );
  return {
    columns,
    rows,
    stepsPerTrack,
    parameters:
      parameters ?? allocate('parameters', 'uint32', GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH),
    trackIds: allocate('trackIds', 'uint32', trackCount),
    output: {
      topology: {
        offsets: allocate('offsets', 'uint32', nodeCount + 1),
        neighbors: allocate('neighbors', 'uint32', edgeCount),
        weights: allocate('weights', 'float32', edgeCount),
        nodePositions: allocate('nodePositions', 'float32x2', nodeCount)
      },
      positions: allocate('positions', 'float32x2', pointCount),
      cleanPositions: allocate('cleanPositions', 'float32x2', pointCount),
      timestamps: allocate('timestamps', 'float32', pointCount),
      trackOffsets: allocate('trackOffsets', 'uint32', trackCount + 1),
      odPairs: allocate('odPairs', 'uint32x2', trackCount),
      traversedEdges: {
        edges: allocate('edges', 'uint32', traversedEdgeCount),
        counts: allocate('counts', 'uint32', trackCount)
      },
      edgeVolumes: allocate('edgeVolumes', 'uint32', edgeCount),
      status: {complete: allocate('complete', 'uint32', 1)}
    }
  };
}

export const ROAD_SCENE_INTEGER_COLUMNS = [
  'offsets',
  'neighbors',
  'trackOffsets',
  'odPairs',
  'edges',
  'counts',
  'edgeVolumes',
  'complete'
] as const;

export const ROAD_SCENE_FLOAT_COLUMNS = [
  'weights',
  'nodePositions',
  'positions',
  'cleanPositions',
  'timestamps'
] as const;
