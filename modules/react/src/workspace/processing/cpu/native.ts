// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ProcessingTool} from '../types';

type ToolFamily = () => Promise<readonly ProcessingTool[]>;
const families: Record<string, ToolFamily> = {
  ...group(
    [
      'extract',
      'centers',
      'measure',
      'buffer',
      'grid',
      'rank',
      'standardize',
      'lag',
      'calculate',
      'suitability',
      'nearest',
      'catchment',
      'join',
      'join-areas',
      'count-within-distance',
      'filter',
      'distribution-by-zone',
      'straight-line-catchments',
      'explode',
      'boundaries',
      'merge-layers',
      'join-attributes',
      'dissolve',
      'convex-hull',
      'centroid',
      'interior-point',
      'simplify',
      'check-validity',
      'repair',
      'clip',
      'difference',
      'intersection',
      'select-intersecting',
      'change-of-support',
      'dasymetric-redistribution'
    ],
    async () => (await import('../vector')).vectorTools
  ),
  ...group(
    [
      'density-surface',
      'dbscan',
      'cluster-footprints',
      'hot-spot-map',
      'emerging-hot-spots',
      'period-comparison'
    ],
    async () => (await import('../points')).pointTools
  ),
  ...group(
    [
      'rate-smoothing',
      'excess-risk',
      'contiguity-lag',
      'correlogram',
      'regression',
      'poisson-regression',
      'probit-regression',
      'spatial-regression'
    ],
    async () => (await import('../statistics')).statisticsTools
  ),

  'rasterize-points': async () => [(await import('../raster-local')).rasterizeTool],
  'raster-fill': async () => [(await import('../raster-local')).fillTool],
  'raster-focal': async () => [(await import('../raster-local')).focalTool],
  'raster-patches': async () => [(await import('../raster-local')).patchTool],
  'raster-zones': async () => [(await import('../raster-zones')).zonesTool],
  'raster-change': async () => [(await import('../raster-zones')).changeTool],
  'drainage-network': async () => [(await import('../raster-flow')).drainageTool],
  'stream-reaches': async () => [(await import('../raster-flow')).reachTool],
  'raster-contours': async () => [(await import('../raster-contours')).contourTool],
  ...group(
    [
      'network-junctions',
      'network-route',
      'network-nearest',
      'network-bands',
      'network-catchment',
      'network-disruption'
    ],
    async () => (await import('../network')).networkTools
  ),
  ...group(
    [
      'track-quality',
      'track-paths',
      'track-stops',
      'fleet-dwell',
      'track-resample',
      'h3-aggregate',
      'cell-flow-topology',
      'rolling-window',
      'series-trend'
    ],
    async () => (await import('../motion')).motionTools
  )
};

function group(ids: string[], load: ToolFamily) {
  return Object.fromEntries(ids.map(id => [id, load]));
}

export async function loadNativeCpuTool(id: string) {
  if (!Object.hasOwn(families, id)) return undefined;
  const tools = await families[id]();
  return tools.find(tool => tool.id === id && tool.engine === 'CPU');
}
