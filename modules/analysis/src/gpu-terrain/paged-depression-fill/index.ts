// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  TERRAIN_DEPRESSION_DEFAULT_TILE_SIZE,
  TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE,
  TerrainPagedDepressionFill
} from './terrain-paged-depression-fill';
export {
  TERRAIN_DEPRESSION_MAXIMUM_PERIMETER_COUNT,
  TERRAIN_DEPRESSION_MAXIMUM_SPILL_EDGE_COUNT
} from './terrain-depression-spill-graph';
export type {
  TerrainPagedDepressionFillOutput,
  TerrainPagedDepressionFillProps,
  TerrainPagedDepressionFillStatus
} from './terrain-paged-depression-fill';
export type {
  TerrainDepressionTile,
  TerrainDepressionTileInput,
  TerrainDepressionTileOutput
} from './terrain-depression-page';

export {TerrainPagedD8Accumulation} from './d8-accumulation/index';
export type {
  TerrainD8AccumulationTileInput,
  TerrainD8AccumulationTileOutput,
  TerrainPagedD8AccumulationOutput,
  TerrainPagedD8AccumulationProps,
  TerrainPagedD8AccumulationStatus
} from './d8-accumulation/index';
