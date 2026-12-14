// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata, GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS} from '../../skeleton-network/index';
import {GPU_TILE_SEAM_NEIGHBOR_BITS} from '../../tile-seam-reconciliation/tile-seam-evidence';
import {
  getSeamSegments,
  validateDisjointSeamTiles,
  type SeamSegment,
  type SeamTileLayout
} from '../../tile-seam-reconciliation/tile-seam-layout';
import type {GPURoadExtractionRecipeOutput} from '../road-extraction-recipe';

export const ROAD_ENDPOINT_STITCHING_ID = 'road-endpoint-stitching';
export const ROAD_ENDPOINT_STITCHING_OPERATION = 'GPURoadEndpointStitching';
/** Bounds construction-side layout, tile dispatches and the tile-count scan. */
export const GPU_ROAD_ENDPOINT_STITCHING_MAXIMUM_TILES = 64;
/** Bounds the packed tile-cell attachment table to 4 MiB. */
export const GPU_ROAD_ENDPOINT_STITCHING_MAXIMUM_CELLS = 1048576;
/** Bounds the undirected local and possible seam edge table to 8 MiB per endpoint binding. */
export const GPU_ROAD_ENDPOINT_STITCHING_MAXIMUM_EDGES = 1048576;
/** Missing attachment or grade sentinel. */
const MISSING = 0xffffffff;
/** Skeleton arc sides are numbered clockwise from north. */
const SKELETON_SIDE_BY_SEAM_DIRECTION: Readonly<Record<number, number>> = {
  [GPU_TILE_SEAM_NEIGHBOR_BITS.east]: 2,
  [GPU_TILE_SEAM_NEIGHBOR_BITS.southeast]: 3,
  [GPU_TILE_SEAM_NEIGHBOR_BITS.south]: 4,
  [GPU_TILE_SEAM_NEIGHBOR_BITS.southwest]: 5
};

type RoadStitchingMask = {values: GraphDataView<'uint32'>; validity?: GraphDataView<'uint32'>};

type RoadSkeleton = GPURoadExtractionRecipeOutput['skeleton'];
type RoadNodeInputs = Pick<RoadSkeleton['nodes'], 'positions'> & {
  status: Pick<RoadSkeleton['nodes']['status'], 'count'>;
};
type RoadEdgeInputs = Pick<
  RoadSkeleton['edges'],
  'endpoints' | 'lengths' | 'sourceFeatureRows' | 'endAttachmentCells'
> & {
  status: Pick<RoadSkeleton['edges']['status'], 'count'>;
};

/** One halo-free extraction on the common raster lattice, with an optional explicit grade. */
export type GPURoadEndpointStitchingTile = {
  /** Half-open global bounds [minimumColumn, minimumRow, maximumColumn, maximumRow]. */
  pixelBounds: GPURasterPixelBounds;
  /** Whole-tile grade identifier, default zero. Separate overlapping grades before extraction. */
  grade?: number;
  /** The corresponding ports of addRoadExtractionRecipe(...).outputs. */
  network: {
    skeleton: {nodes: RoadNodeInputs; edges: RoadEdgeInputs};
    status: Pick<GPURoadExtractionRecipeOutput['status'], 'complete' | 'overflow'>;
    /** Binary cell evidence from the recipe, including cells in the interiors of local traces. */
    stitchingMask?: RoadStitchingMask;
  };
  /**
   * Optional authoritative tile-local cell-to-node map, one uint32 per tile cell. At border cells,
   * 0xffffffff means no attachment; a live local node row allows stitching at that cell. Use this
   * to supply isolated nodes, additional attachment cells or to mask unwanted connections.
   * Interior entries are ignored. An explicit map selects direct linking for its seam component.
   * Otherwise use recipe masks to retrace the component. Direct linking without maps at both
   * ends publishes a partial result based on the available skeleton endpoint attachments.
   */
  attachmentNodes?: GraphDataView<'uint32'>;
};

export type GPURoadEndpointStitchingCapacity = {
  /** Node rows, including one possible node per cell of each retraced component window. */
  nodeCapacity: number;
  /** Local and retraced undirected edges, plus possible direct seam links. */
  edgeCapacity: number;
};

export type RoadStitchingTilePlan = SeamTileLayout &
  GPURoadEndpointStitchingTile & {
    edgeOffset: number;
  };

type RoadStitchingSeam = SeamSegment & {
  firstTile: RoadStitchingTilePlan;
  secondTile: RoadStitchingTilePlan;
  side: number;
};

export type RoadRetraceGroup = {
  tileIndex: number;
  pixelBounds: GPURasterPixelBounds;
  width: number;
  height: number;
  tiles: readonly RoadStitchingTilePlan[];
  edgeOffset: number;
};

export type RoadEndpointStitchingLayout = GPURoadEndpointStitchingCapacity & {
  tiles: RoadStitchingTilePlan[];
  sourceTileCount: number;
  retraceGroups: RoadRetraceGroup[];
  seams: RoadStitchingSeam[];
  inputAttachmentCoverageIncomplete: boolean;
  cellCount: number;
  inputs: Record<string, GraphDataView>;
};

/** Returns the exact caller-owned CSR capacity for this grid and tile set. */
export function getGPURoadEndpointStitchingCapacity(
  grid: Pick<GPURasterMetadata, 'width' | 'height'>,
  tiles: readonly GPURoadEndpointStitchingTile[]
): GPURoadEndpointStitchingCapacity {
  const {nodeCapacity, edgeCapacity} = planRoadEndpointStitching(
    ROAD_ENDPOINT_STITCHING_ID,
    grid,
    tiles
  );
  return {nodeCapacity, edgeCapacity};
}

export function planRoadEndpointStitching(
  id: string,
  grid: Pick<GPURasterMetadata, 'width' | 'height'>,
  tiles: readonly GPURoadEndpointStitchingTile[]
): RoadEndpointStitchingLayout {
  validateCapacity(id, 'grid.width', grid.width, 1, MISSING);
  validateCapacity(id, 'grid.height', grid.height, 1, MISSING);
  validateCapacity(id, 'grid cells', grid.width * grid.height, 1, MISSING);
  validateRequirement(id, Array.isArray(tiles), 'tiles must be an array of tile cores');
  validateCapacity(id, 'tiles.length', tiles.length, 1, GPU_ROAD_ENDPOINT_STITCHING_MAXIMUM_TILES);

  const identity = {id, contributor: ROAD_ENDPOINT_STITCHING_ID};
  const gradeTiles = new Map<number, RoadStitchingTilePlan[]>();
  const inputs: Record<string, GraphDataView> = {};
  let cellCount = 0;
  const tileList: readonly GPURoadEndpointStitchingTile[] = [...tiles];
  const plannedTiles = tileList.map((tile, tileIndex): RoadStitchingTilePlan => {
    const path = `tiles[${tileIndex}]`;
    validateRequirement(id, tile != null, `${path} must describe a road tile core`);
    const captured = captureConstructionFields(tile, [
      'pixelBounds',
      'grade',
      'network',
      'attachmentNodes'
    ]);
    const {attachmentNodes} = captured;
    const grade = captured.grade ?? 0;
    validateCapacity(id, `${path}.grade`, grade, 0, MISSING - 1);
    const pixelBounds = captureRoadTileBounds(id, path, captured.pixelBounds, grid);
    const [minimumColumn, minimumRow, maximumColumn, maximumRow] = pixelBounds;
    const width = maximumColumn - minimumColumn;
    const height = maximumRow - minimumRow;
    const length = width * height;

    const network = captureRoadNetwork(id, path, captured.network);
    const {
      skeleton: {nodes, edges},
      stitchingMask
    } = network;
    for (const [name, view, format, rowCount] of [
      ['network.skeleton.nodes.positions', nodes.positions, 'float32x2', undefined],
      ['network.skeleton.nodes.status.count', nodes.status.count, 'uint32', 1],
      ['network.skeleton.edges.endpoints', edges.endpoints, 'uint32x2', undefined],
      ['network.skeleton.edges.lengths', edges.lengths, 'float32', undefined],
      ['network.skeleton.edges.sourceFeatureRows', edges.sourceFeatureRows, 'uint32', undefined],
      ['network.skeleton.edges.endAttachmentCells', edges.endAttachmentCells, 'uint32', undefined],
      ['network.skeleton.edges.status.count', edges.status.count, 'uint32', 1],
      ['network.status.complete', network.status.complete, 'uint32', 1],
      ['network.status.overflow', network.status.overflow, 'uint32', 1],
      ...(stitchingMask
        ? [['network.stitchingMask.values', stitchingMask.values, 'uint32', length] as const]
        : []),
      ...(stitchingMask?.validity === undefined
        ? []
        : [['network.stitchingMask.validity', stitchingMask.validity, 'uint32', length] as const]),
      ...(attachmentNodes === undefined
        ? []
        : [['attachmentNodes', attachmentNodes, 'uint32', length] as const])
    ] as const) {
      const viewPath = `${path}.${name}`;
      validateSinglePackedView(view, [format], identity, viewPath);
      if (rowCount !== undefined) validateViewLength(id, viewPath, view, rowCount);
      inputs[viewPath] = view;
    }
    const edgeLength = edges.endpoints.length;
    validateCapacity(
      id,
      `${path}.network.skeleton.nodes.positions.length`,
      nodes.positions.length,
      1,
      length
    );
    validateCapacity(
      id,
      `${path}.network.skeleton.edges.endpoints.length`,
      edgeLength,
      1,
      4 * length
    );
    for (const [name, view] of [
      ['lengths', edges.lengths],
      ['sourceFeatureRows', edges.sourceFeatureRows],
      ['endAttachmentCells', edges.endAttachmentCells]
    ] as const) {
      validateViewLength(id, `${path}.network.skeleton.edges.${name}`, view, edgeLength);
    }
    const planned = {
      tileIndex,
      pixelBounds,
      width,
      height,
      cellOffset: cellCount,
      edgeOffset: 0,
      grade,
      network,
      attachmentNodes
    };
    cellCount += length;
    validateCapacity(
      id,
      'tiles cell count',
      cellCount,
      1,
      GPU_ROAD_ENDPOINT_STITCHING_MAXIMUM_CELLS
    );
    const group = gradeTiles.get(grade) ?? [];
    group.push(planned);
    gradeTiles.set(grade, group);
    return planned;
  });

  const candidates: RoadStitchingSeam[] = [];
  const components = plannedTiles.map(tile => [tile]);
  for (const group of gradeTiles.values()) {
    validateDisjointSeamTiles(id, group);
    for (const seam of getSeamSegments(group, 8)) {
      const firstTile = plannedTiles[seam.firstTileIndex];
      const secondTile = plannedTiles[seam.secondTileIndex];
      const side = SKELETON_SIDE_BY_SEAM_DIRECTION[seam.directionBit];
      candidates.push({...seam, firstTile, secondTile, side});
      const firstComponent = components[seam.firstTileIndex];
      const secondComponent = components[seam.secondTileIndex];
      if (firstComponent !== secondComponent) {
        firstComponent.push(...secondComponent);
        for (const tile of secondComponent) components[tile.tileIndex] = firstComponent;
      }
    }
  }
  const retracedTiles = new Set<RoadStitchingTilePlan>();
  const retraceGroups: RoadRetraceGroup[] = [];
  let nodeCapacity = 0;
  let edgeCapacity = 0;
  for (const group of new Set(components)) {
    if (
      group.length < 2 ||
      !group.every(tile => tile.network.stitchingMask && !tile.attachmentNodes)
    ) {
      continue;
    }
    const pixelBounds: GPURasterPixelBounds = [
      Math.min(...group.map(tile => tile.pixelBounds[0])),
      Math.min(...group.map(tile => tile.pixelBounds[1])),
      Math.max(...group.map(tile => tile.pixelBounds[2])),
      Math.max(...group.map(tile => tile.pixelBounds[3]))
    ];
    const width = pixelBounds[2] - pixelBounds[0];
    const height = pixelBounds[3] - pixelBounds[1];
    const tileIndex = Math.min(...group.map(tile => tile.tileIndex));
    const cells = width * height;
    validateCapacity(
      id,
      `tiles[${tileIndex}] retracing window cells`,
      cells,
      1,
      GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS
    );
    retraceGroups.push({
      tileIndex,
      pixelBounds,
      width,
      height,
      tiles: group,
      edgeOffset: edgeCapacity
    });
    for (const tile of group) retracedTiles.add(tile);
    nodeCapacity += cells;
    edgeCapacity += 4 * cells;
  }
  const retainedTiles = plannedTiles.filter(tile => !retracedTiles.has(tile));
  for (const tile of retainedTiles) {
    tile.edgeOffset = edgeCapacity;
    nodeCapacity += tile.network.skeleton.nodes.positions.length;
    edgeCapacity += tile.network.skeleton.edges.endpoints.length;
  }
  const seams = candidates.filter(seam => !retracedTiles.has(seam.firstTile));
  for (const seam of seams) {
    seam.pairOffset = edgeCapacity;
    edgeCapacity += seam.length;
  }
  const inputAttachmentCoverageIncomplete = seams.some(
    seam => !seam.firstTile.attachmentNodes || !seam.secondTile.attachmentNodes
  );
  validateCapacity(
    id,
    'local and seam edge capacity',
    edgeCapacity,
    1,
    GPU_ROAD_ENDPOINT_STITCHING_MAXIMUM_EDGES
  );
  return {
    tiles: retainedTiles,
    sourceTileCount: plannedTiles.length,
    retraceGroups,
    seams,
    inputAttachmentCoverageIncomplete,
    cellCount,
    nodeCapacity,
    edgeCapacity,
    inputs
  };
}

function captureRoadTileBounds(
  id: string,
  path: string,
  bounds: GPURasterPixelBounds,
  grid: Pick<GPURasterMetadata, 'width' | 'height'>
): GPURasterPixelBounds {
  validateRequirement(
    id,
    Array.isArray(bounds) && bounds.length === 4,
    `${path}.pixelBounds must contain four cell coordinates`
  );
  const [minimumColumn, minimumRow, maximumColumn, maximumRow] = bounds;
  validateCapacity(id, `${path}.pixelBounds[0]`, minimumColumn, 0, grid.width - 1);
  validateCapacity(id, `${path}.pixelBounds[1]`, minimumRow, 0, grid.height - 1);
  validateCapacity(id, `${path}.pixelBounds[2]`, maximumColumn, minimumColumn + 1, grid.width);
  validateCapacity(id, `${path}.pixelBounds[3]`, maximumRow, minimumRow + 1, grid.height);
  return [minimumColumn, minimumRow, maximumColumn, maximumRow];
}

function captureRoadNetwork(
  id: string,
  path: string,
  original: GPURoadEndpointStitchingTile['network']
) {
  validateRequirement(id, original != null, `${path}.network must contain skeleton and status`);
  const {skeleton, status, stitchingMask} = captureConstructionFields(original, [
    'skeleton',
    'status',
    'stitchingMask'
  ]);
  validateRequirement(
    id,
    skeleton != null,
    `${path}.network.skeleton must contain nodes and edges`
  );
  validateRequirement(
    id,
    status != null,
    `${path}.network.status must contain complete and overflow`
  );
  const {nodes, edges} = captureConstructionFields(skeleton, ['nodes', 'edges']);
  validateRequirement(
    id,
    nodes != null,
    `${path}.network.skeleton.nodes must contain positions and status`
  );
  validateRequirement(
    id,
    edges != null,
    `${path}.network.skeleton.edges must contain edge views and status`
  );
  const nodeViews = captureConstructionFields(nodes, ['positions', 'status']);
  const edgeViews = captureConstructionFields(edges, [
    'endpoints',
    'lengths',
    'sourceFeatureRows',
    'endAttachmentCells',
    'status'
  ]);
  validateRequirement(
    id,
    nodeViews.status != null,
    `${path}.network.skeleton.nodes.status must contain count`
  );
  validateRequirement(
    id,
    edgeViews.status != null,
    `${path}.network.skeleton.edges.status must contain count`
  );
  return {
    skeleton: {
      nodes: {...nodeViews, status: captureConstructionFields(nodeViews.status, ['count'])},
      edges: {...edgeViews, status: captureConstructionFields(edgeViews.status, ['count'])}
    },
    status: captureConstructionFields(status, ['complete', 'overflow']),
    stitchingMask: stitchingMask && captureConstructionFields(stitchingMask, ['values', 'validity'])
  };
}
