// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../kernels/wgsl-kernel-nodes';
import type {
  GPUDirtyRasterStage,
  GPUDirtyRegionInvalidationOutput,
  GPUDirtyRegionStageOutput
} from './gpu-dirty-region-invalidation';
import {
  DIRTY_REGION_CELLS_PER_TILE,
  DIRTY_REGION_OPERATION,
  GPU_DIRTY_REGION_TILE_SIZE
} from './dirty-region-parameters';

const DIRTY_TILE_BOUNDS_WGSL = /* wgsl */ `
const DIRTY_TILE_SIZE: u32 = ${GPU_DIRTY_REGION_TILE_SIZE}u;

// Convert the exact half-open pixel rectangle to a half-open rectangle of intersecting tiles.
fn getDirtyTileBounds(pixelBounds: vec4<u32>) -> vec4<u32> {
  if (any(pixelBounds.xy >= pixelBounds.zw)) {
    return vec4<u32>(0u);
  }
  let firstTile = pixelBounds.xy / vec2<u32>(DIRTY_TILE_SIZE);
  let lastTile = (pixelBounds.zw - vec2<u32>(1u)) / vec2<u32>(DIRTY_TILE_SIZE);
  return vec4<u32>(firstTile, lastTile + vec2<u32>(1u));
}
`;

const LOAD_DIRTY_BOUNDS_WGSL = /* wgsl */ `
fn loadDirtyBounds() -> vec4<u32> {
  return vec4<u32>(dirtyBounds[dirtyBoundsOffset], dirtyBounds[dirtyBoundsOffset + 1u],
    dirtyBounds[dirtyBoundsOffset + 2u], dirtyBounds[dirtyBoundsOffset + 3u]);
}
`;

export const DIRTY_RASTER_GENERATED_NAMES = [
  'RASTER_WIDTH',
  'RASTER_HEIGHT',
  'DIRTY_TILE_SIZE',
  'getDirtyTileBounds',
  'loadDirtyBounds',
  'recomputeDirtyCell'
] as const;

/** Predeclared functions and types used by the raster entry point and its generated bindings. */
export const DIRTY_RASTER_PREDECLARED_NAMES: ReadonlySet<string> = new Set([
  'any',
  'array',
  'f32',
  'i32',
  'u32',
  'vec2',
  'vec4'
]);

export function createDirtyRegionStageNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    width: number;
    height: number;
    tileColumnCount: number;
    tileCount: number;
    stageIndex: number;
    stageCount: number;
    stage: GPUDirtyRasterStage;
    parameters: GraphDataView<'uint32'>;
    previousBounds?: GraphDataView<'uint32'>;
    output: GPUDirtyRegionStageOutput;
    status: GPUDirtyRegionInvalidationOutput['status'];
  }
) {
  const {
    id,
    width,
    height,
    tileColumnCount,
    tileCount,
    stageIndex,
    stageCount,
    stage,
    parameters,
    previousBounds,
    output,
    status
  } = options;
  const rasterConstants = {RASTER_WIDTH: width, RASTER_HEIGHT: height};
  const rasterOverrides = 'override RASTER_WIDTH: u32;\noverride RASTER_HEIGHT: u32;';
  const plan = createWGSLKernelNode(graph, {
    id: `${id}-bounds`,
    operation: DIRTY_REGION_OPERATION,
    variant: 'dilate-dirty-bounds',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('parameters', parameters),
      ...(previousBounds ? [getWGSLKernelBinding('previousBounds', previousBounds)] : []),
      getWGSLKernelBinding('dirtyBounds', output.pixelBounds, 'read_write'),
      getWGSLKernelBinding('dirtyTileCount', output.status.count, 'read_write'),
      ...(stageIndex === 0
        ? [
            getWGSLKernelBinding('complete', status.complete, 'read_write'),
            getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')
          ]
        : [])
    ],
    declarations: /* wgsl */ `${DIRTY_TILE_BOUNDS_WGSL}
${rasterOverrides}
override STAGE_INDEX: u32;
override STAGE_COUNT: u32;
override INFLUENCE_RADIUS: u32;`,
    constants: {
      ...rasterConstants,
      STAGE_INDEX: stageIndex,
      STAGE_COUNT: stageCount,
      INFLUENCE_RADIUS: stage.radius
    },
    body: /* wgsl */ `
  let firstStage = parameters[parametersOffset + 4u];
  let seed = vec4<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  let validEdit = firstStage < STAGE_COUNT && all(seed.xy <= seed.zw);
  ${
    stageIndex === 0
      ? `complete[completeOffset] = select(0u, 1u, validEdit);
  invalidCount[invalidCountOffset] = select(1u, 0u, validEdit);`
      : ''
  }

  var resultBounds = vec4<u32>(0u);
  if (validEdit && STAGE_INDEX >= firstStage) {
    let rasterExtent = vec2<u32>(RASTER_WIDTH, RASTER_HEIGHT);
    var sourceBounds = vec4<u32>(min(seed.xy, rasterExtent), min(seed.zw, rasterExtent));
    ${
      previousBounds
        ? `if (STAGE_INDEX > firstStage) {
      sourceBounds = vec4<u32>(previousBounds[previousBoundsOffset],
        previousBounds[previousBoundsOffset + 1u], previousBounds[previousBoundsOffset + 2u],
        previousBounds[previousBoundsOffset + 3u]);
    }`
        : ''
    }
    // Empty input stays empty. Unsigned subtraction saturates at the raster origin.
    if (all(sourceBounds.xy < sourceBounds.zw)) {
      let radius = vec2<u32>(INFLUENCE_RADIUS);
      let minimum = sourceBounds.xy - min(sourceBounds.xy, radius);
      let maximum = min(sourceBounds.zw + radius, rasterExtent);
      resultBounds = vec4<u32>(minimum, maximum);
    }
  }
  dirtyBounds[dirtyBoundsOffset] = resultBounds.x;
  dirtyBounds[dirtyBoundsOffset + 1u] = resultBounds.y;
  dirtyBounds[dirtyBoundsOffset + 2u] = resultBounds.z;
  dirtyBounds[dirtyBoundsOffset + 3u] = resultBounds.w;
  let tileBounds = getDirtyTileBounds(resultBounds);
  let tileExtent = tileBounds.zw - tileBounds.xy;
  dirtyTileCount[dirtyTileCountOffset] = tileExtent.x * tileExtent.y;`
  });
  const mask = createWGSLKernelNode(graph, {
    id: `${id}-mask`,
    operation: DIRTY_REGION_OPERATION,
    variant: 'publish-dirty-tile-mask',
    invocationCount: tileCount,
    bindings: [
      getWGSLKernelBinding('dirtyBounds', output.pixelBounds),
      getWGSLKernelBinding('tileMask', output.tileMask, 'read_write')
    ],
    declarations: /* wgsl */ `${DIRTY_TILE_BOUNDS_WGSL}
${LOAD_DIRTY_BOUNDS_WGSL}
override TILE_COLUMN_COUNT: u32;`,
    constants: {TILE_COLUMN_COUNT: tileColumnCount},
    body: /* wgsl */ `
  let tileBounds = getDirtyTileBounds(loadDirtyBounds());
  let tile = vec2<u32>(index % TILE_COLUMN_COUNT, index / TILE_COLUMN_COUNT);
  tileMask[tileMaskOffset + index] = select(0u, 1u,
    all(tile >= tileBounds.xy) && all(tile < tileBounds.zw));`
  });
  // A single rectangle already defines a dense row-major list of workgroups. Its area is
  // the exact active count, so writing or scanning a second list would duplicate the rectangle.
  const dispatch = createWGSLActiveCountDispatch(graph, {
    id: `${id}-dispatch`,
    operation: DIRTY_REGION_OPERATION,
    count: output.status.count,
    maximumItemCount: tileCount,
    workgroupSize: DIRTY_REGION_CELLS_PER_TILE,
    invocationsPerItem: DIRTY_REGION_CELLS_PER_TILE
  });
  const raster = createWGSLKernelNode(graph, {
    id: `${id}-recompute`,
    operation: DIRTY_REGION_OPERATION,
    variant: 'recompute-dirty-raster-tiles',
    invocationCount: tileCount * DIRTY_REGION_CELLS_PER_TILE,
    workgroupSize: DIRTY_REGION_CELLS_PER_TILE,
    condition: dispatch.condition,
    extraResources: [{buffer: dispatch.condition.buffer, usage: 'indirect'}],
    bindings: [
      getWGSLKernelBinding('dirtyBounds', output.pixelBounds),
      ...stage.bindings.map(({name, view, access}) => getWGSLKernelBinding(name, view, access))
    ],
    declarations: /* wgsl */ `${DIRTY_TILE_BOUNDS_WGSL}
${LOAD_DIRTY_BOUNDS_WGSL}
${rasterOverrides}
${stage.source}`,
    constants: rasterConstants,
    body: /* wgsl */ `
  let tileBounds = getDirtyTileBounds(loadDirtyBounds());
  let tileExtent = tileBounds.zw - tileBounds.xy;
  // A folded indirect dispatch can pad its last dispatch row. Guard before division/indexing.
  if (workgroupIndex >= tileExtent.x * tileExtent.y) { return; }
  let tile = tileBounds.xy + vec2<u32>(workgroupIndex % tileExtent.x,
    workgroupIndex / tileExtent.x);
  let cell = tile * vec2<u32>(DIRTY_TILE_SIZE) +
    vec2<u32>(localInvocationIndex % DIRTY_TILE_SIZE, localInvocationIndex / DIRTY_TILE_SIZE);
  if (cell.x >= RASTER_WIDTH || cell.y >= RASTER_HEIGHT) { return; }
  recomputeDirtyCell(cell.x, cell.y, cell.y * RASTER_WIDTH + cell.x);`
  });
  return [plan, mask, dispatch.updateNode, raster];
}
