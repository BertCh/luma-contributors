// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createSpatialStatisticsCollectiveNode} from '../spatial-weights/spatial-statistics-collective-node';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSpatialStatisticsBindings} from '../spatial-weights/spatial-statistics-bindings';
import {
  type GPUGraphVectorView as GraphVectorView,
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  createFillNode,
  createPublishNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUFloat32Positions} from '@luma.gl/graph/gpu-geospatial';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  isGraphVectorView,
  validateCapacity,
  getGraphViewChunks,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateGPUStatusPort,
  type GPULonLatPolygonStatusPort
} from '../../analysis-core/contracts/index';
import {
  resolveGPURegionSpatialContext,
  validateGPURegionSecondarySpatialContext,
  type GPURegionMaskOutput,
  type GPURegionShape,
  type GPURegionSelection
} from './region-statistics-types';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  createLonLatPolygonCheckNode,
  hasLonLatPolygonStatus
} from '../../analysis-core/kernels/lon-lat-ring-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRegionSelection, snapshotRegionMaskOutput} from './region-construction-snapshot';

/** Number of float32 elements in a region screen transform. */
export const GPU_REGION_SCREEN_TRANSFORM_LENGTH = 20;

/** Validates shape storage before any composing contributor allocates graph resources. @internal */
export function validateRegionShape(id: string, region: GPURegionShape): void {
  if (region.kind === 'rectangle') {
    validateSinglePackedView(region.bounds, ['float32'], `${id} bounds`);
    validateCapacity(id, 'bounds.length', region.bounds.length, 4, 4);
  } else {
    validateSinglePackedView(region.vertices, ['float32x2'], `${id} vertices`);
    validateCapacity(id, 'vertices.length', region.vertices.length, 3, Number.MAX_SAFE_INTEGER);
    validateAnalysisIndexView(region.vertexCount, `${id} vertexCount`);
    validateCapacity(
      id,
      'vertexCount.length',
      region.vertexCount.length,
      1,
      Number.MAX_SAFE_INTEGER
    );
  }
  if (region.screenTransform) {
    validateSinglePackedView(region.screenTransform, ['float32'], `${id} screenTransform`);
    validateCapacity(
      id,
      'screenTransform.length',
      region.screenTransform.length,
      GPU_REGION_SCREEN_TRANSFORM_LENGTH,
      GPU_REGION_SCREEN_TRANSFORM_LENGTH
    );
  }
}

/** WGSL helper that rejects NaN and infinities. @internal */
export const REGION_STATISTICS_WGSL_HELPERS = /* wgsl */ IS_FINITE_VALUE_WGSL;

/** Properties for {@link GPURegionMask}. */
export type GPURegionMaskProps = {
  /** ID prefix. Defaults to `'region-mask'`. */
  id?: string;
  /**
   * Coordinate space of `positions` and `region`. Omitted means native planar. Longitude/latitude
   * is accepted: rectangle and lasso tests are topological, with straight edges in degree space
   * (linear edges only). Prepare polygons that cross ±180 or enclose a pole with
   * `GPULonLatPolygonPreparation`; optional status counters report unprepared rings.
   */
  spatialContext?: GPUSpatialContext;
  /**
   * Context of `region` in position coordinates when declared separately from `spatialContext`.
   * Must be compatible (datum, coordinate space, metric, units, planar frame), with linear
   * longitude/latitude edges. Omitted means `spatialContext` describes both inputs.
   * Screen-space selections cannot declare a region context.
   */
  regionSpatialContext?: GPUSpatialContext;
  /** Packed 2D world positions. The topology is compile-time. */
  positions: GPUFloat32Positions;
  /** Rectangle or lasso polygon, optionally in screen space. Shape contents are per-frame. */
  region: GPURegionShape;
  /**
   * Caller-owned outputs: `mask` with `length == positions.length`, and `status.overflow`, 1 when
   * the polygon vertex count exceeds capacity, else 0. Both always written.
   */
  output: GPURegionMaskOutput;
};

const CONSTRUCTION_FIELDS = [
  'id',
  'spatialContext',
  'regionSpatialContext',
  'positions',
  'region',
  'output'
] as const satisfies readonly (keyof GPURegionMaskProps)[];

/**
 * Writes a 0/1 source-aligned mask of points inside a per-frame rectangle or even-odd lasso
 * polygon, in world space or in screen pixels through a view-projection transform.
 *
 * Both region kinds are inclusive, as published `GPUPointSpatialQuery` is for bounds and polygons:
 * a point exactly on the rectangle boundary, or on a lasso edge or vertex, is selected. The lasso
 * decides "on an edge" and the side of an edge with exact orientation signs.
 */
export class GPURegionMask implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: Readonly<Pick<GPURegionMaskProps, (typeof CONSTRUCTION_FIELDS)[number]>>;
  /** Resolved spatial context. */
  readonly spatialContext: GPUSpatialContext;

  constructor(inputProps: GPURegionMaskProps) {
    const construction = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    const props = Object.freeze({
      ...construction,
      ...(construction.spatialContext
        ? {spatialContext: snapshotConstructionSpatialContext(construction.spatialContext)}
        : {}),
      ...(construction.regionSpatialContext
        ? {
            regionSpatialContext: snapshotConstructionSpatialContext(
              construction.regionSpatialContext
            )
          }
        : {}),
      region: snapshotRegionSelection(construction.region),
      output: snapshotRegionMaskOutput(construction.output)
    });
    this.id = props.id ?? 'region-mask';
    this.props = props;
    this.spatialContext = resolveGPURegionSpatialContext(
      this.id,
      props.spatialContext,
      props.region.kind
    );
    validateGPURegionSecondarySpatialContext(
      this.id,
      props.regionSpatialContext,
      this.spatialContext,
      props.region
    );
    const {id} = this;
    const {positions, region, output} = props;
    for (const chunk of getGraphViewChunks(positions)) {
      validateSinglePackedView(chunk, ['float32x2'], `${id} positions`);
    }
    validateAnalysisIndexView(output.mask, `${id} output.mask`);
    if (output.mask.length !== positions.length) {
      throw new Error(`${id} output.mask length must equal positions length`);
    }
    validateGPUStatusPort(`${id} output.status`, output.status);
    if (!output.status.overflow) {
      throw new Error(`${id} output.status.overflow is required`);
    }
    validateRegionShape(id, region);
    validateDisjointWritableViews(id, {mask: output.mask, ...output.status});
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        output.mask,
        output.status.overflow,
        output.status.antimeridianUncertainCount,
        output.status.poleUncertainCount
      ],
      getRegionInputs(props)
    );
    if (output.mask.buffer === output.status.overflow.buffer) {
      throw new Error(`${id} output.mask and overflow must use separate buffers`);
    }
  }

  /** Returns optional polygon checks, overflow, then one mask node per nonempty position chunk. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateSpatialStatisticsBindings(graph, this.id, this.props, {});
    const {id, props} = this;
    const {positions, region} = props;
    const outputMask = props.output.mask;
    const {overflow} = props.output.status;
    validateGraphViewsBelongToGraph(id, graph, [
      outputMask,
      overflow,
      props.output.status.antimeridianUncertainCount,
      props.output.status.poleUncertainCount,
      ...getRegionInputs(props)
    ]);
    const isPolygon = region.kind === 'polygon';
    const shape = region.kind === 'rectangle' ? region.bounds : region.vertices;
    const vertexCapacity = region.kind === 'polygon' ? region.vertices.length : 0;
    const nodes = getRegionLonLatPolygonCheckNodes(
      graph,
      id,
      'GPURegionMask',
      this.spatialContext,
      region,
      props.output.status
    );

    const overflowBindings: WGSLKernelBinding[] = [
      {name: 'overflow', view: overflow, type: 'u32', access: 'read_write'}
    ];
    if (region.kind === 'polygon') {
      overflowBindings.push({
        name: 'vertexCount',
        view: region.vertexCount,
        type: 'u32',
        access: 'read'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-overflow`,
        operation: 'GPURegionMask',
        variant: 'overflow',
        bindings: overflowBindings,
        invocationCount: 1,
        body: isPolygon
          ? `overflow[overflowOffset] = select(0u, 1u, vertexCount[vertexCountOffset] > ${vertexCapacity}u);`
          : 'overflow[overflowOffset] = 0u;'
      })
    );

    const toRegionSpace = region.screenTransform
      ? /* wgsl */ `
struct RegionPoint { position: vec2f, valid: bool }
fn toRegionSpace(world: vec2f) -> RegionPoint {
  let t = screenTransformOffset;
  let column0 = vec4f(screenTransform[t], screenTransform[t + 1u], screenTransform[t + 2u], screenTransform[t + 3u]);
  let column1 = vec4f(screenTransform[t + 4u], screenTransform[t + 5u], screenTransform[t + 6u], screenTransform[t + 7u]);
  let column3 = vec4f(screenTransform[t + 12u], screenTransform[t + 13u], screenTransform[t + 14u], screenTransform[t + 15u]);
  let clip = column0 * world.x + column1 * world.y + column3;
  if (!(clip.w > 0.0)) { return RegionPoint(vec2f(0.0), false); }
  let ndc = clip.xy / clip.w;
  let pixel = vec2f(
    (ndc.x * 0.5 + 0.5) * screenTransform[t + 16u],
    (0.5 - ndc.y * 0.5) * screenTransform[t + 17u]
  );
  return RegionPoint(pixel, isFiniteValue(pixel.x) && isFiniteValue(pixel.y));
}`
      : /* wgsl */ `
struct RegionPoint { position: vec2f, valid: bool }
fn toRegionSpace(world: vec2f) -> RegionPoint { return RegionPoint(world, true); }`;
    const isInsideRegion = isPolygon
      ? /* wgsl */ `
fn readVertex(vertexIndex: u32) -> vec2f {
  return vec2f(shape[shapeOffset + vertexIndex * 2u], shape[shapeOffset + vertexIndex * 2u + 1u]);
}
${EXACT_ORIENTATION_WGSL}
// Inclusive even-odd test, the boundary rule of the rectangle region and of published
// GPUPointSpatialQuery: a point on an edge or a vertex is inside. Elsewhere it is the crossing
// test (PNPOLY, half-open in y) with an exact side test: an edge that straddles the point's y is
// crossed when the point lies strictly left of the upward edge (right of a downward one), decided
// by the sign of the exact orientation rather than an f32 crossing x. A point is on an edge when
// it is inside the edge's bounding box and the exact orientation is zero. Edges whose sign cannot
// be certified count no crossing and no boundary.
fn isInsideRegion(point: vec2f) -> bool {
  let activeCount = min(vertexCount[vertexCountOffset], ${vertexCapacity}u);
  if (activeCount < 3u) { return false; }
  var inside = false;
  var previous = readVertex(activeCount - 1u);
  for (var vertexIndex = 0u; vertexIndex < activeCount; vertexIndex++) {
    let current = readVertex(vertexIndex);
    let straddles = (current.y > point.y) != (previous.y > point.y);
    let inBox = all(point >= min(previous, current)) && all(point <= max(previous, current));
    if (straddles || inBox) {
      let sign = orientSign(previous, current, point);
      if (inBox && sign == 0) { return true; }
      if (straddles && sign != 2 && sign != 0 && (sign > 0) == (current.y > previous.y)) { inside = !inside; }
    }
    previous = current;
  }
  return inside;
}`
      : /* wgsl */ `
// Inclusive bounds; invalid bounds (non-finite or min > max) select nothing.
fn isInsideRegion(point: vec2f) -> bool {
  let minimum = vec2f(shape[shapeOffset], shape[shapeOffset + 1u]);
  let maximum = vec2f(shape[shapeOffset + 2u], shape[shapeOffset + 3u]);
  let validBounds = isFiniteValue(minimum.x) && isFiniteValue(minimum.y) &&
    isFiniteValue(maximum.x) && isFiniteValue(maximum.y) && all(minimum <= maximum);
  return validBounds && all(point >= minimum) && all(point <= maximum);
}`;

    const isVector = isGraphVectorView(positions);
    let rowStart = 0;
    for (const [chunkIndex, chunk] of getGraphViewChunks(positions).entries()) {
      if (chunk.length > 0) {
        const bindings: WGSLKernelBinding[] = [
          {name: 'positions', view: chunk, type: 'f32', access: 'read'},
          {name: 'shape', view: shape, type: 'f32', access: 'read'},
          {name: 'outputMask', view: outputMask, type: 'u32', access: 'read_write'}
        ];
        if (region.kind === 'polygon') {
          bindings.push({
            name: 'vertexCount',
            view: region.vertexCount,
            type: 'u32',
            access: 'read'
          });
        }
        if (region.screenTransform) {
          bindings.push({
            name: 'screenTransform',
            view: region.screenTransform,
            type: 'f32',
            access: 'read'
          });
        }
        nodes.push(
          createSpatialStatisticsCollectiveNode<Parameters>(graph, {
            id: isVector ? `${id}-chunk-${chunkIndex}` : id,
            operation: 'GPURegionMask',
            variant: `${region.kind}${region.screenTransform ? '-screen' : ''}`,
            bindings,
            invocationCount: chunk.length,
            parameterValues: [rowStart],
            declarations: `
${REGION_STATISTICS_WGSL_HELPERS}
${toRegionSpace}
${isInsideRegion}`,
            body: `if (index >= INVOCATION_COUNT) { return; }
  let ROW_START = getChunkParameter(36u);
  let world = vec2f(positions[positionsOffset + index * 2u], positions[positionsOffset + index * 2u + 1u]);
  var selected = false;
  if (isFiniteValue(world.x) && isFiniteValue(world.y)) {
    let regionPoint = toRegionSpace(world);
    selected = regionPoint.valid && isInsideRegion(regionPoint.position);
  }
  outputMask[outputMaskOffset + ROW_START + index] = select(0u, 1u, selected);`
          })
        );
      }
      rowStart += chunk.length;
    }
    return nodes;
  }
}

/** Returns every read-only view of a region mask. */
function getRegionInputs(props: GPURegionMaskProps): (GraphDataView | GraphVectorView)[] {
  const {region} = props;
  return [
    props.positions,
    ...(region.kind === 'rectangle' ? [region.bounds] : [region.vertices, region.vertexCount]),
    ...(region.screenTransform ? [region.screenTransform] : [])
  ];
}

/** Builds optional world-space lasso diagnostics without reading the active vertex count. @internal */
export function getRegionLonLatPolygonCheckNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  spatialContext: GPUSpatialContext,
  region: GPURegionSelection,
  status?: GPULonLatPolygonStatusPort
): GPUCommandNode<Parameters>[] {
  if (
    spatialContext.coordinateSpace !== 'longitude-latitude' ||
    region.kind !== 'polygon' ||
    region.screenTransform ||
    !status ||
    !hasLonLatPolygonStatus(status)
  ) {
    return [];
  }
  const nodes: GPUCommandNode<Parameters>[] = [];
  for (const name of ['antimeridianUncertainCount', 'poleUncertainCount'] as const) {
    const view = status[name];
    if (view)
      nodes.push(
        createFillNode(graph, {
          id: `${id}-clear-${name}`,
          operation,
          view,
          type: 'u32',
          value: '0u',
          componentCount: 1
        })
      );
  }
  const ringOffsets = createTransientView(graph, `${id}-lasso-ring-offsets`, 'uint32', 2);
  const startOffset = graph.createDataView(ringOffsets.buffer, {format: 'uint32', length: 1});
  const endOffset = graph.createDataView(ringOffsets.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  nodes.push(
    createFillNode(graph, {
      id: `${id}-lasso-ring-start`,
      operation,
      view: startOffset,
      type: 'u32',
      value: '0u',
      componentCount: 1
    })
  );
  // Reuse the bounded publish primitive for [0, min(vertexCount, capacity)]. Its IDs view
  // supplies only the capacity: without compactIds it is neither bound nor written.
  const capacity = graph.createDataView(region.vertices.buffer, {
    format: 'uint32',
    length: region.vertices.length,
    byteOffset: region.vertices.byteOffset
  });
  nodes.push(
    createPublishNode(graph, {
      id: `${id}-lasso-ring-end`,
      operation,
      requiredCount: region.vertexCount,
      output: {
        ids: capacity,
        status: {
          count: endOffset,
          overflow: createTransientView(graph, `${id}-lasso-check-overflow`, 'uint32', 1)
        }
      }
    })
  );
  nodes.push(
    createLonLatPolygonCheckNode(graph, {
      id: `${id}-lon-lat-polygon-check-0`,
      operation,
      positions: region.vertices,
      ringOffsets,
      status
    })
  );
  return nodes;
}

/** Source-aligned circular selection for full scans and gathered grid candidates. */
export function getRadiusMaskNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GPUFloat32Positions,
  circle: GraphDataView<'float32'>,
  mask: GraphDataView<'uint32'>,
  overflow: GraphDataView<'uint32'>
) {
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-overflow`,
      operation: 'GPURegionStatistics',
      variant: 'radius-overflow',
      invocationCount: 1,
      bindings: [{name: 'overflow', view: overflow, type: 'u32', access: 'read_write'}],
      body: 'overflow[overflowOffset]=0u;'
    })
  ];
  let start = 0;
  for (const chunk of getGraphViewChunks(positions)) {
    if (!chunk.length) continue;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-circle-${start}`,
        operation: 'GPURegionStatistics',
        variant: 'radius',
        invocationCount: chunk.length,
        bindings: [
          {name: 'positions', view: chunk, type: 'f32', access: 'read'},
          {name: 'circle', view: circle, type: 'f32', access: 'read'},
          {name: 'mask', view: mask, type: 'u32', access: 'read_write'}
        ],
        declarations: REGION_STATISTICS_WGSL_HELPERS,
        body: `
   let row = positionsOffset + 2u * index;
   let point = vec2f(positions[row], positions[row+1u]);
   let center = vec2f(circle[circleOffset],circle[circleOffset+1u]);
   let radius = circle[circleOffset+2u];
   let valid = isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(center.x) && isFiniteValue(center.y) && isFiniteValue(radius) && radius >= 0.0;
   mask[maskOffset + ${start}u + index] = select(0u,1u, valid && distance(point,center) <= radius);`
      })
    );
    start += chunk.length;
  }
  return nodes;
}
