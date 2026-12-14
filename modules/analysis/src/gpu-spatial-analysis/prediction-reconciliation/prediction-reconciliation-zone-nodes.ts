// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUPointInPolygonJoin} from '../spatial-join/gpu-point-in-polygon-join';
import {
  getReconciliationLivePredictionWGSL,
  RECONCILIATION_COMMON_WGSL
} from './prediction-reconciliation-kernels';
import {PREDICTION_RECONCILIATION_ID} from './prediction-reconciliation-parameters';
import type {GPUPredictionReconciliationZones} from './prediction-reconciliation-types';
import {
  getReconciliationRasterAssignWGSL,
  RECONCILIATION_LOCAL_FRAME_WGSL,
  RECONCILIATION_RASTER_EDGE_WGSL,
  ZONE_ISSUES_WGSL
} from './prediction-reconciliation-zone-kernels';

function read(name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(
  name: string,
  view: GraphDataView,
  type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

export function getPredictionReconciliationZoneNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    zones,
    spatialContext,
    centers,
    control,
    predictionCapacity
  }: {
    id: string;
    zones: GPUPredictionReconciliationZones;
    spatialContext: GPUSpatialContext;
    centers: GraphDataView<'float32x4'> | undefined;
    control: GraphDataView<'uint32'>;
    predictionCapacity?: number;
  }
) {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const add = (
    variant: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: PREDICTION_RECONCILIATION_ID,
        variant,
        ...options
      })
    );
  const featureCount = centers?.length ?? 0;
  const issues = createTransientView(graph, `${id}-zone-issues`, 'uint32', 2);
  const rawZones = centers
    ? createTransientView(graph, `${id}-raw-zone-rows`, 'uint32', featureCount)
    : undefined;
  let overflow: GraphDataView<'uint32'> | undefined;
  let unresolved: GraphDataView<'uint32'> | undefined;
  const header = RECONCILIATION_COMMON_WGSL + ZONE_ISSUES_WGSL;
  const livePrediction =
    predictionCapacity === undefined ? '' : getReconciliationLivePredictionWGSL(predictionCapacity);
  add('initialize-zone-issues', {
    invocationCount: 2,
    bindings: [write('zoneIssues', issues)],
    body: 'zoneIssues[zoneIssuesOffset + index] = 0u;'
  });

  if (zones.kind === 'raster') {
    const {grid, band, zoneCount} = zones;
    const rasterParameters = read('rasterParameters', zones.parameters, 'f32');
    const raster =
      header +
      `
const WIDTH: u32 = ${grid.width}u;
const HEIGHT: u32 = ${grid.height}u;
const ZONE_COUNT: u32 = ${zoneCount}u;
const CELL_SHIFT: f32 = ${grid.pixelInterpretation === 'point' ? '0.5' : '0.0'};
const NO_DATA: u32 = ${band.noDataValue ?? 0xffffffff}u;
${RECONCILIATION_RASTER_EDGE_WGSL}`;
    add('check-raster-affine', {
      invocationCount: 1,
      bindings: [rasterParameters, write('zoneIssues', issues)],
      declarations: raster,
      body: `if (!affineWordsValid()) {
    zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT] = 1u;
    return;
  }
  let determinant = subtractProducts(
    affineCoefficient(2u), affineCoefficient(5u),
    affineCoefficient(3u), affineCoefficient(4u));
  if (determinant.x <= 0.0 && determinant.y >= 0.0) {
    zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT] = 1u;
  }`
    });
    if (centers && rawZones) {
      add('assign-raster-zones', {
        invocationCount: featureCount,
        bindings: [
          read('centers', centers, 'f32'),
          read('control', control),
          rasterParameters,
          read('labels', band.storage.values),
          ...(band.validity ? [read('cellValidity', band.validity)] : []),
          write('rawZones', rawZones),
          write('zoneIssues', issues, 'atomic<u32>')
        ],
        declarations:
          raster +
          livePrediction +
          `
fn cellIsValid(cell: u32) -> bool {
  return ${band.validity ? 'cellValidity[cellValidityOffset + cell] != 0u' : 'true'};
}`,
        body: getReconciliationRasterAssignWGSL(predictionCapacity !== undefined)
      });
    }
  } else {
    const {geometry} = zones;
    for (const [level, offsets, childCount, minimumSpan] of [
      ['feature', geometry.featureOffsets, geometry.polygonOffsets.length - 1, 1],
      ['polygon', geometry.polygonOffsets, geometry.ringOffsets.length - 1, 1],
      ['ring', geometry.ringOffsets, geometry.positions.length, 3]
    ] as const) {
      const offsetCount = offsets.length;
      add(`validate-zone-${level}-offsets`, {
        invocationCount: offsetCount,
        bindings: [read('offsets', offsets), write('zoneIssues', issues, 'atomic<u32>')],
        declarations: header,
        body: `let value = offsets[offsetsOffset + index];
  var valid = value <= ${childCount}u;
  if (index == 0u) {
    valid = valid && value == 0u;
  } else {
    let previous = offsets[offsetsOffset + index - 1u];
    valid = valid && value >= previous && value - previous >= ${minimumSpan}u;
  }
  if (index == ${offsetCount - 1}u) { valid = valid && value == ${childCount}u; }
  if (!valid) { atomicOr(&zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT], 1u); }`
      });
    }
    const localZonePositions = createTransientView(
      graph,
      `${id}-zone-local-vertices`,
      'float32x2',
      geometry.positions.length
    );
    if (geometry.positions.length > 0) {
      add('translate-zone-vertices', {
        invocationCount: geometry.positions.length,
        bindings: [
          read('vertices', geometry.positions, 'f32'),
          write('localPositions', localZonePositions, 'f32'),
          write('zoneIssues', issues, 'atomic<u32>')
        ],
        declarations: header + RECONCILIATION_LOCAL_FRAME_WGSL,
        body: `let address = verticesOffset + index * 2u;
  let localX = translateCoordinate(vertices[address], 0.0, vertices[verticesOffset]);
  let localY = translateCoordinate(vertices[address + 1u], 0.0, vertices[verticesOffset + 1u]);
  localPositions[localPositionsOffset + index * 2u] = localX.value;
  localPositions[localPositionsOffset + index * 2u + 1u] = localY.value;
  if (!localX.exact || !localY.exact) {
    atomicOr(&zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT], 1u);
  }`
      });
    }
    if (centers && rawZones && geometry.positions.length > 0) {
      const positions = createTransientView(
        graph,
        `${id}-zone-local-centroids`,
        'float32x2',
        featureCount
      );
      add('translate-zone-centroids', {
        invocationCount: featureCount,
        bindings: [
          read('centers', centers, 'f32'),
          read('vertices', geometry.positions, 'f32'),
          read('control', control),
          write('positions', positions, 'f32'),
          write('zoneIssues', issues, 'atomic<u32>')
        ],
        declarations: header + livePrediction + RECONCILIATION_LOCAL_FRAME_WGSL,
        // Both candidate passes reject this finite query at the root bound. The live-row
        // guard runs before coordinate math and diagnostics, including for the previous replay's tail.
        body: `${
          livePrediction
            ? `if (isInactivePrediction(index)) {
    positions[positionsOffset + index * 2u] = INACTIVE_ZONE_QUERY;
    positions[positionsOffset + index * 2u + 1u] = INACTIVE_ZONE_QUERY;
    return;
  }
  `
            : ''
        }let address = centersOffset + index * 4u;
  let localX = translateCoordinate(centers[address], centers[address + 2u], vertices[verticesOffset]);
  let localY = translateCoordinate(centers[address + 1u], centers[address + 3u], vertices[verticesOffset + 1u]);
  positions[positionsOffset + index * 2u] = localX.value;
  positions[positionsOffset + index * 2u + 1u] = localY.value;
  if (control[controlOffset + GLOBAL_VALID] != 0u && (!localX.exact || !localY.exact)) {
    atomicAdd(&zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES], 1u);
  }`
      });

      // An invalid offset hierarchy must be invisible to containment, even when an inverted
      // bound alone would fail to flag it. Empty feature spans give the join no candidates.
      const featureOffsets = createTransientView(
        graph,
        `${id}-safe-zone-offsets`,
        'uint32',
        geometry.featureOffsets.length
      );
      add('gate-zone-offsets', {
        invocationCount: featureOffsets.length,
        bindings: [
          read('offsets', geometry.featureOffsets),
          read('control', control),
          read('zoneIssues', issues),
          write('safeOffsets', featureOffsets)
        ],
        declarations: header,
        body: `let usable = control[controlOffset + GLOBAL_VALID] != 0u &&
    zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT] == 0u &&
    zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES] == 0u;
  safeOffsets[safeOffsetsOffset + index] = select(0u, offsets[offsetsOffset + index], usable);`
      });
      overflow = createTransientView(graph, `${id}-zone-overflow`, 'uint32', 1);
      unresolved = createTransientView(graph, `${id}-zone-unresolved`, 'uint32', 1);
      nodes.push(
        ...new GPUPointInPolygonJoin({
          id: `${id}-polygon-zones`,
          spatialContext,
          points: {kind: 'points', positions},
          polygons: {...geometry, positions: localZonePositions, featureOffsets},
          candidateCapacity: zones.candidateCapacity,
          candidateTileCapacity: zones.candidateCapacity,
          boundaryRule: 'closed',
          querySort: false,
          edgeSlabs: false,
          output: {pointFeatureRows: rawZones, status: {overflow, uncertainCount: unresolved}}
        }).getCommandNodes(graph)
      );
    } else if (rawZones) {
      // Empty polygon vertex storage fails the independent span checks above.
      add('clear-zone-rows', {
        invocationCount: featureCount,
        bindings: [write('rawZones', rawZones)],
        declarations: header,
        body: 'rawZones[rawZonesOffset + index] = NO_ROW;'
      });
    }
  }
  return {nodes, rawZones, overflow, unresolved, issues};
}
