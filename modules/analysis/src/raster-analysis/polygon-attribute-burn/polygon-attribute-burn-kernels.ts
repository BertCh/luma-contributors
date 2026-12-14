// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGather, GPUScan, GPUSort, GPUUint32Gather} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPUPolygonRasterization,
  GPU_POLYGON_RASTERIZATION_NO_ZONE
} from '../polygon-rasterization/index';
import {
  getOffsetRangeSearchSource,
  POLYGON_RASTER_EXTENT_WGSL
} from '../polygon-rasterization/polygon-rasterization-parameters';
import type {
  GPUPolygonAttributeBurnOutput,
  GPUPolygonAttributeBurnSource
} from './gpu-polygon-attribute-burn';
import {POLYGON_BURN_PRIORITY_WGSL} from './polygon-attribute-burn-parameters';

const OPERATION = 'GPUPolygonAttributeBurn';
const NO_ROW = `${GPU_POLYGON_RASTERIZATION_NO_ZONE}u`;

type UintView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;
type MaximumSource = Extract<GPUPolygonAttributeBurnSource, {overlapPolicy: 'maximum'}>;
type Coverage = {
  rows?: UintView;
  overflow?: UintView;
  invalidGeometry?: UintView;
  upstreamComplete?: UintView;
  checkZoneRows?: boolean;
};

/** Reorder whole polygons, keeping each polygon's shell, holes and vertex order together. */
export function getMaximumPolygonBurnNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  attributes: FloatView,
  mask: UintView | undefined,
  source: MaximumSource
): Coverage & {nodes: GPUCommandNode<Parameters>[]} {
  const {positions, featureOffsets, polygonOffsets, ringOffsets} = source.polygons;
  const polygonCount = polygonOffsets.length - 1;
  const ringCount = ringOffsets.length - 1;
  const vertexCount = positions.length;
  const buffer = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const bind = getWGSLKernelBinding;
  const invalidGeometry = buffer('invalid-geometry', 1);

  const countDeclarations = /* wgsl */ `
const POLYGON_COUNT: u32 = ${polygonCount}u;
const RING_COUNT: u32 = ${ringCount}u;
const VERTEX_COUNT: u32 = ${vertexCount}u;`;
  const geometryNodes = [
    createFillNode(graph, {
      id: `${id}-reset-geometry-status`,
      operation: OPERATION,
      view: invalidGeometry,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-check-geometry`,
      operation: OPERATION,
      invocationCount: Math.max(
        featureOffsets.length,
        polygonOffsets.length,
        ringOffsets.length,
        vertexCount
      ),
      bindings: [
        bind('featureOffsets', featureOffsets),
        bind('polygonOffsets', polygonOffsets),
        bind('ringOffsets', ringOffsets),
        ...(vertexCount > 0
          ? [{name: 'positionWords', view: positions, type: 'u32', access: 'read'} as const]
          : []),
        bind('invalidGeometry', invalidGeometry, 'atomic')
      ],
      declarations: /* wgsl */ `
${countDeclarations}
${vertexCount > 0 ? IS_FINITE_VALUE_BITS_WGSL : ''}
const FEATURE_COUNT: u32 = ${attributes.length}u;`,
      body: /* wgsl */ `
var bad = false;
if (index < FEATURE_COUNT) {
  bad = bad || featureOffsets[featureOffsetsOffset + index] > featureOffsets[featureOffsetsOffset + index + 1u];
}
if (index < POLYGON_COUNT) {
  bad = bad || polygonOffsets[polygonOffsetsOffset + index] > polygonOffsets[polygonOffsetsOffset + index + 1u];
}
if (index < RING_COUNT) {
  bad = bad || ringOffsets[ringOffsetsOffset + index] > ringOffsets[ringOffsetsOffset + index + 1u];
}
${
  vertexCount > 0
    ? /* wgsl */ `if (index < VERTEX_COUNT) {
  let address = positionWordsOffset + 2u * index;
  bad = bad || !isFiniteValueBits(positionWords[address]) || !isFiniteValueBits(positionWords[address + 1u]);
}`
    : ''
}
if (index == 0u) {
  bad = bad || featureOffsets[featureOffsetsOffset] != 0u ||
    featureOffsets[featureOffsetsOffset + FEATURE_COUNT] != POLYGON_COUNT ||
    polygonOffsets[polygonOffsetsOffset] != 0u ||
    polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT] != RING_COUNT ||
    ringOffsets[ringOffsetsOffset] != 0u ||
    ringOffsets[ringOffsetsOffset + RING_COUNT] != VERTEX_COUNT;
}
if (bad) { atomicOr(&invalidGeometry[invalidGeometryOffset], 1u); }`
    })
  ];
  if (vertexCount === 0) {
    return {nodes: geometryNodes, invalidGeometry};
  }

  const cellCount = grid.width * grid.height;
  const priorityKeys = buffer('priority-keys', polygonCount);
  const polygonRows = buffer('polygon-rows', polygonCount);
  const featureRows = buffer('feature-rows', polygonCount);
  const rankedKeys = buffer('ranked-keys', polygonCount);
  const rankedPolygonRows = buffer('ranked-polygon-rows', polygonCount);
  const rankedFeatureRows = buffer('ranked-feature-rows', polygonCount);
  const polygonRanks = buffer('polygon-ranks', polygonCount);
  // The extra count slot lets the exclusive scan also write the terminal prefix.
  const ringCounts = buffer('ring-counts', polygonCount + 1);
  const vertexCounts = buffer('vertex-counts', polygonCount + 1);
  const rankedPolygonOffsets = buffer('ranked-polygon-offsets', polygonCount + 1);
  const vertexStarts = buffer('vertex-starts', polygonCount + 1);
  const rankedFeatureOffsets = buffer('ranked-feature-offsets', polygonCount + 1);
  const rankedRingOffsets = buffer('ranked-ring-offsets', ringCount + 1);
  const rankedPositions = createTransientView(
    graph,
    `${id}-ranked-positions`,
    'float32x2',
    vertexCount
  );
  const rankedZones = buffer('ranked-zones', cellCount);
  const rows = buffer('feature-zones', cellCount);
  const overflow = buffer('crossing-overflow', 1);
  const findPolygon = getOffsetRangeSearchSource('findPolygon', 'polygonOffsets', polygonCount);
  const nodes = [
    ...geometryNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-rank-keys`,
      operation: OPERATION,
      invocationCount: polygonCount,
      bindings: [
        bind('featureOffsets', featureOffsets),
        {name: 'attributeWords', view: attributes, type: 'u32', access: 'read'},
        bind('invalidGeometry', invalidGeometry),
        bind('keys', priorityKeys, 'read_write'),
        bind('polygonRows', polygonRows, 'read_write'),
        bind('featureRows', featureRows, 'read_write'),
        ...(mask ? [bind('maskRows', mask)] : [])
      ],
      declarations: /* wgsl */ `
${getOffsetRangeSearchSource('findFeature', 'featureOffsets', attributes.length)}
${POLYGON_BURN_PRIORITY_WGSL}`,
      body: /* wgsl */ `
var featureRow = ${NO_ROW};
var priority = ${NO_ROW};
if (invalidGeometry[invalidGeometryOffset] == 0u) {
  featureRow = findFeature(index);
  priority = getPriority(attributeWords[attributeWordsOffset + featureRow],
    ${mask ? 'maskRows[maskRowsOffset + featureRow] != 0u' : 'true'});
}
keys[keysOffset + index] = priority;
polygonRows[polygonRowsOffset + index] = index;
featureRows[featureRowsOffset + index] = featureRow;`
    }),
    ...new GPUSort({
      id: `${id}-sort-priority`,
      algorithm: 'radix',
      keys: priorityKeys,
      values: polygonRows,
      outputKeys: rankedKeys,
      outputValues: rankedPolygonRows
    }).getCommandNodes(graph),
    ...new GPUUint32Gather({
      id: `${id}-gather-ranked-feature-rows`,
      source: featureRows,
      indices: rankedPolygonRows,
      output: rankedFeatureRows,
      invalidValue: GPU_POLYGON_RASTERIZATION_NO_ZONE
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-size-ranked-polygons`,
      operation: OPERATION,
      invocationCount: polygonCount + 1,
      bindings: [
        bind('rankedPolygonRows', rankedPolygonRows),
        bind('polygonOffsets', polygonOffsets),
        bind('ringOffsets', ringOffsets),
        bind('invalidGeometry', invalidGeometry),
        bind('polygonRanks', polygonRanks, 'read_write'),
        bind('ringCounts', ringCounts, 'read_write'),
        bind('vertexCounts', vertexCounts, 'read_write'),
        bind('rankedFeatureOffsets', rankedFeatureOffsets, 'read_write')
      ],
      declarations: countDeclarations,
      body: /* wgsl */ `
var ringCount = 0u;
var vertexCount = 0u;
if (index < POLYGON_COUNT && invalidGeometry[invalidGeometryOffset] == 0u) {
  let polygonRow = rankedPolygonRows[rankedPolygonRowsOffset + index];
  let firstRing = polygonOffsets[polygonOffsetsOffset + polygonRow];
  let nextRing = polygonOffsets[polygonOffsetsOffset + polygonRow + 1u];
  ringCount = nextRing - firstRing;
  vertexCount = ringOffsets[ringOffsetsOffset + nextRing] - ringOffsets[ringOffsetsOffset + firstRing];
  polygonRanks[polygonRanksOffset + polygonRow] = index;
}
ringCounts[ringCountsOffset + index] = ringCount;
vertexCounts[vertexCountsOffset + index] = vertexCount;
rankedFeatureOffsets[rankedFeatureOffsetsOffset + index] = index;`
    }),
    ...new GPUScan({
      id: `${id}-scan-ring-counts`,
      input: ringCounts,
      output: rankedPolygonOffsets
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-scan-vertex-counts`,
      input: vertexCounts,
      output: vertexStarts
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-place-rings`,
      operation: OPERATION,
      invocationCount: ringCount + 1,
      bindings: [
        bind('polygonOffsets', polygonOffsets),
        bind('ringOffsets', ringOffsets),
        bind('invalidGeometry', invalidGeometry),
        bind('polygonRanks', polygonRanks),
        bind('rankedPolygonOffsets', rankedPolygonOffsets),
        bind('vertexStarts', vertexStarts),
        bind('rankedRingOffsets', rankedRingOffsets, 'read_write')
      ],
      declarations: `${countDeclarations}\n${findPolygon}`,
      body: /* wgsl */ `
if (invalidGeometry[invalidGeometryOffset] != 0u) {
  rankedRingOffsets[rankedRingOffsetsOffset + index] = 0u;
  return;
}
if (index == RING_COUNT) {
  rankedRingOffsets[rankedRingOffsetsOffset + index] = VERTEX_COUNT;
  return;
}
let polygonRow = findPolygon(index);
let firstRing = polygonOffsets[polygonOffsetsOffset + polygonRow];
let rank = polygonRanks[polygonRanksOffset + polygonRow];
let destination = rankedPolygonOffsets[rankedPolygonOffsetsOffset + rank] + (index - firstRing);
let localStart = ringOffsets[ringOffsetsOffset + index] - ringOffsets[ringOffsetsOffset + firstRing];
rankedRingOffsets[rankedRingOffsetsOffset + destination] = vertexStarts[vertexStartsOffset + rank] + localStart;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-place-vertices`,
      operation: OPERATION,
      invocationCount: vertexCount,
      bindings: [
        bind('polygonOffsets', polygonOffsets),
        bind('ringOffsets', ringOffsets),
        bind('invalidGeometry', invalidGeometry),
        bind('polygonRanks', polygonRanks),
        bind('vertexStarts', vertexStarts),
        {name: 'positionWords', view: positions, type: 'u32', access: 'read'},
        {name: 'rankedPositionWords', view: rankedPositions, type: 'u32', access: 'read_write'}
      ],
      declarations: /* wgsl */ `
${findPolygon}
${getOffsetRangeSearchSource('findRing', 'ringOffsets', ringCount)}`,
      body: /* wgsl */ `
if (invalidGeometry[invalidGeometryOffset] != 0u) { return; }
let polygonRow = findPolygon(findRing(index));
let firstRing = polygonOffsets[polygonOffsetsOffset + polygonRow];
let rank = polygonRanks[polygonRanksOffset + polygonRow];
let localVertex = index - ringOffsets[ringOffsetsOffset + firstRing];
let destination = 2u * (vertexStarts[vertexStartsOffset + rank] + localVertex);
rankedPositionWords[rankedPositionWordsOffset + destination] = positionWords[positionWordsOffset + 2u * index];
rankedPositionWords[rankedPositionWordsOffset + destination + 1u] = positionWords[positionWordsOffset + 2u * index + 1u];`
    }),
    ...new GPUPolygonRasterization({
      id: `${id}-rasterize`,
      grid,
      intersectionCoordinates: 'raster-local',
      parameters: source.parameters,
      spatialContext: source.spatialContext,
      crossingCapacity: source.crossingCapacity,
      positions: rankedPositions,
      featureOffsets: rankedFeatureOffsets,
      polygonOffsets: rankedPolygonOffsets,
      ringOffsets: rankedRingOffsets,
      output: {zones: rankedZones, status: {overflow}}
    }).getCommandNodes(graph),
    ...new GPUUint32Gather({
      id: `${id}-gather-zone-feature-rows`,
      source: rankedFeatureRows,
      indices: rankedZones,
      output: rows,
      invalidValue: GPU_POLYGON_RASTERIZATION_NO_ZONE
    }).getCommandNodes(graph)
  ];
  return {nodes, rows, overflow, invalidGeometry};
}

/** Gather the chosen feature's original attribute bits, then publish a validity-normalized band. */
export function getPolygonBurnPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  height: number,
  attributes: FloatView,
  mask: UintView | undefined,
  output: GPUPolygonAttributeBurnOutput,
  coverage: Coverage,
  extent: FloatView | undefined
): GPUCommandNode<Parameters>[] {
  const {rows, overflow, invalidGeometry, upstreamComplete, checkZoneRows} = coverage;
  const {values, validity, status} = output;
  const bind = getWGSLKernelBinding;
  const nonemptyMask = mask?.length ? mask : undefined;
  const zoneValidationNodes: GPUCommandNode<Parameters>[] = [];
  let invalidZoneRows: UintView | undefined;
  if (rows && checkZoneRows) {
    invalidZoneRows = createTransientView(graph, `${id}-invalid-zone-rows`, 'uint32', 1);
    zoneValidationNodes.push(
      createFillNode(graph, {
        id: `${id}-reset-zone-status`,
        operation: OPERATION,
        view: invalidZoneRows,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-check-zone-rows`,
        operation: OPERATION,
        invocationCount: rows.length,
        bindings: [bind('zoneRows', rows), bind('invalidZoneRows', invalidZoneRows, 'atomic')],
        body: /* wgsl */ `
let featureRow = zoneRows[zoneRowsOffset + index];
if (featureRow != ${NO_ROW} && featureRow >= ${attributes.length}u) {
  atomicOr(&invalidZoneRows[invalidZoneRowsOffset], 1u);
}`
      })
    );
  }
  const gatherNodes = rows
    ? new GPUGather({
        id: `${id}-gather-attributes`,
        source: attributes,
        indices: rows,
        output: values
      }).getCommandNodes(graph)
    : [];
  return [
    ...zoneValidationNodes,
    ...gatherNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        ...(overflow ? [bind('crossingOverflow', overflow)] : []),
        bind('candidateOverflow', status.candidateOverflow, 'read_write'),
        bind('complete', status.complete, 'read_write'),
        ...(extent ? [bind('extent', extent)] : []),
        ...(invalidGeometry ? [bind('invalidGeometry', invalidGeometry)] : []),
        ...(upstreamComplete ? [bind('upstreamComplete', upstreamComplete)] : []),
        ...(invalidZoneRows ? [bind('invalidZoneRows', invalidZoneRows)] : [])
      ],
      declarations: extent ? `const HEIGHT: u32 = ${height}u;\n${POLYGON_RASTER_EXTENT_WGSL}` : '',
      body: /* wgsl */ `
let overflowed = ${overflow ? 'crossingOverflow[crossingOverflowOffset] != 0u' : 'false'};
candidateOverflow[candidateOverflowOffset] = select(0u, 1u, overflowed);
complete[completeOffset] = select(0u, 1u, !overflowed
  ${extent ? '&& getRasterExtent().valid' : ''}
  ${upstreamComplete ? '&& upstreamComplete[upstreamCompleteOffset] == 1u' : ''}
  ${invalidZoneRows ? '&& invalidZoneRows[invalidZoneRowsOffset] == 0u' : ''}
  ${invalidGeometry ? '&& invalidGeometry[invalidGeometryOffset] == 0u' : ''});`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-band`,
      operation: OPERATION,
      invocationCount: values.length,
      bindings: [
        ...(rows ? [bind('zoneRows', rows), bind('complete', status.complete)] : []),
        {name: 'valueWords', view: values, type: 'u32', access: 'read_write'},
        bind('validity', validity, 'read_write'),
        ...(rows && nonemptyMask ? [bind('maskRows', nonemptyMask)] : [])
      ],
      declarations: rows ? IS_FINITE_VALUE_BITS_WGSL : '',
      body: rows
        ? /* wgsl */ `
let featureRow = zoneRows[zoneRowsOffset + index];
let address = valueWordsOffset + index;
let word = valueWords[address];
let valid = complete[completeOffset] != 0u && featureRow < ${attributes.length}u &&
  isFiniteValueBits(word)${nonemptyMask ? ' && maskRows[maskRowsOffset + featureRow] != 0u' : ''};
valueWords[address] = select(0u, word, valid);
validity[validityOffset + index] = select(0u, 1u, valid);`
        : /* wgsl */ `
valueWords[valueWordsOffset + index] = 0u;
validity[validityOffset + index] = 0u;`
    })
  ];
}
