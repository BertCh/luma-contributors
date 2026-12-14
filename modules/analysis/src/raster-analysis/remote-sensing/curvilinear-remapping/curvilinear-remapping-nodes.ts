// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUBVH} from '@luma.gl/graph/gpu-spatial-index';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  createFillNode,
  createWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL, rasterBinding} from '../raster-kernel-utils';
import {
  GPU_RASTER_CURVILINEAR_REMAP_STATUS,
  MAXIMUM_CURVILINEAR_CORNER_COORDINATE,
  type CurvilinearRemappingPlan,
  type GPURasterCurvilinearPreparedWeights,
  type snapshotCurvilinearRemappingProps
} from './curvilinear-remapping-parameters';
import {
  CURVILINEAR_ARITHMETIC_GUARDS_WGSL,
  CURVILINEAR_QUAD_WGSL,
  CURVILINEAR_UNIT_CELL_CLIPPING_WGSL
} from './curvilinear-remapping-wgsl';

const OPERATION = 'GPURasterCurvilinearConservativeRemapping';
const STATUS = GPU_RASTER_CURVILINEAR_REMAP_STATUS;

export function getCurvilinearRemappingPrepareNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  destinationWidth: number,
  plan: CurvilinearRemappingPlan,
  corners: GraphDataView<'float32x2'>,
  weights: GPURasterCurvilinearPreparedWeights
): readonly GPUCommandNode<Parameters>[] {
  const invalidGeometry = createTransientView(graph, `${id}-invalid-geometry`, 'uint32', 1);
  const hierarchy = new GPUBVH({
    id: `${id}-bvh`,
    minima: createTransientView(graph, `${id}-source-minima`, 'float32x2', plan.sourceCount),
    maxima: createTransientView(graph, `${id}-source-maxima`, 'float32x2', plan.sourceCount),
    leafCapacity: plan.leafCapacity,
    nodeMinima: createTransientView(graph, `${id}-node-minima`, 'float32x2', plan.nodeCount),
    nodeMaxima: createTransientView(graph, `${id}-node-maxima`, 'float32x2', plan.nodeCount),
    nodeChildren: createTransientView(graph, `${id}-node-children`, 'uint32x2', plan.nodeCount),
    leafIds: createTransientView(graph, `${id}-leaf-ids`, 'uint32', plan.leafCapacity),
    count: createTransientView(graph, `${id}-tree-count`, 'uint32', 1),
    overflow: createTransientView(graph, `${id}-tree-overflow`, 'uint32', 1)
  });
  return [
    createFillNode(graph, {
      id: `${id}-clear-geometry-status`,
      operation: OPERATION,
      view: invalidGeometry,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-bounds`,
      operation: OPERATION,
      invocationCount: plan.sourceCount,
      bindings: [
        rasterBinding('corners', corners),
        rasterBinding('sourceMinima', hierarchy.minima, true),
        rasterBinding('sourceMaxima', hierarchy.maxima, true),
        {name: 'invalidGeometry', view: invalidGeometry, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: CURVILINEAR_QUAD_WGSL,
      body: `let quad = readQuad(index);
var lower = vec2<f32>(0.0);
var upper = vec2<f32>(0.0);
var cornersValid = true;
for (var corner = 0u; corner < 4u; corner++) {
  let point = quad[corner];
  cornersValid = cornersValid && isFiniteBits(point.x) && isFiniteBits(point.y) &&
    all(abs(point) <= vec2<f32>(${MAXIMUM_CURVILINEAR_CORNER_COORDINATE}.0));
}
// Keep finite bounds for an uncertified split. Only its candidate destinations
// receive an arithmetic failure when preparation attempts to use it.
if (cornersValid && splitQuad(quad).winding != 0) {
  lower = min(min(quad[0], quad[1]), min(quad[2], quad[3]));
  upper = max(max(quad[0], quad[1]), max(quad[2], quad[3]));
} else {
  atomicStore(&invalidGeometry[invalidGeometryOffset], 1u);
}
// Publish finite bounds even on failure. The query checks the geometry flag before traversal.
sourceMinima[sourceMinimaOffset + 2u * index] = lower.x;
sourceMinima[sourceMinimaOffset + 2u * index + 1u] = lower.y;
sourceMaxima[sourceMaximaOffset + 2u * index] = upper.x;
sourceMaxima[sourceMaximaOffset + 2u * index + 1u] = upper.y;`
    }),
    ...hierarchy.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      invocationCount: plan.destinationCount,
      bindings: [
        rasterBinding('corners', corners),
        rasterBinding('nodeMinima', hierarchy.nodeMinima),
        rasterBinding('nodeMaxima', hierarchy.nodeMaxima),
        rasterBinding('invalidGeometry', invalidGeometry),
        rasterBinding('indices', weights.indices, true),
        rasterBinding('areas', weights.areas, true),
        rasterBinding('geometryStatus', weights.status, true)
      ],
      declarations: `${CURVILINEAR_QUAD_WGSL}
${CURVILINEAR_UNIT_CELL_CLIPPING_WGSL}`,
      body: `let statusWord = geometryStatusOffset + 2u * index;
geometryStatus[statusWord] = 0u;
if (invalidGeometry[invalidGeometryOffset] != 0u) {
  geometryStatus[statusWord + 1u] = ${STATUS.invalidGeometry}u;
  return;
}
let lower = vec2<f32>(f32(index % ${destinationWidth}u), f32(index / ${destinationWidth}u));
let upper = lower + vec2<f32>(1.0);
var stack: array<u32, ${plan.levelCount}>;
stack[0] = 0u;
var stackSize = 1u;
var overlapCount = 0u;
for (var visit = 0u; visit < ${plan.maximumNodeVisits}u; visit++) {
  if (stackSize == 0u) { break; }
  stackSize--;
  let node = stack[stackSize];
  let minimumWord = nodeMinimaOffset + 2u * node;
  let maximumWord = nodeMaximaOffset + 2u * node;
  let nodeLower = vec2<f32>(nodeMinima[minimumWord], nodeMinima[minimumWord + 1u]);
  let nodeUpper = vec2<f32>(nodeMaxima[maximumWord], nodeMaxima[maximumWord + 1u]);
  if (any(nodeUpper <= lower) || any(nodeLower >= upper)) { continue; }
  // GPUBVH in identity-ID mode is a complete binary heap. Push right before left
  // to visit source rows in ascending order, independent of thread scheduling.
  if (node < ${plan.leafCapacity - 1}u) {
    stack[stackSize] = 2u * node + 2u;
    stack[stackSize + 1u] = 2u * node + 1u;
    stackSize += 2u;
    continue;
  }
  let sourceRow = node - ${plan.leafCapacity - 1}u;
  if (sourceRow >= ${plan.sourceCount}u) { continue; }
  let quad = readQuad(sourceRow);
  let areaPair = getQuadCellWeights(quad, lower, upper);
  if (!isFiniteBits(areaPair.x) || !isFiniteBits(areaPair.y)) {
    geometryStatus[statusWord + 1u] = ${STATUS.arithmeticOverflow}u;
    return;
  }
  if (areaPair.x <= 0.0) { continue; }
  if (overlapCount == ${plan.maximumCandidates}u) {
    geometryStatus[statusWord + 1u] = ${STATUS.candidateOverflow}u;
    return;
  }
  let slot = index * ${plan.maximumCandidates}u + overlapCount;
  indices[indicesOffset + slot] = sourceRow;
  areas[areasOffset + 2u * slot] = areaPair.x;
  areas[areasOffset + 2u * slot + 1u] = areaPair.y;
  overlapCount++;
}
if (stackSize != 0u) {
  geometryStatus[statusWord + 1u] = ${STATUS.candidateOverflow}u;
  return;
}
geometryStatus[statusWord] = overlapCount;
geometryStatus[statusWord + 1u] = ${STATUS.success}u;`
    })
  ];
}

export function getCurvilinearRemappingApplyNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: ReturnType<typeof snapshotCurvilinearRemappingProps>,
  plan: CurvilinearRemappingPlan,
  weights: GPURasterCurvilinearPreparedWeights
): GPUCommandNode<Parameters> {
  const {mask, normalization, output, values} = props;
  return createWGSLKernelNode(graph, {
    id: `${id}-apply`,
    operation: OPERATION,
    invocationCount: plan.destinationCount,
    bindings: [
      rasterBinding('values', values),
      ...(mask ? [rasterBinding('mask', mask)] : []),
      rasterBinding('indices', weights.indices),
      rasterBinding('areas', weights.areas),
      rasterBinding('geometryStatus', weights.status),
      rasterBinding('result', output.values, true),
      rasterBinding('coveredArea', output.coveredArea, true),
      rasterBinding('status', output.status, true)
    ],
    declarations: `${RASTER_FINITE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${CURVILINEAR_ARITHMETIC_GUARDS_WGSL}`,
    body: `let statusWord = geometryStatusOffset + 2u * index;
let overlapCount = geometryStatus[statusWord];
var code = geometryStatus[statusWord + 1u];
var value = missing();
var area = missing();
if (code == ${STATUS.success}u) {
  var numerator = 0.0;
  var correction = 0.0;
  var support = 0.0;
  var arithmeticIssue = false;
  if (overlapCount > ${plan.maximumCandidates}u) { code = ${STATUS.candidateOverflow}u; }
  for (var candidate = 0u; candidate < ${plan.maximumCandidates}u; candidate++) {
    if (candidate >= overlapCount || code != ${STATUS.success}u) { break; }
    let slot = index * ${plan.maximumCandidates}u + candidate;
    let sourceRow = indices[indicesOffset + slot];
    if (sourceRow >= ${plan.sourceCount}u) {
      code = ${STATUS.invalidGeometry}u;
      break;
    }
    let observation = values[valuesOffset + sourceRow];
    if (!finite(observation)${mask ? ' || mask[maskOffset + sourceRow] == 0u' : ''}) { continue; }
    let areaWord = areasOffset + 2u * slot;
    let overlap = areas[areaWord];
    support += overlap;
    if (arithmeticIssue) { continue; }
    let weight = ${normalization === 'extensive' ? 'areas[areaWord + 1u]' : 'overlap'};
    if ((weight <= 0.0 && observation != 0.0) || !normalProductIsSafe(observation, weight)) {
      arithmeticIssue = true;
      continue;
    }
    let contribution = observation * weight;
    if (!additionIsSafe(numerator, contribution)) {
      arithmeticIssue = true;
      continue;
    }
    let next = numerator + contribution;
    let roundingError = getAdditionRoundingError(numerator, contribution, next);
    if (!additionIsSafe(correction, roundingError)) {
      arithmeticIssue = true;
      continue;
    }
    correction += roundingError;
    numerator = next;
  }
  if (code == ${STATUS.success}u) {
    area = support;
    if (support == 0.0) {
      code = ${STATUS.noValidOverlap}u;
    } else if (arithmeticIssue || !additionIsSafe(numerator, correction)) {
      code = ${STATUS.arithmeticOverflow}u;
    } else {
      let total = numerator + correction;
      ${
        normalization === 'covered-area'
          ? `
      // Allow slack for rounding in the scale and the shader division near overflow.
      if (support < 1.0 && abs(total) >= support * 3.402822e38) {
        code = ${STATUS.arithmeticOverflow}u;
      } else {
        value = total / support;
      }`
          : 'value = total;'
      }
      if (code == ${STATUS.success}u && !finite(value)) {
        code = ${STATUS.arithmeticOverflow}u;
        value = missing();
      }
    }
  }
}
result[resultOffset + index] = value;
coveredArea[coveredAreaOffset + index] = area;
status[statusOffset + index] = code;`
  });
}

/** Scale the support separately so the masked apply pass stays within eight storage bindings. */
export function getCurvilinearRemappingAreaNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: ReturnType<typeof snapshotCurvilinearRemappingProps>,
  destinationCount: number
): GPUCommandNode<Parameters> {
  const {output, parameters} = props;
  return createWGSLKernelNode(graph, {
    id: `${id}-scale-area`,
    operation: OPERATION,
    invocationCount: destinationCount,
    bindings: [
      rasterBinding('parameters', parameters),
      rasterBinding('result', output.values, true),
      rasterBinding('coveredArea', output.coveredArea, true),
      rasterBinding('status', output.status, true)
    ],
    declarations: `${RASTER_FINITE_WGSL}
${CURVILINEAR_ARITHMETIC_GUARDS_WGSL}`,
    body: `let support = coveredArea[coveredAreaOffset + index];
if (!finite(support) || support == 0.0) { return; }
let areaScale = parameters[parametersOffset];
if (!finite(areaScale) || areaScale < 1.1754943508222875e-38 ||
    !normalProductIsSafe(support, areaScale)) {
  coveredArea[coveredAreaOffset + index] = missing();
  result[resultOffset + index] = missing();
  status[statusOffset + index] = ${STATUS.arithmeticOverflow}u;
  return;
}
coveredArea[coveredAreaOffset + index] = support * areaScale;`
  });
}
