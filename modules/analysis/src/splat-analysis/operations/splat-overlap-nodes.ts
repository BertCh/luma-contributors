// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT as PRODUCER_INCOMPLETE_BITS,
  GPU_NEIGHBORHOOD_STATUS_TRUNCATED as PRODUCER_TRUNCATED_BIT
} from '../../analysis-core/contracts/neighborhoods';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatOverlapProps} from './gpu-splat-overlap';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {
  SPLAT_OVERLAP_COEFFICIENT_WGSL,
  SPLAT_OVERLAP_RESULT_WGSL
} from './splat-overlap-coefficient-wgsl';

/** Row classification flags shared with the public output layout. @internal */
export const SPLAT_OVERLAP_ROW_STATUS = {
  invalid: 1,
  masked: 2,
  truncated: 4,
  incompleteNeighborhood: 8
} as const;
const EXCLUDED_ROW_BITS = SPLAT_OVERLAP_ROW_STATUS.invalid | SPLAT_OVERLAP_ROW_STATUS.masked;
const INCOMPLETE_ROW_BITS =
  SPLAT_OVERLAP_ROW_STATUS.truncated | SPLAT_OVERLAP_ROW_STATUS.incompleteNeighborhood;
const READ_GEOMETRY_WGSL = /* wgsl */ `
fn readPosition(row: u32) -> vec3f {
  let base = positionsOffset + 3u * row;
  return vec3f(positions[base], positions[base + 1u], positions[base + 2u]);
}
fn readScale(row: u32) -> vec3f {
  let base = scalesOffset + 3u * row;
  return vec3f(scales[base], scales[base + 1u], scales[base + 2u]);
}
fn readRotation(row: u32) -> vec4f {
  let base = rotationsOffset + 4u * row;
  return vec4f(rotations[base], rotations[base + 1u], rotations[base + 2u], rotations[base + 3u]);
}
`;

/** Declares one row-parallel overlap walk, summaries and the two scalar reductions. @internal */
export function getSplatOverlapNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  rowCount: number,
  props: GPUSplatOverlapProps,
  parameterValues: GraphDataView<'float32'> | Float32Array
): GPUCommandNode<Parameters>[] {
  const {scene, neighbors, output} = props;
  const {positions, scales, rotations, opacities, mask} = scene;
  const {indices, counts, capacity, status: neighborStatus} = neighbors;
  const {
    overlaps,
    maximumOverlaps,
    maximumOverlapRows,
    overlapSums,
    overlapCounts,
    rowStatus,
    status
  } = output;
  const {candidateOverflow, invalidCount} = status;
  if (rowCount === 0) {
    return [candidateOverflow, invalidCount].map((view, index) =>
      createFillNode(graph, {
        id: `${id}-empty-${index}`,
        operation: id,
        view,
        type: 'u32',
        value: '0u'
      })
    );
  }

  const opacityWeighted = props.weightedBy === 'opacity';
  const {parameters, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    parameterValues
  );
  const incompleteFlags = createTransientView(graph, `${id}-incomplete-flags`, 'uint32', rowCount);
  const invalidFlags = createTransientView(graph, `${id}-invalid-flags`, 'uint32', rowCount);
  const geometryBindings = [
    getWGSLKernelBinding('positions', positions),
    getWGSLKernelBinding('scales', scales),
    getWGSLKernelBinding('rotations', rotations)
  ];
  const countBinding = getWGSLKernelBinding('neighborCounts', counts);
  const neighborBindings = [
    getWGSLKernelBinding('neighborIndices', indices),
    countBinding,
    getWGSLKernelBinding('rowStatus', rowStatus)
  ];
  const neighborWGSL = /* wgsl */ `
const NEIGHBOR_CAPACITY: u32 = ${capacity}u;
const NO_ROW: u32 = 0xffffffffu;
fn isEligibleRow(row: u32) -> bool {
  return (rowStatus[rowStatusOffset + row] & ${EXCLUDED_ROW_BITS}u) == 0u;
}
fn getNeighborRow(row: u32, slot: u32) -> u32 {
  let neighbor = neighborIndices[neighborIndicesOffset + row * NEIGHBOR_CAPACITY + slot];
  if (neighbor >= INVOCATION_COUNT || neighbor == row) { return NO_ROW; }
  return select(NO_ROW, neighbor, isEligibleRow(neighbor));
}
`;
  const classify = createWGSLKernelNode(graph, {
    id: `${id}-classify`,
    operation: id,
    invocationCount: rowCount,
    bindings: [
      ...geometryBindings,
      getWGSLKernelBinding('opacities', opacities),
      ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
      countBinding,
      ...(neighborStatus ? [getWGSLKernelBinding('neighborStatus', neighborStatus)] : []),
      getWGSLKernelBinding('rowStatus', rowStatus, 'read_write')
    ],
    declarations: SPLAT_COVARIANCE_WGSL + READ_GEOMETRY_WGSL,
    body: /* wgsl */ `
      var flags = select(0u, ${SPLAT_OVERLAP_ROW_STATUS.truncated}u,
        neighborCounts[neighborCountsOffset + index] > ${capacity}u);
      ${
        neighborStatus
          ? `
        let producerFlags = neighborStatus[neighborStatusOffset + index];
        flags |= select(0u, ${SPLAT_OVERLAP_ROW_STATUS.truncated}u,
          (producerFlags & ${PRODUCER_TRUNCATED_BIT}u) != 0u);
        flags |= select(0u, ${SPLAT_OVERLAP_ROW_STATUS.incompleteNeighborhood}u,
          (producerFlags & ${PRODUCER_INCOMPLETE_BITS}u) != 0u);`
          : ''
      }
      ${
        mask
          ? `
        if (mask[maskOffset + index] == 0u) {
          rowStatus[rowStatusOffset + index] = flags | ${SPLAT_OVERLAP_ROW_STATUS.masked}u;
          return;
        }`
          : ''
      }
      if (!isSplatRowValid(readPosition(index), readScale(index), readRotation(index),
          opacities[opacitiesOffset + index])) {
        flags |= ${SPLAT_OVERLAP_ROW_STATUS.invalid}u;
      }
      rowStatus[rowStatusOffset + index] = flags;`
  });

  const pairs = createWGSLKernelNode(graph, {
    id: `${id}-pairs`,
    operation: id,
    // contract-allow: single-invocation: Each row walks only the construction-validated GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64 list slots.
    invocationCount: rowCount,
    bindings: [
      ...geometryBindings,
      ...(opacityWeighted ? [getWGSLKernelBinding('opacities', opacities)] : []),
      ...neighborBindings,
      getWGSLKernelBinding('overlaps', overlaps, 'read_write')
    ],
    declarations:
      SPLAT_COVARIANCE_WGSL + READ_GEOMETRY_WGSL + SPLAT_OVERLAP_COEFFICIENT_WGSL + neighborWGSL,
    body: /* wgsl */ `
      let base = overlapsOffset + index * NEIGHBOR_CAPACITY;
      var listed = 0u;
      if (isEligibleRow(index)) {
        listed = min(neighborCounts[neighborCountsOffset + index], NEIGHBOR_CAPACITY);
      }
      if (listed > 0u) {
        let position = readPosition(index);
        let scale = readScale(index);
        let rotation = readRotation(index);
        let axes = getSplatOverlapAxes(scale, rotation);
        ${opacityWeighted ? 'let opacity = opacities[opacitiesOffset + index];' : ''}
        for (var slot = 0u; slot < listed; slot++) {
          let neighbor = getNeighborRow(index, slot);
          var overlap = 0.0;
          if (neighbor != NO_ROW) {
            ${
              opacityWeighted
                ? `
            let otherOpacity = opacities[opacitiesOffset + neighbor];
            // Test the operands so positive opacities that underflow in multiplication still
            // require a resolved coefficient. Mask off the sign bit to accept either zero.
            let opacityWords = bitcast<vec2u>(vec2f(opacity, otherOpacity)) & vec2u(0x7fffffffu);
            if (any(opacityWords == vec2u(0u))) {
              overlaps[base + slot] = 0.0;
              continue;
            }`
                : ''
            }
            let otherScale = readScale(neighbor);
            let otherRotation = readRotation(neighbor);
            overlap = getSplatBhattacharyyaCoefficient(position - readPosition(neighbor),
              scale, rotation, axes, otherScale, otherRotation, getSplatOverlapAxes(otherScale, otherRotation));
            ${
              opacityWeighted
                ? 'if (!isSplatOverlapUnresolved(overlap)) { overlap *= (opacity * otherOpacity); }'
                : ''
            }
          }
          overlaps[base + slot] = overlap;
        }
      }
      for (var slot = listed; slot < NEIGHBOR_CAPACITY; slot++) {
        overlaps[base + slot] = 0.0;
      }`
  });

  const rowSummary = createWGSLKernelNode(graph, {
    id: `${id}-row-summary`,
    operation: id,
    // contract-allow: single-invocation: Each row scans at most the construction-validated GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64 list slots.
    invocationCount: rowCount,
    bindings: [
      ...neighborBindings,
      getWGSLKernelBinding('overlaps', overlaps),
      getWGSLKernelBinding('maximumOverlaps', maximumOverlaps, 'read_write'),
      getWGSLKernelBinding('maximumOverlapRows', maximumOverlapRows, 'read_write'),
      getWGSLKernelBinding('overlapSums', overlapSums, 'read_write')
    ],
    declarations: neighborWGSL + SPLAT_OVERLAP_RESULT_WGSL,
    body: /* wgsl */ `
      let base = overlapsOffset + index * NEIGHBOR_CAPACITY;
      var best = 0.0;
      var bestRow = NO_ROW;
      var total = 0.0;
      var unresolved = false;
      if (isEligibleRow(index)) {
        let listed = min(neighborCounts[neighborCountsOffset + index], NEIGHBOR_CAPACITY);
        for (var slot = 0u; slot < listed; slot++) {
          let neighbor = getNeighborRow(index, slot);
          if (neighbor == NO_ROW) { continue; }
          let value = overlaps[base + slot];
          if (isSplatOverlapUnresolved(value)) {
            unresolved = true;
            continue;
          }
          total += value;
          if (value > best || (value == best && neighbor < bestRow)) {
            best = value;
            bestRow = neighbor;
          }
        }
      }
      if (unresolved) {
        best = getUnresolvedSplatOverlap();
        bestRow = NO_ROW;
      }
      maximumOverlaps[maximumOverlapsOffset + index] = best;
      maximumOverlapRows[maximumOverlapRowsOffset + index] = bestRow;
      overlapSums[overlapSumsOffset + index] = total;`
  });

  const threshold = createWGSLKernelNode(graph, {
    id: `${id}-threshold-and-flags`,
    operation: id,
    // contract-allow: single-invocation: Each row scans at most the construction-validated GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64 list slots.
    invocationCount: rowCount,
    bindings: [
      ...neighborBindings,
      getWGSLKernelBinding('overlaps', overlaps),
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('overlapCounts', overlapCounts, 'read_write'),
      getWGSLKernelBinding('incompleteFlags', incompleteFlags, 'read_write'),
      getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write')
    ],
    declarations: neighborWGSL + SPLAT_OVERLAP_RESULT_WGSL,
    body: /* wgsl */ `
      let base = overlapsOffset + index * NEIGHBOR_CAPACITY;
      let minimumOverlap = parameters[parametersOffset];
      var count = 0u;
      var unresolved = false;
      if (isEligibleRow(index)) {
        let listed = min(neighborCounts[neighborCountsOffset + index], NEIGHBOR_CAPACITY);
        for (var slot = 0u; slot < listed; slot++) {
          if (getNeighborRow(index, slot) == NO_ROW) { continue; }
          let value = overlaps[base + slot];
          if (isSplatOverlapUnresolved(value)) {
            unresolved = true;
            continue;
          }
          if (value >= minimumOverlap) { count++; }
        }
      }
      overlapCounts[overlapCountsOffset + index] = count;
      let flags = rowStatus[rowStatusOffset + index];
      incompleteFlags[incompleteFlagsOffset + index] = u32(unresolved || (flags & ${INCOMPLETE_ROW_BITS}u) != 0u);
      invalidFlags[invalidFlagsOffset + index] = u32((flags & ${SPLAT_OVERLAP_ROW_STATUS.invalid}u) != 0u);`
  });

  return [
    ...parameterNodes,
    classify,
    pairs,
    rowSummary,
    threshold,
    ...new GPUReduction({
      id: `${id}-candidate-overflow`,
      input: incompleteFlags,
      output: candidateOverflow,
      operation: 'max'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      input: invalidFlags,
      output: invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
}
