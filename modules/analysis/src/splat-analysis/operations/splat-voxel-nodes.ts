// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_DENSITY_AFFINE_OFFSET_WGSL, SPLAT_DENSITY_SUPPORT_WGSL} from './splat-density-wgsl';
import {SPLAT_FRAME_DYADIC_WGSL} from './splat-frame-dyadic-wgsl';
import {GPU_SPLAT_MAXIMUM_ALPHA} from './splat-limits';
import type {GPUSplatScene} from './splat-scene';
import type {GPUSplatToVoxelGridOutput} from './gpu-splat-to-voxel-grid';
import type {GPUSplatVoxelGrid} from './splat-voxel-grid';

/** Scratch words for the invalid-row count, truncated-row count and frame validity. @internal */
export const SPLAT_VOXEL_DIAGNOSTIC_WORDS = 3;

/** Scratch stride, with fixed-point sums stored as three uint32 words. @internal */
export function getSplatVoxelScratchStride(output: GPUSplatToVoxelGridOutput): number {
  return (
    (Number(Boolean(output.density)) + Number(Boolean(output.occupancy))) * FIXED_POINT_WORD_COUNT +
    Number(Boolean(output.count))
  );
}

/** Graph-declaration inputs after construction and binding preflight. @internal */
export type SplatVoxelNodeProps = {
  id: string;
  scene: GPUSplatScene;
  dimensions: GPUSplatVoxelGrid['dimensions'];
  cellCount: number;
  maximumReachCells: number;
  parameters?: GraphDataView<'float32'>;
  initialValues: Float32Array;
  output: GPUSplatToVoxelGridOutput;
  densityUnitExponent: number;
  occupancyUnitExponent: number;
};

const OPERATION = 'GPUSplatToVoxelGrid';

const COUNT_DECLARATIONS = /* wgsl */ `
${SPLAT_DENSITY_SUPPORT_WGSL}
${SPLAT_FRAME_DYADIC_WGSL}
fn isVoxelAxisCoincident(centre: f32, cellSize: f32, origin: f32, position: f32) -> bool {
  let step = getFrameProduct(centre, cellSize);
  let base = getFrameProduct(origin, 1.0);
  let negativePosition = getFrameProduct(position, -1.0);
  let zero = FRAME_DYADIC_ZERO;
  // Sum the two largest terms first. If they cancel, a much smaller third term cannot be lost
  // during alignment. If they leave a residual, equality still requires matching exponents.
  if (step.exponent <= min(base.exponent, negativePosition.exponent)) {
    let difference = sumFrameTerms(base, negativePosition, zero, zero, zero);
    return sumFrameTerms(difference, step, zero, zero, zero).words.x == 0u;
  }
  if (base.exponent <= min(step.exponent, negativePosition.exponent)) {
    let difference = sumFrameTerms(step, negativePosition, zero, zero, zero);
    return sumFrameTerms(difference, base, zero, zero, zero).words.x == 0u;
  }
  let partial = sumFrameTerms(step, base, zero, zero, zero);
  return sumFrameTerms(partial, negativePosition, zero, zero, zero).words.x == 0u;
}
fn isVoxelCentreCoincident(index: vec3f, cellSize: f32, origin: vec3f, position: vec3f) -> bool {
  let centre = index + vec3f(0.5);
  return isVoxelAxisCoincident(centre.x, cellSize, origin.x, position.x) &&
    isVoxelAxisCoincident(centre.y, cellSize, origin.y, position.y) &&
    isVoxelAxisCoincident(centre.z, cellSize, origin.z, position.z);
}
`;

const SCATTER_DECLARATIONS = /* wgsl */ `
const DISPLACEMENT_SCALE: f32 = 0.0000152587890625; // 2^-16
fn isVoxelVectorFinite(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}
fn getVoxelCellCoordinate(position: f32, origin: f32, cellSize: f32) -> f32 {
  // Halve before subtracting if the finite inputs have a nonfinite difference.
  let difference = position - origin;
  if (isSplatFinite(difference)) {
    return getScaledQuotient(difference, cellSize, 1.0, 0);
  }
  return getScaledQuotient(position * 0.5 - origin * 0.5, cellSize, 1.0, 1);
}
struct VoxelAxisSpread {
  largest: f32,
  normalizedLength: f32,
}
fn getVoxelAxisSpread(axis: vec3f, scale: vec3f) -> VoxelAxisSpread {
  let weighted = min(abs(axis), vec3f(1.0)) * scale;
  let largest = max(weighted.x, max(weighted.y, weighted.z));
  if (!(largest > 0.0)) { return VoxelAxisSpread(0.0, 1.0); }
  let normalizedLength = length(vec3f(getScaledQuotient(weighted.x, largest, 1.0, 0),
    getScaledQuotient(weighted.y, largest, 1.0, 0), getScaledQuotient(weighted.z, largest, 1.0, 0)));
  return VoxelAxisSpread(largest, normalizedLength);
}
fn getVoxelRadius(spread: VoxelAxisSpread, cellSize: f32, inverseSupport: f32) -> f32 {
  let scaleParts = frexp(spread.largest);
  return getScaledQuotient(spread.normalizedLength * scaleParts.fract, cellSize, inverseSupport, scaleParts.exp);
}
struct VoxelDisplacement {
  offset: vec3f,
  power: i32,
}
fn getVoxelDisplacement(index: vec3f, cellSize: f32, anchor: vec3f, remainder: vec3f,
    scaledAnchor: vec3f) -> VoxelDisplacement {
  let centre = index + vec3f(0.5);
  let offset = fma(centre, vec3f(cellSize), anchor) + remainder;
  // Keep the affine (at most 8192 cell steps) and the rotation dot products finite
  // when a large scene displacement overflows. Restore the scale in the quotient.
  if (!isVoxelVectorFinite(offset) || any(abs(offset) > vec3f(0x1p126f))) {
    let scaledOffset = fma(centre, vec3f(cellSize * DISPLACEMENT_SCALE), scaledAnchor) +
      remainder * DISPLACEMENT_SCALE;
    return VoxelDisplacement(scaledOffset, 16);
  }
  return VoxelDisplacement(offset, 0);
}
fn voxelAxisContains(offset: f32, power: i32, spread: VoxelAxisSpread, supportSquared: f32) -> bool {
  if (offset == 0.0) { return true; }
  if (!isSplatFinite(offset) || !(spread.largest > 0.0)) { return false; }
  let normalized = getScaledQuotient(offset, spread.largest, spread.normalizedLength, power);
  let squared = normalized * normalized;
  return isSplatFinite(squared) && squared <= supportSquared;
}
fn getVoxelAxesMembership(displacement: VoxelDisplacement, xSpread: VoxelAxisSpread,
    ySpread: VoxelAxisSpread, zSpread: VoxelAxisSpread, supportSquared: f32) -> vec3<bool> {
  return vec3<bool>(
    voxelAxisContains(displacement.offset.x, displacement.power, xSpread, supportSquared),
    voxelAxisContains(displacement.offset.y, displacement.power, ySpread, supportSquared),
    voxelAxisContains(displacement.offset.z, displacement.power, zSpread, supportSquared)
  );
}
fn isVoxelAxisAligned(axis: vec3f) -> bool {
  let magnitude = abs(axis);
  return all(magnitude == select(vec3f(0.0), vec3f(1.0), magnitude > vec3f(0.0))) &&
    dot(magnitude, magnitude) == 1.0;
}
fn getVoxelLogDepth(alpha: f32) -> f32 {
  // The first eight terms of -log1p(-alpha) avoid cancellation in 1 - alpha.
  // For alpha <= 1/8 the tail is at most alpha^9 / (9 * (1 - alpha)).
  if (alpha <= 0.125) {
    let high = 0.2 + alpha * (1.0 / 6.0 + alpha * (1.0 / 7.0 + alpha * 0.125));
    let low = 0.5 + alpha * (1.0 / 3.0 + alpha * (0.25 + alpha * high));
    return alpha * (1.0 + alpha * low);
  }
  return -log(1.0 - alpha);
}
`;

const FINISH_DECLARATIONS = /* wgsl */ `
fn getVoxelOccupancy(logDepth: f32) -> f32 {
  // Avoid cancellation in 1 - exp(-logDepth) for very small optical depths.
  if (logDepth < 0.000244140625) { return logDepth - 0.5 * logDepth * logDepth; }
  return 1.0 - exp(-logDepth);
}
`;

/** Declares per-frame clear, bounded row scatter, field decode and status publication. @internal */
export function getSplatVoxelNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SplatVoxelNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, cellCount, scene, output, dimensions, initialValues} = props;
  const [columns, rows, layers] = dimensions;
  const scratchStride = getSplatVoxelScratchStride(output);
  const occupancySlotOffset = output.density ? cellCount : 0;
  const countWordOffset = (scratchStride - 1) * cellCount;
  const scratch = createTransientView(graph, `${id}-sums`, 'uint32', cellCount * scratchStride);
  const diagnostics = createTransientView(
    graph,
    `${id}-diagnostics`,
    'uint32',
    SPLAT_VOXEL_DIAGNOSTIC_WORDS
  );
  const {parameters, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-initial-parameters`,
    props.parameters ?? initialValues
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-clear`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('sums', scratch, 'read_write'),
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write'),
        getWGSLKernelBinding('parameters', parameters)
      ],
      invocationCount: scratch.length,
      declarations: SPLAT_COVARIANCE_WGSL,
      body: /* wgsl */ `
        sums[sumsOffset + index] = 0u;
        if (index == 0u) {
          diagnostics[diagnosticsOffset] = 0u;
          diagnostics[diagnosticsOffset + 1u] = 0u;
          let cellSize = parameters[parametersOffset + 3u];
          let supportWord = bitcast<u32>(parameters[parametersOffset + 4u]);
          let minimumAlphaWord = bitcast<u32>(parameters[parametersOffset + 5u]);
          // Support in [2^-63, 2^64) has a finite, normal float32 square.
          let valid: bool = isSplatFinite(parameters[parametersOffset]) &&
            isSplatFinite(parameters[parametersOffset + 1u]) &&
            isSplatFinite(parameters[parametersOffset + 2u]) &&
            bitcast<u32>(cellSize) >= 0x00800000u && bitcast<u32>(cellSize) < 0x7f800000u &&
            supportWord >= 0x20000000u && supportWord < 0x5f800000u &&
            (minimumAlphaWord <= 0x3f800000u || minimumAlphaWord == 0x80000000u);
          diagnostics[diagnosticsOffset + 2u] = select(0u, 1u, valid);
        }`
    })
  );

  if (scene.positions.length > 0) {
    // Place each requested field in its own contiguous plane inside the scratch binding.
    const addDensity = output.density
      ? `addFixedPointToSums(cellIndex, quantizeFixedPoint(term, DENSITY_UNIT_EXPONENT));`
      : '';
    const addOccupancy = output.occupancy
      ? `let alpha = min(${GPU_SPLAT_MAXIMUM_ALPHA}, term);
        addFixedPointToSums(cellIndex + ${occupancySlotOffset}u, quantizeFixedPoint(getVoxelLogDepth(alpha), OCCUPANCY_UNIT_EXPONENT));`
      : '';
    const addCount = output.count
      ? `let opacityWord = bitcast<u32>(opacity);
              let coincident = (minimumAlphaWord & 0x7fffffffu) != 0u && opacityWord == minimumAlphaWord &&
                isVoxelCentreCoincident(voxelIndex, cellSize, origin, position);
              if (getSplatDensitySupports(distanceSquared, opacityWord, minimumAlphaWord, coincident)) {
                atomicAdd(&sums[sumsOffset + cellIndex + ${countWordOffset}u], 1u);
              }`
      : '';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-scatter`,
        operation: OPERATION,
        bindings: [
          getWGSLKernelBinding('positions', scene.positions),
          getWGSLKernelBinding('scales', scene.scales),
          getWGSLKernelBinding('rotations', scene.rotations),
          getWGSLKernelBinding('opacities', scene.opacities),
          ...(scene.mask ? [getWGSLKernelBinding('mask', scene.mask)] : []),
          getWGSLKernelBinding('parameters', parameters),
          getWGSLKernelBinding('sums', scratch, 'atomic'),
          getWGSLKernelBinding('diagnostics', diagnostics, 'atomic')
        ],
        // contract-allow: single-invocation Parallel scatter owns one splat row; each of its
        // three voxel axes is clipped to the construction-validated GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS = 8 (at most 17 centres per axis).
        invocationCount: scene.positions.length,
        declarations: /* wgsl */ `
        override GRID_COLUMNS: u32;
        override GRID_ROWS: u32;
        override GRID_LAYERS: u32;
        override MAXIMUM_REACH_CELLS: u32;
        ${output.density ? 'override DENSITY_UNIT_EXPONENT: i32;' : ''}
        ${output.occupancy ? 'override OCCUPANCY_UNIT_EXPONENT: i32;' : ''}
        ${SPLAT_COVARIANCE_WGSL}
        ${SPLAT_DENSITY_AFFINE_OFFSET_WGSL}
        ${output.count ? COUNT_DECLARATIONS : ''}
        ${SCALED_QUOTIENT_WGSL}
        ${FIXED_POINT_WGSL}
        ${getFixedPointAtomicAddWGSL('sums')}
        ${SCATTER_DECLARATIONS}`,
        constants: {
          GRID_COLUMNS: columns,
          GRID_ROWS: rows,
          GRID_LAYERS: layers,
          MAXIMUM_REACH_CELLS: props.maximumReachCells,
          ...(output.density ? {DENSITY_UNIT_EXPONENT: props.densityUnitExponent} : {}),
          ...(output.occupancy ? {OCCUPANCY_UNIT_EXPONENT: props.occupancyUnitExponent} : {})
        },
        body: /* wgsl */ `
        ${scene.mask ? 'if (mask[maskOffset + index] == 0u) { return; }' : ''}
        let positionAddress = positionsOffset + index * 3u;
        let scaleAddress = scalesOffset + index * 3u;
        let position = vec3f(positions[positionAddress], positions[positionAddress + 1u],
          positions[positionAddress + 2u]);
        let scale = vec3f(scales[scaleAddress], scales[scaleAddress + 1u], scales[scaleAddress + 2u]);
        let rotationAddress = rotationsOffset + index * 4u;
        let rotation = vec4f(rotations[rotationAddress], rotations[rotationAddress + 1u],
          rotations[rotationAddress + 2u], rotations[rotationAddress + 3u]);
        let opacity = opacities[opacitiesOffset + index];
        if (!isSplatRowValid(position, scale, rotation, opacity)) {
          atomicAdd(&diagnostics[diagnosticsOffset], 1u);
          return;
        }
        if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) == 0u) { return; }

        let origin = vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
          parameters[parametersOffset + 2u]);
        let cellSize = parameters[parametersOffset + 3u];
        let supportSigma = parameters[parametersOffset + 4u];
        let minimumAlphaWord = bitcast<u32>(parameters[parametersOffset + 5u]);

        let gridCentre = vec3f(getVoxelCellCoordinate(position.x, origin.x, cellSize),
          getVoxelCellCoordinate(position.y, origin.y, cellSize),
          getVoxelCellCoordinate(position.z, origin.z, cellSize)) - vec3f(0.5);
        if (!isVoxelVectorFinite(gridCentre)) {
          // Float32 could not localize the centre. Treat the footprint as unresolved.
          atomicAdd(&diagnostics[diagnosticsOffset + 1u], 1u);
          return;
        }
        let axes = getSplatRotationMatrix(rotation);
        let sceneAxes = transpose(axes);
        let axisAligned = isVoxelAxisAligned(axes[0]) && isVoxelAxisAligned(axes[1]) &&
          isVoxelAxisAligned(axes[2]);
        let inverseSupport = 1.0 / supportSigma;
        let xSpread = getVoxelAxisSpread(sceneAxes[0], scale);
        let ySpread = getVoxelAxisSpread(sceneAxes[1], scale);
        let zSpread = getVoxelAxisSpread(sceneAxes[2], scale);
        let radius = vec3f(getVoxelRadius(xSpread, cellSize, inverseSupport),
          getVoxelRadius(ySpread, cellSize, inverseSupport),
          getVoxelRadius(zSpread, cellSize, inverseSupport));
        let last = vec3f(f32(GRID_COLUMNS - 1u), f32(GRID_ROWS - 1u), f32(GRID_LAYERS - 1u));
        // An overflowing radius is conservative over the whole axis. Round outward
        // before converting the other intervals to candidate centres.
        let finiteRadius = vec3<bool>(isSplatFinite(radius.x), isSplatFinite(radius.y),
          isSplatFinite(radius.z));
        let finiteExtent = select(vec3f(0.0), radius, finiteRadius);
        let padding = max(max(abs(gridCentre), finiteExtent), vec3f(1.0)) * 0.000000476837158203125;
        let firstCandidate = select(vec3f(0.0),
          max(ceil((gridCentre - finiteExtent) - padding), vec3f(0.0)), finiteRadius);
        let lastCandidate = select(last, min(floor((gridCentre + finiteExtent) + padding), last),
          finiteRadius);
        if (any(firstCandidate > lastCandidate)) { return; }

        let reach = vec3f(f32(MAXIMUM_REACH_CELLS));
        let reachFirst = ceil(gridCentre - reach);
        let reachLast = floor(gridCentre + reach);
        let clippedFirst = max(firstCandidate, reachFirst);
        let clippedLast = min(lastCandidate, reachLast);
        // Evaluate (cell * cellSize + origin - position) in scene units. Subtract
        // comparable same-sign coordinates first (Sterbenz). Otherwise combine the
        // positive cell step with the larger coordinate before adding the smaller one.
        let sameSign = (origin < vec3f(0.0)) == (position < vec3f(0.0));
        let originFirst = select(abs(origin) >= abs(position),
          abs(origin) * 0.5 > abs(position), sameSign);
        let positionFirst = select(abs(position) > abs(origin),
          abs(position) * 0.5 > abs(origin), sameSign);
        let anchor = select(select(origin - position, origin, originFirst), -position, positionFirst);
        let remainder = select(select(vec3f(0.0), -position, originFirst), origin, positionFirst);
        let scaledOrigin = origin * DISPLACEMENT_SCALE;
        let scaledPosition = position * DISPLACEMENT_SCALE;
        let scaledAnchor = select(select(scaledOrigin - scaledPosition,
          scaledOrigin, originFirst), -scaledPosition, positionFirst);
        let supportSquared = supportSigma * supportSigma;
        let hasLeftCandidates = firstCandidate < reachFirst;
        let hasRightCandidates = lastCandidate > reachLast;
        if (any(hasLeftCandidates) || any(hasRightCandidates)) {
          // Only a signed permutation makes the projected-axis test agree with the
          // scatter's inverse transform at inclusive edges. For other matrices keep
          // the padded bound conservative: a rounded rotation can accept an omitted centre.
          if (!axisAligned) {
            atomicAdd(&diagnostics[diagnosticsOffset + 1u], 1u);
          } else {
            // Refine padding-only candidates in scene units for axis-aligned footprints.
            let belowCentre = clamp(floor(gridCentre), firstCandidate, lastCandidate);
            let aboveCentre = clamp(ceil(gridCentre), firstCandidate, lastCandidate);
            let belowMembership = getVoxelAxesMembership(
              getVoxelDisplacement(belowCentre, cellSize, anchor, remainder, scaledAnchor),
              xSpread, ySpread, zSpread, supportSquared);
            let aboveMembership = getVoxelAxesMembership(
              getVoxelDisplacement(aboveCentre, cellSize, anchor, remainder, scaledAnchor),
              xSpread, ySpread, zSpread, supportSquared);
            if (all(select(aboveMembership, vec3<bool>(true), belowMembership))) {
              let left = clamp(reachFirst - vec3f(1.0), firstCandidate, lastCandidate);
              let right = clamp(reachLast + vec3f(1.0), firstCandidate, lastCandidate);
              let leftMembership = getVoxelAxesMembership(
                getVoxelDisplacement(left, cellSize, anchor, remainder, scaledAnchor),
                xSpread, ySpread, zSpread, supportSquared);
              let rightMembership = getVoxelAxesMembership(
                getVoxelDisplacement(right, cellSize, anchor, remainder, scaledAnchor),
                xSpread, ySpread, zSpread, supportSquared);
              let losesLeft = any(select(vec3<bool>(false), leftMembership, hasLeftCandidates));
              let losesRight = any(select(vec3<bool>(false), rightMembership, hasRightCandidates));
              if (losesLeft || losesRight) { atomicAdd(&diagnostics[diagnosticsOffset + 1u], 1u); }
            }
          }
        }
        if (any(clippedFirst > clippedLast)) { return; }
        // Both clipped endpoints are now inside the grid and span at most 2 * reach + 1.
        let first = vec3u(clippedFirst);
        let finalCell = vec3u(clippedLast);
        let narrowest = min(min(scale.x, scale.y), scale.z);
        // Leave headroom for separate affine terms and both quaternion products in the thin path,
        // including the largest encoded quaternion after the helper's capped power-of-two scale.
        let canCompensate: bool = !axisAligned && cellSize <= 0x1p90f &&
          all(max(abs(origin), abs(position)) <= vec3f(0x1p103f));
        for (var layer = first.z; layer <= finalCell.z; layer++) {
          for (var row = first.y; row <= finalCell.y; row++) {
            for (var column = first.x; column <= finalCell.x; column++) {
              let voxelIndex = vec3f(f32(column), f32(row), f32(layer));
              let displacement = getVoxelDisplacement(voxelIndex, cellSize, anchor, remainder, scaledAnchor);
              var local = sceneAxes * displacement.offset;
              let extent = max(max(abs(displacement.offset.x), abs(displacement.offset.y)),
                abs(displacement.offset.z));
              if (canCompensate && displacement.power == 0 && extent * 0x1p-12f > narrowest) {
                // The rotation can cancel along a thin axis even when the affine offset is exact.
                local = getSplatDensityThinAffineOffset(voxelIndex + vec3f(0.5),
                  cellSize, origin, position, rotation);
              }
              if (!isVoxelVectorFinite(local)) { continue; }
              let normalized = vec3f(
                getScaledQuotient(local.x, scale.x, 1.0, displacement.power),
                getScaledQuotient(local.y, scale.y, 1.0, displacement.power),
                getScaledQuotient(local.z, scale.z, 1.0, displacement.power));
              if (!isVoxelVectorFinite(normalized)) { continue; }
              let distanceSquared = dot(normalized, normalized);
              if (!isSplatFinite(distanceSquared) || distanceSquared > supportSquared) { continue; }

              let term = opacity * exp(-0.5 * distanceSquared);
              let cellIndex = column + GRID_COLUMNS * (row + GRID_ROWS * layer);
              ${addDensity}
              ${addOccupancy}
              ${addCount}
            }
          }
        }`
      })
    );
  }

  const fieldBindings = [
    ...(output.density ? [getWGSLKernelBinding('density', output.density, 'read_write')] : []),
    ...(output.occupancy
      ? [getWGSLKernelBinding('occupancy', output.occupancy, 'read_write')]
      : []),
    ...(output.count ? [getWGSLKernelBinding('count', output.count, 'read_write')] : [])
  ];
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-finish`,
      operation: OPERATION,
      bindings: [getWGSLKernelBinding('sums', scratch), ...fieldBindings],
      invocationCount: cellCount,
      declarations: /* wgsl */ `
      ${output.density ? 'override DENSITY_UNIT_EXPONENT: i32;' : ''}
      ${output.occupancy ? 'override OCCUPANCY_UNIT_EXPONENT: i32;' : ''}
      ${FIXED_POINT_WGSL}
      ${FINISH_DECLARATIONS}
      fn readVoxelSum(address: u32, unitExponent: i32) -> f32 {
        return getFixedPointFloat(vec3u(sums[address], sums[address + 1u], sums[address + 2u]), unitExponent);
      }`,
      constants: {
        ...(output.density ? {DENSITY_UNIT_EXPONENT: props.densityUnitExponent} : {}),
        ...(output.occupancy ? {OCCUPANCY_UNIT_EXPONENT: props.occupancyUnitExponent} : {})
      },
      body: /* wgsl */ `
      ${output.density ? `density[densityOffset + index] = readVoxelSum(sumsOffset + index * ${FIXED_POINT_WORD_COUNT}u, DENSITY_UNIT_EXPONENT);` : ''}
      ${
        output.occupancy
          ? `occupancy[occupancyOffset + index] = getVoxelOccupancy(readVoxelSum(
        sumsOffset + (index + ${occupancySlotOffset}u) * ${FIXED_POINT_WORD_COUNT}u, OCCUPANCY_UNIT_EXPONENT));`
          : ''
      }
      ${output.count ? `count[countOffset + index] = sums[sumsOffset + index + ${countWordOffset}u];` : ''}`
    })
  );

  const {invalidCount, candidateOverflow, approximation, unresolvedCount, complete} = output.status;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics),
        getWGSLKernelBinding('invalidCount', invalidCount, 'read_write'),
        getWGSLKernelBinding('candidateOverflow', candidateOverflow, 'read_write'),
        getWGSLKernelBinding('approximation', approximation, 'read_write'),
        getWGSLKernelBinding('unresolvedCount', unresolvedCount, 'read_write'),
        ...(complete ? [getWGSLKernelBinding('complete', complete, 'read_write')] : [])
      ],
      invocationCount: 1,
      body: /* wgsl */ `
      let unresolvedRows = diagnostics[diagnosticsOffset + 1u];
      let approximationFlag = select(0u, 1u, unresolvedRows > 0u);
      let overflowFlag = max(approximationFlag, 1u - diagnostics[diagnosticsOffset + 2u]);
      invalidCount[invalidCountOffset] = diagnostics[diagnosticsOffset];
      unresolvedCount[unresolvedCountOffset] = unresolvedRows;
      candidateOverflow[candidateOverflowOffset] = overflowFlag;
      approximation[approximationOffset] = approximationFlag;
      ${complete ? 'complete[completeOffset] = 1u - overflowFlag;' : ''}`
    })
  );
  return nodes;
}
