// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandNode, GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getVolumeDimensions,
  VOLUME_DIMENSIONS_WGSL,
  VOLUME_GRID_WGSL
} from '../voxelization-kernels';
import type {GPUVolumeVoxelizationGrid} from '../voxelization-parameters';
import {DEPTH_TSDF_GRID_LIMITS_WGSL} from './depth-tsdf-fusion-parameters';
import type {GPUTSDFESDFOutput} from './gpu-tsdf-esdf';

const OPERATION = 'GPUTSDFESDF';

export type TSDFESDFConfiguration = {
  grid: GPUVolumeVoxelizationGrid;
  cellCount: number;
  distances: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  maximumDistanceInVoxels: number;
  inputComplete?: GPUStatusScalar;
  output: GPUTSDFESDFOutput;
};

const SAMPLE_WGSL = /* wgsl */ `
const TSDF_MAGNITUDE_MASK: u32 = 0x7fffffffu;
fn isObservedSample(row: u32) -> bool {
  let magnitude = bitcast<u32>(tsdf[tsdfOffset + row]) & TSDF_MAGNITUDE_MASK;
  return sourceValidity[sourceValidityOffset + row] != 0u && magnitude <= 0x3f800000u;
}
`;

const CROSSING_WGSL = /* wgsl */ `
// Scale by 2^126 without float arithmetic on subnormal operands. For a normal
// magnitude the exponent adjustment is exact. A subnormal mantissa counts units of 2^-149.
fn getScaledSeedMagnitude(magnitude: u32) -> f32 {
  if (magnitude < 0x00800000u) {
    return f32(magnitude) * 0.00000011920928955078125;
  }
  return bitcast<f32>(magnitude + 0x3f000000u);
}
fn getTSDFCrossingFraction(nearMagnitude: u32, farMagnitude: u32) -> f32 {
  if (nearMagnitude < 0x00800000u) {
    let nearScaled = getScaledSeedMagnitude(nearMagnitude);
    let farScaled = getScaledSeedMagnitude(farMagnitude);
    return nearScaled / (nearScaled + farScaled);
  }
  let nearValue = bitcast<f32>(nearMagnitude);
  let farValue = bitcast<f32>(farMagnitude);
  return nearValue / (nearValue + farValue);
}
fn getAxialSquaredDistance(anchor: f32, fraction: f32) -> vec2f {
  // Expand (anchor + fraction)^2 without rounding the fraction into the anchor.
  // Normalize to an integer and a remainder in [-0.5, 0.5) for lexicographic minima.
  let correction = (2.0 * anchor + fraction) * fraction;
  let integerCorrection = round(correction);
  let remainder = correction - integerCorrection;
  let carry = remainder == 0.5;
  return vec2f(
    anchor * anchor + integerCorrection + select(0.0, 1.0, carry),
    select(remainder, -0.5, carry)
  );
}
`;

const DISTANCE_PAIR_WGSL = /* wgsl */ `
override RADIUS: u32;
fn getMissingSquaredDistance() -> vec2f {
  return vec2f(f32(RADIUS * RADIUS + 1u), 0.0);
}
fn nearerSquaredDistance(first: vec2f, second: vec2f) -> vec2f {
  return select(first, second, second.x < first.x || (second.x == first.x && second.y < first.y));
}
`;

const SEARCH_WGSL = /* wgsl */ `
${VOLUME_DIMENSIONS_WGSL}
${DISTANCE_PAIR_WGSL}
override SEARCH_AXIS: u32;
fn isSearchEnabled() -> bool {
  return prepared[preparedOffset] == 0.0 && prepared[preparedOffset + 1u] == 0.0;
}
fn getQueryCell(row: u32) -> vec3u {
  return vec3u(row % WIDTH, (row / WIDTH) % HEIGHT, row / (WIDTH * HEIGHT));
}
fn getSearchAxisEnd() -> u32 {
  return vec3u(WIDTH, HEIGHT, DEPTH)[SEARCH_AXIS];
}
fn getFirstCandidate(centre: u32) -> u32 {
  return max(centre, RADIUS) - RADIUS;
}
fn getLastCandidate(centre: u32) -> u32 {
  return min(centre + RADIUS, getSearchAxisEnd() - 1u);
}
`;

// Each orientation's seeds have an integer coordinate on the other two axes. Minimize the
// squared subvoxel displacement on the seed axis first, then add squared integer displacements
// with two separable min-filters. The integer part and signed remainder travel separately
// through these passes, so radius admission can compare the remainder to the integer budget.
// Merge the three orientations only after all axes are searched.
export function createTSDFESDFNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: TSDFESDFConfiguration
): GPUCommandNode<Parameters>[] {
  const {grid, cellCount, distances, validity, maximumDistanceInVoxels, inputComplete, output} =
    configuration;
  const internalId = `${id}-internal`;
  const prepared = createContributorTransientView(graph, `${internalId}-prepared`, 'float32', 3);
  const firstMinimum = createContributorTransientView(
    graph,
    `${internalId}-first`,
    'float32x2',
    cellCount
  );
  const secondMinimum = createContributorTransientView(
    graph,
    `${internalId}-second`,
    'float32x2',
    cellCount
  );
  const best = createContributorTransientView(graph, `${internalId}-best`, 'float32x2', cellCount);
  const preparedBinding = getWGSLKernelBinding('prepared', prepared);
  const fieldBindings = [
    getWGSLKernelBinding('tsdf', distances),
    getWGSLKernelBinding('sourceValidity', validity)
  ];
  const searchConstants = {...getVolumeDimensions(grid), RADIUS: maximumDistanceInVoxels};
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', grid.parameters),
        getWGSLKernelBinding('prepared', prepared, 'read_write'),
        ...(inputComplete === undefined
          ? []
          : [getWGSLKernelBinding('inputComplete', inputComplete)])
      ],
      declarations: VOLUME_GRID_WGSL + DEPTH_TSDF_GRID_LIMITS_WGSL,
      body: /* wgsl */ `
prepared[preparedOffset] = select(1.0, 0.0, hasUsableTSDFPlacement());
prepared[preparedOffset + 1u] = ${inputComplete === undefined ? '0.0' : 'select(0.0, 1.0, inputComplete[inputCompleteOffset] != 1u)'};
prepared[preparedOffset + 2u] = getVoxelSize();
`
    })
  ];
  for (let seedAxis = 0; seedAxis < 3; seedAxis++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-edges-${seedAxis}`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          preparedBinding,
          ...fieldBindings,
          getWGSLKernelBinding('minima', firstMinimum, 'read_write')
        ],
        constants: {...searchConstants, SEARCH_AXIS: seedAxis},
        declarations: SEARCH_WGSL + SAMPLE_WGSL + CROSSING_WGSL,
        body: /* wgsl */ `
if (!isSearchEnabled()) { return; }
var candidate = getQueryCell(index);
let centre = candidate[SEARCH_AXIS];
let last = getLastCandidate(centre);
var minimum = getMissingSquaredDistance();
for (var coordinate = getFirstCandidate(centre); coordinate <= last; coordinate++) {
  candidate[SEARCH_AXIS] = coordinate;
  let lowerRow = getVolumeIndex(candidate);
  if (!isObservedSample(lowerRow)) { continue; }
  let lowerBits = bitcast<u32>(tsdf[tsdfOffset + lowerRow]);
  let lowerMagnitude = lowerBits & TSDF_MAGNITUDE_MASK;
  let offset = f32(i32(coordinate) - i32(centre));
  if (lowerMagnitude == 0u) {
    minimum = nearerSquaredDistance(minimum, vec2f(offset * offset, 0.0));
    continue;
  }
  if (coordinate + 1u >= getSearchAxisEnd()) { continue; }
  candidate[SEARCH_AXIS] = coordinate + 1u;
  let upperRow = getVolumeIndex(candidate);
  if (!isObservedSample(upperRow)) { continue; }
  let upperBits = bitcast<u32>(tsdf[tsdfOffset + upperRow]);
  let upperMagnitude = upperBits & TSDF_MAGNITUDE_MASK;
  if (upperMagnitude != 0u && ((lowerBits ^ upperBits) >> 31u) != 0u) {
    let fromUpper = upperMagnitude < lowerMagnitude;
    let fraction = getTSDFCrossingFraction(min(lowerMagnitude, upperMagnitude),
      max(lowerMagnitude, upperMagnitude));
    let anchor = offset + select(0.0, 1.0, fromUpper);
    let signedFraction = select(fraction, -fraction, fromUpper);
    minimum = nearerSquaredDistance(minimum, getAxialSquaredDistance(anchor, signedFraction));
  }
}
let outputWord = minimaOffset + 2u * index;
minima[outputWord] = minimum.x;
minima[outputWord + 1u] = minimum.y;
`
      })
    );
    for (let pass = 1; pass <= 2; pass++) {
      const lastPass = pass === 2;
      const mergeOrientations = lastPass && seedAxis > 0;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-axis-${seedAxis}-${pass}`,
          operation: OPERATION,
          invocationCount: cellCount,
          bindings: [
            preparedBinding,
            getWGSLKernelBinding('previous', lastPass ? secondMinimum : firstMinimum),
            getWGSLKernelBinding('minima', lastPass ? best : secondMinimum, 'read_write')
          ],
          constants: {
            ...searchConstants,
            SEARCH_AXIS: (seedAxis + pass) % 3,
            MERGE_ORIENTATIONS: mergeOrientations ? 1 : 0
          },
          declarations: SEARCH_WGSL + 'override MERGE_ORIENTATIONS: u32;',
          body: /* wgsl */ `
if (!isSearchEnabled()) { return; }
var candidate = getQueryCell(index);
let centre = candidate[SEARCH_AXIS];
let last = getLastCandidate(centre);
var minimum = getMissingSquaredDistance();
let outputWord = minimaOffset + 2u * index;
if (MERGE_ORIENTATIONS != 0u) {
  minimum = vec2f(minima[outputWord], minima[outputWord + 1u]);
}
for (var coordinate = getFirstCandidate(centre); coordinate <= last; coordinate++) {
  candidate[SEARCH_AXIS] = coordinate;
  let offset = f32(i32(coordinate) - i32(centre));
  let inputWord = previousOffset + 2u * getVolumeIndex(candidate);
  let squared = vec2f(previous[inputWord] + offset * offset, previous[inputWord + 1u]);
  minimum = nearerSquaredDistance(minimum, squared);
}
minima[outputWord] = minimum.x;
minima[outputWord + 1u] = minimum.y;
`
        })
      );
    }
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        preparedBinding,
        ...fieldBindings,
        getWGSLKernelBinding('best', best),
        getWGSLKernelBinding('distanceOutput', output.distances, 'read_write'),
        getWGSLKernelBinding('validityOutput', output.validity, 'read_write')
      ],
      constants: {RADIUS: maximumDistanceInVoxels},
      declarations: SAMPLE_WGSL + GET_NAN_WGSL + DISTANCE_PAIR_WGSL,
      body: /* wgsl */ `
var distanceValue = getNaN();
var usable = false;
if (prepared[preparedOffset] == 0.0 && prepared[preparedOffset + 1u] == 0.0 && isObservedSample(index)) {
  let distanceWord = bestOffset + 2u * index;
  let integral = best[distanceWord];
  let remainder = best[distanceWord + 1u];
  if (remainder <= f32(RADIUS * RADIUS) - integral) {
    let valueBits = bitcast<u32>(tsdf[tsdfOffset + index]);
    let distanceMagnitude = sqrt(integral + remainder) * prepared[preparedOffset + 2u];
    // Only observed TSDF zero centres may publish zero. If squaring or applying the
    // voxel size underflows a nonzero distance, mark the query invalid.
    if ((valueBits & TSDF_MAGNITUDE_MASK) == 0u || distanceMagnitude > 0.0) {
      distanceValue = select(distanceMagnitude, -distanceMagnitude, valueBits > 0x80000000u);
      usable = true;
    }
  }
}
distanceOutput[distanceOutputOffset + index] = distanceValue;
validityOutput[validityOutputOffset + index] = select(0u, 1u, usable);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        preparedBinding,
        getWGSLKernelBinding('invalidParameters', output.status.invalidParameters, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', output.status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
      ],
      body: /* wgsl */ `
let badPlacement = u32(prepared[preparedOffset]);
let incomplete = u32(prepared[preparedOffset + 1u]);
let usable = select(1u, 0u, (badPlacement | incomplete) != 0u);
invalidParameters[invalidParametersOffset] = badPlacement;
inputIncomplete[inputIncompleteOffset] = incomplete;
complete[completeOffset] = usable;
approximation[approximationOffset] = usable;
`
    })
  );
  return nodes;
}
