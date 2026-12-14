// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../../raster-analysis/raster-band-utils';
import {
  getTerrainSightLineGroundCellWGSL,
  TERRAIN_SIGHT_LINE_SAMPLE_POSITION_WGSL
} from '../terrain-analysis/terrain-sight-line';
import type {GPUTerrainNoisePropagationProps} from './gpu-terrain-noise-propagation';
import {
  GPU_TERRAIN_NOISE_OCTAVE_BANDS,
  GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
  TERRAIN_NOISE_A_WEIGHTING,
  TERRAIN_NOISE_CELL_SIZE_MODES,
  TERRAIN_NOISE_MODEL_DISTANCE_METERS
} from './terrain-noise-parameters';

const OPERATION = 'GPUTerrainNoisePropagation';
const OCTAVE_BAND_COUNT = GPU_TERRAIN_NOISE_OCTAVE_BANDS.length;
const MAXIMUM_SINGLE_EDGE_DIFFRACTION = 20;
const SOUND_SPEED_METRES_PER_SECOND = 340;
/** Leaves float32 headroom for the interval-weighted clearance and highest-band diffraction. */
const MAXIMUM_TERRAIN_NOISE_BARRIER_HEIGHT_METERS = 2 ** 116;
/** Keep the weight logarithm out of the subnormal range, which devices may flush to zero. */
const MINIMUM_TERRAIN_NOISE_SOURCE_AREA = 2 ** -126;
const DECIBEL_SCALE_WGSL = `const DECIBELS_PER_LOG2: f32 = ${10 * Math.log10(2)};`;

// Sortable finite float codes allow an unsigned segmented max. Zero means unresolved and
// one means silence. Both codes sort below every finite float, including negative levels.
const LEVEL_ENCODING_WGSL = /* wgsl */ `
const UNRESOLVED: u32 = 0u;
const SILENCE: u32 = 1u;
fn encodeLevel(level: f32) -> u32 {
  let bits = bitcast<u32>(level);
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn decodeLevel(code: u32) -> f32 {
  return bitcast<f32>(select(~code, code ^ 0x80000000u, (code & 0x80000000u) != 0u));
}
`;

function getRelativeElevationWGSL(hasBarrier: boolean): string {
  const sampleType = hasBarrier ? 'vec4<f32>' : 'vec3<f32>';
  return /* wgsl */ `
fn getElevation(cell: vec2<u32>) -> f32 {
  return elevationValues[elevationValuesOffset + cell.y * WIDTH + cell.x];
}
fn isValidElevation(cell: vec2<u32>) -> bool {
  return elevationValidity[elevationValidityOffset + cell.y * WIDTH + cell.x] != 0u;
}
// Return relative ground height, its weighted absolute magnitude, and validity.
${hasBarrier ? '// The fourth component is the barrier height.' : ''}
fn sampleRelativeElevation(position: vec2<f32>, datum: f32${hasBarrier ? ', includeBarrier: bool' : ''}) -> ${sampleType} {
  let maximum = vec2<u32>(WIDTH - 1u, HEIGHT - 1u);
  let clamped = clamp(position, vec2<f32>(0.0), vec2<f32>(maximum));
  let base = vec2<u32>(floor(clamped));
  let next = min(base + vec2<u32>(1u), maximum);
  let fraction = clamped - vec2<f32>(base);
  let inverse = vec2<f32>(1.0) - fraction;
  let weights = vec4<f32>(inverse.x * inverse.y, fraction.x * inverse.y,
    inverse.x * fraction.y, fraction.x * fraction.y);
  var corners = array<vec2<u32>, 4>(base, vec2<u32>(next.x, base.y),
    vec2<u32>(base.x, next.y), next);
  var height = 0.0;
  var magnitude = 0.0;
  ${hasBarrier ? 'var barrierHeight = 0.0;' : ''}
  for (var corner = 0u; corner < 4u; corner++) {
    let weight = weights[corner];
    if (weight > 0.0) {
      let cell = corners[corner];
      let relative = getElevation(cell) - datum;
      if (!isValidElevation(cell) || !isFiniteValue(relative)) { return ${sampleType}(0.0); }
      let weighted = weight * relative;
      height += weighted;
      magnitude += abs(weighted);
      ${
        hasBarrier
          ? `if (includeBarrier) {
        let heightAboveGround = profileRaster[profileRasterOffset + cell.y * WIDTH + cell.x];
        if (heightAboveGround < 0.0) { return vec4<f32>(0.0); }
        barrierHeight += weight * heightAboveGround;
      }`
          : ''
      }
    }
  }
  return ${sampleType}(height, magnitude, 1.0${hasBarrier ? ', barrierHeight' : ''});
}
`;
}

const GROUND_AND_DIFFRACTION_WGSL = /* wgsl */ `
// Scaling before the norm preserves small positive distances when squaring them
// directly would underflow, and large finite distances when squaring would overflow.
fn acousticDistance(offset: vec2<f32>) -> f32 {
  let scale = max(abs(offset.x), abs(offset.y));
  if (scale == 0.0 || !isFiniteValue(scale)) { return scale; }
  return scale * length(offset / scale);
}

// ISO 9613-2:1996, 7.3.1 Table 3, with one effective G across the three ground regions.
fn endpointGroundCoefficient(band: u32, height: f32, distance: f32) -> f32 {
  let heightSquared = height * height;
  let distanceFactor = 1.0 - exp(-distance / 50.0);
  switch band {
    case 0u: { return 0.0; }
    case 1u: {
      let heightOffset = height - 5.0;
      return 1.5 + 3.0 * exp(-0.12 * heightOffset * heightOffset) * distanceFactor +
        5.7 * exp(-0.09 * heightSquared) * (1.0 - exp(-2.8e-6 * distance * distance));
    }
    case 2u: { return 1.5 + 8.6 * exp(-0.09 * heightSquared) * distanceFactor; }
    case 3u: { return 1.5 + 14.0 * exp(-0.46 * heightSquared) * distanceFactor; }
    case 4u: { return 1.5 + 5.0 * exp(-0.9 * heightSquared) * distanceFactor; }
    default: { return 1.5; }
  }
}
fn groundAttenuation(band: u32, factor: f32, sourceHeight: f32, receiverHeight: f32, distance: f32) -> f32 {
  var middleWeight = 0.0;
  if (distance > 30.0 * (sourceHeight + receiverHeight)) {
    middleWeight = 1.0 - (30.0 * (sourceHeight + receiverHeight)) / distance;
  }
  let middleFactor = select(1.0 - factor, 1.0, band == 0u);
  return -3.0 + factor * (
    endpointGroundCoefficient(band, sourceHeight, distance) +
    endpointGroundCoefficient(band, receiverHeight, distance)
  ) - 3.0 * middleWeight * middleFactor;
}

// In coordinates along/perpendicular to the direct line, each leg contributes
// hypot(projection, normal) - projection. Rationalize the first difference to keep
// shallow diffraction from losing precision when the direct distance is large.
fn legExcess(projection: f32, normal: f32) -> f32 {
  let magnitude = abs(projection);
  let denominator = acousticDistance(vec2<f32>(magnitude, normal)) + magnitude;
  if (denominator == 0.0) { return 0.0; }
  return normal * (normal / denominator) + 2.0 * max(-projection, 0.0);
}
fn diffractedPathExcess(
  legs: vec2<f32>, clearance: f32, horizontal: f32, vertical: f32, direct: f32
) -> f32 {
  let projectionShift = clearance * (vertical / direct);
  let normal = clearance * (horizontal / direct);
  return legExcess(legs.x * direct + projectionShift, normal) +
    legExcess(legs.y * direct - projectionShift, normal);
}
`;

function getGroundRasterWGSL(hasBarrier: boolean): string {
  return /* wgsl */ `
// Ground cover is approximately piecewise constant; use the nearest cell for each sample.
fn sampleGroundFactor(position: vec2<f32>) -> f32 {
  let base = floor(position);
  let upper = position - base >= vec2<f32>(0.5);
  let nearest = vec2<u32>(base) + select(vec2<u32>(0u), vec2<u32>(1u), upper);
  let cell = min(nearest, vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  let pixel = cell.y * WIDTH + cell.x;
  ${
    hasBarrier
      ? `let factor = profileRaster[profileRasterOffset + WIDTH * HEIGHT + pixel];
  if (factor < 0.0) {`
      : `let factor = groundValues[groundValuesOffset + pixel];
  if (groundValidity[groundValidityOffset + pixel] == 0u ||
      !isFiniteValue(factor) || factor < 0.0 || factor > 1.0) {`
  }
    return getNaN();
  }
  return factor;
}
`;
}

/** Construction resolves mode and budget before any graph declaration. @internal */
export type TerrainNoiseKernelProps = GPUTerrainNoisePropagationProps &
  Required<Pick<GPUTerrainNoisePropagationProps, 'cellSizeMode' | 'maximumProfileSamples'>>;

/** Declares the upstream raster conversions and reductions alongside the acoustic kernels. @internal */
export function createTerrainNoiseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: TerrainNoiseKernelProps
): GPUCommandNode<Parameters>[] {
  const {grid, output} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const sourceCount = props.sourcePositions.length;
  const pairCount = cellCount * sourceCount;
  const {outOfRange} = output;
  const {unresolvedCount} = output.status;
  const {sourceAreaWeights} = props;
  const {cellSizeMode, maximumProfileSamples} = props;
  const elevation = getRasterBufferBandNodes(graph, id, props.elevation, grid, true);
  const ground = props.groundFactor
    ? getRasterBufferBandNodes(graph, `${id}-ground`, props.groundFactor, grid, true)
    : undefined;
  const barrier = props.barrierHeight
    ? getRasterBufferBandNodes(graph, `${id}-barrier`, props.barrierHeight, grid, true)
    : undefined;
  // Pack one or two planes with a negative invalid sentinel. Binding separately converted
  // elevation, ground factor and barrier values plus validity would exceed eight bindings.
  const profileRaster = barrier
    ? createTransientView(graph, `${id}-profile-raster`, 'float32', (ground ? 2 : 1) * cellCount)
    : undefined;
  const segmentOffsets = createTransientView(graph, `${id}-offsets`, 'uint32', cellCount + 1);
  // Keep optional per-pair flags after the level codes so the profile needs just one binding
  // for both. The level reduction sees only the leading portion.
  const pairData = createTransientView(
    graph,
    `${id}-pair-levels`,
    'uint32',
    outOfRange ? 2 * pairCount : pairCount
  );
  const pairLevels = outOfRange
    ? graph.createDataView(pairData.buffer, {format: 'uint32', length: pairCount})
    : pairData;
  const unresolvedPaths = sourceAreaWeights
    ? createTransientView(graph, `${id}-internal-unresolved-paths`, 'uint32', pairCount)
    : undefined;
  const peakLevels = createTransientView(graph, `${id}-peak-levels`, 'uint32', cellCount);
  const pairEnergies = createTransientView(graph, `${id}-pair-energies`, 'float32', pairCount);
  const totalEnergies = createTransientView(graph, `${id}-total-energies`, 'float32', cellCount);

  const bindings: WGSLKernelBinding[] = [
    {name: 'elevationValues', view: elevation.band.storage.values, type: 'f32', access: 'read'},
    {
      name: 'elevationValidity',
      view: elevation.band.validity as GraphDataView<'uint32'>,
      type: 'u32',
      access: 'read'
    },
    {name: 'positions', view: props.sourcePositions, type: 'f32', access: 'read'},
    {name: 'spectra', view: props.sourceSoundPowerLevels, type: 'f32', access: 'read'},
    {name: 'settings', view: props.parameters, type: 'f32', access: 'read'},
    {name: 'pairLevels', view: pairData, type: 'u32', access: 'read_write'}
  ];
  if (profileRaster) {
    bindings.push({name: 'profileRaster', view: profileRaster, type: 'f32', access: 'read'});
  } else if (ground) {
    bindings.push(
      {name: 'groundValues', view: ground.band.storage.values, type: 'f32', access: 'read'},
      {
        name: 'groundValidity',
        view: ground.band.validity as GraphDataView<'uint32'>,
        type: 'u32',
        access: 'read'
      }
    );
  }

  return [
    ...elevation.nodes,
    ...(ground?.nodes ?? []),
    ...(barrier?.nodes ?? []),
    ...(profileRaster && barrier
      ? [
          createWGSLKernelNode(graph, {
            id: `${id}-pack-profile-raster`,
            operation: OPERATION,
            variant: ground ? 'pack-barrier-and-ground' : 'pack-barrier',
            bindings: [
              {
                name: 'barrierValues',
                view: barrier.band.storage.values,
                type: 'f32',
                access: 'read'
              },
              {
                name: 'barrierValidity',
                view: barrier.band.validity as GraphDataView<'uint32'>,
                type: 'u32',
                access: 'read'
              },
              ...(ground
                ? ([
                    {
                      name: 'groundValues',
                      view: ground.band.storage.values,
                      type: 'f32',
                      access: 'read'
                    },
                    {
                      name: 'groundValidity',
                      view: ground.band.validity as GraphDataView<'uint32'>,
                      type: 'u32',
                      access: 'read'
                    }
                  ] as const)
                : []),
              {name: 'profileRaster', view: profileRaster, type: 'f32', access: 'read_write'}
            ],
            invocationCount: cellCount,
            declarations: IS_FINITE_VALUE_WGSL,
            body: /* wgsl */ `
  let heightAboveGround = barrierValues[barrierValuesOffset + index];
  profileRaster[profileRasterOffset + index] = select(-1.0, heightAboveGround,
    barrierValidity[barrierValidityOffset + index] != 0u && isFiniteValue(heightAboveGround) &&
    heightAboveGround >= 0.0 && heightAboveGround <= ${MAXIMUM_TERRAIN_NOISE_BARRIER_HEIGHT_METERS});
  ${
    ground
      ? `let factor = groundValues[groundValuesOffset + index];
  profileRaster[profileRasterOffset + ${cellCount}u + index] = select(-1.0, factor,
    groundValidity[groundValidityOffset + index] != 0u && isFiniteValue(factor) &&
    factor >= 0.0 && factor <= 1.0);`
      : ''
  }`
          })
        ]
      : []),
    createWGSLKernelNode(graph, {
      id: `${id}-segments`,
      operation: OPERATION,
      variant: 'receiver-segments',
      bindings: [{name: 'segmentOffsets', view: segmentOffsets, type: 'u32', access: 'read_write'}],
      invocationCount: cellCount + 1,
      body: `segmentOffsets[segmentOffsetsOffset + index] = index * ${sourceCount}u;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-profiles`,
      operation: OPERATION,
      variant: `profile-${cellSizeMode}-${ground ? 'ground-raster' : 'scalar-ground'}${barrier ? '-barrier' : ''}`,
      bindings,
      invocationCount: pairCount,
      declarations: /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const SOURCE_COUNT: u32 = ${sourceCount}u;
const MAXIMUM_PROFILE_SAMPLES: u32 = ${maximumProfileSamples}u;
const BAND_COUNT: u32 = ${OCTAVE_BAND_COUNT}u;
const OCTAVE_FREQUENCIES = array<f32, BAND_COUNT>(${GPU_TERRAIN_NOISE_OCTAVE_BANDS.map(value => `${value}.0`).join(', ')});
const A_WEIGHTING = array<f32, BAND_COUNT>(${TERRAIN_NOISE_A_WEIGHTING.map(value => (Number.isInteger(value) ? `${value}.0` : value)).join(', ')});
${DECIBEL_SCALE_WGSL}
${LEVEL_ENCODING_WGSL}
${IS_FINITE_VALUE_WGSL}
${getRelativeElevationWGSL(Boolean(barrier))}
${TERRAIN_SIGHT_LINE_SAMPLE_POSITION_WGSL}
${GROUND_AND_DIFFRACTION_WGSL}
${cellSizeMode === 'uniform' ? '' : getTerrainSightLineGroundCellWGSL(cellSizeMode)}
${ground ? GET_NAN_WGSL + getGroundRasterWGSL(Boolean(barrier)) : ''}
`,
      body: /* wgsl */ `
  let pairOutput = pairLevelsOffset + index;
  pairLevels[pairOutput] = UNRESOLVED;
  ${outOfRange ? `pairLevels[pairOutput + ${pairCount}u] = 0u;` : ''}
  if (settings[settingsOffset + ${GPU_TERRAIN_NOISE_PARAMETER_LENGTH - 1}u] != ${TERRAIN_NOISE_CELL_SIZE_MODES[cellSizeMode]}.0) { return; }
  let receiver = index / SOURCE_COUNT;
  let receiverColumn = receiver % WIDTH;
  let receiverRow = receiver / WIDTH;
  let receiverPixel = vec2<f32>(f32(receiverColumn), f32(receiverRow));
  let source = index % SOURCE_COUNT;
  let sourceOffset = positionsOffset + 3u * source;
  let sourcePixel = vec2<f32>(positions[sourceOffset], positions[sourceOffset + 1u]);
  let sourceHeight = positions[sourceOffset + 2u];
  let receiverHeight = settings[settingsOffset];
  if (!isFiniteValue(sourcePixel.x) || !isFiniteValue(sourcePixel.y) ||
      any(sourcePixel < vec2<f32>(0.0)) || any(sourcePixel > vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u))) ||
      !isFiniteValue(sourceHeight) || sourceHeight < 0.0 ||
      !isFiniteValue(receiverHeight) || receiverHeight < 0.0 ||
      !isValidElevation(vec2<u32>(receiverColumn, receiverRow))) { return; }

  // March in raster order even when source and receiver exchange roles. Bilinear
  // samples and clearance comparisons then use the same floating-point evaluation.
  let sourceFirst = sourcePixel.y < receiverPixel.y ||
    (sourcePixel.y == receiverPixel.y && sourcePixel.x <= receiverPixel.x);
  let startPixel = select(receiverPixel, sourcePixel, sourceFirst);
  let endPixel = select(sourcePixel, receiverPixel, sourceFirst);
  // Remove the same datum from every participating corner before interpolation.
  let datum = getElevation(vec2<u32>(floor(startPixel)));
  if (!isFiniteValue(datum)) { return; }
  let sourceSample = sampleRelativeElevation(sourcePixel, datum${barrier ? ', false' : ''});
  let receiverGround = getElevation(vec2<u32>(receiverColumn, receiverRow)) - datum;
  if (sourceSample.z == 0.0 || !isFiniteValue(receiverGround)) { return; }
  let sourceGround = sourceSample.x;
  let startGround = select(receiverGround, sourceGround, sourceFirst);
  let endGround = select(sourceGround, receiverGround, sourceFirst);
  let startMagnitude = select(abs(receiverGround), sourceSample.y, sourceFirst);
  let endMagnitude = select(sourceSample.y, abs(receiverGround), sourceFirst);
  let startHeight = select(receiverHeight, sourceHeight, sourceFirst);
  let endHeight = select(sourceHeight, receiverHeight, sourceFirst);
  let vertical = (endGround - startGround) + (endHeight - startHeight);
  let delta = endPixel - startPixel;
  let packedCellSize = vec2<f32>(settings[settingsOffset + 2u], settings[settingsOffset + 3u]);
  if (!isFiniteValue(packedCellSize.x) || !isFiniteValue(packedCellSize.y) ||
      any(packedCellSize <= vec2<f32>(0.0))) { return; }
  ${
    cellSizeMode === 'uniform'
      ? 'let cellSize = packedCellSize;'
      : `
  let northEdge = settings[settingsOffset + 4u];
  let southEdge = settings[settingsOffset + 5u];
  if (!isFiniteValue(northEdge) || !isFiniteValue(southEdge)${cellSizeMode === 'geographic' ? ' || abs(northEdge) > 90.0 || abs(southEdge) > 90.0' : ''}) { return; }
  let cellSize = getRayGroundCell(packedCellSize, northEdge, southEdge, 0.5 * (sourcePixel.y + receiverPixel.y) + 0.5);`
  }
  if (!isFiniteValue(cellSize.x) || !isFiniteValue(cellSize.y) || any(cellSize <= vec2<f32>(0.0))) { return; }
  let horizontalOffset = delta * cellSize;
  if (!isFiniteValue(horizontalOffset.x) || !isFiniteValue(horizontalOffset.y) || !isFiniteValue(vertical)) { return; }
  let horizontal = acousticDistance(horizontalOffset);
  let direct = acousticDistance(vec2<f32>(horizontal, vertical));
  if (!isFiniteValue(direct)) { return; }

  // Near rays use the existing one-pixel convention. Long rays distribute the same fixed
  // budget across the entire segment, excluding the endpoints from the screening test.
  let intervals = max(1u, min(MAXIMUM_PROFILE_SAMPLES + 1u, u32(ceil(max(abs(delta.x), abs(delta.y))))));
  ${
    ground
      ? `
  let sourceFactor = sampleGroundFactor(sourcePixel);
  let receiverFactor = sampleGroundFactor(receiverPixel);
  if (!isFiniteValue(sourceFactor) || !isFiniteValue(receiverFactor)) { return; }
  var groundSum = 0.5 * (sourceFactor + receiverFactor);`
      : `
  let groundFactor = settings[settingsOffset + 1u];
  if (!isFiniteValue(groundFactor) || groundFactor < 0.0 || groundFactor > 1.0) { return; }`
  }
  var highestClearanceScaled = 0.0;
  var highestError = 0.0;
  var pathExcess = 0.0;
  ${
    barrier
      ? `// Find the maximum first. Compare every candidate with that final maximum so
  // a chain of adjacent near-ties cannot carry a lower edge into the result.
  for (var selectionPass = 0u; selectionPass < 2u; selectionPass++) {
    if (selectionPass == 1u && highestClearanceScaled == 0.0) { break; }`
      : ''
  }
  for (var profileIndex = 1u; profileIndex <= MAXIMUM_PROFILE_SAMPLES; profileIndex++) {
    if (profileIndex >= intervals) { break; }
    let position = rayPosition(startPixel, delta, profileIndex, intervals);
    let groundSample = sampleRelativeElevation(position, datum${barrier ? ', true' : ''});
    if (groundSample.z == 0.0) { return; }
    let remaining = f32(intervals - profileIndex);
    let traveled = f32(profileIndex);
    let riseFromStart = groundSample.x - startGround;
    let riseFromEnd = groundSample.x - endGround;
    ${barrier ? '// Add relative barrier height after subtracting the ground datum and endpoint heights.' : ''}
    let clearanceScaled = remaining * (riseFromStart - startHeight) +
      traveled * (riseFromEnd - endHeight)${barrier ? ' + f32(intervals) * groundSample.w' : ''};
    // Scale by the magnitudes entering interpolation and subtraction, including corner
    // terms that cancel. The datum keeps this error independent of absolute elevation.
    let clearanceError = 9.5367431640625e-7 * (
      remaining * (groundSample.y + startMagnitude + startHeight) +
      traveled * (groundSample.y + endMagnitude + endHeight)${barrier ? ' + f32(intervals) * groundSample.w' : ''}
    );
    if (!isFiniteValue(clearanceScaled) || !isFiniteValue(clearanceError)) { return; }
    ${
      barrier
        ? `if (direct > 0.0 && clearanceScaled > clearanceError) {
      if (selectionPass == 0u) {
        if (clearanceScaled > highestClearanceScaled) {
          highestClearanceScaled = clearanceScaled;
          highestError = clearanceError;
        } else if (clearanceScaled == highestClearanceScaled) {
          highestError = max(highestError, clearanceError);
        }
      } else if (clearanceScaled >= highestClearanceScaled - (clearanceError + highestError)) {
        let legs = vec2<f32>(traveled, remaining) / f32(intervals);
        let candidateExcess = diffractedPathExcess(legs, clearanceScaled / f32(intervals), horizontal, vertical, direct);
        if (!isFiniteValue(candidateExcess)) { return; }
        pathExcess = max(pathExcess, candidateExcess);
      }
    }`
        : `let tieError = clearanceError + highestError;
    if (direct > 0.0 && clearanceScaled > clearanceError &&
        clearanceScaled >= highestClearanceScaled - tieError) {
      let legs = vec2<f32>(traveled, remaining) / f32(intervals);
      let candidateExcess = diffractedPathExcess(legs, clearanceScaled / f32(intervals), horizontal, vertical, direct);
      if (!isFiniteValue(candidateExcess)) { return; }
      if (clearanceScaled > highestClearanceScaled + tieError) {
        pathExcess = candidateExcess;
      } else {
        pathExcess = max(pathExcess, candidateExcess);
      }
      if (clearanceScaled > highestClearanceScaled) {
        highestClearanceScaled = clearanceScaled;
        highestError = clearanceError;
      }
    }`
    }
    ${
      ground
        ? `${barrier ? 'if (selectionPass == 0u) {' : ''}
    let factor = sampleGroundFactor(position);
    if (!isFiniteValue(factor)) { return; }
    groundSum += factor;
    ${barrier ? '}' : ''}`
        : ''
    }
  }
  ${barrier ? '}' : ''}
  ${ground ? 'let groundFactor = groundSum / f32(intervals);' : ''}
  let screened = highestClearanceScaled > 0.0;
  // A coincident source and receiver use the 1 m reference divergence. Every
  // positive distance uses its own logarithm, even within one metre.
  var divergence = 11.0;
  if (direct > 0.0) {
    divergence += 2.0 * DECIBELS_PER_LOG2 * log2(direct);
  }
  var peak = 0.0;
  var normalizedSum = 0.0;
  for (var band = 0u; band < BAND_COUNT; band++) {
    let coefficient = settings[settingsOffset + 6u + band];
    if (!isFiniteValue(coefficient) || coefficient < 0.0) { return; }
    let power = spectra[spectraOffset + source * BAND_COUNT + band];
    if (bitcast<u32>(power) == 0xff800000u) { continue; }
    if (!isFiniteValue(power)) { return; }
    var attenuation = groundAttenuation(band, groundFactor, sourceHeight, receiverHeight, horizontal);
    if (screened) {
      // Abar = max(0, Dz - Agr), so the two terms together are max(Agr, Dz).
      let inverseWavelength = OCTAVE_FREQUENCIES[band] / ${SOUND_SPEED_METRES_PER_SECOND}.0;
      let diffraction = min(${MAXIMUM_SINGLE_EDGE_DIFFRACTION}.0,
        DECIBELS_PER_LOG2 * log2(3.0 + 20.0 * inverseWavelength * pathExcess));
      attenuation = max(attenuation, diffraction);
    }
    let level = power + A_WEIGHTING[band] - divergence - coefficient * (direct / 1000.0) - attenuation;
    if (!isFiniteValue(level)) { return; }
    if (normalizedSum == 0.0) {
      peak = level;
      normalizedSum = 1.0;
    } else if (level > peak) {
      normalizedSum = 1.0 + normalizedSum * exp2((peak - level) / DECIBELS_PER_LOG2);
      peak = level;
    } else {
      normalizedSum += exp2((level - peak) / DECIBELS_PER_LOG2);
    }
  }
  if (normalizedSum == 0.0) {
    pairLevels[pairOutput] = SILENCE;
  } else {
    let pairLevel = peak + DECIBELS_PER_LOG2 * log2(normalizedSum);
    if (isFiniteValue(pairLevel)) {
      pairLevels[pairOutput] = encodeLevel(pairLevel);
      ${
        outOfRange
          ? `pairLevels[pairOutput + ${pairCount}u] = select(0u, 1u, direct > ${TERRAIN_NOISE_MODEL_DISTANCE_METERS}.0);`
          : ''
      }
    }
  }`
    }),
    ...(sourceAreaWeights && unresolvedPaths && unresolvedCount
      ? [
          createWGSLKernelNode(graph, {
            id: `${id}-weight-area-paths`,
            operation: OPERATION,
            variant: 'weight-area-paths',
            bindings: [
              {name: 'areaWeights', view: sourceAreaWeights, type: 'f32', access: 'read'},
              {name: 'pairLevels', view: pairLevels, type: 'u32', access: 'read_write'},
              {name: 'unresolvedPaths', view: unresolvedPaths, type: 'u32', access: 'read_write'}
            ],
            invocationCount: pairCount,
            declarations: DECIBEL_SCALE_WGSL + LEVEL_ENCODING_WGSL + IS_FINITE_VALUE_WGSL,
            body: /* wgsl */ `
  let weight = areaWeights[areaWeightsOffset + index % ${sourceCount}u];
  let pairOutput = pairLevelsOffset + index;
  var code = pairLevels[pairOutput];
  if (!isFiniteValue(weight) || weight < ${MINIMUM_TERRAIN_NOISE_SOURCE_AREA}) {
    code = UNRESOLVED;
  } else if (code > SILENCE && weight != 1.0) {
    // Multiply received energy by area by shifting the level before the peak and sum passes.
    let level = decodeLevel(code) + DECIBELS_PER_LOG2 * log2(weight);
    code = UNRESOLVED;
    if (isFiniteValue(level)) { code = encodeLevel(level); }
  }
  pairLevels[pairOutput] = code;
  unresolvedPaths[unresolvedPathsOffset + index] = select(0u, 1u, code == UNRESOLVED);`
          }),
          ...new GPUReduction({
            id: `${id}-internal-unresolved-count`,
            input: unresolvedPaths,
            output: unresolvedCount,
            operation: 'sum'
          }).getCommandNodes(graph)
        ]
      : []),
    ...new GPUSegmentedReduction({
      id: `${id}-receiver-peaks`,
      segmentOffsets,
      input: pairLevels,
      output: peakLevels,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-relative-energies`,
      operation: OPERATION,
      variant: 'relative-energy',
      bindings: [
        {name: 'pairLevels', view: pairLevels, type: 'u32', access: 'read'},
        {name: 'peakLevels', view: peakLevels, type: 'u32', access: 'read'},
        {name: 'pairEnergies', view: pairEnergies, type: 'f32', access: 'read_write'}
      ],
      invocationCount: pairCount,
      declarations: DECIBEL_SCALE_WGSL + LEVEL_ENCODING_WGSL,
      body: /* wgsl */ `
  let code = pairLevels[pairLevelsOffset + index];
  var energy = 0.0;
  if (code == UNRESOLVED) {
    // Each valid pair contributes at most one. Any unresolved pair forces a negative sum.
    energy = -${sourceCount + 1}.0;
  } else if (code != SILENCE) {
    let peak = peakLevels[peakLevelsOffset + index / ${sourceCount}u];
    energy = exp2((decodeLevel(code) - decodeLevel(peak)) / DECIBELS_PER_LOG2);
  }
  pairEnergies[pairEnergiesOffset + index] = energy;`
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-receiver-energies`,
      segmentOffsets,
      input: pairEnergies,
      output: totalEnergies,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-receivers`,
      operation: OPERATION,
      variant: 'receiver-output',
      bindings: [
        {name: 'peakLevels', view: peakLevels, type: 'u32', access: 'read'},
        {name: 'totalEnergies', view: totalEnergies, type: 'f32', access: 'read'},
        {name: 'levels', view: output.soundPressureLevel, type: 'f32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        },
        ...(outOfRange
          ? ([
              {name: 'pairLevels', view: pairData, type: 'u32', access: 'read'},
              {name: 'outOfRange', view: outOfRange, type: 'u32', access: 'read_write'}
            ] as const)
          : [])
      ],
      invocationCount: cellCount,
      declarations: DECIBEL_SCALE_WGSL + LEVEL_ENCODING_WGSL + GET_NAN_WGSL + IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
  let sum = totalEnergies[totalEnergiesOffset + index];
  var valid = 0u;
  var level = getNaN();
  if (sum > 0.0) {
    let peak = peakLevels[peakLevelsOffset + index];
    let result = decodeLevel(peak) + DECIBELS_PER_LOG2 * log2(sum);
    if (isFiniteValue(result)) {
      level = result;
      valid = 1u;
    }
  } else if (sum == 0.0) {
    var silenceBits = 0xff800000u;
    level = bitcast<f32>(silenceBits);
    valid = 1u;
  }
  levels[levelsOffset + index] = level;
  validity[validityOffset + index] = valid;
  ${
    outOfRange
      ? `var extrapolated = 0u;
  if (valid != 0u && sum > 0.0) {
    let start = pairLevelsOffset + ${pairCount}u + index * ${sourceCount}u;
    for (var source = 0u; source < ${sourceCount}u; source++) {
      extrapolated = pairLevels[start + source];
      if (extrapolated != 0u) { break; }
    }
  }
  outOfRange[outOfRangeOffset + index] = extrapolated;`
      : ''
  }
  if (index == 0u) { approximation[approximationOffset] = 1u; }`
    }),
    ...new GPUReduction({
      id: `${id}-complete`,
      input: output.validity,
      output: output.status.complete,
      operation: 'min'
    }).getCommandNodes(graph)
  ];
}
