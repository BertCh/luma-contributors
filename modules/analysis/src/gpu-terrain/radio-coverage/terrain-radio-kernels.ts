// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../../raster-analysis/raster-band-utils';
import {TERRAIN_ELEVATION_SAMPLER_WGSL} from '../terrain-analysis/terrain-elevation-sampler-wgsl';
import {getTerrainSightLineGroundCellWGSL} from '../terrain-analysis/terrain-sight-line';
import type {GPUTerrainRadioCoverageProps} from './gpu-terrain-radio-coverage';
import {
  GPU_TERRAIN_RADIO_MAXIMUM_DISTANCE_METERS,
  GPU_TERRAIN_RADIO_MAXIMUM_FREQUENCY_HZ,
  GPU_TERRAIN_RADIO_MINIMUM_DISTANCE_METERS,
  GPU_TERRAIN_RADIO_MINIMUM_FREQUENCY_HZ,
  TERRAIN_RADIO_CELL_SIZE_MODES,
  TERRAIN_RADIO_MAXIMUM_ANTENNA_HEIGHT,
  TERRAIN_RADIO_MAXIMUM_CURVATURE
} from './terrain-radio-parameters';

/** The profile pass and energetic-sum publication each bind seven storage buffers. @internal */
export const TERRAIN_RADIO_REQUIRED_STORAGE_BINDINGS = 7;

const OPERATION = 'GPUTerrainRadioCoverage';
const LIGHT_SPEED_METERS_PER_SECOND = 299_792_458;
const DECIBEL_WGSL = `const DECIBELS_PER_LOG2: f32 = ${getWGSLFloatLiteral(10 * Math.log10(2))};`;
const PAIR_FLAGS_WGSL = /* wgsl */ `
const LINE_OF_SIGHT: u32 = 1u;
const FULL_PROFILE: u32 = 2u;
`;

const RADIO_PROFILE_WGSL = /* wgsl */ `
struct RadioProfile {
  startPixel: vec2<f32>,
  endPixel: vec2<f32>,
  elevationDatum: f32,
  startGround: f32,
  intervalCount: u32,
  groundDistance: f32,
  curvatureScale: f32,
  inverseWavelength: f32,
}

// Relative float32 band for a signed comparison of the two weighted rises.
const GRAZING_ROUNDOFF: f32 = 9.5367431640625e-7;

struct RadioEdge {
  sampleIndex: u32,
  height: f32,
  diffractionParameter: f32,
  valid: bool,
}

fn isAntennaHeight(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 &&
    value <= ${getWGSLFloatLiteral(TERRAIN_RADIO_MAXIMUM_ANTENNA_HEIGHT)};
}

fn interpolateRadioElevationRow(baseColumn: u32, nextColumn: u32, row: u32, fraction: f32, datum: f32) -> vec2<f32> {
  let first = getElevation(baseColumn, row);
  if (!isFiniteValue(first)) { return vec2<f32>(0.0); }
  if (fraction == 0.0) { return vec2<f32>(first - datum, 1.0); }
  let second = getElevation(nextColumn, row);
  if (!isFiniteValue(second)) { return vec2<f32>(0.0); }
  return vec2<f32>(interpolateElevation(first - datum, second - datum, fraction), 1.0);
}

// Shift the participating DEM values before bilinear interpolation. Subtracting a datum after
// interpolation would already have rounded away some of the rise along a fractional profile.
fn sampleRadioElevation(pixel: vec2<f32>, datum: f32) -> vec2<f32> {
  let wholePixel = floor(pixel);
  let base = vec2<u32>(wholePixel);
  let next = min(base + vec2<u32>(1u), vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  let fraction = pixel - wholePixel;
  let top = interpolateRadioElevationRow(base.x, next.x, base.y, fraction.x, datum);
  if (fraction.y == 0.0 || top.y == 0.0) { return top; }
  let bottom = interpolateRadioElevationRow(base.x, next.x, next.y, fraction.x, datum);
  if (bottom.y == 0.0) { return bottom; }
  return vec2<f32>(interpolateElevation(top.x, bottom.x, fraction.y), 1.0);
}

fn radioSampleCoordinate(start: f32, end: f32, sampleIndex: u32, count: u32) -> f32 {
  let startWeight = count - sampleIndex;
  let startWhole = floor(start);
  let endWhole = floor(end);
  // Keep the weighted whole pixels exact even if the products exceed float32 integer precision.
  // The pair and profile limits bound the numerator to less than 2^32. One endpoint is an
  // integer, so an exact lattice hit also has an exactly representable fractional contribution.
  let whole = u32(startWhole) * startWeight + u32(endWhole) * sampleIndex;
  let remainder = whole % count;
  let fraction = (start - startWhole) * f32(startWeight) + (end - endWhole) * f32(sampleIndex);
  return f32((whole - remainder) / count) + (f32(remainder) + fraction) / f32(count);
}

fn sampleRadioProfile(profile: RadioProfile, sampleIndex: u32) -> vec2<f32> {
  if (sampleIndex == 0u) { return vec2<f32>(profile.startGround, 1.0); }
  if (sampleIndex == profile.intervalCount) {
    return sampleRadioElevation(profile.endPixel, profile.elevationDatum);
  }
  let pixel = vec2<f32>(
    radioSampleCoordinate(profile.startPixel.x, profile.endPixel.x, sampleIndex, profile.intervalCount),
    radioSampleCoordinate(profile.startPixel.y, profile.endPixel.y, sampleIndex, profile.intervalCount)
  );
  return sampleRadioElevation(pixel, profile.elevationDatum);
}

// ITU-R P.526 single knife-edge approximation, with the zero-loss cutoff.
fn getKnifeEdgeLoss(diffractionParameter: f32) -> f32 {
  if (diffractionParameter <= -0.78) { return 0.0; }
  let shifted = diffractionParameter - 0.1;
  var logarithm: f32;
  if (shifted > 1.0) {
    // Factor out shifted to keep the calculation finite for large obstacles.
    let inverse = 1.0 / shifted;
    logarithm = log2(shifted) + log2(sqrt(1.0 + inverse * inverse) + 1.0);
  } else {
    logarithm = log2(sqrt(1.0 + shifted * shifted) + shifted);
  }
  return 6.9 + 2.0 * DECIBELS_PER_LOG2 * logarithm;
}

fn findRadioEdge(
  profile: RadioProfile,
  startIndex: u32,
  endIndex: u32,
  startHeight: f32,
  endHeight: f32,
  onlyTerrainEdges: bool
) -> RadioEdge {
  // Any v <= -1 is below the zero-loss cutoff. This also represents an empty subpath.
  var strongest = RadioEdge(0u, 0.0, -1.0, true);
  if (startIndex + 1u >= endIndex) { return strongest; }
  var previousGround = 0.0;
  if (onlyTerrainEdges) { previousGround = sampleRadioProfile(profile, startIndex).x; }
  var sample = sampleRadioProfile(profile, startIndex + 1u);
  let intervalCount = f32(profile.intervalCount);
  let intervalDistance = profile.groundDistance / intervalCount;
  for (var sampleOffset = 1u; sampleOffset <= MAXIMUM_PROFILE_SAMPLES; sampleOffset++) {
    let sampleIndex = startIndex + sampleOffset;
    if (sampleIndex >= endIndex) { break; }
    let currentGround = sample.x;
    if (sample.y == 0.0 || !isFiniteValue(currentGround)) {
      return RadioEdge(0u, 0.0, 0.0, false);
    }
    if (onlyTerrainEdges || sampleIndex + 1u < endIndex) {
      sample = sampleRadioProfile(profile, sampleIndex + 1u);
    }
    if (onlyTerrainEdges) {
      // Subsidiary knife edges require a downward turn in the sampled terrain. Test the
      // uncurved ground so that collinear ridge faces and the smooth Earth bulge add no edges.
      let riseBefore = currentGround - previousGround;
      let riseAfter = sample.x - currentGround;
      previousGround = currentGround;
      let roundingBand = GRAZING_ROUNDOFF * (abs(riseBefore) + abs(riseAfter));
      if (riseBefore - riseAfter <= roundingBand) { continue; }
    }
    // d1*d2/(2*k*R) is measured relative to the full path's chord; reuse the same
    // curved terrain heights when the Deygout subpaths establish their own chords.
    let bulgeFraction = f32(sampleIndex * (profile.intervalCount - sampleIndex)) /
      (intervalCount * intervalCount);
    let height = (currentGround - profile.startGround) + profile.curvatureScale * bulgeFraction;
    let beforeWeight = f32(sampleOffset);
    let afterWeight = f32(endIndex - sampleIndex);
    let leadingRise = height - startHeight;
    let trailingRise = endHeight - height;
    let leadingLeg = vec2<f32>(intervalDistance * beforeWeight, leadingRise);
    let trailingLeg = vec2<f32>(intervalDistance * afterWeight, trailingRise);
    let leadingDistance = length(leadingLeg);
    let trailingDistance = length(trailingLeg);
    if (!isFiniteValue(leadingDistance) || !isFiniteValue(trailingDistance) ||
        leadingDistance == 0.0 || trailingDistance == 0.0) {
      return RadioEdge(0u, 0.0, 0.0, false);
    }
    // Compare the slopes using exact integer weights before forming a distance fraction.
    // This is also the signed turn determinant divided by the interval distance.
    let weightedLeadingRise = leadingRise * afterWeight;
    let weightedTrailingRise = trailingRise * beforeWeight;
    let weightedClearance = weightedLeadingRise - weightedTrailingRise;
    let roundingBand = GRAZING_ROUNDOFF * (abs(weightedLeadingRise) + abs(weightedTrailingRise));
    var diffractionParameter = 0.0;
    if (abs(weightedClearance) > roundingBand) {
      // P.526 Eq. 27 in the vertical path plane: positive turn means an obstructing edge.
      let angle = guardedAtan2(intervalDistance * weightedClearance, dot(leadingLeg, trailingLeg));
      diffractionParameter = angle *
        sqrt(2.0 * profile.inverseWavelength / (1.0 / leadingDistance + 1.0 / trailingDistance));
    }
    if (!isFiniteValue(diffractionParameter)) { return RadioEdge(0u, 0.0, 0.0, false); }
    if (diffractionParameter > strongest.diffractionParameter) {
      strongest = RadioEdge(sampleIndex, height, diffractionParameter, true);
    }
  }
  return strongest;
}
`;

/** Declares the fixed graph routes for max and energetic-sum coverage. @internal */
export function createTerrainRadioNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Required<Omit<GPUTerrainRadioCoverageProps, 'id' | 'spatialContext'>>
): readonly GPUCommandNode<Parameters>[] {
  const {width, height} = props.grid;
  const {output, cellSizeMode, maximumProfileSamples, diffractionMethod} = props;
  const cellCount = width * height;
  const transmitterCount = props.transmitterPositions.length;
  const pairCount = cellCount * transmitterCount;
  const sumPower = props.aggregation === 'energetic-sum';
  // Canonicalize even float32 bands: the profile sampler expects NaN at every missing pixel.
  const elevation = getRasterBufferBandNodes(graph, id, props.elevation, props.grid, true);
  const segmentOffsets = createTransientView(graph, `${id}-offsets`, 'uint32', cellCount + 1);
  const pairKeys = createTransientView(graph, `${id}-pair-keys`, 'uint32', pairCount);
  const pairFlags = createTransientView(graph, `${id}-pair-flags`, 'uint32', pairCount);
  const receiverKeys = createTransientView(graph, `${id}-receiver-keys`, 'uint32', cellCount);
  const serverCandidates = createTransientView(
    graph,
    `${id}-server-candidates`,
    'uint32',
    pairCount
  );
  const minimumFlags = createTransientView(graph, `${id}-minimum-flags`, 'uint32', 1);
  const energies = sumPower
    ? createTransientView(graph, `${id}-energies`, 'float32', pairCount)
    : undefined;
  const totalEnergies = sumPower
    ? createTransientView(graph, `${id}-total-energies`, 'float32', cellCount)
    : undefined;

  return [
    ...elevation.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-segments`,
      operation: OPERATION,
      variant: 'receiver-segments',
      bindings: [{name: 'segmentOffsets', view: segmentOffsets, type: 'u32', access: 'read_write'}],
      invocationCount: cellCount + 1,
      body: `segmentOffsets[segmentOffsetsOffset + index] = index * ${transmitterCount}u;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-profiles`,
      operation: OPERATION,
      variant: `${diffractionMethod}-${cellSizeMode}`,
      bindings: [
        {name: 'elevationValues', view: elevation.band.storage.values, type: 'f32', access: 'read'},
        {
          name: 'elevationValidity',
          view: elevation.band.validity as GraphDataView<'uint32'>,
          type: 'u32',
          access: 'read'
        },
        {name: 'positions', view: props.transmitterPositions, type: 'f32', access: 'read'},
        {name: 'signals', view: props.transmitterSignals, type: 'f32', access: 'read'},
        {name: 'settings', view: props.parameters, type: 'f32', access: 'read'},
        {name: 'pairKeys', view: pairKeys, type: 'u32', access: 'read_write'},
        {name: 'pairFlags', view: pairFlags, type: 'u32', access: 'read_write'}
      ],
      invocationCount: pairCount,
      declarations: /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const TRANSMITTER_COUNT: u32 = ${transmitterCount}u;
const MAXIMUM_PROFILE_SAMPLES: u32 = ${maximumProfileSamples}u;
const MINIMUM_DISTANCE: f32 = ${getWGSLFloatLiteral(GPU_TERRAIN_RADIO_MINIMUM_DISTANCE_METERS)};
const MAXIMUM_DISTANCE: f32 = ${getWGSLFloatLiteral(GPU_TERRAIN_RADIO_MAXIMUM_DISTANCE_METERS)};
const MINIMUM_FREQUENCY: f32 = ${getWGSLFloatLiteral(GPU_TERRAIN_RADIO_MINIMUM_FREQUENCY_HZ)};
const MAXIMUM_FREQUENCY: f32 = ${getWGSLFloatLiteral(GPU_TERRAIN_RADIO_MAXIMUM_FREQUENCY_HZ)};
const LIGHT_SPEED: f32 = ${getWGSLFloatLiteral(LIGHT_SPEED_METERS_PER_SECOND)};
const MAXIMUM_CURVATURE: f32 = ${getWGSLFloatLiteral(TERRAIN_RADIO_MAXIMUM_CURVATURE)};
${IS_FINITE_VALUE_WGSL}
${GUARDED_ATAN2_WGSL}
${GET_ORDERED_KEY_WGSL}
${DECIBEL_WGSL}
${PAIR_FLAGS_WGSL}
${TERRAIN_ELEVATION_SAMPLER_WGSL}
${cellSizeMode === 'uniform' ? '' : getTerrainSightLineGroundCellWGSL(cellSizeMode)}
${RADIO_PROFILE_WGSL}
`,
      body: /* wgsl */ `
  pairKeys[pairKeysOffset + index] = 0u;
  pairFlags[pairFlagsOffset + index] = 0u;
  if (settings[settingsOffset + 6u] != ${TERRAIN_RADIO_CELL_SIZE_MODES[cellSizeMode]}.0) { return; }
  let receiver = index / TRANSMITTER_COUNT;
  let receiverColumn = receiver % WIDTH;
  let receiverRow = receiver / WIDTH;
  let receiverPixel = vec2<f32>(f32(receiverColumn), f32(receiverRow));
  let positionBase = positionsOffset + 3u * (index % TRANSMITTER_COUNT);
  let signalBase = signalsOffset + 2u * (index % TRANSMITTER_COUNT);
  let transmitterPixel = vec2<f32>(positions[positionBase], positions[positionBase + 1u]);
  let transmitterHeight = positions[positionBase + 2u];
  let receiverHeight = settings[settingsOffset];
  let curvature = settings[settingsOffset + 1u];
  let radiatedPower = signals[signalBase];
  let frequency = signals[signalBase + 1u];
  if (!isFiniteValue(transmitterPixel.x) || !isFiniteValue(transmitterPixel.y) ||
      any(transmitterPixel < vec2<f32>(0.0)) ||
      any(transmitterPixel > vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u))) ||
      !isAntennaHeight(transmitterHeight) || !isAntennaHeight(receiverHeight) ||
      !isFiniteValue(radiatedPower) || !isFiniteValue(frequency) ||
      frequency < MINIMUM_FREQUENCY || frequency > MAXIMUM_FREQUENCY ||
      !isFiniteValue(curvature) || curvature < 0.0 || curvature > MAXIMUM_CURVATURE) { return; }

  if (!isValidPixel(receiverColumn, receiverRow)) { return; }
  let receiverGround = getElevation(receiverColumn, receiverRow);
  if (!isFiniteValue(receiverGround)) { return; }

  let packedCellSize = vec2<f32>(settings[settingsOffset + 2u], settings[settingsOffset + 3u]);
  let cellSize = ${
    cellSizeMode === 'uniform'
      ? 'packedCellSize'
      : 'getRayGroundCell(packedCellSize, settings[settingsOffset + 4u], settings[settingsOffset + 5u], 0.5 * (transmitterPixel.y + receiverPixel.y) + 0.5)'
  };
  if (!isFiniteValue(cellSize.x) || !isFiniteValue(cellSize.y) || any(cellSize <= vec2<f32>(0.0))) { return; }

  // Follow the same physical profile when the endpoints are swapped. The scan's first edge
  // on an exact tie is then independent of which endpoint supplies the transmitter.
  let reverseProfile = receiverPixel.y < transmitterPixel.y ||
    (receiverPixel.y == transmitterPixel.y && receiverPixel.x < transmitterPixel.x);
  let startPixel = select(transmitterPixel, receiverPixel, reverseProfile);
  let endPixel = select(receiverPixel, transmitterPixel, reverseProfile);
  let datumPixel = vec2<u32>(floor(startPixel));
  let elevationDatum = getElevation(datumPixel.x, datumPixel.y);
  if (!isFiniteValue(elevationDatum)) { return; }
  let transmitterSample = sampleRadioElevation(transmitterPixel, elevationDatum);
  if (transmitterSample.y == 0.0 || !isFiniteValue(transmitterSample.x)) { return; }
  let relativeReceiverGround = receiverGround - elevationDatum;
  let startGround = select(transmitterSample.x, relativeReceiverGround, reverseProfile);
  let endGround = select(relativeReceiverGround, transmitterSample.x, reverseProfile);
  let startHeight = select(transmitterHeight, receiverHeight, reverseProfile);
  let endHeight = (endGround - startGround) + select(receiverHeight, transmitterHeight, reverseProfile);
  let delta = endPixel - startPixel;
  let groundDistance = length(delta * cellSize);
  let slantDistance = length(vec2<f32>(groundDistance, endHeight - startHeight));
  if (!isFiniteValue(slantDistance) || slantDistance > MAXIMUM_DISTANCE) { return; }

  let nominalIntervals = max(1u, u32(ceil(max(abs(delta.x), abs(delta.y)))));
  let intervals = min(nominalIntervals, MAXIMUM_PROFILE_SAMPLES + 1u);
  let inverseWavelength = frequency / LIGHT_SPEED;
  let freeSpaceLoss = 2.0 * DECIBELS_PER_LOG2 *
    log2(12.566370614359172 * max(slantDistance, MINIMUM_DISTANCE) * inverseWavelength);
  var diffractionLoss = 0.0;
  var visible = true;
  if (intervals > 1u) {
    let profile = RadioProfile(startPixel, endPixel, elevationDatum, startGround, intervals, groundDistance,
      (curvature * groundDistance) * groundDistance, inverseWavelength);
    let dominant = findRadioEdge(profile, 0u, intervals, startHeight, endHeight, false);
    if (!dominant.valid) { return; }
    visible = dominant.diffractionParameter <= 0.0;
    diffractionLoss = getKnifeEdgeLoss(dominant.diffractionParameter);
    ${
      diffractionMethod === 'deygout'
        ? /* wgsl */ `
    if (diffractionLoss > 0.0) {
      let leading = findRadioEdge(profile, 0u, dominant.sampleIndex, startHeight, dominant.height, true);
      let trailing = findRadioEdge(profile, dominant.sampleIndex, intervals, dominant.height, endHeight, true);
      if (!leading.valid || !trailing.valid) { return; }
      diffractionLoss += getKnifeEdgeLoss(leading.diffractionParameter) +
        getKnifeEdgeLoss(trailing.diffractionParameter);
    }`
        : ''
    }
  }
  let power = radiatedPower - freeSpaceLoss - diffractionLoss;
  if (!isFiniteValue(power)) { return; }
  // Collapse signed zeros so equal dBm always ties on transmitter row.
  pairKeys[pairKeysOffset + index] = getOrderedKey(select(power, 0.0, power == 0.0));
  pairFlags[pairFlagsOffset + index] =
    select(0u, LINE_OF_SIGHT, visible) | select(0u, FULL_PROFILE, intervals == nominalIntervals);
`
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-peaks`,
      segmentOffsets,
      input: pairKeys,
      output: receiverKeys,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-server-candidates`,
      operation: OPERATION,
      variant: props.aggregation,
      bindings: [
        {name: 'pairKeys', view: pairKeys, type: 'u32', access: 'read'},
        {name: 'receiverKeys', view: receiverKeys, type: 'u32', access: 'read'},
        {name: 'serverCandidates', view: serverCandidates, type: 'u32', access: 'read_write'},
        ...(energies
          ? [{name: 'energies', view: energies, type: 'f32', access: 'read_write'} as const]
          : [])
      ],
      invocationCount: pairCount,
      declarations: energies ? DECODE_ORDERED_KEY_WGSL + DECIBEL_WGSL : '',
      body: /* wgsl */ `
  let key = pairKeys[pairKeysOffset + index];
  let peak = receiverKeys[receiverKeysOffset + index / ${transmitterCount}u];
  serverCandidates[serverCandidatesOffset + index] =
    select(0xffffffffu, index % ${transmitterCount}u, key != 0u && key == peak);
  ${
    energies
      ? /* wgsl */ `
  var energy = 0.0;
  if (key != 0u) {
    // Normalize in dBm before exponentiating; at least one valid term is exactly one.
    energy = exp2((decodeOrderedKey(key) - decodeOrderedKey(peak)) / DECIBELS_PER_LOG2);
  }
  energies[energiesOffset + index] = energy;`
      : ''
  }
`
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-best-server`,
      segmentOffsets,
      input: serverCandidates,
      output: output.bestServerIndex,
      operation: 'min'
    }).getCommandNodes(graph),
    ...(energies && totalEnergies
      ? new GPUSegmentedReduction({
          id: `${id}-energy-sum`,
          segmentOffsets,
          input: energies,
          output: totalEnergies,
          operation: 'sum'
        }).getCommandNodes(graph)
      : []),
    createWGSLKernelNode(graph, {
      id: `${id}-receivers`,
      operation: OPERATION,
      variant: props.aggregation,
      bindings: [
        {name: 'pairFlags', view: pairFlags, type: 'u32', access: 'read'},
        {name: 'receiverKeys', view: receiverKeys, type: 'u32', access: 'read'},
        {name: 'bestServer', view: output.bestServerIndex, type: 'u32', access: 'read'},
        {name: 'receivedPower', view: output.receivedPower, type: 'f32', access: 'read_write'},
        {name: 'lineOfSight', view: output.lineOfSight, type: 'u32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
        ...(totalEnergies
          ? [{name: 'totalEnergies', view: totalEnergies, type: 'f32', access: 'read'} as const]
          : [])
      ],
      invocationCount: cellCount,
      declarations: DECODE_ORDERED_KEY_WGSL + GET_NAN_WGSL + DECIBEL_WGSL + PAIR_FLAGS_WGSL,
      body: /* wgsl */ `
  let best = bestServer[bestServerOffset + index];
  var power = getNaN();
  var visible = 0u;
  if (best != 0xffffffffu) {
    power = decodeOrderedKey(receiverKeys[receiverKeysOffset + index]);
    ${totalEnergies ? 'power += DECIBELS_PER_LOG2 * log2(totalEnergies[totalEnergiesOffset + index]);' : ''}
    visible = pairFlags[pairFlagsOffset + index * ${transmitterCount}u + best] & LINE_OF_SIGHT;
  }
  receivedPower[receivedPowerOffset + index] = power;
  lineOfSight[lineOfSightOffset + index] = visible;
  validity[validityOffset + index] = select(0u, 1u, best != 0xffffffffu);
`
    }),
    ...new GPUReduction({
      id: `${id}-profile-completeness`,
      input: pairFlags,
      output: minimumFlags,
      operation: 'min'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      variant: 'status',
      bindings: [
        {name: 'minimumFlags', view: minimumFlags, type: 'u32', access: 'read'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        }
      ],
      invocationCount: 1,
      declarations: PAIR_FLAGS_WGSL,
      body: /* wgsl */ `
  complete[completeOffset] = select(0u, 1u, minimumFlags[minimumFlagsOffset] >= FULL_PROFILE);
  approximation[approximationOffset] = 1u;
`
    })
  ];
}
