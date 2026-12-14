// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import type {
  GPURasterBand,
  GPURasterBufferBand,
  GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {RASTER_BAND_CANONICALIZATION_NODE_COUNT} from '../raster-expansion-utils';
import {RASTER_FINITE_WGSL, rasterBinding} from '../remote-sensing/raster-kernel-utils';
import type {GPURasterMosaicProps} from './gpu-raster-mosaic';
import {
  createRasterMosaicBalanceNodes,
  getMosaicBalancePlan,
  type RasterMosaicBalancePlan
} from './raster-mosaic-balance-kernels';
import {
  GPU_RASTER_MOSAIC_NO_SOURCE,
  MOSAIC_OPERATION,
  MOSAIC_PARAMETER_HEADER_LENGTH
} from './raster-mosaic-parameters';

// Published luma.gl raster neighborhood and texture conversion dispatch 8×8 tiles.
const CONVERSION_TILE_WIDTH = 8;
const NO_SOURCE = `0x${GPU_RASTER_MOSAIC_NO_SOURCE.toString(16)}u`;

export type RasterMosaicPlanes = {
  /** [band, source, cell], with cells contiguous. */
  values: GraphDataView<'float32'>;
  /** [source, cell]. */
  eligible: GraphDataView<'uint32'>;
};

export type RasterMosaicPlan = {
  cellCount: number;
  balance?: RasterMosaicBalancePlan;
  conversion: {buffer: boolean; texture: boolean; bufferBindingCount: number};
  scratchByteLengths: Readonly<Record<string, number>>;
  estimatedCommandNodeCount: number;
};

function isCanonicalBuffer(band: GPURasterBand): band is GPURasterBufferBand<'float32'> {
  return (
    band.storage.kind === 'buffer' &&
    band.format === 'float32' &&
    band.scale === undefined &&
    band.offset === undefined &&
    band.noDataValue === undefined
  );
}

export function getMosaicPlan(
  id: string,
  props: GPURasterMosaicProps,
  cellCount: number
): RasterMosaicPlan {
  const sourceCount = props.sources.length;
  const bandCount = props.output.values.length;
  const balance = props.balance
    ? getMosaicBalancePlan(id, cellCount, sourceCount * bandCount)
    : undefined;
  const planes = props.sources.flatMap(source => [
    ...source.bands,
    ...(source.quality ? [source.quality] : []),
    ...(source.edgeDistance ? [source.edgeDistance] : [])
  ]);
  const conversions = planes.filter(band => !isCanonicalBuffer(band));
  const conversionCount = conversions.length;
  const bufferConversions = conversions.filter(band => band.storage.kind === 'buffer');
  const conversion = {
    buffer: bufferConversions.length > 0,
    texture: conversions.some(band => band.storage.kind === 'texture'),
    bufferBindingCount: bufferConversions.some(band => band.validity) ? 4 : 3
  };
  return {
    cellCount,
    balance,
    conversion,
    scratchByteLengths: {
      'packed mosaic values': cellCount * sourceCount * bandCount * 4,
      'packed mosaic eligibility': cellCount * sourceCount * 4,
      'packed mosaic quality and edge distance': cellCount * sourceCount * 8,
      'mosaic selected sources': cellCount * 4,
      ...(conversionCount ? {'canonical band values and validity': cellCount * 4} : {}),
      ...balance?.scratchByteLengths
    },
    estimatedCommandNodeCount:
      sourceCount +
      planes.length +
      conversionCount * RASTER_BAND_CANONICALIZATION_NODE_COUNT +
      1 +
      bandCount +
      (balance?.estimatedCommandNodeCount ?? 0)
  };
}

/** Match the selected published conversion's limits before creating graph resources. */
export function validateMosaicConversionDispatch(
  device: Device,
  id: string,
  grid: GPURasterMetadata,
  plan: RasterMosaicPlan
): void {
  const {buffer, texture, bufferBindingCount} = plan.conversion;
  if (!buffer && !texture) return;
  const limits = device.limits;
  validateMaximumCount(
    id,
    'grid.width conversion workgroups',
    Math.ceil(grid.width / CONVERSION_TILE_WIDTH),
    limits.maxComputeWorkgroupsPerDimension,
    'maxComputeWorkgroupsPerDimension'
  );
  validateMaximumCount(
    id,
    'grid.height conversion workgroups',
    Math.ceil(grid.height / CONVERSION_TILE_WIDTH),
    limits.maxComputeWorkgroupsPerDimension,
    'maxComputeWorkgroupsPerDimension'
  );
  validateMaximumCount(
    id,
    'conversion workgroup width',
    CONVERSION_TILE_WIDTH,
    limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'conversion workgroup height',
    CONVERSION_TILE_WIDTH,
    limits.maxComputeWorkgroupSizeY
  );
  const tileCellCount = CONVERSION_TILE_WIDTH ** 2;
  validateMaximumCount(
    id,
    'conversion workgroup invocations',
    tileCellCount,
    limits.maxComputeInvocationsPerWorkgroup
  );
  if (buffer) {
    validateMaximumCount(
      id,
      'conversion workgroup storage bytes',
      tileCellCount * 8,
      limits.maxComputeWorkgroupStorageSize
    );
    validateMaximumCount(
      id,
      'conversion storage bindings',
      bufferBindingCount,
      limits.maxStorageBuffersPerShaderStage
    );
  }
}

export function createRasterMosaicNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterMosaicProps,
  plan: RasterMosaicPlan
): GPUCommandNode<Parameters>[] {
  const {grid, rule, output, parameters} = props;
  const {cellCount} = plan;
  const sourceCount = props.sources.length;
  const sourceCellCount = sourceCount * cellCount;
  const values = createTransientView(
    graph,
    `${id}-values`,
    'float32',
    sourceCellCount * output.values.length
  );
  const eligible = createTransientView(graph, `${id}-eligible`, 'uint32', sourceCellCount);
  const auxiliary = createTransientView(
    graph,
    `${id}-quality-and-edge-distance`,
    'float32',
    sourceCellCount * 2
  );
  const selected = createTransientView(graph, `${id}-selected`, 'uint32', cellCount);
  const nodes: GPUCommandNode<Parameters>[] = [];

  for (const [sourceIndex, source] of props.sources.entries()) {
    const sourceId = `${id}-source-${sourceIndex}`;
    const boundsOffset = MOSAIC_PARAMETER_HEADER_LENGTH + sourceIndex * 4;
    const planeOffset = sourceIndex * cellCount;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${sourceId}-initialize`,
        operation: MOSAIC_OPERATION,
        invocationCount: cellCount,
        bindings: [
          ...(source.mask ? [rasterBinding('clearMask', source.mask)] : []),
          rasterBinding('parameters', parameters),
          rasterBinding('eligible', eligible, true),
          rasterBinding('auxiliary', auxiliary, true)
        ],
        declarations: `${RASTER_FINITE_WGSL}
fn isPixelEndpoint(value: f32, maximum: u32) -> bool {
  return finite(value) && value >= 0.0 && value <= f32(maximum) && floor(value) == value;
}`,
        body: `let column = index % ${grid.width}u;
let row = index / ${grid.width}u;
let observation = ${planeOffset}u + index;
var edgeDistance = 0.0;
var keep = false;
let bounds = parametersOffset + ${boundsOffset}u;
let left = parameters[bounds];
let top = parameters[bounds + 1u];
let right = parameters[bounds + 2u];
let bottom = parameters[bounds + 3u];
if (isPixelEndpoint(left, ${grid.width}u) && isPixelEndpoint(right, ${grid.width}u) &&
    isPixelEndpoint(top, ${grid.height}u) && isPixelEndpoint(bottom, ${grid.height}u)) {
  if (column >= u32(left) && column < u32(right) && row >= u32(top) && row < u32(bottom)) {
    let horizontal = min(column - u32(left), u32(right) - 1u - column);
    let vertical = min(row - u32(top), u32(bottom) - 1u - row);
    edgeDistance = f32(min(horizontal, vertical)) + 0.5;
    keep = ${source.mask ? 'clearMask[clearMaskOffset + index] != 0u' : 'true'};
  }
}
eligible[eligibleOffset + observation] = select(0u, 1u, keep);
auxiliary[auxiliaryOffset + 2u * observation] = 0.0;
auxiliary[auxiliaryOffset + 2u * observation + 1u] = edgeDistance;`
      })
    );

    for (const [bandIndex, band] of source.bands.entries()) {
      const bandOffset = bandIndex * sourceCellCount + planeOffset;
      appendPackNode(
        band,
        `${sourceId}-band-${bandIndex}`,
        [rasterBinding('packedValues', values, true), rasterBinding('eligible', eligible, true)],
        `
packedValues[packedValuesOffset + ${bandOffset}u + index] = value;
if (!usable) { eligible[eligibleOffset + ${planeOffset}u + index] = 0u; }`
      );
    }
    if (source.quality) {
      appendPackNode(
        source.quality,
        `${sourceId}-quality`,
        [rasterBinding('auxiliary', auxiliary, true)],
        `auxiliary[auxiliaryOffset + 2u * (${planeOffset}u + index)] = select(missing(), value, usable);`
      );
    }
    if (source.edgeDistance) {
      appendPackNode(
        source.edgeDistance,
        `${sourceId}-edge-distance`,
        [rasterBinding('auxiliary', auxiliary, true)],
        `let distanceBits = bitcast<u32>(value);
auxiliary[auxiliaryOffset + 2u * (${planeOffset}u + index) + 1u] =
  bitcast<f32>(select(0u, distanceBits, usable && distanceBits < 0x7f800000u));`
      );
    }
  }
  if (props.balance && output.balance && plan.balance) {
    nodes.push(
      ...createRasterMosaicBalanceNodes(
        graph,
        id,
        {values, eligible},
        parameters,
        output.balance,
        cellCount,
        sourceCount,
        output.values.length,
        plan.balance
      )
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-select`,
      operation: MOSAIC_OPERATION,
      variant: rule.kind,
      invocationCount: cellCount,
      bindings: [
        rasterBinding('eligible', eligible),
        ...(rule.kind === 'highest-quality' ? [rasterBinding('auxiliary', auxiliary)] : []),
        ...(rule.kind === 'closest-date'
          ? [
              {...rasterBinding('dates', rule.dates), type: 'u32' as const},
              {...rasterBinding('parameters', parameters), type: 'u32' as const}
            ]
          : []),
        ...(rule.kind === 'median' ? [rasterBinding('packedValues', values)] : []),
        rasterBinding('winners', output.sourceIndex, true),
        rasterBinding('validity', output.validity, true),
        rasterBinding('selected', selected, true)
      ],
      declarations: `${RASTER_FINITE_WGSL}
${rule.kind === 'median' ? getMedianWGSL(sourceCount, cellCount, 0) : ''}
${rule.kind === 'closest-date' ? DATE_COMPARISON_WGSL : ''}`,
      body: getSelectBody(rule.kind, sourceCount, cellCount)
    })
  );
  for (const [bandIndex, destination] of output.values.entries()) {
    const bandOffset = bandIndex * sourceCellCount;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-write-band-${bandIndex}`,
        operation: MOSAIC_OPERATION,
        variant: rule.kind,
        invocationCount: cellCount,
        bindings: [
          rasterBinding('packedValues', values),
          rasterBinding('auxiliary', auxiliary),
          rasterBinding('winners', output.sourceIndex),
          rasterBinding('selected', selected),
          rasterBinding('parameters', parameters),
          rasterBinding('destination', destination, true)
        ],
        declarations: `${RASTER_FINITE_WGSL}
${INTERPOLATION_WGSL}
${COMPENSATED_SUM_WGSL}
${rule.kind === 'median' ? getMedianWGSL(sourceCount, cellCount, bandOffset) : ''}
fn getBandValue(sourceIndex: u32, cell: u32) -> f32 {
  return packedValues[packedValuesOffset + ${bandOffset}u + sourceIndex * ${cellCount}u + cell];
}
fn getClampedDistance(observation: u32, cell: u32, width: u32) -> u32 {
  let distance = auxiliary[auxiliaryOffset + 2u * (observation * ${cellCount}u + cell) + 1u];
  return min(bitcast<u32>(distance), width);
}
fn getRelativeWeight(distance: u32, maximumDistance: u32) -> f32 {
  if (distance == maximumDistance) { return 1.0; }
  // Subnormal distances share the same unit, 2^-149. Divide the encoded integers.
  if (maximumDistance < 0x800000u) { return f32(distance) / f32(maximumDistance); }
  // Keep the divisor in WGSL's specified range by scaling the exponent of both terms.
  if (maximumDistance > 0x7e800000u) {
    if (distance < 0x01800000u) { return 0.0; }
    return bitcast<f32>(distance - 0x01000000u) / bitcast<f32>(maximumDistance - 0x01000000u);
  }
  return bitcast<f32>(distance) / bitcast<f32>(maximumDistance);
}
fn blendSignedValues(cell: u32, validSources: u32, width: u32, maximumDistance: u32, maximumMagnitude: u32) -> f32 {
  // At most 16 terms. Scale large values by an exact power of two to leave room for their sum.
  let scaleDown = maximumMagnitude >= 0x7d800000u; // 2^124
  let scale = select(1.0, 0.0625, scaleDown);
  var numerator = vec2<f32>(0.0);
  var denominator = vec2<f32>(0.0);
  for (var other = 0u; other < ${sourceCount}u; other++) {
    if ((validSources & (1u << other)) == 0u) { continue; }
    let weight = getRelativeWeight(getClampedDistance(other, cell, width), maximumDistance);
    let contribution = (getBandValue(other, cell) * scale) * weight;
    numerator = addCompensatedValue(numerator, contribution);
    denominator = addCompensatedValue(denominator, weight);
  }
  let limit = bitcast<f32>(maximumMagnitude) * scale;
  // The weighted mean cannot exceed the largest input magnitude. Enforce the bound before rescaling.
  let mean = clamp(getCompensated(numerator) / getCompensated(denominator), -limit, limit);
  return mean * select(1.0, 16.0, scaleDown);
}`,
        body: `let winner = winners[winnersOffset + index];
if (winner == ${NO_SOURCE}) { destination[destinationOffset + index] = missing(); return; }
let validSources = selected[selectedOffset + index];
${
  rule.kind === 'median'
    ? 'let pair = getMiddleValues(index, validSources); var value = interpolate(pair.x, pair.y, 0.5);'
    : 'var value = getBandValue(winner, index);'
}
let width = bitcast<u32>(parameters[parametersOffset]);
if (width > 0u && width < 0x7f800000u) {
  var maximumDistance = 0u;
  var greatestWeightSource = 0u;
  var withinFeatherWidth = false;
  var maximumMagnitude = 0u;
  var valueSigns = 0u;
  for (var other = 0u; other < ${sourceCount}u; other++) {
    if ((validSources & (1u << other)) == 0u) { continue; }
    let distance = getClampedDistance(other, index, width);
    withinFeatherWidth = withinFeatherWidth || distance < width;
    if (distance > maximumDistance) {
      maximumDistance = distance;
      greatestWeightSource = other;
    }
    if (distance > 0u) {
      let bits = bitcast<u32>(getBandValue(other, index));
      let magnitude = bits & 0x7fffffffu;
      if (magnitude > 0u) {
        maximumMagnitude = max(maximumMagnitude, magnitude);
        valueSigns = valueSigns | select(1u, 2u, bits >= 0x80000000u);
      }
    }
  }
  if (withinFeatherWidth && maximumDistance > 0u) {
    if (valueSigns == 3u) {
      // Opposing contributions can cancel. Preserve small terms until after the sum.
      value = blendSignedValues(index, validSources, width, maximumDistance, maximumMagnitude);
    } else {
      // With a single sign, the existing convex interpolation stays in range even near maxFloat32.
      // The largest clamped distance gives its source unit weight, keeping the sum away from zero.
      var weightSum = 1.0;
      value = getBandValue(greatestWeightSource, index);
      for (var other = 0u; other < ${sourceCount}u; other++) {
        if (other == greatestWeightSource || (validSources & (1u << other)) == 0u) { continue; }
        let weight = getRelativeWeight(getClampedDistance(other, index, width), maximumDistance);
        let contribution = getBandValue(other, index);
        weightSum += weight;
        value = interpolate(value, contribution, weight / weightSum);
      }
    }
  }
}
destination[destinationOffset + index] = value;`
      })
    );
  }
  return nodes;

  function appendPackNode(
    band: GPURasterBand,
    nodeId: string,
    bindings: WGSLKernelBinding[],
    body: string
  ): void {
    const canonical = isCanonicalBuffer(band)
      ? band
      : (() => {
          const result = getRasterBufferBandNodes(graph, nodeId, band, grid, true);
          nodes.push(...result.nodes);
          return result.band;
        })();
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${nodeId}-pack`,
        operation: MOSAIC_OPERATION,
        invocationCount: cellCount,
        bindings: [
          rasterBinding('bandValues', canonical.storage.values),
          ...(canonical.validity ? [rasterBinding('bandValidity', canonical.validity)] : []),
          ...bindings
        ],
        declarations: RASTER_FINITE_WGSL,
        body: `let value = bandValues[bandValuesOffset + index];
let usable = finite(value)${canonical.validity ? ' && bandValidity[bandValidityOffset + index] != 0u' : ''};
${body}`
      })
    );
  }
}

const INTERPOLATION_WGSL = `// A convex combination without subtracting opposite extreme values.
fn interpolate(first: f32, second: f32, weight: f32) -> f32 {
  if (weight == 0.0) { return first; }
  if (weight == 1.0) { return second; }
  if ((first >= 0.0) == (second >= 0.0)) { return first + (second - first) * weight; }
  return first * (1.0 - weight) + second * weight;
}`;

// Exact across the binary32 range, including subnormals and opposite-sign extremes.
const DATE_COMPARISON_WGSL = `
fn dateOrder(bits: u32) -> u32 {
  let magnitude = bits & 0x7fffffffu;
  if ((bits & 0x80000000u) != 0u) { return 0x80000000u - magnitude; }
  return 0x80000000u + magnitude;
}

// Base-2^24 digit of a binary32 magnitude expressed in units of 2^-149.
fn dateMagnitudeDigit(bits: u32, digit: u32, doubled: u32) -> u32 {
  let biasedExponent = (bits >> 23u) & 255u;
  let shift = max(1u, biasedExponent) - 1u + doubled;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
  let digitBit = digit * 24u;
  if (digitBit >= shift) {
    if (digitBit - shift < 24u) { return significand >> (digitBit - shift); }
  } else if (shift - digitBit < 24u) {
    return (significand << (shift - digitBit)) & 0xffffffu;
  }
  return 0u;
}

// Across the center compare candidate + incumbent with 2 * center. Add the positive and
// negative magnitudes separately, carrying upward; the highest distinct digit decides.
// Twelve 24-bit digits cover the full binary32 exponent range, including a doubled date.
fn compareDateMidpoint(candidate: u32, incumbent: u32, center: u32) -> i32 {
  let candidateNegative = candidate >= 0x80000000u;
  let incumbentNegative = incumbent >= 0x80000000u;
  let centerNegative = center < 0x80000000u; // Subtract the doubled center.
  var positiveCarry = 0u;
  var negativeCarry = 0u;
  var comparison = 0i;
  for (var digit = 0u; digit < 12u; digit++) {
    let candidateDigit = dateMagnitudeDigit(candidate, digit, 0u);
    let incumbentDigit = dateMagnitudeDigit(incumbent, digit, 0u);
    let centerDigit = dateMagnitudeDigit(center, digit, 1u);
    let positive = positiveCarry + select(candidateDigit, 0u, candidateNegative) +
      select(incumbentDigit, 0u, incumbentNegative) + select(centerDigit, 0u, centerNegative);
    let negative = negativeCarry + select(0u, candidateDigit, candidateNegative) +
      select(0u, incumbentDigit, incumbentNegative) + select(0u, centerDigit, centerNegative);
    // At most three 24-bit terms and a carry of two: the u32 sums cannot overflow.
    positiveCarry = positive >> 24u;
    negativeCarry = negative >> 24u;
    let positiveDigit = positive & 0xffffffu;
    let negativeDigit = negative & 0xffffffu;
    if (positiveDigit != negativeDigit) {
      comparison = select(-1i, 1i, positiveDigit > negativeDigit);
    }
  }
  return comparison;
}
fn isDateFinite(bits: u32) -> bool {
  return (bits & 0x7f800000u) != 0x7f800000u;
}
fn isCloser(candidateDate: u32, incumbentDate: u32, centerDate: u32) -> bool {
  let candidate = dateOrder(candidateDate);
  let incumbent = dateOrder(incumbentDate);
  let center = dateOrder(centerDate);
  if (candidate <= center && incumbent <= center) { return candidate > incumbent; }
  if (candidate >= center && incumbent >= center) { return candidate < incumbent; }
  let midpointOrder = compareDateMidpoint(candidateDate, incumbentDate, centerDate);
  if (candidate < incumbent) { return midpointOrder > 0i; }
  return midpointOrder < 0i;
}`;

function getMedianWGSL(sourceCount: number, cellCount: number, bandOffset: number): string {
  return `fn getMiddleValues(cell: u32, validSources: u32) -> vec2<f32> {
  var ordered: array<f32, ${sourceCount}>;
  var count = 0u;
  for (var observation = 0u; observation < ${sourceCount}u; observation++) {
    if ((validSources & (1u << observation)) == 0u) { continue; }
    let value = packedValues[packedValuesOffset + ${bandOffset}u + observation * ${cellCount}u + cell];
    var position = count;
    for (var insertion = 0u; insertion < ${sourceCount}u; insertion++) {
      if (position == 0u) { break; }
      let previous = ordered[position - 1u];
      if (previous <= value) { break; }
      ordered[position] = previous;
      position--;
    }
    ordered[position] = value;
    count++;
  }
  return vec2<f32>(ordered[(count - 1u) / 2u], ordered[count / 2u]);
}`;
}

function getSelectBody(
  kind: GPURasterMosaicProps['rule']['kind'],
  sourceCount: number,
  cellCount: number
): string {
  const score =
    kind === 'highest-quality'
      ? 'let score = auxiliary[auxiliaryOffset + 2u * observation]; if (!finite(score)) { continue; }'
      : kind === 'closest-date'
        ? 'let score = dates[datesOffset + candidate]; if (!isDateFinite(centerDate) || !isDateFinite(score)) { continue; }'
        : 'let score = 0.0;';
  const better =
    kind === 'highest-quality'
      ? 'score > bestScore'
      : kind === 'closest-date'
        ? 'isCloser(score, bestScore, centerDate)'
        : 'false';
  return `var validSources = 0u;
var winner = ${NO_SOURCE};
var bestScore = ${kind === 'closest-date' ? '0u' : '0.0'};
${kind === 'closest-date' ? 'let centerDate = parameters[parametersOffset + 1u];' : ''}
for (var candidate = 0u; candidate < ${sourceCount}u; candidate++) {
  let observation = candidate * ${cellCount}u + index;
  if (eligible[eligibleOffset + observation] == 0u) { continue; }
  ${score}
  validSources |= 1u << candidate;
  if (winner == ${NO_SOURCE} || ${better}) { winner = candidate; bestScore = score; }
}
${
  kind === 'median'
    ? `if (validSources != 0u) {
  let pair = getMiddleValues(index, validSources);
  for (var candidate = 0u; candidate < ${sourceCount}u; candidate++) {
    if ((validSources & (1u << candidate)) == 0u) { continue; }
    let value = packedValues[packedValuesOffset + candidate * ${cellCount}u + index];
    if (value == pair.x || value == pair.y) { winner = candidate; break; }
  }
}`
    : ''
}
winners[winnersOffset + index] = winner;
validity[validityOffset + index] = select(0u, 1u, winner != ${NO_SOURCE});
selected[selectedOffset + index] = validSources;`;
}
