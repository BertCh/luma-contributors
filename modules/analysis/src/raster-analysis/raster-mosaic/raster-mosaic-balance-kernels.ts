// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL, rasterBinding} from '../remote-sensing/raster-kernel-utils';
import type {GPURasterMosaicBalanceOutput} from './gpu-raster-mosaic';
import type {RasterMosaicPlanes} from './raster-mosaic-kernels';
import {
  GPU_RASTER_MOSAIC_FIT_STATUS,
  MAXIMUM_RASTER_MOSAIC_CELL_COUNT,
  MOSAIC_OPERATION
} from './raster-mosaic-parameters';

/** Each tile reduces 64 adjacent records in a fixed binary tree, using 2048 workgroup bytes. */
const BALANCE_TILE_SIZE = 64;
/** A uint32 count and four float32 fields per reduction record. */
const BALANCE_RECORD_WORD_COUNT = 5;

export type RasterMosaicBalancePlan = {
  tileCounts: readonly number[];
  firstBufferLength: number;
  secondBufferLength: number;
  anchorBufferLength: number;
  fitCount: number;
  scratchByteLengths: Readonly<Record<string, number>>;
  estimatedCommandNodeCount: number;
};

export function getMosaicBalancePlan(
  id: string,
  cellCount: number,
  fitCount: number
): RasterMosaicBalancePlan {
  const tileCounts = [Math.ceil(cellCount / BALANCE_TILE_SIZE)];
  validateMaximumCount(
    id,
    'balance padded grid cellCount times source count times band count',
    tileCounts[0] * BALANCE_TILE_SIZE * fitCount,
    0xffffffff
  );
  while (tileCounts[tileCounts.length - 1] > 1) {
    tileCounts.push(Math.ceil(tileCounts[tileCounts.length - 1] / BALANCE_TILE_SIZE));
  }
  const anchorBufferLength = fitCount * BALANCE_RECORD_WORD_COUNT;
  const firstBufferLength = anchorBufferLength * tileCounts[0];
  const secondBufferLength = anchorBufferLength * (tileCounts[1] ?? 0);
  return {
    tileCounts,
    firstBufferLength,
    secondBufferLength,
    anchorBufferLength,
    fitCount,
    scratchByteLengths: {
      'first balance tree buffer': firstBufferLength * 4,
      'second balance tree buffer': secondBufferLength * 4,
      'balance anchors': anchorBufferLength * 4
    },
    estimatedCommandNodeCount: 3 * tileCounts.length + 3
  };
}

type BalanceReduction = 'anchor' | 'moments' | 'residual';

export function createRasterMosaicBalanceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  planes: RasterMosaicPlanes,
  parameters: GraphDataView<'float32'>,
  output: GPURasterMosaicBalanceOutput,
  cellCount: number,
  sourceCount: number,
  bandCount: number,
  plan: RasterMosaicBalancePlan
): GPUCommandNode<Parameters>[] {
  const {values, eligible} = planes;
  const {fitCount, tileCounts} = plan;
  const firstBuffer = createTransientView(
    graph,
    `${id}-balance-tree-first`,
    'uint32',
    plan.firstBufferLength
  );
  const secondBuffer = plan.secondBufferLength
    ? createTransientView(graph, `${id}-balance-tree-second`, 'uint32', plan.secondBufferLength)
    : firstBuffer;
  const anchors = createTransientView(
    graph,
    `${id}-balance-anchors`,
    'uint32',
    plan.anchorBufferLength
  );
  const lastBuffer = tileCounts.length % 2 === 1 ? firstBuffer : secondBuffer;
  const coefficientBinding = (write = false) =>
    rasterBinding('coefficients', output.coefficients, write);
  const parameterBinding = rasterBinding('parameters', parameters);
  const bands = `${bandCount}u`;
  const referenceWGSL = `const INVALID_REFERENCE: u32 = ${sourceCount}u;
fn getReferenceSource() -> u32 {
  let reference = parameters[parametersOffset + 3u];
  if (finite(reference) && reference >= 0.0 && reference < f32(INVALID_REFERENCE) && floor(reference) == reference) {
    return u32(reference);
  }
  return INVALID_REFERENCE;
}`;
  const decodeFit = `let sourceIndex = fit / ${bands};
let bandIndex = fit % ${bands};
let reference = getReferenceSource();`;
  const overlap = `let sourceCell = sourceIndex * ${cellCount}u + cell;
let referenceCell = reference * ${cellCount}u + cell;
let bandOffset = bandIndex * ${sourceCount * cellCount}u;`;
  const status = GPU_RASTER_MOSAIC_FIT_STATUS;

  return [
    ...createReduction('anchor'),
    ...createReduction('moments'),
    createWGSLKernelNode(graph, {
      id: `${id}-solve-balance`,
      operation: MOSAIC_OPERATION,
      invocationCount: fitCount,
      bindings: [
        rasterBinding('previous', lastBuffer),
        rasterBinding('anchors', anchors),
        parameterBinding,
        coefficientBinding(true),
        rasterBinding('overlapCounts', output.overlapCounts, true),
        rasterBinding('fitStatus', output.status, true)
      ],
      declarations: `${RASTER_FINITE_WGSL}
${BALANCE_RECORD_WGSL}
${readRecordWGSL('previous')}
${readRecordWGSL('anchors')}
${referenceWGSL}
${SCALED_RADIOMETRY_WGSL}`,
      body: `let fit = index;
${decodeFit}
let anchor = read_anchors(fit);
let moments = read_previous(fit);
var transform = vec2<f32>(1.0, 0.0);
var statusCode = ${status.success}u;
if (reference == INVALID_REFERENCE) {
  statusCode = ${status.numericalFailure}u;
} else if (sourceIndex != reference) {
  let minimum = parameters[parametersOffset + 2u];
  if (!finite(minimum) || minimum < 2.0 || minimum > ${MAXIMUM_RASTER_MOSAIC_CELL_COUNT}.0 || floor(minimum) != minimum) {
    statusCode = ${status.numericalFailure}u;
  } else if (f32(anchor.count) < minimum) {
    statusCode = ${status.insufficientOverlap}u;
  } else if (moments.values.z <= 0.0) {
    statusCode = ${status.singular}u;
  } else {
    // Covariance and scatter share centered coordinates, but the two bands have separate scales.
    let predictorExponent = splitRadiometry(anchor.values.z).exponent;
    let responseExponent = splitRadiometry(anchor.values.w).exponent;
    let scatter = splitRadiometry(moments.values.z);
    let covariance = splitRadiometry(moments.values.w);
    let gainBits = encodeRadiometry(normalizeRadiometry(covariance.fraction / scatter.fraction,
      responseExponent - predictorExponent + covariance.exponent - scatter.exponent));
    let gainRoundedToZero = covariance.fraction != 0.0 && (gainBits & 0x7fffffffu) == 0u;
    if (gainBits != UNREPRESENTABLE_RADIOMETRY && !gainRoundedToZero) {
      let gain = bitcast<f32>(gainBits);
      let decrement = splitRadiometry(bitcast<f32>(gainBits ^ 0x80000000u));
      let anchorIntercept = radiometryMultiplyAdd(decrement, splitRadiometry(anchor.values.x),
        splitRadiometry(anchor.values.y));
      let meanPredictor = normalizeRadiometry(moments.values.x, predictorExponent);
      let meanResponse = normalizeRadiometry(moments.values.y, responseExponent);
      let meanIntercept = radiometryMultiplyAdd(decrement, meanPredictor, meanResponse);
      let offsetBits = encodeRadiometry(radiometryMultiplyAdd(
        splitRadiometry(1.0), anchorIntercept, meanIntercept));
      if (offsetBits != UNREPRESENTABLE_RADIOMETRY) { transform = vec2<f32>(gain, bitcast<f32>(offsetBits)); }
      else { statusCode = ${status.numericalFailure}u; }
    } else {
      statusCode = ${status.numericalFailure}u;
    }
  }
}
coefficients[coefficientsOffset + 2u * fit] = transform.x;
coefficients[coefficientsOffset + 2u * fit + 1u] = transform.y;
overlapCounts[overlapCountsOffset + fit] = anchor.count;
fitStatus[fitStatusOffset + fit] = statusCode;`
    }),
    ...createReduction('residual'),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-balance-residual`,
      operation: MOSAIC_OPERATION,
      invocationCount: fitCount,
      bindings: [
        rasterBinding('previous', lastBuffer),
        parameterBinding,
        coefficientBinding(true),
        rasterBinding('fitStatus', output.status, true),
        rasterBinding('residual', output.residual, true)
      ],
      declarations: `${RASTER_FINITE_WGSL}
${BALANCE_RECORD_WGSL}
${readRecordWGSL('previous')}
${referenceWGSL}
${SCALED_RADIOMETRY_WGSL}`,
      body: `let fit = index;
let sourceIndex = fit / ${bands};
let reference = getReferenceSource();
var residualBits = UNREPRESENTABLE_RADIOMETRY;
if (sourceIndex == reference) {
  residualBits = 0u;
} else if (fitStatus[fitStatusOffset + fit] == ${status.success}u) {
  let record = read_previous(fit);
  if (record.count > 0u && record.values.w == 0.0) {
    let normalized = record.values.x * sqrt(clamp(record.values.z, 0.0, 1.0));
    residualBits = encodeRadiometry(normalizeRadiometry(normalized, i32(record.values.y)));
  }
  if (residualBits == UNREPRESENTABLE_RADIOMETRY) {
    coefficients[coefficientsOffset + 2u * fit] = 1.0;
    coefficients[coefficientsOffset + 2u * fit + 1u] = 0.0;
    fitStatus[fitStatusOffset + fit] = ${status.numericalFailure}u;
  }
}
residual[residualOffset + fit] = bitcast<f32>(residualBits);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-apply-balance`,
      operation: MOSAIC_OPERATION,
      invocationCount: cellCount * sourceCount,
      bindings: [
        rasterBinding('packedValues', values, true),
        rasterBinding('eligible', eligible, true),
        coefficientBinding()
      ],
      declarations: `${RASTER_FINITE_WGSL}
${SCALED_RADIOMETRY_WGSL}
${APPLY_BALANCE_WGSL}`,
      body: `let sourceIndex = index / ${cellCount}u;
if (eligible[eligibleOffset + index] == 0u) { return; }
for (var bandIndex = 0u; bandIndex < ${bands}; bandIndex++) {
  let valueIndex = packedValuesOffset + bandIndex * ${cellCount * sourceCount}u + index;
  let transform = readTransform(sourceIndex * ${bands} + bandIndex);
  let corrected = applyBalance(packedValues[valueIndex], transform);
  if (corrected == UNREPRESENTABLE_RADIOMETRY) { eligible[eligibleOffset + index] = 0u; }
  else { packedValues[valueIndex] = bitcast<f32>(corrected); }
}`
    })
  ];

  function createReduction(variant: BalanceReduction): GPUCommandNode<Parameters>[] {
    return tileCounts.map((tileCount, level) => {
      const firstLevel = level === 0;
      const readBuffer = level % 2 === 0 ? secondBuffer : firstBuffer;
      const writeBuffer =
        variant === 'anchor' && level === tileCounts.length - 1
          ? anchors
          : level % 2 === 0
            ? firstBuffer
            : secondBuffer;
      const inputCount = firstLevel ? cellCount : tileCounts[level - 1];
      const groupCount = tileCount * fitCount;
      return createWGSLKernelNode(graph, {
        id: `${id}-balance-${variant}-level-${level}`,
        operation: MOSAIC_OPERATION,
        variant,
        invocationCount: groupCount * BALANCE_TILE_SIZE,
        workgroupSize: BALANCE_TILE_SIZE,
        guardIndex: false,
        bindings: [
          ...(firstLevel
            ? [
                rasterBinding('packedValues', values),
                rasterBinding('eligible', eligible),
                parameterBinding,
                ...(variant === 'moments' ? [rasterBinding('anchors', anchors)] : []),
                ...(variant === 'residual'
                  ? [coefficientBinding(), rasterBinding('fitStatus', output.status)]
                  : [])
              ]
            : [rasterBinding('previous', readBuffer)]),
          rasterBinding('partials', writeBuffer, true)
        ],
        declarations: `${RASTER_FINITE_WGSL}
${BALANCE_RECORD_WGSL}
var<workgroup> records: array<BalanceRecord, ${BALANCE_TILE_SIZE}>;
${firstLevel ? referenceWGSL : readRecordWGSL('previous')}
${firstLevel && variant !== 'anchor' ? SCALED_RADIOMETRY_WGSL : ''}
${firstLevel && variant === 'moments' ? readRecordWGSL('anchors') : ''}
${firstLevel && variant === 'residual' ? APPLY_BALANCE_WGSL : ''}
${{anchor: ANCHOR_MERGE_WGSL, moments: MOMENT_MERGE_WGSL, residual: RESIDUAL_MERGE_WGSL}[variant]}`,
        body: `let fit = workgroupIndex / ${tileCount}u;
let item = (workgroupIndex % ${tileCount}u) * ${BALANCE_TILE_SIZE}u + localInvocationIndex;
var record = BalanceRecord(0u, vec4<f32>(0.0));
if (fit < ${fitCount}u && item < ${inputCount}u) {
  ${firstLevel ? getPixelRecord(variant) : `record = read_previous(fit * ${inputCount}u + item);`}
}
records[localInvocationIndex] = record;
workgroupBarrier();
// Merge adjacent pairs. The earlier tile stays on the left throughout the tree.
for (var stride = 1u; stride < ${BALANCE_TILE_SIZE}u; stride *= 2u) {
  let first = localInvocationIndex * (2u * stride);
  if (first < ${BALANCE_TILE_SIZE}u) {
    records[first] = mergeRecords(records[first], records[first + stride]);
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u && workgroupIndex < ${groupCount}u) {
  let total = records[0];
  let base = partialsOffset + workgroupIndex * ${BALANCE_RECORD_WORD_COUNT}u;
  let words = bitcast<vec4<u32>>(total.values);
  partials[base] = total.count;
  partials[base + 1u] = words.x;
  partials[base + 2u] = words.y;
  partials[base + 3u] = words.z;
  partials[base + 4u] = words.w;
}`
      });
    });
  }

  function getPixelRecord(variant: BalanceReduction): string {
    const assignment = {
      anchor: `let magnitude = bitcast<vec2<f32>>(bitcast<vec2<u32>>(pair) & vec2<u32>(0x7fffffffu));
    record = BalanceRecord(1u, vec4<f32>(pair, magnitude));`,
      moments: `if (sourceIndex != reference) {
      let anchor = read_anchors(fit);
      let predictorExponent = splitRadiometry(anchor.values.z).exponent;
      let responseExponent = splitRadiometry(anchor.values.w).exponent;
      let centered = vec2<f32>(
        rescaleRadiometry(pair.x, -predictorExponent) - rescaleRadiometry(anchor.values.x, -predictorExponent),
        rescaleRadiometry(pair.y, -responseExponent) - rescaleRadiometry(anchor.values.y, -responseExponent)
      );
      record = BalanceRecord(1u, vec4<f32>(centered, 0.0, 0.0));
    }`,
      residual: `if (sourceIndex != reference && fitStatus[fitStatusOffset + fit] == ${status.success}u) {
      let prediction = applyBalance(pair.x, readTransform(fit));
      record.count = 1u;
      if (prediction != UNREPRESENTABLE_RADIOMETRY) {
        let error = radiometryMultiplyAdd(splitRadiometry(-1.0), splitRadiometry(pair.y),
          splitRadiometry(bitcast<f32>(prediction)));
        record.values = vec4<f32>(abs(error.fraction), f32(error.exponent),
          select(1.0, 0.0, error.fraction == 0.0), 0.0);
      } else {
        record.values.w = 1.0;
      }
    }`
    };
    return `let cell = item;
  ${decodeFit}
  if (reference != INVALID_REFERENCE) {
    ${overlap}
    if (eligible[eligibleOffset + sourceCell] != 0u && eligible[eligibleOffset + referenceCell] != 0u) {
      let pair = vec2<f32>(packedValues[packedValuesOffset + bandOffset + sourceCell],
        packedValues[packedValuesOffset + bandOffset + referenceCell]);
      ${assignment[variant]}
    }
  }`;
  }
}

const BALANCE_RECORD_WGSL = `struct BalanceRecord { count: u32, values: vec4<f32> }`;

function readRecordWGSL(binding: 'previous' | 'anchors'): string {
  return `fn read_${binding}(recordIndex: u32) -> BalanceRecord {
  let base = ${binding}Offset + recordIndex * ${BALANCE_RECORD_WORD_COUNT}u;
  return BalanceRecord(${binding}[base], bitcast<vec4<f32>>(
    vec4<u32>(${binding}[base + 1u], ${binding}[base + 2u], ${binding}[base + 3u], ${binding}[base + 4u])));
}`;
}

const APPLY_BALANCE_WGSL = `fn readTransform(fit: u32) -> vec2<f32> {
  let base = coefficientsOffset + 2u * fit;
  return vec2<f32>(coefficients[base], coefficients[base + 1u]);
}
fn applyBalance(value: f32, transform: vec2<f32>) -> u32 {
  if (transform.x == 1.0 && (bitcast<u32>(transform.y) & 0x7fffffffu) == 0u) { return bitcast<u32>(value); }
  return encodeRadiometry(radiometryMultiplyAdd(
    splitRadiometry(transform.x), splitRadiometry(value), splitRadiometry(transform.y)));
}`;

// Scale each predictor/response by the power of two above its maximum absolute sample. The
// first valid overlap is the fixed anchor. Bitwise max retains the scale for subnormal inputs.
const ANCHOR_MERGE_WGSL = `fn mergeRecords(left: BalanceRecord, right: BalanceRecord) -> BalanceRecord {
  if (left.count == 0u) { return right; }
  if (right.count == 0u) { return left; }
  let magnitude = bitcast<vec2<f32>>(max(bitcast<vec2<u32>>(left.values.zw), bitcast<vec2<u32>>(right.values.zw)));
  return BalanceRecord(left.count + right.count, vec4<f32>(left.values.xy, magnitude));
}`;

// The anchor keeps means near zero when overlap values share a large baseline. Scaled input
// differences have magnitude at most two, so squares and all merged sums are in range.
const MOMENT_MERGE_WGSL = `fn mergeRecords(left: BalanceRecord, right: BalanceRecord) -> BalanceRecord {
  if (left.count == 0u) { return right; }
  if (right.count == 0u) { return left; }
  let count = left.count + right.count;
  let rightFraction = f32(right.count) / f32(count);
  let crossWeight = f32(left.count) * rightFraction;
  let difference = right.values.xy - left.values.xy;
  let means = left.values.xy + difference * rightFraction;
  let moments = left.values.zw + right.values.zw + (difference.x * difference) * crossWeight;
  return BalanceRecord(count, vec4<f32>(means, moments));
}`;

// Each residual has a significand and exponent even when the difference of two individually
// representable values exceeds f32. Merge normalized mean squares on the larger scale.
const RESIDUAL_MERGE_WGSL = `fn mergeRecords(left: BalanceRecord, right: BalanceRecord) -> BalanceRecord {
  if (left.count == 0u) { return right; }
  if (right.count == 0u) { return left; }
  let count = left.count + right.count;
  if (left.values.w != 0.0 || right.values.w != 0.0) {
    return BalanceRecord(count, vec4<f32>(0.0, 0.0, 0.0, 1.0));
  }
  let leftMagnitude = left.values.xy;
  let rightMagnitude = right.values.xy;
  if (leftMagnitude.x == 0.0 && rightMagnitude.x == 0.0) {
    return BalanceRecord(count, vec4<f32>(0.0));
  }
  let leftLarger = rightMagnitude.x == 0.0 ||
    (leftMagnitude.x != 0.0 && (leftMagnitude.y > rightMagnitude.y ||
      (leftMagnitude.y == rightMagnitude.y && leftMagnitude.x >= rightMagnitude.x)));
  let scale = select(rightMagnitude, leftMagnitude, leftLarger);
  let shifts = vec2<i32>(i32(leftMagnitude.y - scale.y), i32(rightMagnitude.y - scale.y));
  // A zero magnitude needs no scale. Skip magnitudes whose squares underflow at this scale.
  var ratios = vec2<f32>(0.0);
  if (leftMagnitude.x != 0.0 && shifts.x >= -63) { ratios.x = ldexp(leftMagnitude.x / scale.x, shifts.x); }
  if (rightMagnitude.x != 0.0 && shifts.y >= -63) { ratios.y = ldexp(rightMagnitude.x / scale.x, shifts.y); }
  let fractions = vec2<f32>(f32(left.count), f32(right.count)) / f32(count);
  let normalized = dot(fractions * ratios * ratios, vec2<f32>(left.values.z, right.values.z));
  return BalanceRecord(count, vec4<f32>(scale, normalized, 0.0));
}`;

// Balance arithmetic works on signed normalized fractions and separate exponents. No operation
// in the multiply-add can overflow. Encoding detects an out-of-range float32 before forming it.
const SCALED_RADIOMETRY_WGSL = `
const UNREPRESENTABLE_RADIOMETRY: u32 = 0x7fc00000u;
struct ScaledRadiometry { fraction: f32, exponent: i32 }
fn splitRadiometry(value: f32) -> ScaledRadiometry {
  let bits = bitcast<u32>(value);
  let sign = bits & 0x80000000u;
  let biasedExponent = (bits >> 23u) & 255u;
  let fractionBits = bits & 0x7fffffu;
  if (biasedExponent != 0u) {
    return ScaledRadiometry(bitcast<f32>(sign | 0x3f000000u | fractionBits), i32(biasedExponent) - 126);
  }
  if (fractionBits == 0u) { return ScaledRadiometry(0.0, 0); }
  let leading = countLeadingZeros(fractionBits) - 8u;
  let normalized = (fractionBits << leading) & 0x7fffffu;
  return ScaledRadiometry(bitcast<f32>(sign | 0x3f000000u | normalized), -125 - i32(leading));
}
fn normalizeRadiometry(fraction: f32, exponent: i32) -> ScaledRadiometry {
  let parts = splitRadiometry(fraction);
  if (parts.fraction == 0.0) { return parts; }
  return ScaledRadiometry(parts.fraction, exponent + parts.exponent);
}
fn encodeRadiometry(value: ScaledRadiometry) -> u32 {
  let bits = bitcast<u32>(value.fraction);
  let sign = bits & 0x80000000u;
  let fractionBits = bits & 0x7fffffu;
  if (value.fraction == 0.0 || value.exponent < -149) { return sign; }
  if (value.exponent > 128) { return UNREPRESENTABLE_RADIOMETRY; }
  if (value.exponent >= -125) {
    return sign | (u32(value.exponent + 126) << 23u) | fractionBits;
  }
  let shift = u32(-125 - value.exponent);
  let significand = 0x800000u | fractionBits;
  let retained = significand >> shift;
  let remainder = significand & ((1u << shift) - 1u);
  let halfway = 1u << (shift - 1u);
  let roundUp = remainder > halfway || (remainder == halfway && (retained & 1u) != 0u);
  return sign | (retained + select(0u, 1u, roundUp));
}
fn rescaleRadiometry(value: f32, exponent: i32) -> f32 {
  let parts = splitRadiometry(value);
  return bitcast<f32>(encodeRadiometry(ScaledRadiometry(parts.fraction, parts.exponent + exponent)));
}
// Signed fractions are normal and have biased exponent 126. The guarded shifts keep them normal.
fn alignRadiometryFraction(fraction: f32, shift: i32) -> f32 {
  return bitcast<f32>(bitcast<u32>(fraction) - (u32(-shift) << 23u));
}
fn radiometryMultiplyAdd(first: ScaledRadiometry, second: ScaledRadiometry, addend: ScaledRadiometry) -> ScaledRadiometry {
  if (first.fraction == 0.0 || second.fraction == 0.0) { return addend; }
  let productExponent = first.exponent + second.exponent;
  if (addend.fraction == 0.0) {
    return normalizeRadiometry(first.fraction * second.fraction, productExponent);
  }
  let commonExponent = max(productExponent, addend.exponent);
  let productShift = productExponent - commonExponent;
  let addendShift = addend.exponent - commonExponent;
  if (productShift < -125) { return addend; }
  if (addendShift < -125) {
    return normalizeRadiometry(first.fraction * second.fraction, productExponent);
  }
  let fraction = fma(alignRadiometryFraction(first.fraction, productShift), second.fraction,
    alignRadiometryFraction(addend.fraction, addendShift));
  return normalizeRadiometry(fraction, commonExponent);
}
`;
