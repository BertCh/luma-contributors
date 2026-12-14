// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPURepresentationErrorReportStatus,
  GPURepresentationErrorReportTable
} from './gpu-representation-error-report';
import {
  REPRESENTATION_ERROR_EXACT_WGSL,
  REPRESENTATION_ERROR_EXACT_WORD_COUNT
} from './representation-error-exact-wgsl';
import {REPRESENTATION_ERROR_WORKGROUP_SIZE} from './representation-error-parameters';

/** A maximum and scaled square sum, six counters, and an exact signed sum. */
export const REPRESENTATION_ERROR_PARTIAL_WORD_COUNT = 8 + REPRESENTATION_ERROR_EXACT_WORD_COUNT;

export type RepresentationErrorBandViews = Pick<
  GPURasterBufferBand,
  'format' | 'validity' | 'scale' | 'offset' | 'noDataValue'
> & {
  values: GPURasterBufferBand['storage']['values'];
};

const PARTIAL_WGSL = /* wgsl */ `
${REPRESENTATION_ERROR_EXACT_WGSL}
const PARTIAL_WORD_COUNT: u32 = ${REPRESENTATION_ERROR_PARTIAL_WORD_COUNT}u;

struct ErrorPartial {
  maximumError: f32,
  scaledSquareSum: f32,
  pairedCount: u32,
  aboveToleranceCount: u32,
  bothNoDataCount: u32,
  referenceOnlyCount: u32,
  reconstructedOnlyCount: u32,
  numericFailureCount: u32,
  signedErrorSum: ExactErrorWords,
}

fn getRelativeErrorScale(scale: f32, maximumError: f32) -> f32 {
  if (scale == maximumError) { return 1.0; }
  // Keep the division's denominator within the WGSL accuracy range [2^-126, 2^126].
  // Subtracting two from the stored exponent divides a large normal float by four.
  let maximumBits = bitcast<u32>(maximumError);
  if (maximumBits > 0x7e800000u) {
    return (scale * 0.25) / bitcast<f32>(maximumBits - 0x01000000u);
  }
  return scale / maximumError;
}

fn mergeErrorPartials(first: ErrorPartial, second: ErrorPartial) -> ErrorPartial {
  let maximumError = max(first.maximumError, second.maximumError);
  var scaledSquareSum = 0.0;
  if (maximumError > 0.0) {
    let firstRatio = getRelativeErrorScale(first.maximumError, maximumError);
    let secondRatio = getRelativeErrorScale(second.maximumError, maximumError);
    scaledSquareSum = first.scaledSquareSum * firstRatio * firstRatio +
      second.scaledSquareSum * secondRatio * secondRatio;
  }
  return ErrorPartial(
    maximumError, scaledSquareSum,
    first.pairedCount + second.pairedCount,
    first.aboveToleranceCount + second.aboveToleranceCount,
    first.bothNoDataCount + second.bothNoDataCount,
    first.referenceOnlyCount + second.referenceOnlyCount,
    first.reconstructedOnlyCount + second.reconstructedOnlyCount,
    first.numericFailureCount + second.numericFailureCount,
    addExactWords(first.signedErrorSum, second.signedErrorSum)
  );
}
`;

// One lane owns each slot. Each stride merges the lower slot with its higher partner; no atomics.
const WORKGROUP_TREE_WGSL = /* wgsl */ `
var<workgroup> workgroupPartials: array<ErrorPartial, ${REPRESENTATION_ERROR_WORKGROUP_SIZE}>;

fn reduceErrorWorkgroup(lane: u32, partial: ErrorPartial) -> ErrorPartial {
  workgroupPartials[lane] = partial;
  workgroupBarrier();
  for (var stride = ${REPRESENTATION_ERROR_WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      workgroupPartials[lane] = mergeErrorPartials(
        workgroupPartials[lane], workgroupPartials[lane + stride]
      );
    }
    workgroupBarrier();
  }
  return workgroupPartials[0u];
}

fn storePartial(row: u32, partial: ErrorPartial) {
  let word = partialOutputOffset + row * PARTIAL_WORD_COUNT;
  partialOutput[word] = bitcast<u32>(partial.maximumError);
  partialOutput[word + 1u] = bitcast<u32>(partial.scaledSquareSum);
  partialOutput[word + 2u] = partial.pairedCount;
  partialOutput[word + 3u] = partial.aboveToleranceCount;
  partialOutput[word + 4u] = partial.bothNoDataCount;
  partialOutput[word + 5u] = partial.referenceOnlyCount;
  partialOutput[word + 6u] = partial.reconstructedOnlyCount;
  partialOutput[word + 7u] = partial.numericFailureCount;
  for (var component = 0u; component < EXACT_WORD_COUNT; component++) {
    partialOutput[word + 8u + component] = partial.signedErrorSum[component];
  }
}
`;

const LOAD_PARTIAL_WGSL = /* wgsl */ `
fn loadPartial(row: u32) -> ErrorPartial {
  let word = partialInputOffset + row * PARTIAL_WORD_COUNT;
  var signedErrorSum: ExactErrorWords;
  for (var component = 0u; component < EXACT_WORD_COUNT; component++) {
    signedErrorSum[component] = partialInput[word + 8u + component];
  }
  return ErrorPartial(
    bitcast<f32>(partialInput[word]), bitcast<f32>(partialInput[word + 1u]),
    partialInput[word + 2u], partialInput[word + 3u], partialInput[word + 4u],
    partialInput[word + 5u], partialInput[word + 6u], partialInput[word + 7u], signedErrorSum
  );
}
`;

const PARAMETERS_WGSL = /* wgsl */ `
fn isPositiveNormalFloat(bits: u32) -> bool {
  return bits >= FLOAT32_MINIMUM_NORMAL_BITS && bits < FLOAT32_INFINITY_BITS;
}

fn isValidTolerance(bits: u32) -> bool {
  return (bits & FLOAT32_MAGNITUDE) == 0u || isPositiveNormalFloat(bits);
}
`;

const PSNR_WGSL = /* wgsl */ `
fn log2NormalRatio(numeratorWord: u32, denominatorWord: u32) -> f32 {
  let exponentDifference = i32(numeratorWord >> 23u) - i32(denominatorWord >> 23u);
  let numeratorFraction = numeratorWord & FLOAT32_FRACTION;
  let denominator = bitcast<f32>((denominatorWord & FLOAT32_FRACTION) | 0x3f800000u);
  if (abs(exponentDifference) <= 1) {
    let scaledNumerator = bitcast<f32>(numeratorFraction | (u32(127 + exponentDifference) << 23u));
    let relativeDifference = (scaledNumerator - denominator) / denominator;
    if (abs(relativeDifference) <= 0.0009765625) {
      // Two terms of log2(1 + x) keep the signed difference through float32 rounding.
      return relativeDifference * (1.0 - 0.5 * relativeDifference) * 1.4426950408889634;
    }
    return log2(scaledNumerator / denominator);
  }
  let numerator = bitcast<f32>(numeratorFraction | 0x3f800000u);
  return f32(exponentDifference) + log2(numerator / denominator);
}
`;

function getFloat32Word(value: number): number {
  return new Uint32Array(Float32Array.of(value).buffer)[0];
}

function getBandSampleWGSL(
  name: 'reference' | 'reconstructed',
  band: RepresentationErrorBandViews
) {
  const sampleFunction = name === 'reference' ? 'getReferenceSample' : 'getReconstructedSample';
  const scaleWord = getFloat32Word(band.scale ?? 1);
  const offsetWord = getFloat32Word(band.offset ?? 0);
  const noData = band.noDataValue;
  const floatBand = band.format === 'float32';
  const noDataWord = floatBand ? getFloat32Word(noData ?? NaN) : (noData ?? 0) >>> 0;
  const hasNoData = noData !== undefined && Number.isFinite(noData);
  const compareZero = floatBand && (noDataWord & 0x7fffffff) === 0;
  const hasCalibration = scaleWord !== 0x3f800000 || (offsetWord & 0x7fffffff) !== 0;
  return /* wgsl */ `
fn ${sampleFunction}(cell: u32) -> ReportSample {
  ${band.validity ? `if (${name}Validity[${name}ValidityOffset + cell] == 0u) { return ReportSample(); }` : ''}
  let rawWord = ${name}Values[${name}ValuesOffset + cell];
  if (${floatBand} && (rawWord & FLOAT32_MAGNITUDE) >= FLOAT32_INFINITY_BITS) {
    return ReportSample();
  }
  let isNoData = select(rawWord == ${noDataWord}u, (rawWord & FLOAT32_MAGNITUDE) == 0u,
    ${compareZero});
  if (${hasNoData} && isNoData) { return ReportSample(); }
  var sample: BinarySample;
  if (${floatBand}) {
    sample = decodeFloatSample(rawWord);
  } else {
    sample = decodeIntegerSample(rawWord, ${Number(band.format === 'sint32')}u);
  }
  let calibrated = calibrateExactSample(sample, ${scaleWord}u, ${offsetWord}u);
  if (${hasCalibration} && !calibratedSampleFits(calibrated)) { return ReportSample(); }
  return ReportSample(true, calibrated);
}
`;
}

export function createRepresentationErrorTileNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  shape: {
    width: number;
    height: number;
    tileSize: number;
    tileColumnCount: number;
    tileCount: number;
  },
  reference: RepresentationErrorBandViews,
  reconstructed: RepresentationErrorBandViews,
  parameters: GraphDataView<'float32'>,
  partialOutput: GraphDataView<'uint32'>
) {
  const bindings: WGSLKernelBinding[] = [
    {name: 'referenceValues', view: reference.values, type: 'u32', access: 'read'},
    {name: 'reconstructedValues', view: reconstructed.values, type: 'u32', access: 'read'},
    {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
    {name: 'partialOutput', view: partialOutput, type: 'u32', access: 'read_write'}
  ];
  if (reference.validity) {
    bindings.push({
      name: 'referenceValidity',
      view: reference.validity,
      type: 'u32',
      access: 'read'
    });
  }
  if (reconstructed.validity) {
    bindings.push({
      name: 'reconstructedValidity',
      view: reconstructed.validity,
      type: 'u32',
      access: 'read'
    });
  }

  return createWGSLKernelNode(graph, {
    id: `${id}-tile-partials`,
    operation: id,
    variant: 'tile-partials',
    bindings,
    invocationCount: shape.tileCount * REPRESENTATION_ERROR_WORKGROUP_SIZE,
    workgroupSize: REPRESENTATION_ERROR_WORKGROUP_SIZE,
    guardIndex: false,
    constants: {
      WIDTH: shape.width,
      HEIGHT: shape.height,
      TILE_SIZE: shape.tileSize,
      TILE_COLUMN_COUNT: shape.tileColumnCount
    },
    declarations: /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override TILE_SIZE: u32;
override TILE_COLUMN_COUNT: u32;
${PARTIAL_WGSL}
${WORKGROUP_TREE_WGSL}
${PARAMETERS_WGSL}

struct ReportSample {
  valid: bool,
  value: ExactErrorWords,
}
${getBandSampleWGSL('reference', reference)}
${getBandSampleWGSL('reconstructed', reconstructed)}

fn compareCell(cell: u32, toleranceWord: u32, toleranceIsValid: bool) -> ErrorPartial {
  var result = ErrorPartial();
  let reference = getReferenceSample(cell);
  let reconstructed = getReconstructedSample(cell);
  if (!reference.valid || !reconstructed.valid) {
    result.bothNoDataCount = u32(!reference.valid && !reconstructed.valid);
    result.referenceOnlyCount = u32(reference.valid);
    result.reconstructedOnlyCount = u32(reconstructed.valid);
    return result;
  }

  result.pairedCount = 1u;
  let signedError = addExactWords(reconstructed.value, negateExactWords(reference.value));
  var exactMagnitude = signedError;
  if (exactIsNegative(signedError)) { exactMagnitude = negateExactWords(signedError); }
  let highestBit = findHighestExactBit(exactMagnitude);
  if (highestBit < 0) { return result; }
  if (highestBit < i32(EXACT_MINIMUM_NORMAL_BIT)) {
    result.numericFailureCount = 1u;
    result.aboveToleranceCount = u32(toleranceIsValid && toleranceWord == 0u);
    return result;
  }

  let magnitudeWord = roundExactMagnitude(exactMagnitude, highestBit, false);
  if (magnitudeWord >= FLOAT32_INFINITY_BITS) {
    result.numericFailureCount = 1u;
    result.aboveToleranceCount = u32(toleranceIsValid);
    return result;
  }
  if (toleranceIsValid) {
    // Monotonic rounding preserves order away from equality. Compare exact operands only at
    // the rounded threshold, where a strict decision can otherwise lose a low bit.
    result.aboveToleranceCount = u32(magnitudeWord > toleranceWord);
    if (magnitudeWord == toleranceWord) {
      result.aboveToleranceCount = u32(exactMagnitudeIsAbove(
        exactMagnitude, placeExactSample(decodeFloatSample(toleranceWord))
      ));
    }
  }
  result.maximumError = bitcast<f32>(magnitudeWord);
  result.scaledSquareSum = 1.0;
  result.signedErrorSum = signedError;
  return result;
}
`,
    body: /* wgsl */ `
  // A uniform guard covers any padding in the bounded multidimensional dispatch.
  if (workgroupIndex >= INVOCATION_COUNT / ${REPRESENTATION_ERROR_WORKGROUP_SIZE}u) { return; }
  let firstColumn = (workgroupIndex % TILE_COLUMN_COUNT) * TILE_SIZE;
  let firstRow = (workgroupIndex / TILE_COLUMN_COUNT) * TILE_SIZE;
  let toleranceBits = parameters[parametersOffset];
  let toleranceWord = toleranceBits & FLOAT32_MAGNITUDE;
  let toleranceIsValid = isValidTolerance(toleranceBits);
  var partial = ErrorPartial();
  // TILE_SIZE <= 64 at construction, so each lane processes at most 64 cells.
  for (var cellInTile = localInvocationIndex; cellInTile < TILE_SIZE * TILE_SIZE;
       cellInTile += ${REPRESENTATION_ERROR_WORKGROUP_SIZE}u) {
    let columnInTile = cellInTile % TILE_SIZE;
    let rowInTile = cellInTile / TILE_SIZE;
    if (columnInTile < WIDTH - firstColumn && rowInTile < HEIGHT - firstRow) {
      let cell = (firstRow + rowInTile) * WIDTH + firstColumn + columnInTile;
      partial = mergeErrorPartials(partial, compareCell(cell, toleranceWord, toleranceIsValid));
    }
  }
  let reduced = reduceErrorWorkgroup(localInvocationIndex, partial);
  if (localInvocationIndex == 0u) { storePartial(workgroupIndex, reduced); }`
  });
}

export function createRepresentationErrorMergeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  level: number,
  inputCount: number,
  partialInput: GraphDataView<'uint32'>,
  partialOutput: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-merge-${level}`,
    operation: id,
    variant: 'merge-partials',
    bindings: [
      {name: 'partialInput', view: partialInput, type: 'u32', access: 'read'},
      {name: 'partialOutput', view: partialOutput, type: 'u32', access: 'read_write'}
    ],
    invocationCount:
      Math.ceil(inputCount / REPRESENTATION_ERROR_WORKGROUP_SIZE) *
      REPRESENTATION_ERROR_WORKGROUP_SIZE,
    workgroupSize: REPRESENTATION_ERROR_WORKGROUP_SIZE,
    guardIndex: false,
    constants: {INPUT_COUNT: inputCount},
    declarations: /* wgsl */ `
override INPUT_COUNT: u32;
${PARTIAL_WGSL}
${WORKGROUP_TREE_WGSL}
${LOAD_PARTIAL_WGSL}`,
    body: /* wgsl */ `
  if (workgroupIndex >= INVOCATION_COUNT / ${REPRESENTATION_ERROR_WORKGROUP_SIZE}u) { return; }
  var partial = ErrorPartial();
  if (index < INPUT_COUNT) { partial = loadPartial(index); }
  let reduced = reduceErrorWorkgroup(localInvocationIndex, partial);
  if (localInvocationIndex == 0u) { storePartial(workgroupIndex, reduced); }`
  });
}

export function createRepresentationErrorPublishNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  rowCount: number,
  partialInput: GraphDataView<'uint32'>,
  parameters: GraphDataView<'float32'>,
  table: GPURepresentationErrorReportTable,
  status?: GPURepresentationErrorReportStatus
) {
  const bindings: WGSLKernelBinding[] = [
    {name: 'partialInput', view: partialInput, type: 'u32', access: 'read'},
    {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
    {name: 'metrics', view: table.metrics, type: 'u32', access: 'read_write'},
    {name: 'counts', view: table.counts, type: 'u32', access: 'read_write'},
    {name: 'diagnostics', view: table.diagnostics, type: 'u32', access: 'read_write'}
  ];
  if (status) {
    bindings.push(
      {name: 'validity', view: status.validity, type: 'u32', access: 'read_write'},
      {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'},
      {name: 'invalidCount', view: status.invalidCount, type: 'u32', access: 'read_write'}
    );
  }
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-${status ? 'global' : 'tiles'}`,
    operation: id,
    variant: status ? 'publish-global' : 'publish-tiles',
    bindings,
    invocationCount: rowCount,
    workgroupSize: REPRESENTATION_ERROR_WORKGROUP_SIZE,
    declarations: /* wgsl */ `
${PARTIAL_WGSL}
${LOAD_PARTIAL_WGSL}
${PARAMETERS_WGSL}
${PSNR_WGSL}`,
    body: /* wgsl */ `
  let partial = loadPartial(index);
  let dataRangeWord = parameters[parametersOffset + 1u];
  let parametersValid = isValidTolerance(parameters[parametersOffset]) &&
    isPositiveNormalFloat(dataRangeWord);
  let reportComplete = parametersValid && partial.numericFailureCount == 0u;
  let reportValid = reportComplete && partial.pairedCount > 0u;
  let psnrInfinite = reportValid && partial.maximumError == 0.0;
  // Write the IEEE words directly so WGSL never evaluates nonfinite constants or expressions.
  var maximumError = 0x7fc00000u;
  var rootMeanSquareError = 0x7fc00000u;
  var peakSignalToNoiseRatio = 0x7fc00000u;
  var meanBias = 0x7fc00000u;
  if (psnrInfinite) {
    maximumError = 0u;
    rootMeanSquareError = 0u;
    peakSignalToNoiseRatio = 0x7f800000u;
    meanBias = 0u;
  } else if (reportValid) {
    let pairedCount = f32(partial.pairedCount);
    let meanScaledSquare = min(partial.scaledSquareSum / pairedCount, 1.0);
    let scale = partial.maximumError;
    let scaleWord = bitcast<u32>(scale);
    // Combine the exponents separately to keep the ratio finite and precise near unity.
    let decibels = (20.0 * log2NormalRatio(dataRangeWord, scaleWord) -
      10.0 * log2(meanScaledSquare)) * 0.3010299956639812;
    maximumError = scaleWord;
    rootMeanSquareError = encodeScaledRootMeanSquare(scale, meanScaledSquare);
    peakSignalToNoiseRatio = bitcast<u32>(decibels);
    meanBias = encodeExactMean(partial.signedErrorSum, partial.pairedCount);
  }
  let metricsWord = metricsOffset + index * 4u;
  metrics[metricsWord] = maximumError;
  metrics[metricsWord + 1u] = rootMeanSquareError;
  metrics[metricsWord + 2u] = peakSignalToNoiseRatio;
  metrics[metricsWord + 3u] = meanBias;
  let countsWord = countsOffset + index * 4u;
  counts[countsWord] = partial.pairedCount;
  counts[countsWord + 1u] = partial.bothNoDataCount;
  counts[countsWord + 2u] = partial.referenceOnlyCount;
  counts[countsWord + 3u] = partial.reconstructedOnlyCount;
  let diagnosticsWord = diagnosticsOffset + index * 4u;
  diagnostics[diagnosticsWord] = partial.aboveToleranceCount;
  diagnostics[diagnosticsWord + 1u] = u32(psnrInfinite);
  diagnostics[diagnosticsWord + 2u] = u32(reportValid);
  diagnostics[diagnosticsWord + 3u] = partial.numericFailureCount;
  ${
    status
      ? `validity[validityOffset] = u32(reportValid);
  complete[completeOffset] = u32(reportComplete);
  invalidCount[invalidCountOffset] = partial.bothNoDataCount + partial.referenceOnlyCount +
    partial.reconstructedOnlyCount + partial.numericFailureCount;`
      : ''
  }`
  });
}
