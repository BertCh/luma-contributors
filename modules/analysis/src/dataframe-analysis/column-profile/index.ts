// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUColumnProfile} from './gpu-column-profile';
export type {
  GPUColumnProfileColumn,
  GPUColumnProfileOutput,
  GPUColumnProfileProps
} from './gpu-column-profile';
export {
  getGPUColumnProfileParameterLength,
  getGPUColumnProfileParameterValues,
  getGPUColumnProfileMaximumCategoryTotal,
  GPU_COLUMN_PROFILE_MAXIMUM_COLUMN_COUNT,
  GPU_COLUMN_PROFILE_MAXIMUM_TOP_CATEGORY_COUNT,
  GPU_COLUMN_PROFILE_NULL_CATEGORY,
  GPU_COLUMN_PROFILE_PARAMETERS_PER_COLUMN,
  GPU_COLUMN_PROFILE_STATISTIC,
  GPU_COLUMN_PROFILE_STATISTIC_COUNT
} from './column-profile-parameters';
export type {GPUColumnProfileDomain} from './column-profile-parameters';

export {
  diagnoseFloat32Narrowing,
  mergeNumericNarrowingReports
} from './numeric-narrowing-diagnostics';
export type {
  NumericNarrowingReport,
  WideNumericFormat
} from './numeric-narrowing-diagnostics';

export {aggregateInteger64OnGpu} from './wide-numeric-gpu-aggregate';

export {
  aggregateDecimal128Column,
  aggregateDecimal128OnGpu,
  makeDecimal128SelectionExpression,
  makeDecimal128WordVectors
} from './wide-numeric-gpu-decimal-aggregate';

export {
  DECIMAL128_MAXIMUM,
  DECIMAL128_MINIMUM,
  combineDecimal128SumAccumulators,
  compareDecimal128Reference,
  formatDecimal128,
  joinWordsToDecimal128,
  normalizeDecimal128Comparison,
  splitDecimal128ToWords,
  summarizeDecimal128Reference
} from './wide-numeric-gpu-decimal-reference';
export type {
  Decimal128CompareOperator,
  Decimal128Summary,
  Decimal128Words,
  NormalizedDecimal128Comparison
} from './wide-numeric-gpu-decimal-reference';

export {
  aggregateInteger64Range,
  isInteger64InRange,
  makeInteger64RangeSelectionExpression,
  resolveInteger64Range
} from './wide-numeric-gpu-int64-filter';
export type {
  Integer64Bound,
  Integer64Range
} from './wide-numeric-gpu-int64-filter';

export {scanWideNumericColumnOnGpu} from './wide-numeric-gpu-narrowing';

export {
  WORD_RADIX,
  addWords,
  classifyWordsNarrowing,
  combineWordSumAccumulators,
  convertWordsToFloat32,
  countLeadingZeroWords,
  decodeNarrowingError,
  divideSignedWordsBySmall,
  divideWordsBySmall,
  isSignedLess,
  isUnsignedLess,
  joinWordsToBigInt,
  multiplyWords128,
  multiplyWords32,
  multiplyWordsLow,
  negateWords,
  roundBigIntToFloat32,
  shiftWordsLeft,
  shiftWordsRight,
  splitBigIntToWords,
  splitDoubleToWords,
  subtractWords,
  sumWordsWithCarry,
  summarizeInteger64Reference,
  summarizeNarrowingReference
} from './wide-numeric-gpu-reference';
export type {
  WideInteger64Summary,
  WideNumericGpuFormat,
  WordNarrowingClassification,
  WordPair
} from './wide-numeric-gpu-reference';

export {runWideNumericKernel} from './wide-numeric-gpu-runner';
export type {WideNumericKernelProps} from './wide-numeric-gpu-runner';

export {WIDE_NUMERIC_WGSL_HELPERS} from './wide-numeric-gpu-wgsl';

export {
  GPUWideNumericScan,
  WIDE_NUMERIC_MAXIMUM_ROW_COUNT
} from './gpu-wide-numeric-scan';
export type {GPUWideNumericScanProps} from './gpu-wide-numeric-scan';
