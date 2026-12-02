// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  KEPLER_CATEGORICAL_PALETTE,
  KEPLER_DARK_MAP_BACKGROUND,
  KEPLER_DEFAULT_CLASS_COUNT,
  KEPLER_DIVERGING_RAMP,
  KEPLER_LIGHT_MAP_BACKGROUND,
  KEPLER_MAXIMUM_CATEGORY_COUNT,
  KEPLER_MINIMUM_ENCODING_SHARE,
  KEPLER_MINIMUM_LEGEND_COLOR_DIFFERENCE_2000,
  KEPLER_MINIMUM_LEGEND_COLOR_DISTANCE,
  KEPLER_MINIMUM_LOWEST_CLASS_CONTRAST_RATIO,
  KEPLER_MINIMUM_MAP_CONTRAST_RATIO,
  KEPLER_MINIMUM_RAMP_COLOR_DIFFERENCE_2000,
  KEPLER_MINIMUM_RAMP_COLOR_DISTANCE,
  KEPLER_MISSING_VALUE_COLOR,
  KEPLER_OTHER_CATEGORY_COLOR,
  KEPLER_RECOMMENDED_OUTLINE_COLOR,
  KEPLER_SEQUENTIAL_RAMP,
  encodeKeplerResultPresentation,
  getKeplerBindingResultPresentations,
  getKeplerColorContrastRatio,
  getKeplerColorDifference2000,
  getKeplerColorDistance,
  getKeplerResultEncodingStyle,
  getKeplerResultRampColors,
  getKeplerResultToneColor,
  planKeplerResultPresentation,
  simulateKeplerColorVision,
  toKeplerWorkbenchDisplayStyle
} from './result-presentation';
export type {
  KeplerBindingResultPresentation,
  KeplerColorVision,
  KeplerResultClassRange,
  KeplerResultColor,
  KeplerResultEncoding,
  KeplerResultLegendEntry,
  KeplerResultLegendRow,
  KeplerResultMembership,
  KeplerResultPresentation,
  KeplerWorkbenchDisplayStyle
} from './result-presentation';
export {
  KEPLER_RESULT_FACT_SOURCES,
  describeKeplerCatalogResult,
  formatKeplerResultReport
} from './result-report';
export type {
  KeplerReportProfile,
  KeplerResultCaution,
  KeplerResultNextStep,
  KeplerResultOutputSummary,
  KeplerResultReport,
  KeplerResultReportContext
} from './result-report';
export {
  applyKeplerResultInference,
  getKeplerResultInferenceSettings,
  hasKeplerResultInference
} from './result-inference';
export type {
  KeplerResultInferenceScope,
  KeplerResultInferenceSettings,
  KeplerResultInferenceUpdate
} from './result-inference';
