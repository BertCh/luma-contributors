// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {drawReferenceHistogram as drawHistogram} from '../../_shared/run-helpers/permutation-chart';

export type {ChartRectangle, ReferenceSummary} from '../../_shared/run-helpers/permutation-chart';

/** The event charts use the bars and guide glyphs without the spatial-statistics labels. */
export function drawReferenceHistogram(options: Parameters<typeof drawHistogram>[0]) {
  const {glyphs, summary} = drawHistogram(options);
  return {glyphs, summary};
}
