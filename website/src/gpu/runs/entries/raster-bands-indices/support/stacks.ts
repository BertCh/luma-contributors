// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The first twelve Sentinel-2 observations span 2017-09-02 through 2022-08-07.
// The July and September 2021 observations bracket the Dixie Fire (slices 7 and 8).

import {sampleFocusedNdviSeries, sampleNdviSeries, type SceneProgress} from '../../../../data/ndvi';
import type {Random} from '../../../inputs';

export async function createStackInput(
  random: Random,
  aspect: number,
  rows: number,
  reportInputProgress?: SceneProgress
) {
  return createObservedStack(random, aspect, rows, sampleNdviSeries, reportInputProgress);
}

export function createFocusedStackInput(
  random: Random,
  aspect: number,
  rows: number,
  reportInputProgress?: SceneProgress
) {
  return createObservedStack(random, aspect, rows, sampleFocusedNdviSeries, reportInputProgress);
}

async function createObservedStack(
  random: Random,
  aspect: number,
  rows: number,
  sample: typeof sampleFocusedNdviSeries,
  reportInputProgress?: SceneProgress
) {
  const columns = Math.max(8, Math.round(rows * aspect));
  const cellCount = columns * rows;
  const dates = Array.from({length: 12}, (_, index) => index);
  const observations = await sample(columns, rows, dates, reportInputProgress);
  const clouds = Float32Array.from(observations, () => random());
  return {columns, rows, cellCount, sliceCount: dates.length, observations, clouds};
}
