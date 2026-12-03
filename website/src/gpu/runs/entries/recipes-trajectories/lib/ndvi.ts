// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {sampleNdviSeries, type SceneProgress} from '../../../../data/ndvi';

const WIDTH = 96;
const HEIGHT = 60;
export const VEGETATION_DATE_INDICES = [7, 9, 12, 15];

/** Four observed scenes aligned to a normalized x-right/y-up world position. */
export async function prepareVegetationIndex(reportInputProgress?: SceneProgress) {
  const scenes = await sampleNdviSeries(
    WIDTH,
    HEIGHT,
    VEGETATION_DATE_INDICES,
    reportInputProgress
  );
  return (x: number, y: number, slice: number) => {
    const column = Math.max(0, Math.min(WIDTH - 1, Math.floor(x * WIDTH)));
    const row = Math.max(0, Math.min(HEIGHT - 1, Math.floor((1 - y) * HEIGHT)));
    return scenes[(row * WIDTH + column) * VEGETATION_DATE_INDICES.length + slice];
  };
}
