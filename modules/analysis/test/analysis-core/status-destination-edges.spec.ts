// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getGPUCalendarBucketsParameterValues} from '../../src/dataframe-analysis/calendar-buckets/index';
import {GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH} from '../../src/gpu-spatial-analysis/emerging-hot-spots/index';
import {addSpaceTimeHotSpotsRecipe} from '../../src/gpu-spatial-analysis/recipes/space-time-hot-spots-recipe';
import {RecipeTestFixture} from '../gpu-spatial-analysis/recipes/recipe-harness';
import {requireTestDevice} from '../utils/require-test-device';
import {
  countStatusEdgeEventsOnCPU,
  createStatusMetadata,
  STATUS_EDGE_EVENTS
} from './status-destination-oracle';

it('publishes the hot-spots status to the caller view while leaving metadata unread', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'status-destination-headless');
  try {
    const timestamps = Uint32Array.from(
      STATUS_EDGE_EVENTS.flatMap(({monthOffset}) => {
        const milliseconds = Date.UTC(2024, monthOffset, 1);
        return [milliseconds % 2 ** 32, Math.floor(milliseconds / 2 ** 32)];
      })
    );
    const positions = Float32Array.from(
      STATUS_EDGE_EVENTS.flatMap<number>(({position}) => position)
    );
    const eventCount = STATUS_EDGE_EVENTS.length;
    const cube = fixture.output('cube', 'uint32', 2);
    const skipped = fixture.output('skipped', 'uint32', 1);
    const metadata = createStatusMetadata(cube.view);
    const status = Object.defineProperties(
      {skippedEventCount: skipped.view},
      Object.getOwnPropertyDescriptors(metadata.status)
    );
    const recipe = addSpaceTimeHotSpotsRecipe(fixture.graph, {
      timestamps: fixture.input('timestamps', timestamps, 'uint32x2', eventCount),
      calendarParameters: fixture.input(
        'calendar',
        getGPUCalendarBucketsParameterValues(0),
        'sint32',
        2
      ),
      cells: {
        kind: 'lattice',
        positions: fixture.input('positions', positions, 'float32x2', eventCount),
        width: 1,
        height: 1,
        bounds: [0, 0, 1, 1]
      },
      occupiedCellsOnly: false,
      slices: {step: 'month', origin: {year: 2024}, count: 2},
      settings: {radius: 0, temporalWindow: 0},
      parameters: fixture.parameterBuffer(
        'settings',
        'float32',
        GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH
      ),
      output: {cube: cube.view, status}
    });
    expect(recipe.status.stages[0].stage).toBe('slice-range');
    expect(recipe.status.stages[0].status.invalidCount).toBe(skipped.view);
    const expected = countStatusEdgeEventsOnCPU();
    for (const poison of [37, 0xdeadbeef]) {
      skipped.buffer.write(Uint32Array.of(poison));
      fixture.run();
      expect(await fixture.readUint32(cube, 2)).toEqual(expected.monthCounts);
      expect(await fixture.readUint32(skipped, 1)).toEqual([expected.skippedEventCount]);
    }
    expect(metadata.getReadCount()).toBe(0);
  } finally {
    fixture.destroy();
  }
});
