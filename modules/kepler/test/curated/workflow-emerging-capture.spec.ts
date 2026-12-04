// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUHistogram} from '@luma.gl/graph/gpu-core';
import {
  getGPUCalendarBucketsParameterValues,
  getGPUColorScaleParameterValues,
  GPUCalendarBuckets,
  GPUColorScale,
  GPUPeriodIndex,
  packGPUColor
} from '@luma-contributors/analysis/dataframe-analysis';
import {
  getGPUEmergingHotSpotsParameterValues,
  GPUEmergingHotSpots
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {expect, it, vi} from 'vitest';
import {
  createEmergingCaptureObservations,
  EMERGING_CAPTURE_PALETTE,
  EMERGING_CAPTURE_PARAMETERS
} from '../../../../website/src/gpu/runs/workflow-intermediate-emerging-hot-spots';
import {captureWorkflowIntermediateRun} from '../../../../website/src/gpu/runs/workflow-intermediates';
import {RecipeTestFixture} from '../../../analysis/test/gpu-spatial-analysis/recipes/recipe-harness';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {
  computeEmergingCaptureReference,
  expectEmergingCaptureReference
} from './workflow-emerging-capture-reference';
import {expectEmergingCaptureProvenance} from './workflow-emerging-capture-provenance';

it('captures every emerging chain stage with the exact words of its direct GPU operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const submit = vi.spyOn(device, 'submit');
  let run: Awaited<ReturnType<typeof captureWorkflowIntermediateRun>>;
  try {
    run = await captureWorkflowIntermediateRun(device, 'emerging-hot-spots');
    expect(
      submit.mock.calls.filter(([commands]) => commands?.id === 'workflow-intermediate-capture')
    ).toHaveLength(1);
  } finally {
    submit.mockRestore();
  }
  expectEmergingCaptureProvenance(run);
  expectEmergingCaptureReference(run);

  const observations = createEmergingCaptureObservations();
  const reference = computeEmergingCaptureReference(observations);
  const eventCount = observations.timestamps.length / 2;
  const cellCount = reference.category.length;
  const bins = reference.cube.length;
  const direct = new RecipeTestFixture(device, 'direct-emerging-stage-executions');
  try {
    // Each direct contributor receives independent CPU inputs for its stage, so a bad handoff
    // anywhere in the chain cannot contaminate the comparison for downstream stages.
    const year = direct.output('year', 'sint32', eventCount);
    const month = direct.output('month', 'uint32', eventCount);
    const calendarParameters = getGPUCalendarBucketsParameterValues(0);
    direct.graph.add(
      new GPUCalendarBuckets({
        timestamps: direct.input('timestamps', observations.timestamps, 'uint32x2', eventCount),
        parameters: direct.input(
          'calendar-parameters',
          calendarParameters,
          'sint32',
          calendarParameters.length
        ),
        output: {year: year.view, month: month.view}
      })
    );
    const periods = direct.output('periods', 'uint32', eventCount);
    direct.graph.add(
      new GPUPeriodIndex({
        temporalContext: {
          unit: 'millisecond',
          epoch: 'unix',
          encoding: 'int64-words',
          axis: {kind: 'irregular'}
        },
        columns: {
          year: direct.input('oracle-year', reference.year, 'sint32', eventCount),
          month: direct.input('oracle-month', reference.month, 'uint32', eventCount)
        },
        periods: {
          kind: 'calendar',
          step: {calendarUnit: 'month'},
          origin: {year: 2023, month: 1},
          count: 6
        },
        output: {periods: periods.view}
      })
    );
    // The recipe's dense count kernel is private. Use the public histogram on the independent
    // flattened keys. The inclusive domain gives each integer key its own bin and rejects NO_KEY.
    const cube = direct.output('cube', 'uint32', bins);
    direct.graph.add(
      new GPUHistogram({
        input: direct.input('oracle-bin-keys', reference.binKeys, 'uint32', eventCount),
        domain: [0, bins - 1],
        output: cube.view
      })
    );
    const category = direct.output('category', 'uint32', cellCount);
    const giZScores = direct.output('gi-z', 'float32', bins);
    const trendZ = direct.output('trend-z', 'float32', cellCount);
    const trendP = direct.output('trend-p', 'float32', cellCount);
    const trendS = direct.output('trend-s', 'sint32', cellCount);
    const hot = direct.output('hot-slices', 'uint32', cellCount);
    const cold = direct.output('cold-slices', 'uint32', cellCount);
    const settingsWords = getGPUEmergingHotSpotsParameterValues({
      ...EMERGING_CAPTURE_PARAMETERS.settings,
      multipleTesting: 'benjamini-hochberg'
    });
    direct.graph.add(
      new GPUEmergingHotSpots({
        values: direct.input('oracle-cube', reference.cube, 'uint32', bins),
        gridWidth: 5,
        gridHeight: 5,
        sliceCount: 6,
        maximumRadius: 0,
        multipleTesting: 'benjamini-hochberg',
        parameters: direct.input(
          'emerging-parameters',
          settingsWords,
          'float32',
          settingsWords.length
        ),
        output: {
          category: category.view,
          giZScores: giZScores.view,
          trendZ: trendZ.view,
          trendP: trendP.view,
          trendS: trendS.view,
          hotSliceCount: hot.view,
          coldSliceCount: cold.view
        }
      })
    );
    const palette = Uint32Array.from(EMERGING_CAPTURE_PALETTE, ([red, green, blue]) =>
      packGPUColor(red, green, blue)
    );
    const colorParameters = getGPUColorScaleParameterValues({
      scale: 'ordinal',
      paletteCount: palette.length,
      domainCount: 2
    });
    const colors = direct.output('colors', 'uint32', cellCount);
    direct.graph.add(
      new GPUColorScale({
        values: direct.input('oracle-category', reference.category, 'uint32', cellCount),
        domain: direct.input('ordinal-domain', new Float32Array(2), 'float32', 2),
        palette: direct.input('palette', palette, 'uint32', palette.length),
        parameters: direct.input(
          'color-parameters',
          colorParameters,
          'float32',
          colorParameters.length
        ),
        maximumDomainCount: 2,
        maximumPaletteCount: palette.length,
        output: {colors: colors.view}
      })
    );
    direct.run();
    const stages = [
      [year, month],
      [periods],
      [cube],
      [category, giZScores, trendZ, trendP, trendS, hot, cold],
      [colors]
    ];
    for (const [stepIndex, outputs] of stages.entries()) {
      const stage = run.stages[stepIndex];
      expect(stage.snapshots).toHaveLength(outputs.length);
      for (const [sourceIndex, output] of outputs.entries()) {
        const snapshot = stage.snapshots[sourceIndex];
        expect(snapshot.source.format).toBe(output.view.format);
        expect(snapshot.source.length).toBe(output.view.length);
        expect(snapshot.bytes, `${stage.id} output ${sourceIndex}`).toEqual(
          Array.from(await output.buffer.readAsync())
        );
      }
    }
  } finally {
    direct.destroy();
  }
}, 60000);
