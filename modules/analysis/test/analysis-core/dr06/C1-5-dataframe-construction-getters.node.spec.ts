// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {resolveGPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';
import {GPUCalendarBuckets} from '../../../src/dataframe-analysis/calendar-buckets/gpu-calendar-buckets';
import {GPUForestInference} from '../../../src/dataframe-analysis/forest-inference/gpu-forest-inference';
import {snapshotSpaceTimeDiggleOperationProps} from '../../../src/dataframe-analysis/pair-statistics/gpu-space-time-diggle-test-operation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it.each([
  ['scale', 2],
  ['offset', 1],
  ['noDataValue', -9999]
] as const)('validates inherited raster band %s in forest inference', (field, calibration) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const readCalibration = vi.fn(() => calibration);
    class InputBand {
      readonly id = 'band';
      readonly format = 'float32';
      readonly storage = {
        kind: 'buffer',
        values: createTransientView(graph, 'band-values', 'float32', 1)
      } as const;

      get scale() {
        return field === 'scale' ? readCalibration() : undefined;
      }

      get offset() {
        return field === 'offset' ? readCalibration() : undefined;
      }

      get noDataValue() {
        return field === 'noDataValue' ? readCalibration() : undefined;
      }
    }
    expect(
      () =>
        new GPUForestInference({
          rowCount: 1,
          model: {
            featureCount: 1,
            treeCount: 1,
            nodeCount: 1,
            outputCount: 1,
            maximumDepth: 0,
            task: 'regression',
            transform: 'identity'
          },
          nodes: createTransientView(graph, 'nodes', 'uint32', 6),
          trees: createTransientView(graph, 'trees', 'uint32', 4),
          leafValues: createTransientView(graph, 'leaves', 'float32', 1),
          parameters: createTransientView(graph, 'forest-parameters', 'float32', 2),
          rasterStack: {
            bands: [new InputBand()],
            grid: {width: 1, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'}
          },
          output: {
            predictions: createTransientView(graph, 'predictions', 'float32', 1),
            validity: createTransientView(graph, 'validity', 'uint32', 1)
          }
        })
    ).toThrow(/rasterStack\.bands\[0\] must be calibrated/);
    expect(readCalibration).toHaveBeenCalledTimes(1);
  } finally {
    device.destroy();
  }
});

it('captures a calendar output supplied only by a proxy get trap', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const year = createTransientView(graph, 'year', 'sint32', 1);
    const readYear = vi.fn(() => year);
    const output = new Proxy(
      {year},
      {
        ownKeys: () => [],
        has: () => false,
        get: (target, name, receiver) =>
          name === 'year' ? readYear() : Reflect.get(target, name, receiver)
      }
    );
    const calendar = new GPUCalendarBuckets({
      timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 1),
      parameters: createTransientView(graph, 'calendar-parameters', 'sint32', 2),
      output
    });
    expect(calendar.props.output.year).toBe(year);
    expect(readYear).toHaveBeenCalledTimes(1);
    expect(Object.isFrozen(calendar.props.output)).toBe(true);
  } finally {
    device.destroy();
  }
});

it('uses the first Diggle axis kind without a second discriminant getter read', () => {
  const readKind = vi
    .fn<() => 'irregular' | 'regular'>()
    .mockReturnValueOnce('irregular')
    .mockReturnValue('regular');
  const props = snapshotSpaceTimeDiggleOperationProps({
    positions: 'positions',
    times: 'times',
    parameters: 'parameters',
    randomParameters: 'random',
    rowCount: 2,
    gridSize: [4, 4],
    distanceClassCount: 2,
    timeClassCount: 2,
    permutationCount: 7,
    output: {d: 'd', statistics: 'statistics', summary: 'summary'},
    temporalContext: {
      unit: 'millisecond',
      epoch: 0n,
      encoding: 'float32-relative',
      axis: {
        get kind() {
          return readKind();
        },
        step: 1
      }
    }
  });
  expect(readKind).toHaveBeenCalledTimes(1);
  expect(props.temporalContext?.axis).toEqual({kind: 'irregular'});
  const context = props.temporalContext;
  expect(context && resolveGPUTemporalContext('diggle', context)).toBe(context);
});
