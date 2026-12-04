// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPURasterMaskWarp,
  GPURasterMaskWarpOperation
} from '../../../../src/raster-analysis/optical-flow/mask-warp/index';
import {requireTestDevice} from '../../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../../utils/mixed-execution-test-utils';
import {
  associateMaskReference,
  closeAssociationScoresFrame,
  crossedMaskFrame,
  MISSING_INSTANCE,
  segmentationLabelHandoffFrame,
  splitMaskFrame,
  wideAssociationProductsFrame
} from './raster-mask-association-reference';

function expectScores(actual: ArrayLike<number>, expected: readonly number[]): void {
  expect(actual.length).toBe(expected.length);
  for (const [row, score] of expected.entries()) {
    if (Number.isNaN(score)) {
      expect(actual[row]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[row])).toBe(true);
      expect(Math.abs(actual[row] - score)).toBeLessThanOrEqual(1e-7);
    }
  }
}

it('associates crossed IDs, excludes occlusion and missing pixels, and replays ties and failures', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const guard = 0xdecafbad;
  const byteOffset = Uint32Array.BYTES_PER_ELEMENT;
  const crossed = crossedMaskFrame();
  const split = splitMaskFrame();
  const pixelCount = crossed.source.length;
  const previousCapacity = crossed.previousInstanceIds.length;
  const currentCapacity = crossed.currentInstanceIds.length;
  function port<Format extends 'uint32' | 'float32'>(id: string, format: Format, length: number) {
    const buffer = createOutputBuffer(graph.device, length + 2);
    buffers.push(buffer);
    buffer.write(new Uint32Array(length + 2).fill(guard));
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length, byteOffset})};
  }
  function rows(id: string, length: number) {
    return {
      scores: port(`${id}-scores`, 'float32', length),
      statuses: port(`${id}-statuses`, 'uint32', length)
    };
  }
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const previous = port('previous', 'uint32', pixelCount);
    const current = port('current', 'uint32', pixelCount);
    const currentValidity = port('current-validity', 'uint32', pixelCount);
    const horizontal = port('horizontal', 'float32', pixelCount);
    const vertical = port('vertical', 'float32', pixelCount);
    const visible = port('visibility', 'uint32', pixelCount);
    const inputComplete = port('input-complete', 'uint32', 1);
    const flowComplete = port('flow-complete', 'uint32', 1);
    const currentComplete = port('current-complete', 'uint32', 1);
    const previousInstanceIds = port('previous-ids', 'uint32', previousCapacity);
    const currentInstanceIds = port('current-ids', 'uint32', currentCapacity);
    const values = port('warped-values', 'uint32', pixelCount);
    const validity = port('warped-validity', 'uint32', pixelCount);
    const coverage = port('coverage', 'uint32', pixelCount);
    const warpComplete = port('warp-complete', 'uint32', 1);
    const unresolvedCount = port('unresolved-count', 'uint32', 1);
    const complete = port('association-complete', 'uint32', 1);
    const invalidCount = port('invalid-count', 'uint32', 1);
    const matches = port('association-matches', 'uint32', previousCapacity + currentCapacity);
    const previousMatches = graph.createDataView(matches.view.buffer, {
      format: 'uint32',
      length: previousCapacity,
      byteOffset
    });
    const currentMatches = graph.createDataView(matches.view.buffer, {
      format: 'uint32',
      length: currentCapacity,
      byteOffset: byteOffset + previousCapacity * Uint32Array.BYTES_PER_ELEMENT
    });
    const previousRows = rows('previous', previousCapacity);
    const currentRows = rows('current', currentCapacity);
    graph.add(
      new GPURasterMaskWarp({
        grid: crossed.grid,
        input: {id: 'previous', format: 'uint32', storage: {kind: 'buffer', values: previous.view}},
        flow: {u: horizontal.view, v: vertical.view},
        visibility: visible.view,
        inputComplete: inputComplete.view,
        flowComplete: flowComplete.view,
        sampling: 'nearest',
        association: {
          previousInstanceCapacity: previousCapacity,
          currentInstanceCapacity: currentCapacity,
          previousInstanceIds: previousInstanceIds.view,
          currentInstanceIds: currentInstanceIds.view,
          currentInstances: {
            id: 'current',
            format: 'uint32',
            storage: {kind: 'buffer', values: current.view},
            validity: currentValidity.view,
            noDataValue: MISSING_INSTANCE
          },
          currentComplete: currentComplete.view
        },
        output: {
          values: values.view,
          validity: validity.view,
          coverage: coverage.view,
          status: {complete: warpComplete.view, unresolvedCount: unresolvedCount.view},
          association: {
            previous: {
              matchedInstanceIds: previousMatches,
              intersectionOverUnion: previousRows.scores.view,
              associationStatus: previousRows.statuses.view
            },
            current: {
              matchedInstanceIds: currentMatches,
              intersectionOverUnion: currentRows.scores.view,
              associationStatus: currentRows.statuses.view
            },
            status: {complete: complete.view, invalidCount: invalidCount.view}
          }
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    const unknown = crossed.current.slice();
    unknown[0] = 9;
    unknown[4] = 9;
    unknown[6] = 9;
    const runs = [
      crossed,
      split,
      {...crossed, current: unknown},
      {...crossed, previousInstanceIds: Uint32Array.of(7, MISSING_INSTANCE, 8, 9)},
      {...crossed, currentComplete: 0},
      {...crossed, flowComplete: 0},
      {...crossed, inputComplete: 2},
      {...crossed, current: crossed.current.map(() => MISSING_INSTANCE)},
      {
        ...crossed,
        source: new Uint32Array(pixelCount),
        current: new Uint32Array(pixelCount),
        previousInstanceIds: crossed.previousInstanceIds.map(() => MISSING_INSTANCE),
        currentInstanceIds: crossed.currentInstanceIds.map(() => MISSING_INSTANCE)
      },
      crossed
    ];
    for (const frame of runs) {
      for (const [buffer, input] of [
        [previous.buffer, frame.source],
        [current.buffer, frame.current],
        [currentValidity.buffer, frame.currentValidity ?? new Uint32Array(pixelCount).fill(1)],
        [horizontal.buffer, frame.horizontal],
        [vertical.buffer, frame.vertical],
        [visible.buffer, frame.visibility],
        [previousInstanceIds.buffer, frame.previousInstanceIds],
        [currentInstanceIds.buffer, frame.currentInstanceIds],
        [inputComplete.buffer, Uint32Array.of(frame.inputComplete ?? 1)],
        [flowComplete.buffer, Uint32Array.of(frame.flowComplete ?? 1)],
        [currentComplete.buffer, Uint32Array.of(frame.currentComplete ?? 1)]
      ] as const) {
        buffer.write(input, byteOffset);
      }
      submitGraph(device, compiledGraph);
      const expected = associateMaskReference(frame);
      await Promise.all(
        (
          [
            [values.buffer, expected.warp.values],
            [validity.buffer, expected.warp.validity],
            [coverage.buffer, expected.warp.coverage],
            [warpComplete.buffer, [expected.warp.complete]],
            [unresolvedCount.buffer, [expected.warp.unresolvedCount]],
            [complete.buffer, [expected.complete]],
            [invalidCount.buffer, [expected.invalidCount]],
            [
              matches.buffer,
              [...expected.previous.matchedInstanceIds, ...expected.current.matchedInstanceIds]
            ],
            [previousRows.statuses.buffer, expected.previous.associationStatus],
            [currentRows.statuses.buffer, expected.current.associationStatus],
            [previous.buffer, frame.source],
            [current.buffer, frame.current],
            [previousInstanceIds.buffer, frame.previousInstanceIds],
            [currentInstanceIds.buffer, frame.currentInstanceIds]
          ] as const
        ).map(async ([buffer, words]) => {
          expect(await readUint32(buffer)).toEqual([guard, ...words, guard]);
        })
      );
      await Promise.all(
        (
          [
            [previousRows.scores.buffer, expected.previous.intersectionOverUnion],
            [currentRows.scores.buffer, expected.current.intersectionOverUnion]
          ] as const
        ).map(async ([buffer, scores]) => {
          const words = await readUint32(buffer);
          expect(words[0]).toBe(guard);
          expect(words[words.length - 1]).toBe(guard);
          const floats = new Float32Array(Uint32Array.from(words).buffer);
          expectScores(floats.subarray(1, -1), scores);
        })
      );
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});

it.each([
  {name: 'a float32 rounding tie', makeFrame: closeAssociationScoresFrame, previousMatches: [31]},
  {
    name: 'a cross-product exceeding uint32',
    makeFrame: wideAssociationProductsFrame,
    previousMatches: [31]
  },
  {
    name: 'converted segmentation labels and separate coverage',
    makeFrame: segmentationLabelHandoffFrame,
    previousMatches: [5, 1, MISSING_INSTANCE]
  }
])('associates masks through named graph ports with $name', async ({
  makeFrame,
  previousMatches
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = makeFrame();
  const expected = associateMaskReference(frame);
  const result = await runOperationGraph(device, {
    inputs: {
      source: {format: 'uint32', values: frame.source},
      current: {format: 'uint32', values: frame.current},
      horizontal: {format: 'float32', values: frame.horizontal},
      vertical: {format: 'float32', values: frame.vertical},
      visible: {format: 'uint32', values: frame.visibility},
      previousIds: {format: 'uint32', values: frame.previousInstanceIds},
      currentIds: {format: 'uint32', values: frame.currentInstanceIds},
      ...(frame.sourceValidity
        ? {
            sourceValidity: {format: 'uint32' as const, values: frame.sourceValidity}
          }
        : {}),
      ...(frame.currentValidity
        ? {
            currentValidity: {format: 'uint32' as const, values: frame.currentValidity}
          }
        : {})
    },
    operations: [
      new GPURasterMaskWarpOperation({
        grid: frame.grid,
        input: {
          format: 'uint32',
          values: 'source',
          validity: frame.sourceValidity ? 'sourceValidity' : undefined
        },
        flow: {u: 'horizontal', v: 'vertical'},
        visibility: 'visible',
        sampling: 'nearest',
        association: {
          previousInstanceCapacity: frame.previousInstanceIds.length,
          currentInstanceCapacity: frame.currentInstanceIds.length,
          previousInstanceIds: 'previousIds',
          currentInstanceIds: 'currentIds',
          currentInstances: {
            values: 'current',
            validity: frame.currentValidity ? 'currentValidity' : undefined
          }
        },
        output: {
          values: 'warped',
          validity: 'validity',
          coverage: 'coverage',
          association: {
            previous: {
              matchedInstanceIds: 'previousMatches',
              intersectionOverUnion: 'previousScores',
              associationStatus: 'previousStatuses'
            },
            current: {
              matchedInstanceIds: 'currentMatches',
              intersectionOverUnion: 'currentScores',
              associationStatus: 'currentStatuses'
            },
            status: {complete: 'complete', invalidCount: 'invalidCount'}
          }
        }
      })
    ],
    outputs: [
      'previousMatches',
      'previousScores',
      'previousStatuses',
      'currentMatches',
      'currentScores',
      'currentStatuses',
      'complete',
      'invalidCount',
      'warped',
      'validity',
      'coverage'
    ]
  });
  for (const side of ['previous', 'current'] as const) {
    expect(Array.from(result[`${side}Matches`])).toEqual(expected[side].matchedInstanceIds);
    expect(Array.from(result[`${side}Statuses`])).toEqual(expected[side].associationStatus);
    expectScores(result[`${side}Scores`], expected[side].intersectionOverUnion);
  }
  expect(Array.from(result['complete'])).toEqual([1]);
  expect(Array.from(result['invalidCount'])).toEqual([0]);
  expect(Array.from(result['previousMatches'])).toEqual(previousMatches);
  const checkedPixels = frame.sourceValidity?.keys() ?? [0, frame.source.length - 1];
  for (const pixel of checkedPixels) {
    expect(result['warped'][pixel]).toBe(expected.warp.values[pixel]);
    expect(result['validity'][pixel]).toBe(expected.warp.validity[pixel]);
    expect(result['coverage'][pixel]).toBe(expected.warp.coverage[pixel]);
  }
});
