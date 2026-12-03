// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference lib="es2024.arraybuffer" />

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUClassBreaksParameterLength} from '../../../src/dataframe-analysis/column-classification/class-breaks-parameters';
import {GPUClassBreaks} from '../../../src/dataframe-analysis/column-classification/gpu-class-breaks';
import {
  getGPUCompositeScoreParameterValues,
  GPU_COMPOSITE_SCORE_PARAMETER_LENGTH,
  type GPUCompositeScoreSettings
} from '../../../src/dataframe-analysis/composite-indicators/composite-score-parameters';
import {computeInequalityOnCPU} from '../../../src/dataframe-analysis/composite-indicators/cpu-inequality-operation';
import {
  getGPUInequalityParameterValues,
  type GPUInequalitySettings
} from '../../../src/dataframe-analysis/composite-indicators/inequality-parameters';
import {getGPUTimeWindowFilterParameterValues} from '../../../src/dataframe-analysis/time-window-filter/time-window-parameters';
import {createSortedTimeWindowRangeNode} from '../../../src/dataframe-analysis/time-window-filter/time-window-sorted-nodes';
import {
  getGPUTimeWindowFilterWordParameterValues,
  TIME_WORDS_WGSL
} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  getNaturalBreaksOracle,
  getSignedCompositeScores,
  getWideRefinementFixture,
  getWordWindowRows,
  MAXIMUM_FLOAT32
} from './packed-dataframe-oracle';

it('validates the same float and word endpoint snapshots it writes', () => {
  // The whole fraction rounds to 0.5, and the double-single low lane rounds to 2^-26.
  // A changing getter used to let a later exactly representable value attest to the input.
  const lossyValue = 0.5 + 2 ** -26 + 2 ** -53;
  for (const pack of [
    getGPUTimeWindowFilterParameterValues,
    getGPUTimeWindowFilterWordParameterValues
  ]) {
    let reads = 0;
    expect(() =>
      pack({
        get start() {
          return reads++ === 0 ? lossyValue : 0.5;
        },
        end: 2
      })
    ).toThrow(/^time-window-filter start must (be|have) .*exactly representable/);
    expect(reads).toBe(1);
  }
});

it('refuses invalid encoded time parameters before updating a caller array', () => {
  const floatDestination = new Float32Array(10).fill(17);
  const wordDestination = new Uint32Array(10).fill(17);
  expect(() =>
    getGPUTimeWindowFilterParameterValues({start: 0, end: 1}, floatDestination.subarray(0, 7))
  ).toThrow(/^time-window-filter target must hold at least 8 float32 elements/);
  expect(() =>
    getGPUTimeWindowFilterWordParameterValues({start: 0n, end: 1n}, wordDestination.subarray(0, 7))
  ).toThrow(/^time-window-filter target must hold 8 uint32 elements or more$/);
  for (const [settings, message] of [
    [{start: Infinity, end: 0}, /^time-window-filter start must be finite/],
    [{start: 0, end: 2 ** 128}, /^time-window-filter end split lanes must be finite in float32/],
    [
      {start: 0, end: 1, startFadeDuration: -(2 ** -150)},
      /^time-window-filter startFadeDuration must be finite and non-negative/
    ],
    [
      {start: 0, end: 1, endFadeDuration: 2 ** -150},
      /^time-window-filter endFadeDuration must remain finite in float32/
    ]
  ] as const) {
    expect(() => getGPUTimeWindowFilterParameterValues(settings, floatDestination)).toThrow(
      message
    );
  }
  for (const [settings, message] of [
    [{start: 0n, end: 2n ** 63n}, /^time-window-filter end must be in the signed 64-bit range/],
    [{start: 2 ** 53, end: 0n}, /^time-window-filter start must have a safe integer part/],
    [
      {start: 0n, end: 1 - 2 ** -25},
      /^time-window-filter end must have an exactly representable float32 fraction/
    ],
    [
      {start: 0n, end: 1n, startFadeDuration: 2 ** 128},
      /^time-window-filter startFadeDuration must remain finite in float32/
    ]
  ] as const) {
    expect(() => getGPUTimeWindowFilterWordParameterValues(settings, wordDestination)).toThrow(
      message
    );
  }
  expect([...floatDestination]).toEqual(new Array(10).fill(17));
  expect([...wordDestination]).toEqual(new Array(10).fill(17));
});

it('reports a resized word-window destination without overwriting its surviving words', () => {
  const storage = new ArrayBuffer(32, {maxByteLength: 32});
  const destination = new Uint32Array(storage).fill(17);
  expect(() =>
    getGPUTimeWindowFilterWordParameterValues(
      {
        get start() {
          storage.resize(16);
          return 1n;
        },
        end: 3n
      },
      destination
    )
  ).toThrow(/^time-window-filter target must hold 8 uint32 elements or more$/);
  expect([...destination]).toEqual([17, 17, 17, 17]);
});

it('reserves zero for a disabled fade and rejects subnormal durations in both layouts', () => {
  const settings = {start: 0, end: 1, startFadeDuration: 2 ** -149};
  const floatDestination = new Float32Array(8).fill(17);
  const wordDestination = new Uint32Array(8).fill(17);
  const message =
    /^time-window-filter startFadeDuration must be zero or at least 2\^-126 in float32$/;
  expect(() => getGPUTimeWindowFilterParameterValues(settings, floatDestination)).toThrow(message);
  expect(() => getGPUTimeWindowFilterWordParameterValues(settings, wordDestination)).toThrow(
    message
  );
  expect([...floatDestination]).toEqual(new Array(8).fill(17));
  expect([...wordDestination]).toEqual(new Array(8).fill(17));
  settings.startFadeDuration = 2 ** -126;
  expect(getGPUTimeWindowFilterParameterValues(settings)[4]).toBe(2 ** -126);
  expect(getGPUTimeWindowFilterWordParameterValues(settings)[6]).toBe(0x00800000);
});

it('searches the two sorted Int64 boundaries in one workgroup before publishing', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    createSortedTimeWindowRangeNode(graph, {
      id: 'word-range',
      timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 4),
      window: createTransientView(graph, 'window', 'uint32', 8),
      range: createTransientView(graph, 'range', 'uint32', 2),
      total: createTransientView(graph, 'total', 'uint32', 1)
    });
    const kernel = getWGSLKernelNodeRecord(graph, 'word-range');
    expect(kernel?.invocationCount).toBe(2);
    expect(kernel?.workgroupSize).toEqual([2, 1, 1]);
    expect(kernel?.declarations).toContain('MAXIMUM_SEARCH_STEPS: u32 = 32u');
    expect(kernel?.source).not.toContain('if (index >= INVOCATION_COUNT)');
    expect(kernel?.body).toMatch(/workgroupBarrier\(\);\s*if \(index != 0u\) \{ return; \}/);
  } finally {
    device.destroy();
  }
});

it('keeps exact split words, subnormal fractions, signed zero and caller tail bytes', () => {
  const floatDestination = new Float32Array(9).fill(17);
  const wordDestination = new Uint32Array(9).fill(17);
  const epoch = 2 ** 30;
  expect(
    getGPUTimeWindowFilterParameterValues(
      {start: epoch + 1, end: epoch, endFadeDuration: -0},
      floatDestination
    )
  ).toBe(floatDestination);
  expect([...floatDestination]).toEqual([epoch, 1, epoch, 0, 0, -0, 0, 0, 17]);
  expect(
    getGPUTimeWindowFilterWordParameterValues(
      {start: 2 ** -149, end: -0.25, startFadeDuration: 0.5},
      wordDestination
    )
  ).toBe(wordDestination);
  // -0.25 = -1 + 0.75. The smallest positive float32 has just its low bit set.
  expect([...wordDestination]).toEqual([
    0, 0, 0xffffffff, 0xffffffff, 1, 0x3f400000, 0x3f000000, 0, 17
  ]);
  expect(TIME_WORDS_WGSL).toContain('bitcast<u32>(aFraction) & 0x7fffffffu');
  expect(getWordWindowRows([-1n, 0n, 1n, 2n], 2 ** -149, 1n)).toEqual([2]);
});

it('certifies composite weights and mode lanes before any destination write', () => {
  const destination = new Float32Array(GPU_COMPOSITE_SCORE_PARAMETER_LENGTH + 1).fill(17);
  expect(() =>
    getGPUCompositeScoreParameterValues({weights: [1]}, destination.subarray(0, 35))
  ).toThrow(/^composite-score target must hold at least 36 float32 elements/);
  for (const [settings, message] of [
    [
      {weights: new Array<number>(17).fill(1)},
      /^composite-score weights\.length must be a nonnegative integer at most 16/
    ],
    [
      {weights: [1], directions: new Array<number>(17).fill(1)},
      /^composite-score directions\.length must be a nonnegative integer at most 16/
    ],
    [{weights: [1, 2 ** 128]}, /^composite-score weights\[1\] must be finite in float32/],
    [{weights: [1, 2 ** -150]}, /^composite-score weights\[1\] must remain nonzero in float32/],
    [{weights: [1, -(2 ** -150)]}, /^composite-score weights\[1\] must remain nonzero in float32/],
    [
      {weights: [1, -0.5], aggregation: 'weighted-geometric-mean'},
      /^composite-score weights\[1\] must be non-negative/
    ],
    [
      {weights: [1], epsilon: 2 ** -150},
      /^composite-score epsilon must be finite and positive in float32/
    ],
    [{weights: [1], scaler: 'constructor'}, /^composite-score scaler must be /],
    [{weights: [1], aggregation: '__proto__'}, /^composite-score aggregation must be /]
  ] as const) {
    expect(() =>
      getGPUCompositeScoreParameterValues(
        settings as unknown as GPUCompositeScoreSettings,
        destination
      )
    ).toThrow(message);
    expect([...destination]).toEqual(new Array(destination.length).fill(17));
  }
  expect(
    getGPUCompositeScoreParameterValues(
      {weights: [MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, -0], directions: [1, -(2 ** -150)]},
      destination
    )
  ).toBe(destination);
  expect([...destination.slice(4, 7)]).toEqual([MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, -0]);
  expect([...destination.slice(20, 23)]).toEqual([1, -1, 1]);
  expect(destination[GPU_COMPOSITE_SCORE_PARAMETER_LENGTH]).toBe(17);
  expect(getSignedCompositeScores()).toEqual([-0.5, 0, 0.5]);
});

it('rejects malformed composite lengths before reading an element or changing the destination', () => {
  const destination = new Float32Array(GPU_COMPOSITE_SCORE_PARAMETER_LENGTH).fill(17);
  for (const name of ['weights', 'directions'] as const) {
    const message = new RegExp(`^composite-score ${name}\\.length must be a nonnegative integer`);
    for (const length of [-1, 0.5]) {
      const malformed = {
        length,
        get 0(): number {
          throw new Error('read an element before validating its array length');
        }
      };
      expect(() =>
        getGPUCompositeScoreParameterValues({weights: [1], [name]: malformed}, destination)
      ).toThrow(message);
      expect([...destination]).toEqual(new Array(destination.length).fill(17));
    }
  }
});

it('refuses nonzero weights below the supported float32 magnitude', () => {
  const destination = new Float32Array(GPU_COMPOSITE_SCORE_PARAMETER_LENGTH).fill(17);
  for (const weight of [2 ** -149, -(2 ** -101)]) {
    expect(() => getGPUCompositeScoreParameterValues({weights: [weight]}, destination)).toThrow(
      /^composite-score weights\[0\] must be zero or have a float32 magnitude of at least 2\^-100$/
    );
    expect([...destination]).toEqual(new Array(destination.length).fill(17));
  }
  expect(getGPUCompositeScoreParameterValues({weights: [2 ** -100]})[4]).toBe(2 ** -100);
});

it('validates Palma shares before and after float32 rounding and preserves explicit zero epsilon', () => {
  const destination = new Float32Array(5).fill(17);
  expect(() => getGPUInequalityParameterValues({}, destination.subarray(0, 3))).toThrow(
    /^inequality target must hold at least 4 float32 elements/
  );
  for (const [settings, message] of [
    [{epsilon: 33}, /^inequality epsilon must be in \[0, 32\]/],
    [{epsilon: 2 ** -150}, /^inequality epsilon must stay in \[0, 32\] in float32/],
    [{palmaTopShare: 2 ** -150}, /^inequality palmaTopShare must be in \(0, 1\]/],
    [{palmaBottomShare: 1 + 2 ** -25}, /^inequality palmaBottomShare must be in \(0, 1\]/],
    [{palmaBottomShare: '0.5'}, /^inequality palmaBottomShare must be in \(0, 1\]/]
  ] as const) {
    expect(() =>
      getGPUInequalityParameterValues(settings as unknown as GPUInequalitySettings, destination)
    ).toThrow(message);
    expect([...destination]).toEqual([17, 17, 17, 17, 17]);
  }
  expect(
    getGPUInequalityParameterValues(
      {epsilon: 0, palmaTopShare: 1, palmaBottomShare: 0.25},
      destination
    )
  ).toBe(destination);
  expect([...destination]).toEqual([0, 1, 0.25, 0, 17]);
});

it('the CPU Palma twin keeps a ratio of exactly one at a cut below binary64 resolution near one', () => {
  const share = 2 ** -60;
  const result = computeInequalityOnCPU({
    values: Float32Array.of(4, 4, 4, 4),
    zoneIds: Uint32Array.of(0, 0, 0, 0),
    zoneCount: 1,
    parameters: getGPUInequalityParameterValues({palmaTopShare: share, palmaBottomShare: share})
  });
  expect(result.palma[0]).toBe(1);
});

it('keeps both coarse natural-breaks passes and refinement in bounded coordinate space', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const contributor = new GPUClassBreaks({
      id: 'breaks',
      values: createTransientView(graph, 'values', 'float32', 8),
      parameters: createTransientView(
        graph,
        'parameters',
        'float32',
        getGPUClassBreaksParameterLength(4)
      ),
      methods: ['natural-breaks'],
      maximumClassCount: 4,
      naturalBreaksBinCount: 64,
      output: {
        breaks: createTransientView(graph, 'break-values', 'float32', 5),
        classCount: createTransientView(graph, 'class-count', 'uint32', 1)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    const prefix = 'breaks-natural-breaks';
    const getBody = (name: string) => getWGSLKernelNodeRecord(graph, `${prefix}-${name}`)?.body;
    expect(nodes.map(node => node.id)).not.toContain(`${prefix}-bulk-backtrack`);
    expect(getWGSLKernelNodeRecord(graph, `${prefix}-backtrack`)?.invocationCount).toBe(4);
    expect(getBody('backtrack')).toContain('if (index == 0u)');
    expect(getBody('backtrack')).toContain('edgeState[edgeStateOffset] = classCount');
    expect(getBody('backtrack')).not.toContain('for (');
    expect(getBody('backtrack')).not.toContain('let width');
    for (const stage of ['scaled-edges', 'bulk-scaled-edges']) {
      expect(getBody(stage)).toContain('scaleNaturalCoordinate(rawMinimum, scale)');
      expect(getBody(stage)).toContain('ldexp(clamp(cutCoordinate, minimum, maximum), 64i)');
    }
    expect(getBody('refine-0-plan')).toContain(
      'scaleNaturalCoordinate(decodeOrderedKey(lowKey), scale)'
    );
  } finally {
    device.destroy();
  }
  // With four distinct values and four classes, the unique zero-cost partition puts
  // each repeated value into its own class. The entire column spans almost 2^129.
  const values = Float32Array.of(
    -MAXIMUM_FLOAT32,
    1,
    2,
    MAXIMUM_FLOAT32,
    -MAXIMUM_FLOAT32,
    1,
    2,
    MAXIMUM_FLOAT32
  );
  expect(getNaturalBreaksOracle(values, 4)).toEqual({
    breaks: [-MAXIMUM_FLOAT32, 1, 2, MAXIMUM_FLOAT32, MAXIMUM_FLOAT32],
    counts: [2, 2, 2, 2]
  });
  const scale = 2 ** 122;
  expect(getNaturalBreaksOracle(getWideRefinementFixture(), 2)).toEqual({
    breaks: [-32 * scale, 0.75 * scale, 32 * scale],
    counts: [257, 257]
  });
});
