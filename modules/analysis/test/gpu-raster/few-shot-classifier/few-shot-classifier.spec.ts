// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {readPackedBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  FEW_SHOT_CLASS_COUNTS_BASE,
  FEW_SHOT_DIRTY_CLASSES_WORD
} from '../../../src/raster-analysis/few-shot-classifier/few-shot-classifier-parameters';
import {
  getGPUEmbeddingFewShotClassifierParameterValues,
  GPUEmbeddingFewShotClassifier
} from '../../../src/raster-analysis/few-shot-classifier/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  CORRECTIONS,
  createFewShotFixtureProps,
  FEW_SHOT_GRID,
  FEW_SHOT_MASK,
  FEW_SHOT_VECTORS,
  FIRST_EDITS,
  MISSING_CLASS,
  MIXED_EDITS,
  REPEATED_SLOT_EDITS,
  type FewShotEdit
} from './few-shot-classifier-fixture';
import {runFewShotReference} from './few-shot-classifier-reference';

const VIEW_OFFSET = 4;
const POINT_GRID: GPURasterMetadata = {
  width: 4,
  height: 1,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'point'
};

function createHarness(
  device: Device,
  method: 'prototype' | 'knn',
  grid: GPURasterMetadata = FEW_SHOT_GRID
) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, {buffer: Buffer; length: number; format: 'float32' | 'uint32'}>();
  const view = <Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    name: string
  ) => {
    const buffer = createOutputBuffer(device, length + 1);
    buffers.set(name, {buffer, format, length});
    return graph.createDataView(
      graph.importBuffer({id: name, byteLength: buffer.byteLength, usage: buffer.usage}, buffer),
      {format, length, byteOffset: VIEW_OFFSET}
    );
  };
  const props = createFewShotFixtureProps(view, method, grid);
  return {
    graph,
    props,
    write(name: string, values: Float32Array | Uint32Array) {
      buffers.get(name)!.buffer.write(values, VIEW_OFFSET);
    },
    async read(name: string, reinterpretAs?: 'float32' | 'uint32') {
      const {buffer, length, format} = buffers.get(name)!;
      return Array.from(
        await readPackedBuffer(buffer, VIEW_OFFSET, reinterpretAs ?? format, length)
      );
    },
    destroy() {
      for (const {buffer} of buffers.values()) buffer.destroy();
    }
  };
}

type Harness = ReturnType<typeof createHarness>;
type ReferenceResult = ReturnType<typeof runFewShotReference>;
type FewShotBatch = {
  edits: readonly FewShotEdit[];
  temperature: number;
  reset?: boolean;
  editCount?: number;
  invalidTemperature?: boolean;
};

function writeBatch(harness: Harness, batch: FewShotBatch): void {
  const {edits, temperature, reset, editCount, invalidTemperature} = batch;
  const positions = new Float32Array(harness.props.editCapacity * 2).fill(NaN);
  const words = new Uint32Array(harness.props.editCapacity * 2).fill(MISSING_CLASS);
  edits.forEach(({slot, classIndex, position}, index) => {
    words.set([slot, classIndex], 2 * index);
    positions.set(position, 2 * index);
  });
  harness.write('positions', positions);
  harness.write('edits', words);
  const parameters = getGPUEmbeddingFewShotClassifierParameterValues({
    temperature: invalidTemperature ? 1 : temperature,
    reset,
    editCount: editCount ?? edits.length
  });
  if (invalidTemperature) parameters[0] = 0;
  harness.write('parameters', parameters);
}

async function expectResult(harness: Harness, reference: ReferenceResult): Promise<void> {
  const integers: readonly [string, readonly number[]][] = [
    ['labels', reference.labels],
    ['validity', reference.validity],
    ['class-counts', reference.classCounts],
    ['suggestions', reference.suggestions.ids],
    ['suggestion-count', [reference.suggestions.count]],
    ['required-count', [reference.suggestions.requiredCount]],
    ['overflow', [reference.suggestions.overflow]],
    ['invalid-count', [reference.status.invalidCount]],
    ['candidate-overflow', [reference.status.candidateOverflow]],
    ['complete', [reference.status.complete]]
  ];
  const floats: readonly [string, readonly number[]][] = [
    ['probabilities', reference.probabilities],
    ['margin', reference.margin],
    ['prototypes', reference.prototypes]
  ];
  for (const [name, expected] of integers) {
    expect(await harness.read(name), name).toEqual(expected);
  }
  for (const [name, expected] of floats) {
    const actual = await harness.read(name);
    expect(actual).toHaveLength(expected.length);
    expected.forEach((value, index) => {
      if (Number.isNaN(value)) {
        expect(actual[index], `${name}[${index}]`).toBeNaN();
      } else {
        expect(Number.isFinite(actual[index]), `${name}[${index}]`).toBe(true);
        expect(Math.abs(actual[index] - value), `${name}[${index}]`).toBeLessThanOrEqual(
          2e-6 * Math.max(1, Math.abs(value))
        );
      }
    });
  }
}

for (const method of ['prototype', 'knn'] as const) {
  it(`replays ${method} on a rotated/sheared raster and preserves corrections, masks and status`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createHarness(device, method);
    let compiled: ReturnType<Harness['graph']['compile']> | undefined;
    try {
      harness.write('vectors', Float32Array.from(FEW_SHOT_VECTORS));
      harness.write('mask', Uint32Array.from(FEW_SHOT_MASK));
      harness.write(
        'state-words',
        new Uint32Array(harness.props.state.words.length).fill(0xffffffff)
      );
      harness.write('state-classes', Uint32Array.of(99, 99, 99, 99));
      harness.graph.add(new GPUEmbeddingFewShotClassifier(harness.props));
      compiled = harness.graph.compile();
      const inputs = {
        grid: FEW_SHOT_GRID,
        dimensions: 2,
        classCount: 3,
        labelCapacity: 4,
        editCapacity: 6,
        suggestionCapacity: 2,
        vectors: FEW_SHOT_VECTORS,
        mask: FEW_SHOT_MASK,
        neighborCount: harness.props.neighborCount
      };
      const frames: readonly FewShotBatch[] = [
        {edits: FIRST_EDITS, temperature: 1, reset: true},
        {edits: FIRST_EDITS, temperature: 1},
        {edits: CORRECTIONS, temperature: 1},
        {edits: MIXED_EDITS, editCount: 7, temperature: 1},
        {edits: REPEATED_SLOT_EDITS, temperature: 1},
        {edits: [], temperature: 0, invalidTemperature: true},
        {edits: [], temperature: 0.5},
        {
          edits: [FIRST_EDITS[0], {slot: 1, classIndex: 1, position: [13, 14]}],
          temperature: 1,
          reset: true
        },
        {edits: [], temperature: 1, reset: true}
      ];
      let previous: ReferenceResult['occupiedSlots'] | undefined;
      for (const frame of frames) {
        writeBatch(harness, frame);
        submitGraph(device, compiled, undefined);
        const reference = runFewShotReference(inputs, frame, previous);
        await expectResult(harness, reference);
        if (previous === undefined) {
          // Eight unlabelled valid cells qualify, but only two IDs fit.
          expect(await harness.read('complete')).toEqual([0]);
        }
        previous = reference.occupiedSlots;
      }
    } finally {
      try {
        compiled?.destroy();
      } finally {
        harness.destroy();
      }
    }
  });
}

it('keeps a small prototype contribution through cancellation and divides before float32 overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, 'prototype', POINT_GRID);
  let compiled: ReturnType<Harness['graph']['compile']> | undefined;
  try {
    const maximumFloat = Math.fround((2 - 2 ** -23) * 2 ** 127);
    const vectors = [maximumFloat, 0, 1, 0, -maximumFloat, 0, 0, 1];
    harness.write('vectors', Float32Array.from(vectors));
    harness.write('mask', Uint32Array.of(1, 1, 1, 1));
    harness.graph.add(new GPUEmbeddingFewShotClassifier(harness.props));
    compiled = harness.graph.compile();
    const inputs = {
      grid: POINT_GRID,
      dimensions: 2,
      classCount: 3,
      labelCapacity: 4,
      editCapacity: 6,
      suggestionCapacity: 2,
      vectors
    };
    const frames: readonly FewShotBatch[] = [
      {
        temperature: 1,
        reset: true,
        edits: [
          {slot: 0, classIndex: 0, position: [-0.5, 0]},
          {slot: 1, classIndex: 0, position: [0.5, 0]},
          {slot: 2, classIndex: 0, position: [1.5, 0]},
          {slot: 3, classIndex: 1, position: [2.5, 0]}
        ]
      },
      {
        temperature: 1,
        edits: [
          {slot: 2, classIndex: MISSING_CLASS, position: [NaN, NaN]},
          {slot: 1, classIndex: 0, position: [0, 0]}
        ]
      },
      {
        temperature: 1,
        edits: [
          {slot: 0, classIndex: MISSING_CLASS, position: [NaN, NaN]},
          {slot: 1, classIndex: 0, position: [1, 0]},
          {slot: 3, classIndex: 2, position: [3.5, 0]}
        ]
      }
    ];
    const expectedMeans = [Math.fround(1 / 3), maximumFloat, 1];
    let previous: ReferenceResult['occupiedSlots'] | undefined;
    for (const [index, frame] of frames.entries()) {
      writeBatch(harness, frame);
      submitGraph(device, compiled, undefined);
      const reference = runFewShotReference(inputs, frame, previous);
      await expectResult(harness, reference);
      expect((await harness.read('prototypes'))[0]).toBe(expectedMeans[index]);
      previous = reference.occupiedSlots;
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      harness.destroy();
    }
  }
});

it('pools multiple kNN weights and ranks 257 pixels stably through the radix route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...POINT_GRID, width: 257};
  const harness = createHarness(device, 'knn', grid);
  let compiled: ReturnType<Harness['graph']['compile']> | undefined;
  try {
    harness.props.neighborCount = 3;
    const vectors = Array.from({length: 257}, (_, pixel) =>
      pixel % 2 === 0 ? [1, 0] : [0, 1]
    ).flat();
    harness.write('vectors', Float32Array.from(vectors));
    harness.write('mask', new Uint32Array(257).fill(1));
    const edits: readonly FewShotEdit[] = [
      {slot: 0, classIndex: 0, position: [0, 0]},
      {slot: 1, classIndex: 1, position: [1, 0]},
      {slot: 3, classIndex: 1, position: [3, 0]}
    ];
    harness.graph.add(new GPUEmbeddingFewShotClassifier(harness.props));
    compiled = harness.graph.compile();
    for (const [index, temperature] of [1, 2].entries()) {
      const frame = index === 0 ? {edits, temperature, reset: true} : {edits: [], temperature};
      writeBatch(harness, frame);
      submitGraph(device, compiled, undefined);
      const reference = runFewShotReference(
        {
          grid,
          dimensions: 2,
          classCount: 3,
          labelCapacity: 4,
          editCapacity: 6,
          suggestionCapacity: 2,
          vectors,
          neighborCount: 3
        },
        frame,
        index === 0
          ? undefined
          : new Map([
              [0, {classIndex: 0, pixel: 0}],
              [1, {classIndex: 1, pixel: 1}],
              [3, {classIndex: 1, pixel: 3}]
            ])
      );
      await expectResult(harness, reference);
      expect((await harness.read('labels'))[2]).toBe(index);
      expect(await harness.read('suggestions')).toEqual([2, 4]);
      expect(await harness.read('required-count')).toEqual([254]);
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      harness.destroy();
    }
  }
});

const TWO_CLASS_EDITS: readonly FewShotEdit[] = [
  {slot: 0, classIndex: 0, position: [0, 0]},
  {slot: 1, classIndex: 1, position: [1, 0]}
];

async function checkFreshClassification(
  inputs: {
    vectors: readonly number[];
    edits: readonly FewShotEdit[];
    grid?: GPURasterMetadata;
    method?: 'prototype' | 'knn';
    neighborCount?: number;
    temperature?: number;
  },
  check: (harness: Harness) => Promise<void>
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pixelCount = inputs.vectors.length / 2;
  const grid = inputs.grid ?? {...POINT_GRID, width: pixelCount};
  const harness = createHarness(device, inputs.method ?? 'prototype', grid);
  let compiled: ReturnType<Harness['graph']['compile']> | undefined;
  try {
    if (inputs.neighborCount !== undefined) harness.props.neighborCount = inputs.neighborCount;
    harness.write('vectors', Float32Array.from(inputs.vectors));
    harness.write('mask', new Uint32Array(pixelCount).fill(1));
    harness.graph.add(new GPUEmbeddingFewShotClassifier(harness.props));
    compiled = harness.graph.compile();
    writeBatch(harness, {edits: inputs.edits, temperature: inputs.temperature ?? 1, reset: true});
    submitGraph(device, compiled, undefined);
    await check(harness);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      harness.destroy();
    }
  }
}

it('trains and excludes the correct column when the affine origin has a float32 residual', async () => {
  // (500000 + 1/32 - (500000 + 1/128)) / (1/32) = 0.75.
  await checkFreshClassification(
    {
      grid: {
        width: 2,
        height: 1,
        affine: [1 / 32, 0, 500000 + 1 / 128, 0, 1, 0],
        pixelInterpretation: 'area'
      },
      vectors: [1, 0, 0, 1],
      edits: [{slot: 0, classIndex: 0, position: [500000 + 1 / 32, 0.5]}]
    },
    async harness => {
      expect((await harness.read('prototypes')).slice(0, 2)).toEqual([1, 0]);
      expect(await harness.read('suggestions')).toEqual([1, MISSING_CLASS]);
      expect(await harness.read('complete')).toEqual([1]);
    }
  );
});

it.each([
  1,
  2 ** 126
])('publishes the ranked prototype class when float32 softmax probabilities round together at %s', async temperature => {
  const scoreGap = 2 ** -26;
  expect(Math.fround(Math.exp(-scoreGap / temperature))).toBe(1);
  await checkFreshClassification(
    {
      vectors: [1, 0, 1, scoreGap, 0, 1],
      edits: TWO_CLASS_EDITS,
      temperature
    },
    async harness => {
      expect((await harness.read('labels'))[2]).toBe(1);
      const probabilities = await harness.read('probabilities');
      expect(probabilities[6]).toBeCloseTo(0.5, 6);
      expect(probabilities[7]).toBeCloseTo(0.5, 6);
      if (temperature === 2 ** 126) expect(probabilities[6]).toBe(probabilities[7]);
    }
  );
});

it('preserves the exact positive and negative component bits of three identical labels', async () => {
  const component = 1.5 + 2 * 2 ** -23;
  const expectedBits = Array.from(new Uint32Array(Float32Array.of(component, -component).buffer));
  await checkFreshClassification(
    {
      vectors: [component, -component, component, -component, component, -component],
      edits: [
        {slot: 0, classIndex: 0, position: [0, 0]},
        {slot: 1, classIndex: 0, position: [1, 0]},
        {slot: 2, classIndex: 0, position: [2, 0]}
      ]
    },
    async harness => {
      expect((await harness.read('prototypes', 'uint32')).slice(0, 2)).toEqual(expectedBits);
    }
  );
});

it('keeps the kNN winner when subtracting similarities from one would hide the difference', async () => {
  await checkFreshClassification(
    {
      vectors: [0, 1, 2 ** -55, 1, 1, 0],
      edits: TWO_CLASS_EDITS,
      method: 'knn',
      neighborCount: 1
    },
    async harness => {
      expect((await harness.read('labels'))[2]).toBe(1);
      expect((await harness.read('probabilities')).slice(6, 9)).toEqual([0, 1, 0]);
    }
  );
});

for (const method of ['prototype', 'knn'] as const) {
  it(`preserves the cosine direction at the smallest normal float32 magnitude in ${method}`, async () => {
    const minimumNormal = 2 ** -126;
    await checkFreshClassification(
      {
        vectors: [-minimumNormal, 0, minimumNormal, 0, 1, 0],
        edits: TWO_CLASS_EDITS,
        method
      },
      async harness => {
        expect(await harness.read('labels')).toEqual([0, 1, 1]);
        expect(await harness.read('validity')).toEqual([1, 1, 1]);
        expect((await harness.read('prototypes')).slice(0, 4)).toEqual([
          -minimumNormal,
          0,
          minimumNormal,
          0
        ]);
      }
    );
  });
}

it('leaves prototype and count canaries in untouched classes during publication', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, 'prototype', POINT_GRID);
  let compiled: ReturnType<Harness['graph']['compile']> | undefined;
  try {
    const stateWords = new Uint32Array(harness.props.state.words.length);
    stateWords[FEW_SHOT_DIRTY_CLASSES_WORD] = 1 << 1;
    stateWords.set([1, 1, 0], FEW_SHOT_CLASS_COUNTS_BASE);
    harness.write('state-words', stateWords);
    harness.write('prototypes', Float32Array.of(97, -98, 99, -100, 101, -102));
    harness.write('class-counts', Uint32Array.of(111, 112, 113));

    const contributor = new GPUEmbeddingFewShotClassifier(harness.props);
    const publication = contributor
      .getCommandNodes(harness.graph)
      .find(node => node.id === `${contributor.id}-publish-prototypes`);
    expect(publication).toBeDefined();
    harness.graph.add(publication!);
    compiled = harness.graph.compile();
    submitGraph(device, compiled, undefined);

    expect(await harness.read('prototypes')).toEqual([97, -98, 0, 0, 101, -102]);
    expect(await harness.read('class-counts')).toEqual([111, 1, 113]);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      harness.destroy();
    }
  }
});
