// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUFeatureConflationParameterValues,
  GPUFeatureConflation,
  type GPUFeatureConflationParameters
} from '../../../src/gpu-spatial-analysis/feature-conflation/index';
import {
  GPU_OBJECT_LINEAGE_EVENT as EVENT,
  GPUObjectLineage,
  GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW,
  type GPUObjectLineageTransition
} from '../../../src/gpu-spatial-analysis/object-lineage/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createConflationProps} from '../feature-conflation/feature-conflation-fixture';
import {building, type Feature} from '../feature-conflation/feature-conflation-reference';
import {
  createEpochs,
  createLineageOutput,
  createLineageProps,
  LINKS,
  METRICS,
  type LineageTestInput,
  type LineageTestView
} from './object-lineage-fixture';
import {
  referenceLineage,
  type ReferenceLink,
  type ReferenceMetrics
} from './object-lineage-reference';

const CANARY = 99;

function createHarness(device: Device, inputPrefixes: Readonly<Record<string, Float32Array>> = {}) {
  const graph = new GPUCommandGraph(device);
  const inputs = new Map<string, {buffer: Buffer; byteOffset: number}>();
  const outputs = new Map<
    string,
    {
      buffer: Buffer;
      wordCount: number;
      padding: number;
      integer: boolean;
    }
  >();
  const input: LineageTestInput = (name, format, length, values) => {
    const prefix = inputPrefixes[name];
    if (prefix) {
      const buffer = createOutputBuffer(device, prefix.length + values.length);
      const byteOffset = prefix.byteLength;
      buffer.write(prefix);
      buffer.write(values, byteOffset);
      inputs.set(name, {buffer, byteOffset});
      const storage = importGraphBuffer(graph, name, buffer, format);
      return graph.createDataView(storage.buffer, {format, length, byteOffset});
    }
    const buffer =
      values.length > 0 ? createInputBuffer(device, values) : createOutputBuffer(device, 4);
    inputs.set(name, {buffer, byteOffset: 0});
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  const output: LineageTestView = (name, format, length) => {
    const padding = format === 'float32x2' ? 2 : 1;
    const integer = format === 'uint32';
    const wordCount = length * padding;
    const buffer = createOutputBuffer(device, wordCount + padding * 2);
    buffer.write(
      integer
        ? new Uint32Array(wordCount + padding * 2).fill(CANARY)
        : new Float32Array(wordCount + padding * 2).fill(CANARY)
    );
    outputs.set(name, {buffer, wordCount, padding, integer});
    const full = importGraphBuffer(graph, name, buffer, format);
    return graph.createDataView(full.buffer, {format, length, byteOffset: padding * 4});
  };
  return {
    graph,
    input,
    output,
    write(name: string, values: Float32Array | Uint32Array, wordOffset = 0) {
      const {buffer, byteOffset} = inputs.get(name)!;
      buffer.write(values, byteOffset + wordOffset * 4);
    },
    compile() {
      const compiled = graph.compile();
      return {
        async run() {
          submitGraph(device, compiled, undefined);
          return Object.fromEntries(
            await Promise.all(
              [...outputs].map(async ([name, {buffer, wordCount, padding, integer}]) => {
                const words = await (integer ? readUint32(buffer) : readFloat32(buffer));
                expect(words.slice(0, padding), name).toEqual(Array(padding).fill(CANARY));
                expect(words.slice(padding + wordCount), name).toEqual(Array(padding).fill(CANARY));
                return [name, words.slice(padding, padding + wordCount)] as const;
              })
            )
          );
        },
        destroy: () => compiled.destroy()
      };
    },
    destroy() {
      for (const {buffer} of inputs.values()) buffer.destroy();
      for (const {buffer} of outputs.values()) buffer.destroy();
    }
  };
}

function expectLineage(
  actual: Record<string, number[]>,
  reference: ReturnType<typeof referenceLineage>,
  capacity: number,
  approximation: number,
  confidenceTolerance = 0
): void {
  const {objectIds, history, events} = reference;
  const count = Math.min(events.length, capacity);
  const overflow = Number(events.length > capacity);
  const invalidCount = history.filter(row => row.validity === 0).length;
  expect(actual['objectIds']).toEqual(objectIds);
  expect(actual['history-objectIds']).toEqual(history.map(row => row.object));
  expect(actual['history-observationRows']).toEqual(history.map(row => row.observation));
  expect(actual['history-epochs']).toEqual(history.map(row => row.epoch));
  expect(actual['history-validity']).toEqual(history.map(row => row.validity));
  // Exact f32 inputs are copied bit-for-bit, and NaNs are expected only on explicitly invalid rows.
  expect(actual['history-geometryMetrics']).toEqual(
    history.flatMap(row => [row.area, row.perimeter])
  );
  expect(actual['count']).toEqual([count]);
  expect(actual['requiredCount']).toEqual([events.length]);
  expect(actual['overflow']).toEqual([overflow]);
  expect(actual['complete']).toEqual([Number(overflow === 0 && invalidCount === 0)]);
  expect(actual['inputIncomplete']).toEqual([0]);
  expect(actual['invalidCount']).toEqual([invalidCount]);
  expect(actual['approximation']).toEqual([approximation]);
  for (const [column, name] of [
    'epochs',
    'eventTypes',
    'sourceObservationRows',
    'destinationObservationRows',
    'confidence'
  ].entries()) {
    const values = actual[`events-${name}`];
    const expected = events.slice(0, count).map(row => row[column]);
    if (name === 'confidence') {
      for (const [index, confidence] of expected.entries()) {
        expect(Number.isFinite(values[index])).toBe(true);
        expect(Math.abs(values[index] - confidence)).toBeLessThanOrEqual(confidenceTolerance);
      }
    } else {
      expect(values.slice(0, count)).toEqual(expected);
    }
    expect(values.slice(count)).toEqual(Array(capacity - count).fill(CANARY));
  }
}

it('chains all six event types and compares the deterministic prefix through overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const capacity of [24, 14, 0]) {
    const harness = createHarness(device, {
      'transition-2-parameters': getGPUFeatureConflationParameterValues({minimumGroupIoU: 0.125}),
      'transition-2-scores': Float32Array.of(0.75, 0.625, 0.375)
    });
    try {
      harness.graph.add(
        new GPUObjectLineage(createLineageProps(harness.input, harness.output, capacity))
      );
      const compiled = harness.compile();
      try {
        const actual = await compiled.run();
        expectLineage(actual, referenceLineage(METRICS, LINKS), capacity, 1);
        if (capacity === 24) {
          // The fourth candidate in epoch three has IoU 0.234375 and shares a component
          // by transitivity. The live cutoff 0.25 excludes the edge from row 10 to row 13.
          expect(actual['events-sourceObservationRows'].slice(13, 17)).toEqual([9, 9, 9, 10]);
          expect(actual['events-destinationObservationRows'].slice(13, 17)).toEqual([
            12, 12, 13, 12
          ]);
        }
      } finally {
        compiled.destroy();
      }
    } finally {
      harness.destroy();
    }
  }
});

it('rewrites status, identities and history after invalid metrics or an uncertified transition', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    harness.graph.add(new GPUObjectLineage(createLineageProps(harness.input, harness.output)));
    const compiled = harness.compile();
    try {
      const expected = referenceLineage(METRICS, LINKS);
      const valid = await compiled.run();
      expectLineage(valid, expected, 24, 1);

      const damaged: ReferenceMetrics = [
        METRICS[0],
        [
          [1, 4],
          [5, 10],
          [NaN, 8],
          [9, 12],
          [6, 10]
        ],
        METRICS[2],
        METRICS[3]
      ];
      harness.write('epoch-1-areas', new Float32Array([1, 5, NaN, 9, 6]));
      expectLineage(await compiled.run(), referenceLineage(damaged, LINKS), 24, 1);

      harness.write('transition-1-complete', Uint32Array.of(0));
      const incomplete = await compiled.run();
      expect(incomplete['inputIncomplete']).toEqual([1]);
      expect(incomplete['count']).toEqual([0]);
      expect(incomplete['requiredCount']).toEqual([0]);
      expect(incomplete['overflow']).toEqual([0]);
      expect(incomplete['complete']).toEqual([0]);
      expect(incomplete['invalidCount']).toEqual([1]);
      expect(incomplete['approximation']).toEqual([1]);
      expect(incomplete['objectIds']).toEqual(Array(15).fill(NO_ROW));
      expect(incomplete['history-objectIds']).toEqual(Array(15).fill(NO_ROW));
      expect(incomplete['history-validity']).toEqual(Array(15).fill(0));
      expect(incomplete['history-geometryMetrics']).toEqual(Array(30).fill(NaN));
      expect(incomplete['history-observationRows']).toEqual(
        Array.from({length: 15}, (_, row) => row)
      );
      expect(incomplete['events-eventTypes']).toEqual(valid['events-eventTypes']);

      harness.write('transition-1-complete', Uint32Array.of(1));
      harness.write('epoch-1-areas', new Float32Array([1, 5, 3, 9, 6]));
      harness.write('transition-0-rightRows', Uint32Array.of(NO_ROW, 2, 4, 0, 0, 4, NO_ROW));
      const malformed = await compiled.run();
      expect(malformed['inputIncomplete']).toEqual([1]);
      expect(malformed['count']).toEqual([0]);
      expect(malformed['invalidCount']).toEqual([0]);

      harness.write('transition-0-rightRows', Uint32Array.of(1, 2, 4, 0, 0, 4, NO_ROW));
      expectLineage(await compiled.run(), expected, 24, 1);

      // Change only the IoU of a true split edge, then of an incidental candidate.
      for (const [pairIndex, overlap, originalOverlap] of [
        [0, 2, 0.5],
        [2, -0.25, 0.125]
      ]) {
        harness.write('transition-0-scores', Float32Array.of(overlap), pairIndex * 3);
        const impossible = await compiled.run();
        expect(impossible['inputIncomplete']).toEqual([1]);
        expect(impossible['count']).toEqual([0]);
        expect(impossible['requiredCount']).toEqual([0]);
        expect(impossible['complete']).toEqual([0]);
        expect(impossible['events-eventTypes']).toEqual(valid['events-eventTypes']);
        harness.write('transition-0-scores', Float32Array.of(originalOverlap), pairIndex * 3);
      }
      expectLineage(await compiled.run(), expected, 24, 1);
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

function addConflation(
  harness: ReturnType<typeof createHarness>,
  index: number,
  left: readonly Feature[],
  right: readonly Feature[],
  settings: GPUFeatureConflationParameters,
  readbacks: readonly string[] = []
): GPUObjectLineageTransition {
  const id = `conflation-${index}`;
  const parameterValues = getGPUFeatureConflationParameterValues(settings);
  const parameters = harness.input(
    `${id}-parameters`,
    'float32',
    parameterValues.length,
    parameterValues
  );
  const props = createConflationProps(
    left,
    right,
    8,
    (name, format, length, values) => harness.input(`${id}-${name}`, format, length, values),
    (name, format, length) =>
      readbacks.includes(name)
        ? harness.output(`${id}-${name}`, format, length)
        : createTransientView(harness.graph, `${id}-${name}`, format, length),
    () => parameters
  );
  harness.graph.add(new GPUFeatureConflation({...props, id, maximumVerticesPerFeature: 6}));
  return {parameters, conflation: props.output};
}

const CONFLATION_SCENES: readonly {
  name: string;
  geometries: readonly (readonly Feature[])[];
  metrics: ReferenceMetrics;
  links: readonly (readonly ReferenceLink[])[];
}[] = [
  {
    name: 'a split and remerge',
    geometries: [
      [building(0, 0, 4, 2)],
      [building(0, 0, 2, 2), building(2, 0, 4, 2)],
      [building(0, 0, 4, 2)]
    ],
    metrics: [
      [[8, 12]],
      [
        [4, 8],
        [4, 8]
      ],
      [[8, 12]]
    ],
    // Each intersection covers one half of the unsplit rectangle.
    links: [
      [
        [0, 0, 0.5],
        [0, 1, 0.5]
      ],
      [
        [0, 0, 0.5],
        [1, 0, 0.5]
      ]
    ]
  },
  {
    name: 'identical geometry reappearing after an empty epoch',
    geometries: [[building(0, 0, 2, 1)], [], [building(0, 0, 2, 1)]],
    metrics: [[[2, 6]], [], [[2, 6]]],
    links: [[], []]
  }
];

it.each(CONFLATION_SCENES)('consumes real conflation results for $name', async ({
  geometries,
  metrics,
  links
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const transitions = geometries
      .slice(1)
      .map((right, index) =>
        addConflation(harness, index, geometries[index], right, {searchDistance: 0})
      );
    harness.graph.add(
      new GPUObjectLineage({
        epochs: createEpochs(metrics, harness.input),
        transitions,
        output: createLineageOutput(metrics.flat().length, 8, harness.output)
      })
    );
    const compiled = harness.compile();
    try {
      // Allow 1e-6 absolute IoU error from the geometry kernels.
      expectLineage(await compiled.run(), referenceLineage(metrics, links), 8, 1, 1e-6);
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('withholds absence claims when a real mutual match conflicts with an overlap split', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const left = [building(0, 0, 100, 2), building(0, 3, 50, 5)];
    const right = [building(0, 0, 50, 2), building(50, 0, 100, 2)];
    const transition = addConflation(
      harness,
      0,
      left,
      right,
      {searchDistance: 2, distanceScale: 10},
      ['complete', 'left-matchRows', 'right-matchRows', 'left-componentRows', 'right-componentRows']
    );
    harness.graph.add(
      new GPUObjectLineage({
        epochs: createEpochs(
          [
            [
              [200, 204],
              [100, 104]
            ],
            [
              [100, 104],
              [100, 104]
            ]
          ],
          harness.input
        ),
        transitions: [transition],
        output: createLineageOutput(4, 8, harness.output)
      })
    );
    const compiled = harness.compile();
    try {
      const actual = await compiled.run();
      // The larger rectangle overlaps each child at IoU 1/2. Its score for X is
      // 0.35 (IoU, orientation and area ratio). B→X has IoU 0, equal area and
      // orientation, and both distances are 3, giving 0.53. X and B choose each other.
      expect(actual['conflation-0-complete']).toEqual([1]);
      expect(actual['conflation-0-left-matchRows']).toEqual([NO_ROW, 0]);
      expect(actual['conflation-0-right-matchRows']).toEqual([1, NO_ROW]);
      expect(actual['conflation-0-left-componentRows']).toEqual([0, NO_ROW]);
      expect(actual['conflation-0-right-componentRows']).toEqual([0, 0]);
      expect(actual['inputIncomplete']).toEqual([1]);
      expect(actual['complete']).toEqual([0]);
      expect(actual['count']).toEqual([0]);
      expect(actual['requiredCount']).toEqual([0]);
      expect(actual['objectIds']).toEqual(Array(4).fill(NO_ROW));
      expect(actual['events-eventTypes']).toEqual(Array(8).fill(CANARY));
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('invalidates a negative subnormal area and accepts both signed zeros', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const areaBits = Uint32Array.of(0x80000001, 0x80000000, 0);
    const areaValues = new Float32Array(areaBits.buffer);
    const metrics: ReferenceMetrics = [Array.from(areaValues, area => [area, 1] as const)];
    const epoch = {
      areas: harness.input('subnormal-areas', 'float32', 3, areaBits),
      lengths: harness.input('unit-perimeters', 'float32', 3, Float32Array.of(1, 1, 1))
    };
    harness.graph.add(
      new GPUObjectLineage({
        epochs: [epoch],
        transitions: [],
        output: createLineageOutput(3, 3, harness.output)
      })
    );
    const compiled = harness.compile();
    try {
      const actual = await compiled.run();
      expectLineage(actual, referenceLineage(metrics, []), 3, 0);
      expect(actual['history-validity']).toEqual([0, 1, 1]);
      expect(actual['events-eventTypes']).toEqual(Array(3).fill(EVENT.appear));
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('publishes an exact empty result for an empty first and only epoch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    harness.graph.add(
      new GPUObjectLineage({
        epochs: createEpochs([[]], harness.input),
        transitions: [],
        output: createLineageOutput(0, 3, harness.output)
      })
    );
    const compiled = harness.compile();
    try {
      expectLineage(await compiled.run(), referenceLineage([[]], []), 3, 0);
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});
