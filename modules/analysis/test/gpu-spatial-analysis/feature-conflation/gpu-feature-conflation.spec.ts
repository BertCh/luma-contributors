// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUFeatureConflation,
  GPU_FEATURE_CONFLATION_CHANGE as CHANGE,
  GPU_FEATURE_CONFLATION_NO_ROW as NO_ROW,
  GPU_FEATURE_CONFLATION_PARAMETER_LENGTH,
  getGPUFeatureConflationParameterValues,
  type GPUFeatureConflationParameters
} from '../../../src/gpu-spatial-analysis/feature-conflation/index';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createConflationProps, type ConflationTestFormat} from './feature-conflation-fixture';
import {
  building,
  rectangle,
  referenceConflation,
  type Feature
} from './feature-conflation-reference';
import {
  ALIGNED_WIDTH_PAIR,
  anisotropyScene,
  BOUNDARY_DEVIATION_PAIR,
  CENTROID_CANCELLATION_PAIR,
  CHANGE_SCENE,
  CHAIN_SCENE,
  GEOMETRY_SCENE,
  NEXT_FLOAT_ABOVE_HALF,
  ONE_THIRD_SPLIT_SCENE,
  PACKED_SPLIT_SCENE,
  ROUNDS_TO_HALF,
  THIN_RING_ROTATIONS,
  TIE_SCENE
} from './feature-conflation-scenes';

const COMPONENT_COUNT: Record<ConflationTestFormat, number> = {
  uint32: 1,
  float32: 1,
  float32x2: 2,
  float32x3: 3,
  float32x4: 4
};

const BUFFER_CANARY = 99;

function createConflationGraph(
  device: Device,
  {left, right}: {left: readonly Feature[]; right: readonly Feature[]},
  {capacity = 16, maximumIterations = 32, maximumVerticesPerFeature = 64} = {}
) {
  const graph = new GPUCommandGraph(device);
  const inputs = new Map<string, Buffer>();
  const outputs = new Map<
    string,
    {buffer: Buffer; length: number; padding: number; integer: boolean}
  >();
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_FEATURE_CONFLATION_PARAMETER_LENGTH
  });
  const props = createConflationProps(
    left,
    right,
    capacity,
    (name, format, length, values) => {
      const buffer = values.length
        ? createInputBuffer(device, values)
        : createOutputBuffer(device, COMPONENT_COUNT[format]);
      inputs.set(name, buffer);
      return importGraphBuffer(graph, name, buffer, format, length);
    },
    (name, format, length) => {
      const padding = COMPONENT_COUNT[format];
      const elementCount = length * padding;
      const buffer = createOutputBuffer(device, elementCount + 2 * padding);
      const values =
        format === 'uint32'
          ? new Uint32Array(elementCount + 2 * padding)
          : new Float32Array(elementCount + 2 * padding);
      // Sentinel rows surround, and are outside, the declared output view.
      values.fill(BUFFER_CANARY);
      buffer.write(values);
      outputs.set(name, {buffer, length: elementCount, padding, integer: format === 'uint32'});
      const storage = importGraphBuffer(graph, name, buffer, format);
      return graph.createDataView(storage.buffer, {format, length, byteOffset: padding * 4});
    },
    () => parameters.importToGraph(graph)
  );
  graph.add(new GPUFeatureConflation({...props, maximumIterations, maximumVerticesPerFeature}));
  const compiled = graph.compile();
  return {
    async run(values: GPUFeatureConflationParameters | Float32Array = {}) {
      parameters.write(
        values instanceof Float32Array ? values : getGPUFeatureConflationParameterValues(values)
      );
      submitGraph(device, compiled, undefined);
      return Object.fromEntries(
        await Promise.all(
          [...outputs].map(async ([name, {buffer, length, padding, integer}]) => {
            const physical = await (integer ? readUint32(buffer) : readFloat32(buffer));
            const canaries = Array(padding).fill(BUFFER_CANARY);
            expect(physical.slice(0, padding), `${name} leading canary`).toEqual(canaries);
            expect(physical.slice(padding + length), `${name} trailing canary`).toEqual(canaries);
            return [name, physical.slice(padding, padding + length)] as const;
          })
        )
      );
    },
    writeOffsets(name: string, values: Uint32Array) {
      inputs.get(name)!.write(values);
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      for (const buffer of inputs.values()) buffer.destroy();
      for (const {buffer} of outputs.values()) buffer.destroy();
    }
  };
}

function expectMatchesReference(
  actual: Record<string, number[]>,
  expected: ReturnType<typeof referenceConflation>
) {
  const pairCount = expected.pairs.length;
  expect(actual['count']).toEqual([pairCount]);
  expect(actual['requiredCount']).toEqual([pairCount]);
  expect(actual['overflow']).toEqual([0]);
  expect(actual['invalidCount']).toEqual([0]);
  expect(actual['unresolvedCount']).toEqual([0]);
  expect(actual['complete']).toEqual([1]);
  expect(actual['approximation']).toEqual([1]);
  expect(actual['converged']).toEqual([1]);
  expect(actual['iterationLimitReached']).toEqual([0]);
  expect(actual['leftRows'].slice(0, pairCount)).toEqual(expected.pairs.map(pair => pair.leftRow));
  expect(actual['rightRows'].slice(0, pairCount)).toEqual(
    expected.pairs.map(pair => pair.rightRow)
  );
  for (const name of ['scores', 'distances'] as const) {
    expected.pairs
      .flatMap(pair => pair[name])
      .forEach((value, index) => {
        const observed = actual[name][index];
        expect(Number.isFinite(observed), `${name} element ${index}`).toBe(true);
        expect(Math.abs(observed - value), `${name} element ${index}`).toBeLessThanOrEqual(
          2e-5 + 1e-5 * Math.abs(value)
        );
      });
  }
  for (const side of ['left', 'right'] as const) {
    expect(actual[`${side}-matchRows`]).toEqual(expected[side].map(row => row.matchRow));
    expect(actual[`${side}-componentRows`]).toEqual(expected[side].map(row => row.componentRow));
    expect(actual[`${side}-changeClasses`]).toEqual(expected[side].map(row => row.changeClass));
    expect(actual[`${side}-validity`]).toEqual(Array(expected[side].length).fill(1));
  }
}

const ROTATION_SCENE = {
  left: [building(0, 0, 4, 1)],
  right: [building(1.5, -1.5, 2.5, 2.5)]
};

it('keeps a thin concave ring valid at every cyclic start', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createConflationGraph(device, {
    left: [[[THIN_RING_ROTATIONS[0]]]],
    right: THIN_RING_ROTATIONS.map(ring => [[ring]])
  });
  try {
    const actual = await fixture.run({searchDistance: 0});
    expect(actual['count']).toEqual([6]);
    expect(actual['invalidCount']).toEqual([0]);
    expect(actual['unresolvedCount']).toEqual([0]);
    expect(actual['right-validity']).toEqual(Array(6).fill(1));
    expect(actual['left-matchRows']).toEqual([0]);
    expect(actual['scores'].slice(0, 18).filter((_, index) => index % 3 === 0)).toEqual(
      Array(6).fill(1)
    );
  } finally {
    fixture.destroy();
  }
});

it.each([
  false,
  true
])('uses accurate centroid distance for assignment with reversed inputs %s', async reverse => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [large, unit] = CENTROID_CANCELLATION_PAIR;
  const [left, right] = reverse ? [[unit], [large]] : [[large], [unit]];
  const fixture = createConflationGraph(device, {left, right});
  try {
    const parameters = {minimumMatchScore: 0.25};
    expectMatchesReference(
      await fixture.run(parameters),
      referenceConflation(left, right, parameters)
    );
  } finally {
    fixture.destroy();
  }
});

it('keeps a half-unit width difference after aligning distant footprints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {left, right, parameters} = ALIGNED_WIDTH_PAIR;
  const fixture = createConflationGraph(device, {left: [left], right: [right]});
  try {
    const actual = await fixture.run(parameters);
    expect(actual['distances'][3]).toBeCloseTo(0.5, 6);
    expect(actual['left-changeClasses']).toEqual([CHANGE.reshaped]);
    expect(actual['right-changeClasses']).toEqual([CHANGE.reshaped]);
  } finally {
    fixture.destroy();
  }
});

it('detects a nonzero near-collinear boundary distance at a zero threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {left, right, parameters, expectedDistance} = BOUNDARY_DEVIATION_PAIR;
  const fixture = createConflationGraph(device, {left: [left], right: [right]});
  try {
    const actual = await fixture.run(parameters);
    expect(actual['scores'][0]).toBeGreaterThan(0.98);
    expect(actual['distances'][0]).toBeGreaterThan(0);
    expect(actual['distances'][0]).toBeCloseTo(expectedDistance, 9);
    expect(actual['left-changeClasses']).toEqual([CHANGE.reshaped]);
    expect(actual['right-changeClasses']).toEqual([CHANGE.reshaped]);
  } finally {
    fixture.destroy();
  }
});

it('agrees with the oracle on split edges at packed one-third IoU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {left, right} = ONE_THIRD_SPLIT_SCENE;
  const fixture = createConflationGraph(device, {left, right});
  try {
    const parameters = {minimumGroupIoU: 1 / 3, searchDistance: 0};
    expectMatchesReference(
      await fixture.run(parameters),
      referenceConflation(left, right, parameters)
    );
  } finally {
    fixture.destroy();
  }
});

it.each([
  ['all change classes', CHANGE_SCENE],
  ['concavity, holes, multipolygons and slanted edges', GEOMETRY_SCENE],
  ['exact ties and near ties', TIE_SCENE],
  ['bilateral ties', {left: TIE_SCENE.right.slice(0, 2), right: TIE_SCENE.left.slice(0, 1)}],
  ['orthogonal principal axes', ROTATION_SCENE],
  ['an empty baseline', {left: [], right: [building(0, 0, 2, 1)]}],
  ['an empty revision', {left: [building(0, 0, 2, 1)], right: []}],
  ['two empty layers', {left: [], right: []}]
] as const)('agrees with the float64 oracle for %s', async (_name, scene) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createConflationGraph(device, scene);
  try {
    const expected = referenceConflation(scene.left, scene.right);
    const actual = await fixture.run();
    expectMatchesReference(actual, expected);
    if (scene.left.length === 0 || scene.right.length === 0) {
      expect(actual['iterationCount']).toEqual([0]);
    } else {
      expect(actual['iterationCount'][0]).toBeLessThanOrEqual(32);
    }
  } finally {
    fixture.destroy();
  }
});

it('reports the exact overflowing pair requirement and clears stale statuses and rows on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    left: [building(0, 0, 2, 1), building(10, 0, 12, 1)],
    right: [building(0, 0, 2, 1), building(4, 0, 6, 1), building(10, 0, 12, 1)]
  };
  const fixture = createConflationGraph(device, scene, {capacity: 2});
  try {
    expectMatchesReference(
      await fixture.run({searchDistance: 0}),
      referenceConflation(scene.left, scene.right, {searchDistance: 0})
    );
    const overflow = await fixture.run({searchDistance: 20});
    expect(overflow['count']).toEqual([2]);
    expect(overflow['requiredCount']).toEqual([6]);
    expect(overflow['overflow']).toEqual([1]);
    expect(overflow['leftRows']).toEqual([0, 0]);
    expect(overflow['rightRows']).toEqual([0, 1]);
    expect(overflow['left-validity']).toEqual([0, 0]);
    expect(overflow['right-changeClasses']).toEqual([NO_ROW, NO_ROW, NO_ROW]);
    expect(overflow['complete']).toEqual([0]);
    expectMatchesReference(
      await fixture.run({searchDistance: 0}),
      referenceConflation(scene.left, scene.right, {searchDistance: 0})
    );
    const invalid = getGPUFeatureConflationParameterValues({searchDistance: 20});
    invalid[1] = 0;
    const rejected = await fixture.run(invalid);
    expect(rejected['unresolvedCount']).toEqual([2]);
    expect(rejected['scores'].every(Number.isNaN)).toBe(true);
    expect(rejected['complete']).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('checks the final edge state at zero budget and solves a long chain within the default budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bounded = createConflationGraph(device, CHAIN_SCENE, {maximumIterations: 1});
  const zero = createConflationGraph(device, CHAIN_SCENE, {maximumIterations: 0});
  const longChain = {
    left: Array.from({length: 48}, (_, row) => building(2 * row, 0, 2 * row + 2, 1)),
    right: Array.from({length: 48}, (_, row) => building(2 * row + 1, 0, 2 * row + 3, 1))
  };
  const complete = createConflationGraph(device, longChain, {capacity: 128});
  try {
    const parameters = {searchDistance: 0};
    const result = await bounded.run(parameters);
    expect(result['count']).toEqual([5]);
    expect(result['left-validity']).toEqual([1, 1, 1]);
    expect(result['iterationCount']).toEqual([1]);
    expect([0, 1]).toContain(result['converged'][0]);
    expect(result['complete']).toEqual(result['converged']);
    expect(result['iterationLimitReached']).toEqual([1 - result['converged'][0]]);

    const noRounds = await zero.run(parameters);
    expect(noRounds['iterationCount']).toEqual([0]);
    expect(noRounds['converged']).toEqual([0]);
    expect(noRounds['iterationLimitReached']).toEqual([1]);
    expect(noRounds['complete']).toEqual([0]);
    expect(noRounds['left-componentRows']).toEqual([NO_ROW, NO_ROW, NO_ROW]);
    expect(noRounds['right-componentRows']).toEqual([NO_ROW, NO_ROW, NO_ROW]);
    const noEdges = await zero.run({...parameters, minimumGroupIoU: 1});
    expect(noEdges['iterationCount']).toEqual([0]);
    expect(noEdges['converged']).toEqual([1]);
    expect(noEdges['iterationLimitReached']).toEqual([0]);
    expect(noEdges['complete']).toEqual([1]);

    const expected = referenceConflation(longChain.left, longChain.right, parameters);
    expect(expected.maximumLabelDistance).toBe(95);
    const converged = await complete.run(parameters);
    expectMatchesReference(converged, expected);
    expect(converged['iterationCount'][0]).toBeGreaterThan(0);
    expect(converged['iterationCount'][0]).toBeLessThanOrEqual(32);
    expect(converged['left-componentRows']).toEqual(Array(48).fill(0));
    expect(converged['right-componentRows']).toEqual(Array(48).fill(0));
  } finally {
    complete.destroy();
    zero.destroy();
    bounded.destroy();
  }
});

it('excludes invalid and overlong input features before indexing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    left: [
      building(0, 0, 2, 1),
      [
        [
          [
            [4, 0],
            [5, 0],
            [6, 0]
          ]
        ]
      ] as Feature
    ],
    right: [
      building(0, 0, 2, 1),
      [
        [
          [
            [4, 0],
            [6, 0],
            [6, 1],
            [5, 2],
            [4, 1]
          ]
        ]
      ] as Feature
    ]
  };
  const fixture = createConflationGraph(device, scene, {maximumVerticesPerFeature: 4});
  try {
    const actual = await fixture.run();
    expect(actual['requiredCount']).toEqual([1]);
    expect(actual['invalidCount']).toEqual([2]);
    expect(actual['left-changeClasses']).toEqual([CHANGE.unchanged, NO_ROW]);
    expect(actual['right-changeClasses']).toEqual([CHANGE.unchanged, NO_ROW]);
    expect(actual['left-validity']).toEqual([1, 0]);
    expect(actual['right-validity']).toEqual([1, 0]);
    expect(actual['complete']).toEqual([0]);
    fixture.writeOffsets('right-ring-offsets', Uint32Array.from([0, 0xffffffff, 9]));
    const malformed = await fixture.run();
    expect(malformed['requiredCount']).toEqual([0]);
    expect(malformed['invalidCount']).toEqual([3]);
    expect(malformed['left-changeClasses']).toEqual([CHANGE.removed, NO_ROW]);
    expect(malformed['right-validity']).toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  false,
  true
])('retains the unit-square overlap in a wide multipolygon with reversed part order %s', async reverse => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const distant = 2 ** 26;
  const unit = rectangle(0, 0, 1, 1);
  const parts = [[rectangle(distant, 0, distant + 8, 1 / 8)], [unit]];
  const fixture = createConflationGraph(device, {
    left: [reverse ? [...parts].reverse() : parts],
    right: [[[unit]]]
  });
  try {
    const actual = await fixture.run({searchDistance: 0});
    expect(actual['requiredCount']).toEqual([1]);
    expect(actual['scores'][0]).toBeCloseTo(0.5, 6);
    expect(actual['left-componentRows']).toEqual([0]);
    expect(actual['right-componentRows']).toEqual([0]);
    expect(actual['invalidCount']).toEqual([0]);
    expect(actual['unresolvedCount']).toEqual([0]);
    expect(actual['complete']).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('counts only exact box-gap candidates and keeps a rounded-out leaf from taking the only slot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const left = [building(499999, 0, 500000, 1)];
  const separated = building(500000.03125, 0, 500001, 1);
  const fixture = createConflationGraph(device, {left, right: [separated]}, {capacity: 1});
  const crowded = createConflationGraph(device, {left, right: [separated, left[0]]}, {capacity: 1});
  try {
    const gap = 0.03125;
    for (const searchDistance of [0.02, gap - 2 ** -29]) {
      const below = await fixture.run({searchDistance});
      expect(below['requiredCount']).toEqual([0]);
      expect(below['count']).toEqual([0]);
      expect(below['complete']).toEqual([1]);
    }
    const equal = await fixture.run({searchDistance: gap});
    expect(equal['requiredCount']).toEqual([1]);
    expect(equal['rightRows'].slice(0, 1)).toEqual([0]);
    expect(equal['complete']).toEqual([1]);

    const winner = await crowded.run({searchDistance: 0.02});
    expect(winner['requiredCount']).toEqual([1]);
    expect(winner['rightRows'].slice(0, 1)).toEqual([1]);
    expect(winner['overflow']).toEqual([0]);
    expect(winner['complete']).toEqual([1]);
    const overflow = await crowded.run({searchDistance: gap});
    expect(overflow['requiredCount']).toEqual([2]);
    expect(overflow['rightRows'].slice(0, 1)).toEqual([0]);
    expect(overflow['overflow']).toEqual([1]);
  } finally {
    crowded.destroy();
    fixture.destroy();
  }
});

it('rejects hidden and inherited status views while leaving an initialized destination intact', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffer = createOutputBuffer(device, 1);
  const sentinel = 0xdecafbad;
  try {
    buffer.write(Uint32Array.of(sentinel));
    const destination = importGraphBuffer(graph, 'status-sentinel', buffer, 'uint32', 1);
    const view = <Format extends ConflationTestFormat>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const props = createConflationProps(
      PACKED_SPLIT_SCENE.left,
      PACKED_SPLIT_SCENE.right,
      2,
      view,
      view
    );
    const hidden = Object.defineProperty({...props.output.status}, 'uncertainCount', {
      value: destination
    });
    const inherited = Object.assign(
      Object.create({uncertainCount: destination}),
      props.output.status
    );
    for (const status of [hidden, inherited]) {
      expect(() => new GPUFeatureConflation({...props, output: {...props.output, status}})).toThrow(
        /GPUFeatureConflation output.status.uncertainCount has no writer/
      );
    }
    expect(await readUint32(buffer)).toEqual([sentinel]);
  } finally {
    buffer.destroy();
  }
});

it('preserves axis separation and combined similarity under a common rotation near isotropy', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const original = createConflationGraph(device, anisotropyScene(0));
  const rotated = createConflationGraph(device, anisotropyScene(Math.PI / 8));
  try {
    const first = await original.run();
    const second = await rotated.run();
    expect(first['count']).toEqual([1]);
    expect(second['count']).toEqual([1]);
    expect(first['complete']).toEqual([1]);
    expect(second['complete']).toEqual([1]);
    expect(first['distances'][2]).toBeCloseTo(Math.PI / 2, 5);
    // Packing and float32 moments can perturb the axis of a nearly square polygon.
    expect(Math.abs(second['distances'][2] - Math.PI / 2)).toBeLessThan(0.025);
    expect(Math.abs(second['scores'][2] - first['scores'][2])).toBeLessThan(0.002);
  } finally {
    rotated.destroy();
    original.destroy();
  }
});

it('finds the same centroid and score for tiny identical squares with different starting vertices', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const side = 2 ** -54;
  const square = rectangle(0, 0, side, side);
  const shiftedStart = [...square.slice(1), square[0]];
  const fixture = createConflationGraph(device, {left: [[[square]]], right: [[[shiftedStart]]]});
  try {
    const actual = await fixture.run({searchDistance: 0, distanceScale: side});
    expect(actual['count']).toEqual([1]);
    expect(actual['complete']).toEqual([1]);
    expect(actual['invalidCount']).toEqual([0]);
    expect(actual['distances'][1] / side).toBeCloseTo(0, 5);
    expect(actual['scores'][2]).toBeCloseTo(1, 6);
    expect(actual['left-changeClasses']).toEqual([CHANGE.unchanged]);
  } finally {
    fixture.destroy();
  }
});

it('measures a narrow integer triangle whose separately rounded determinant products coincide', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const triangle: Feature = [
    [
      [
        [0, 0],
        [8192, 8191],
        [8193, 8192]
      ]
    ]
  ];
  const fixture = createConflationGraph(device, {left: [triangle], right: [triangle]});
  try {
    const actual = await fixture.run({searchDistance: 0});
    expect(actual['count']).toEqual([1]);
    expect(actual['invalidCount']).toEqual([0]);
    expect(actual['unresolvedCount']).toEqual([0]);
    expect(actual['complete']).toEqual([1]);
    expect(actual['scores'][0]).toBeCloseTo(1, 6);
    expect(actual['left-changeClasses']).toEqual([CHANGE.unchanged]);
    expect(actual['right-changeClasses']).toEqual([CHANGE.unchanged]);
  } finally {
    fixture.destroy();
  }
});

it('includes both split edges at the packed half threshold and removes both on replay one ULP higher', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createConflationGraph(device, PACKED_SPLIT_SCENE);
  try {
    const parameters = {minimumGroupIoU: ROUNDS_TO_HALF};
    const split = await fixture.run(parameters);
    expectMatchesReference(
      split,
      referenceConflation(PACKED_SPLIT_SCENE.left, PACKED_SPLIT_SCENE.right, parameters)
    );
    expect([split['scores'][0], split['scores'][3]]).toEqual([0.5, 0.5]);
    expect(split['left-changeClasses']).toEqual([CHANGE.split]);
    expect(split['right-changeClasses']).toEqual([CHANGE.split, CHANGE.split]);
    expect(split['right-componentRows']).toEqual([0, 0]);

    const higher = {minimumGroupIoU: NEXT_FLOAT_ABOVE_HALF};
    const separated = await fixture.run(higher);
    expectMatchesReference(
      separated,
      referenceConflation(PACKED_SPLIT_SCENE.left, PACKED_SPLIT_SCENE.right, higher)
    );
    expect(separated['left-componentRows']).toEqual([NO_ROW]);
    expect(separated['right-componentRows']).toEqual([NO_ROW, NO_ROW]);
  } finally {
    fixture.destroy();
  }
});
