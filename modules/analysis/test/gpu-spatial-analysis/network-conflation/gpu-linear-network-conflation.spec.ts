// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPULinearNetworkConflation,
  getGPULinearNetworkConflationParameterValues,
  type GPULinearNetworkConflationParameters
} from '../../../src/gpu-spatial-analysis/network-conflation/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {SOURCE_ROADS, TARGET_ROADS} from './network-conflation-fixtures';
import {conflateOnCPU, NO_MATCH, packNetwork, type Network} from './network-conflation-oracle';

type Format = 'float32' | 'float32x2' | 'uint32';

function createFixture(
  device: Device,
  source: Network,
  target: Network,
  sourceValues: Float32Array | Uint32Array,
  candidateCapacity: number,
  pairCapacity: number
) {
  const graph = new GPUCommandGraph(device, {id: 'linear-network-conflation-test'});
  const buffers: Buffer[] = [];
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: 3
  });
  const getParameterValues = (options: GPULinearNetworkConflationParameters | Float32Array) =>
    options instanceof Float32Array
      ? options
      : getGPULinearNetworkConflationParameterValues(options);
  const addInput = <ColumnFormat extends Format>(
    name: string,
    format: ColumnFormat,
    data: Float32Array | Uint32Array,
    rows: number
  ) => {
    const buffer = createInputBuffer(device, data.length ? data : new Float32Array(2));
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, rows)};
  };
  const addOutput = <ColumnFormat extends Format>(
    name: string,
    format: ColumnFormat,
    rows: number
  ) => {
    const buffer = createOutputBuffer(device, rows * (format === 'float32x2' ? 2 : 1));
    buffers.push(buffer);
    const read = format === 'uint32' ? readUint32 : readFloat32;
    return {
      view: importGraphBuffer(graph, name, buffer, format, rows),
      read: () => (rows > 0 ? read(buffer) : Promise.resolve([]))
    };
  };

  try {
    const sourceGeometry = packNetwork(source);
    const targetGeometry = packNetwork(target);
    const sourcePositions = addInput(
      'source-positions',
      'float32x2',
      sourceGeometry.positions,
      sourceGeometry.positions.length / 2
    );
    const sourceOffsets = addInput(
      'source-offsets',
      'uint32',
      sourceGeometry.lineOffsets,
      sourceGeometry.lineOffsets.length
    );
    const targetPositions = addInput(
      'target-positions',
      'float32x2',
      targetGeometry.positions,
      targetGeometry.positions.length / 2
    );
    const targetOffsets = addInput(
      'target-offsets',
      'uint32',
      targetGeometry.lineOffsets,
      targetGeometry.lineOffsets.length
    );
    const attributeFormat = sourceValues instanceof Float32Array ? 'float32' : 'uint32';
    const sourceAttribute = addInput('source-value', attributeFormat, sourceValues, source.length);
    const matchedSourceRows = addOutput('matched-source-rows', 'uint32', target.length);
    const matchedLength = addOutput('matched-length', 'float32', target.length);
    const coveredFraction = addOutput('covered-fraction', 'float32', target.length);
    const matchedSourceInterval = addOutput('source-interval', 'float32x2', target.length);
    const maximumDeviation = addOutput('maximum-deviation', 'float32', target.length);
    const validity = addOutput('validity', 'uint32', target.length);
    const attribute = addOutput('attribute-output', attributeFormat, target.length);
    const candidateOverflow = addOutput('candidate-overflow', 'uint32', 1);
    const requiredCandidateCount = addOutput('candidate-count', 'uint32', 1);
    const invalidCount = addOutput('invalid-count', 'uint32', 1);
    const complete = addOutput('complete', 'uint32', 1);
    const unresolvedCount = addOutput('unresolved-count', 'uint32', 1);
    const pairTargets = addOutput('pair-targets', 'uint32', pairCapacity);
    const pairSources = addOutput('pair-sources', 'uint32', pairCapacity);
    const pairLengths = addOutput('pair-lengths', 'float32', pairCapacity);
    const pairAngles = addOutput('pair-angles', 'float32', pairCapacity);
    const pairDeviations = addOutput('pair-deviations', 'float32', pairCapacity);
    const pairCount = addOutput('pair-count', 'uint32', 1);
    const pairRequiredCount = addOutput('pair-required-count', 'uint32', 1);
    const pairOverflow = addOutput('pair-overflow', 'uint32', 1);

    graph.add(
      new GPULinearNetworkConflation({
        source: {positions: sourcePositions.view, lineOffsets: sourceOffsets.view},
        target: {positions: targetPositions.view, lineOffsets: targetOffsets.view},
        parameters: parameters.importToGraph(graph),
        candidateCapacity,
        sourceAttribute: sourceAttribute.view,
        output: {
          matchedSourceRows: matchedSourceRows.view,
          matchedLength: matchedLength.view,
          coveredFraction: coveredFraction.view,
          matchedSourceInterval: matchedSourceInterval.view,
          maximumDeviation: maximumDeviation.view,
          validity: validity.view,
          attribute: attribute.view,
          status: {
            candidateOverflow: candidateOverflow.view,
            requiredCandidateCount: requiredCandidateCount.view,
            invalidCount: invalidCount.view,
            complete: complete.view,
            unresolvedCount: unresolvedCount.view
          },
          segmentPairs: {
            targetSegmentRows: pairTargets.view,
            sourceSegmentRows: pairSources.view,
            overlapLength: pairLengths.view,
            directionAgreement: pairAngles.view,
            maximumDeviation: pairDeviations.view,
            status: {
              count: pairCount.view,
              requiredCount: pairRequiredCount.view,
              overflow: pairOverflow.view
            }
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      async run(options: GPULinearNetworkConflationParameters | Float32Array) {
        parameters.write(getParameterValues(options));
        submitGraph(device, compiled);
        const [
          sources,
          lengths,
          fractions,
          intervals,
          deviations,
          flags,
          values,
          [candidateLoss],
          [candidateCount],
          [invalid],
          [completed],
          [unresolved],
          pairTargetRows,
          pairSourceRows,
          pairOverlap,
          pairCosine,
          pairDeviation,
          [acceptedCount],
          [requiredPairCount],
          [pairLoss]
        ] = await Promise.all([
          matchedSourceRows.read(),
          matchedLength.read(),
          coveredFraction.read(),
          matchedSourceInterval.read(),
          maximumDeviation.read(),
          validity.read(),
          attribute.read(),
          candidateOverflow.read(),
          requiredCandidateCount.read(),
          invalidCount.read(),
          complete.read(),
          unresolvedCount.read(),
          pairTargets.read(),
          pairSources.read(),
          pairLengths.read(),
          pairAngles.read(),
          pairDeviations.read(),
          pairCount.read(),
          pairRequiredCount.read(),
          pairOverflow.read()
        ]);
        return {
          sources,
          lengths,
          fractions,
          intervals,
          deviations,
          flags,
          values,
          candidateLoss,
          candidateCount,
          invalid,
          completed,
          unresolved,
          acceptedCount,
          requiredPairCount,
          pairLoss,
          pairs: Array.from({length: acceptedCount}, (_, index) => ({
            targetSegmentRow: pairTargetRows[index],
            sourceSegmentRow: pairSourceRows[index],
            overlapLength: pairOverlap[index],
            directionAgreement: pairCosine[index],
            maximumDeviation: pairDeviation[index]
          }))
        };
      },
      reference(options: GPULinearNetworkConflationParameters | Float32Array) {
        return conflateOnCPU(
          sourceGeometry,
          targetGeometry,
          getParameterValues(options),
          candidateCapacity
        );
      },
      writeSourceOffsets(offsets: Uint32Array) {
        sourceOffsets.buffer.write(offsets);
        sourceGeometry.lineOffsets.set(offsets);
      },
      writeSourcePositions(positions: Float32Array) {
        sourcePositions.buffer.write(positions);
        sourceGeometry.positions.set(positions);
      },
      writeTargetPositions(positions: Float32Array) {
        targetPositions.buffer.write(positions);
        targetGeometry.positions.set(positions);
      },
      destroy() {
        compiled.destroy();
        parameters.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

type RunResult = Awaited<ReturnType<ReturnType<typeof createFixture>['run']>>;

/** Float32 result versus a float64 oracle for these fixed road coordinates. */
function expectFloat(actual: number, expected: number, label: string): void {
  if (Number.isNaN(expected)) {
    expect(actual, label).toBeNaN();
  } else {
    expect(Number.isFinite(actual), label).toBe(true);
    expect(Math.abs(actual - expected), label).toBeLessThanOrEqual(2e-5);
  }
}

function expectOracle(
  actual: RunResult,
  expected: ReturnType<typeof conflateOnCPU>,
  sourceValues: Float32Array | Uint32Array,
  pairCapacity: number
): void {
  expect(actual.invalid).toBe(0);
  expect(actual.unresolved).toBe(0);
  expect(actual.candidateCount).toBe(expected.requiredCandidateCount);
  expect(actual.candidateLoss).toBe(expected.candidateOverflow);
  expect(actual.requiredPairCount).toBe(expected.pairs.length);
  expect(actual.acceptedCount).toBe(Math.min(expected.pairs.length, pairCapacity));
  const pairLoss = Number(expected.pairs.length > pairCapacity);
  expect(actual.pairLoss).toBe(pairLoss);
  expect(actual.completed).toBe(Number(expected.candidateOverflow === 0 && pairLoss === 0));
  expect(actual.sources).toEqual(expected.features.map(feature => feature.sourceRow));
  expect(actual.flags).toEqual(expected.features.map(feature => feature.validity));
  for (const [index, feature] of expected.features.entries()) {
    expectFloat(actual.lengths[index], feature.matchedLength, `matched length at ${index}`);
    expectFloat(actual.fractions[index], feature.coveredFraction, `covered fraction at ${index}`);
    expectFloat(
      actual.intervals[2 * index],
      feature.matchedSourceInterval[0],
      `interval start at ${index}`
    );
    expectFloat(
      actual.intervals[2 * index + 1],
      feature.matchedSourceInterval[1],
      `interval end at ${index}`
    );
    expectFloat(actual.deviations[index], feature.maximumDeviation, `deviation at ${index}`);
    const missing = sourceValues instanceof Float32Array ? NaN : NO_MATCH;
    expect(actual.values[index]).toBe(
      feature.sourceRow === NO_MATCH ? missing : sourceValues[feature.sourceRow]
    );
  }
  const pairs = expected.pairs.slice(0, pairCapacity);
  expect(actual.pairs).toHaveLength(pairs.length);
  for (const [index, pair] of pairs.entries()) {
    const row = actual.pairs[index];
    expect(row.targetSegmentRow).toBe(pair.targetSegmentRow);
    expect(row.sourceSegmentRow).toBe(pair.sourceSegmentRow);
    expectFloat(row.overlapLength, pair.overlapLength, `pair length at ${index}`);
    expectFloat(row.maximumDeviation, pair.maximumDeviation, `pair deviation at ${index}`);
    expectFloat(row.directionAgreement, pair.directionAgreement, `pair direction at ${index}`);
  }
}

it('conflates fixed networks and responds to direction and angle changes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = new Uint32Array([9, 21, 30, 41, 53, 62, 0xfffffffe, 81]);
  const fixture = createFixture(device, SOURCE_ROADS, TARGET_ROADS, values, 64, 64);
  try {
    for (const parameters of [
      {bufferDistance: 1},
      {bufferDistance: 1, ignoreDirection: true},
      {bufferDistance: 1, maximumDirectionAngle: 0.2},
      {bufferDistance: 0}
    ]) {
      expectOracle(await fixture.run(parameters), fixture.reference(parameters), values, 64);
    }
    const validParameters = {bufferDistance: 1};
    const expectedValid = fixture.reference(validParameters);
    const expectValidFrame = async () =>
      expectOracle(await fixture.run(validParameters), expectedValid, values, 64);
    const expectInvalidFrame = (actual: RunResult, invalid: number) => {
      const empty = (value: number) => Array(TARGET_ROADS.length).fill(value);
      expect(actual).toEqual({
        sources: empty(NO_MATCH),
        lengths: empty(0),
        fractions: empty(0),
        intervals: Array(2 * TARGET_ROADS.length).fill(NaN),
        deviations: empty(NaN),
        flags: empty(0),
        values: empty(NO_MATCH),
        candidateLoss: 0,
        candidateCount: 0,
        invalid,
        completed: 0,
        unresolved: 0,
        acceptedCount: 0,
        requiredPairCount: 0,
        pairLoss: 0,
        pairs: []
      });
    };
    await expectValidFrame();
    expectInvalidFrame(await fixture.run(new Float32Array([NaN, 1, 0])), 1);

    await expectValidFrame();
    const original = packNetwork(SOURCE_ROADS);
    const invalidOffsets = original.lineOffsets.slice();
    invalidOffsets[1] = 0xffffffff;
    fixture.writeSourceOffsets(invalidOffsets);
    expectInvalidFrame(await fixture.run(validParameters), 2);
    fixture.writeSourceOffsets(original.lineOffsets);

    await expectValidFrame();
    const invalidPositions = original.positions.slice();
    invalidPositions[1] = Infinity;
    fixture.writeSourcePositions(invalidPositions);
    expectInvalidFrame(await fixture.run(validParameters), 1);
    fixture.writeSourcePositions(original.positions);
    await expectValidFrame();
  } finally {
    fixture.destroy();
  }
}, 60000);

it('certifies candidate and pair capacity loss independently and transfers numeric values', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = new Float32Array([-3.25, 2, 3, 4, 5, 6, 7, 8]);
  for (const [candidateCapacity, pairCapacity] of [
    [1, 1],
    [32, 1]
  ]) {
    const fixture = createFixture(
      device,
      SOURCE_ROADS,
      TARGET_ROADS,
      values,
      candidateCapacity,
      pairCapacity
    );
    try {
      expectOracle(
        await fixture.run({bufferDistance: 1}),
        fixture.reference({bufferDistance: 1}),
        values,
        pairCapacity
      );
    } finally {
      fixture.destroy();
    }
  }
}, 60000);

it('publishes missing dense outputs and complete status for an empty source network', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const target: Network = [
    [
      [0, 0],
      [1, 0]
    ]
  ];
  const values = new Float32Array();
  const fixture = createFixture(device, [], target, values, 4, 4);
  try {
    expectOracle(
      await fixture.run({bufferDistance: 1}),
      fixture.reference({bufferDistance: 1}),
      values,
      4
    );
  } finally {
    fixture.destroy();
  }
});

it('retains far-end overlap, unions split intervals, and rejects a cancelled zero-buffer determinant', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source: Network = [
    [
      [-1, -10],
      [0, -10]
    ],
    [
      [-0.75, -20],
      [-0.25, -20]
    ],
    [
      [-1, -20],
      [-0.5, -20],
      [0, -20]
    ],
    [
      [0, 0],
      [16384, 16382]
    ]
  ];
  const target: Network = [
    [
      [-(2 ** 26), -10],
      [0, -10]
    ],
    [
      [-(2 ** 26), -20],
      [0, -20]
    ],
    [
      [8191, 8190],
      [16383, 16381]
    ]
  ];
  const values = new Uint32Array([42, 12, 99, 7]);
  const fixture = createFixture(device, source, target, values, 32, 32);
  try {
    const actual = await fixture.run({bufferDistance: 0});
    expectOracle(actual, fixture.reference({bufferDistance: 0}), values, 32);
    expect(actual.sources).toEqual([0, 2, NO_MATCH]);
    expect(actual.lengths).toEqual([1, 1, 0]);
    expect(actual.intervals.slice(0, 4)).toEqual([0, 1, 0, 1]);
    expect(actual.values).toEqual([42, 99, NO_MATCH]);
  } finally {
    fixture.destroy();
  }
}, 60000);

it('measures pair projection, nearest deviation and flat-ended coverage independently', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const hairpin = [
    [30, 0],
    [40, 0],
    [40, 1],
    [30, 1]
  ] as const;
  const source: Network = [
    [
      [0, 0],
      [10, 0]
    ],
    hairpin,
    [
      [60, 0],
      [70, 2],
      [70, 0],
      [60, 2]
    ],
    [
      [90, 0],
      [100, 0]
    ]
  ];
  const target: Network = [
    [
      [0, 0],
      [4, 3]
    ],
    hairpin,
    [
      [60, 0],
      [70, 0]
    ],
    [
      [99, 0],
      [101, 0]
    ]
  ];
  const values = new Uint32Array([1, 2, 3, 4]);
  const parameters = {bufferDistance: 4, ignoreDirection: true};
  const fixture = createFixture(device, source, target, values, 32, 32);
  try {
    const actual = await fixture.run(parameters);
    expectOracle(actual, fixture.reference(parameters), values, 32);
    expectFloat(actual.pairs[0].overlapLength, 4, 'projected pair length');
    expectFloat(actual.lengths[0], 5, 'covered target arclength');
    expectFloat(actual.fractions[0], 1, 'full target fraction');
    expect(actual.deviations[1]).toBe(0);
    expectFloat(actual.deviations[2], 10 / Math.sqrt(104), 'interior nearest-deviation maximum');
    expectFloat(actual.fractions[3], 0.5, 'flat-ended coverage');
    const unitBuffer = await fixture.run({bufferDistance: 1, ignoreDirection: true});
    expect(unitBuffer.deviations[1]).toBe(0);
    expectFloat(unitBuffer.fractions[3], 0.5, 'flat-ended coverage at unit distance');
  } finally {
    fixture.destroy();
  }
}, 60000);

it('rejects tiny angles at and above the strict threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = [
    [
      [0, 0],
      [1, 0]
    ]
  ] as const;
  const target = [2 ** -29, 2 ** -28, 2 ** -27].map(
    rise =>
      [
        [0, 0],
        [1, rise]
      ] as const
  );
  const values = new Uint32Array([11]);
  const parameters = {bufferDistance: 1, maximumDirectionAngle: Math.atan(2 ** -28)};
  const fixture = createFixture(device, source, target, values, 8, 8);
  try {
    const actual = await fixture.run(parameters);
    expectOracle(actual, fixture.reference(parameters), values, 8);
    expect(actual.sources).toEqual([0, NO_MATCH, NO_MATCH]);
  } finally {
    fixture.destroy();
  }
}, 60000);

it('certifies many disjoint intervals and flags an unresolved dense deviation window', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source: Network = [
    Array.from({length: 34}, (_, index) => [index, 1] as const),
    Array.from({length: 34}, (_, index) => [50 + 10 * (index % 2), 1] as const)
  ];
  const target: Network = [
    [
      [0, 0],
      [33, 0]
    ],
    [
      [50, 0],
      [60, 0]
    ]
  ];
  const values = new Uint32Array([8, 9]);
  const parameters = {bufferDistance: 1, ignoreDirection: true};
  const fixture = createFixture(device, source, target, values, 80, 80);
  try {
    const actual = await fixture.run(parameters);
    expect(actual).toMatchObject({
      sources: [0, 1],
      values: [8, 9],
      flags: [1, 1],
      unresolved: 1,
      completed: 0,
      candidateLoss: 0,
      pairLoss: 0,
      acceptedCount: 66
    });
    expectFloat(actual.lengths[0], 33, 'many adjacent intervals');
    expectFloat(actual.lengths[1], 10, 'dense union remains valid');
    expectFloat(actual.deviations[0], 1, 'disjoint interval deviation');
    expect(actual.deviations[1]).toBeNaN();
  } finally {
    fixture.destroy();
  }
}, 60000);

it.each([0, 1])('samples just outside nearer intervals at distance %s', async nearDistance => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source: Network = [
    [
      [0, 5],
      [10, 5],
      [10, nearDistance],
      [7, nearDistance],
      [7, 20],
      [0, 20],
      [0, nearDistance],
      [3, nearDistance]
    ]
  ];
  const target: Network = [
    [
      [0, 0],
      [10, 0]
    ]
  ];
  const parameters = {bufferDistance: 5, ignoreDirection: true};
  const values = new Uint32Array([11]);
  const fixture = createFixture(device, source, target, values, 8, 8);
  try {
    const actual = await fixture.run(parameters);
    expectOracle(actual, fixture.reference(parameters), values, 8);
    expect(actual).toMatchObject({
      fractions: [1],
      deviations: [5],
      completed: 1,
      unresolved: 0
    });
  } finally {
    fixture.destroy();
  }
}, 60000);

it('excludes exact 45-degree pairs in both direction modes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source: Network = [
    [
      [0, 0],
      [1, 4]
    ]
  ];
  const target: Network = [
    [
      [0, 0],
      [-2, 5]
    ],
    [
      [0, 0],
      [-3, 5]
    ],
    [
      [0, 0],
      [-4, 5]
    ],
    [
      [-3, 5],
      [0, 0]
    ]
  ];
  const values = new Uint32Array([15]);
  const fixture = createFixture(device, source, target, values, 8, 8);
  try {
    for (const ignoreDirection of [false, true]) {
      const parameters = {bufferDistance: 5, ignoreDirection};
      const actual = await fixture.run(parameters);
      expectOracle(actual, fixture.reference(parameters), values, 8);
      expect(actual.sources).toEqual([0, NO_MATCH, NO_MATCH, NO_MATCH]);
      expect(actual.acceptedCount).toBe(1);
    }
    // Dot times tangent equals cross at a non-default angle too.
    const steepLimit = new Float32Array([5, 1.3125, 0]);
    const actual = await fixture.run(steepLimit);
    expectOracle(actual, fixture.reference(steepLimit), values, 8);
    expect(actual.sources).toEqual([0, 0, NO_MATCH, NO_MATCH]);
    expect(actual.acceptedCount).toBe(2);
  } finally {
    fixture.destroy();
  }
}, 60000);

it('keeps the only candidate slot for an in-buffer road at a large coordinate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source: Network = [
    [
      [0, 500000.03125],
      [10, 500000.03125]
    ],
    [
      [0, 500000],
      [10, 500000]
    ]
  ];
  const target: Network = [source[1]];
  const parameters = {bufferDistance: 0.02};
  const values = new Uint32Array([3, 12]);
  const fixture = createFixture(device, source, target, values, 1, 1);
  try {
    const actual = await fixture.run(parameters);
    expectOracle(actual, fixture.reference(parameters), values, 1);
    expect(actual).toMatchObject({
      sources: [1],
      values: [12],
      fractions: [1],
      flags: [1],
      candidateCount: 1,
      candidateLoss: 0,
      completed: 1
    });
    expect(actual.pairs[0].sourceSegmentRow).toBe(2);
  } finally {
    fixture.destroy();
  }
}, 60000);

it('refuses short segments that can underflow when squared', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tooShort: Network = [
    [
      [0, 0],
      [2 ** -80, 0]
    ]
  ];
  const limit: Network = [
    [
      [0, 0],
      [2 ** -63, 0]
    ]
  ];
  const values = new Uint32Array([7]);
  const fixture = createFixture(device, tooShort, tooShort, values, 2, 2);
  try {
    expect(await fixture.run({bufferDistance: 0})).toMatchObject({
      sources: [NO_MATCH],
      fractions: [0],
      intervals: [NaN, NaN],
      flags: [0],
      invalid: 2,
      completed: 0,
      candidateCount: 0
    });
    const supportedPositions = packNetwork(limit).positions;
    fixture.writeSourcePositions(supportedPositions);
    fixture.writeTargetPositions(supportedPositions);
    const supported = await fixture.run({bufferDistance: 0});
    expectOracle(supported, fixture.reference({bufferDistance: 0}), values, 2);
    expect(supported).toMatchObject({
      sources: [0],
      lengths: [2 ** -63],
      fractions: [1],
      intervals: [0, 1],
      flags: [1],
      invalid: 0,
      completed: 1
    });
  } finally {
    fixture.destroy();
  }
}, 60000);

it('compares GPU outputs with the geometry and buffer distance after float32 packing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source: Network = [
    [
      [0, 1],
      [1, 1]
    ],
    [
      [10, 2],
      [11, 2]
    ]
  ];
  const target: Network = [
    [
      [0, 1 + 2 ** -26],
      [1, 1 + 2 ** -26]
    ],
    [
      [10, 1],
      [11, 1]
    ]
  ];
  const values = new Uint32Array([7, 9]);
  const fixture = createFixture(device, source, target, values, 4, 4);
  try {
    for (const [bufferDistance, sources] of [
      [0, [0, NO_MATCH]],
      [1 - 2 ** -26, [0, 1]]
    ] as const) {
      const parameters = {bufferDistance};
      const actual = await fixture.run(parameters);
      expectOracle(actual, fixture.reference(parameters), values, 4);
      expect(actual.sources).toEqual(sources);
    }
  } finally {
    fixture.destroy();
  }
}, 60000);
