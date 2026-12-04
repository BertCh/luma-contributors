// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {
  CLOSEST_APPROACH_SEGMENT_WORDS,
  createClosestApproachRowSkipNode
} from '../../../src/gpu-spatial-analysis/trajectory-encounters/closest-approach-kernels';
import {
  GPUTrajectoryClosestApproach,
  type GPUTrajectoryClosestApproachProps
} from '../../../src/gpu-spatial-analysis/trajectory-encounters/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodePipelineKeys,
  getParsedKernelSources,
  getPrivateMemoryBytes,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {CLOSEST_APPROACH_FIXTURE, computeClosestApproachOracle} from './closest-approach-oracle';
import {getTimestampSourceWGSL} from '../../../src/gpu-spatial-analysis/trajectory-analysis/trajectory-common';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {isClosestApproachInt64Gap} from './closest-approach-gap-oracle';

it('subtracts timestamp ticks without converting milliseconds into seconds', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const timestamps = createTransientView(graph, 'times', 'float32', 2);
    const result = createTransientView(graph, 'difference', 'float32', 1);
    const node = createWGSLKernelNode(graph, {
      id: 'time-unit-probe',
      operation: 'TestTimeUnits',
      invocationCount: 1,
      bindings: [
        {name: 'timestamps', view: timestamps, type: 'f32', access: 'read'},
        {name: 'difference', view: result, type: 'f32', access: 'read_write'}
      ],
      declarations: getTimestampSourceWGSL(false),
      body: 'difference[differenceOffset] = rowTimeDifference(1u, 0u);'
    });
    const memory = createCPUGraphMemory();
    memory.write(timestamps, Float32Array.of(0, 1000));
    executeCommandNodesOnCPU([node], memory);
    expect(memory.readFloat32(result)[0]).toBe(1000);
  } finally {
    device.destroy();
  }
});

let serial = 0;

function createProps(
  graph: GPUCommandGraph,
  trackCount: number,
  overrides: Partial<GPUTrajectoryClosestApproachProps> = {}
): GPUTrajectoryClosestApproachProps {
  const view = <Format extends 'uint32' | 'float32' | 'float32x2' | 'uint32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${serial++}`, format, length);
  const rows = trackCount * 8;
  return {
    positions: view('float32x2', rows),
    timestamps: view('float32', rows),
    trackOffsets: view('uint32', trackCount + 1),
    mask: view('uint32', trackCount),
    distance: view('float32', 1),
    cellSize: 10,
    timeCellSize: 60,
    entryCapacity: 1024,
    hitCapacity: 512,
    output: {
      pairs: {
        ids: view('uint32', 64),
        status: {count: view('uint32', 1), overflow: view('uint32', 1)},
        partners: view('uint32', 64),
        minimumDistances: view('float32', 64),
        closestTimes: view('float32', 64),
        firstTimes: view('float32', 64),
        durations: view('float32', 64)
      },
      status: {entryOverflow: view('uint32', 1), hitOverflow: view('uint32', 1)}
    },
    ...overrides
  };
}

// Lead rule of 2026-12-02 (round 5): an unsupported accessor is ignored without being read, as at
// bed78b077 (roadmap row "Accessor-mutating callers").
it.each([
  'own',
  'inherited'
] as const)('rejects %s complete destinations on both closest-approach status objects', kind => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    for (const pairStatus of [false, true]) {
      const props = createProps(graph, 2, {id: 'closest-status'});
      const status = pairStatus ? props.output.pairs.status : props.output.status;
      const complete = createTransientView(graph, `complete-${pairStatus}`, 'uint32', 1);
      const path = pairStatus ? 'output.pairs.status' : 'output.status';
      if (kind === 'inherited') {
        Object.setPrototypeOf(status, {complete});
      } else {
        Object.assign(status, {complete});
      }
      expect(() => new GPUTrajectoryClosestApproach(props)).toThrow(
        `closest-status ${path}.complete has no writer`
      );
    }
  } finally {
    device.destroy();
  }
});

it('ignores metadata strings on closest-approach status objects', () => {
  const device = createNullWebGPUDevice();
  try {
    const props = createProps(new GPUCommandGraph(device), 2);
    Object.assign(props.output.status, {complete: 'main status label'});
    Object.assign(props.output.pairs.status, {complete: 'pair status label'});
    const {output} = new GPUTrajectoryClosestApproach(props).props;
    expect(output.status.entryOverflow).toBe(props.output.status.entryOverflow);
    expect(output.pairs.status.count).toBe(props.output.pairs.status.count);
    expect(output.status).not.toHaveProperty('complete');
    expect(output.pairs.status).not.toHaveProperty('complete');
  } finally {
    device.destroy();
  }
});

it('reports a missing closest-approach status object at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const props = createProps(new GPUCommandGraph(device), 2, {id: 'closest-required'});
    const {pairs, status} = props.output;
    for (const [path, output] of [
      ['output.pairs.status', {pairs: {...pairs, status: undefined!}, status}],
      ['output.status', {pairs, status: undefined!}]
    ] as const) {
      expect(() => new GPUTrajectoryClosestApproach({...props, output})).toThrow(
        expect.objectContaining({
          name: 'AnalysisValidationError',
          message: expect.stringContaining(`closest-required ${path} `)
        })
      );
    }
  } finally {
    device.destroy();
  }
});

it.each([
  ['outer', 'entryOverflow', true],
  ['outer', 'hitOverflow', true],
  ['outer', 'candidateOverflow', false],
  ['pairs', 'count', true],
  ['pairs', 'overflow', true],
  ['pairs', 'candidateOverflow', false],
  ['pairs', 'requiredCount', false]
] as const)('requires a single uint32 row for %s status.%s', (group, field, required) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph, 2, {id: 'closest-scalar'});
    const {pairs, status} = props.output;
    const path = group === 'pairs' ? 'output.pairs.status' : 'output.status';
    const construct = (scalar: unknown) =>
      new GPUTrajectoryClosestApproach({
        ...props,
        output:
          group === 'pairs'
            ? {status, pairs: {...pairs, status: {...pairs.status, [field]: scalar}}}
            : {pairs, status: {...status, [field]: scalar}}
      });
    for (const scalar of [
      createTransientView(graph, 'zero-rows', 'uint32', 0),
      createTransientView(graph, 'two-rows', 'uint32', 2),
      createTransientView(graph, 'float-row', 'float32', 1),
      ...(required ? [undefined] : [])
    ]) {
      expect(() => construct(scalar)).toThrow(
        expect.objectContaining({
          name: 'AnalysisValidationError',
          message: `closest-scalar ${path}.${field} must contain exactly one uint32 row`
        })
      );
    }
    const valid = createTransientView(graph, 'valid-row', 'uint32', 1);
    expect(() => construct(valid).getCommandNodes(graph)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it.each([
  'count',
  'overflow',
  'candidateOverflow',
  'requiredCount'
] as const)('rejects the outer candidate flag sharing a publish buffer with pair %s', field => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph, 2, {id: 'closest-publish-alias'});
    const packed = createTransientView(graph, 'candidate-and-pair-status', 'uint32', 65);
    props.output.status.candidateOverflow = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1
    });
    props.output.pairs.status.candidateOverflow = createTransientView(
      graph,
      'pair-candidate',
      'uint32',
      1
    );
    props.output.pairs.status[field] = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(() => new GPUTrajectoryClosestApproach(props)).toThrow(
      `closest-publish-alias output.pairs.status.${field} must not share a buffer with read-only output.status.candidateOverflow in one dispatch`
    );
  } finally {
    device.destroy();
  }
});

it('accepts adjacent outer and pair status words when publication does not read the outer flag', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph, 2);
    const packed = createTransientView(graph, 'candidate-and-count', 'uint32', 2);
    props.output.status.candidateOverflow = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1
    });
    props.output.pairs.status.count = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expect(() => new GPUTrajectoryClosestApproach(props).getCommandNodes(graph)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('GPUTrajectoryClosestApproach declares parseable kernels within the core limits', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const nodes = new GPUTrajectoryClosestApproach(createProps(graph, 6)).getCommandNodes(graph);
  const ids = nodes.map(node => node.id);
  const order = [
    'trajectory-closest-approach-clear',
    'trajectory-closest-approach-segments',
    'trajectory-closest-approach-entry-saturate',
    'trajectory-closest-approach-entries',
    'trajectory-closest-approach-entry-sort',
    'trajectory-closest-approach-pairs',
    'trajectory-closest-approach-enter-sort',
    'trajectory-closest-approach-high-sort',
    'trajectory-closest-approach-low-sort',
    'trajectory-closest-approach-sorted-hits',
    'trajectory-closest-approach-runs',
    'trajectory-closest-approach-reduce',
    'trajectory-closest-approach-status',
    'trajectory-closest-approach-publish'
  ];
  let previous = -1;
  for (const prefix of order) {
    const index = ids.findIndex(id => id === prefix || id.startsWith(`${prefix}-`));
    expect(index, prefix).toBeGreaterThan(previous);
    previous = index;
  }
  const recordedKernelSources1 = getParsedKernelSources(nodes);
  for (const {id: kernelId, source: source, constants} of recordedKernelSources1.configurations) {
    expect(getStorageBindingCount(source), kernelId).toBeLessThanOrEqual(8);
    expect(getPrivateMemoryBytes(source, constants), kernelId).toBeLessThanOrEqual(8192);
  }
  // Word timestamps build too.
  const words = new GPUCommandGraph(createNullWebGPUDevice());
  const wordProps = createProps(words, 6);
  getParsedKernelSources(
    new GPUTrajectoryClosestApproach({
      ...wordProps,
      timestamps: createTransientView(words, 'word-times', 'uint32x2', 48)
    }).getCommandNodes(words)
  );
  // Rule 12: sizes add no kernel variants.
  const other = new GPUCommandGraph(createNullWebGPUDevice());
  expect(
    getGPUCommandNodePipelineKeys(
      new GPUTrajectoryClosestApproach(createProps(other, 7)).getCommandNodes(other)
    ).size
  ).toBe(getGPUCommandNodePipelineKeys(nodes).size);
});

it('GPUTrajectoryClosestApproach validates props', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph, 4);
  expect(
    () =>
      new GPUTrajectoryClosestApproach({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow();
  expect(() => new GPUTrajectoryClosestApproach({...props, cellSize: 0})).toThrow(/cellSize/);
  expect(() => new GPUTrajectoryClosestApproach({...props, timeCellSize: NaN})).toThrow(
    /timeCellSize/
  );
  expect(() => new GPUTrajectoryClosestApproach({...props, entryCapacity: 0})).toThrow(
    /entryCapacity/
  );
  expect(() => new GPUTrajectoryClosestApproach({...props, hitCapacity: 1.5})).toThrow(
    /hitCapacity/
  );
  expect(
    () =>
      new GPUTrajectoryClosestApproach({
        ...props,
        timestamps: createTransientView(graph, 'short-times', 'float32', 3)
      })
  ).toThrow(/timestamps length/);
  expect(
    () =>
      new GPUTrajectoryClosestApproach({
        ...props,
        output: {
          ...props.output,
          pairs: {
            ...props.output.pairs,
            durations: createTransientView(graph, 'short-durations', 'float32', 3)
          }
        }
      })
  ).toThrow(/durations/);
});

it('closest-approach JS oracle reproduces the generated fixture', () => {
  for (const scene of CLOSEST_APPROACH_FIXTURE.scenes) {
    const actual = computeClosestApproachOracle(scene.tracks, scene.distance);
    expect(
      actual.map(pair => [pair.track, pair.partner]),
      scene.name
    ).toEqual(scene.pairs.map(pair => [pair.track, pair.partner]));
    actual.forEach((pair, index) => {
      const expected = scene.pairs[index];
      expect(pair.minimumDistance, `${scene.name} ${index}`).toBeCloseTo(
        expected.minimumDistance,
        6
      );
      expect(pair.duration, `${scene.name} ${index}`).toBeCloseTo(expected.duration, 6);
      expect(pair.firstTime, `${scene.name} ${index}`).toBeCloseTo(expected.firstTime, 6);
    });
  }
});

const DISTANCE_FRAME = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters',
  frame: {id: 'f', kind: 'local-azimuthal-equidistant'}
} as const;
const AREA_FRAME = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters',
  frame: {id: 'f', kind: 'local-lambert-equal-area'}
} as const;

it('GPUTrajectoryClosestApproach validates its distance frame', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph, 2);
  expect(() => new GPUTrajectoryClosestApproach({...props, spatialContext: AREA_FRAME})).toThrow(
    /measures distance; project into an azimuthal-equidistant frame/
  );
  expect(
    () => new GPUTrajectoryClosestApproach({...props, spatialContext: DISTANCE_FRAME})
  ).not.toThrow();
  device.destroy();
});

it('rejects maximumGap with an empty view or a non-float32 format', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const backing = createTransientView(graph, 'gap-word', 'float32', 1);
    const maximumGap = graph.createDataView(backing.buffer, {format: 'float32', length: 0});
    expect(() => new GPUTrajectoryClosestApproach(createProps(graph, 2, {maximumGap}))).toThrow(
      /^trajectory-closest-approach maximumGap must contain at least one row/
    );
    const integerGap = createTransientView(graph, 'integer-gap', 'uint32', 1);
    expect(
      () =>
        new GPUTrajectoryClosestApproach(
          createProps(graph, 2, {maximumGap: integerGap as unknown as typeof maximumGap})
        )
    ).toThrow(
      /^trajectory-closest-approach maximumGap must be packed, uint32-aligned float32 GPU data/
    );
  } finally {
    device.destroy();
  }
});

it('distinguishes equality from one tick over even when both durations round to the limit', () => {
  const limit = 2 ** 25;
  expect(Math.fround(limit + 1)).toBe(limit);
  expect(isClosestApproachInt64Gap(0n, BigInt(limit), limit)).toBe(false);
  expect(isClosestApproachInt64Gap(0n, BigInt(limit) + 1n, limit)).toBe(true);
  expect(isClosestApproachInt64Gap(0n, 1n, 1.75)).toBe(false);
  expect(isClosestApproachInt64Gap(0n, 2n, 1.75)).toBe(true);
});

it('checks Int64 row-skip results against a BigInt duration oracle', () => {
  const minimumTimestamp = -(2n ** 63n);
  const maximumTimestamp = 2n ** 63n - 1n;
  const borrowedStart = -(2n ** 60n) - 16n;
  const intervals = [
    [borrowedStart, borrowedStart + 2n ** 25n],
    [borrowedStart, borrowedStart + 2n ** 25n + 1n],
    [borrowedStart, borrowedStart + 2n ** 32n + 512n],
    [borrowedStart, borrowedStart + 2n ** 32n + 513n],
    [0n, 2n ** 55n + 1n],
    [minimumTimestamp, 0n],
    [minimumTimestamp, 1n],
    [minimumTimestamp, maximumTimestamp],
    [minimumTimestamp, minimumTimestamp + 1n],
    [maximumTimestamp, minimumTimestamp],
    [0n, 0n],
    [0n, 2n],
    [0n, 1n] // Masked independently of its duration.
  ] as const;
  const trackCount = intervals.length;
  const rowCount = 2 * trackCount;
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const timestampBacking = createTransientView(graph, 'gap-times', 'uint32x2', rowCount + 1);
    const timestamps = graph.createDataView(timestampBacking.buffer, {
      format: 'uint32x2',
      length: rowCount,
      byteOffset: 8
    });
    const trackOffsets = createTransientView(graph, 'gap-offsets', 'uint32', trackCount + 1);
    const trackValid = createTransientView(graph, 'gap-mask', 'uint32', trackCount);
    const gapBacking = createTransientView(graph, 'gap-limits', 'float32', 2);
    const maximumGap = graph.createDataView(gapBacking.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 4
    });
    const rowSkip = createTransientView(graph, 'gap-skips', 'uint32', rowCount);
    const node = createClosestApproachRowSkipNode(graph, {
      id: 'gap-row-skip',
      shape: {
        rowCount,
        trackCount,
        cellSize: 1,
        timeCellSize: 1,
        entryCapacity: 64,
        hitCapacity: 16,
        pairCapacity: 1,
        isWordMode: true
      },
      timestamps,
      trackOffsets,
      trackValid,
      maximumGap,
      rowSkip
    });
    const memory = createCPUGraphMemory();
    memory.write(timestamps, getInt64TimeWords(BigInt64Array.from(intervals.flat())));
    memory.write(
      trackOffsets,
      Uint32Array.from({length: trackCount + 1}, (_, track) => 2 * track)
    );
    const mask = new Uint32Array(trackCount).fill(1);
    mask[trackCount - 1] = 0;
    memory.write(trackValid, mask);

    // Also cover the branches for fractional limits, shifts across the word boundary,
    // durations with the high sign bit set, and limits that admit the entire Int64 span.
    const limits = [
      2 ** 25,
      0,
      -0,
      -1,
      NaN,
      Infinity,
      -Infinity,
      2 ** -149,
      1.75,
      2 ** 32 + 512,
      2 ** 55,
      2 ** 63,
      2 ** 64 - 2 ** 40,
      2 ** 64
    ];
    for (const limit of limits) {
      memory.write(maximumGap, Float32Array.of(limit));
      executeCommandNodesOnCPU([node], memory);
      const expected = intervals.flatMap(([start, end], track) => [
        Number(mask[track] === 0 || isClosestApproachInt64Gap(start, end, limit)),
        1 // The last row of every track cannot start a segment.
      ]);
      expect(Array.from(memory.readUint32(rowSkip)), `maximumGap ${limit}`).toEqual(expected);
    }
  } finally {
    device.destroy();
  }
});

it('keeps the first grid entry and reports overflow when a later prefix crosses 2^32', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    recordWGSLKernelNodes(graph);
    const props = createProps(graph, 2, {
      id: 'entry-prefix',
      positions: createTransientView(graph, 'prefix-positions', 'float32x2', 3),
      timestamps: createTransientView(graph, 'prefix-times', 'float32', 3),
      cellSize: 1,
      timeCellSize: 1,
      entryCapacity: 1
    });
    const nodes = new GPUTrajectoryClosestApproach(props).getCommandNodes(graph);
    const saturation = getWGSLKernelNodeRecord(graph, 'entry-prefix-entry-saturate')!;
    const entries = getWGSLKernelNodeRecord(graph, 'entry-prefix-entries')!;
    const binding = (record: typeof entries, name: string) =>
      record.bindings.find(candidate => candidate.name === name)!.view;
    const offsets = binding(saturation, 'offsets');
    expect(binding(entries, 'segmentStarts')).toBe(offsets);

    const memory = createCPUGraphMemory();
    // Collapse the middle run into one synthetic count. The wide inclusive prefixes are
    // 2, 2^32 and 2^32 + 1, so the last row would get offset zero from a wrapped scan.
    memory.write(binding(entries, 'segmentCounts'), Uint32Array.of(2, 0xfffffffe, 1));
    memory.write(binding(saturation, 'low'), Uint32Array.of(2, 0, 1));
    memory.write(binding(saturation, 'high'), Uint32Array.of(0, 1, 1));
    const boxes = new Float32Array(3 * CLOSEST_APPROACH_SEGMENT_WORDS);
    boxes.set([0.5, 0.5, 0.5, 1.5, 0.5, 0.5]);
    boxes.set([4.5, 0.5, 0.5, 4.5, 0.5, 0.5], 2 * CLOSEST_APPROACH_SEGMENT_WORDS);
    memory.write(binding(entries, 'segmentRecords'), boxes);
    const keys = binding(entries, 'entryKeys');
    const records = binding(entries, 'entryRecords');
    memory.write(keys, Uint32Array.of(0xffffffff));
    memory.write(records, new Uint32Array(4).fill(0xffffffff));
    executeCommandNodesOnCPU(
      nodes.filter(node => [saturation.id, entries.id, 'entry-prefix-status'].includes(node.id)),
      memory
    );
    expect(Array.from(memory.readUint32(offsets))).toEqual([0, 2, 0xffffffff]);
    expect(Array.from(memory.readUint32(binding(saturation, 'total')))).toEqual([0, 0xffffffff, 0]);
    expect(Array.from(memory.readUint32(keys))).toEqual([0]);
    expect(Array.from(memory.readUint32(records))).toEqual([0, 0, 0, 0]);
    expect(memory.readUint32(props.output.status.entryOverflow)[0]).toBe(1);
    expect(memory.readUint32(props.output.status.hitOverflow)[0]).toBe(0);
  } finally {
    device.destroy();
  }
});

it('reports entry overflow when the clamped x span crosses the signed limit', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph, 2, {
      positions: createTransientView(graph, 'span-positions', 'float32x2', 4),
      timestamps: createTransientView(graph, 'span-times', 'float32', 4),
      cellSize: 1,
      timeCellSize: 4,
      mask: undefined
    });
    const nodes = new GPUTrajectoryClosestApproach(props).getCommandNodes(graph);
    const memory = createCPUGraphMemory();
    // The interpreter does not consistently wrap vector i32 arithmetic. Reproduce the old
    // signed-subtraction defect explicitly, then check the corrected shader's status publication.
    const extent = ((2 ** 30 - -(2 ** 30)) | 0) + 1;
    expect(Math.fround(extent) * 2150 * 2).toBeLessThan(0);
    memory.write(props.positions, Float32Array.of(-(2 ** 30), 0, 2 ** 30, 0, 0, 0, 0, 0));
    memory.write(props.timestamps, Float32Array.of(0, 1, 0, 1));
    memory.write(props.trackOffsets, Uint32Array.of(0, 2, 4));
    memory.write(props.distance, Float32Array.of(1));
    executeCommandNodesOnCPU(
      nodes.filter(node =>
        ['segments', 'status'].some(stage => node.id === `trajectory-closest-approach-${stage}`)
      ),
      memory
    );
    expect(memory.readUint32(props.output.status.entryOverflow)[0]).toBe(1);
    expect(memory.readUint32(props.output.status.hitOverflow)[0]).toBe(0);
  } finally {
    device.destroy();
  }
});

it.each([
  {endX: 4095.5, endY: 0.5, endTime: 2, expectedCount: 4096},
  {endX: 4096.5, endY: 0.5, endTime: 2, expectedCount: 0},
  {endX: 64.5, endY: 63.5, endTime: 2, expectedCount: 0},
  {endX: 2047.5, endY: 0.5, endTime: 9, expectedCount: 0}
])('checks and emits inclusive extents for $endX, $endY, $endTime', ({
  endX,
  endY,
  endTime,
  expectedCount
}) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    recordWGSLKernelNodes(graph);
    const props = createProps(graph, 2, {
      id: 'cell-limit',
      positions: createTransientView(graph, 'limit-positions', 'float32x2', 3),
      timestamps: createTransientView(graph, 'limit-times', 'float32', 3),
      entryCapacity: 4096,
      cellSize: 1,
      timeCellSize: 4,
      mask: undefined
    });
    const nodes = new GPUTrajectoryClosestApproach(props).getCommandNodes(graph);
    const memory = createCPUGraphMemory();
    memory.write(props.positions, Float32Array.of(0.5, 0.5, 0.5, 0.5, endX, endY));
    memory.write(props.timestamps, Float32Array.of(0, 1, endTime));
    memory.write(props.trackOffsets, Uint32Array.of(0, 1, 3));
    memory.write(props.distance, Float32Array.of(0));
    executeCommandNodesOnCPU(
      nodes.filter(node => node.id === 'cell-limit-segments' || node.id === 'cell-limit-status'),
      memory
    );
    const segments = getWGSLKernelNodeRecord(graph, 'cell-limit-segments')!;
    const counts = segments.bindings.find(binding => binding.name === 'segmentCounts')!.view;
    expect(Array.from(memory.readUint32(counts))).toEqual([0, expectedCount, 0]);
    expect(memory.readUint32(props.output.status.entryOverflow)[0]).toBe(
      expectedCount === 0 ? 1 : 0
    );
    if (expectedCount > 0) {
      // The sole nonempty segment has an exclusive prefix of zero.
      executeCommandNodesOnCPU(
        nodes.filter(node => node.id === 'cell-limit-entries'),
        memory
      );
      const entries = getWGSLKernelNodeRecord(graph, 'cell-limit-entries')!;
      const records = entries.bindings.find(binding => binding.name === 'entryRecords')!.view;
      const words = memory.readUint32(records);
      expect(Array.from(words.slice(0, 4))).toEqual([1, 0, 0, 0]);
      expect(Array.from(words.slice(-4))).toEqual([1, 4095, 0, 0]);
    }
  } finally {
    device.destroy();
  }
});
