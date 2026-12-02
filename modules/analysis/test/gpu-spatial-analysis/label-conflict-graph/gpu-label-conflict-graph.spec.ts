// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPULabelConflictGraph,
  GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH,
  getGPULabelConflictGraphParameterValues
} from '../../../src/gpu-spatial-analysis/label-conflict-graph/index';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BOUNDARY_CANDIDATES,
  CONFLICT_STATUS_FIELDS,
  EXACT_PAIR_CASES,
  SMALLEST_COORDINATE,
  getConflictGraphOnCPU,
  packConflictCandidates,
  type ConflictCandidate,
  type PackedConflictCandidates
} from './label-conflict-graph-oracle';

function createConflictFixture(
  device: Device,
  initialCandidates: PackedConflictCandidates,
  maximumPairs: number
) {
  const rowCount = initialCandidates.featureIds.length;
  const graph = new GPUCommandGraph(device);
  const boxes = device.createBuffer({
    byteLength: Math.max(rowCount, 1) * 16,
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const featureIds = device.createBuffer({
    byteLength: Math.max(rowCount, 1) * 4,
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const parameters = new GPUParameterBuffer(device, {
    id: 'conflict-parameters',
    format: 'float32',
    length: GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH
  });
  const lengths = {
    leftRows: maximumPairs,
    rightRows: maximumPairs,
    neighbors: 2 * maximumPairs,
    degrees: rowCount,
    offsets: rowCount + 1,
    count: 1,
    requiredCount: 1,
    overflow: 1,
    invalidCount: 1,
    complete: 1
  };
  const buffers = new Map<string, Buffer>();
  const outputView = (name: keyof typeof lengths) => {
    const buffer = createOutputBuffer(device, lengths[name]);
    buffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, 'uint32', lengths[name]);
  };
  const [count, requiredCount, overflow, invalidCount, complete] =
    CONFLICT_STATUS_FIELDS.map(outputView);
  graph.add(
    new GPULabelConflictGraph({
      boxes: importGraphBuffer(graph, 'boxes', boxes, 'float32x4', rowCount),
      featureIds: importGraphBuffer(graph, 'featureIds', featureIds, 'uint32', rowCount),
      parameters: parameters.importToGraph(graph),
      maximumPairs,
      output: {
        leftRows: outputView('leftRows'),
        rightRows: outputView('rightRows'),
        neighbors: outputView('neighbors'),
        degrees: outputView('degrees'),
        offsets: outputView('offsets'),
        status: {count, requiredCount, overflow, invalidCount, complete}
      }
    })
  );
  const compiled = graph.compile();
  writeCandidates(initialCandidates);
  return {
    writeCandidates,
    writeBoxes,
    async run(values: Float32Array<ArrayBuffer>) {
      parameters.write(values);
      if (rowCount === 0) buffers.get('offsets')!.write(Uint32Array.of(123));
      submitGraph(device, compiled, undefined);
      const results = await Promise.all(
        Object.entries(lengths).map(
          async ([name, length]) => [name, await readUint32(buffers.get(name)!, length)] as const
        )
      );
      return Object.fromEntries(results);
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      boxes.destroy();
      featureIds.destroy();
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };

  function writeCandidates(candidates: PackedConflictCandidates) {
    expect(candidates.featureIds).toHaveLength(rowCount);
    writeBoxes(candidates.boxes);
    if (rowCount > 0) featureIds.write(candidates.featureIds);
  }

  function writeBoxes(coordinates: Float32Array<ArrayBuffer>) {
    expect(coordinates).toHaveLength(4 * rowCount);
    if (rowCount > 0) boxes.write(coordinates);
  }
}

type Result = Awaited<ReturnType<ReturnType<typeof createConflictFixture>['run']>>;
type Expected = ReturnType<typeof getConflictGraphOnCPU>;

function expectGraph(result: Result, expected: Expected): void {
  for (const field of CONFLICT_STATUS_FIELDS)
    expect(result[field], field).toEqual([expected[field]]);
  expect(result['leftRows'].slice(0, expected.count)).toEqual(expected.leftRows);
  expect(result['rightRows'].slice(0, expected.count)).toEqual(expected.rightRows);
  expect(result['neighbors'].slice(0, 2 * expected.count)).toEqual(expected.neighbors);
  expect(result['degrees']).toEqual(expected.degrees);
  expect(result['offsets']).toEqual(expected.offsets);
}

it('matches the exact oracle across negative cells and deduplicates multi-cell overlaps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const candidates = packConflictCandidates(BOUNDARY_CANDIDATES);
  const fixture = createConflictFixture(device, candidates, 10);
  try {
    expectGraph(
      await fixture.run(getGPULabelConflictGraphParameterValues({cellSize: 1})),
      getConflictGraphOnCPU(candidates, 10)
    );
    expectGraph(
      await fixture.run(
        getGPULabelConflictGraphParameterValues({cellSize: 4, gridOrigin: [-2, 2]})
      ),
      getConflictGraphOnCPU(candidates, 10)
    );
  } finally {
    fixture.destroy();
  }
});

it('retains the exact deterministic prefix and matching CSR under dense-cell overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rows: ConflictCandidate[] = Array.from({length: 40}, (_, row) => ({
    box: BOUNDARY_CANDIDATES[0].box,
    featureId: row % 5
  }));
  const candidates = packConflictCandidates(rows);
  // The 330th conflict falls mid-row and the directed edge list requires a multi-workgroup sort.
  const maximumPairs = 330;
  const fixture = createConflictFixture(device, candidates, maximumPairs);
  try {
    const values = getGPULabelConflictGraphParameterValues({cellSize: 1});
    const expected = getConflictGraphOnCPU(candidates, maximumPairs);
    expect(expected.requiredCount).toBe(640);
    expectGraph(await fixture.run(values), expected);
    expectGraph(await fixture.run(values), expected);
    const unchangedBoxes = packConflictCandidates(
      rows.map(candidate => ({...candidate, featureId: 7}))
    );
    fixture.writeCandidates(unchangedBoxes);
    expectGraph(await fixture.run(values), getConflictGraphOnCPU(unchangedBoxes, maximumPairs));
    fixture.writeCandidates(candidates);
    expectGraph(await fixture.run(values), expected);
  } finally {
    fixture.destroy();
  }
});

it('reports unusable inputs and cell parameters and recovers on the same compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const candidates = packConflictCandidates([
    ...BOUNDARY_CANDIDATES,
    {box: [-1, -1, 2, 2], featureId: 0xffffffff},
    {box: [NaN, 0, 1, 1], featureId: 20},
    {box: [0, 1, 1, 1], featureId: 21},
    {box: [2, 0, 1, 1], featureId: 22},
    {box: [16384, 0, 16385, 1], featureId: 23},
    {box: [0, 0, 4, 1], featureId: 24}
  ]);
  const maximumPairs = 2;
  const fixture = createConflictFixture(device, candidates, maximumPairs);
  try {
    const values = getGPULabelConflictGraphParameterValues({cellSize: 1});
    const expected = getConflictGraphOnCPU(candidates, maximumPairs);
    expect(expected.invalidCount).toBe(4);
    expect(expected.requiredCount).toBeGreaterThan(3);
    expectGraph(await fixture.run(values), expected);
    expectGraph(
      await fixture.run(new Float32Array([0, 0, 0])),
      getConflictGraphOnCPU(candidates, maximumPairs, false)
    );
    expectGraph(await fixture.run(values), expected);
  } finally {
    fixture.destroy();
  }
});

it.each(EXACT_PAIR_CASES)('retains the exact conflict for $name', async ({cellSize, rows}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximumPairs = 1;
  const candidates = packConflictCandidates(rows);
  const expected = getConflictGraphOnCPU(candidates, maximumPairs);
  expect(expected).toMatchObject({count: 1, requiredCount: 1, invalidCount: 0, complete: 1});
  const fixture = createConflictFixture(device, candidates, maximumPairs);
  try {
    expectGraph(await fixture.run(getGPULabelConflictGraphParameterValues({cellSize})), expected);
  } finally {
    fixture.destroy();
  }
});

it('compares subnormal endpoints exactly and treats both signed zeros as touching', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const candidates = packConflictCandidates([
    {box: [-2 * SMALLEST_COORDINATE, 0, -0, 1], featureId: 1},
    {box: [0, 0, 2 * SMALLEST_COORDINATE, 1], featureId: 2},
    {box: [-SMALLEST_COORDINATE, 0, SMALLEST_COORDINATE, 1], featureId: 3}
  ]);
  const fixture = createConflictFixture(device, candidates, 3);
  try {
    expectGraph(
      await fixture.run(getGPULabelConflictGraphParameterValues({cellSize: 1})),
      getConflictGraphOnCPU(candidates, 3)
    );
  } finally {
    fixture.destroy();
  }
});

it('replays changed box geometry through overlap, uploaded edge contact, and overlap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixedBox = {box: [1, 0, 2, 1], featureId: 2} as const;
  const overlapping = packConflictCandidates([{box: [0, 0, 1.25, 1], featureId: 1}, fixedBox]);
  const touching = packConflictCandidates([{box: [0, 0, 1 + 2 ** -25, 1], featureId: 1}, fixedBox]);
  const parameters = getGPULabelConflictGraphParameterValues({cellSize: 1});
  const expectedOverlap = getConflictGraphOnCPU(overlapping, 1);
  const expectedContact = getConflictGraphOnCPU(touching, 1);
  expect(touching.boxes[2]).toBe(1);
  expect(expectedOverlap.count).toBe(1);
  expect(expectedContact).toMatchObject({count: 0, invalidCount: 0, complete: 1});
  const fixture = createConflictFixture(device, overlapping, 1);
  try {
    expectGraph(await fixture.run(parameters), expectedOverlap);
    fixture.writeBoxes(touching.boxes);
    expectGraph(await fixture.run(parameters), expectedContact);
    fixture.writeBoxes(overlapping.boxes);
    expectGraph(await fixture.run(parameters), expectedOverlap);
  } finally {
    fixture.destroy();
  }
});

it('counts conflicts with zero output capacity and publishes the sentinel for empty input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [rows, maximumPairs] of [
    [BOUNDARY_CANDIDATES, 0],
    [EXACT_PAIR_CASES[0].rows, 0],
    [BOUNDARY_CANDIDATES, 1],
    [[], 2],
    [[BOUNDARY_CANDIDATES[0]], 2]
  ] as const) {
    const candidates = packConflictCandidates(rows);
    const fixture = createConflictFixture(device, candidates, maximumPairs);
    try {
      expectGraph(
        await fixture.run(getGPULabelConflictGraphParameterValues({cellSize: 1})),
        getConflictGraphOnCPU(candidates, maximumPairs)
      );
      if (rows.length === 0) {
        expectGraph(
          await fixture.run(Float32Array.of(0, 0, 0)),
          getConflictGraphOnCPU(candidates, maximumPairs, false)
        );
      }
    } finally {
      fixture.destroy();
    }
  }
});
