// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  CPUS2CoveringMinimizationOperation,
  computeS2CoveringMinimizationOnCPU
} from '../../src/geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation';
import {GPUS2CoveringMinimizationOperation} from '../../src/geospatial-analysis/s2-adaptive/gpu-s2-covering-minimization-operation';
import {GPUS2CoveringMinimization} from '../../src/geospatial-analysis/s2-adaptive/gpu-s2-covering-minimization';
import {S2_COVERING_MINIMIZATION_STATUS_FIELDS} from '../../src/geospatial-analysis/s2-adaptive/s2-covering-minimization-parameters';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {createOutputBuffer, readUint32, submitGraph} from '../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {fixtureS2Key, fixtureS2Words} from './s2-adaptive-reference';
import {
  S2_MINIMIZATION_FIXTURES,
  enumerateCoveringMinimizationLeaves,
  getCoveringMinimizationFixtureInput,
  getCoveringMinimizationOutputNames,
  getExpectedCoveringMinimization,
  unpackCoveringMinimizationKeys
} from './gpu-s2-covering-minimization-reference';

for (const fixture of S2_MINIMIZATION_FIXTURES) {
  it(`matches CPU minimization, exact key words and coverage: ${fixture.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {data, ...options} = getCoveringMinimizationFixtureInput(fixture);
    const input = {cells: 'rawCells', counts: 'rawCounts', status: 'rawStatus'};
    const resident = getCoveringMinimizationOutputNames('resident');
    const host = getCoveringMinimizationOutputNames('host');
    const outputs = await runOperationGraph(device, {
      inputs: {
        rawCells: {format: 'uint32x2', values: data.cells},
        rawCounts: {format: 'uint32x2', values: data.counts},
        rawStatus: {format: 'uint32', values: data.status}
      },
      operations: [
        new GPUS2CoveringMinimizationOperation({...options, input, output: resident}),
        new CPUS2CoveringMinimizationOperation({...options, input, output: host})
      ],
      outputs: [
        resident.cells,
        host.cells,
        ...Object.values(resident.status),
        ...Object.values(host.status)
      ]
    });
    const expected = getExpectedCoveringMinimization(fixture);
    const residentWords = outputs[resident.cells];
    expect(residentWords).toBeInstanceOf(Uint32Array);
    expect(residentWords).toEqual(outputs[host.cells]);
    expect(residentWords).toEqual(expected.cells);
    for (const field of S2_COVERING_MINIMIZATION_STATUS_FIELDS) {
      expect(outputs[resident.status[field]]).toEqual(outputs[host.status[field]]);
      expect(outputs[resident.status[field]]).toEqual(Uint32Array.of(expected.status[field]));
    }
    if (fixture.coverageLevel !== undefined && residentWords instanceof Uint32Array) {
      const count = outputs[resident.status.count][0];
      const residentKeys = unpackCoveringMinimizationKeys(residentWords, count);
      const residentLeaves = enumerateCoveringMinimizationLeaves(
        residentKeys,
        fixture.coverageLevel
      );
      expect(residentLeaves).toEqual(
        enumerateCoveringMinimizationLeaves(fixture.outputKeys, fixture.coverageLevel)
      );
      const inputLeaves = enumerateCoveringMinimizationLeaves(
        fixture.inputKeys,
        fixture.coverageLevel
      );
      expect(inputLeaves.filter(leaf => !residentLeaves.includes(leaf))).toHaveLength(
        fixture.omittedLeafCount ?? 0
      );
      expect(residentLeaves.filter(leaf => !inputLeaves.includes(leaf))).toHaveLength(
        fixture.addedLeafCount ?? 0
      );
    }
  });
}

it('replays offset views with adjacent cell and count outputs in one buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const sentinel = 0xdeadbeef;
  const bind = <Format extends 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    length: number,
    words: readonly number[]
  ) => {
    const buffer = createOutputBuffer(device, words.length + 2);
    buffers.push(buffer);
    buffer.write(Uint32Array.of(sentinel, ...words, sentinel));
    const backing = importGraphBuffer(graph, name, buffer, 'uint32');
    return {
      buffer,
      view: graph.createDataView(backing.buffer, {format, length, byteOffset: 4})
    };
  };

  const inputCapacity = 4;
  const maximumCellCount = 2;
  const inputWords = fixtureS2Words(
    [fixtureS2Key(0, 0), fixtureS2Key(0, 2), fixtureS2Key(5)],
    inputCapacity
  );
  const inputCells = bind('cells', 'uint32x2', inputCapacity, [...inputWords]);
  const inputCounts = bind('counts', 'uint32x2', 1, [3, 3]);
  const inputStatus = bind('input-status', 'uint32', 1, [0]);
  const outputCells = bind('output-cells', 'uint32x2', maximumCellCount, [
    sentinel,
    sentinel,
    sentinel,
    sentinel,
    sentinel
  ]);
  const count = graph.createDataView(outputCells.view.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: outputCells.view.byteOffset + maximumCellCount * outputCells.view.rowByteLength
  });
  const status = {
    requiredCount: bind('required-count', 'uint32', 1, [sentinel]),
    overflow: bind('overflow', 'uint32', 1, [sentinel]),
    complete: bind('complete', 'uint32', 1, [sentinel]),
    approximation: bind('approximation', 'uint32', 1, [sentinel]),
    inputIncomplete: bind('input-incomplete', 'uint32', 1, [sentinel]),
    invalidCount: bind('invalid-count', 'uint32', 1, [sentinel])
  };
  const options = {inputCapacity, maximumCellCount, mode: 'exterior' as const};
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPUS2CoveringMinimization({
        ...options,
        input: {cells: inputCells.view, counts: inputCounts.view, status: inputStatus.view},
        output: {
          cells: outputCells.view,
          status: {
            count,
            requiredCount: status.requiredCount.view,
            overflow: status.overflow.view,
            complete: status.complete.view,
            approximation: status.approximation.view,
            inputIncomplete: status.inputIncomplete.view,
            invalidCount: status.invalidCount.view
          }
        }
      })
    );
    compiled = graph.compile();
    for (const [written, required, producerStatus] of [
      [3, 3, 0],
      [5, 5, 0],
      [3, 4, 0],
      [4, 4, 0],
      [1, 1, 0],
      [1, 1, 2],
      [3, 3, 0]
    ]) {
      const counts = Uint32Array.of(written, required);
      inputCounts.buffer.write(Uint32Array.of(sentinel, ...counts, sentinel));
      inputStatus.buffer.write(Uint32Array.of(sentinel, producerStatus, sentinel));
      const expected = computeS2CoveringMinimizationOnCPU(
        {cells: inputWords, counts, status: Uint32Array.of(producerStatus)},
        options
      );
      submitGraph(device, compiled, undefined);
      expect(await readUint32(outputCells.buffer)).toEqual([
        sentinel,
        ...expected.cells,
        expected.status.count,
        sentinel
      ]);
      for (const field of S2_COVERING_MINIMIZATION_STATUS_FIELDS) {
        if (field === 'count') continue;
        expect(await readUint32(status[field].buffer)).toEqual([
          sentinel,
          expected.status[field],
          sentinel
        ]);
      }
      expect(await readUint32(inputCells.buffer)).toEqual([sentinel, ...inputWords, sentinel]);
      expect(await readUint32(inputCounts.buffer)).toEqual([sentinel, written, required, sentinel]);
      expect(await readUint32(inputStatus.buffer)).toEqual([sentinel, producerStatus, sentinel]);
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
