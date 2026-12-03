// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUS2CapCoveringOperation} from '../../src/gpu-spatial-analysis/cell-topology/gpu-s2-cap-covering-operation';
import {CPUS2CoveringMinimizationOperation} from '../../src/geospatial-analysis/s2-adaptive/index';
import {runOperationGraph} from '../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {fixtureS2Key, fixtureS2Words} from './s2-adaptive-reference';

for (const capacity of [8, 2]) {
  it(`minimizes a GPU cap cover with input capacity ${capacity}, accounting for producer loss`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const input = {cells: 'rawCells', counts: 'rawCounts', status: 'rawStatus'};
    const output = {
      cells: 'cells',
      status: {
        count: 'count',
        requiredCount: 'requiredCount',
        overflow: 'overflow',
        complete: 'complete',
        approximation: 'approximation',
        inputIncomplete: 'inputIncomplete',
        invalidCount: 'invalidCount'
      }
    };
    const options = {inputCapacity: capacity, maximumCellCount: 1, mode: 'exterior' as const};
    const gpu = await runOperationGraph(device, {
      inputs: {caps: {format: 'float32x4', values: Float32Array.of(1, 0, 0, 0.01)}},
      operations: [
        new GPUS2CapCoveringOperation({
          caps: 'caps',
          capCount: 1,
          level: 2,
          capacity,
          mode: 'exterior',
          output: input
        }),
        new CPUS2CoveringMinimizationOperation({...options, input, output})
      ],
      outputs: [...Object.values(input), output.cells, ...Object.values(output.status)]
    });

    // This small cap straddles the center of face zero. Only the four central
    // level-two cells meet it, one in each level-one quadrant.
    const centerCells = [
      fixtureS2Key(0, 0, 2),
      fixtureS2Key(0, 1, 3),
      fixtureS2Key(0, 2, 0),
      fixtureS2Key(0, 3, 1)
    ];
    const completeInput = capacity >= centerCells.length;
    const expected = {
      cells: fixtureS2Words(centerCells.slice(0, capacity), capacity),
      counts: Uint32Array.of(Math.min(capacity, centerCells.length), centerCells.length),
      status: Uint32Array.of(completeInput ? 0 : 2)
    };
    expect(gpu['rawCells']).toEqual(expected.cells);
    expect(gpu['rawCounts']).toEqual(expected.counts);
    expect(gpu['rawStatus']).toEqual(expected.status);
    expect(gpu['cells']).toEqual(fixtureS2Words(completeInput ? [fixtureS2Key(0)] : [], 1));
    const expectedStatus = completeInput
      ? {
          count: 1,
          requiredCount: 1,
          overflow: 0,
          complete: 1,
          approximation: 1,
          inputIncomplete: 0,
          invalidCount: 0
        }
      : {
          count: 0,
          requiredCount: 0,
          overflow: 0,
          complete: 0,
          approximation: 0,
          inputIncomplete: 1,
          invalidCount: 0
        };
    for (const [field, value] of Object.entries(expectedStatus)) {
      expect(gpu[field]).toEqual(Uint32Array.of(value));
    }
  });
}
