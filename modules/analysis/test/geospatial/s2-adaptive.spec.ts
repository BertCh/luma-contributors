// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  CPUAdaptiveS2PredicateOperation,
  createAdaptiveS2PredicateOperations,
  type AdaptiveS2PredicateOperationProps
} from '../../src/geospatial-analysis/s2-adaptive/index';
import {runOperationGraph, type OperationGraphInput} from '../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {getS2CrossingFixture, getS2OrientationFixture} from './s2-adaptive-reference';

for (const [predicate, makeFixture] of [
  ['orientation', getS2OrientationFixture],
  ['crossing', getS2CrossingFixture]
] as const) {
  it(`filters ${predicate} on the GPU and rechecks only uncertain rows on the CPU`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeFixture();
    const inputs: Record<string, OperationGraphInput> = Object.fromEntries(
      Object.entries(fixture.inputs).map(([name, values]): [string, OperationGraphInput] => [
        name,
        {format: 'float32x3', values}
      ])
    );
    const props: AdaptiveS2PredicateOperationProps = {
      predicate,
      rowCount: fixture.relation.length,
      first: 'first',
      second: 'second',
      third: 'third',
      ...(predicate === 'crossing' ? {fourth: 'fourth'} : {}),
      band: 'band',
      output: {
        relation: 'relation',
        validity: 'validity',
        status: {
          uncertainCount: 'uncertainCount',
          invalidCount: 'invalidCount'
        }
      }
    };
    const outputs = ['relation', 'validity', 'uncertainCount', 'invalidCount'];
    const mixed = await runOperationGraph(device, {
      inputs,
      operations: createAdaptiveS2PredicateOperations(props),
      outputs: [...outputs, 'band']
    });
    const cpu = await runOperationGraph(device, {
      inputs,
      operations: [new CPUAdaptiveS2PredicateOperation(props)],
      outputs
    });
    expect([...mixed['band']]).toEqual(fixture.band);
    expect([...mixed['relation']]).toEqual(fixture.relation);
    expect([...mixed['validity']]).toEqual(fixture.validity);
    expect([...mixed['uncertainCount']]).toEqual([fixture.uncertainCount]);
    expect([...mixed['invalidCount']]).toEqual([fixture.invalidCount]);
    for (const output of outputs) expect(mixed[output]).toEqual(cpu[output]);
  });
}
