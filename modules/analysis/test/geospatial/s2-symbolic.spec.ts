// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  createAdaptiveS2PredicateOperations,
  type AdaptiveS2PredicateOperationProps
} from '../../src/geospatial-analysis/s2-adaptive/adaptive-s2-predicate-operations';
import {CPUAdaptiveS2PredicateOperation} from '../../src/geospatial-analysis/s2-adaptive/cpu-adaptive-s2-predicate-operation';
import {runOperationGraph, type OperationGraphInput} from '../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {getS2SymbolicFixture} from './s2-symbolic-reference';

for (const predicate of ['orientation', 'crossing'] as const) {
  it(`combines certified GPU ${predicate} bands with symbolic CPU refinement`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = getS2SymbolicFixture(predicate);
    const {first, second, third, fourth} = fixture.input;
    const inputs: Record<string, OperationGraphInput> = {
      first: {format: 'float32x3', values: first},
      second: {format: 'float32x3', values: second},
      third: {format: 'float32x3', values: third},
      ...(fourth === undefined ? {} : {fourth: {format: 'float32x3', values: fourth}})
    };
    const props: AdaptiveS2PredicateOperationProps = {
      predicate,
      signConvention: 's2-symbolic',
      rowCount: fixture.symbolic.length,
      first: 'first',
      second: 'second',
      third: 'third',
      ...(predicate === 'crossing' ? {fourth: 'fourth'} : {}),
      band: 'band',
      output: {
        relation: 'relation',
        validity: 'validity',
        status: {uncertainCount: 'uncertainCount', invalidCount: 'invalidCount'}
      }
    };
    const mixedOperations = createAdaptiveS2PredicateOperations(props);
    const cpuOperation = new CPUAdaptiveS2PredicateOperation(props);
    props.signConvention = 'geometric';
    const outputs = ['relation', 'validity', 'uncertainCount', 'invalidCount'];
    const mixed = await runOperationGraph(device, {
      inputs,
      operations: mixedOperations,
      outputs: [...outputs, 'band']
    });
    const cpu = await runOperationGraph(device, {inputs, operations: [cpuOperation], outputs});
    expect([...mixed['band']]).toEqual(fixture.band);
    expect([...mixed['relation']]).toEqual(fixture.symbolic);
    expect([...mixed['validity']]).toEqual(fixture.validity);
    expect([...mixed['uncertainCount']]).toEqual([fixture.uncertainCount]);
    expect([...mixed['invalidCount']]).toEqual([fixture.invalidCount]);
    for (const output of outputs) expect(mixed[output]).toEqual(cpu[output]);
  });
}
