// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createAdaptiveS2PredicateOperations} from '../../src/geospatial-analysis/s2-adaptive/adaptive-s2-predicate-operations';
import {CPUAdaptiveS2PredicateOperation} from '../../src/geospatial-analysis/s2-adaptive/cpu-adaptive-s2-predicate-operation';
import {
  classifyAdaptiveS2PredicateRows,
  computeAdaptiveS2PredicatesOnCPU
} from '../../src/geospatial-analysis/s2-adaptive/cpu-s2-predicate';
import type {AdaptiveS2SignConvention} from '../../src/geospatial-analysis/s2-adaptive/s2-predicate-parameters';
import {getS2SymbolicFixture} from './s2-symbolic-reference';

for (const predicate of ['orientation', 'crossing'] as const) {
  it(`resolves symbolic ${predicate} under each permutation and preserves the default`, () => {
    const fixture = getS2SymbolicFixture(predicate);
    const geometric = computeAdaptiveS2PredicatesOnCPU(predicate, fixture.input);
    const symbolic = computeAdaptiveS2PredicatesOnCPU(predicate, fixture.input, 's2-symbolic');
    expect([...geometric.relation]).toEqual(fixture.geometric);
    expect([...symbolic.relation]).toEqual(fixture.symbolic);
    expect([...symbolic.validity]).toEqual(fixture.validity);
    expect([...symbolic.status.uncertainCount]).toEqual([fixture.uncertainCount]);
    expect([...symbolic.status.invalidCount]).toEqual([fixture.invalidCount]);
    expect(geometric.validity).toEqual(symbolic.validity);
    expect(geometric.status).toEqual(symbolic.status);
    expect(computeAdaptiveS2PredicatesOnCPU(predicate, fixture.input, 'geometric')).toEqual(
      geometric
    );
  });
}

it('honors certified and invalid band codes in symbolic mode', () => {
  const first = Float32Array.of(1, 0, 0, 1, 0, 0, 1, 0, 0);
  const second = Float32Array.of(0, 1, 0, 0, 1, 0, 0, 1, 0);
  const third = Float32Array.of(0, 0, 1, -1, 0, 0, 0, 0, 1);
  // Only the middle row may be recomputed. The other codes intentionally differ
  // from the determinant of the supplied rows.
  const result = classifyAdaptiveS2PredicateRows(
    's2-symbolic-test',
    3,
    {first, second, third},
    Int32Array.of(-1, 2, 3),
    's2-symbolic'
  );
  expect([...result.relation]).toEqual([-1, 1, 0]);
  expect([...result.validity]).toEqual([1, 1, 0]);
  expect(result.status).toEqual({
    uncertainCount: Uint32Array.of(1),
    invalidCount: Uint32Array.of(1)
  });
});

it('validates the sign convention at graph construction and at the pure CPU entry point', () => {
  const signConvention = 'invalid' as AdaptiveS2SignConvention;
  const props = {
    id: 'test-adaptive-s2',
    predicate: 'orientation' as const,
    signConvention,
    rowCount: 1,
    first: 'first',
    second: 'second',
    third: 'third',
    output: {
      relation: 'relation',
      validity: 'validity',
      status: {uncertainCount: 'uncertainCount', invalidCount: 'invalidCount'}
    }
  };
  const requirement = "signConvention must be 'geometric' or 's2-symbolic'";
  const details = {
    name: 'AnalysisValidationError',
    code: 'INVALID_OPTION',
    path: 'signConvention',
    received: 'invalid',
    expected: {values: ['geometric', 's2-symbolic']}
  };
  const operationError = expect.objectContaining({
    ...details,
    message: `${props.id} ${requirement}`
  });
  expect(() => new CPUAdaptiveS2PredicateOperation(props)).toThrowError(operationError);
  expect(() => createAdaptiveS2PredicateOperations({...props, band: 'band'})).toThrowError(
    operationError
  );
  expect(() =>
    computeAdaptiveS2PredicatesOnCPU(
      'orientation',
      getS2SymbolicFixture('orientation').input,
      signConvention
    )
  ).toThrowError(
    expect.objectContaining({...details, message: `adaptive-s2-predicate ${requirement}`})
  );
});
