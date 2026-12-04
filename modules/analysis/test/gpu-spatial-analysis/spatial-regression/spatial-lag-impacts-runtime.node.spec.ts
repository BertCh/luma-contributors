// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  CPUSpatialLagImpactsOperation,
  computeSpatialLagImpactsOnCPU
} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-spatial-lag-impacts-operation';
import {GPUSpatialLagImpacts} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts';
import {GPUSpatialLagImpactsOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts-operation';
import {
  GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH,
  getGPUSpatialLagImpactsParameterValues
} from '../../../src/gpu-spatial-analysis/spatial-regression/spatial-lag-impacts-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {expectRegressionRowsClose} from './regression-operation-test-utils';
import {
  EXTREME_LAG_IMPACT_CASES,
  LAG_IMPACT_FULL_OVERFLOW_CASES,
  LAG_IMPACT_HORNER_OVERFLOW_CASE,
  createLagImpactRingInputs,
  getLagImpactRingExpected
} from './spatial-lag-impacts-inverse-reference';

it('packs one rounded bound and refuses values outside the positive finite float32 range', () => {
  expect(getGPUSpatialLagImpactsParameterValues()).toEqual(Float32Array.of(1));
  expect(getGPUSpatialLagImpactsParameterValues({rhoBound: 0.3})).toEqual(Float32Array.of(0.3));
  expect(getGPUSpatialLagImpactsParameterValues({rhoBound: 2 ** -149})[0]).toBe(2 ** -149);
  expect(getGPUSpatialLagImpactsParameterValues({rhoBound: 2}).length).toBe(
    GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH
  );
  for (const rhoBound of [0, -0.25, 2 ** -151, 2 ** 128, Infinity, NaN]) {
    expect(() => getGPUSpatialLagImpactsParameterValues({rhoBound})).toThrow(
      /^getGPUSpatialLagImpactsParameterValues rhoBound must be a finite number in \[/
    );
  }
});

it('validates the runtime view format, exact length, exclusivity and output alias at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {options} = createLagImpactRingInputs(4, 2, 0.25, 1);
    const props = {
      ...options,
      id: 'lag-runtime',
      coefficients: createTransientView(graph, 'coefficients', 'float32', 7),
      traces: {
        powerTraces: createTransientView(graph, 'traces', 'float32', 2),
        powerSums: createTransientView(graph, 'sums', 'float32', 2),
        infinityNorm: createTransientView(graph, 'norm', 'float32', 1)
      },
      output: {impacts: createTransientView(graph, 'impacts', 'float32', 6)}
    };
    const parameters = createTransientView(graph, 'parameters', 'float32', 1);
    expect(() => new GPUSpatialLagImpacts({...props, parameters})).not.toThrow();
    expect(() => new GPUSpatialLagImpacts({...props, parameters, rhoBound: 1})).toThrow(
      /^lag-runtime rhoBound and parameters are mutually exclusive/
    );
    expect(
      () =>
        new GPUSpatialLagImpacts({
          ...props,
          parameters: createTransientView(graph, 'two-bounds', 'float32', 2)
        })
    ).toThrow(/^lag-runtime parameters.length must be an integer in \[1, 1\]/);
    expect(
      () =>
        new GPUSpatialLagImpacts({
          ...props,
          parameters: createTransientView(
            graph,
            'wrong-format',
            'uint32',
            1
          ) as unknown as typeof parameters
        })
    ).toThrow(/^lag-runtime parameters must be packed.*float32/);
    expect(
      () =>
        new GPUSpatialLagImpacts({
          ...props,
          parameters: graph.createDataView(props.output.impacts.buffer, {
            format: 'float32',
            length: 1
          })
        })
    ).toThrow(
      /^lag-runtime outputs must not share buffers with inputs: impacts conflicts with parameters/
    );
  } finally {
    device.destroy();
  }
});

it('exposes matching operation ports and rejects two bound sources in either form', () => {
  const {options} = createLagImpactRingInputs(4, 2, 0.25, 1);
  const operationProps = {
    ...options,
    id: 'lag-runtime',
    coefficients: 'coefficients',
    traces: {powerTraces: 'traces', powerSums: 'sums', infinityNorm: 'norm'},
    parameters: 'parameters',
    output: {impacts: 'impacts'}
  };
  for (const Operation of [CPUSpatialLagImpactsOperation, GPUSpatialLagImpactsOperation]) {
    expect(new Operation(operationProps).inputs['parameters']).toBe('parameters');
    expect(() => new Operation({...operationProps, rhoBound: 0.5})).toThrow(
      /^lag-runtime rhoBound and parameters are mutually exclusive/
    );
    expect(() => new Operation({...operationProps, parameters: ''})).toThrow(
      /^lag-runtime.*parameters.*non-empty/
    );
  }
});

it('uses the exclusive runtime bound on abs(rho) times the norm and refuses invalid words', () => {
  const {input, options} = createLagImpactRingInputs(4, 2, -0.25, 2, 2);
  expectRegressionRowsClose(
    computeSpatialLagImpactsOnCPU({...input, parameters: Float32Array.of(0.75)}, options).impacts,
    [2, -0.5, 1.5, -2, 0.5, -1.5],
    0
  );
  for (const rhoBound of [0.5, 0, -1, NaN, Infinity]) {
    const result = computeSpatialLagImpactsOnCPU(
      {...input, parameters: Float32Array.of(rhoBound)},
      options
    );
    expect(result.impacts.every(Number.isNaN)).toBe(true);
  }
  expect(() =>
    computeSpatialLagImpactsOnCPU({...input, parameters: new Float32Array(2)}, options)
  ).toThrow(/^computeSpatialLagImpactsOnCPU parameters.length must be an integer in \[1, 1\]/);
});

it('uses only the first word of a packed CPU fit status', () => {
  const {input, options} = createLagImpactRingInputs(4, 1, 0.25, 1);
  const status = Uint32Array.of(0, 1);
  const expected = Float32Array.of(1, 0.25, 1.25, -1, -0.25, -1.25);
  expect(computeSpatialLagImpactsOnCPU({...input, status}, options).impacts).toEqual(expected);
  status[1] = 42;
  expect(computeSpatialLagImpactsOnCPU({...input, status}, options).impacts).toEqual(expected);
  status[0] = 1;
  expect(
    computeSpatialLagImpactsOnCPU({...input, status}, options).impacts.every(Number.isNaN)
  ).toBe(true);
});

it('admits the exact product below one with either source of the bound', () => {
  const rho = 1 - 2 ** -23;
  const {input, options} = createLagImpactRingInputs(4, 1, rho, 1, 1 + 2 ** -23);
  const expected = Float32Array.of(1, 1, 2, -1, -1, -2);
  const parameters = getGPUSpatialLagImpactsParameterValues({rhoBound: 1});
  expect(computeSpatialLagImpactsOnCPU(input, {...options, rhoBound: 1}).impacts).toEqual(expected);
  expect(computeSpatialLagImpactsOnCPU({...input, parameters}, options).impacts).toEqual(expected);
});

it('keeps the ordinary CPU words when the bound is written again', () => {
  for (const rho of [0.3125, -0.46875]) {
    const coefficient = Math.fround(1.234567);
    const {input, options} = createLagImpactRingInputs(3, 4, rho, coefficient);
    // For these dyadic values the four terms and the signed products fit exactly in float64.
    const expected = Float32Array.from(
      [coefficient, -coefficient].flatMap(value => {
        const direct = value * (1 + rho ** 3);
        const total = value * (1 + rho + rho ** 2 + rho ** 3 + rho ** 4);
        return [direct, total - direct, total];
      })
    );
    const parameters = getGPUSpatialLagImpactsParameterValues();
    const getWords = () =>
      new Uint32Array(
        computeSpatialLagImpactsOnCPU({...input, parameters}, options).impacts.buffer
      );
    const expectedWords = new Uint32Array(expected.buffer);
    expect(getWords()).toEqual(expectedWords);
    parameters[0] = Math.abs(rho);
    expect(
      computeSpatialLagImpactsOnCPU({...input, parameters}, options).impacts.every(Number.isNaN)
    ).toBe(true);
    parameters[0] = 0.75;
    expect(getWords()).toEqual(expectedWords);
  }
});

function executeLagImpactKernelOnCPU(
  {input, options}: ReturnType<typeof createLagImpactRingInputs>,
  rhoBound?: number
): Float32Array {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    const inputView = (name: string, values: Float32Array) => {
      const view = createTransientView(graph, name, 'float32', values.length);
      memory.write(view, values);
      return view;
    };
    const impacts = createTransientView(graph, 'impacts', 'float32', 6);
    const contributor = new GPUSpatialLagImpacts({
      ...options,
      rhoBound,
      coefficients: inputView('coefficients', input.coefficients),
      traces: {
        powerTraces: inputView('traces', input.powerTraces),
        powerSums: inputView('sums', input.powerSums),
        infinityNorm: inputView('norm', input.infinityNorm)
      },
      output: {impacts}
    });
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
    return memory.readFloat32(impacts);
  } finally {
    device.destroy();
  }
}

it.each(EXTREME_LAG_IMPACT_CASES)('agrees with the inverse for $name', ({
  rho,
  coefficient,
  maximumPower,
  inversePower,
  rhoBound,
  rowCount = 4,
  infinityNorm = 1
}) => {
  const fixture = createLagImpactRingInputs(rowCount, maximumPower, rho, coefficient, infinityNorm);
  const {input, options} = fixture;
  const scaledRho = input.coefficients[6] * input.infinityNorm[0];
  const expected = getLagImpactRingExpected(
    rowCount,
    maximumPower,
    scaledRho,
    coefficient,
    inversePower
  );
  if (maximumPower === 2) {
    // The ring has no diagonal entries in either power. Check the inverse oracle's
    // tiny off-diagonal against the two terms written out and factored.
    const offDiagonal = coefficient * scaledRho * (1 + scaledRho);
    expectRegressionRowsClose(
      expected.subarray(0, 3),
      [coefficient, offDiagonal, coefficient + offDiagonal],
      8e-7
    );
  }
  expectRegressionRowsClose(
    computeSpatialLagImpactsOnCPU(input, {...options, rhoBound}).impacts,
    expected,
    3e-6
  );
  expectRegressionRowsClose(executeLagImpactKernelOnCPU(fixture, rhoBound), expected, 3e-6);
});

it.each(LAG_IMPACT_FULL_OVERFLOW_CASES)('matches the finite polynomial when $name', ({
  fixture,
  rhoBound,
  expected,
  relativeTolerance
}) => {
  const {input, options} = fixture;
  const cpu = computeSpatialLagImpactsOnCPU(input, {...options, rhoBound}).impacts;
  expectRegressionRowsClose(cpu, expected, 0);
  expectRegressionRowsClose(
    executeLagImpactKernelOnCPU(fixture, rhoBound),
    expected,
    relativeTolerance
  );
});

it('characterizes the documented GPU limit when full Horner multipliers overflow', () => {
  const {fixture, rhoBound, expected, rounded} = LAG_IMPACT_HORNER_OVERFLOW_CASE;
  const {input, options} = fixture;
  const cpu = computeSpatialLagImpactsOnCPU(input, {...options, rhoBound}).impacts;
  expectRegressionRowsClose(cpu, expected, 0);
  expectRegressionRowsClose(executeLagImpactKernelOnCPU(fixture, rhoBound), rounded, 0);
});
