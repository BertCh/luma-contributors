// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPUProbitRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-probit-regression-operation';
import {
  GPUProbitRegression,
  type GPUProbitRegressionProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-probit-regression';
import {GPUProbitRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-probit-regression-operation';
import {getGPUProbitRegressionParameterValues} from '../../../src/gpu-spatial-analysis/spatial-regression/probit-regression-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  createProbitRuntimeInput,
  createProbitRuntimeOperationProps,
  PROBIT_RUNTIME_ITERATION_BUDGET,
  PROBIT_RUNTIME_TIGHT_TOLERANCE,
  solveProbitRuntimeReference
} from './probit-runtime-parameters-reference';

function addProbit(
  fixture: ReturnType<typeof makeSpatialFixture>,
  settings: Pick<GPUProbitRegressionProps, 'parameters' | 'tolerance'>
) {
  const {predictors, response} = createProbitRuntimeInput();
  const output = {
    coefficients: fixture.view('float32', new Float32Array(2)),
    standardErrors: fixture.view('float32', new Float32Array(2)),
    fitted: fixture.view('float32', new Float32Array(response.length)),
    marginalEffects: fixture.view('float32', new Float32Array(1)),
    summary: fixture.view('float32', new Float32Array(4)),
    status: fixture.view('uint32', new Uint32Array(1))
  };
  fixture.graph.add(
    new GPUProbitRegression({
      predictors: fixture.view('float32', predictors).view,
      predictorCount: 1,
      response: fixture.view('float32', response).view,
      maximumIterations: PROBIT_RUNTIME_ITERATION_BUDGET,
      ...settings,
      output: {
        coefficients: output.coefficients.view,
        standardErrors: output.standardErrors.view,
        fitted: output.fitted.view,
        marginalEffects: output.marginalEffects.view,
        summary: output.summary.view,
        status: output.status.view
      }
    })
  );
  return output;
}

async function readOutputWords(output: ReturnType<typeof addProbit>) {
  return Object.fromEntries(
    await Promise.all(
      Object.entries(output).map(
        async ([name, {buffer}]) => [name, await readIntegers(buffer)] as const
      )
    )
  );
}

function expectReference(
  outputs: Readonly<Record<string, ArrayLike<number>>>,
  reference: ReturnType<typeof solveProbitRuntimeReference>
) {
  expect(Array.from(outputs['status'])).toEqual(reference.status);
  for (const [name, expected] of Object.entries(reference)) {
    if (name === 'status') continue;
    const actual = outputs[name];
    expect(actual).toHaveLength(expected.length);
    for (const [index, value] of expected.entries()) {
      const label = `${name}[${index}]`;
      if (Number.isNaN(value)) {
        expect(actual[index], label).toBeNaN();
      } else if (name === 'summary' && (index === 0 || index === 3)) {
        expect(actual[index], label).toBe(value);
      } else {
        expect(Number.isFinite(actual[index]), label).toBe(true);
        expect(Math.abs(actual[index] - value), label).toBeLessThan(1e-4);
      }
    }
  }
}

it('replays probit tolerance changes with the same words as separate scalar fits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'probit-runtime-parameters',
    format: 'float32',
    length: 2,
    values: Float32Array.of(PROBIT_RUNTIME_TIGHT_TOLERANCE, 0)
  });
  try {
    // The first word is a sentinel. Reading it instead of the view's word exhausts both fits.
    const parameterBuffer = parameters.importToGraph(fixture.graph).buffer;
    const parameterView = fixture.graph.createDataView(parameterBuffer, {
      format: 'float32',
      length: 1,
      byteOffset: Float32Array.BYTES_PER_ELEMENT
    });
    const runtimeOutput = addProbit(fixture, {
      parameters: parameterView,
      tolerance: PROBIT_RUNTIME_TIGHT_TOLERANCE
    });
    // Loose then tight also checks that a successful first submission cannot leave finite
    // standard errors or a stale converged status on the unfinished second submission.
    const submissions = [
      // Without the shader's cap, this raw word would let the fit stop on update four.
      {tolerance: 1e-2, threshold: 1e-5, values: Float32Array.of(1e-2)},
      {
        tolerance: PROBIT_RUNTIME_TIGHT_TOLERANCE,
        threshold: PROBIT_RUNTIME_TIGHT_TOLERANCE,
        values: getGPUProbitRegressionParameterValues({tolerance: PROBIT_RUNTIME_TIGHT_TOLERANCE})
      }
    ];
    for (const [submission, {tolerance, threshold, values}] of submissions.entries()) {
      parameters.write(values, 1);
      await fixture.run();
      const runtimeWords = await readOutputWords(runtimeOutput);
      const runtimeValues = Object.fromEntries(
        Object.entries(runtimeWords).map(
          ([name, words]) =>
            [
              name,
              name === 'status' ? words : new Float32Array(Uint32Array.from(words).buffer)
            ] as const
        )
      );
      expectReference(runtimeValues, solveProbitRuntimeReference(threshold));

      const reconstruction = makeSpatialFixture(device);
      try {
        const scalarOutput = addProbit(reconstruction, {tolerance});
        await reconstruction.run();
        expect(runtimeWords).toEqual(await readOutputWords(scalarOutput));
      } finally {
        reconstruction.destroy();
      }

      if (submission === 0) {
        // The iterates are identical at both thresholds. Poison these words so replay has to
        // publish them again. Keep status and errors from the first fit to check their transition.
        for (const {buffer, view} of [
          runtimeOutput.coefficients,
          runtimeOutput.fitted,
          runtimeOutput.marginalEffects,
          runtimeOutput.summary
        ]) {
          buffer.write(new Uint32Array(view.length).fill(0x7f800000));
        }
      }
    }
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

it('uses the named parameter instead of the scalar in both probit operations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {predictors, response} = createProbitRuntimeInput();
  const props = createProbitRuntimeOperationProps();
  for (const [threshold, parameterValues] of [
    [1e-5, Float32Array.of(1e-2)],
    [
      PROBIT_RUNTIME_TIGHT_TOLERANCE,
      getGPUProbitRegressionParameterValues({tolerance: PROBIT_RUNTIME_TIGHT_TOLERANCE})
    ]
  ] as const) {
    const reference = solveProbitRuntimeReference(threshold);
    for (const Operation of [GPUProbitRegressionOperation, CPUProbitRegressionOperation]) {
      const result = await runOperationGraph(device, {
        inputs: {
          predictors: {format: 'float32', values: predictors},
          response: {format: 'float32', values: response},
          [props.parameters]: {format: 'float32', values: parameterValues}
        },
        operations: [new Operation({...props, tolerance: PROBIT_RUNTIME_TIGHT_TOLERANCE})],
        outputs: Object.values(props.output)
      });
      expectReference(result, reference);
    }
  }
});
