// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUGlobalPoissonGLMParameterValues,
  GPUGlobalPoissonGLM
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {ToolImplementation} from '../types';
import {requireColumnDevice, runColumnGraph} from './column-graph';
import {
  assembleOutcome,
  checkModelCapacity,
  createModelStorage,
  getModelFields,
  packModel
} from './gs-2-model';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTOR = 'GPUGlobalPoissonGLM';

const poissonRegression: ToolImplementation = {
  contributors: [CONTRIBUTOR],
  difference:
    'WebGPU can reject nearly collinear predictors that the CPU can fit. Fitted counts and iteration counts can differ slightly between engines.',
  async run(input) {
    const {rows, signal} = input;
    const device = requireColumnDevice(input);
    const names = getModelFields(input.values);
    checkModelCapacity(device, rows.length, names.length, 'poisson');
    const packed = packModel(input, names, 'poisson');
    return runColumnGraph(input, 'poisson-regression', async context => {
      const {float, unsigned} = createModelStorage(context);
      const fitted = float('fitted-means', rows.length);
      const coefficients = float('coefficients', names.length + 1);
      const validity = unsigned('validity');
      const validCount = unsigned('valid-count');
      const invalidCount = unsigned('invalid-count');
      const iterationCount = unsigned('iteration-count');
      const converged = unsigned('converged');
      const iterationLimitReached = unsigned('iteration-limit');
      const code = unsigned('model-code');
      context.graph.add(
        new GPUGlobalPoissonGLM({
          predictorCount: names.length,
          predictors: float('predictors', packed.predictors).view,
          response: float('response', packed.response).view,
          offset: packed.offset && float('log-exposure', packed.offset).view,
          parameters: float('parameters', getGPUGlobalPoissonGLMParameterValues()).view,
          output: {
            fittedMeans: fitted.view,
            coefficients: coefficients.view,
            validity: validity.view,
            status: {
              validCount: validCount.view,
              invalidCount: invalidCount.view,
              iterationCount: iterationCount.view,
              converged: converged.view,
              iterationLimitReached: iterationLimitReached.view,
              code: code.view
            }
          }
        })
      );
      await context.submit();
      const [fitCode, valid, count, excluded, iterations, convergence, iterationLimit] =
        await Promise.all(
          [
            code,
            validity,
            validCount,
            invalidCount,
            iterationCount,
            converged,
            iterationLimitReached
          ].map(({buffer}) => readUint32Buffer(buffer, signal, 1).then(words => words[0]))
        );
      checkStatusWord(
        fitCode,
        'WebGPU Poisson fit (choose the CPU engine or check predictors and exposure)'
      );
      if (valid !== 1 || convergence !== 1 || iterationLimit !== 0)
        throw new Error(
          'WebGPU Poisson fit did not converge. Choose the CPU engine or check predictors and exposure.'
        );
      if (count !== packed.completeCount || count + excluded !== rows.length)
        throw new Error(
          'WebGPU Poisson fit returned unexpected row counts. Choose the CPU engine.'
        );
      const [fittedMeans, estimates] = await Promise.all([
        readFloat32Buffer(fitted.buffer, signal, rows.length),
        readFloat32Buffer(coefficients.buffer, signal, names.length + 1)
      ]);
      return assembleOutcome(
        input,
        names,
        packed,
        {fitted: fittedMeans, coefficients: estimates, count, iterations},
        false,
        CONTRIBUTOR
      );
    });
  }
};

export default poissonRegression;
