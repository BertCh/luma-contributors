// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUProbitRegression} from '@luma-contributors/analysis/gpu-spatial-analysis';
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

const CONTRIBUTOR = 'GPUProbitRegression';

const probitRegression: ToolImplementation = {
  contributors: [CONTRIBUTOR],
  difference:
    'WebGPU fits the model in float32 arithmetic, so probabilities, standard errors and iteration counts can differ from CPU results.',
  async run(input) {
    const {rows, signal} = input;
    const device = requireColumnDevice(input);
    const names = getModelFields(input.values);
    checkModelCapacity(device, rows.length, names.length, 'probit');
    const packed = packModel(input, names, 'probit');
    return runColumnGraph(input, 'probit-regression', async context => {
      const {float, unsigned} = createModelStorage(context);
      const fitted = float('fitted', rows.length);
      const coefficients = float('coefficients', names.length + 1);
      const standardErrors = float('standard-errors', names.length + 1);
      const summary = float('summary', 4);
      const status = unsigned('model-status');
      context.graph.add(
        new GPUProbitRegression({
          predictorCount: names.length,
          predictors: float('predictors', packed.predictors).view,
          response: float('response', packed.response).view,
          output: {
            fitted: fitted.view,
            coefficients: coefficients.view,
            standardErrors: standardErrors.view,
            marginalEffects: float('marginal-effects', names.length).view,
            summary: summary.view,
            status: status.view
          }
        })
      );
      await context.submit();
      const [fitCode] = await readUint32Buffer(status.buffer, signal, 1);
      if (fitCode === 4)
        throw new Error(
          'Predictors separate the two outcomes. Include more observations or remove a predictor.'
        );
      checkStatusWord(
        fitCode,
        'WebGPU probit fit (choose the CPU engine or check the outcomes and predictors)'
      );
      const [fittedValues, estimates, errors, report] = await Promise.all([
        readFloat32Buffer(fitted.buffer, signal, rows.length),
        readFloat32Buffer(coefficients.buffer, signal, names.length + 1),
        readFloat32Buffer(standardErrors.buffer, signal, names.length + 1),
        readFloat32Buffer(summary.buffer, signal, 4)
      ]);
      const [count, , , iterations] = report;
      if (count !== packed.completeCount)
        throw new Error('WebGPU probit fit returned unexpected row counts. Choose the CPU engine.');
      return assembleOutcome(
        input,
        names,
        packed,
        {fitted: fittedValues, coefficients: estimates, standardErrors: errors, count, iterations},
        true,
        CONTRIBUTOR
      );
    });
  }
};

export default probitRegression;
