// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScenarioEnsemble} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldStateLengths
} from '@luma-contributors/analysis/dataframe-analysis';
import type {LabBuffers} from '../src/lab-buffers';
import {SCENARIOS} from './scene-parameters';
import type {addSceneSensor} from './scene-stages';

type ComparisonPort = ReturnType<typeof addSceneSensor>['comparison'];

export function addSceneComparison(
  buffers: LabBuffers,
  observations: readonly [ComparisonPort, ComparisonPort]
) {
  // The ensemble population is two scenarios at one sensor pixel, on separate buffers.
  const configuration = {
    cellCount: 1,
    maximumIterations: SCENARIOS.length,
    binCount: 8,
    thresholdCount: 0
  };
  const lengths = getGPUEnsembleFoldStateLengths(configuration);
  const words = getGPUEnsembleFoldParameterValues(configuration, {
    histogramRange: [0, 8],
    momentUnitExponent: -12
  });
  const summary = {
    ...buffers.status('validCount', 'validity'),
    minimum: buffers.view('float32', 1),
    maximum: buffers.view('float32', 1),
    mean: buffers.view('float32', 1),
    variance: buffers.view('float32', 1),
    standardDeviation: buffers.view('float32', 1),
    status: buffers.status('iterationCount', 'iterationLimitReached', 'complete', 'approximation')
  };
  const {status, ...values} = summary;
  function allocateWords(length: number, data?: Uint32Array) {
    return buffers.buffer(buffers.view('uint32', length, data));
  }
  const ensemble = new GPUScenarioEnsemble({
    id: 'scene-comparison',
    device: buffers.graph.device,
    cellCount: configuration.cellCount,
    scenarioCount: SCENARIOS.length,
    parameterCount: 1,
    maximumModelCommandNodes: 1,
    seed: allocateWords(1),
    batches: SCENARIOS.map(() => ({parameters: buffers.buffer(buffers.view('float32', 1))})),
    // Each forward branch is already in the same command graph, so only declare the fold.
    addModelNodes: () => [],
    fold: {
      binCount: configuration.binCount,
      thresholdCount: configuration.thresholdCount,
      parameters: allocateWords(words.length, words),
      state: {
        moments: allocateWords(lengths.moments),
        histogram: allocateWords(lengths.histogram),
        control: allocateWords(lengths.control),
        parameters: allocateWords(lengths.parameters)
      }
    },
    output: {
      values: observations.map(observation => buffers.buffer(observation.depth)),
      validity: observations.map(observation => buffers.buffer(observation.validity)),
      summary: {
        validCount: buffers.buffer(values.validCount),
        validity: buffers.buffer(values.validity),
        minimum: buffers.buffer(values.minimum),
        maximum: buffers.buffer(values.maximum),
        mean: buffers.buffer(values.mean),
        variance: buffers.buffer(values.variance),
        standardDeviation: buffers.buffer(values.standardDeviation),
        status: {
          iterationCount: buffers.buffer(status.iterationCount),
          iterationLimitReached: buffers.buffer(status.iterationLimitReached),
          complete: buffers.buffer(status.complete),
          approximation: buffers.buffer(status.approximation)
        }
      }
    }
  });
  try {
    buffers.graph.add(ensemble.getSummaryCommandNodes(buffers.graph));
    return {summary, destroy: () => ensemble.destroy()};
  } catch (error) {
    ensemble.destroy();
    throw error;
  }
}
