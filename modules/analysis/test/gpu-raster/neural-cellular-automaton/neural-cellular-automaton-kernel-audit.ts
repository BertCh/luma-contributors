// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUNeuralCellularAutomaton} from '../../../src/raster-analysis/neural-cellular-automaton/gpu-neural-cellular-automaton';
import {
  getGPUNeuralCellularAutomatonNetworkLayout,
  MAXIMUM_NEURAL_CELLULAR_AUTOMATON_CHANNELS,
  MAXIMUM_NEURAL_CELLULAR_AUTOMATON_HIDDEN_WIDTH,
  MAXIMUM_NEURAL_CELLULAR_AUTOMATON_STEPS,
  NEURAL_CELLULAR_AUTOMATON_PARAMETER_COUNT
} from '../../../src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters';
import type {KernelAuditCase} from '../../analysis-core/kernel-audit/kernel-audit-context';

export const NEURAL_CELLULAR_AUTOMATON_AUDIT_CASE: KernelAuditCase = {
  exportName: 'GPUNeuralCellularAutomaton',
  name: 'maximal channels, hidden width and step capacity on the largest fitting square',
  build(context) {
    const {graph, view} = context;
    const width = 43;
    const height = 43;
    const channelCount = MAXIMUM_NEURAL_CELLULAR_AUTOMATON_CHANNELS;
    const hiddenWidth = MAXIMUM_NEURAL_CELLULAR_AUTOMATON_HIDDEN_WIDTH;
    const length = width * height * channelCount;
    const storage = (id: string, wordCount: number) =>
      graph.importBuffer({id, byteLength: wordCount * 4, usage: Buffer.STORAGE});
    graph.add(
      context.construct(GPUNeuralCellularAutomaton, {
        grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
        channelCount,
        hiddenWidth,
        maximumSteps: MAXIMUM_NEURAL_CELLULAR_AUTOMATON_STEPS,
        state: graph.createDataView(storage('state', length), {format: 'float32', length}),
        generation: graph.createDataView(storage('generation', 1), {format: 'uint32', length: 1}),
        parameters: view('uint32', NEURAL_CELLULAR_AUTOMATON_PARAMETER_COUNT),
        modelParameters: view(
          'float32',
          getGPUNeuralCellularAutomatonNetworkLayout(channelCount, hiddenWidth).parameterCount
        ),
        output: {status: {iterationCount: view('uint32', 1), complete: view('uint32', 1)}}
      })
    );
  }
};
