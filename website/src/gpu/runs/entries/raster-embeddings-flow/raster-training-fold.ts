// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPURasterTrainingFold} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {
  addSamplePositions,
  addTrainingSamples,
  createTrainingRaster,
  trainingBlockLayer
} from './raster-training-samples';
import {parameters} from './raster-training-fold.parameters';

export default defineOperationRun({
  parameters,
  caption:
    'Bright dots mark admitted rows. The supplied training mask also excludes nearby blocks.',
  createInputs: createTrainingRaster,
  build(builder, inputs) {
    const samples = addTrainingSamples(builder, inputs);
    const heldOutFold = builder.allocate('held-out-fold', 'uint32', 1);
    const validity = builder.allocate('fold-validity', 'uint32', samples.ids.length);
    const labels = builder.allocate('fold-labels', 'uint32', samples.ids.length);
    const blockTraining = builder.upload(
      'block-training',
      'uint32',
      // Holdouts 0 and 2 buffer the middle block. Holdout 1 buffers both neighbours.
      Uint32Array.of(0, 0, 1, 0, 0, 0, 1, 0, 0)
    );
    builder.graph.add(
      new GPURasterTrainingFold({
        samples: samples.output,
        blockTraining: blockTraining.view,
        foldCount: 3,
        heldOutFold: heldOutFold.view,
        output: {validity: validity.view, labels: labels.view}
      })
    );
    const sampledPositions = addSamplePositions(
      builder,
      'sample-positions',
      samples.ids,
      samples.validity,
      inputs.aspect
    );
    const trainingPositions = addSamplePositions(
      builder,
      'training-positions',
      samples.ids,
      validity,
      inputs.aspect
    );
    return {
      outputs: {
        blocks: samples.blocks,
        sampledPositions,
        trainingPositions,
        labels,
        count: samples.count
      },
      update(values) {
        samples.update(values.samplesPerClass, 17);
        heldOutFold.write(Uint32Array.of(values.heldOutFold));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'change the holdout',
    x: 'heldOutFold',
    y: 'samplesPerClass'
  }),
  draw: ({outputs}) => [
    trainingBlockLayer(outputs.blocks),
    {
      layer: 'dots',
      context: true,
      positions: outputs.sampledPositions,
      count: outputs.count,
      radius: 2.8
    },
    {
      layer: 'dots',
      positions: outputs.trainingPositions,
      values: outputs.labels,
      count: outputs.count,
      radius: 4.5
    }
  ]
});
