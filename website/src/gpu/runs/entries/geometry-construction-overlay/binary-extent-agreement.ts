// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUBinaryExtentAgreementParameterValues,
  GPUBinaryExtentAgreement,
  GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './binary-extent-agreement.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Switch the event class or change the 0→1 cell in a synthetic weighted confusion table.',
  createInputs: () => null,
  build(builder) {
    // The headless fixture's weighted cells in reference-row, prediction-column order.
    const confusion = builder.allocate('confusion-mass', 'float32', 4);
    const certified = builder.upload('confusion-complete', 'uint32', Uint32Array.of(1));
    const event = builder.allocate(
      'event-class',
      'uint32',
      GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH
    );
    const metrics = builder.allocate('extent-scores', 'float32x2', 1);
    const complete = builder.allocate('extent-complete', 'uint32', 1);
    builder.graph.add(
      new GPUBinaryExtentAgreement({
        uint32Parameters: event.view,
        agreement: {confusionMatrix: confusion.view, status: {complete: certified.view}},
        output: {metrics: metrics.view, status: {complete: complete.view}}
      })
    );
    return {
      outputs: {confusion, metrics, complete},
      update({positiveClassIndex, confusionMatrix}) {
        event.write(getGPUBinaryExtentAgreementParameterValues({positiveClassIndex}));
        confusion.write(Float32Array.of(2, confusionMatrix, 1, 7));
      }
    };
  },
  async afterRun({outputs, read, upload}) {
    const [metricBytes, statusBytes] = await Promise.all([
      read(outputs.metrics),
      read(outputs.complete)
    ]);
    if (new Uint32Array(statusBytes.buffer, statusBytes.byteOffset, 1)[0] !== 1) return undefined;
    return upload(
      'display-extent-scores',
      'float32',
      new Float32Array(metricBytes.buffer, metricBytes.byteOffset, 2)
    );
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'set class and mass',
    x: 'positiveClassIndex',
    y: 'confusionMatrix',
    decorate: ({positiveClassIndex, confusionMatrix}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Event ${positiveClassIndex} · 0→1 mass ${confusionMatrix}`
    })
  }),
  draw: ({outputs, extra}) => [
    {
      layer: 'chart',
      kind: 'bars',
      context: true,
      values: outputs.confusion,
      range: [0, 8],
      rectangle: [0.08, 0.23, 0.54, 0.76]
    },
    {
      layer: 'text',
      context: true,
      labels: [
        {text: 'Cell mass', at: [0.31, 0.16], space: 'canvas'},
        ...['0→0', '0→1', '1→0', '1→1'].map((label, index) => ({
          text: label,
          at: [0.1375 + index * 0.115, 0.81] as const,
          space: 'canvas' as const
        }))
      ]
    },
    ...(extra
      ? [
          {
            layer: 'chart' as const,
            kind: 'bars' as const,
            values: extra,
            range: [0, 2] as const,
            rectangle: [0.62, 0.23, 0.92, 0.76] as const
          },
          {
            layer: 'text' as const,
            labels: [
              {text: 'Scores', at: [0.77, 0.16] as const, space: 'canvas' as const},
              {text: 'CSI', at: [0.695, 0.81] as const, space: 'canvas' as const},
              {text: 'Bias', at: [0.845, 0.81] as const, space: 'canvas' as const}
            ]
          }
        ]
      : [])
  ]
});
