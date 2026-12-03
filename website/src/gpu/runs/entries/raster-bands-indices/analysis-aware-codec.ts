// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUAnalysisAwareCodecParameterValues,
  GPU_ANALYSIS_AWARE_CODEC_PARAMETER_LENGTH,
  GPUAnalysisAwareCodecSelection,
  type GPUAnalysisAwareCodecTask,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes, formatNumber} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './analysis-aware-codec.parameters';
import {toUint32Array} from './support/gestures';

const WIDTH = 5;
const HEIGHT = 3;
const CANDIDATES = [{kind: 'bc4'}, {kind: 'uncompressed'}] as const;
const CODEC_NAMES = ['BC4', 'Raw'];
const ERROR_PLOT = [0.06, 0.23, 0.46, 0.72] as const;
const PAYLOAD_PLOT = [0.54, 0.23, 0.94, 0.72] as const;
const ERROR_RANGE = [0, 0.1] as const;
const PAYLOAD_RANGE = [0, WIDTH * HEIGHT * 8] as const;

type Outputs = {
  error: RunBuffer<'float32'>;
  encodedByteLength: RunBuffer<'uint32'>;
  selectedCandidateIndex: RunBuffer<'uint32'>;
};

export default defineOperationRun({
  parameters,
  caption: 'The smallest payload within the class disagreement tolerance wins.',
  createInputs() {
    // The headless fixture has a near-threshold pair, a partial block and one masked cell.
    return {
      values: Float32Array.of(0, 1, 2, 3, 20, 4, 5, 6, 7, 999, 3.4, 3.6, 0, 7, 22),
      validity: Uint32Array.from({length: WIDTH * HEIGHT}, (_, index) => Number(index !== 9))
    };
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: WIDTH, height: HEIGHT});
    const band = makeGPURasterBand(builder.upload('source', 'float32', inputs.values).view, grid, {
      validity: builder.upload('source-validity', 'uint32', inputs.validity).view
    });
    const threshold = builder.allocate('threshold', 'float32', 1);
    const controls = builder.allocate(
      'tolerance',
      'float32',
      GPU_ANALYSIS_AWARE_CODEC_PARAMETER_LENGTH
    );
    const task: GPUAnalysisAwareCodecTask = {
      kind: 'classification',
      rowCount: WIDTH * HEIGHT,
      estimatedCommandNodeCount: 1,
      inputs: {threshold: threshold.view},
      getCommandNodes(graph, {id, band, inputs, result}) {
        const mask = band.validity;
        return [
          createWGSLKernelNode(graph, {
            id,
            operation: 'CodecThresholdClassification',
            invocationCount: this.rowCount,
            bindings: [
              {name: 'sourceValues', view: band.storage.values, type: 'f32', access: 'read'},
              ...(mask
                ? [{name: 'sourceMask', view: mask, type: 'u32', access: 'read'} as const]
                : []),
              {name: 'threshold', view: inputs.threshold, type: 'f32', access: 'read'},
              {name: 'labels', view: result.values, type: 'u32', access: 'read_write'},
              {name: 'validity', view: result.validity, type: 'u32', access: 'read_write'},
              {name: 'complete', view: result.status.complete, type: 'u32', access: 'read_write'}
            ],
            body: /* wgsl */ `
let value = sourceValues[sourceValuesOffset + index];
let finite = (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
let present = finite${mask ? ' && sourceMask[sourceMaskOffset + index] != 0u' : ''};
labels[labelsOffset + index] = select(0xffffffffu, u32(value >= threshold[thresholdOffset]), present);
validity[validityOffset + index] = u32(present);
if (index == 0u) { complete[completeOffset] = 1u; }
`
          })
        ];
      }
    };
    const words = (id: string, length = 1) => builder.allocate(id, 'uint32', length);
    const error = builder.allocate('error', 'float32', CANDIDATES.length);
    const encodedByteLength = words('encoded-byte-length', CANDIDATES.length);
    const selectedCandidateIndex = words('selected-candidate-index');
    builder.graph.add(
      new GPUAnalysisAwareCodecSelection({
        grid,
        band,
        task,
        candidates: CANDIDATES,
        parameters: controls.view,
        output: {
          table: {
            encodedByteLength: encodedByteLength.view,
            error: error.view,
            count: words('count', CANDIDATES.length).view,
            validity: words('table-validity', CANDIDATES.length).view,
            withinTolerance: words('within-tolerance', CANDIDATES.length).view
          },
          selectedCandidateIndex: selectedCandidateIndex.view,
          status: {
            complete: words('complete').view,
            validity: words('validity').view,
            approximation: words('approximation').view
          }
        }
      })
    );
    return {
      outputs: {error, encodedByteLength, selectedCandidateIndex},
      update: settings => {
        threshold.write(Float32Array.of(settings['task.inputs.threshold']));
        controls.write(getGPUAnalysisAwareCodecParameterValues({tolerance: settings.tolerance}));
      }
    };
  },
  async afterRun({outputs}) {
    return toUint32Array(await outputs.selectedCandidateIndex.buffer.readAsync())[0];
  },
  interaction: bindAxes<unknown, Outputs>(parameters, {
    kind: 'pad',
    hint: 'tolerance and threshold',
    x: 'tolerance',
    y: 'task.inputs.threshold',
    decorate: (_, pointer, {outputs, peek}) => {
      const error = peek(outputs.error);
      const payload = peek(outputs.encodedByteLength);
      const selected = peek(outputs.selectedCandidateIndex)?.[0];
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          error && payload && selected !== undefined && CODEC_NAMES[selected]
            ? `${CODEC_NAMES[selected]} wins · BC4 ${formatNumber(error[0] * 100, 1)}% · ${payload[selected]} B`
            : 'Comparing BC4 and raw'
      };
    }
  }),
  draw: ({outputs, values, world, extra}) => {
    const errorAxes = createChartAxes({
      rectangle: getChartRectangle(world, ERROR_PLOT),
      x: {categories: CODEC_NAMES},
      y: {
        range: ERROR_RANGE,
        ticks: [0, 0.05, 0.1],
        format: value => `${value * 100}%`,
        title: 'Error'
      },
      references: [{value: values.tolerance, label: 'Tolerance'}]
    });
    const payloadAxes = createChartAxes({
      rectangle: getChartRectangle(world, PAYLOAD_PLOT),
      x: {categories: CODEC_NAMES},
      y: {range: PAYLOAD_RANGE, ticks: [0, 60, 120], title: 'Bytes'}
    });
    const winner = extra === undefined ? undefined : CODEC_NAMES[extra];
    return [
      {layer: 'text', ...errorAxes.grid},
      {layer: 'text', ...payloadAxes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.error,
        rectangle: ERROR_PLOT,
        range: ERROR_RANGE
      },
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.encodedByteLength,
        rectangle: PAYLOAD_PLOT,
        range: PAYLOAD_RANGE,
        ramp: 'sequential'
      },
      {layer: 'text', ...errorAxes},
      {layer: 'text', ...payloadAxes},
      {
        layer: 'text',
        labels: winner
          ? [
              {
                text: `${winner} selected`,
                at: [world.width / 2, 0.92],
                role: 'title',
                anchor: 'top'
              }
            ]
          : []
      }
    ];
  }
});
