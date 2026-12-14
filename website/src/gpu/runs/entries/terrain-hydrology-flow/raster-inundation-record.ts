// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {
  getGPURasterInundationRecordParameterValues,
  GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH,
  GPURasterInundationRecord
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-inundation-record.parameters';

const COLUMNS = 48;
const ROWS = 27;
const CELL_COUNT = COLUMNS * ROWS;
const SAMPLE_COUNT = 5;
const GRAVITY = 9.81;
const WAVE_SPEED = Math.sqrt(GRAVITY * 4);

export default defineOperationRun({
  parameters,
  caption: 'Color shows seconds above the chosen depth. Grey shows the final sampled depth.',
  createInputs() {
    // Sample the Ritter solution along a winding synthetic channel.
    return Float64Array.from({length: CELL_COUNT}, (_, cell) => {
      const east = ((cell % COLUMNS) + 0.5) / COLUMNS;
      const north = 1 - (Math.floor(cell / COLUMNS) + 0.5) / ROWS;
      const channel = 0.5 + 0.19 * Math.sin(2 * Math.PI * east);
      return 4 + 34 * east + 74 * Math.abs(north - channel) ** 1.25;
    });
  },
  build(builder, distances) {
    const {graph} = builder;
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS});
    const output = {
      statistics: builder.allocate('statistics', 'float32', 6 * CELL_COUNT).view,
      steps: builder.allocate('steps', 'uint32', 2 * CELL_COUNT).view,
      validity: builder.allocate('validity', 'uint32', CELL_COUNT).view
    };
    graph.add(GPURasterInundationRecord.getResetCommandNodes(graph, output));
    const frames = Array.from({length: SAMPLE_COUNT}, (_, stepIndex) => {
      const id = `flood-sample-${stepIndex}`;
      const depthBuffer = builder.allocate(`${id}-depth`, 'float32', CELL_COUNT);
      const speedBuffer = builder.allocate(`${id}-speed`, 'float32', CELL_COUNT);
      const settings = builder.allocate(
        `${id}-settings`,
        'uint32',
        GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH
      );
      const record = new GPURasterInundationRecord({
        id,
        grid,
        depth: makeGPURasterBand(depthBuffer.view, grid),
        velocityMagnitude: makeGPURasterBand(speedBuffer.view, grid),
        parameters: settings.view,
        output
      });
      graph.add(record);
      return {depthBuffer, speedBuffer, settings, record};
    });
    const lastFrame = frames[SAMPLE_COUNT - 1];
    const source: GraphDataView<'float32'> = lastFrame.record.getOutputViews(graph).durationSeconds;
    const duration = builder.allocate('duration-seconds', 'float32', CELL_COUNT);
    graph.add({
      type: 'copy',
      id: 'draw-duration-plane',
      resources: [
        {buffer: source, usage: 'copy-source'},
        {buffer: duration.view, usage: 'copy-destination'}
      ],
      compile: () => ({
        encode: ({commandEncoder, getBuffer}) => {
          commandEncoder.copyBufferToBuffer({
            sourceBuffer: getBuffer(source),
            sourceOffset: source.byteOffset,
            destinationBuffer: getBuffer(duration.view),
            size: source.length * source.rowByteLength
          });
        }
      })
    } satisfies GPUCommandGraphCopyNode);
    const depth = new Float32Array(CELL_COUNT);
    const speed = new Float32Array(CELL_COUNT);
    let previousTimeStepSeconds: number | undefined;
    return {
      outputs: {depth: lastFrame.depthBuffer, duration},
      update({timeStepSeconds, durationDepthThreshold}) {
        frames.forEach(({depthBuffer, speedBuffer, settings}, stepIndex) => {
          const parameterValues = getGPURasterInundationRecordParameterValues({
            stepIndex,
            timeStepSeconds,
            durationDepthThreshold
          });
          if (timeStepSeconds !== previousTimeStepSeconds) {
            const seconds = (stepIndex + 1) * timeStepSeconds;
            for (let cell = 0; cell < CELL_COUNT; cell++) {
              const similarity = distances[cell] / seconds;
              const wet = similarity < 2 * WAVE_SPEED;
              depth[cell] = wet ? (2 * WAVE_SPEED - similarity) ** 2 / (9 * GRAVITY) : 0;
              speed[cell] = wet ? (2 / 3) * (WAVE_SPEED + similarity) : 0;
            }
            depthBuffer.write(depth);
            speedBuffer.write(speed);
          }
          settings.write(parameterValues);
        });
        previousTimeStepSeconds = timeStepSeconds;
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'interval and threshold',
    x: 'timeStepSeconds',
    y: 'durationDepthThreshold',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `${values['timeStepSeconds'].toFixed(2)} s · threshold ${values['durationDepthThreshold'].toFixed(2)} m`
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.depth,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'grey',
      range: [0, 1.8],
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.duration,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, SAMPLE_COUNT * 2.5],
      fade: true,
      smoothing: true
    }
  ]
});
