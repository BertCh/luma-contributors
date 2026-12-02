// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURepresentationErrorReportParameterValues,
  GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH,
  GPURepresentationErrorReport,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes, formatNumber} from '../../interaction';
import {parameters} from './representation-error.parameters';

const WIDTH = 63;
const HEIGHT = 37;
const TILE_SIZE = 8;
const TILE_COLUMNS = Math.ceil(WIDTH / TILE_SIZE);
const TILE_COUNT = TILE_COLUMNS * Math.ceil(HEIGHT / TILE_SIZE);
const CELL_COUNT = WIDTH * HEIGHT;

export default defineOperationRun({
  parameters,
  caption: 'Tile brightness shows PSNR. Orange bars show the share of pairs over tolerance.',
  createInputs() {
    // Like the clipped-tile GPU fixture, the bands share a grid and have independent masks.
    const reference = new Float32Array(CELL_COUNT);
    const reconstructed = new Float32Array(CELL_COUNT);
    const referenceValidity = new Uint32Array(CELL_COUNT);
    const reconstructedValidity = new Uint32Array(CELL_COUNT);
    for (let index = 0; index < CELL_COUNT; index++) {
      const horizontal = (index % WIDTH) / (WIDTH - 1);
      const vertical = Math.floor(index / WIDTH) / (HEIGHT - 1);
      const ridge = Math.exp(-28 * (vertical - 0.35 - 0.16 * Math.sin(6 * horizontal)) ** 2);
      reference[index] = 10 + 3 * Math.sin(8 * horizontal + 5 * vertical) + 6 * ridge;
      reconstructed[index] = 2 * Math.round(reference[index] / 2) - 4 * ridge + 2 * horizontal;
      referenceValidity[index] = Number(Math.hypot(horizontal - 0.18, vertical - 0.24) > 0.13);
      reconstructedValidity[index] = Number(Math.hypot(horizontal - 0.23, vertical - 0.28) > 0.13);
    }
    return {reference, reconstructed, referenceValidity, reconstructedValidity};
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: WIDTH, height: HEIGHT});
    const reference = builder.upload('reference', 'float32', inputs.reference);
    const reconstructed = builder.upload('reconstructed', 'float32', inputs.reconstructed);
    const table = (name: string, length: number) => ({
      metrics: builder.allocate(`${name}-metrics`, 'float32x4', length),
      counts: builder.allocate(`${name}-counts`, 'uint32x4', length),
      diagnostics: builder.allocate(`${name}-diagnostics`, 'uint32x4', length)
    });
    const tiles = table('tiles', TILE_COUNT);
    const global = table('global', 1);
    const controls = builder.allocate(
      'settings',
      'float32',
      GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPURepresentationErrorReport({
        grid,
        tileSize: TILE_SIZE,
        reference: makeGPURasterBand(reference.view, grid, {
          id: 'reference',
          validity: builder.upload('reference-mask', 'uint32', inputs.referenceValidity).view
        }),
        reconstructed: makeGPURasterBand(reconstructed.view, grid, {
          id: 'reconstructed',
          validity: builder.upload('reconstructed-mask', 'uint32', inputs.reconstructedValidity)
            .view
        }),
        parameters: controls.view,
        output: {
          tiles: {
            metrics: tiles.metrics.view,
            counts: tiles.counts.view,
            diagnostics: tiles.diagnostics.view
          },
          global: {
            metrics: global.metrics.view,
            counts: global.counts.view,
            diagnostics: global.diagnostics.view
          },
          status: {
            validity: builder.allocate('validity', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );

    // Expand only the display to pixel resolution so right and bottom tiles keep their true widths.
    const colors = builder.allocate('tile-colors', 'float32x4', CELL_COUNT);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'draw-error-tiles',
          operation: 'RepresentationErrorDisplay',
          invocationCount: CELL_COUNT,
          bindings: [
            {name: 'metrics', view: tiles.metrics.view, type: 'f32', access: 'read'},
            {name: 'counts', view: tiles.counts.view, type: 'u32', access: 'read'},
            {name: 'diagnostics', view: tiles.diagnostics.view, type: 'u32', access: 'read'},
            {name: 'colors', view: colors.view, type: 'f32', access: 'read_write'}
          ],
          body: `
let column = index % ${WIDTH}u;
let row = index / ${WIDTH}u;
let tileColumn = column / ${TILE_SIZE}u;
let tileRow = row / ${TILE_SIZE}u;
let tile = 4u * (tileRow * ${TILE_COLUMNS}u + tileColumn);
let localColumn = column % ${TILE_SIZE}u;
let localRow = row % ${TILE_SIZE}u;
let tileWidth = min(${TILE_SIZE}u, ${WIDTH}u - tileColumn * ${TILE_SIZE}u);
let tileHeight = min(${TILE_SIZE}u, ${HEIGHT}u - tileRow * ${TILE_SIZE}u);
var color = vec4f(0.04, 0.05, 0.07, 1.0);
if (diagnostics[diagnosticsOffset + tile + 2u] != 0u && localRow != 0u && localColumn != 0u) {
  let psnr = metrics[metricsOffset + tile + 2u];
  let brightness = select(clamp(psnr / 42.0, 0.0, 1.0), 1.0, diagnostics[diagnosticsOffset + tile + 1u] != 0u);
  color = vec4f(mix(vec3f(0.018, 0.06, 0.17), vec3f(0.26, 0.92, 0.82), brightness), 1.0);
  if (localRow == tileHeight - 1u) {
    let fraction = f32(diagnostics[diagnosticsOffset + tile]) / f32(counts[countsOffset + tile]);
    let fill = clamp(fraction * f32(tileWidth - 1u) - f32(localColumn - 1u), 0.0, 1.0);
    color = vec4f(mix(color.rgb * 0.45, vec3f(1.0, 0.38, 0.055), fill), 1.0);
  }
}
let targetIndex = colorsOffset + 4u * index;
for (var component = 0u; component < 4u; component += 1u) {
  colors[targetIndex + component] = color[component];
}`
        })
      ]
    });
    return {
      outputs: {
        reference,
        colors,
        globalMetrics: global.metrics,
        globalDiagnostics: global.diagnostics
      },
      update: ({dataRange, tolerance}) =>
        controls.write(getGPURepresentationErrorReportParameterValues({dataRange, tolerance}))
    };
  },
  interaction: bindAxes<
    unknown,
    {globalMetrics: RunBuffer<'float32x4'>; globalDiagnostics: RunBuffer<'uint32x4'>}
  >(parameters, {
    kind: 'pad',
    hint: 'set error controls',
    x: 'tolerance',
    y: 'dataRange',
    decorate: (_, pointer, {outputs, peek}) => {
      const metrics = peek(outputs.globalMetrics);
      const diagnostics = peek(outputs.globalDiagnostics);
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          metrics && diagnostics && diagnostics[2]
            ? `PSNR ${formatNumber(metrics[2], 1)} dB · ${diagnostics[0]} over`
            : undefined
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'raster', values: outputs.reference, columns: WIDTH, rows: HEIGHT, context: true},
    {layer: 'image', colors: outputs.colors, columns: WIDTH, rows: HEIGHT, smoothing: false}
  ]
});
