// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUContourBoxplotParameterValues,
  GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH,
  GPUContourBoxplot,
  type GPUContourBoxplotOutput,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createLegend} from '../../text/index';
import {parameters} from './contour-boxplot.parameters';
import {drawRaster} from './support/bands';

const COLUMNS = 57;
const ROWS = 39;
const MEMBERS = [
  [-0.02, 0.01, 0.39],
  [0, -0.01, 0.48],
  [0.02, 0.015, 0.56],
  [-0.015, 0.005, 0.63],
  [0.01, -0.015, 0.71],
  [0.16, 0.035, 0.53]
] as const;

function addDisplay(builder: RunBuilder, output: GPUContourBoxplotOutput) {
  const bands = builder.allocate('boxplot-display', 'uint32', COLUMNS * ROWS);
  builder.graph.add({
    getCommandNodes: graph => [
      createWGSLKernelNode(graph, {
        id: 'contour-boxplot-display',
        operation: 'ContourBoxplotDisplay',
        invocationCount: bands.length,
        bindings: [
          {name: 'median', view: output.median, type: 'u32', access: 'read'},
          {name: 'centralLower', view: output.centralLower, type: 'u32', access: 'read'},
          {name: 'centralUpper', view: output.centralUpper, type: 'u32', access: 'read'},
          {name: 'outerLower', view: output.nonOutlierLower, type: 'u32', access: 'read'},
          {name: 'outerUpper', view: output.nonOutlierUpper, type: 'u32', access: 'read'},
          {name: 'bands', view: bands.view, type: 'u32', access: 'read_write'}
        ],
        body: `
let column = index % ${COLUMNS}u;
let row = index / ${COLUMNS}u;
let cell = medianOffset + index;
var color = 0u;
if (outerUpper[outerUpperOffset + index] > outerLower[outerLowerOffset + index]) { color = 1u; }
if (centralUpper[centralUpperOffset + index] > centralLower[centralLowerOffset + index]) { color = 2u; }
if (median[cell] == 1u) {
  if (column == 0u || column == ${COLUMNS - 1}u || row == 0u || row == ${ROWS - 1}u) {
    color = 3u;
  } else if (median[cell - 1u] * median[cell + 1u] *
             median[cell - ${COLUMNS}u] * median[cell + ${COLUMNS}u] == 0u) {
    color = 3u;
  }
}
bands[bandsOffset + index] = color;`
      })
    ]
  });
  return bands;
}

export default defineOperationRun({
  parameters,
  caption: 'Compare the median contour and uncertainty bands of six synthetic fields.',
  createInputs({world}) {
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      cellSize: [world.width / COLUMNS, world.height / ROWS],
      origin: [0, world.height]
    });
    // Expand the spec's nested and holed masks into scalar fields so the cut can move.
    const samples = MEMBERS.map(([centerX, centerY, radius], member) =>
      Float32Array.from({length: COLUMNS * ROWS}, (_, cell) => {
        const x = (2 * ((cell % COLUMNS) + 0.5)) / COLUMNS - 1;
        const y = (2 * (Math.floor(cell / COLUMNS) + 0.5)) / ROWS - 1;
        const horizontal = x - centerX;
        const vertical = y - centerY;
        const field =
          radius -
          Math.hypot(horizontal, 1.26 * vertical) +
          0.055 * Math.cos(3 * Math.atan2(vertical, horizontal)) +
          0.065 * Math.sin(4.5 * x + 3 * y);
        if (member !== MEMBERS.length - 1) return field;
        const hole = Math.hypot(horizontal + 0.04, vertical + 0.05) - 0.17;
        const island = 0.12 - Math.hypot(x + 0.66, y - 0.25);
        return Math.max(Math.min(field, hole), island);
      })
    );
    return {grid, samples, columns: COLUMNS, rows: ROWS};
  },
  build(builder, {grid, samples}) {
    const memberCount = samples.length;
    const cellCount = COLUMNS * ROWS;
    const source = samples.map((values, member) =>
      builder.upload(`field-${member}`, 'float32', values)
    );
    const members = source.map((field, member) =>
      makeGPURasterBand(field.view, grid, {id: `member-${member}`})
    );
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH
    );
    const raster = (id: string) => builder.allocate(id, 'uint32', cellCount).view;
    const column = (id: string) => builder.allocate(id, 'uint32', memberCount).view;
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const output = {
      depth: builder.allocate('depth', 'float32', memberCount).view,
      rank: column('rank'),
      outliers: column('outliers'),
      medianMember: scalar('median-member'),
      median: raster('median'),
      centralLower: raster('central-lower'),
      centralUpper: raster('central-upper'),
      nonOutlierLower: raster('non-outlier-lower'),
      nonOutlierUpper: raster('non-outlier-upper'),
      validity: raster('validity'),
      topology: {
        componentCounts: column('component-counts'),
        holeCounts: column('hole-counts'),
        validity: column('topology-validity')
      },
      status: {
        complete: scalar('complete'),
        converged: scalar('converged'),
        iterationCount: scalar('iteration-count'),
        iterationLimitReached: scalar('iteration-limit-reached'),
        validCount: scalar('valid-count')
      }
    };
    builder.graph.add(new GPUContourBoxplot({grid, members, parameters: controls.view, output}));
    return {
      outputs: {reference: source[2], bands: addDisplay(builder, output)},
      update: ({isovalue, epsilon}) =>
        controls.write(getGPUContourBoxplotParameterValues({isovalue, epsilon}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust contour depth',
    x: 'isovalue',
    y: 'epsilon',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs, outputs, theme}) => [
    drawRaster(inputs, outputs.reference, {
      context: true,
      range: [-0.6, 0.6],
      smoothing: true,
      alpha: 0.5
    }),
    drawRaster(inputs, outputs.bands, {
      range: [0, 3],
      categories: [
        [0, 0, 0, 0],
        [...theme.categories[0], 0.52],
        theme.categories[3],
        theme.categories[1]
      ]
    }),
    {
      layer: 'text',
      ...createLegend({
        entries: [
          {label: 'Median', swatch: 1},
          {label: 'Central 50%', swatch: 3},
          {label: 'Non-outlier band', swatch: 0}
        ]
      })
    }
  ]
});
