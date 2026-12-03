// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterConnectedComponents,
  GPU_RASTER_COMPONENT_NO_LABEL,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-connected-components.parameters';
import {drawRaster} from './support/bands';
import {getCellBox} from './support/gestures';
import {HIGHLIGHT_CATEGORIES} from './support/labels';

export default defineOperationRun({
  parameters,
  rebuildOn: ['connectivity', 'labelMode'],
  buildCache: 4,
  caption: 'Equal-class patches join across corners only with 8-connectivity.',
  createInputs({world}) {
    const columns = 27;
    const rows = 19;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    // Enlarge the GPU spec's checkerboard, with interior masked cells to show holes.
    const classes = Uint32Array.from({length: columns * rows}, (_, cell) => {
      const column = cell % columns;
      const row = Math.floor(cell / columns);
      if (column % 8 === 1 && row % 8 === 1) return GPU_RASTER_COMPONENT_NO_LABEL;
      return (Math.floor(column / 4) + Math.floor(row / 4)) % 2;
    });
    const centers = new Float32Array(classes.length * 2);
    for (let cell = 0; cell < classes.length; cell++) {
      centers.set(
        getRasterCellCenter(
          columns,
          rows,
          [0, 0, world.width, world.height],
          cell % columns,
          Math.floor(cell / columns)
        ),
        cell * 2
      );
    }
    return {columns, rows, grid, classes, centers: createPointIndex(centers), probeCell: -1};
  },
  build(builder, inputs, values) {
    const cellCount = inputs.classes.length;
    const classes = builder.upload('classes', 'uint32', inputs.classes);
    const labels = builder.allocate('labels', 'uint32', cellCount);
    const highlight = builder.allocate('highlight', 'uint32', cellCount);
    const column = (name: string) => builder.allocate(name, 'uint32', cellCount);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const ids = column('ids');
    const sizes = column('cell-count');
    const count = builder.allocate('count', 'uint32', 1);
    builder.graph.add(
      new GPURasterConnectedComponents({
        grid: inputs.grid,
        input: makeGPURasterBand(classes.view, inputs.grid, {id: 'classes'}),
        connectivity: values.connectivity === 0 ? 4 : 8,
        labelMode: values.labelMode === 0 ? 'minimum-cell' : 'dense',
        output: {
          labels: labels.view,
          validity: column('validity').view,
          components: {
            ids: ids.view,
            classValues: column('class-values').view,
            cellCount: sizes.view,
            minimumColumn: column('minimum-column').view,
            minimumRow: column('minimum-row').view,
            maximumColumn: column('maximum-column').view,
            maximumRow: column('maximum-row').view,
            touchesRasterEdge: column('touches-raster-edge').view,
            status: {
              count: count.view,
              requiredCount: scalar('required-count'),
              overflow: scalar('overflow'),
              componentCount: scalar('component-count'),
              iterationCount: scalar('iteration-count'),
              converged: scalar('converged'),
              iterationLimitReached: scalar('iteration-limit-reached'),
              complete: scalar('complete')
            }
          }
        }
      })
    );
    return {outputs: {classes, labels, highlight, ids, sizes, count}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a component',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, world, values, peek}) {
      const cell = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = cell;
      const glyphs = [
        getCellBox(inputs, world, cell % inputs.columns, Math.floor(cell / inputs.columns))
      ];
      const labels = peek(outputs.labels);
      const ids = peek(outputs.ids);
      const sizes = peek(outputs.sizes);
      const count = peek(outputs.count)?.[0] ?? 0;
      if (!labels) return {glyphs, readout: 'Labelling cells'};
      const label = labels[cell];
      const eligible = label !== GPU_RASTER_COMPONENT_NO_LABEL;
      outputs.highlight.write(
        Uint32Array.from(labels, value => Number(eligible && value === label))
      );
      if (!eligible) return {glyphs, readout: 'No data'};
      const row = values.labelMode === 1 ? label : (ids?.subarray(0, count).indexOf(label) ?? -1);
      const size = row >= 0 && row < count ? sizes?.[row] : undefined;
      return {
        glyphs,
        readout: size === undefined ? `Label ${label}` : `Label ${label} · ${size} cells`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.classes, {context: true}),
    drawRaster(inputs, outputs.labels),
    drawRaster(inputs, outputs.highlight, {categories: HIGHLIGHT_CATEGORIES})
  ]
});
