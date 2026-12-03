// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_RASTER_FILL_PROVENANCE_CODES,
  GPURasterFillProvenance,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './fill-provenance.parameters';
import {drawRaster} from './support/bands';
import {getCellBox} from './support/gestures';

const METHODS = ['nearest', 'inverse-distance', 'gdal-four-quadrant'] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['method', 'maximumDistance'],
  caption: 'Color marks filled cells in a synthetic gradient. Blank gaps remain unfilled.',
  createInputs({world}) {
    const columns = 33;
    const rows = 23;
    const grid = makeGPURasterMetadata({width: columns, height: rows, cellSize: 4});
    const centers = new Float32Array(columns * rows * 2);
    // Enlarge the headless gradient and edge-hole fixtures for a cell-by-cell probe.
    const samples = Float32Array.from({length: columns * rows}, (_, index) => {
      const column = index % columns;
      const row = Math.floor(index / columns);
      centers.set(
        getRasterCellCenter(columns, rows, [0, 0, world.width, world.height], column, row),
        index * 2
      );
      const centerGap = ((column - 16) / 8) ** 2 + ((row - 11) / 6) ** 2 < 1;
      const edgeGap = (column / 5) ** 2 + ((row - 5) / 4) ** 2 < 1;
      const smallGap = (column - 27) ** 2 + (row - 17) ** 2 < 6;
      return centerGap || edgeGap || smallGap ? NaN : (column + row / 2) / 43;
    });
    return {columns, rows, grid, samples, centers: createPointIndex(centers), probeCell: -1};
  },
  build(builder, {grid, samples}, values) {
    const source = builder.upload('source', 'float32', samples);
    const floats = (id: string) => builder.allocate(id, 'float32', samples.length);
    const integers = (id: string) => builder.allocate(id, 'uint32', samples.length);
    const surface = floats('values');
    const provenance = integers('provenance');
    const distance = floats('nearest-observed-distance');
    const sampleCount = integers('sample-count');
    const standardDeviation = floats('standard-deviation');
    builder.graph.add(
      new GPURasterFillProvenance({
        grid,
        input: makeGPURasterBand(source.view, grid, {id: 'source'}),
        method: METHODS[values.method],
        maximumDistance: values.maximumDistance,
        output: {
          values: surface.view,
          validity: integers('validity').view,
          filled: integers('filled').view,
          provenance: provenance.view,
          nearestObservedDistance: distance.view,
          sampleCount: sampleCount.view,
          standardDeviation: standardDeviation.view,
          status: {}
        }
      })
    );
    return {outputs: {source, surface, provenance, distance, sampleCount, standardDeviation}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe fill support',
    rest: [0.38, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const index = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = index;
      const glyphs = [
        getCellBox(inputs, world, index % inputs.columns, Math.floor(index / inputs.columns))
      ];
      const code = peek(outputs.provenance)?.[index];
      const count = peek(outputs.sampleCount)?.[index];
      const distance = peek(outputs.distance)?.[index];
      const spread = peek(outputs.standardDeviation)?.[index];
      if (code === GPU_RASTER_FILL_PROVENANCE_CODES.observed) return {glyphs, readout: 'Observed'};
      if (code === GPU_RASTER_FILL_PROVENANCE_CODES.unfilled) return {glyphs, readout: 'Unfilled'};
      if (count === undefined || distance === undefined || spread === undefined) {
        return {glyphs, readout: 'Reading fill support'};
      }
      return {
        glyphs,
        readout: `${count} ${count === 1 ? 'donor' : 'donors'} · ${distance.toFixed(1)} m · SD ${spread.toFixed(2)}`
      };
    }
  },
  draw: ({inputs, outputs, theme}) => [
    drawRaster(inputs, outputs.source, {context: true, ramp: 'grey', range: [0, 1]}),
    drawRaster(inputs, outputs.surface, {ramp: 'grey', range: [0, 1]}),
    drawRaster(inputs, outputs.provenance, {
      categories: [theme.background, [0, 0, 0, 0], ...theme.categories.slice(0, 3)],
      alpha: 0.82
    })
  ]
});
