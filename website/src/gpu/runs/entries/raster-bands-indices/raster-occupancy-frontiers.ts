// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterOccupancyFrontiersParameterValues,
  GPU_RASTER_COMPONENT_NO_LABEL,
  GPU_RASTER_OCCUPANCY_FREE,
  GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH,
  GPU_RASTER_OCCUPANCY_UNKNOWN,
  GPURasterOccupancyFrontiers,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './raster-occupancy-frontiers.parameters';
import {drawRaster} from './support/bands';
import {getCellBox, getCellCenter} from './support/gestures';
import {HIGHLIGHT} from './support/labels';

const NATIVE_NODATA = 9;

// Enlarges the GPU spec's exposed and sealed unknown areas, with a patch of native nodata.
const MAP = [
  '..... ..... ..... .....',
  '..... ..... ..... .....',
  '..??? ?.... ..### ##...',
  '..??? ??... ..#?? ?#...',
  '..??? ??... ..#?? ?#...',
  '....? ?.... ..### ##...',
  '..... ..... ..... .....',
  '..... nnnnn ..... .....',
  '..... nnnnn ..... .....',
  '..... .nnnn n.... ??...',
  '..... ..nnn n.... ???..',
  '..... ..... ..... .??..',
  '..... ..... ..... .....',
  '..... ..... ..... .....'
];
const OCCUPANCY_WORDS: Readonly<Record<string, number>> = {
  '.': GPU_RASTER_OCCUPANCY_FREE,
  '#': 1,
  '?': GPU_RASTER_OCCUPANCY_UNKNOWN,
  n: NATIVE_NODATA
};

export default defineOperationRun({
  parameters,
  rebuildOn: ['connectivity', 'occupancyFormat'],
  buildCache: 4,
  caption: 'Colors mark free cells along unknown space. Walls enclose the pocket at upper right.',
  createInputs({world}) {
    const columns = 20;
    const rows = MAP.length;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    const occupancy = Uint32Array.from(
      MAP.join('').replaceAll(' ', ''),
      cell => OCCUPANCY_WORDS[cell]
    );
    const centers = new Float32Array(occupancy.length * 2);
    for (let cell = 0; cell < occupancy.length; cell++) {
      centers.set(
        getCellCenter({columns, rows}, world, cell % columns, Math.floor(cell / columns)),
        cell * 2
      );
    }
    return {columns, rows, grid, occupancy, centers: createPointIndex(centers), probeCell: -1};
  },
  build(builder, inputs, values) {
    const cellCount = inputs.occupancy.length;
    const context = builder.allocate('occupancy-context', 'float32', cellCount);
    const signed = values.occupancyFormat === 0;
    const validity = signed ? builder.allocate('observed-cells', 'uint32', cellCount) : undefined;
    const settings = signed
      ? undefined
      : builder.allocate('parameters', 'uint32', GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH);
    const input = validity
      ? makeGPURasterBand(
          builder.upload(
            'log-odds',
            'sint32',
            Int32Array.from(inputs.occupancy, word =>
              word === GPU_RASTER_OCCUPANCY_FREE ? -512 : 0
            )
          ).view,
          inputs.grid,
          {id: 'log-odds', validity: validity.view}
        )
      : makeGPURasterBand(
          builder.upload('occupancy', 'uint32', inputs.occupancy).view,
          inputs.grid,
          {id: 'occupancy'}
        );
    const column = (name: string) => builder.allocate(name, 'uint32', cellCount);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1);
    const labels = column('labels');
    const ids = column('ids');
    const sizes = column('cell-count');
    const count = scalar('count');
    builder.graph.add(
      new GPURasterOccupancyFrontiers({
        grid: inputs.grid,
        input,
        connectivity: values.connectivity === 0 ? 4 : 8,
        parameters: settings?.view,
        output: {
          labels: labels.view,
          validity: column('validity').view,
          frontiers: {
            ids: ids.view,
            cellCount: sizes.view,
            sourceIds: column('source-ids').view,
            status: {
              count: count.view,
              requiredCount: scalar('required-count').view,
              overflow: scalar('overflow').view,
              componentCount: scalar('component-count').view,
              iterationCount: scalar('iteration-count').view,
              converged: scalar('converged').view,
              iterationLimitReached: scalar('iteration-limit-reached').view,
              complete: scalar('complete').view
            }
          }
        }
      })
    );
    return {
      outputs: {context, labels, ids, sizes, count},
      update(current) {
        const noDataValue = current.noDataValue === 0 ? NATIVE_NODATA : undefined;
        settings?.write(getGPURasterOccupancyFrontiersParameterValues(noDataValue));
        validity?.write(
          Uint32Array.from(inputs.occupancy, word =>
            Number(word !== GPU_RASTER_OCCUPANCY_UNKNOWN && word !== noDataValue)
          )
        );
        context.write(
          Float32Array.from(inputs.occupancy, word => {
            if (word === GPU_RASTER_OCCUPANCY_UNKNOWN || word === noDataValue) return 0;
            return word === GPU_RASTER_OCCUPANCY_FREE ? 0.4 : 1;
          })
        );
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a frontier',
    rest: [0.475, 6.5 / 14],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const cell = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = cell;
      const glyphs = [
        getCellBox(inputs, world, cell % inputs.columns, Math.floor(cell / inputs.columns))
      ];
      const label = peek(outputs.labels)?.[cell];
      if (label === undefined) return {glyphs, readout: 'Finding frontiers'};
      if (label === GPU_RASTER_COMPONENT_NO_LABEL) return {glyphs, readout: 'No frontier here'};
      const ids = peek(outputs.ids);
      const sizes = peek(outputs.sizes);
      const count = peek(outputs.count)?.[0] ?? 0;
      const tableRow = ids?.subarray(0, count).indexOf(label) ?? -1;
      const size = tableRow >= 0 ? sizes?.[tableRow] : undefined;
      return {
        focus: label,
        glyphs,
        readout: size === undefined ? `Region ${label}` : `Region ${label} · ${size} cells`
      };
    }
  },
  draw: ({inputs, outputs, interaction}) => [
    drawRaster(inputs, outputs.context, {context: true, range: [0, 1]}),
    drawRaster(inputs, outputs.labels),
    drawRaster(inputs, outputs.labels, {
      highlight: {
        id: typeof interaction.focus === 'number' ? interaction.focus : undefined,
        ids: outputs.labels,
        color: HIGHLIGHT
      }
    })
  ]
});
