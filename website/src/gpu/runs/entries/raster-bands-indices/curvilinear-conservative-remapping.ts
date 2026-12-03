// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterCurvilinearConservativeRemappingParameterValues,
  GPURasterCurvilinearConservativeRemapping
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {formatNumber} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './curvilinear-conservative-remapping.parameters';

const DESTINATION = {width: 2, height: 2, origin: [0, 0], spacing: [2, 3]} as const;
const CELL_COUNT = DESTINATION.width * DESTINATION.height;
const AREA_PARAMETERS = getGPURasterCurvilinearConservativeRemappingParameterValues(DESTINATION);
const NORMALIZATIONS = ['destination-area', 'covered-area'] as const;
const PANEL_TITLES = ['Destination area', 'Covered area'];

export default defineOperationRun({
  parameters,
  caption: 'Synthetic slanted source cells. Compare full-cell and valid-area normalization.',
  createInputs({world}) {
    const cellSize = Math.min(world.width * 0.21, world.height * 0.32);
    return {
      cellSize,
      bottom: 0.5 - cellSize,
      lefts: [0.28, 0.72].map(x => x * world.width - cellSize),
      centers: createPointIndex([0.5, 0.5, 1.5, 0.5, 0.5, 1.5, 1.5, 1.5]),
      probeCell: -1
    };
  },
  build(builder, inputs) {
    const {cellSize, bottom, lefts} = inputs;
    // The headless fixture uses two unit-area quads with a shared slanted edge and a third above.
    const corners = builder.allocate('source-corners', 'float32x2', 12);
    const mask = builder.allocate('mask', 'uint32', 3);
    const values = builder.upload('source-values', 'float32', Float32Array.of(4, 12, 20));
    const area = builder.upload('cell-area', 'float32', AREA_PARAMETERS);
    const indices = builder.upload(
      'triangles',
      'uint32',
      Uint32Array.of(0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 3, 4, 7, 3, 7, 6, 4, 5, 8, 4, 8, 7)
    );
    const owners = builder.upload('owners', 'uint32', Uint32Array.of(0, 0, 1, 1, 2, 2, 3, 3));
    const panels = NORMALIZATIONS.map((normalization, index) => {
      const left = lefts[index];
      const edge = left + 2 * cellSize;
      const top = bottom + 2 * cellSize;
      const vertices: number[] = [];
      const lines: number[] = [];
      for (let line = 0; line <= 2; line++) {
        const y = bottom + line * cellSize;
        const x = left + line * cellSize;
        lines.push(left, y, edge, y, x, bottom, x, top);
        for (let column = 0; column <= 2; column++) vertices.push(left + column * cellSize, y);
      }
      const result = builder.allocate(`${normalization}-values`, 'float32', CELL_COUNT);
      const coveredArea = builder.allocate(`${normalization}-covered-area`, 'float32', CELL_COUNT);
      const status = builder.allocate(`${normalization}-status`, 'uint32', CELL_COUNT);
      builder.graph.add(
        new GPURasterCurvilinearConservativeRemapping({
          id: normalization,
          source: {width: 3, height: 1, corners: corners.view},
          destination: DESTINATION,
          parameters: area.view,
          values: values.view,
          mask: mask.view,
          normalization,
          maximumCandidates: 2,
          output: {values: result.view, coveredArea: coveredArea.view, status: status.view}
        })
      );
      return {
        result,
        coveredArea,
        vertices: builder.upload(
          `${normalization}-vertices`,
          'float32x2',
          Float32Array.from(vertices)
        ),
        grid: builder.upload(`${normalization}-grid`, 'float32x4', Float32Array.from(lines)),
        boundary: builder.allocate(`${normalization}-shared-edge`, 'float32x4', 1)
      };
    });
    return {
      outputs: {panels, indices, owners},
      update(current) {
        const lower = 1 - current.slant;
        const upper = 1 + current.slant;
        corners.write(
          Float32Array.of(
            0,
            0,
            lower,
            0,
            upper,
            1,
            0,
            1,
            lower,
            0,
            upper,
            1,
            2,
            1,
            2,
            0,
            1,
            1,
            2,
            1,
            2,
            2,
            1,
            2
          )
        );
        mask.write(Uint32Array.of(1, current.mask, 1));
        panels.forEach(({boundary}, index) => {
          const left = lefts[index];
          boundary.write(
            Float32Array.of(
              left + lower * cellSize,
              bottom,
              left + upper * cellSize,
              bottom + cellSize
            )
          );
        });
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'compare a destination cell',
    rest: [0.25, 0.64],
    resolve(pointer, {inputs, outputs: {panels}, world, peek}) {
      const {cellSize, bottom, lefts, centers} = inputs;
      const left = lefts[pointer.x < world.width * 0.5 ? 0 : 1];
      const cell = chooseSticky(
        centers,
        (pointer.x - left) / cellSize,
        (pointer.y - bottom) / cellSize,
        inputs.probeCell
      );
      inputs.probeCell = cell;
      const column = cell % DESTINATION.width;
      const row = Math.floor(cell / DESTINATION.width);
      const [destination, covered] = panels.map(({result}) => peek(result)?.[cell]);
      const coveredArea = peek(panels[1].coveredArea)?.[cell];
      const percent =
        coveredArea === undefined
          ? '…'
          : `${Math.round((100 * coveredArea) / AREA_PARAMETERS[0])}%`;
      const display = (value: number | undefined) =>
        value === undefined ? '…' : Number.isNaN(value) ? '—' : formatNumber(value);
      const y = bottom + row * cellSize;
      return {
        glyphs: lefts.map(panelLeft => ({
          shape: 'box' as const,
          minimum: [panelLeft + column * cellSize, y] as const,
          maximum: [panelLeft + (column + 1) * cellSize, y + cellSize] as const
        })),
        readout: `${display(destination)} / ${display(covered)} · ${percent} covered`
      };
    }
  },
  draw: ({inputs: {cellSize, bottom, lefts}, outputs: {panels, indices, owners}, theme}) => [
    ...panels.flatMap(({vertices, result, grid, boundary}) => [
      {
        layer: 'polygons' as const,
        positions: vertices,
        indices,
        owners,
        values: result,
        triangleCount: CELL_COUNT * 2,
        range: [0, 20] as const
      },
      {
        layer: 'lines' as const,
        context: true,
        segments: grid,
        color: [...theme.ink, 0.42] as const
      },
      {
        layer: 'lines' as const,
        context: true,
        segments: boundary,
        color: [...theme.ink, 0.9] as const
      }
    ]),
    {
      layer: 'text',
      labels: PANEL_TITLES.map((text, index) => ({
        text,
        at: [lefts[index] + cellSize, bottom + 2 * cellSize + 0.05],
        anchor: 'center',
        role: 'title'
      }))
    }
  ]
});
