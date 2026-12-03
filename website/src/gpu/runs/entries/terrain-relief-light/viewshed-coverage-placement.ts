// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addViewshedCoverageMasksRecipe,
  getGPUTerrainViewshedParameterValues,
  getGPUViewshedCoveragePlacementParameterValues,
  GPUViewshedCoveragePlacement
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCell, getRasterCellCenter} from '../../pick';
import {drawElevationContext, drawGrid} from './support/terrain';
import {parameters} from './viewshed-coverage-placement.parameters';

const SITES = [
  [0.2, 0.7],
  [0.17, 0.24],
  [0.38, 0.44],
  [0.43, 0.8],
  [0.57, 0.2],
  [0.65, 0.58],
  [0.83, 0.34],
  [0.84, 0.79]
] as const;
const COVERAGE_COLORS = [
  [0, 0, 0, 0],
  [0.1, 0.61, 0.63, 1],
  [0.37, 0.82, 0.66, 1],
  [0.92, 0.78, 0.38, 1],
  [0.97, 0.63, 0.31, 1],
  [0.98, 0.52, 0.32, 1]
] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumSiteCount'],
  buildCache: 4,
  caption: 'Synthetic ridge. Color shows coverage overlap. White dots mark new picks.',
  createInputs({world, aspect}) {
    const rows = 32;
    const columns = Math.max(20, Math.min(72, Math.round(rows * aspect)));
    const cellSize = 25;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize,
      origin: [0, rows * cellSize]
    });
    const bounds = [0, 0, world.width, world.height] as const;
    const cells = SITES.map(([x, y]) =>
      getRasterCell(columns, rows, bounds, x * world.width, (1 - y) * world.height)
    );
    const positions = Float32Array.from(
      cells.flatMap(cell => getRasterCellCenter(columns, rows, bounds, cell.column, cell.row))
    );
    // Stretch the asymmetric ridge fixture across a grid. The far side has higher target weight.
    const elevation = Float32Array.from({length: columns * rows}, (_, index) => {
      const column = (index % columns) / columns;
      const row = Math.floor(index / columns) / rows;
      const ridge = (column - 0.5 - 0.06 * Math.sin(row * 2 * Math.PI)) / 0.065;
      return 65 * Math.exp(-(ridge ** 2)) * (0.68 + 0.32 * Math.cos(row * 2 * Math.PI) ** 2);
    });
    const weights = Float32Array.from(elevation, (_, index) =>
      (index % columns) / columns > 0.63 ? 3 : 1
    );
    return {
      grid,
      columns,
      rows,
      cells,
      positions,
      elevation,
      weights,
      siteIndex: createPointIndex(positions),
      fixedSite: 0
    };
  },
  build(builder, inputs, {maximumSiteCount}) {
    const {grid, elevation: elevations, positions, weights, cells} = inputs;
    const targetCount = elevations.length;
    const candidateCount = cells.length;
    const elevation = builder.upload('elevation', 'float32', elevations);
    const candidates = builder.upload('candidates', 'float32x2', positions);
    const {
      outputs: {visibilityMasks}
    } = addViewshedCoverageMasksRecipe(builder.graph, {
      grid,
      elevation: makeGPURasterBand(elevation.view, grid),
      candidateParameters: cells.map(
        ({column, row}, index) =>
          builder.upload(
            `observer-${index}`,
            'float32',
            getGPUTerrainViewshedParameterValues(
              {
                observer: [column, row],
                observerHeight: 8,
                maximumDistance: 400
              },
              grid
            )
          ).view
      ),
      output: {
        visibilityMasks: builder.allocate(
          'masks',
          'uint32',
          candidateCount * Math.ceil(targetCount / 32)
        ).view
      }
    });
    const fixedSites = builder.allocate('fixed-sites', 'uint32', 1);
    const budget = builder.allocate('cost-budget', 'uint32', 1);
    const ids = builder.allocate('ids', 'uint32', maximumSiteCount - 1);
    const coveredWeight = builder.allocate('covered-weight', 'float32', 1);
    const coverageCounts = builder.allocate('coverage-counts', 'uint32', targetCount);
    const count = builder.allocate('count', 'uint32', 1);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUViewshedCoveragePlacement({
        candidateCount,
        targetCount,
        visibilityMasks,
        maximumSiteCount,
        targetWeights: builder.upload('weights', 'float32', weights).view,
        fixedSites: fixedSites.view,
        costs: builder.upload('costs', 'uint32', Uint32Array.of(2, 3, 2, 3, 3, 2, 4, 3)).view,
        parameters: budget.view,
        output: {
          ids: ids.view,
          marginalGains: builder.allocate('marginal-gains', 'float32', maximumSiteCount - 1).view,
          coveredWeight: coveredWeight.view,
          coverageCounts: coverageCounts.view,
          status: {
            count: count.view,
            requiredCount: statusWord('required-count'),
            overflow: statusWord('overflow'),
            complete: statusWord('complete'),
            iterationCount: statusWord('iteration-count'),
            converged: statusWord('converged'),
            iterationLimitReached: statusWord('iteration-limit-reached'),
            approximation: statusWord('approximation'),
            invalidCount: statusWord('invalid-count')
          }
        }
      })
    );
    return {
      outputs: {elevation, candidates, ids, count, coverageCounts, coveredWeight},
      update({costBudget}) {
        fixedSites.write(Uint32Array.of(inputs.fixedSite));
        budget.write(getGPUViewshedCoveragePlacementParameterValues(costBudget));
      }
    };
  },
  async afterRun({outputs, inputs, upload}) {
    const [idBytes, countBytes] = await Promise.all([
      outputs.ids.buffer.readAsync(),
      outputs.count.buffer.readAsync()
    ]);
    const ids = new Uint32Array(idBytes.slice().buffer);
    const [count] = new Uint32Array(countBytes.slice().buffer);
    if (count === 0) return null;
    const positions = Float32Array.from(
      {length: 2 * count},
      (_, index) => inputs.positions[2 * ids[Math.floor(index / 2)] + (index % 2)]
    );
    return upload('selected-sites', 'float32x2', positions);
  },
  interaction: {
    kind: 'place',
    hint: 'pin an observer',
    rest: SITES[0],
    resolve(pointer, {inputs, outputs, peek}) {
      const fixedSite = chooseSticky(inputs.siteIndex, pointer.x, pointer.y, inputs.fixedSite);
      const rerun = fixedSite !== inputs.fixedSite;
      inputs.fixedSite = fixedSite;
      const coveredWeight = peek(outputs.coveredWeight)?.[0];
      return {
        rerun,
        glyphs: [
          {
            shape: 'crosshair',
            at: [inputs.positions[2 * fixedSite], inputs.positions[2 * fixedSite + 1]]
          }
        ],
        readout: `Fixed ${fixedSite + 1}${coveredWeight === undefined ? '' : ` · weight ${coveredWeight}`}`
      };
    }
  },
  draw: ({inputs, outputs, extra}) => [
    drawElevationContext(inputs, outputs.elevation),
    {layer: 'dots', context: true, positions: outputs.candidates, radius: 3},
    drawGrid(inputs, outputs.coverageCounts, {categories: COVERAGE_COLORS, alpha: 0.76}),
    ...(extra
      ? [{layer: 'dots' as const, positions: extra, radius: 5, color: [1, 1, 1, 1] as const}]
      : [])
  ]
});
