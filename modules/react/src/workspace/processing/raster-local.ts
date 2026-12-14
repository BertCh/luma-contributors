// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {publishGridPrecision} from './gpu/gr-1-precision';
import {packRegularGrid} from './gpu/pack';
import {binPoints} from './points-distribution';
import {
  cellIndex,
  collectObservations,
  createPointGrid,
  gridResult,
  yieldPointWork,
  type PointGrid
} from './points-grid';
import {
  cellMeters,
  checkGrid,
  getBand,
  getGrid,
  getNeighbors,
  getRasterBandPrecision,
  rasterResult,
  type RasterGrid
} from './raster-grid';
import type {ProcessingTool, ToolField, ToolRun} from './types';
import {createWorkflowBudget} from './workflow-model';

export const gridRequirement = {
  engine: 'CPU',
  kinds: ['point', 'polygon'],
  check: checkGrid
} as const;
export const bandField: ToolField = {
  type: 'numeric',
  key: 'field',
  label: 'Grid values'
};

export const rasterizeTool: ProcessingTool = {
  id: 'rasterize-points',
  name: 'Rasterize points',
  group: 'Raster',
  question: 'How do I turn scattered measurements into a regular grid?',
  description:
    'Aggregate locations in equal-angle cells. Empty cells are null except for counts, which include points with missing measurements. CPU sums and means use compensated double-precision totals. WebGPU summaries use float32 measurements.',
  output: 'A complete rectangular grid with cell values and contributing sample counts.',
  engine: 'CPU',
  kinds: ['point'],
  minimumRows: 2,
  fields: [
    {
      type: 'select',
      key: 'statistic',
      label: 'Summary',
      default: 'count',
      options: [
        {label: 'Mean', value: 'mean'},
        {label: 'Maximum', value: 'max'},
        {label: 'Minimum', value: 'min'},
        {label: 'Sum', value: 'sum'},
        {label: 'Count points', value: 'count'}
      ]
    },
    {
      type: 'numeric',
      key: 'field',
      label: 'Measurement',
      optional: true,
      hint: 'Required for all summaries except point count.'
    },
    {
      type: 'number',
      key: 'width',
      label: 'Columns',
      default: 32,
      min: 2,
      max: 256,
      step: 1
    },
    {
      type: 'number',
      key: 'height',
      label: 'Rows',
      default: 32,
      min: 2,
      max: 256,
      step: 1
    }
  ],
  validate: (_, values) =>
    values['statistic'] !== 'count' && !values['field']
      ? 'Choose a measurement or select Count points.'
      : undefined,
  run(input) {
    const {statistic, observations, grid, skipped} = prepareRasterization(input);
    if (input.outputLimits) {
      // Each output row has a name, a cell value, and a sample count.
      createWorkflowBudget(input.outputLimits).check(grid.size, grid.size * 7);
    }
    if (statistic === 'mean' || statistic === 'sum') {
      const {counts, sums} = binPoints(observations, grid);
      return rasterizedResult(input, grid, skipped, counts, index =>
        statistic === 'mean' ? sums[index] / counts[index] : sums[index]
      );
    }
    const totals = new Float64Array(grid.size);
    const counts = new Uint32Array(grid.size);
    for (const {point, value} of observations) {
      const index = cellIndex(grid, point);
      if (statistic !== 'count')
        totals[index] = !counts[index]
          ? value
          : statistic === 'min'
            ? Math.min(totals[index], value)
            : Math.max(totals[index], value);
      counts[index]++;
    }
    return rasterizedResult(input, grid, skipped, counts, index => totals[index]);
  }
};

export function prepareRasterization(input: ToolRun) {
  const {layer, rows, values} = input;
  const statistic = values['statistic'];
  const width = Number(values['width']);
  const height = Number(values['height']);
  if (![width, height].every(size => Number.isInteger(size) && size >= 2 && size <= 256))
    throw new Error('Choose between 2 and 256 rows and columns.');
  const {observations, skipped} = collectObservations(layer, rows, {
    field: statistic === 'count' ? undefined : String(values['field'])
  });
  const {bounds} = createPointGrid(observations, 2);
  const grid = {bounds, width, height, size: width * height};
  return {statistic, observations, grid, skipped};
}

export function rasterizedResult(
  input: ToolRun,
  grid: PointGrid,
  skipped: number,
  counts: Uint32Array,
  value: (index: number) => number
) {
  const statistic = input.values['statistic'];
  const dataset = gridResult(
    grid,
    input,
    'Grid',
    'Cell value',
    String(statistic) +
      ' · ' +
      (statistic === 'count' ? 'all points' : String(input.values['field'])) +
      ' · ' +
      skipped +
      ' missing',
    index => ({
      'Cell value': statistic === 'count' ? counts[index] : counts[index] ? value(index) : null,
      'Sample count': counts[index]
    })
  );
  const {origin, spacing, width, height} = packRegularGrid(grid);
  return publishGridPrecision(
    dataset,
    {
      width,
      height,
      spacing,
      firstCenter: [origin[0] + spacing[0] / 2, origin[1] - spacing[1] / 2],
      float32Bands: []
    },
    [],
    []
  );
}

export const focalTool: ProcessingTool = {
  ...gridRequirement,
  id: 'raster-focal',
  name: 'Focal statistics and local relief',
  group: 'Raster',
  question: 'How different is each cell from its surroundings?',
  description:
    'Both engines clip the square window at edges and average the middle two values for an even median. Missing neighbors are ignored, and missing centers stay null. Relative position excludes the center from the neighbor mean. WebGPU computes the window in float32.',
  output:
    'A neighborhood statistic, the center minus its neighbor mean and the number of valid cells.',
  fields: [
    bandField,
    {
      type: 'select',
      key: 'statistic',
      label: 'Statistic',
      default: 'Mean',
      options: [
        'Mean',
        'Median',
        'Maximum',
        'Minimum',
        'Range',
        'Standard deviation',
        'Relative position'
      ].map(value => ({value, label: value}))
    },
    {
      type: 'number',
      key: 'radius',
      label: 'Radius (cells)',
      min: 1,
      max: 5,
      step: 1,
      default: 1,
      hint: 'A radius of one uses a 3 × 3 window.'
    }
  ],
  async run(input) {
    const grid = getGrid(input);
    const band = getBand(input.layer, grid, input.values['field']);
    const radius = Number(input.values['radius']);
    const statistic = String(input.values['statistic']);
    if (!Number.isInteger(radius) || radius < 1 || radius > 5)
      throw new Error('Choose a radius between 1 and 5 cells.');
    const summary = new Float64Array(band.length).fill(NaN);
    const position = summary.slice();
    const count = summary.slice();
    for (let index = 0; index < band.length; index++) {
      if (index % 2048 === 0)
        await yieldPointWork(input, index / band.length, 'Scanning neighborhoods');
      if (!Number.isFinite(band[index])) continue;
      const column = index % grid.width;
      const row = Math.floor(index / grid.width);
      const samples: number[] = [];
      let mean = 0;
      let squared = 0;
      for (
        let vertical = Math.max(0, row - radius);
        vertical <= Math.min(grid.height - 1, row + radius);
        vertical++
      ) {
        for (
          let horizontal = Math.max(0, column - radius);
          horizontal <= Math.min(grid.width - 1, column + radius);
          horizontal++
        ) {
          const value = band[vertical * grid.width + horizontal];
          if (!Number.isFinite(value)) continue;
          samples.push(value);
          const difference = value - mean;
          mean += difference / samples.length;
          squared += difference * (value - mean);
        }
      }
      count[index] = samples.length;
      if (samples.length > 1)
        position[index] = ((band[index] - mean) * samples.length) / (samples.length - 1);
      switch (statistic) {
        case 'Mean':
          summary[index] = mean;
          break;
        case 'Minimum':
          summary[index] = Math.min(...samples);
          break;
        case 'Maximum':
          summary[index] = Math.max(...samples);
          break;
        case 'Range':
          summary[index] = Math.max(...samples) - Math.min(...samples);
          break;
        case 'Relative position':
          summary[index] = position[index];
          break;
        case 'Standard deviation':
          summary[index] = Math.sqrt(Math.max(0, squared / samples.length));
          break;
        case 'Median': {
          samples.sort((first, second) => first - second);
          const middle = Math.floor(samples.length / 2);
          summary[index] =
            samples.length % 2 ? samples[middle] : (samples[middle - 1] + samples[middle]) / 2;
          break;
        }
      }
    }
    return focalResult(input, grid, summary, position, count);
  }
};

export function focalResult(
  input: ToolRun,
  grid: RasterGrid,
  summary: ArrayLike<number>,
  position: ArrayLike<number>,
  count: ArrayLike<number>
) {
  const statistic = String(input.values['statistic']);
  const radius = Number(input.values['radius']);
  const field = statistic === 'Relative position' ? statistic : 'Focal ' + statistic.toLowerCase();
  return rasterResult(
    input,
    grid,
    field,
    field,
    {
      'Relative position': position,
      'Window count': count,
      [field]: summary
    },
    String(input.values['field']) + ' · radius ' + radius,
    statistic === 'Relative position' ? 'Diverging' : 'Viridis'
  );
}

export const fillTool: ProcessingTool = {
  ...gridRequirement,
  id: 'raster-fill',
  group: 'Raster',
  name: 'Fill surface gaps',
  question: 'Which missing cells can be estimated from neighbors?',
  description:
    'Each pass fills missing cells with the mean of valid adjacent cells, including diagonals. Original values never change. Cells omitted by a filter stay outside the computation.',
  output: 'Filled values, pass number (0 for original, null for unfilled) and remaining gap flags.',
  contributors: ['GPURasterFillNoData', 'addSurfacePreparationRecipe'],
  templates: ['surface-preparation'],
  fields: [
    {...bandField, default: 'Elevation with gaps'},
    {
      type: 'number',
      key: 'passes',
      label: 'Maximum passes',
      min: 1,
      max: 50,
      step: 1,
      default: 5
    },
    {
      type: 'number',
      key: 'minimum',
      label: 'Minimum valid neighbors',
      min: 1,
      max: 8,
      step: 1,
      default: 2
    }
  ],
  async run(input) {
    const grid = getGrid(input);
    let band = getBand(input.layer, grid, input.values['field']);
    const passes = Number(input.values['passes']);
    const minimum = Number(input.values['minimum']);
    if (
      !Number.isInteger(passes) ||
      passes < 1 ||
      passes > 50 ||
      !Number.isInteger(minimum) ||
      minimum < 1 ||
      minimum > 8
    )
      throw new Error('Choose 1–50 passes and 1–8 neighbors.');
    const filled = band.map(value => (Number.isFinite(value) ? 0 : NaN));
    let remaining = Array.from(band.keys()).filter(
      index => grid.rows[index] >= 0 && !Number.isFinite(band[index])
    );
    for (let pass = 1; pass <= passes && remaining.length; pass++) {
      await yieldPointWork(input, (pass - 1) / passes, 'Filling ' + remaining.length + ' gaps');
      const next = band.slice();
      const pending: number[] = [];
      for (const index of remaining) {
        const neighbors = getNeighbors(grid, index).filter(other => Number.isFinite(band[other]));
        if (neighbors.length < minimum) {
          pending.push(index);
          continue;
        }
        next[index] = neighbors.reduce((sum, other) => sum + band[other] / neighbors.length, 0);
        filled[index] = pass;
      }
      if (pending.length === remaining.length) break;
      remaining = pending;
      band = next;
    }
    return fillResult(input, grid, band, filled, remaining.length);
  }
};

export function fillResult(
  input: ToolRun,
  grid: RasterGrid,
  band: Float64Array,
  filled: Float64Array,
  remaining: number
) {
  const {minimum, passes} = input.values;
  const precision = getRasterBandPrecision(grid, input.values['field']);
  const copiedFloat32: number[] = [];
  if (precision)
    for (const [index, row] of grid.rows.entries()) {
      if (row >= 0 && filled[index] === 0 && (precision === true || precision.has(index)))
        copiedFloat32.push(index);
    }
  return rasterResult(
    input,
    grid,
    'Gap fill',
    'Filled',
    {
      Filled: band,
      'Fill pass': filled,
      'Still missing': band.map(value => Number(!Number.isFinite(value)))
    },
    String(input.values['field']) +
      ' · ' +
      minimum +
      ' neighbors · ' +
      passes +
      ' passes · ' +
      remaining +
      ' remaining',
    'Viridis',
    copiedFloat32.length ? {Filled: copiedFloat32} : undefined
  );
}

export const patchTool: ProcessingTool = {
  ...gridRequirement,
  id: 'raster-patches',
  group: 'Raster',
  name: 'Landscape patches',
  question: 'How fragmented is each land-cover class?',
  description:
    'Group neighboring cells of exactly equal value. Use a categorical band or a binary mask. Approximate spherical area and edge lengths include boundaries against missing cells.',
  output:
    'Patch ID and size, area in km², perimeter in km and patch count per class. Values repeat within patches.',
  templates: ['landscape-metrics'],
  contributors: ['addLandscapeMetricsRecipe'],
  fields: [
    {...bandField, label: 'Class code', default: 'Land cover'},
    {
      type: 'boolean',
      key: 'diagonal',
      default: false,
      label: 'Connect diagonal neighbors'
    }
  ],
  run(input) {
    const grid = getGrid(input);
    const band = getBand(input.layer, grid, input.values['field']);
    const identity = new Float64Array(band.length).fill(NaN);
    const area = identity.slice();
    const perimeter = identity.slice();
    const count = identity.slice();
    const classes = new Map<number, number>();
    let patches = 0;
    for (let first = 0; first < band.length; first++) {
      if (!Number.isFinite(band[first]) || Number.isFinite(identity[first])) continue;
      const members = [first];
      identity[first] = ++patches;
      classes.set(band[first], (classes.get(band[first]) ?? 0) + 1);
      let squareMeters = 0;
      let meters = 0;
      for (let current = 0; current < members.length; current++) {
        const index = members[current];
        const {east, south} = cellMeters(grid, index);
        squareMeters += east * south;
        meters += 2 * (east + south);
        for (const neighbor of getNeighbors(grid, index, Boolean(input.values['diagonal']))) {
          if (band[neighbor] !== band[index]) continue;
          if (neighbor % grid.width === index % grid.width) meters -= east;
          else if (Math.floor(neighbor / grid.width) === Math.floor(index / grid.width))
            meters -= south;
          if (Number.isFinite(identity[neighbor])) continue;
          identity[neighbor] = patches;
          members.push(neighbor);
        }
      }
      for (const member of members) {
        area[member] = squareMeters / 1e6;
        perimeter[member] = meters / 1000;
        count[member] = members.length;
      }
    }
    return rasterResult(
      input,
      grid,
      'Landscape patches',
      'Patch cells',
      {
        'Patch ID': identity,
        'Patch cells': count,
        'Patch km²': area,
        'Patch edge km': perimeter,
        'Patches in class': band.map(value => classes.get(value) ?? NaN)
      },
      String(input.values['field']) + ' · ' + patches + ' patches · ' + classes.size + ' classes',
      'Ember'
    );
  }
};
