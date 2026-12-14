// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../threshold';
import type {MapFeature} from '../../map/features';
import {measureDistance} from '../../map/projection';
import {
  latticeCellCenter,
  cellMeters,
  checkGrid,
  getBand,
  getGrid,
  getNeighbors,
  rasterResult,
  type RasterGrid
} from './raster-grid';
import type {ProcessingTool} from './types';

/**
 * Priority flood from the exterior and from mask boundaries. The predecessor tree
 * gives a deterministic outlet across flats without adding an artificial slope.
 * A pixel is queued once, when the lowest frontier reaches it.
 */
function floodGrid(grid: RasterGrid, heights: Float64Array) {
  const predecessor = new Int32Array(heights.length).fill(-1);
  const visited = new Uint8Array(heights.length);
  const order: number[] = [];
  const queue: number[] = [];
  function before(first: number, second: number) {
    return (
      heights[first] < heights[second] || (heights[first] === heights[second] && first < second)
    );
  }
  function add(index: number) {
    visited[index] = 1;
    let position = queue.length;
    while (position > 0) {
      const parent = Math.floor((position - 1) / 2);
      if (before(queue[parent], index)) break;
      queue[position] = queue[parent];
      position = parent;
    }
    queue[position] = index;
  }
  function removeMinimum() {
    const minimum = queue[0];
    const last = queue.pop()!;
    if (queue.length) {
      let parent = 0;
      while (2 * parent + 1 < queue.length) {
        let child = 2 * parent + 1;
        if (child + 1 < queue.length && before(queue[child + 1], queue[child])) child++;
        if (before(last, queue[child])) break;
        queue[parent] = queue[child];
        parent = child;
      }
      queue[parent] = last;
    }
    return minimum;
  }
  for (let index = 0; index < heights.length; index++) {
    if (!Number.isFinite(heights[index])) continue;
    const neighbors = getNeighbors(grid, index);
    if (neighbors.length < 8 || neighbors.some(neighbor => !Number.isFinite(heights[neighbor])))
      add(index);
  }
  while (queue.length) {
    const current = removeMinimum();
    order.push(current);
    for (const neighbor of getNeighbors(grid, current)) {
      if (visited[neighbor] || !Number.isFinite(heights[neighbor])) continue;
      heights[neighbor] = Math.max(heights[current], heights[neighbor]);
      predecessor[neighbor] = current;
      add(neighbor);
    }
  }
  return {order, predecessor};
}

function routeDrainage(
  grid: RasterGrid,
  elevation: Float64Array,
  fill: boolean,
  threshold: number
) {
  const heights = elevation.slice();
  const {order, predecessor} = fill
    ? floodGrid(grid, heights)
    : {
        order: Array.from(heights.keys())
          .filter(index => Number.isFinite(heights[index]))
          .sort((first, second) => heights[first] - heights[second]),
        predecessor: new Int32Array(heights.length).fill(-1)
      };
  const receivers = new Int32Array(heights.length).fill(-1);
  const accumulation = new Float64Array(heights.length).fill(NaN);
  const basin = accumulation.slice();
  const stream = accumulation.slice();
  const area = accumulation.slice();
  const direction = accumulation.slice();
  const streamOrder = accumulation.slice();
  const reach = accumulation.slice();
  const incoming = new Uint8Array(heights.length);
  const strongest = new Uint8Array(heights.length);
  const multiplicity = new Uint8Array(heights.length);
  // Downstream cells precede contributors in this ordering, including on filled flats.
  for (const current of order) {
    let receiver = predecessor[current];
    let steepest = 0;
    const {east, south} = cellMeters(grid, current);
    const column = current % grid.width;
    const row = Math.floor(current / grid.width);
    for (const neighbor of getNeighbors(grid, current)) {
      if (!(heights[current] > heights[neighbor])) continue;
      const distance = Math.hypot(
        ((neighbor % grid.width) - column) * east,
        (Math.floor(neighbor / grid.width) - row) * south
      );
      const slope = (heights[current] - heights[neighbor]) / distance;
      if (slope > steepest) {
        steepest = slope;
        receiver = neighbor;
      }
    }
    receivers[current] = receiver;
    accumulation[current] = 1;
    area[current] = (east * south) / 1e6;
    basin[current] = receiver < 0 ? current + 1 : basin[receiver];
    if (receiver >= 0) {
      const horizontal = (receiver % grid.width) - column;
      const vertical = row - Math.floor(receiver / grid.width);
      direction[current] = ((Math.atan2(horizontal, vertical) * 180) / Math.PI + 360) % 360;
    }
  }
  for (let position = order.length - 1; position >= 0; position--) {
    const current = order[position];
    const receiver = receivers[current];
    stream[current] = Number(compareWithThreshold(accumulation[current], '>=', threshold));
    if (stream[current]) {
      // Strahler order increases only at a junction of equal highest orders.
      const rank = Math.max(1, strongest[current] + Number(multiplicity[current] >= 2));
      streamOrder[current] = rank;
      if (incoming[current] !== 1) reach[current] = current + 1;
      if (receiver >= 0) {
        incoming[receiver]++;
        reach[receiver] = reach[current];
        if (rank > strongest[receiver]) {
          strongest[receiver] = rank;
          multiplicity[receiver] = 1;
        } else if (rank === strongest[receiver]) {
          multiplicity[receiver]++;
        }
      }
    }
    if (receiver >= 0) {
      accumulation[receiver] += accumulation[current];
      area[receiver] += area[current];
    }
  }
  const bands = {
    'Contributing cells': accumulation,
    'Upstream km²': area,
    'Direction (°)': direction,
    Stream: stream,
    'Stream order': streamOrder,
    'Reach ID': reach,
    Basin: basin,
    'Filled elevation': heights,
    'Fill depth': heights.map((height, index) => height - elevation[index])
  };
  return {bands, receivers};
}

export const drainageTool: ProcessingTool = {
  id: 'drainage-network',
  group: 'Hydrology',
  name: 'Flow accumulation and drainage basins',
  question: 'Where does water collect and which cells drain together?',
  engine: 'CPU',
  kinds: ['point', 'polygon'],
  templates: ['drainage-network'],
  contributors: ['addDrainageNetworkRecipe'],
  check: checkGrid,
  description:
    'D8 routing on a geographic elevation grid. Each cell drains to its steepest lower neighbor. With filling, flats follow the priority flood tree. Edges and missing data can be outlets. Without filling, sinks and flats can end a path.',
  output:
    'Upstream counts including each cell, approximate km², grid bearings, stream mask, Strahler order, reach and basin IDs and fill depths.',
  fields: [
    {type: 'numeric', key: 'field', label: 'Elevation (m)'},
    {
      type: 'boolean',
      key: 'fill',
      label: 'Fill depressions and route flats',
      default: true
    },
    {
      type: 'number',
      key: 'threshold',
      label: 'Stream threshold (cells)',
      min: 1,
      step: 1,
      default: 20
    }
  ],
  run(input) {
    const grid = getGrid(input);
    const field = input.values['field'];
    const fill = Boolean(input.values['fill']);
    const threshold = Number(input.values['threshold']);
    const elevation = getBand(input.layer, grid, field);
    const {bands} = routeDrainage(grid, elevation, fill, threshold);
    return rasterResult(
      input,
      grid,
      'Drainage',
      'Contributing cells',
      bands,
      String(field) +
        ' · D8 · ' +
        (fill ? 'filled' : 'unfilled') +
        ' · streams from ' +
        threshold +
        ' cells',
      'Ocean'
    );
  }
};

export const reachTool: ProcessingTool = {
  ...drainageTool,
  id: 'stream-reaches',
  name: 'Trace stream reaches',
  question: 'Where are the channels and which direction do they flow?',
  description:
    'Trace the D8 drainage network downstream from each source and junction to the next junction or outlet. Raise the contributing-cell threshold to keep larger channels. Isolated single-cell streams have no segment.',
  output:
    'Line features with Strahler order, reach ID, length, elevation drop and contributing cells at the start.',
  run(input) {
    const grid = getGrid(input);
    const field = input.values['field'];
    const fill = Boolean(input.values['fill']);
    const threshold = Number(input.values['threshold']);
    const {bands, receivers} = routeDrainage(
      grid,
      getBand(input.layer, grid, field),
      fill,
      threshold
    );
    const features: MapFeature[] = [];
    for (let start = 0; start < receivers.length; start++) {
      // A reach starts at a source or confluence. The terminal confluence is
      // included as a shared endpoint, never as another segment of this reach.
      if (bands['Reach ID'][start] !== start + 1 || receivers[start] < 0) continue;
      const coordinates = [latticeCellCenter(grid, start)];
      let end = start;
      while (receivers[end] >= 0 && bands['Reach ID'][end] === start + 1) {
        end = receivers[end];
        coordinates.push(latticeCellCenter(grid, end));
      }
      features.push({
        type: 'Feature',
        id: start + 1,
        geometry: {type: 'LineString', coordinates},
        properties: {
          name: 'Reach ' + (start + 1),
          'Reach ID': start + 1,
          'Stream order': bands['Stream order'][start],
          'Contributing cells': bands['Contributing cells'][start],
          'Length (m)': measureDistance(coordinates),
          'Drop (m)': bands['Filled elevation'][start] - bands['Filled elevation'][end],
          Basin: bands['Basin'][start]
        }
      });
    }
    if (!features.length)
      throw new Error('No stream segments. Reduce the threshold or include more connected cells.');
    return {
      name: 'Streams · ' + input.layer.name,
      source:
        input.layer.name +
        ' · ' +
        field +
        ' · D8 · ' +
        (fill ? 'filled' : 'unfilled') +
        ' · ' +
        threshold +
        ' cells',
      features,
      style: {field: 'Stream order', method: 'equal', palette: 'Ocean', size: 2, outline: false}
    };
  }
};
