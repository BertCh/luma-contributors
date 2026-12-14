// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUPointDensity} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createTransientView} from '@luma.gl/graph/api';
import {assignGridCell, type MapFeature} from '../../../map/features';
import {EARTH_CIRCUMFERENCE_METERS, type Bounds} from '../../../map/projection';
import type {ToolImplementation, ToolInput, ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';
import {bind, getColumnCapacityIssue, requireColumnDevice, runColumnGraph} from './column-graph';
import {checkStatusWord, packPointPositions, readUint32Buffer} from './pack';

const WORLD: Bounds = [-180, -90, 180, 90];
const MAXIMUM_LOCATIONS = 100_000;
const MAXIMUM_BANDS = 256;
const MAXIMUM_CELLS = 1_000_000;
const CONTRIBUTOR = 'GPUPointDensity';

type Band = {row: number; columns: number; firstColumn: number; width: number; bounds: Bounds};
type GridInput = ToolInput & Pick<ToolRun, 'values' | 'device' | 'engine'>;
type GridPlan = ReturnType<typeof prepareGrid>;

class GridAdmissionError extends Error {}

// The dispatcher passes its fresh settings object to both supports() and run().
const preparedGrids = new WeakMap<
  GridInput['values'],
  {
    layer: GridInput['layer'];
    rows: GridInput['rows'];
    plan: GridPlan;
  }
>();

function getLocationCount({layer, rows}: ToolInput) {
  let count = 0;
  for (const row of rows) {
    const {geometry} = layer.features[row];
    if (geometry.type === 'Point') count++;
    else if (geometry.type === 'MultiPoint') count += geometry.coordinates.length;
    else throw new GridAdmissionError('Choose only points or multipoints.');
    if (count > MAXIMUM_LOCATIONS)
      throw new GridAdmissionError(
        'Grid exceeds the 100,000 point location WebGPU limit. Filter the input or choose the CPU engine.'
      );
  }
  return count;
}

function previousPositiveFloat32(value: number) {
  // Latitude was shifted by 90 degrees, so every interior band edge is positive.
  const bits = new Uint32Array(Float32Array.of(value).buffer);
  bits[0]--;
  return new Float32Array(bits.buffer)[0];
}

export function planGridBands(positions: Float32Array, meters: number) {
  if (!Number.isFinite(meters) || meters <= 0)
    throw new Error('Cell size must be a positive finite number of meters.');
  const height = Math.max(1, Math.round(EARTH_CIRCUMFERENCE_METERS / (2 * meters)));
  if (!Number.isSafeInteger(height) || height > 2 ** 24)
    throw new GridAdmissionError(
      'Grid exceeds the 16,777,216 global latitude band limit. Increase cell size or choose the CPU engine.'
    );

  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;
  for (let index = 0; index < positions.length; index += 2) {
    west = Math.min(west, positions[index]);
    east = Math.max(east, positions[index]);
    south = Math.min(south, positions[index + 1] - 90);
    north = Math.max(north, positions[index + 1] - 90);
  }
  // Include a float32 coordinate quantum on either side of the selection extent.
  const latitudePadding = 2 ** -16;
  const firstRow = assignGridCell([0, south - latitudePadding], WORLD, 1, height, 'south').row;
  const lastRow = assignGridCell([0, north + latitudePadding], WORLD, 1, height, 'south').row;
  const bandCount = lastRow - firstRow + 1;
  if (bandCount > MAXIMUM_BANDS)
    throw new GridAdmissionError(
      'Grid exceeds the 256 latitude band WebGPU limit. Increase cell size, filter the input or choose the CPU engine.'
    );
  if ((bandCount * positions.length) / 2 > 8_000_000)
    throw new GridAdmissionError(
      'Grid exceeds the 8,000,000 point-band WebGPU limit. Increase cell size, filter the input or choose the CPU engine.'
    );

  const bands: Band[] = [];
  for (let row = firstRow; row <= lastRow; row++) {
    const {
      bounds: [, bottom, , top]
    } = assignGridCell(row, WORLD, 1, height, 'south');
    const scale = Math.cos(((bottom + top) * Math.PI) / 360);
    const columns = Math.max(1, Math.round((EARTH_CIRCUMFERENCE_METERS * scale) / meters));
    const centerLatitude = (bottom + top) / 2;
    const westCell = assignGridCell([west, centerLatitude], WORLD, columns, height, 'south').column;
    const eastCell = assignGridCell([east, centerLatitude], WORLD, columns, height, 'south').column;
    const firstColumn = Math.max(0, westCell - 1);
    const lastColumn = Math.min(columns - 1, eastCell + 1);
    const first = assignGridCell(
      row * columns + firstColumn,
      WORLD,
      columns,
      height,
      'south'
    ).bounds;
    const last = assignGridCell(row * columns + lastColumn, WORLD, columns, height, 'south').bounds;
    const minimumLatitude = Math.fround(bottom + 90);
    const maximumLatitude = row === height - 1 ? 180 : previousPositiveFloat32(top + 90);
    const bounds: Bounds = [
      Math.fround(first[0]),
      minimumLatitude,
      Math.fround(last[2]),
      maximumLatitude
    ];
    if (bounds[0] >= bounds[2] || minimumLatitude >= maximumLatitude)
      throw new GridAdmissionError(
        'Grid cells exceed float32 coordinate resolution. Increase cell size or choose the CPU engine.'
      );
    bands.push({row, columns, firstColumn, width: lastColumn - firstColumn + 1, bounds});
  }
  return {bands, height};
}

function prepareGrid(input: GridInput) {
  if (!input.rows.length) throw new Error('Select at least one feature.');
  const count = getLocationCount(input);
  if (!count)
    throw new GridAdmissionError(
      'No usable point locations. Choose the CPU engine to return an empty grid.'
    );

  let positions: Float32Array;
  try {
    ({positions} = packPointPositions(input, [0, -90]));
  } catch (error) {
    // The shared packer currently reports these expected coordinate refusals
    // as plain Errors. Let unexpected packing exceptions retain their identity.
    if (
      error instanceof Error &&
      error.constructor === Error &&
      [
        'Choose points within the Web Mercator map.',
        'Coordinates exceed the float32 range.',
        'Distinct positions coincide at float32 precision. Choose a smaller extent.'
      ].includes(error.message)
    )
      throw new GridAdmissionError(error.message + ' Choose the CPU engine.', {cause: error});
    throw error;
  }
  const meters = Number(input.values['meters']);
  const {bands, height} = planGridBands(positions, meters);
  const cellCount = bands.reduce((total, band) => total + band.width, 0);
  if (cellCount > MAXIMUM_CELLS)
    throw new GridAdmissionError(
      'Grid exceeds the 1,000,000 grid cell WebGPU limit. Increase cell size, filter the input or choose the CPU engine.'
    );
  const largestBand = Math.max(...bands.map(band => band.width));
  return {positions, count, meters, bands, height, cellCount, largestBand};
}

function checkGridCapacity(device: GridInput['device'], plan: GridPlan) {
  const {count, cellCount, largestBand} = plan;
  const issue = getColumnCapacityIssue(
    device,
    CONTRIBUTOR,
    cellCount,
    MAXIMUM_CELLS,
    Math.max(count * 8, largestBand * 4),
    cellCount * 24 + count * 24,
    'grid cells'
  );
  if (issue) throw new GridAdmissionError(issue);
}

export function assembleGridBand(band: Band, height: number, counts: Uint32Array): MapFeature[] {
  const features: MapFeature[] = [];
  for (const [index, count] of counts.entries()) {
    if (!count) continue;
    const column = band.firstColumn + index;
    const {
      bounds: [west, south, east, north]
    } = assignGridCell(band.row * band.columns + column, WORLD, band.columns, height, 'south');
    // Wide cells need intermediate vertices so edges follow the intended band.
    const segments = band.columns > 2 ? 1 : 4 / band.columns;
    const longitudes = Array.from({length: segments + 1}, (_, index) =>
      index === segments ? east : west + ((east - west) * index) / segments
    );
    const ring = [
      ...longitudes.map(longitude => [longitude, south]),
      ...longitudes.reverse().map(longitude => [longitude, north]),
      [west, south]
    ];
    features.push({
      type: 'Feature',
      geometry: {type: 'Polygon', coordinates: [ring]},
      properties: {count}
    });
  }
  return features;
}

export default {
  contributors: [CONTRIBUTOR],
  difference:
    'WebGPU publishes occupied cells from south to north and west to east. Float32 can move points across a cell edge, so choose CPU when you need to rejoin points to their exact grid cells.',
  supports(input: GridInput) {
    const {values, layer, rows, device} = input;
    preparedGrids.delete(values);
    try {
      const plan = prepareGrid(input);
      checkGridCapacity(device, plan);
      preparedGrids.set(values, {layer, rows, plan});
      return true;
    } catch (error) {
      if (input.engine === 'WebGPU' || !(error instanceof GridAdmissionError)) throw error;
      return false;
    }
  },
  async run(input) {
    const device = requireColumnDevice(input);
    const cached = preparedGrids.get(input.values);
    preparedGrids.delete(input.values);
    const plan =
      cached?.layer === input.layer &&
      cached.rows === input.rows &&
      cached.plan.meters === Number(input.values['meters'])
        ? cached.plan
        : prepareGrid(input);
    const {positions, count, meters, bands, height} = plan;
    checkGridCapacity(device, plan);
    const budget = input.outputLimits && createWorkflowBudget(input.outputLimits);
    return runColumnGraph(input, 'atlas-grid', async ({graph, storage, submit}) => {
      const points = bind(graph, storage('grid-points', positions), 'float32x2');
      const outputs = bands.map(band => {
        const id = 'latitude-band-' + band.row;
        const counts = storage(id + '-counts', band.width);
        const overflow = storage(id + '-overflow', 1);
        graph.add(
          new GPUPointDensity({
            id,
            positions: points,
            binning: 'grid',
            gridSize: [band.width, 1],
            bounds: band.bounds,
            statistic: 'count',
            output: {
              values: createTransientView(graph, id + '-values', 'float32', band.width),
              counts: bind(graph, counts, 'uint32'),
              status: {overflow: bind(graph, overflow, 'uint32')}
            }
          })
        );
        return {band, counts, overflow};
      });
      await submit();
      const bandResults: {band: Band; counts: Uint32Array}[] = [];
      let assignedCount = 0;
      let occupiedCells = 0;
      for (const {band, counts, overflow} of outputs) {
        checkStatusWord(await readUint32Buffer(overflow, input.signal, 1), CONTRIBUTOR);
        const bandCounts = await readUint32Buffer(counts, input.signal, band.width);
        for (const count of bandCounts) {
          assignedCount += count;
          if (count) occupiedCells++;
        }
        // Each occupied cell publishes a feature with one count attribute.
        budget?.check(occupiedCells, occupiedCells * (1 + 2));
        bandResults.push({band, counts: bandCounts});
      }
      if (assignedCount !== count)
        throw new Error(
          'WebGPU did not assign every point exactly once. Increase cell size or choose the CPU engine.'
        );
      return {
        name: `Grid · ${meters} m`,
        source: `${input.layer.name} · ${input.rows.length.toLocaleString()} features · WebGPU (${CONTRIBUTOR})`,
        features: bandResults.flatMap(({band, counts}) => assembleGridBand(band, height, counts)),
        style: {field: 'count', palette: 'Ocean', opacity: 0.88}
      };
    });
  }
} satisfies ToolImplementation;
