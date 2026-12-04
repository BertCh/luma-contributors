// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {GPUTerrainPourPointSnap} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './terrain-pour-point-snap.parameters';

const COLUMNS = 21;
const ROWS = 13;
const CELL_COUNT = COLUMNS * ROWS;
const START_COLUMN = 9;
const START_ROW = 8;
const NO_DATA = -9999;

export default defineOperationRun({
  parameters,
  rebuildOn: ['searchDistance'],
  caption:
    'Move an outlet on a synthetic sheared grid. Lines show where the GPU snaps each outlet.',
  createInputs({world}) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS});
    // As in the GPU fixture, a row step also moves half a column in ground space.
    grid.affine = [50, 25, 0, 0, -25, 0];
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = new Float32Array(2 * CELL_COUNT);
    const accumulation = new Float32Array(CELL_COUNT);
    const sourceValidity = new Uint32Array(CELL_COUNT);
    for (let row = 0; row < ROWS; row++) {
      for (let column = 0; column < COLUMNS; column++) {
        const cell = row * COLUMNS + column;
        centers.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), cell * 2);
        const branchOffset = Math.max(0, 4 - Math.floor(column / 3));
        const separation = Math.min(
          Math.abs(row - (6 - branchOffset)),
          Math.abs(row - (6 + branchOffset))
        );
        sourceValidity[cell] = Number(separation <= 1);
        accumulation[cell] = (20 + 3 * column) / (1 + separation * separation);
      }
    }
    accumulation[6 * COLUMNS + 16] = NO_DATA;
    return {
      grid,
      centers,
      pointIndex: createPointIndex(centers),
      accumulation,
      sourceValidity,
      outletCells: Uint32Array.of(
        START_ROW * COLUMNS + START_COLUMN,
        3 * COLUMNS + 4,
        5 * COLUMNS + 16,
        20
      ),
      outletIds: Uint32Array.of(901, 17, 44, 7)
    };
  },
  build(builder, inputs, values) {
    const {graph} = builder;
    const outletCount = inputs.outletIds.length;
    const accumulation = builder.upload('accumulation', 'float32', inputs.accumulation);
    const sourceValidity = builder.upload('source-validity', 'uint32', inputs.sourceValidity);
    const accumulationConverged = builder.allocate('accumulation-converged', 'uint32', 1);
    const outletCells = builder.allocate('outlet-cells', 'uint32', outletCount);
    const outletIds = builder.upload('outlet-ids', 'uint32', inputs.outletIds);
    const snappedCells = builder.allocate('snapped-cells', 'uint32', outletCount);
    const snappedIds = builder.allocate('snapped-ids', 'uint32', outletCount);
    const distance = builder.allocate('snap-distance', 'float32', outletCount);
    const validity = builder.allocate('snap-validity', 'uint32', outletCount);
    const unresolvedCount = builder.allocate('unresolved-count', 'uint32', 1);
    graph.add(
      new GPUTerrainPourPointSnap({
        grid: inputs.grid,
        searchDistance: values.searchDistance,
        accumulation: makeGPURasterBand(accumulation.view, inputs.grid, {
          validity: sourceValidity.view,
          noDataValue: NO_DATA
        }),
        accumulationConverged: accumulationConverged.view,
        pourPoints: outletCells.view,
        pourPointIds: outletIds.view,
        output: {
          pourPoints: snappedCells.view,
          pourPointIds: snappedIds.view,
          distance: distance.view,
          validity: validity.view,
          status: {unresolvedCount: unresolvedCount.view}
        }
      })
    );

    const centers = builder.upload('cell-centers', 'float32x2', inputs.centers);
    const origins = builder.allocate('origin-positions', 'float32x2', outletCount);
    const destinations = builder.allocate('destination-positions', 'float32x2', outletCount);
    const links = builder.allocate('snap-links', 'float32x4', outletCount);
    graph.add({
      getCommandNodes: displayGraph => [
        createWGSLKernelNode(displayGraph, {
          id: 'draw-snap-links',
          operation: 'draw-snap-links',
          invocationCount: outletCount,
          bindings: [
            {name: 'centers', view: centers.view, type: 'f32', access: 'read'},
            {name: 'originCells', view: outletCells.view, type: 'u32', access: 'read'},
            {name: 'targetCells', view: snappedCells.view, type: 'u32', access: 'read'},
            {name: 'origins', view: origins.view, type: 'f32', access: 'read_write'},
            {name: 'destinations', view: destinations.view, type: 'f32', access: 'read_write'},
            {name: 'links', view: links.view, type: 'f32', access: 'read_write'}
          ],
          declarations: /* wgsl */ `
fn drawCellCenter(cell: u32) -> vec2f {
  let word = centersOffset + 2u * cell;
  return vec2f(centers[word], centers[word + 1u]);
}`,
          body: /* wgsl */ `
  let origin = drawCellCenter(originCells[originCellsOffset + index]);
  let targetCell = targetCells[targetCellsOffset + index];
  var destination = vec2f(-10.0);
  var line = vec4f(-10.0);
  if (targetCell < ${CELL_COUNT}u) {
    destination = drawCellCenter(targetCell);
    line = vec4f(origin, destination);
  }
  let originWord = originsOffset + 2u * index;
  origins[originWord] = origin.x;
  origins[originWord + 1u] = origin.y;
  let destinationWord = destinationsOffset + 2u * index;
  destinations[destinationWord] = destination.x;
  destinations[destinationWord + 1u] = destination.y;
  let linkWord = linksOffset + 4u * index;
  links[linkWord] = line.x;
  links[linkWord + 1u] = line.y;
  links[linkWord + 2u] = line.z;
  links[linkWord + 3u] = line.w;`
        })
      ]
    });
    return {
      outputs: {
        accumulation,
        origins,
        outletIds,
        destinations,
        snappedIds,
        links,
        distance,
        unresolvedCount
      },
      update(current) {
        outletCells.write(inputs.outletCells);
        accumulationConverged.write(Uint32Array.of(current.accumulationConverged));
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'place an outlet',
    rest: [(START_COLUMN + 0.5) / COLUMNS, (START_ROW + 0.5) / ROWS],
    resolve(pointer, {inputs, outputs, peek}) {
      const previous = inputs.outletCells[0];
      const cell = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, previous);
      inputs.outletCells[0] = cell;
      const distances = peek(outputs.distance);
      const count = peek(outputs.unresolvedCount);
      const moved = cell !== previous;
      const separation = moved ? undefined : distances?.[0];
      let result = 'outlet';
      if (separation !== undefined) {
        result = Number.isFinite(separation) ? `${separation.toFixed(0)} m snap` : 'no match';
      }
      return {
        rerun: moved,
        glyphs: [
          {shape: 'crosshair', at: [inputs.centers[2 * cell], inputs.centers[2 * cell + 1]]}
        ],
        readout: `${result}${!moved && count ? ` · ${count[0]} unresolved` : ''}`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.accumulation,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 80]
    },
    {
      layer: 'dots',
      context: true,
      positions: outputs.origins,
      values: outputs.outletIds,
      radius: 4
    },
    {layer: 'lines', segments: outputs.links, segmentValues: outputs.snappedIds, radius: 2},
    {layer: 'dots', positions: outputs.destinations, values: outputs.snappedIds, radius: 6}
  ]
});
