// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUVehicleRelocation} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createMatrixTicks} from '../../text';
import {parameters} from './vehicle-relocation.parameters';

// Seed tours A: [1, 2, 3] and B: [4], with an implicit depot at row zero.
const CUSTOMER_LABELS = ['1', '2', '3', '4'];
const GAP_LABELS = ['A0', 'A1', 'A2', 'A3', 'B0', 'B1'];
const CANDIDATE_COUNT = CUSTOMER_LABELS.length * GAP_LABELS.length;
const PANEL = [0.16, 0.18, 0.94, 0.74] as const;

function getMatrixRectangle(width: number) {
  return [PANEL[0] * width, PANEL[1], PANEL[2] * width, PANEL[3]] as const;
}

export default defineOperationRun({
  parameters,
  caption: 'Change capacity for vehicle B or demand at stop 3. Probe a gap to see its cost change.',
  createInputs: () => ({
    // The compact directed matrix from the four-customer headless fixture.
    costs: Float32Array.of(
      Infinity,
      4,
      3,
      6,
      5,
      3,
      0,
      1,
      9,
      9,
      4,
      3,
      0,
      8,
      7,
      5,
      8,
      9,
      0,
      1,
      7,
      8,
      8,
      2,
      0
    )
  }),
  build(builder, {costs}) {
    const customerCount = CUSTOMER_LABELS.length;
    const stopCount = customerCount + 1;
    const stops = builder.upload('stops', 'uint32', Uint32Array.of(0, 1, 2, 3, 4));
    const vehicleCapacities = builder.allocate('capacities', 'uint32', 2);
    const customerDemands = builder.allocate('demands', 'uint32', customerCount);
    const candidateDelta = builder.allocate('candidate-delta', 'float32', CANDIDATE_COUNT);
    const candidateValidity = builder.allocate('candidate-validity', 'uint32', CANDIDATE_COUNT);
    const selectedMove = builder.allocate('selected-move', 'uint32', 1);
    builder.graph.add(
      new GPUVehicleRelocation({
        matrix: {
          values: builder.upload('matrix-costs', 'float32', costs).view,
          startNodes: stops.view,
          targetNodes: stops.view,
          rowCount: stopCount,
          columnCount: stopCount,
          startsPerRow: 1,
          direction: 'start-to-target'
        },
        customerRows: builder.upload('seed-customers', 'uint32', Uint32Array.of(1, 2, 3, 4)).view,
        routeOffsets: builder.upload('seed-offsets', 'uint32', Uint32Array.of(0, 3, 4)).view,
        vehicleCapacities: vehicleCapacities.view,
        customerDemands: customerDemands.view,
        output: {
          customerRows: builder.allocate('result-customers', 'uint32', customerCount).view,
          routeOffsets: builder.allocate('result-offsets', 'uint32', 3).view,
          routeLoads: builder.allocate('result-loads', 'uint32', 2).view,
          cost: builder.allocate('result-cost', 'float32', 1).view,
          validity: builder.allocate('result-validity', 'uint32', 1).view,
          selectedMove: selectedMove.view,
          candidateDelta: candidateDelta.view,
          candidateValidity: candidateValidity.view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            code: builder.allocate('code', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        candidateDelta,
        candidateValidity,
        selectedMove,
        grid: builder.allocate('candidate-grid', 'uint32', CANDIDATE_COUNT)
      },
      update: values => {
        vehicleCapacities.write(Uint32Array.of(4, values.vehicleCapacities));
        customerDemands.write(Uint32Array.of(1, 1, values.customerDemands, 2));
      }
    };
  },
  async afterRun({outputs, read}) {
    const [selectedMove, candidateValidity, candidateDelta] = await Promise.all([
      read(outputs.selectedMove),
      read(outputs.candidateValidity),
      read(outputs.candidateDelta)
    ]);
    return {
      winner: new Uint32Array(selectedMove.buffer, selectedMove.byteOffset, 1)[0],
      validity: new Uint32Array(
        candidateValidity.buffer,
        candidateValidity.byteOffset,
        CANDIDATE_COUNT
      ),
      deltas: new Float32Array(candidateDelta.buffer, candidateDelta.byteOffset, CANDIDATE_COUNT)
    };
  },
  draw: ({outputs, extra, extraIsCurrent, theme, world}) => {
    const layout = {columns: GAP_LABELS.length, rows: CUSTOMER_LABELS.length, panel: PANEL};
    return [
      {layer: 'raster', ...layout, context: true, values: outputs.grid, categories: [theme.muted]},
      {
        layer: 'raster',
        ...layout,
        values: outputs.candidateDelta,
        ramp: 'diverging',
        range: [-10, 10]
      },
      {
        layer: 'raster',
        ...layout,
        values: outputs.grid,
        highlight: {id: extraIsCurrent ? extra?.winner : undefined, color: [...theme.ink, 0.45]}
      },
      {
        layer: 'text',
        ...createMatrixTicks({
          rectangle: getMatrixRectangle(world.width),
          rows: CUSTOMER_LABELS,
          columns: GAP_LABELS,
          rowTitle: 'Stop',
          columnTitle: 'Insertion gap'
        })
      }
    ];
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a move',
    rest: [0.875, 0.61],
    resolveAfterRun: true,
    resolve(pointer, {extra, world}) {
      const rectangle = getMatrixRectangle(world.width);
      const columns = GAP_LABELS.length;
      const rows = CUSTOMER_LABELS.length;
      const {column, row, index} = getRasterCell(columns, rows, rectangle, pointer.x, pointer.y);
      const [x, y] = getRasterCellCenter(columns, rows, rectangle, column, row);
      const halfWidth = (rectangle[2] - rectangle[0]) / columns / 2;
      const halfHeight = (rectangle[3] - rectangle[1]) / rows / 2;
      const move = `Stop ${CUSTOMER_LABELS[row]} → ${GAP_LABELS[column]}`;
      const result =
        extra?.validity[index] === 1
          ? `Δ ${extra.deltas[index]}${extra.winner === index ? ' · selected' : ''}`
          : 'infeasible';
      return {
        spotlight: null,
        glyphs: [
          {
            shape: 'box',
            minimum: [x - halfWidth, y - halfHeight],
            maximum: [x + halfWidth, y + halfHeight]
          }
        ],
        readout: extra ? `${move} · ${result}` : move
      };
    }
  }
});
