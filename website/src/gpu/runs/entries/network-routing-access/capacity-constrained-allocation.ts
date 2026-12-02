// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCapacityConstrainedAllocationParameterValues,
  GPUCapacityConstrainedAllocation
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {getFacilityMarkers} from './shared/access';
import {parameters} from './capacity-constrained-allocation.parameters';

const COLUMN_COUNT = 48;
const ROW_COUNT = 16;
const POINT_COUNT = COLUMN_COUNT * ROW_COUNT;
const FACILITY_COUNT = 2;

export default defineOperationRun({
  parameters,
  caption: 'Demand is colored by its assigned facility. Hover a point to see the load.',
  createInputs({world}) {
    // Repeat the unequal-quantile fixture's uniform demand along a stack of parallel rows.
    const span = Math.min(0.84 * world.width, 1.25);
    const left = (world.width - span) / 2;
    const demandPositions = new Float32Array(2 * POINT_COUNT);
    for (let row = 0; row < ROW_COUNT; row++) {
      for (let column = 0; column < COLUMN_COUNT; column++) {
        const point = row * COLUMN_COUNT + column;
        demandPositions[2 * point] = left + (span * column) / (COLUMN_COUNT - 1);
        demandPositions[2 * point + 1] = 0.2 + (0.6 * row) / (ROW_COUNT - 1);
      }
    }
    return {
      demandPositions,
      demandIndex: createPointIndex(demandPositions),
      hoveredPoint: -1,
      facilityPositions: Float32Array.of(left, 0.5, left + span, 0.5),
      capacities: Float32Array.of(POINT_COUNT / 4, (3 * POINT_COUNT) / 4)
    };
  },
  build(builder, inputs) {
    const demand = builder.upload('demand-positions', 'float32x2', inputs.demandPositions);
    const facilities = builder.upload('facility-positions', 'float32x2', inputs.facilityPositions);
    const siteIds = builder.upload('site-colors', 'uint32', Uint32Array.of(0, 1));
    const parameterBuffer = builder.allocate('parameters', 'float32', 2);
    const facilityIds = builder.allocate('facility-ids', 'uint32', POINT_COUNT);
    const achievedMass = builder.allocate('achieved-mass', 'float32', FACILITY_COUNT);
    const validity = builder.allocate('validity', 'uint32', 1);
    builder.graph.add(
      new GPUCapacityConstrainedAllocation({
        demandPositions: demand.view,
        demandMass: builder.upload('demand-mass', 'float32', new Float32Array(POINT_COUNT).fill(1))
          .view,
        facilityPositions: facilities.view,
        capacities: builder.upload('capacities', 'float32', inputs.capacities).view,
        parameters: parameterBuffer.view,
        maximumIterations: 12,
        output: {
          facilityIds: facilityIds.view,
          achievedMass: achievedMass.view,
          weights: builder.allocate('weights', 'float32', FACILITY_COUNT).view,
          maximumRelativeCapacityError: builder.allocate('maximum-relative-error', 'float32', 1)
            .view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view,
            validity: validity.view
          }
        }
      })
    );
    return {
      outputs: {demand, facilities, siteIds, facilityIds, achievedMass, validity},
      update: ({stepSize, relativeTolerance}) =>
        parameterBuffer.write(
          getGPUCapacityConstrainedAllocationParameterValues(stepSize, relativeTolerance)
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'trace assigned demand',
    rest: [0.67, 0.44],
    resolve(pointer, {inputs, outputs, peek}) {
      const facilityIds = peek(outputs.facilityIds);
      const achievedMass = peek(outputs.achievedMass);
      const validity = peek(outputs.validity);
      if (!facilityIds || !achievedMass || !validity) return {};
      if (validity[0] === 0) return {readout: 'Invalid allocation'};
      const point = chooseSticky(inputs.demandIndex, pointer.x, pointer.y, inputs.hoveredPoint);
      inputs.hoveredPoint = point;
      const facility = facilityIds[point];
      if (!(facility < FACILITY_COUNT)) return {};
      const demand: [number, number] = [
        inputs.demandPositions[2 * point],
        inputs.demandPositions[2 * point + 1]
      ];
      const site: [number, number] = [
        inputs.facilityPositions[2 * facility],
        inputs.facilityPositions[2 * facility + 1]
      ];
      return {
        glyphs: [
          {shape: 'line', from: demand, to: site},
          {shape: 'ring', at: site, radius: 0.033}
        ],
        spotlight: {at: demand, radius: 0.12},
        readout: `site ${facility + 1} · mass ${achievedMass[facility]}/${inputs.capacities[facility]}`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {layer: 'dots', context: true, positions: outputs.demand, radius: 2.5},
    {layer: 'dots', positions: outputs.demand, values: outputs.facilityIds, radius: 3.5},
    ...getFacilityMarkers(outputs.facilities, theme, {ids: outputs.siteIds, radius: 7}).map(
      layer => ({...layer, context: true})
    )
  ]
});
