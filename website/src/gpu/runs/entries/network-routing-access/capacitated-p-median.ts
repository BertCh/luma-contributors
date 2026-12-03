// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_CAPACITATED_P_MEDIAN_MISSING,
  GPUCapacitatedPMedian
} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './capacitated-p-median.parameters';

const FACILITY_COLORS = [
  [0.12, 0.64, 0.86, 1],
  [0.48, 0.65, 0.26, 1],
  [0.94, 0.48, 0.17, 1]
] as const;
const DEMAND_COUNT = 2;
const FACILITY_COUNT = FACILITY_COLORS.length;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic costs. Thick links carry more demand. The gesture changes the left site capacity.',
  createInputs: ({world}) => ({
    demandPositions: Float32Array.of(world.width * 0.22, 0.72, world.width * 0.78, 0.72),
    facilityPositions: Float32Array.of(
      world.width * 0.16,
      0.28,
      world.width * 0.5,
      0.28,
      world.width * 0.84,
      0.28
    )
  }),
  build(builder, inputs, values) {
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const capacities = builder.allocate('capacities', 'uint32', FACILITY_COUNT);
    const selected = builder.allocate('selected', 'uint32', FACILITY_COUNT);
    const allocation = builder.allocate('allocation', 'uint32', DEMAND_COUNT * FACILITY_COUNT);
    const gap = builder.allocate('optimality-gap', 'uint32', 1);
    builder.graph.add(
      new GPUCapacitatedPMedian({
        selectCount: 2,
        // The split-demand GPU fixture, with one more right-site quantum for the capacity sweep.
        costs: builder.upload('costs', 'uint32', Uint32Array.of(1, 0, 3, 7, 0, 1)).view,
        demand: builder.upload('demand', 'uint32', Uint32Array.of(3, 1)).view,
        capacities: capacities.view,
        fixedFacilities:
          values.fixedFacilities === 1
            ? builder.upload('fixed-facilities', 'uint32', Uint32Array.of(1, 0, 1)).view
            : undefined,
        output: {
          selectedFacilities: selected.view,
          allocation: allocation.view,
          objective: scalar('objective'),
          lowerBound: scalar('lower-bound'),
          optimalityGap: gap.view,
          status: {
            complete: scalar('complete'),
            invalidCount: scalar('invalid-count'),
            iterationCount: scalar('iteration-count'),
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit-reached'),
            approximation: scalar('approximation'),
            inputIncomplete: scalar('input-incomplete')
          }
        }
      })
    );
    return {
      outputs: {
        selected,
        allocation,
        gap,
        demandPositions: builder.upload('demand-positions', 'float32x2', inputs.demandPositions),
        facilityPositions: builder.upload(
          'facility-positions',
          'float32x2',
          inputs.facilityPositions
        )
      },
      update: current => capacities.write(Uint32Array.of(current.capacities, 50, 3))
    };
  },
  rebuildOn: ['fixedFacilities'],
  async afterRun({inputs, outputs, upload}) {
    const [allocationBytes, selectedBytes] = await Promise.all([
      outputs.allocation.buffer.readAsync(),
      outputs.selected.buffer.readAsync()
    ]);
    const allocation = new Uint32Array(
      allocationBytes.buffer,
      allocationBytes.byteOffset,
      DEMAND_COUNT * FACILITY_COUNT
    );
    const selected = new Uint32Array(
      selectedBytes.buffer,
      selectedBytes.byteOffset,
      FACILITY_COUNT
    );
    return FACILITY_COLORS.flatMap((color, facility) => {
      if (!selected[facility]) return [];
      const facilityX = inputs.facilityPositions[facility * 2];
      const facilityY = inputs.facilityPositions[facility * 2 + 1];
      const links = [];
      for (let demand = 0; demand < DEMAND_COUNT; demand++) {
        const quantity = allocation[demand * FACILITY_COUNT + facility];
        if (quantity === 0) continue;
        links.push({
          segments: upload(
            `link-${facility}-${demand}`,
            'float32x4',
            Float32Array.of(
              inputs.demandPositions[demand * 2],
              inputs.demandPositions[demand * 2 + 1],
              facilityX,
              facilityY
            )
          ),
          radius: 1.5 + quantity * 2.5
        });
      }
      const position = upload(
        `selected-${facility}`,
        'float32x2',
        Float32Array.of(facilityX, facilityY)
      );
      return [{color, links, position}];
    });
  },
  interaction: bindAxes<{facilityPositions: Float32Array}, {gap: RunBuffer<'uint32'>}>(parameters, {
    kind: 'reach',
    hint: 'change left capacity',
    x: 'capacities',
    decorate: (values, _pointer, {inputs, outputs, peek}) => {
      const gap = peek(outputs.gap)?.[0];
      const capacity = `capacity ${values.capacities} quanta`;
      return {
        glyphs: [
          {
            shape: 'ring',
            at: [inputs.facilityPositions[0], inputs.facilityPositions[1]],
            radius: 0.045 + values.capacities * 0.012
          }
        ],
        readout:
          gap === undefined
            ? capacity
            : gap === GPU_CAPACITATED_P_MEDIAN_MISSING
              ? `${capacity} · no allocation`
              : `${capacity} · gap ${gap}`
      };
    }
  }),
  draw: ({outputs, extra, theme}) => [
    {layer: 'dots', context: true, positions: outputs.facilityPositions, radius: 10},
    ...(extra ?? []).flatMap(site =>
      site.links.map(link => ({layer: 'lines' as const, ...link, color: site.color}))
    ),
    {
      layer: 'dots',
      context: true,
      positions: outputs.demandPositions,
      radius: 7,
      color: [...theme.ink, 1]
    },
    ...(extra ?? []).map(site => ({
      layer: 'dots' as const,
      positions: site.position,
      radius: 15,
      color: site.color
    }))
  ]
});
