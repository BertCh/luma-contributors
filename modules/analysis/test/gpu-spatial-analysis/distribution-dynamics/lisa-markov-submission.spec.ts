// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPULISAMarkov} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-lisa-markov';
import {getGPUSpatialAutocorrelationParameterValues} from '../../../src/gpu-spatial-analysis/spatial-autocorrelation/spatial-autocorrelation-parameters';
import {AnalysisRig} from '../catchment-accessibility/rig';
import {createGeometryFixture} from '../outline-geometry/geometry-fixture';
import {requireTestDevice} from '../../utils/require-test-device';
import * as giddy from './markov-giddy-fixture';

for (const gating of ['none', 'significance'] as const) {
  it(`LISA rewrites shared z-scores between periods and encodings with ${gating} gating`, async () => {
    // The core binding limit forces analytic classification to read the stored z-scores.
    const device = await getWebGPUTestDevice('core');
    requireTestDevice(device);
    const firstPeriod = [-1, -12, 1, 1, 1, 3, 3, 4];
    const secondPeriod = [-1, -1, 1, 12, -1, -3, -3, -4];
    const rows = firstPeriod.length;
    const missing = firstPeriod.map(() => NaN);
    // With one neighbor, the z magnitude is its distance from the mean of the other seven
    // divided by their population standard deviation. At alpha 0.05 only |z| ≈ 2.39 passes
    // in either period: row 0 in the first (low-low), and row 2 in the second (high-high).
    const firstStates = gating === 'none' ? [3, 3, 1, 1, 1, 1, 1, 1] : [3, 0, 0, 0, 0, 0, 0, 0];
    const secondStates = gating === 'none' ? [3, 3, 1, 1, 3, 3, 3, 3] : [0, 0, 1, 0, 0, 0, 0, 0];
    const getTransitionCounts = (source: number[], target: number[]) => {
      const counts = new Array(25).fill(0);
      for (let row = 0; row < rows; row++) counts[source[row] * 5 + target[row]]++;
      return counts;
    };
    const fixture = createGeometryFixture(device, {
      inputs: {
        values: {
          format: 'float32',
          values: Float32Array.of(...firstPeriod, ...missing, ...firstPeriod, ...secondPeriod)
        },
        offsets: {
          format: 'uint32',
          values: Uint32Array.from({length: rows + 1}, (_, row) => row)
        },
        neighbors: {
          format: 'uint32',
          values: Uint32Array.from({length: rows}, (_, row) => row ^ 1)
        },
        weights: {format: 'float32', values: new Float32Array(rows).fill(1)},
        parameters: {
          format: 'float32',
          values: getGPUSpatialAutocorrelationParameterValues({})
        }
      },
      outputs: {
        quadrants: {format: 'uint32', length: 4 * rows},
        counts: {format: 'uint32', length: 25},
        ignored: {format: 'uint32', length: 1}
      },
      create: ({inputs, outputs}) => {
        const markov = new GPULISAMarkov({
          values: inputs['values'] as never,
          weights: {
            offsets: inputs['offsets'] as never,
            neighbors: inputs['neighbors'] as never,
            weights: inputs['weights'] as never
          },
          periodCount: 4,
          parameters: inputs['parameters'] as never,
          gating,
          output: {
            quadrants: outputs['quadrants'] as never,
            counts: outputs['counts'] as never,
            ignored: outputs['ignored'] as never
          }
        });
        return {
          getCommandNodes(graph) {
            const nodes = markov.getCommandNodes(graph);
            if (gating === 'significance') {
              expect(nodes.filter(node => /-moran-\d+-classify$/.test(node.id))).toHaveLength(4);
            }
            return nodes;
          }
        };
      }
    });
    try {
      const first = await fixture.run();
      const excluded = new Array(rows).fill(0xffffffff);
      expect(first['quadrants']).toEqual([
        ...firstStates,
        ...excluded,
        ...firstStates,
        ...secondStates
      ]);
      expect(first['counts']).toEqual(getTransitionCounts(firstStates, secondStates));
      expect(first['ignored']).toEqual([2 * rows]);

      fixture.writeInput(
        'values',
        Float32Array.of(...missing, ...secondPeriod, ...firstPeriod, ...missing)
      );
      const second = await fixture.run();
      expect(second['quadrants']).toEqual([
        ...excluded,
        ...secondStates,
        ...firstStates,
        ...excluded
      ]);
      expect(second['counts']).toEqual(getTransitionCounts(secondStates, firstStates));
      expect(second['ignored']).toEqual([2 * rows]);
      expect(fixture.getCompileCount()).toBe(0);
    } finally {
      fixture.destroy();
    }
  });
}

for (const diagnostics of [false, true]) {
  for (const [name, values, states, counts, ignored] of [
    ['all-period missing', giddy.C1_VALUES, giddy.C1_STATES, giddy.C1_COUNTS, giddy.C1_IGNORED],
    ['one-period missing', giddy.C2_VALUES, giddy.C2_STATES, giddy.C2_COUNTS, giddy.C2_IGNORED]
  ] as const) {
    it(`submits the isolated 37-row giddy LISA chain: ${name}, diagnostics ${diagnostics}`, async () => {
      const device = await getWebGPUTestDevice();
      requireTestDevice(device);
      const rig = new AnalysisRig(device);
      try {
        const offsets = [0];
        const neighbors: number[] = [];
        const weights: number[] = [];
        for (let row = 0; row < 36; row++) {
          const adjacent = [];
          if (row >= 6) adjacent.push(row - 6);
          if (row % 6 > 0) adjacent.push(row - 1);
          if (row % 6 < 5) adjacent.push(row + 1);
          if (row < 30) adjacent.push(row + 6);
          neighbors.push(...adjacent);
          weights.push(...adjacent.map(() => 1 / adjacent.length));
          offsets.push(neighbors.length);
        }
        offsets.push(neighbors.length); // Row 36 is an island.
        const output = {
          quadrants: rig.output('uint32', 148),
          counts: rig.output('uint32', 25),
          ignored: rig.output('uint32', 1),
          ...(diagnostics
            ? {steadyStates: rig.output('float32', 5), stateSparsity: rig.output('uint32', 2)}
            : {})
        };
        rig.run(
          new GPULISAMarkov({
            values: rig.input(Float32Array.from(values), 'float32'),
            weights: {
              ...rig.weights({offsets, neighbors, weights}),
              information: {rowCount: 37, transform: 'row', symmetric: false}
            },
            periodCount: 4,
            parameters: rig.input(getGPUSpatialAutocorrelationParameterValues({}), 'float32'),
            output
          })
        );
        expect(await rig.readUint(output.quadrants)).toEqual(
          states.map(state => (state < 0 ? 0xffffffff : state))
        );
        expect(await rig.readUint(output.counts)).toEqual(counts);
        expect((await rig.readUint(output.ignored))[0]).toBe(ignored);
      } finally {
        rig.destroy();
      }
    });
  }
}
