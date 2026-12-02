// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {addFacilityScenarioRecipe} from '../../../src/gpu-network/recipes/network-scenarios-recipe';
import {getGPUNetworkAccessibilityParameterValues} from '../../../src/gpu-network/network-accessibility/index';
import {GPUNetworkCostMatrix} from '../../../src/gpu-network/network-accessibility/gpu-network-cost-matrix';
import {requireTestDevice} from '../../utils/require-test-device';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {RecipeTestFixture} from '../../gpu-spatial-analysis/recipes/recipe-harness';

it.each([
  1, 8
])('uses route evidence to classify demand (%d routing rounds)', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'facility-route-evidence');
  try {
    const exhausted = maximumIterations === 1;
    const demandNodes = exhausted ? Uint32Array.of(2) : Uint32Array.of(1, 2, 3);
    const demandCount = demandNodes.length;
    const horizon = fixture.output('horizon', 'float32', 1);
    const converged = fixture.output('converged', 'uint32', 1);
    const costs = fixture.output('costs', 'float32', demandCount);
    const matrix = new GPUNetworkCostMatrix({
      // Reverse CSR for demand-to-facility trips. Node 3 is disconnected.
      topology: {
        offsets: fixture.input('offsets', Uint32Array.of(0, 1, 2, 2, 2), 'uint32', 5),
        neighbors: fixture.input('neighbors', Uint32Array.of(1, 2), 'uint32', 2),
        weights: fixture.input('weights', Float32Array.of(2, 3), 'float32', 2)
      },
      direction: 'target-to-start',
      startNodes: fixture.input('facility-node', Uint32Array.of(0), 'uint32', 1),
      targetNodes: fixture.input('demand-nodes', demandNodes, 'uint32', demandCount),
      maximumIterations,
      localIterations: 1,
      costLimit: horizon.view,
      output: {costs: costs.view, status: {converged: converged.view}}
    });
    fixture.graph.add(matrix);
    const parameters = fixture.output('parameters', 'float32', 4);
    const accessibility = fixture.output('accessibility', 'float32', demandCount);
    const nearestCosts = fixture.output('nearest-costs', 'float32', demandCount);
    const nearestFacilities = fixture.output('nearest-facilities', 'uint32', demandCount);
    const mask = fixture.output('mask', 'uint32', 1);
    const covered = fixture.output('covered', 'float32', 1);
    const uncovered = fixture.output('uncovered', 'float32', 1);
    const unknown = fixture.output('unknown', 'float32', 1);
    const complete = fixture.output('complete', 'uint32', 1);
    addFacilityScenarioRecipe(fixture.graph, {
      matrix: matrix.result,
      demand: fixture.input(
        'demand',
        exhausted ? Float32Array.of(7) : Float32Array.of(2, 3, 5),
        'float32',
        demandCount
      ),
      supply: fixture.input('supply', Float32Array.of(1), 'float32', 1),
      facilityMask: mask.view,
      parameters: parameters.view,
      outputs: {
        accessibility: accessibility.view,
        nearestCosts: nearestCosts.view,
        nearestFacilities: nearestFacilities.view,
        coveredDemand: covered.view,
        uncoveredDemand: uncovered.view,
        unknownDemand: unknown.view,
        complete: complete.view
      }
    });
    const scenarios = exhausted
      ? [
          {
            horizon: 6,
            threshold: 1,
            open: 1,
            converged: 0,
            complete: 0,
            nearest: [NaN],
            totals: [0, 0, 7]
          },
          {
            horizon: 6,
            threshold: 1,
            open: 0,
            converged: 0,
            complete: 0,
            nearest: [Infinity],
            totals: [0, 7, 0]
          }
        ]
      : [
          {
            horizon: 2,
            threshold: 6,
            open: 1,
            converged: 1,
            complete: 0,
            nearest: [2, NaN, NaN],
            totals: [2, 0, 8]
          },
          {
            horizon: 2,
            threshold: 2,
            open: 1,
            converged: 1,
            complete: 1,
            nearest: [2, NaN, NaN],
            totals: [2, 8, 0]
          },
          {
            horizon: Infinity,
            threshold: 6,
            open: 1,
            converged: 1,
            complete: 1,
            nearest: [2, 5, Infinity],
            totals: [5, 5, 0]
          }
        ];
    for (const scenario of scenarios) {
      horizon.buffer.write(Float32Array.of(scenario.horizon));
      mask.buffer.write(Uint32Array.of(scenario.open));
      parameters.buffer.write(
        getGPUNetworkAccessibilityParameterValues({threshold: scenario.threshold})
      );
      fixture.run();
      expect(await fixture.readUint32(converged, 1)).toEqual([scenario.converged]);
      expect(await fixture.readUint32(complete, 1)).toEqual([scenario.complete]);
      expect(await fixture.readFloat32(nearestCosts, demandCount)).toEqual(scenario.nearest);
      expect(await fixture.readUint32(nearestFacilities, demandCount)).toEqual(
        scenario.nearest.map(cost => (Number.isFinite(cost) ? 0 : 0xffffffff))
      );
      expect(
        (
          await Promise.all(
            [covered, uncovered, unknown].map(total => fixture.readFloat32(total, 1))
          )
        ).flat()
      ).toEqual(scenario.totals);
      if (scenario.converged) {
        expect(await fixture.readFloat32(accessibility, demandCount)).toEqual(
          scenario.nearest.map(cost => Number(Number.isFinite(cost) && cost <= scenario.threshold))
        );
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('parallel facility summaries match a float64 demand oracle across partial groups and live masks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'facility-summary');
  let compiled: ReturnType<typeof fixture.graph.compile> | undefined;
  try {
    const demandCount = 513;
    const demand = fixture.output('demand', 'float32', demandCount);
    const mask = fixture.output('mask', 'uint32', 2);
    const parameters = fixture.output('parameters', 'float32', 4);
    const costs = Float32Array.from({length: 2 * demandCount}, (_, position) => {
      const row = position % demandCount;
      return row % 7 === 0 ? Infinity : position < demandCount ? row % 5 : 2;
    });
    const coveredDemand = fixture.output('covered', 'float32', 1);
    const uncoveredDemand = fixture.output('uncovered', 'float32', 1);
    const invalidDemandCount = fixture.output('invalid', 'uint32', 1);
    const nearestFacilities = fixture.output('nearest-facilities', 'uint32', demandCount);
    addFacilityScenarioRecipe(fixture.graph, {
      costs: fixture.input('costs', costs, 'float32', costs.length),
      demand: demand.view,
      supply: fixture.input('supply', new Float32Array([1, 1]), 'float32', 2),
      facilityMask: mask.view,
      parameters: parameters.view,
      outputs: {
        coveredDemand: coveredDemand.view,
        uncoveredDemand: uncoveredDemand.view,
        invalidDemandCount: invalidDemandCount.view,
        nearestFacilities: nearestFacilities.view
      }
    });
    compiled = fixture.graph.compile();
    for (const scenario of [
      {mask: [1, 1], threshold: 2, invalid: false},
      {mask: [0, 0], threshold: 2, invalid: false},
      {mask: [0, 1], threshold: 1, invalid: false},
      {mask: [1, 1], threshold: NaN, invalid: false},
      {mask: [1, 1], threshold: 2, invalid: true}
    ]) {
      const weights = Float32Array.from({length: demandCount}, (_, row) => {
        if (scenario.invalid) return NaN;
        return row % 13 === 0 ? NaN : row % 11 === 0 ? -1 : (row % 17) / 7;
      });
      demand.buffer.write(weights);
      mask.buffer.write(new Uint32Array(scenario.mask));
      const parameterValues = getGPUNetworkAccessibilityParameterValues({threshold: 2});
      parameterValues[0] = scenario.threshold;
      parameters.buffer.write(parameterValues);
      submitGraph(device, compiled, undefined);
      let covered = 0;
      let uncovered = 0;
      let invalid = 0;
      const facilities: number[] = [];
      weights.forEach((weight, row) => {
        let nearest = Infinity;
        let selected = 0xffffffff;
        scenario.mask.forEach((active, facility) => {
          const cost = costs[facility * demandCount + row];
          if (active && Number.isFinite(cost) && cost >= 0 && cost < nearest) {
            nearest = cost;
            selected = facility;
          }
        });
        facilities.push(selected);
        if (!Number.isFinite(weight) || weight < 0) invalid++;
        else if (Number.isFinite(nearest) && nearest <= scenario.threshold) covered += weight;
        else uncovered += weight;
      });
      expect(await fixture.readUint32(nearestFacilities, demandCount)).toEqual(facilities);
      expect(await fixture.readUint32(invalidDemandCount, 1)).toEqual([invalid]);
      const actualCovered = (await fixture.readFloat32(coveredDemand, 1))[0];
      const actualUncovered = (await fixture.readFloat32(uncoveredDemand, 1))[0];
      expect(Math.abs(actualCovered - covered)).toBeLessThanOrEqual(2e-6 * covered + 1e-6);
      expect(Math.abs(actualUncovered - uncovered)).toBeLessThanOrEqual(2e-6 * uncovered + 1e-6);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
