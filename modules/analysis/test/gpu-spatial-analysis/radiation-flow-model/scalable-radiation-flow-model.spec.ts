// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {describe, expect, it} from 'vitest';
import {getCoreDefaultBuffer} from '../../../src/analysis-core/graph-support/buffer-identity';
import {
  getGPUKernelFlowSmoothingParameterValues,
  GPUKernelFlowSmoothing
} from '../../../src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing';
import {
  GPUScalableRadiationFlowModel,
  type GPUScalableRadiationFlowModelProps
} from '../../../src/gpu-spatial-analysis/radiation-flow-model/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {GraphHarness} from '../trajectory-staypoints/movement-spec-utils';
import {
  computeProductKernelFlowMeanReference,
  computeRadiationRowReference,
  FLOW_MEAN_MEMBERSHIP_MARGIN,
  FLOW_MEAN_OVERSHOOT,
  RADIATION_GEOGRAPHIC_COINCIDENCE,
  RADIATION_TIED_ZONES,
  type RadiationReferenceInputs
} from './radiation-flow-model-reference';

type RadiationNormalization = NonNullable<GPUScalableRadiationFlowModelProps['normalization']>;

async function runRadiation(
  fixture: RadiationReferenceInputs,
  normalization: RadiationNormalization,
  spatialContext?: GPUScalableRadiationFlowModelProps['spatialContext']
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = new GraphHarness(device, 'mob10-scalable-radiation');
  const zoneCount = fixture.populations.length;
  const flows = harness.output('flows', 'float32', zoneCount * zoneCount);
  const invalidInput = harness.output('invalid-input', 'uint32', zoneCount);
  harness.graph.add(
    new GPUScalableRadiationFlowModel({
      positions: harness.input('positions', fixture.positions, 'float32x2', zoneCount),
      populations: harness.input('populations', fixture.populations, 'float32', zoneCount),
      outflows: harness.input('outflows', fixture.outflows, 'float32', zoneCount),
      normalization,
      spatialContext,
      output: {flows: flows.view, status: {invalidInput: invalidInput.view}}
    })
  );
  return harness.run(async () => ({
    flows: await readFloat32(flows.buffer),
    invalidInput: await readUint32(invalidInput.buffer)
  }));
}

function expectRadiationRow(
  flows: readonly number[],
  fixture: RadiationReferenceInputs,
  origin: number,
  normalization: RadiationNormalization,
  metric: 'planar' | 'great-circle' = 'planar'
): void {
  const expected = computeRadiationRowReference(fixture, origin, normalization, metric);
  expected.forEach((value, destination) => {
    const actual = flows[origin * expected.length + destination];
    if (Number.isNaN(value)) expect(actual).toBeNaN();
    else if (value === 0) expect(actual).toBe(0);
    else {
      // Distances on these fixtures have exact ties or clearly separated order. The
      // tolerance covers float32 tree and quotient rounding, including tiny normal flows.
      expect(Number.isFinite(actual)).toBe(true);
      expect(Math.abs(actual - Math.fround(value))).toBeLessThanOrEqual(
        5e-6 * Math.abs(value) + Number.MIN_VALUE
      );
    }
  });
}

describe('GPUScalableRadiationFlowModel', () => {
  it.each([
    'none',
    'finite-size'
  ] as const)('matches direct enumeration with ties and coincidence under %s normalization', async normalization => {
    const result = await runRadiation(RADIATION_TIED_ZONES, normalization);
    expect(result.invalidInput).toEqual([0, 0, 0, 0, 0]);
    for (let origin = 0; origin < RADIATION_TIED_ZONES.populations.length; origin++) {
      expectRadiationRow(result.flows, RADIATION_TIED_ZONES, origin, normalization);
    }
  });

  it('matches great-circle ordering across the antimeridian', async () => {
    const fixture = {
      positions: Float32Array.of(179, 10, -179, 10, 166, 24, -140, -16),
      populations: Float32Array.of(3, 17, 5, 1),
      outflows: Float32Array.of(40, 15, 23, 12)
    };
    const result = await runRadiation(fixture, 'none', {
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle'
    });
    expect(result.invalidInput).toEqual([0, 0, 0, 0]);
    for (let origin = 0; origin < fixture.populations.length; origin++) {
      expectRadiationRow(result.flows, fixture, origin, 'none', 'great-circle');
    }
  });

  it.each(
    RADIATION_GEOGRAPHIC_COINCIDENCE
  )('uses one distance-zero shell at $name', async fixture => {
    const result = await runRadiation(fixture, 'none', {
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle'
    });
    expect(result.invalidInput).toEqual([0, 0, 0]);
    for (let origin = 0; origin < fixture.populations.length; origin++) {
      expectRadiationRow(result.flows, fixture, origin, 'none', 'great-circle');
    }
  });

  it('orders finite planar distances whose squares exceed the float32 range', async () => {
    const fixture = {
      positions: Float32Array.of(0, 0, 2 ** 65, 0, 2 ** 66, 0),
      populations: Float32Array.of(1, 1, 1),
      outflows: Float32Array.of(6, 0, 0)
    };
    const result = await runRadiation(fixture, 'none');
    expect(result.invalidInput).toEqual([0, 0, 0]);
    // The nearer zone has s=0, so 6/(1*2)=3. The farther has s=1, so 6/(2*3)=1.
    expect(result.flows[0]).toBe(0);
    expect(result.flows[1]).toBeCloseTo(3, 5);
    expect(result.flows[2]).toBeCloseTo(1, 5);
  });

  it('keeps finite flows when population prefixes exceed float32 range', async () => {
    const maximumFloat = Math.fround(3.4028234663852886e38);
    const fixture = {
      positions: Float32Array.of(0, 0, 1, 0, 3, 0, 9, 0),
      populations: Float32Array.of(maximumFloat, maximumFloat, maximumFloat, 0),
      outflows: Float32Array.of(maximumFloat, 100, 50, 10)
    };
    const result = await runRadiation(fixture, 'finite-size');
    expect(result.invalidInput).toEqual([0, 0, 0, 0]);
    for (let origin = 0; origin < fixture.populations.length; origin++) {
      expectRadiationRow(result.flows, fixture, origin, 'finite-size');
    }
  });

  it('keeps a tiny outside population and a subnormal expected flow', async () => {
    const minimumPositiveFloat = 2 ** -149;
    const fixture = {
      positions: Float32Array.of(0, 0, 1, 0),
      populations: Float32Array.of(1e30, minimumPositiveFloat),
      outflows: Float32Array.of(100, minimumPositiveFloat)
    };
    const result = await runRadiation(fixture, 'finite-size');
    expect(result.invalidInput).toEqual([0, 0]);
    // A single populated destination receives every trip under the finite-size correction.
    expect(result.flows[0]).toBe(0);
    expect(result.flows[1]).toBeCloseTo(100, 4);
    expect(result.flows[2]).toBe(minimumPositiveFloat);
    expect(result.flows[3]).toBe(0);
  });

  it('packs an ordinary flow of one and a half subnormal units', async () => {
    const minimumPositiveFloat = 2 ** -149;
    const fixture = {
      positions: Float32Array.of(0, 0, 1, 0),
      populations: Float32Array.of(1, 1),
      outflows: Float32Array.of(3 * minimumPositiveFloat, 0)
    };
    const result = await runRadiation(fixture, 'none');
    expect(result.invalidInput).toEqual([0, 0]);
    // Exactly half of 3u rounds to 2u by ties-to-even and differs from the input outflow.
    expect(result.flows).toEqual([0, 2 * minimumPositiveFloat, 0, 0]);
  });

  it('allows a one-word difference at the documented underflow boundary', async () => {
    const minimumPositiveFloat = 2 ** -149;
    const fixture = {
      positions: Float32Array.of(0, 0, 1, 0),
      populations: Float32Array.of(1 - 2 ** -24, 1),
      outflows: Float32Array.of(minimumPositiveFloat, 0)
    };
    const expected = minimumPositiveFloat / (2 - 2 ** -24);
    expect(Math.fround(expected)).toBe(minimumPositiveFloat);
    const result = await runRadiation(fixture, 'none');
    expect(result.invalidInput).toEqual([0, 0]);
    // The f32 denominator can round to 2 before packing, turning an above-half flow into a tie.
    expect([0, minimumPositiveFloat]).toContain(result.flows[1]);
  });

  it('scatters ties to caller order across sort runs and origin tiles at 1025 zones', async () => {
    const zoneCount = 1025;
    const fixture = {
      positions: Float32Array.from({length: zoneCount * 2}, (_, word) =>
        word % 2 === 0 ? ((Math.floor(word / 2) * 73) % zoneCount) - 512 : 0
      ),
      populations: Float32Array.from({length: zoneCount}, (_, zone) => 1 + ((zone * 17) % 11)),
      outflows: Float32Array.from({length: zoneCount}, (_, zone) => 5 + (zone % 13))
    };
    const result = await runRadiation(fixture, 'finite-size');
    expect(result.invalidInput.every(value => value === 0)).toBe(true);
    expect(
      result.flows.every((value, index) =>
        index % (zoneCount + 1) === 0 ? value === 0 : Number.isFinite(value) && value > 0
      )
    ).toBe(true);
    for (const origin of [0, 126, 127, 1015, 1016, 1024]) {
      expectRadiationRow(result.flows, fixture, origin, 'finite-size');
    }
    // Origin 0 sits at the left endpoint. Its distances are distinct, so its row telescopes.
    const firstRowSum = result.flows.slice(0, zoneCount).reduce((sum, value) => sum + value, 0);
    expect(firstRowSum).toBeCloseTo(fixture.outflows[0], 4);
  }, 30000);

  it('publishes global and origin-local invalid evidence and clears it on replay', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = {
      positions: Float32Array.of(0, 0, 1, 0, 3, 0),
      populations: Float32Array.of(2, 3, 4),
      outflows: Float32Array.of(11, 7, 9)
    };
    const harness = new GraphHarness(device, 'mob10-scalable-radiation-replay');
    const positionStorage = harness.input(
      'positions',
      Float32Array.of(NaN, NaN, ...fixture.positions),
      'float32x2',
      4
    );
    const positions = harness.graph.createDataView(positionStorage.buffer, {
      format: 'float32x2',
      length: 3,
      byteOffset: 8
    });
    const populations = harness.input('populations', fixture.populations, 'float32', 3);
    const outflows = harness.input('outflows', fixture.outflows, 'float32', 3);
    const positionBuffer = positions.buffer.defaultBuffer;
    const populationBuffer = populations.buffer.defaultBuffer;
    const outflowBuffer = outflows.buffer.defaultBuffer;
    if (!positionBuffer || !populationBuffer || !outflowBuffer) {
      throw new Error('replay requires imported buffers');
    }
    const flows = harness.output('flows-and-status', 'float32', 15);
    flows.buffer.write(new Float32Array(15).fill(91));
    const flowView = harness.graph.createDataView(flows.view.buffer, {
      format: 'float32',
      length: 9,
      byteOffset: 4
    });
    const invalidInput = harness.graph.createDataView(flows.view.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: 44
    });
    harness.graph.add(
      new GPUScalableRadiationFlowModel({
        positions,
        populations,
        outflows,
        output: {flows: flowView, status: {invalidInput}}
      })
    );
    await harness.run(async compiled => {
      const compare = async (input: RadiationReferenceInputs, expectedStatus: number[]) => {
        const words = await readUint32(flows.buffer);
        expect(words.slice(11, 14)).toEqual(expectedStatus);
        const storage = await readFloat32(flows.buffer);
        expect(storage[0]).toBe(91);
        expect(storage[10]).toBe(91);
        expect(storage[14]).toBe(91);
        const actual = storage.slice(1, 10);
        for (let origin = 0; origin < 3; origin++) {
          expectRadiationRow(actual, input, origin, 'none');
        }
      };
      await compare(fixture, [0, 0, 0]);

      const invalidPositions = Float32Array.of(0, 0, NaN, 0, 3, 0);
      getCoreDefaultBuffer(positionBuffer).write(invalidPositions, 8);
      submitGraph(device, compiled, undefined);
      await compare({...fixture, positions: invalidPositions}, [1, 1, 1]);

      const invalidPopulations = Float32Array.of(2, -1, 4);
      getCoreDefaultBuffer(positionBuffer).write(fixture.positions, 8);
      getCoreDefaultBuffer(populationBuffer).write(invalidPopulations);
      submitGraph(device, compiled, undefined);
      await compare({...fixture, populations: invalidPopulations}, [1, 1, 1]);

      const invalidOutflows = Float32Array.of(11, Infinity, 9);
      getCoreDefaultBuffer(populationBuffer).write(fixture.populations);
      getCoreDefaultBuffer(outflowBuffer).write(invalidOutflows);
      submitGraph(device, compiled, undefined);
      await compare({...fixture, outflows: invalidOutflows}, [0, 1, 0]);

      getCoreDefaultBuffer(outflowBuffer).write(fixture.outflows);
      submitGraph(device, compiled, undefined);
      await compare(fixture, [0, 0, 0]);
    });
  });
});

async function runFlowSmoothing({
  coordinates,
  weights,
  flows,
  neighborhoodSize,
  bandwidthRatio
}: typeof FLOW_MEAN_OVERSHOOT) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = new GraphHarness(device, 'mob10-flow-smoothing-definition');
  const smoothed = harness.output('smoothed', 'float32', 9);
  const radii = harness.output('radii', 'float32', 3);
  harness.graph.add(
    new GPUKernelFlowSmoothing({
      positions: harness.input(
        'positions',
        Float32Array.from(coordinates.flatMap(coordinate => [coordinate, 0])),
        'float32x2',
        3
      ),
      locationWeights: harness.input('weights', Float32Array.from(weights), 'float32', 3),
      flows: {
        kind: 'matrix',
        matrix: harness.input('flows', Float32Array.from(flows), 'float32', 9)
      },
      parameters: harness.input(
        'parameters',
        getGPUKernelFlowSmoothingParameterValues({neighborhoodSize, bandwidthRatio}),
        'float32',
        4
      ),
      output: {smoothed: smoothed.view, radii: radii.view}
    })
  );
  return harness.run(async () => ({
    radii: await readFloat32(radii.buffer),
    smoothed: await readFloat32(smoothed.buffer)
  }));
}

it('smooths directed OD cells by a normalized product kernel over full boundary zones', async () => {
  const {coordinates, weights, flows, neighborhoodSize, bandwidthRatio} = FLOW_MEAN_OVERSHOOT;
  const expected = computeProductKernelFlowMeanReference(
    coordinates,
    weights,
    flows,
    neighborhoodSize,
    bandwidthRatio
  );
  const actual = await runFlowSmoothing(FLOW_MEAN_OVERSHOOT);
  expect(actual.radii).toEqual(expected.radii);
  expected.smoothed.forEach((value, index) => {
    expect(Number.isFinite(actual.smoothed[index])).toBe(true);
    expect(Math.abs(actual.smoothed[index] - value)).toBeLessThanOrEqual(2e-5 * Math.max(1, value));
  });
});

it('applies the Gaussian membership margin without enlarging the published radius', async () => {
  const actual = await runFlowSmoothing(FLOW_MEAN_MEMBERSHIP_MARGIN);
  const nearWeight = Math.exp(-0.5);
  const marginWeight = Math.exp(-0.5 * (1 + 2 ** -22) ** 2);
  expect(actual.radii).toEqual([1, 2 ** -22, 2 ** -22]);
  expect(actual.smoothed[0]).toBeCloseTo((marginWeight / (1 + nearWeight + marginWeight)) ** 2, 5);
});
