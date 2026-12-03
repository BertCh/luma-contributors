// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH,
  GPUTerrainTraversabilityCost,
  getGPUTerrainTraversabilityCostParameterValues,
  type GPUTerrainTraversabilityCostProps,
  type GPUTerrainTraversabilityCostSettings
} from '../../../src/gpu-terrain/traversability-cost/index';
import {
  GPUCostDistance,
  getGPUCostDistanceParameterValues
} from '../../../src/raster-analysis/cost-distance/gpu-cost-distance';
import {
  GPURasterWalkingCost,
  getGPURasterWalkingCostParameterValues
} from '../../../src/raster-analysis/gpu-raster-walking-cost';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeTraversabilityReference,
  PLANE,
  PLANE_GRID,
  STEP,
  STEP_GRID,
  TOBLER_PROFILE,
  WHEELCHAIR_PROFILE
} from './traversability-cost-reference';

type ReferenceInputs = Parameters<typeof computeTraversabilityReference>[0];

function createFixture(
  device: Device,
  inputs: ReferenceInputs,
  settings: GPUTerrainTraversabilityCostSettings,
  window?: GPUTerrainTraversabilityCostProps['window'],
  elevationStorage: 'buffer' | 'texture' = 'buffer'
) {
  const graph = new GPUCommandGraph(device);
  const {grid, elevation, elevationValidity, surface} = inputs;
  const count = elevation.length;
  const elevationFormat =
    elevation instanceof Uint32Array
      ? 'uint32'
      : elevation instanceof Int32Array
        ? 'sint32'
        : 'float32';
  const textureFormat =
    elevationFormat === 'uint32'
      ? 'r32uint'
      : elevationFormat === 'sint32'
        ? 'r32sint'
        : 'r32float';
  const elevationBuffer =
    elevationStorage === 'buffer' ? createInputBuffer(device, elevation) : undefined;
  const textureDescriptor = {
    id: 'elevation-texture',
    format: textureFormat,
    width: grid.width,
    height: grid.height,
    usage: Texture.SAMPLE | Texture.COPY_DST
  } as const;
  const elevationTexture =
    elevationStorage === 'texture' ? device.createTexture(textureDescriptor) : undefined;
  elevationTexture?.writeData(elevation);
  const validityBuffer = elevationValidity && createInputBuffer(device, elevationValidity);
  const elevationBand = {
    id: 'elevation',
    format: elevationFormat,
    storage: elevationTexture
      ? {
          kind: 'texture',
          view: graph.createTextureView(graph.importTexture(textureDescriptor, elevationTexture))
        }
      : {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'elevation', elevationBuffer!, elevationFormat, count)
        },
    validity: validityBuffer
      ? importGraphBuffer(graph, 'elevation-validity', validityBuffer, 'uint32', count)
      : undefined,
    scale: inputs.elevationScale,
    offset: inputs.elevationOffset,
    noDataValue: inputs.elevationNoDataValue
  } as GPURasterBand;
  const surfaceBuffer = surface && createInputBuffer(device, surface.classes);
  const surfaceValidityBuffer = surface?.validity && createInputBuffer(device, surface.validity);
  const isotropicCost = createOutputBuffer(device, count);
  const validity = createOutputBuffer(device, count);
  const directionalCosts = createOutputBuffer(device, count * 8);
  const impassableMask = createOutputBuffer(device, count);
  const invalidCount = createOutputBuffer(device, 1);
  const approximation = createOutputBuffer(device, 1);
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH,
    values: getGPUTerrainTraversabilityCostParameterValues(settings, grid)
  });
  const output = {
    isotropicCost: importGraphBuffer(graph, 'isotropic', isotropicCost, 'float32', count),
    validity: importGraphBuffer(graph, 'validity', validity, 'uint32', count),
    directionalCosts: importGraphBuffer(
      graph,
      'directional',
      directionalCosts,
      'float32',
      count * 8
    ),
    impassableMask: importGraphBuffer(graph, 'impassable', impassableMask, 'uint32', count),
    status: {
      invalidCount: importGraphBuffer(graph, 'invalid', invalidCount, 'uint32', 1),
      approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32', 1)
    }
  };
  graph.add(
    new GPUTerrainTraversabilityCost({
      grid,
      elevation: elevationBand,
      surfaceClasses: surfaceBuffer
        ? {
            id: 'surface-classes',
            format: 'uint32',
            storage: {
              kind: 'buffer',
              values: importGraphBuffer(graph, 'surface-classes', surfaceBuffer, 'uint32', count)
            },
            validity: surfaceValidityBuffer
              ? importGraphBuffer(graph, 'surface-validity', surfaceValidityBuffer, 'uint32', count)
              : undefined,
            noDataValue: surface?.noDataValue
          }
        : undefined,
      parameters: parameters.importToGraph(graph),
      cellSizeMode: inputs.cellSizeMode,
      window,
      output
    })
  );
  return {
    graph,
    output,
    parameters,
    elevationBand,
    async read() {
      return {
        isotropicCost: await readFloat32(isotropicCost),
        validity: await readUint32(validity),
        directionalCosts: await readFloat32(directionalCosts),
        impassableMask: await readUint32(impassableMask),
        invalidCount: await readUint32(invalidCount),
        approximation: await readUint32(approximation)
      };
    },
    destroy() {
      parameters.destroy();
      elevationTexture?.destroy();
      for (const buffer of [
        elevationBuffer,
        validityBuffer,
        surfaceBuffer,
        surfaceValidityBuffer,
        isotropicCost,
        validity,
        directionalCosts,
        impassableMask,
        invalidCount,
        approximation
      ]) {
        buffer?.destroy();
      }
    }
  };
}

function expectCosts(actual: number[], expected: number[], label: string): void {
  expect(actual.length).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    const message = `${label} at index ${index}`;
    if (Number.isNaN(value)) {
      expect(actual[index], message).toBeNaN();
    } else if (value === Infinity) {
      expect(actual[index], message).toBe(Infinity);
    } else {
      expect(Number.isFinite(actual[index]), message).toBe(true);
      // Float32 terrain arithmetic and the exponential fit within this mixed tolerance.
      expect(Math.abs(actual[index] - value), message).toBeLessThanOrEqual(
        2e-5 + 2e-5 * Math.abs(value)
      );
    }
  }
}

function expectReference(
  actual: Awaited<ReturnType<ReturnType<typeof createFixture>['read']>>,
  inputs: ReferenceInputs
): void {
  const expected = computeTraversabilityReference(inputs);
  expectCosts(actual.isotropicCost, expected.isotropicCost, 'isotropic cost');
  expectCosts(actual.directionalCosts, expected.directionalCosts, 'directional cost');
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.impassableMask).toEqual(expected.impassableMask);
  expect(actual.invalidCount).toEqual([0]);
  expect(actual.approximation).toEqual([1]);
}

it('matches the planar Tobler solution in all eight directions and three ground-size modes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases: ReferenceInputs[] = [
    {grid: PLANE_GRID, elevation: PLANE, profile: TOBLER_PROFILE},
    {
      grid: {...PLANE_GRID, affine: [0.001, 0, 0, 0, 0.002, 60], pixelInterpretation: 'point'},
      elevation: PLANE,
      profile: TOBLER_PROFILE,
      cellSizeMode: 'geographic'
    },
    {
      grid: {...PLANE_GRID, affine: [100, 0, 0, 0, -200, 8000000]},
      elevation: PLANE,
      profile: TOBLER_PROFILE,
      cellSizeMode: 'web-mercator'
    }
  ];
  for (const [caseIndex, inputs] of cases.entries()) {
    const fixture = createFixture(device, inputs, {profile: 'pedestrian'});
    const compiled = fixture.graph.compile();
    try {
      submitGraph(device, compiled);
      const actual = await fixture.read();
      expectReference(actual, inputs);
      if (caseIndex === 0) {
        const count = PLANE.length;
        const center = 6;
        expect(actual.directionalCosts[center]).toBeGreaterThan(
          actual.directionalCosts[4 * count + center + 1]
        );
        expect(actual.directionalCosts[count + center]).toBeCloseTo(
          Math.sqrt(500) * 0.6 * Math.exp(0.175),
          5
        );
      }
    } finally {
      compiled.destroy();
      fixture.destroy();
    }
  }
});

it('replays wheelchair step limits, slope limits and invalid headers on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {grid: STEP_GRID, elevation: STEP, profile: WHEELCHAIR_PROFILE};
  const fixture = createFixture(device, inputs, {profile: 'wheelchair'});
  const compiled = fixture.graph.compile();
  try {
    submitGraph(device, compiled);
    expectReference(await fixture.read(), inputs);

    const slopeOnly = {...WHEELCHAIR_PROFILE, maximumStepHeight: undefined};
    fixture.parameters.write(
      getGPUTerrainTraversabilityCostParameterValues({profile: slopeOnly}, STEP_GRID)
    );
    submitGraph(device, compiled);
    const cleared = await fixture.read();
    expectReference(cleared, {...inputs, profile: slopeOnly});
    expect(cleared.validity).toEqual(new Array(STEP.length).fill(1));

    const slopeLimited = {...slopeOnly, maximumSlope: 0.015625};
    fixture.parameters.write(
      getGPUTerrainTraversabilityCostParameterValues({profile: slopeLimited}, STEP_GRID)
    );
    submitGraph(device, compiled);
    expectReference(await fixture.read(), {...inputs, profile: slopeLimited});

    fixture.parameters.write(new Float32Array(GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH));
    submitGraph(device, compiled);
    const invalid = await fixture.read();
    expect(invalid.invalidCount).toEqual([1]);
    expect(invalid.approximation).toEqual([0]);
    expect(invalid.validity).toEqual(new Array(STEP.length).fill(0));
    expect(invalid.impassableMask).toEqual(new Array(STEP.length).fill(1));
    expect(invalid.isotropicCost).toEqual(new Array(STEP.length).fill(NaN));
    expect(invalid.directionalCosts).toEqual(new Array(STEP.length * 8).fill(Infinity));

    fixture.parameters.write(
      getGPUTerrainTraversabilityCostParameterValues({profile: 'wheelchair'}, STEP_GRID)
    );
    submitGraph(device, compiled);
    expectReference(await fixture.read(), inputs);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('uses one Web Mercator longitude scale and replays coincident float32 row edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const profile = {speedKilometresPerHour: 3.6};
  const inputs: ReferenceInputs = {
    grid: {
      width: 2,
      height: 2,
      affine: [100, 0, 0, 0, -200, 8000000],
      pixelInterpretation: 'point'
    },
    elevation: Float32Array.of(0, 0, 0, 0),
    cellSizeMode: 'web-mercator',
    profile
  };
  const fixture = createFixture(device, inputs, {profile});
  const compiled = fixture.graph.compile();
  try {
    submitGraph(device, compiled);
    const coarse = await fixture.read();
    expectReference(coarse, inputs);
    expect(coarse.directionalCosts[0]).toBeCloseTo(52.889859131092074, 4);

    const fineGrid: ReferenceInputs['grid'] = {
      ...inputs.grid,
      affine: [0.01, 0, 0, 0, -0.01, 8000000],
      pixelInterpretation: 'area'
    };
    const fineParameters = getGPUTerrainTraversabilityCostParameterValues({profile}, fineGrid);
    expect(fineParameters[2]).toBe(fineParameters[3]);
    fixture.parameters.write(fineParameters);
    submitGraph(device, compiled);
    const fine = await fixture.read();
    expectReference(fine, {...inputs, grid: fineGrid});
    expect(fine.validity).toEqual([1, 1, 1, 1]);
    expect(fine.directionalCosts[0]).toBeCloseTo(0.0052889859131092074, 8);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('preserves calibrated signed and unsigned integer rises in buffers and textures', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: ReferenceInputs['grid'] = {
    ...STEP_GRID,
    width: 2,
    height: 1,
    affine: [100, 0, 0, 0, -1, 0]
  };
  for (const elevationStorage of ['buffer', 'texture'] as const) {
    for (const elevation of [
      Uint32Array.of(16777216, 16777217),
      Int32Array.of(-16777217, -16777216)
    ]) {
      const inputs = {grid, elevation, elevationOffset: -elevation[0], profile: WHEELCHAIR_PROFILE};
      const fixture = createFixture(
        device,
        inputs,
        {profile: 'wheelchair'},
        undefined,
        elevationStorage
      );
      const compiled = fixture.graph.compile();
      try {
        submitGraph(device, compiled);
        const blocked = await fixture.read();
        expectReference(blocked, inputs);
        expect(blocked.impassableMask).toEqual([1, 1]);

        fixture.parameters.write(
          getGPUTerrainTraversabilityCostParameterValues({profile: 'pedestrian'}, grid)
        );
        submitGraph(device, compiled);
        const pedestrian = await fixture.read();
        expectReference(pedestrian, {...inputs, profile: TOBLER_PROFILE});
        expect(pedestrian.directionalCosts[0]).toBeCloseTo(60 * Math.exp(3.5 * 0.06), 4);
        expect(pedestrian.directionalCosts[9]).toBeCloseTo(60 * Math.exp(3.5 * 0.04), 4);
      } finally {
        compiled.destroy();
        fixture.destroy();
      }
    }
  }
});

it.each([
  'buffer',
  'texture'
] as const)('keeps wheelchair step barriers and raw DEM validity with an offset in %s storage', async elevationStorage => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: ReferenceInputs['grid'] = {
    ...STEP_GRID,
    width: 5,
    height: 1,
    affine: [1, 0, 0, 0, -1, 0]
  };
  const inputs = {
    grid,
    elevation: Float32Array.of(0, 0.02001, -9999, 50, 0.125),
    elevationValidity: Uint32Array.of(2, 2, 2, 0, 2),
    elevationOffset: 8192,
    elevationNoDataValue: -9999,
    profile: WHEELCHAIR_PROFILE
  };
  const fixture = createFixture(
    device,
    inputs,
    {profile: 'wheelchair'},
    undefined,
    elevationStorage
  );
  const compiled = fixture.graph.compile();
  try {
    submitGraph(device, compiled);
    const wheelchair = await fixture.read();
    expectReference(wheelchair, inputs);
    expect(wheelchair.impassableMask).toEqual([1, 1, 1, 1, 0]);
    expect(wheelchair.directionalCosts[0]).toBe(Infinity);

    fixture.parameters.write(
      getGPUTerrainTraversabilityCostParameterValues({profile: 'pedestrian'}, grid)
    );
    submitGraph(device, compiled);
    const pedestrian = await fixture.read();
    expectReference(pedestrian, {...inputs, profile: TOBLER_PROFILE});
    expect(pedestrian.validity).toEqual([1, 1, 0, 0, 1]);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('reports an extreme roughness sum outside float32 range as unusable', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: ReferenceInputs['grid'] = {
    ...STEP_GRID,
    width: 3,
    height: 1,
    affine: [1, 0, 0, 0, -1, 0]
  };
  const profile = {speedKilometresPerHour: 3.6, roughnessWeight: 2 ** -70};
  const inputs = {grid, elevation: Float32Array.of(2 ** 70, 0, 2 ** 70), profile};
  expect(computeTraversabilityReference(inputs).isotropicCost[1]).toBeCloseTo(
    1 + Math.sqrt(2 / 3),
    12
  );
  const fixture = createFixture(device, inputs, {profile});
  const compiled = fixture.graph.compile();
  try {
    submitGraph(device, compiled);
    const result = await fixture.read();
    expect(result.isotropicCost[1]).toBeNaN();
    expect(result.validity[1]).toBe(0);
    expect(result.impassableMask[1]).toBe(1);
    expect(result.directionalCosts[1]).toBe(Infinity);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('retains level edges through scalar overflow and finite costs through intermediate exponential overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: ReferenceInputs['grid'] = {
    ...STEP_GRID,
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, -1, 0]
  };
  const flatProfile = {speedKilometresPerHour: 36, gradeSensitivity: 90, preferredGrade: 1};
  const cases = [
    {grid, elevation: Float32Array.of(0, 30, 0, 30), profile: TOBLER_PROFILE},
    {grid, elevation: Float32Array.of(0, 0, 0, 0), profile: flatProfile},
    {
      grid: {...grid, height: 1, affine: [0.01, 0, 0, 0, -2, 0] as const},
      elevation: Float32Array.of(0, 0.26),
      profile: TOBLER_PROFILE
    }
  ];
  for (const [caseIndex, inputs] of cases.entries()) {
    const fixture = createFixture(device, inputs, {profile: inputs.profile});
    const compiled = fixture.graph.compile();
    try {
      submitGraph(device, compiled);
      const actual = await fixture.read();
      expectReference(actual, inputs);
      if (caseIndex === 0) {
        expect(actual.validity).toEqual([0, 0, 0, 0]);
        expect(actual.impassableMask).toEqual([0, 0, 0, 0]);
        expect(actual.directionalCosts[8]).toBeCloseTo(0.6 * Math.exp(0.175), 6);
        expect(actual.directionalCosts[0]).toBe(Infinity);
      } else if (caseIndex === 1) {
        const expected = 0.1 * Math.exp(90);
        expectCosts(
          [actual.isotropicCost[0], actual.directionalCosts[0]],
          [expected, expected],
          'large representable costs'
        );
      }
    } finally {
      compiled.destroy();
      fixture.destroy();
    }
  }
});

it('applies class multipliers, hard barriers, DEM calibration and detrended 5x5 roughness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const elevation = PLANE.slice();
  elevation[8] += 4;
  elevation[12] = -9999;
  elevation[17] = NaN;
  const elevationValidity = new Uint32Array(PLANE.length).fill(2);
  elevationValidity[4] = 0;
  const classes = new Uint32Array(PLANE.length);
  classes.set([0, 1, 2, 3, 0, 1, 9, 1, 0, 0xffffffff]);
  const surfaceValidity = new Uint32Array(PLANE.length).fill(1);
  surfaceValidity[13] = 0;
  const inputs = {
    grid: PLANE_GRID,
    elevation,
    elevationValidity,
    elevationScale: 0.5,
    elevationOffset: 3,
    elevationNoDataValue: -9999,
    radius: 2,
    profile: {...TOBLER_PROFILE, roughnessWeight: 0.25},
    surface: {classes, validity: surfaceValidity, noDataValue: 3, multipliers: [1, 2, null, 5]}
  };
  const fixture = createFixture(
    device,
    inputs,
    {profile: inputs.profile, classMultipliers: inputs.surface.multipliers},
    '5x5'
  );
  const compiled = fixture.graph.compile();
  try {
    submitGraph(device, compiled);
    expectReference(await fixture.read(), inputs);

    const updatedMultipliers = [3];
    fixture.parameters.write(
      getGPUTerrainTraversabilityCostParameterValues(
        {
          profile: inputs.profile,
          classMultipliers: updatedMultipliers
        },
        inputs.grid
      )
    );
    submitGraph(device, compiled);
    expectReference(await fixture.read(), {
      ...inputs,
      surface: {...inputs.surface, multipliers: updatedMultipliers}
    });
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('composes scalar friction with GPUCostDistance and pins its edge-limit approximation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {
      grid: {...STEP_GRID, width: 3, height: 1},
      elevation: Float32Array.of(0, 0, 0),
      profile: {speedKilometresPerHour: 3.6},
      surface: {classes: Uint32Array.of(0, 1, 2), multipliers: [1, 3, null]},
      source: 0,
      costs: [0, 4, Infinity]
    },
    {
      grid: {...STEP_GRID, width: 4, height: 1, affine: [1, 0, 0, 0, -1, 0] as const},
      elevation: Float32Array.of(0, 1, 0, 1),
      profile: {speedKilometresPerHour: 12, maximumSlope: 0.3},
      source: 1,
      costs: [Infinity, 0, 0.3, Infinity]
    }
  ];
  for (const inputs of cases) {
    const {grid, profile} = inputs;
    const count = grid.width;
    const fixture = createFixture(device, inputs, {
      profile,
      classMultipliers: inputs.surface?.multipliers
    });
    const {graph, output} = fixture;
    const values = getGPUCostDistanceParameterValues({}, grid);
    const settings = new GPUParameterBuffer(device, {
      id: 'distance-settings',
      format: 'float32',
      length: values.length,
      values
    });
    const sources = createInputBuffer(device, Uint32Array.of(inputs.source));
    const costs = createOutputBuffer(device, count);
    graph.add(
      new GPUCostDistance({
        id: 'distance',
        grid,
        friction: {
          id: 'traversability',
          format: 'float32',
          storage: {kind: 'buffer', values: output.isotropicCost},
          validity: output.validity
        },
        sources: importGraphBuffer(graph, 'distance-sources', sources, 'uint32', 1),
        parameters: settings.importToGraph(graph),
        maximumIterations: 8,
        output: {costs: importGraphBuffer(graph, 'distance-costs', costs, 'float32', count)}
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expectCosts(await readFloat32(costs), inputs.costs, 'least-cost distance');
      const actual = await fixture.read();
      expectReference(actual, inputs);
      if (inputs.source === 1) {
        expect(actual.validity).toEqual([0, 1, 1, 0]);
        expect(actual.directionalCosts[1]).toBe(Infinity);
        expect(actual.directionalCosts[4 * count + 2]).toBe(Infinity);
      }
    } finally {
      compiled.destroy();
      fixture.destroy();
      settings.destroy();
      sources.destroy();
      costs.destroy();
    }
  }
});

async function expectWalkingParity(groundDistance: number, rise: number): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: ReferenceInputs['grid'] = {
    ...STEP_GRID,
    width: 2,
    height: 1,
    affine: [groundDistance, 0, 0, 0, -2, 0]
  };
  const fixture = createFixture(
    device,
    {grid, elevation: Float32Array.of(0, rise), profile: TOBLER_PROFILE},
    {profile: 'pedestrian'}
  );
  const {graph, elevationBand} = fixture;
  const friction = createInputBuffer(device, Float32Array.of(0, 0));
  const sources = createInputBuffer(device, Uint32Array.of(1, 0));
  const costs = createOutputBuffer(device, 2);
  const validity = createOutputBuffer(device, 2);
  const converged = createOutputBuffer(device, 1);
  const values = getGPURasterWalkingCostParameterValues({}, grid);
  const settings = new GPUParameterBuffer(device, {
    id: 'walking-settings',
    format: 'float32',
    length: values.length,
    values
  });
  graph.add(
    new GPURasterWalkingCost({
      grid,
      elevation: elevationBand,
      friction: {
        id: 'zero-friction',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'zero-friction', friction, 'float32', 2)
        }
      },
      sources: importGraphBuffer(graph, 'walking-sources', sources, 'uint32', 2),
      parameters: settings.importToGraph(graph),
      maximumIterations: 2,
      output: {
        costs: importGraphBuffer(graph, 'walking-costs', costs, 'float32', 2),
        validity: importGraphBuffer(graph, 'walking-validity', validity, 'uint32', 2),
        status: {converged: importGraphBuffer(graph, 'walking-converged', converged, 'uint32', 1)}
      }
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    const uphill = await readFloat32(costs);
    const directed = (await fixture.read()).directionalCosts;
    expect(await readUint32(converged)).toEqual([1]);
    const grade = rise / groundDistance;
    const uphillExpected = groundDistance * 0.6 * Math.exp(3.5 * Math.abs(grade + 0.05));
    expectCosts([uphill[1]], [uphillExpected], 'walking uphill');
    expectCosts([directed[0]], [uphill[1]], 'uphill agreement');

    sources.write(Uint32Array.of(0, 1));
    submitGraph(device, compiled);
    const downhill = await readFloat32(costs);
    expect(await readUint32(converged)).toEqual([1]);
    const downhillExpected = groundDistance * 0.6 * Math.exp(3.5 * Math.abs(-grade + 0.05));
    expectCosts([downhill[0]], [downhillExpected], 'walking downhill');
    expectCosts([directed[9]], [downhill[0]], 'downhill agreement');
  } finally {
    compiled.destroy();
    fixture.destroy();
    settings.destroy();
    for (const buffer of [friction, sources, costs, validity, converged]) buffer.destroy();
  }
}

it('agrees with GPURasterWalkingCost on both directions with zero additive friction', async () => {
  await expectWalkingParity(2, 0.25);
});

it('agrees with GPURasterWalkingCost when only the Tobler exponential overflows', async () => {
  await expectWalkingParity(0.01, 0.26);
});
