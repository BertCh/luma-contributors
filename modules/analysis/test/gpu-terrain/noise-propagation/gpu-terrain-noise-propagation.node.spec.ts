// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUTerrainNoisePropagation,
  GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT,
  GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT,
  GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
  getGPUTerrainNoisePropagationParameterValues,
  type GPUTerrainNoisePropagationProps
} from '../../../src/gpu-terrain/noise-propagation/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeTerrainNoise,
  makeSpectra,
  type TerrainNoiseOracleInput
} from './terrain-noise-oracle';

function createProps(
  context: ReturnType<typeof createKernelAuditContext>,
  grid = makeGPURasterMetadata({width: 4, height: 2, cellSize: [10, 20]}),
  sourceCount = 2
): GPUTerrainNoisePropagationProps {
  const cellCount = grid.width * grid.height;
  return {
    id: 'noise-fixture',
    grid,
    elevation: makeGPURasterBand(context.view('float32', cellCount), grid),
    parameters: context.view('float32', GPU_TERRAIN_NOISE_PARAMETER_LENGTH),
    sourcePositions: context.view('float32x3', sourceCount),
    sourceSoundPowerLevels: context.view('float32', 8 * sourceCount),
    maximumProfileSamples: 3,
    output: {
      soundPressureLevel: context.view('float32', cellCount),
      validity: context.view('uint32', cellCount),
      status: {complete: context.view('uint32', 1), approximation: context.view('uint32', 1)}
    }
  };
}

it('validates packed input and output layouts, source and profile work, and coordinate support', () => {
  const context = createKernelAuditContext('terrain-noise-validation');
  try {
    const props = createProps(context);
    const check = (changes: Partial<GPUTerrainNoisePropagationProps>, rule: RegExp) => {
      expect(() => new GPUTerrainNoisePropagation({...props, ...changes})).toThrow(rule);
    };
    expect(() => new GPUTerrainNoisePropagation(props)).not.toThrow();
    check({grid: undefined as never}, /^noise-fixture grid must supply raster metadata/);
    check({elevation: undefined as never}, /^noise-fixture elevation must supply a raster band/);
    check(
      {grid: {...props.grid, affine: undefined as never}},
      /^noise-fixture grid.affine must contain six finite values/
    );
    check(
      {elevation: {...props.elevation, storage: undefined as never}},
      /^noise-fixture elevation.storage must supply buffer or texture storage/
    );
    check({output: undefined as never}, /^noise-fixture output must supply soundPressureLevel/);
    check(
      {grid: {...props.grid, width: 0}},
      /^noise-fixture grid dimensions must be positive integers/
    );
    check(
      {grid: {...props.grid, affine: [10, 1, 0, 0, -20, 0]}},
      /^noise-fixture grid.affine must have orthogonal/
    );
    check(
      {grid: {...props.grid, pixelInterpretation: 'corner' as never}},
      /^noise-fixture grid.pixelInterpretation must be area or point/
    );
    check({cellSizeMode: 'screen' as never}, /^noise-fixture cellSizeMode .*uniform/);
    check(
      {cellSizeMode: 'geographic', grid: {...props.grid, affine: [1, 1, 0, 0, -1, 0]}},
      /^noise-fixture geographic cell sizes need an axis-aligned grid/
    );
    check(
      {
        cellSizeMode: 'geographic',
        grid: makeGPURasterMetadata({width: 4, height: 2, origin: [0, 91]})
      },
      /^noise-fixture grid north edge .*\[-90, 90\]/
    );
    check(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      /^noise-fixture does not support longitude-latitude/
    );
    check(
      {
        cellSizeMode: 'geographic',
        grid: makeGPURasterMetadata({width: 4, height: 2}),
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'NAD83'}
      },
      /^noise-fixture spatialContext.datum must be WGS84/
    );
    check(
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {id: 'feet', kind: 'crs', unit: {name: 'foot', metersPerUnit: 0.3048}}
        }
      },
      /^noise-fixture spatialContext.frame.unit.metersPerUnit must be 1/
    );
    check({maximumProfileSamples: -1}, /^noise-fixture maximumProfileSamples .*0.*256/);
    check({maximumProfileSamples: 257}, /^noise-fixture maximumProfileSamples .*0.*256/);
    check({maximumProfileSamples: 2.5}, /^noise-fixture maximumProfileSamples .*integer/);
    const wrongFormat = context.view('float32x4', 2) as unknown as GraphDataView<'float32x3'>;
    check({sourcePositions: wrongFormat}, /^noise-fixture sourcePositions .*packed.*float32x3/);
    check(
      {sourcePositions: context.view('float32x3', 0)},
      /^noise-fixture sourcePositions.length .*1.*256/
    );
    check(
      {sourcePositions: context.view('float32x3', GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT + 1)},
      /^noise-fixture sourcePositions.length .*1.*256/
    );
    check(
      {grid: {...props.grid, width: GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT}},
      /^noise-fixture grid receiver count × sourcePositions.length .*1048576/
    );
    check(
      {sourceSoundPowerLevels: context.view('float32', 15)},
      /^noise-fixture sourceSoundPowerLevels must have 16 rows/
    );
    check({parameters: context.view('float32', 14)}, /^noise-fixture parameters must have 15 rows/);
    check(
      {parameters: context.view('uint32', 15) as unknown as GraphDataView<'float32'>},
      /^noise-fixture parameters .*packed.*float32/
    );
    check(
      {output: {...props.output, soundPressureLevel: context.view('float32', 7)}},
      /^noise-fixture output.soundPressureLevel must have 8 rows/
    );
    check(
      {output: {...props.output, validity: context.view('uint32', 7)}},
      /^noise-fixture output.validity must have 8 rows/
    );
    check(
      {output: {...props.output, outOfRange: context.view('uint32', 7)}},
      /^noise-fixture output.outOfRange must have 8 rows/
    );
    check(
      {output: {...props.output, outOfRange: props.output.validity}},
      /^noise-fixture output\[.*logical byte ranges must not overlap/
    );
    check(
      {
        output: {
          ...props.output,
          status: {...props.output.status, converged: context.view('uint32', 1)} as never
        }
      },
      /^noise-fixture output.status must contain only/
    );
    check(
      {output: {...props.output, status: {...props.output.status, complete: undefined as never}}},
      /^noise-fixture output.status.complete must be a view/
    );
    check(
      {
        output: {
          ...props.output,
          status: {...props.output.status, approximation: context.view('uint32', 2)}
        }
      },
      /^noise-fixture output.status.approximation must have 1 rows/
    );
    check(
      {
        output: {
          ...props.output,
          status: {...props.output.status, approximation: props.output.status.complete}
        }
      },
      /^noise-fixture output\[.*logical byte ranges must not overlap/
    );
    check(
      {groundFactor: {...props.elevation, scale: 1e40}},
      /^noise-fixture groundFactor.scale .*finite number/
    );
    check(
      {groundFactor: {...props.elevation, validity: context.view('uint32', 7)}},
      /^noise-fixture groundFactor.*validity/
    );
    check(
      {
        output: {
          ...props.output,
          soundPressureLevel:
            props.elevation.storage.kind === 'buffer'
              ? (props.elevation.storage.values as GraphDataView<'float32'>)
              : props.output.soundPressureLevel
        }
      },
      /^noise-fixture .*logical byte ranges must not overlap/
    );
  } finally {
    context.device.destroy();
  }
});

it('rejects inherited unsupported status fields before reading their views', () => {
  const context = createKernelAuditContext('terrain-noise-inherited-status');
  try {
    const props = createProps(context);
    const {complete, approximation} = props.output.status;
    let unsupportedReads = 0;
    class Status {
      readonly complete = complete;
      readonly approximation = approximation;
      get unresolvedCount() {
        unsupportedReads++;
        return complete;
      }
    }
    expect(
      () =>
        new GPUTerrainNoisePropagation({...props, output: {...props.output, status: new Status()}})
    ).toThrow(/^noise-fixture output.status .*unresolvedCount is unsupported/);
    expect(unsupportedReads).toBe(0);
  } finally {
    context.device.destroy();
  }
});

it('validates barrier band shape, encoding and disjoint output storage at construction', () => {
  const context = createKernelAuditContext('terrain-noise-barrier-validation');
  try {
    const props = createProps(context);
    const band = makeGPURasterBand(context.view('float32', 8), props.grid);
    const check = (
      barrierHeight: GPUTerrainNoisePropagationProps['barrierHeight'],
      rule: RegExp
    ) => {
      expect(() => new GPUTerrainNoisePropagation({...props, barrierHeight})).toThrow(rule);
    };
    expect(() => new GPUTerrainNoisePropagation({...props, barrierHeight: band})).not.toThrow();
    check(null as never, /^noise-fixture barrierHeight must supply a raster band/);
    check(
      {...band, storage: undefined as never},
      /^noise-fixture barrierHeight\.storage must supply buffer or texture storage/
    );
    check(
      {...band, storage: {kind: 'buffer'} as never},
      /^noise-fixture barrierHeight\.storage\.values must supply a graph data view/
    );
    check(
      {...band, storage: {kind: 'texture'} as never},
      /^noise-fixture barrierHeight\.storage\.view must supply a graph texture view/
    );
    check({...band, id: ''}, /^noise-fixture barrierHeight band requires an identifier/);
    check(
      {...band, format: 'float32x2' as never},
      /^noise-fixture barrierHeight format must be float32, uint32 or sint32/
    );
    check(
      {...band, storage: {kind: 'buffer', values: context.view('float32', 7)}},
      /^noise-fixture barrierHeight values must cover the raster grid/
    );
    check({...band, validity: context.view('uint32', 7)}, /^noise-fixture barrierHeight.*validity/);
    check(
      {...band, scale: Infinity},
      /^noise-fixture barrierHeight scale and offset must be finite/
    );
    check({...band, offset: 1e40}, /^noise-fixture barrierHeight\.offset must be a finite number/);
    check(
      {...band, noDataValue: Infinity},
      /^noise-fixture barrierHeight .*nodata must be a float32 value or NaN/
    );
    check(
      {
        ...band,
        storage: {
          kind: 'texture',
          view: context.graph.createTextureView(context.texture('r32float', 3, 2))
        }
      },
      /^noise-fixture barrierHeight texture extent must match the raster grid/
    );
    check(
      {...band, storage: {kind: 'buffer', values: props.output.soundPressureLevel}},
      /^noise-fixture .*logical byte ranges must not overlap/
    );
  } finally {
    context.device.destroy();
  }
});

it('packs per-frame settings and rejects malformed acoustic coefficients', () => {
  const grid = makeGPURasterMetadata({width: 4, height: 2, cellSize: [10, 20], origin: [7, 100]});
  const atmosphericAbsorption = [0, 1, 2, 3, 4, 5, 6, 7];
  expect(getGPUTerrainNoisePropagationParameterValues({atmosphericAbsorption}, grid)).toEqual(
    Float32Array.of(1.5, 0, 10, 20, 100, 60, ...atmosphericAbsorption, 0)
  );
  const prefix = 'getGPUTerrainNoisePropagationParameterValues';
  for (const [changes, message] of [
    [{receiverHeight: -1}, 'receiverHeight must be a finite number in [0, Infinity]'],
    [{groundFactor: 1.25}, 'groundFactor must be a finite number in [0, 1]'],
    [{atmosphericAbsorption: [0]}, 'atmosphericAbsorption must contain exactly 8'],
    [
      {atmosphericAbsorption: [0, 1, 2, 3, 4, 5, 6, Infinity]},
      'atmosphericAbsorption[7] must be a finite number'
    ],
    [
      {atmosphericAbsorption: [0, 1, 2, -3, 4, 5, 6, 7]},
      'atmosphericAbsorption[3] must be a finite number'
    ]
  ] as const) {
    expect(() =>
      getGPUTerrainNoisePropagationParameterValues({atmosphericAbsorption, ...changes}, grid)
    ).toThrow(`${prefix} ${message}`);
  }
  expect(() =>
    getGPUTerrainNoisePropagationParameterValues(
      {atmosphericAbsorption},
      grid,
      new Float32Array(14)
    )
  ).toThrow(`${prefix} target must hold 15 values`);
});

it('uses one bounded profile per pair and both public segmented reductions, with captured shape', () => {
  const context = createKernelAuditContext('terrain-noise-kernel');
  try {
    const props = createProps(context);
    props.groundFactor = makeGPURasterBand(context.view('float32', 8), props.grid);
    const contributor = new GPUTerrainNoisePropagation(props);
    const originalResult = props.output.soundPressureLevel;
    const originalApproximation = props.output.status.approximation;
    props.maximumProfileSamples = 250;
    props.grid.width = 20;
    props.groundFactor = undefined;
    props.sourcePositions = context.view('float32x3', 3);
    props.output.soundPressureLevel = context.view('float32', 8);
    props.output.status.approximation = context.view('uint32', 1);

    const nodes = contributor.getCommandNodes(context.graph);
    const sources = getParsedKernelSources(nodes);
    const profiles = nodes.find(node => node.id === 'noise-fixture-profiles');
    const receivers = nodes.find(node => node.id === 'noise-fixture-receivers');
    const shader = sources.get('noise-fixture-profiles') ?? '';
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(shader).toContain('const MAXIMUM_PROFILE_SAMPLES: u32 = 3u;');
    expect(shader).toContain('const WIDTH: u32 = 4u;');
    expect(shader).toContain('const SOURCE_COUNT: u32 = 2u;');
    expect(shader).toContain('profileIndex <= MAXIMUM_PROFILE_SAMPLES');
    expect(shader).toContain('rayPosition(startPixel, delta, profileIndex, intervals)');
    expect(shader).not.toContain('profileRaster');
    expect(shader).not.toContain('selectionPass');
    expect(shader).toContain('sampleGroundFactor');
    expect(profiles?.workload?.maximumInvocationCount).toBe(16);
    expect(getStorageBindingCount(shader)).toBe(8);
    expect(profiles?.type === 'compute' && profiles.kernel?.bindings.length).toBe(8);
    const receiverBuffers = receivers?.resources?.flatMap(resource =>
      'buffer' in resource ? [resource.buffer] : []
    );
    expect(receiverBuffers).toContain(originalResult);
    expect(receiverBuffers).toContain(originalApproximation);
    expect(
      nodes
        .filter(node => node.workload?.operation === 'GPUSegmentedReduction')
        .map(node => node.id)
    ).toEqual(['noise-fixture-receiver-peaks', 'noise-fixture-receiver-energies']);
  } finally {
    context.device.destroy();
  }
});

it('captures the barrier band and packs both optional rasters within the storage binding limit', () => {
  const context = createKernelAuditContext('terrain-noise-barrier-kernel');
  try {
    Object.defineProperty(context.device.limits, 'maxStorageBuffersPerShaderStage', {value: 8});
    const props = createProps(context);
    const texture = context.texture('r32float', 4, 2);
    const barrierView = context.graph.createTextureView(texture);
    const barrierHeight = {
      id: 'barrier',
      format: 'float32',
      storage: {kind: 'texture', view: barrierView}
    } as const;
    let storageReads = 0;
    props.barrierHeight = {
      ...barrierHeight,
      get storage() {
        storageReads++;
        return barrierHeight.storage;
      }
    };
    props.groundFactor = makeGPURasterBand(context.view('float32', 8), props.grid);
    const contributor = new GPUTerrainNoisePropagation(props);
    props.barrierHeight = undefined;
    const nodes = contributor.getCommandNodes(context.graph);
    const sources = getParsedKernelSources(nodes);
    const profile = sources.get('noise-fixture-profiles') ?? '';
    const packing = sources.get('noise-fixture-pack-profile-raster') ?? '';
    expect(storageReads).toBe(1);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const conversion = nodes.find(node => node.id === 'noise-fixture-barrier-elevation');
    expect(conversion?.resources).toContainEqual({texture: barrierView, usage: 'sampled'});
    expect(getStorageBindingCount(profile)).toBe(7);
    expect(getStorageBindingCount(packing)).toBe(5);
    expect(profile).toContain('sampleRelativeElevation(sourcePixel, datum, false)');
    expect(profile).toContain('sampleRelativeElevation(position, datum, true)');
    expect(profile).toContain('selectionPass < 2u');
    expect(profile).toContain('highestClearanceScaled - (clearanceError + highestError)');
    expect(profile).toContain('profileRasterOffset + WIDTH * HEIGHT + pixel');
    expect(packing).toContain('profileRasterOffset + 8u + index');
  } finally {
    context.device.destroy();
  }
});

it('preflights the two-plane barrier and ground binding before declaring nodes', () => {
  const context = createKernelAuditContext('terrain-noise-barrier-binding-limit');
  try {
    const props = createProps(context, makeGPURasterMetadata({width: 12, height: 2}), 1);
    props.barrierHeight = makeGPURasterBand(context.view('float32', 24), props.grid);
    props.groundFactor = makeGPURasterBand(context.view('float32', 24), props.grid);
    const contributor = new GPUTerrainNoisePropagation(props);
    Object.defineProperty(context.device.limits, 'maxStorageBufferBindingSize', {value: 128});
    const before = getAuditResourceCounts(context);
    expect(() => context.graph.add(contributor)).toThrow(
      /^noise-fixture barrierHeight profile raster.*192.*128/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.defineProperty(context.device.limits, 'maxStorageBuffersPerShaderStage', {value: 6});
    // Keep the byte preflight valid so this refusal isolates the profile's binding count.
    const smallProps = createProps(context);
    smallProps.barrierHeight = makeGPURasterBand(context.view('float32', 8), smallProps.grid);
    const smallContributor = new GPUTerrainNoisePropagation(smallProps);
    const beforeSmall = getAuditResourceCounts(context);
    expect(() => context.graph.add(smallContributor)).toThrow(
      /^noise-fixture barrierHeight profiles require maxStorageBuffersPerShaderStage of at least 7/
    );
    expect(getAuditResourceCounts(context)).toEqual(beforeSmall);
  } finally {
    context.device.destroy();
  }
});

function flatInput(overrides: Partial<TerrainNoiseOracleInput> = {}): TerrainNoiseOracleInput {
  return {
    width: 5,
    height: 1,
    cellSize: [10, 1],
    elevation: new Float32Array(5),
    sourcePositions: Float32Array.of(0, 0, 1),
    sourceSoundPowerLevels: makeSpectra({1000: 100}),
    atmosphericAbsorption: new Float32Array(8),
    receiverHeight: 1,
    groundFactor: 0,
    maximumProfileSamples: 16,
    ...overrides
  };
}

it('matches free-field spreading plus ground gain and applies absorption on the slant distance', () => {
  const flat = computeTerrainNoise(flatInput());
  expect(flat[0]).toBe(92); // 1 m divergence floor, 0 m atmosphere, -3 dB ground attenuation.
  expect(flat[1]).toBe(72);
  expect(flat[1] - flat[2]).toBeCloseTo(20 * Math.log10(2), 4);
  const alpha = Float32Array.of(0, 0, 0, 0, 50, 0, 0, 0);
  const lossy = computeTerrainNoise(flatInput({receiverHeight: 11, atmosphericAbsorption: alpha}));
  expect(lossy[1]).toBeCloseTo(92 - 20 * Math.log10(Math.sqrt(200)) - 0.05 * Math.sqrt(200), 4);
});

it('calculates the porous ground term and combines A-weighted bands and sources energetically', () => {
  // At 2 kHz on porous ground and 10 m, ground attenuation is exactly 0 dB.
  const porous = computeTerrainNoise(
    flatInput({groundFactor: 1, sourceSoundPowerLevels: makeSpectra({2000: 98.8})})
  );
  expect(porous[1]).toBeCloseTo(69, 4);
  // At the endpoints of these identical two-source rays the 500 Hz and 1 kHz effective powers both equal 100 dB.
  const doubled = computeTerrainNoise(
    flatInput({
      sourcePositions: Float32Array.of(0, 0, 1, 0, 0, 1),
      sourceSoundPowerLevels: makeSpectra({500: 103.2, 1000: 100}, {1000: 100})
    })
  );
  expect(doubled[1]).toBeCloseTo(72 + 10 * Math.log10(3), 4);
});

it('distinguishes an uncapped ridge from a screened high wall and the unsampled route', () => {
  const ridge = Float32Array.of(0, 3, 0, 0, 0);
  const screened = computeTerrainNoise(flatInput({elevation: ridge}));
  const pathExcess = 2 * Math.sqrt(104) - 20;
  const diffraction = 10 * Math.log10(3 + ((20 * 1000) / 340) * pathExcess);
  expect(screened[2]).toBeCloseTo(89 - 20 * Math.log10(20) - diffraction, 4);
  expect(
    computeTerrainNoise(flatInput({elevation: Float32Array.of(0, 35, 0, 0, 0)}))[2]
  ).toBeCloseTo(69 - 20 * Math.log10(20), 4);
  expect(
    computeTerrainNoise(flatInput({elevation: ridge, maximumProfileSamples: 0}))[2]
  ).toBeCloseTo(92 - 20 * Math.log10(20), 4);
});

it('computes the thin barrier path over sloped terrain from ground-referenced endpoints', () => {
  const input = flatInput({elevation: Float32Array.of(50, 51, 52, 53, 54)});
  const barrierHeight = Float32Array.of(99, 3, 80, 0, 0);
  const direct = Math.hypot(20, 2);
  // Source and receiver are at 51 and 53 m. Column 1 has a top at 54 m.
  const excess = Math.hypot(10, 3) + Math.hypot(10, 1) - direct;
  const diffraction = 10 * Math.log10(3 + (20000 / 340) * excess);
  const freeField = computeTerrainNoise(input);
  const screened = computeTerrainNoise({...input, barrierHeight});
  expect(freeField[2]).toBeCloseTo(92 - 20 * Math.log10(direct), 4);
  expect(screened[2]).toBeCloseTo(89 - 20 * Math.log10(direct) - diffraction, 4);
  expect(screened[1]).toBe(freeField[1]);
  expect(computeTerrainNoise({...input, barrierHeight, maximumProfileSamples: 0})).toEqual(
    freeField
  );

  // Column 1 matters only when it contributes to an interior sample.
  const masked = computeTerrainNoise({
    ...input,
    barrierHeight,
    barrierValidity: Uint32Array.of(1, 0, 1, 1, 1)
  });
  expect(masked[1]).toBe(freeField[1]);
  expect(masked[2]).toBeNaN();
  expect(
    computeTerrainNoise({...input, barrierHeight: Float32Array.of(0, -1, 0, 0, 0)})[2]
  ).toBeNaN();
});

it('classifies representable grazing barriers before computing path excess', () => {
  const input = flatInput({width: 3, elevation: new Float32Array(3)});
  const grazing = computeTerrainNoise({
    ...input,
    barrierHeight: Float32Array.of(0, 1 + 2 ** -23, 0)
  });
  expect(grazing[2]).toBeCloseTo(92 - 20 * Math.log10(20), 4);
  const clearance = 2 ** -12;
  const resolved = computeTerrainNoise({
    ...input,
    barrierHeight: Float32Array.of(0, 1 + clearance, 0)
  });
  const excess = 2 * Math.hypot(10, clearance) - 20;
  expect(resolved[2]).toBeCloseTo(
    89 - 20 * Math.log10(20) - 10 * Math.log10(3 + (20000 / 340) * excess),
    4
  );
});

it('checks the raster ground mean, nodata policy, and valid silence', () => {
  const inputs = flatInput({
    groundRaster: Float32Array.of(0, 1, 0, 1, 0),
    sourceSoundPowerLevels: makeSpectra({2000: 98.8})
  });
  const average = computeTerrainNoise(inputs);
  expect(average[2]).toBeCloseTo(89 - 20 * Math.log10(20) + 1.5, 4);
  expect(
    computeTerrainNoise({...inputs, groundValidity: Uint32Array.of(1, 0, 1, 1, 1)})[2]
  ).toBeNaN();
  expect(
    computeTerrainNoise({...inputs, elevationValidity: Uint32Array.of(1, 0, 1, 1, 1)})[2]
  ).toBeNaN();
  expect(computeTerrainNoise({...inputs, sourceSoundPowerLevels: makeSpectra({})})[2]).toBe(
    -Infinity
  );
});

it('preflights the maximum pair layout with texture elevation and a buffer ground band', () => {
  const context = createKernelAuditContext('terrain-noise-maximum');
  try {
    const props = createProps(context);
    const grid = makeGPURasterMetadata({width: 64, height: 64, cellSize: 4});
    const cellCount = grid.width * grid.height;
    const texture = context.texture('r32float', grid.width, grid.height, 'dem');
    const contributor = new GPUTerrainNoisePropagation({
      ...props,
      grid,
      cellSizeMode: 'web-mercator',
      elevation: {
        id: 'dem',
        format: 'float32',
        storage: {kind: 'texture', view: context.graph.createTextureView(texture)}
      },
      groundFactor: makeGPURasterBand(context.view('float32', cellCount), grid),
      sourcePositions: context.view('float32x3', GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT),
      sourceSoundPowerLevels: context.view('float32', GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT * 8),
      maximumProfileSamples: 256,
      output: {
        ...props.output,
        soundPressureLevel: context.view('float32', cellCount),
        validity: context.view('uint32', cellCount),
        outOfRange: context.view('uint32', cellCount)
      }
    });
    const nodes = contributor.getCommandNodes(context.graph);
    const profiles = nodes.find(node => node.id === 'noise-fixture-profiles');
    expect(profiles?.workload?.maximumInvocationCount).toBe(GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const shader = getParsedKernelSources([profiles]).get('noise-fixture-profiles') ?? '';
    expect(shader).toContain('const MAXIMUM_PROFILE_SAMPLES: u32 = 256u;');
    expect(shader).toContain('getRayGroundCell(packedCellSize');
    expect(getStorageBindingCount(shader)).toBe(8);
  } finally {
    context.device.destroy();
  }
});

it('requires an explicit geographic mode for declared degree grids at both entry points', () => {
  const context = createKernelAuditContext('terrain-noise-degree-grid');
  try {
    const settings = {atmosphericAbsorption: new Float32Array(8)};
    const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: 0.001, origin: [0, 0.0005]});
    const props = createProps(context, grid);
    const pack = getGPUTerrainNoisePropagationParameterValues;
    for (const coordinateReferenceSystem of [
      {authority: 'EPSG:4326'},
      {authority: 'urn:ogc:def:crs:OGC:1.3:CRS84'},
      {projectionJson: {id: {authority: 'EPSG', code: 4326}}},
      {wellKnownText: 'GEODCRS["WGS 84",CS[ellipsoidal,2],ID["EPSG",4326]]'}
    ]) {
      const angular = {...grid, coordinateReferenceSystem};
      expect(() => pack(settings, angular)).toThrow(
        /^getGPUTerrainNoisePropagationParameterValues grid.coordinateReferenceSystem declares angular coordinates/
      );
      expect(() => new GPUTerrainNoisePropagation({...props, grid: angular})).toThrow(
        /^noise-fixture grid.coordinateReferenceSystem declares angular coordinates/
      );
      expect(pack({...settings, cellSizeMode: 'geographic'}, angular).at(-1)).toBe(1);
      expect(
        () => new GPUTerrainNoisePropagation({...props, grid: angular, cellSizeMode: 'geographic'})
      ).not.toThrow();
    }
    for (const coordinateReferenceSystem of [
      {projectionJson: {type: 'GeographicCRS'}},
      {wellKnownText: 'GEODCRS["Local",CS[ellipsoidal,2]]'}
    ]) {
      const angular = {...grid, coordinateReferenceSystem};
      expect(() => pack(settings, angular)).toThrow(/declares angular coordinates/);
      expect(() => new GPUTerrainNoisePropagation({...props, grid: angular})).toThrow(
        /declares angular coordinates/
      );
    }
    const metric = {
      ...grid,
      coordinateReferenceSystem: {
        wellKnownText: 'PROJCRS["Projected",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],ID["EPSG",32633]]'
      }
    };
    expect(pack(settings, metric).at(-1)).toBe(0);
    expect(() => new GPUTerrainNoisePropagation({...props, grid: metric})).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('checks latitude-dependent affine and CRS metadata when building or repacking', () => {
  const context = createKernelAuditContext('terrain-noise-replay-metadata');
  try {
    const props = createProps(context);
    const settings = {atmosphericAbsorption: new Float32Array(8)};
    const grid = makeGPURasterMetadata({width: 4, height: 2, cellSize: 0.001, origin: [0, 60]});
    const rotated = {...grid, affine: [0, -0.001, 0, 0.001, 0, 60] as const};
    const pack = getGPUTerrainNoisePropagationParameterValues;
    expect(() => pack({...settings, cellSizeMode: 'geographic'}, rotated)).toThrow(
      /^getGPUTerrainNoisePropagationParameterValues geographic cell sizes need an axis-aligned grid/
    );
    expect(() => pack({...settings, cellSizeMode: 'web-mercator'}, rotated)).toThrow(
      /^getGPUTerrainNoisePropagationParameterValues web-mercator cell sizes need an axis-aligned grid/
    );
    expect(pack(settings, rotated).at(-1)).toBe(0);
    expect(pack({...settings, cellSizeMode: 'geographic'}, grid).at(-1)).toBe(1);

    expect(
      () =>
        new GPUTerrainNoisePropagation({
          ...props,
          cellSizeMode: 'web-mercator',
          spatialContext: {
            coordinateSpace: 'planar',
            metric: 'native',
            frame: {id: 'utm', kind: 'crs', crs: 'EPSG:32633'}
          }
        })
    ).toThrow(/^noise-fixture spatialContext.frame.crs must identify EPSG:3857/);

    for (const coordinateReferenceSystem of [
      {authority: 'EPSG:32633'},
      {projectionJson: {id: {authority: 'EPSG', code: 32633}}},
      {authority: 'EPSG:3857', wellKnownText: 'PROJCRS["UTM",ID["EPSG",32633]]'}
    ]) {
      const contradictoryGrid = {...props.grid, coordinateReferenceSystem};
      expect(
        () =>
          new GPUTerrainNoisePropagation({
            ...props,
            grid: contradictoryGrid,
            cellSizeMode: 'web-mercator'
          })
      ).toThrow(/^noise-fixture grid.coordinateReferenceSystem must identify EPSG:3857/);
      expect(() => pack({...settings, cellSizeMode: 'web-mercator'}, contradictoryGrid)).toThrow(
        /^getGPUTerrainNoisePropagationParameterValues grid.coordinateReferenceSystem must identify EPSG:3857/
      );
    }
    const mercatorGrid = {
      ...props.grid,
      coordinateReferenceSystem: {authority: 'urn:ogc:def:crs:EPSG::3857'}
    };
    expect(pack({...settings, cellSizeMode: 'web-mercator'}, mercatorGrid).at(-1)).toBe(2);
    expect(
      () =>
        new GPUTerrainNoisePropagation({
          ...props,
          grid: mercatorGrid,
          cellSizeMode: 'web-mercator',
          spatialContext: {
            coordinateSpace: 'planar',
            metric: 'native',
            frame: {id: 'mercator', kind: 'crs', crs: 'epsg:3857'}
          }
        })
    ).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('reads getter-backed affine and band storage once when capturing nested inputs', () => {
  const context = createKernelAuditContext('terrain-noise-nested-getters');
  try {
    const props = createProps(context);
    const originalGrid = props.grid;
    const band = makeGPURasterBand(context.view('float32', 8), originalGrid);
    let affineReads = 0;
    let storageReads = 0;
    const grid = {
      ...originalGrid,
      get affine() {
        affineReads++;
        return originalGrid.affine;
      }
    };
    const elevation = {
      ...band,
      get storage() {
        storageReads++;
        return band.storage;
      }
    };
    const contributor = new GPUTerrainNoisePropagation({...props, grid, elevation});
    contributor.getCommandNodes(context.graph);
    expect(affineReads).toBe(1);
    expect(storageReads).toBe(1);
  } finally {
    context.device.destroy();
  }
});

it('checks both canonical raster dispatch axes before mutating the caller graph', () => {
  const context = createKernelAuditContext('terrain-noise-dispatch-limit');
  try {
    Object.defineProperty(context.device.limits, 'maxComputeWorkgroupsPerDimension', {
      value: 65535
    });
    for (const [axis, dimensions] of [
      ['width', {width: 524281, height: 1}],
      ['height', {width: 1, height: 524281}]
    ] as const) {
      const props = createProps(context, makeGPURasterMetadata(dimensions), 1);
      const contributor = new GPUTerrainNoisePropagation(props);
      const before = getAuditResourceCounts(context);
      expect(() => context.graph.add(contributor)).toThrow(
        new RegExp(`^noise-fixture grid\\.${axis} raster conversion workgroups .*65535`)
      );
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
    const before = getAuditResourceCounts(context);
    // Reuse the same node prefix so leaked transients would also fail this declaration.
    context.graph.add(new GPUTerrainNoisePropagation(createProps(context)));
    expect(getAuditResourceCounts(context).nodes).toBeGreaterThan(before.nodes);
  } finally {
    context.device.destroy();
  }
});

it('gives tangent and obstructed rays distinct levels and chooses the larger excess on a tie', () => {
  const grazing = flatInput({
    width: 42,
    cellSize: [1, 1],
    elevation: new Float32Array(42),
    maximumProfileSamples: 40
  });
  grazing.elevation[1] = 2;
  grazing.elevation[41] = 41;
  const direct = Math.hypot(41, 41);
  expect(computeTerrainNoise(grazing)[41]).toBeCloseTo(92 - 20 * Math.log10(direct), 4);
  grazing.elevation[1] += 1 / 64;
  const nearExcess = Math.hypot(1, 1 + 1 / 64) + Math.hypot(40, 40 - 1 / 64) - direct;
  expect(computeTerrainNoise(grazing)[41]).toBeCloseTo(
    89 - 20 * Math.log10(direct) - 10 * Math.log10(3 + (20000 / 340) * nearExcess),
    4
  );

  const tied = flatInput({width: 11, elevation: new Float32Array(11)});
  tied.elevation[1] = 3;
  tied.elevation[5] = 3;
  const excess = Math.hypot(10, 2) + Math.hypot(90, 2) - 100;
  const expected = 49 - 10 * Math.log10(3 + (20000 / 340) * excess);
  expect(computeTerrainNoise(tied)[10]).toBeCloseTo(expected, 4);
  expect(computeTerrainNoise({...tied, sourcePositions: Float32Array.of(10, 0, 1)})[0]).toBeCloseTo(
    expected,
    4
  );
});

it('distinguishes exact coincidence from two positive distances below or at one metre', () => {
  const levels = computeTerrainNoise(flatInput({cellSize: [0.5, 1]}));
  expect(levels[0]).toBe(92);
  expect(levels[1]).toBeCloseTo(92 + 20 * Math.log10(2), 4);
  expect(levels[2]).toBe(92);
});

it('publishes per-receiver range flags from mixed paths in the declared kernels', () => {
  const context = createKernelAuditContext('terrain-noise-range-replay');
  try {
    const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: [1001, 1]});
    const props = createProps(context, grid);
    const outOfRange = context.view('uint32', 2);
    const contributor = new GPUTerrainNoisePropagation({
      ...props,
      output: {...props.output, outOfRange}
    });
    recordWGSLKernelNodes(context.graph);
    const nodes = contributor.getCommandNodes(context.graph);
    const profileNodes = nodes.filter(node => node.id === 'noise-fixture-profiles');
    const receiverNodes = nodes.filter(node => node.id === 'noise-fixture-receivers');
    const getBinding = (node: string, name: string) => {
      const record = getWGSLKernelNodeRecord(context.graph, `noise-fixture-${node}`);
      const binding = record?.bindings.find(candidate => candidate.name === name);
      if (!binding) throw new Error(`Missing ${node} binding ${name}`);
      return binding.view;
    };
    const memory = createCPUGraphMemory();
    // The CPU interpreter executes the acoustic kernels. Seed their canonical rasters
    // and reduction outputs directly because the upstream passes use workgroup barriers.
    memory.write(getBinding('profiles', 'elevationValues'), Float32Array.of(0, 0));
    memory.write(getBinding('profiles', 'elevationValidity'), Uint32Array.of(1, 1));
    memory.write(props.sourcePositions, Float32Array.of(0, 0, 1, 1, 0, 1));
    for (const [spacing, spectrum, expected] of [
      [1001, makeSpectra({1000: 100}, {1000: 100}), [1, 1]],
      [1000, makeSpectra({1000: 100}, {1000: 100}), [0, 0]],
      [1001, makeSpectra({1000: 100}, {}), [0, 1]],
      [1001, makeSpectra({}, {}), [0, 0]]
    ] as const) {
      const frameGrid = makeGPURasterMetadata({width: 2, height: 1, cellSize: [spacing, 1]});
      memory.write(
        props.parameters,
        getGPUTerrainNoisePropagationParameterValues(
          {receiverHeight: 1, atmosphericAbsorption: new Float32Array(8)},
          frameGrid
        )
      );
      memory.write(props.sourceSoundPowerLevels, spectrum);
      executeCommandNodesOnCPU(profileNodes, memory);
      const levels = memory.readUint32(getBinding('profiles', 'pairLevels'));
      const peaks = Uint32Array.of(Math.max(levels[0], levels[1]), Math.max(levels[2], levels[3]));
      const energies = Float32Array.from(peaks, peak => Number(peak > 1));
      memory.write(getBinding('receivers', 'peakLevels'), peaks);
      memory.write(getBinding('receivers', 'totalEnergies'), energies);
      executeCommandNodesOnCPU(receiverNodes, memory);
      expect(Array.from(memory.readUint32(outOfRange))).toEqual(expected);
      expect(Array.from(memory.readUint32(props.output.validity))).toEqual([1, 1]);
    }
  } finally {
    context.device.destroy();
  }
});
