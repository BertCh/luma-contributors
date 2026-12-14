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
  getGPUTerrainRadioCoverageParameterValues,
  GPUTerrainRadioCoverage,
  type GPUTerrainRadioCoverageProps,
  GPU_TERRAIN_RADIO_MAXIMUM_PAIR_COUNT,
  GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT,
  GPU_TERRAIN_RADIO_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/radio-coverage';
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
  computeTerrainRadioCoverage,
  freeSpaceLoss,
  knifeEdgeLoss,
  makeRadioGrid,
  type TerrainRadioOracleInput
} from './terrain-radio-oracle';

function createProps(
  context: ReturnType<typeof createKernelAuditContext>,
  grid = makeRadioGrid(4, 2, [10, -20]),
  transmitterCount = 2
): GPUTerrainRadioCoverageProps {
  const cellCount = grid.width * grid.height;
  return {
    id: 'radio-fixture',
    grid,
    elevation: {
      id: 'dem',
      format: 'float32',
      storage: {kind: 'buffer', values: context.view('float32', cellCount)}
    },
    transmitterPositions: context.view('float32x3', transmitterCount),
    transmitterSignals: context.view('float32x2', transmitterCount),
    parameters: context.view('float32', GPU_TERRAIN_RADIO_PARAMETER_LENGTH),
    maximumProfileSamples: 3,
    output: {
      receivedPower: context.view('float32', cellCount),
      bestServerIndex: context.view('uint32', cellCount),
      lineOfSight: context.view('uint32', cellCount),
      validity: context.view('uint32', cellCount),
      status: {complete: context.view('uint32', 1), approximation: context.view('uint32', 1)}
    }
  };
}

it('refuses incompatible coordinate models, grid layouts and bounded work at construction', () => {
  const context = createKernelAuditContext('radio-construction');
  try {
    const props = createProps(context);
    const check = (changes: Partial<GPUTerrainRadioCoverageProps>, rule: RegExp) =>
      expect(() => new GPUTerrainRadioCoverage({...props, ...changes})).toThrow(rule);
    expect(() => new GPUTerrainRadioCoverage(props)).not.toThrow();
    check({grid: undefined as never}, /^radio-fixture grid must supply raster metadata/);
    check(
      {grid: {...props.grid, affine: undefined as never}},
      /^radio-fixture grid.affine must contain six/
    );
    check(
      {grid: {...props.grid, width: 0}},
      /^radio-fixture grid dimensions must be positive integers/
    );
    check(
      {grid: {...props.grid, pixelInterpretation: 'unknown' as never}},
      /^radio-fixture grid.pixelInterpretation must be area or point/
    );
    check(
      {grid: {...props.grid, affine: [10, 1, 0, 0, -20, 0]}},
      /^radio-fixture grid.affine must have orthogonal/
    );
    check({cellSizeMode: 'invalid' as never}, /^radio-fixture cellSizeMode/);
    check(
      {cellSizeMode: 'geographic', grid: {...props.grid, affine: [10, 1, 0, 0, -20, 70]}},
      /^radio-fixture geographic cell sizes need an axis-aligned grid/
    );
    check(
      {cellSizeMode: 'geographic', grid: makeRadioGrid(4, 2, [1, 1], 90)},
      /^radio-fixture grid last row edge/
    );
    check(
      {
        cellSizeMode: 'web-mercator',
        grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}}
      },
      /^radio-fixture grid.coordinateReferenceSystem.authority must identify EPSG:3857/
    );
    check(
      {
        cellSizeMode: 'web-mercator',
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {id: 'utm', kind: 'crs', crs: 'EPSG:32633'}
        }
      },
      /^radio-fixture spatialContext.frame.crs must identify EPSG:3857/
    );
    check(
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {id: 'feet', kind: 'crs', unit: {name: 'foot', metersPerUnit: 0.3048}}
        }
      },
      /^radio-fixture spatialContext.frame.unit.metersPerUnit must be 1/
    );
    check(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      /^radio-fixture does not support longitude-latitude/
    );
    check(
      {
        cellSizeMode: 'geographic',
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'EPSG:4269'}
      },
      /^radio-fixture spatialContext.datum must be WGS84/
    );
    check({maximumProfileSamples: -1}, /^radio-fixture maximumProfileSamples .*0.*256/);
    check({maximumProfileSamples: 257}, /^radio-fixture maximumProfileSamples .*0.*256/);
    check({maximumProfileSamples: 2.5}, /^radio-fixture maximumProfileSamples .*0.*256/);
    check(
      {diffractionMethod: 'unknown' as never},
      /^radio-fixture diffractionMethod must be single-knife-edge or deygout/
    );
    check({aggregation: 'sum' as never}, /^radio-fixture aggregation must be max or energetic-sum/);
    check(
      {transmitterPositions: context.view('float32x3', 0)},
      /^radio-fixture transmitterPositions.length .*1.*256/
    );
    check(
      {transmitterPositions: context.view('float32x3', 257)},
      /^radio-fixture transmitterPositions.length .*1.*256/
    );
    expect(
      () => new GPUTerrainRadioCoverage(createProps(context, makeRadioGrid(65, 64, [1, -1]), 256))
    ).toThrow(/^radio-fixture grid receiver count × transmitterPositions.length .*1048576/);
  } finally {
    context.device.destroy();
  }
});

it('refuses each malformed input and output port before declaring nodes', () => {
  const context = createKernelAuditContext('radio-ports');
  try {
    const props = createProps(context);
    const check = (changes: Partial<GPUTerrainRadioCoverageProps>, rule: RegExp) =>
      expect(() => new GPUTerrainRadioCoverage({...props, ...changes})).toThrow(rule);
    check({elevation: undefined as never}, /^radio-fixture elevation must supply a raster band/);
    check(
      {elevation: {...props.elevation, storage: undefined as never}},
      /^radio-fixture elevation.storage must be a buffer or texture/
    );
    check(
      {elevation: {...props.elevation, storage: {kind: 'buffer'}} as never},
      /^radio-fixture elevation\.storage\.values must be a view/
    );
    check(
      {elevation: {...props.elevation, storage: {kind: 'texture'}} as never},
      /^radio-fixture elevation\.storage\.view must be a graph texture view/
    );
    check(
      {elevation: {...props.elevation, validity: context.view('uint32', 7)}},
      /^radio-fixture elevation.validity must have 8 rows/
    );
    check(
      {elevation: {...props.elevation, validity: context.view('float32', 8) as never}},
      /^radio-fixture elevation.validity must be packed.*uint32/
    );
    check(
      {elevation: {...props.elevation, scale: Infinity}},
      /^radio-fixture elevation scale and offset must be finite/
    );
    check(
      {transmitterPositions: context.view('float32x2', 2) as never},
      /^radio-fixture transmitterPositions must be packed.*float32x3/
    );
    check(
      {transmitterSignals: context.view('float32x2', 1)},
      /^radio-fixture transmitterSignals must have 2 rows/
    );
    check(
      {transmitterSignals: context.view('float32x3', 2) as never},
      /^radio-fixture transmitterSignals must be packed.*float32x2/
    );
    check({parameters: context.view('float32', 6)}, /^radio-fixture parameters must have 7 rows/);
    check(
      {parameters: context.view('uint32', 7) as unknown as GraphDataView<'float32'>},
      /^radio-fixture parameters must be packed.*float32/
    );
    check(
      {output: undefined as never},
      /^radio-fixture output must supply coverage views and status/
    );
    const {output} = props;
    check(
      {output: {...output, status: undefined as never}},
      /^radio-fixture output.status must contain only complete and approximation/
    );
    check(
      {
        output: {
          ...output,
          status: {...output.status, invalidCount: context.view('uint32', 1)} as never
        }
      },
      /^radio-fixture output.status must contain only complete and approximation/
    );
    for (const name of ['receivedPower', 'bestServerIndex', 'lineOfSight', 'validity'] as const) {
      check(
        {output: {...output, [name]: context.view(output[name].format, 7)}},
        new RegExp(`^radio-fixture output\\.${name} must have 8 rows`)
      );
      check(
        {
          output: {
            ...output,
            [name]: context.view(name === 'receivedPower' ? 'uint32' : 'float32', 8)
          }
        },
        new RegExp(`^radio-fixture output\\.${name} must be packed`)
      );
    }
    for (const name of ['approximation', 'complete'] as const) {
      check(
        {output: {...output, status: {...output.status, [name]: context.view('uint32', 2)}}},
        new RegExp(`^radio-fixture output\\.status\\.${name} must have 1 rows`)
      );
      check(
        {output: {...output, status: {...output.status, [name]: context.view('float32', 1)}}},
        new RegExp(`^radio-fixture output\\.status\\.${name} must be packed`)
      );
    }
    check(
      {output: {...output, lineOfSight: output.bestServerIndex}},
      /^radio-fixture .*ranges must not overlap/
    );
    if (props.elevation.storage.kind === 'buffer') {
      check(
        {
          output: {
            ...output,
            receivedPower: props.elevation.storage.values as GraphDataView<'float32'>
          }
        },
        /^radio-fixture .*ranges must not overlap/
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('captures an elevation storage descriptor and its values view once', () => {
  const context = createKernelAuditContext('radio-storage-snapshot');
  try {
    const props = createProps(context);
    const values = context.view('float32', 8);
    let descriptorReads = 0;
    let valuesReads = 0;
    const storage = {
      kind: 'buffer' as const,
      get values() {
        valuesReads++;
        return values;
      }
    };
    const elevation = {
      id: 'elevation',
      format: 'float32' as const,
      get storage() {
        descriptorReads++;
        return storage;
      }
    };
    const contributor = new GPUTerrainRadioCoverage({...props, elevation});
    context.graph.add(contributor);
    expect(descriptorReads).toBe(1);
    expect(valuesReads).toBe(1);
  } finally {
    context.device.destroy();
  }
});

it('packs the effective radius and affine row order and refuses invalid numeric settings', () => {
  const grid = makeRadioGrid(4, 2, [0.2, 1], 60);
  const target = new Float32Array(8).fill(2000);
  const values = getGPUTerrainRadioCoverageParameterValues(
    {cellSizeMode: 'geographic'},
    grid,
    target
  );
  expect(values).toBe(target);
  expect(values[0]).toBe(1.5);
  expect(values[1]).toBe(Math.fround(1 / (2 * 6_371_008.8 * (4 / 3))));
  expect(Array.from(values.slice(2))).toEqual([Math.fround(0.2), 1, 60, 62, 1, 2000]);
  expect(
    getGPUTerrainRadioCoverageParameterValues({effectiveEarthRadiusFactor: Infinity}, grid)[1]
  ).toBe(0);
  for (const receiverHeight of [-1, 10_001, NaN]) {
    expect(() => getGPUTerrainRadioCoverageParameterValues({receiverHeight}, grid)).toThrow(
      /^terrain-radio-coverage receiverHeight .*0.*10000/
    );
  }
  for (const effectiveEarthRadiusFactor of [0, -Infinity, NaN]) {
    expect(() =>
      getGPUTerrainRadioCoverageParameterValues({effectiveEarthRadiusFactor}, grid)
    ).toThrow(/^terrain-radio-coverage effectiveEarthRadiusFactor .*0.1/);
  }
  expect(() => getGPUTerrainRadioCoverageParameterValues({}, grid, new Float32Array(6))).toThrow(
    /^terrain-radio-coverage target must hold 7 values/
  );
});

it('declares bounded profiles, the public reductions and both status writers at the largest shape', () => {
  const context = createKernelAuditContext('radio-kernels');
  try {
    const props = createProps(
      context,
      makeRadioGrid(64, 64, [1, -1]),
      GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT
    );
    props.cellSizeMode = 'web-mercator';
    props.aggregation = 'energetic-sum';
    const maximum = new GPUTerrainRadioCoverage({...props, maximumProfileSamples: 256});
    const originalBest = props.output.bestServerIndex;
    const originalComplete = props.output.status.complete;
    props.grid.width = 10;
    props.output.bestServerIndex = context.view('uint32', 1);
    props.output.status.complete = context.view('uint32', 1);
    const nodes = maximum.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(maximum.estimatedCommandNodeCount);
    const profile = nodes.find(node => node.id === 'radio-fixture-profiles');
    expect(profile?.workload?.maximumInvocationCount).toBe(GPU_TERRAIN_RADIO_MAXIMUM_PAIR_COUNT);
    const sources = getParsedKernelSources(nodes);
    const source = sources.get('radio-fixture-profiles') ?? '';
    expect(getStorageBindingCount(source)).toBe(7);
    expect(source).toContain('const WIDTH: u32 = 64u;');
    expect(source).toContain('const MAXIMUM_PROFILE_SAMPLES: u32 = 256u;');
    expect(source).toContain('sampleOffset <= MAXIMUM_PROFILE_SAMPLES');
    expect(source).toContain('radioSampleCoordinate(profile.startPixel');
    expect(source).toContain('leadingRise * afterWeight');
    expect(source).toContain('guardedAtan2(intervalDistance * weightedClearance');
    expect(source).toContain('getRayGroundCell(packedCellSize');
    expect(source).toContain('findRadioEdge(profile, dominant.sampleIndex');
    expect(nodes.filter(node => node.workload?.operation === 'GPUSegmentedReduction')).toHaveLength(
      3
    );
    expect(
      nodes
        .find(node => node.id === 'radio-fixture-best-server')
        ?.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.buffer === originalBest &&
            resource.usage === 'storage-write'
        )
    ).toBe(true);
    expect(
      nodes
        .find(node => node.id === 'radio-fixture-status')
        ?.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.buffer === originalComplete &&
            resource.usage === 'storage-read-write'
        )
    ).toBe(true);
  } finally {
    context.device.destroy();
  }
});

it('preflights an oversized storage binding and cross-graph views before adding nodes', () => {
  const context = createKernelAuditContext('radio-declaration');
  const other = createKernelAuditContext('radio-foreign');
  try {
    const props = createProps(context);
    const before = getAuditResourceCounts(context);
    const foreign = new GPUTerrainRadioCoverage({...props, parameters: other.view('float32', 7)});
    expect(() => context.graph.add(foreign)).toThrow(
      /^radio-fixture views must belong to the target graph/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const contributor = new GPUTerrainRadioCoverage(props);
    Object.defineProperty(context.device.limits, 'maxStorageBufferBindingSize', {value: 60});
    expect(() => context.graph.add(contributor)).toThrow(
      /^radio-fixture receiver\/transmitter pairs .*60/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
    other.device.destroy();
  }
});

it('refuses a six-binding device without reserving any graph resources', () => {
  const context = createKernelAuditContext('radio-storage-bindings');
  try {
    const contributor = new GPUTerrainRadioCoverage(createProps(context));
    Object.defineProperty(context.device.limits, 'maxStorageBuffersPerShaderStage', {value: 6});
    const before = getAuditResourceCounts(context);
    expect(() => context.graph.add(contributor)).toThrow(
      /^radio-fixture maxStorageBuffersPerShaderStage must be at least 7.*6/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('requires geographic scaling for a declared EPSG:4326 grid in the constructor and packer', () => {
  const context = createKernelAuditContext('radio-angular-units');
  try {
    const grid = {
      ...makeRadioGrid(2, 1, [0.01, -0.01], 0.005),
      coordinateReferenceSystem: {authority: 'EPSG:4326'}
    };
    const props = createProps(context, grid, 1);
    expect(() => new GPUTerrainRadioCoverage(props)).toThrow(
      /^radio-fixture cellSizeMode must be geographic for angular/
    );
    expect(() => getGPUTerrainRadioCoverageParameterValues({}, grid)).toThrow(
      /^terrain-radio-coverage cellSizeMode must be geographic for angular/
    );
    expect(() => new GPUTerrainRadioCoverage({...props, cellSizeMode: 'geographic'})).not.toThrow();
    expect(getGPUTerrainRadioCoverageParameterValues({cellSizeMode: 'geographic'}, grid)[6]).toBe(
      1
    );
    const equator = strip([0, 0]);
    const result = computeTerrainRadioCoverage({
      ...equator,
      grid,
      settings: {...equator.settings, cellSizeMode: 'geographic'}
    });
    expect(result.receivedPower[1]).toBeCloseTo(-43.379207, 4);
  } finally {
    context.device.destroy();
  }
});

function strip(elevation: number[], cellSize = 100): TerrainRadioOracleInput {
  return {
    grid: makeRadioGrid(elevation.length, 1, [cellSize, -cellSize]),
    elevation: Float32Array.from(elevation),
    transmitterPositions: Float32Array.of(0, 0, 10),
    transmitterSignals: Float32Array.of(50, 1e9),
    settings: {receiverHeight: 10, effectiveEarthRadiusFactor: Infinity}
  };
}

function executeRadioProfile(input: TerrainRadioOracleInput, receiver: number) {
  const context = createKernelAuditContext('radio-profile-replay');
  try {
    const props = createProps(context, input.grid, 1);
    recordWGSLKernelNodes(context.graph);
    const nodes = new GPUTerrainRadioCoverage({
      ...props,
      maximumProfileSamples: input.maximumProfileSamples ?? 128,
      diffractionMethod: input.diffractionMethod
    }).getCommandNodes(context.graph);
    const profile = 'radio-fixture-profiles';
    const record = getWGSLKernelNodeRecord(context.graph, profile);
    const getBinding = (name: string) => {
      const binding = record?.bindings.find(candidate => candidate.name === name);
      if (!binding) throw new Error(`Missing profile binding ${name}`);
      return binding.view;
    };
    const memory = createCPUGraphMemory();
    const count = input.grid.width * input.grid.height;
    // Seed canonical DEM values directly. The profile kernel consumes NaN for masked cells.
    memory.write(
      getBinding('elevationValues'),
      Float32Array.from(input.elevation, (value, index) =>
        input.elevationValidity?.[index] === 0 ? NaN : value
      )
    );
    memory.write(
      getBinding('elevationValidity'),
      Uint32Array.from({length: count}, (_, index) => input.elevationValidity?.[index] ?? 1)
    );
    memory.write(props.transmitterPositions, input.transmitterPositions);
    memory.write(props.transmitterSignals, input.transmitterSignals);
    memory.write(
      props.parameters,
      getGPUTerrainRadioCoverageParameterValues(input.settings ?? {}, input.grid)
    );
    executeCommandNodesOnCPU(
      nodes.filter(node => node.id === profile),
      memory
    );
    const key = memory.readUint32(getBinding('pairKeys'))[receiver];
    const powerBits = Uint32Array.of(key & 0x80000000 ? key ^ 0x80000000 : ~key);
    return {
      power: key === 0 ? NaN : new Float32Array(powerBits.buffer)[0],
      lineOfSight: memory.readUint32(getBinding('pairFlags'))[receiver] & 1
    };
  } finally {
    context.device.destroy();
  }
}

it('keeps a fractional ramp link unchanged when the DEM datum is raised', () => {
  const input = {
    ...strip([0, 1, 2, 3]),
    transmitterPositions: Float32Array.of(0.5, 0, 0),
    settings: {receiverHeight: 0, effectiveEarthRadiusFactor: Infinity}
  };
  const raised = {...input, elevation: Float32Array.from(input.elevation, height => height + 4096)};
  const baseline = executeRadioProfile(input, 3);
  const translated = executeRadioProfile(raised, 3);
  expect(baseline.lineOfSight).toBe(1);
  expect(baseline.power).toBeCloseTo(computeTerrainRadioCoverage(input).receivedPower[3], 4);
  expect(translated).toEqual(baseline);
});

it('uses a masked neighbor only when it has positive weight along the fractional sight line', () => {
  const width = 8;
  const height = 14;
  const elevationValidity = new Uint32Array(width * height).fill(1);
  elevationValidity[7 * width + 2] = 0;
  const input = {
    ...strip([]),
    grid: makeRadioGrid(width, height, [100, -100]),
    elevation: new Float32Array(width * height),
    elevationValidity,
    transmitterPositions: Float32Array.of(6.5, 0, 10)
  };
  const receiver = 13 * width;
  const crossing = executeRadioProfile(input, receiver);
  expect(crossing.lineOfSight).toBe(1);
  expect(crossing.power).toBeCloseTo(50 - freeSpaceLoss(100 * Math.hypot(6.5, 13), 1e9), 4);
  const offGrid = {...input, transmitterPositions: Float32Array.of(6.25, 0, 10)};
  expect(executeRadioProfile(offGrid, receiver).power).toBeNaN();
  expect(
    executeRadioProfile({...offGrid, elevationValidity: undefined}, receiver).lineOfSight
  ).toBe(1);
});

it('keeps a single ridge loss unchanged when collinear face samples are inserted', () => {
  const withoutAntennas = (input: TerrainRadioOracleInput) => ({
    ...input,
    transmitterPositions: Float32Array.of(0, 0, 0),
    settings: {receiverHeight: 0, effectiveEarthRadiusFactor: Infinity}
  });
  const coarse = withoutAntennas(strip([0, 10, 0]));
  const fine = withoutAntennas(strip([0, 5, 10, 5, 0], 50));
  const baseline = executeRadioProfile(coarse, 2);
  expect(baseline.lineOfSight).toBe(0);
  expect(baseline.power).toBeCloseTo(-52.560264, 4);
  expect(executeRadioProfile(fine, 4)).toEqual(baseline);
  expect(computeTerrainRadioCoverage(fine).receivedPower[4]).toBeCloseTo(baseline.power, 4);
});

it('charges two distinct grazing edges while keeping the direct path visible', () => {
  const input = strip([0, 10, 0, 10, 0], 1000);
  const freeSpacePower = 50 - freeSpaceLoss(4000, 1e9);
  const multiple = executeRadioProfile(input, 4);
  expect(multiple.lineOfSight).toBe(1);
  expect(multiple.power).toBeCloseTo(freeSpacePower - 2 * knifeEdgeLoss(0), 4);
  const single = executeRadioProfile({...input, diffractionMethod: 'single-knife-edge'}, 4);
  expect(single.lineOfSight).toBe(1);
  expect(single.power).toBeCloseTo(freeSpacePower - knifeEdgeLoss(0), 4);
  expect(computeTerrainRadioCoverage(input).receivedPower[4]).toBeCloseTo(multiple.power, 4);
});

it('requires geographic mode for an authority-free geographic CRS in the constructor and packer', () => {
  const context = createKernelAuditContext('radio-geographic-projjson');
  try {
    const grid = {
      ...makeRadioGrid(2, 1, [0.01, -0.01], 0.005),
      coordinateReferenceSystem: {
        projectionJson: {
          type: 'GeographicCRS',
          name: 'WGS 84',
          datum: {
            type: 'GeodeticReferenceFrame',
            name: 'World Geodetic System 1984',
            ellipsoid: {name: 'WGS 84', semi_major_axis: 6378137, inverse_flattening: 298.257223563}
          },
          coordinate_system: {
            subtype: 'ellipsoidal',
            axis: [
              {name: 'Longitude', abbreviation: 'lon', direction: 'east', unit: 'degree'},
              {name: 'Latitude', abbreviation: 'lat', direction: 'north', unit: 'degree'}
            ]
          }
        }
      }
    };
    const props = createProps(context, grid, 1);
    expect(() => new GPUTerrainRadioCoverage({...props, cellSizeMode: 'web-mercator'})).toThrow(
      /^radio-fixture cellSizeMode must be geographic for angular/
    );
    expect(() =>
      getGPUTerrainRadioCoverageParameterValues({cellSizeMode: 'web-mercator'}, grid)
    ).toThrow(/^terrain-radio-coverage cellSizeMode must be geographic for angular/);
    expect(() => new GPUTerrainRadioCoverage({...props, cellSizeMode: 'geographic'})).not.toThrow();
    expect(getGPUTerrainRadioCoverageParameterValues({cellSizeMode: 'geographic'}, grid)[6]).toBe(
      1
    );
  } finally {
    context.device.destroy();
  }
});

it('checks horizontal units and projection for authority-free WKT', () => {
  const geographicWKT = (units: string) =>
    `GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],${units}]`;
  const degrees = geographicWKT('UNIT["degree",0.0174532925199433]');
  const projectedWKT = (projection: string, units: string) =>
    `PROJCS["Projected WGS 84",${degrees},PROJECTION["${projection}"],${units}]`;
  const metres = 'UNIT["metre",1]';
  const transverseMercator = projectedWKT('Transverse_Mercator', metres);
  const webMercator = projectedWKT('Mercator_Auxiliary_Sphere', metres);
  const pack = (
    cellSizeMode: NonNullable<GPUTerrainRadioCoverageProps['cellSizeMode']>,
    wellKnownText: string
  ) =>
    getGPUTerrainRadioCoverageParameterValues(
      {cellSizeMode},
      {...makeRadioGrid(2, 1, [0.01, -0.01], 0.005), coordinateReferenceSystem: {wellKnownText}}
    );
  expect(pack('geographic', degrees)[6]).toBe(1);
  expect(() => pack('geographic', geographicWKT('UNIT["radian",1]'))).toThrow(
    /horizontal units must be degrees/
  );
  expect(pack('uniform', transverseMercator)[6]).toBe(0);
  expect(() => pack('uniform', projectedWKT('Transverse_Mercator', 'UNIT["foot",0.3048]'))).toThrow(
    /horizontal units must be metres/
  );
  expect(() => pack('geographic', transverseMercator)).toThrow(/geographic requires angular/);
  expect(() => pack('web-mercator', transverseMercator)).toThrow(/must describe EPSG:3857/);
  expect(pack('web-mercator', webMercator)[6]).toBe(2);
});

it('matches tabulated P.526 equation 31 values including a geometrically grazing knife edge', () => {
  // P.526-16 §4.1, eq. 31 rounded to 0.001 dB; zero branch follows §4.5.1.
  for (const [parameter, loss] of [
    [-1, 0],
    [-0.78, 0],
    [-0.5, 1.959],
    [0, 6.033],
    [0.5, 10.288],
    [1, 13.926],
    [2, 19.043],
    [3, 22.416]
  ]) {
    expect(knifeEdgeLoss(parameter)).toBeCloseTo(loss, 3);
  }
  const result = computeTerrainRadioCoverage(strip([0, 10, 0]));
  expect(result.receivedPower[2]).toBeCloseTo(50 - freeSpaceLoss(200, 1e9) - 6.032852, 4);
  expect(result.lineOfSight[2]).toBe(1);
});

it('recovers flat-earth free space, slant distance and the coincident-distance floor', () => {
  const input = strip([0, 0, 0]);
  const result = computeTerrainRadioCoverage(input);
  expect(result.receivedPower[2]).toBeCloseTo(-28.468383, 4);
  expect(result.receivedPower[0]).toBeCloseTo(17.552217, 4);
  expect(Array.from(result.lineOfSight)).toEqual([1, 1, 1]);
  const vertical = computeTerrainRadioCoverage({
    ...input,
    settings: {receiverHeight: 20, effectiveEarthRadiusFactor: Infinity}
  });
  expect(vertical.receivedPower[0]).toBeCloseTo(50 - freeSpaceLoss(10, 1e9), 4);
  expect(vertical.receivedPower[1]).toBeCloseTo(50 - freeSpaceLoss(Math.sqrt(10_100), 1e9), 4);
});

it('separates one wedge from the two independent secondary chords in three-edge Deygout', () => {
  const wedge = computeTerrainRadioCoverage(strip([0, 20, 0]));
  // For the isolated wedge, theta = 2 atan(10/100) and each leg is sqrt(10100) m.
  expect(wedge.receivedPower[2]).toBeCloseTo(-52.560264, 4);
  expect(wedge.lineOfSight[2]).toBe(0);
  const input = strip([0, 0, 35, 0, 50, 0, 0, 30, 0]);
  // Eq. 27 using the three chords gives losses of 30.108149, 15.622849, and 22.269758 dB.
  const freeSpacePower = 50 - freeSpaceLoss(800, 1e9);
  const single = computeTerrainRadioCoverage({...input, diffractionMethod: 'single-knife-edge'});
  const multiple = computeTerrainRadioCoverage(input);
  expect(single.receivedPower[8]).toBeCloseTo(-70.617732, 4);
  expect(multiple.receivedPower[8]).toBeCloseTo(-108.51034, 4);
  const capped = computeTerrainRadioCoverage({...input, maximumProfileSamples: 1});
  expect(capped.receivedPower[8]).toBeCloseTo(single.receivedPower[8], 4);
  expect(capped.complete).toBe(0);
  const emptyProfile = computeTerrainRadioCoverage({...input, maximumProfileSamples: 0});
  expect(emptyProfile.receivedPower[8]).toBeCloseTo(freeSpacePower, 4);
  expect(emptyProfile.lineOfSight[8]).toBe(1);
});

it('applies curvature to the profile and excludes links beyond the declared distance range', () => {
  const input = strip(Array(9).fill(0), 5000);
  const curved = computeTerrainRadioCoverage({...input, settings: {receiverHeight: 10}});
  const flat = computeTerrainRadioCoverage(input);
  expect(curved.lineOfSight[8]).toBe(0);
  expect(flat.lineOfSight[8]).toBe(1);
  expect(curved.receivedPower[8]).toBeLessThan(flat.receivedPower[8] - 5);
  const far = computeTerrainRadioCoverage(strip([0, 0], 500_001));
  expect(far.complete).toBe(0);
  expect(far.receivedPower[1]).toBeNaN();
  expect(far.validity[1]).toBe(0);
  expect(far.bestServerIndex[1]).toBe(0xffffffff);
});

it('adds equal weak powers in linear units and publishes deterministic server ties', () => {
  const input = strip([0, 0, 0]);
  const repeated = {
    ...input,
    transmitterPositions: Float32Array.of(0, 0, 10, 0, 0, 10, 2, 0, 10),
    transmitterSignals: Float32Array.of(-900, 1e9, -900, 1e9, 20, 29e6)
  };
  const strongest = computeTerrainRadioCoverage(repeated);
  const sum = computeTerrainRadioCoverage({...repeated, aggregation: 'energetic-sum'});
  expect(Array.from(sum.bestServerIndex)).toEqual([0, 0, 0]);
  expect(Array.from(sum.validity)).toEqual([1, 1, 1]);
  expect(sum.complete).toBe(0);
  expect(sum.receivedPower[2] - strongest.receivedPower[2]).toBeCloseTo(10 * Math.log10(2), 3);
});

it('uses signed P.526 diffraction angles and slant edge distances on a sloping path', () => {
  const input = strip([0, 110, 200]);
  const result = computeTerrainRadioCoverage({
    ...input,
    diffractionMethod: 'single-knife-edge',
    transmitterPositions: Float32Array.of(0, 0, 0),
    settings: {...input.settings, receiverHeight: 0}
  });
  // atan(110/100) - atan(90/100) with legs sqrt(22100) and sqrt(18100) gives v = 2.174198.
  expect(result.receivedPower[2]).toBeCloseTo(-51.201956, 4);
  expect(result.lineOfSight[2]).toBe(0);
});

it('uses reciprocal Deygout subpaths when the two strongest edges tie', () => {
  const input = strip([0, 35, 50, 0, 0, 0, 50, 0, 0], 1000);
  const forward = computeTerrainRadioCoverage(input);
  const reverse = computeTerrainRadioCoverage({
    ...input,
    transmitterPositions: Float32Array.of(8, 0, 10)
  });
  expect(forward.receivedPower[8]).toBeCloseTo(reverse.receivedPower[0], 5);
});

it('keeps the 42-cell ramp geometrically clear while charging the grazing primary loss', () => {
  const input = strip(Array.from({length: 42}, (_, column) => column));
  const result = computeTerrainRadioCoverage({
    ...input,
    transmitterPositions: Float32Array.of(0, 0, 0),
    settings: {...input.settings, receiverHeight: 0}
  });
  expect(Array.from(result.lineOfSight)).toEqual(Array(42).fill(1));
  expect(result.receivedPower[41]).toBeCloseTo(-60.736747, 4);
});

it('applies the same loss formula to grazing and slightly clear secondary edges', () => {
  const grazing = computeTerrainRadioCoverage(strip([0, 0, 30, 0, 50, 0, 0, 0, 0], 1000));
  const below = computeTerrainRadioCoverage(strip([0, 0, 29, 0, 50, 0, 0, 0, 0], 1000));
  // The main ridge contributes the same loss. The leading subpath adds J(0) or J(-0.08164).
  expect(grazing.receivedPower[8]).toBeCloseTo(-86.765421, 4);
  expect(below.receivedPower[8]).toBeCloseTo(-86.063141, 4);
});
