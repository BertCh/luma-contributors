// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUTerrainSurfaceRunoff,
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  type GPUTerrainSurfaceRunoffProps,
  type GPUTerrainSurfaceRunoffSettings
} from '../../../src/gpu-terrain/surface-runoff';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeSurfaceRunoff,
  getRitterDepth,
  type RunoffOracleInput
} from './terrain-surface-runoff-oracle';

const BASE = {
  timeStep: 0.1,
  courantFactor: 0.5,
  rainfallRate: 0,
  manningRoughness: 0,
  infiltrationRate: 0,
  dryDepth: 1e-5,
  stepCount: 1
} as const;

function createRunoffProps(
  context: ReturnType<typeof createKernelAuditContext>,
  width = 2,
  height = 2,
  fixtureSuffix = ''
): GPUTerrainSurfaceRunoffProps {
  const grid = makeGPURasterMetadata({width, height});
  const count = width * height;
  const vector = () => context.view('float32', count);
  const persistent = (name: string, length: number) =>
    context.graph.createDataView(
      context.graph.importBuffer({
        id: `${name}-state${fixtureSuffix}`,
        byteLength: 4 * length,
        usage: Buffer.STORAGE
      }),
      {format: 'float32', length}
    );
  const scalar = () => context.view('float32', 1);
  const word = () => context.view('uint32', 1);
  return {
    id: 'runoff-fixture',
    grid,
    elevation: makeGPURasterBand(vector(), grid),
    parameters: context.view('float32', GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH),
    stepCount: 2,
    state: {
      depth: persistent('depth', count),
      depthRemainder: persistent('remainder', count),
      maximumDepth: persistent('max-depth', count),
      faceDischarge: persistent('discharge', getGPUTerrainSurfaceRunoffFaceCount(width, height))
    },
    output: {
      velocityMagnitude: vector(),
      validity: context.view('uint32', count),
      status: {
        complete: word(),
        approximation: word(),
        iterationCount: word(),
        validity: word(),
        cflExceeded: word(),
        simulatedTime: scalar(),
        lastTimeStep: scalar(),
        massBalance: {
          initialStorage: scalar(),
          rainIn: scalar(),
          infiltrationLoss: scalar(),
          outflow: scalar(),
          stored: scalar(),
          residual: scalar()
        }
      }
    }
  };
}

it('rejects invalid shapes, modes, buffer layouts and aliased state at construction', () => {
  const context = createKernelAuditContext('runoff-validation');
  try {
    const build = () => createRunoffProps(context);
    const baseline = build();
    const wrongFormat = context.view('uint32', 4) as unknown as GraphDataView<'float32'>;
    const short = context.view('float32', 1);
    const check = (props: GPUTerrainSurfaceRunoffProps, rule: RegExp) => {
      expect(() => new GPUTerrainSurfaceRunoff(props)).toThrow(rule);
    };
    check({...baseline, grid: {...baseline.grid, width: 0}}, /^runoff-fixture grid.width .*1/);
    check(
      {...baseline, grid: {...baseline.grid, height: 1.5}},
      /^runoff-fixture grid.height .*integer/
    );
    check(
      {...baseline, grid: {...baseline.grid, width: GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_CELL_COUNT}},
      /^runoff-fixture grid cell count .*16777216/
    );
    check(
      {...baseline, grid: {...baseline.grid, affine: [1, 0, 0, 0, -1, NaN]}},
      /^runoff-fixture grid affine .*six finite/
    );
    check(
      {...baseline, grid: {...baseline.grid, affine: [0, 0, 0, 0, -1, 0]}},
      /^runoff-fixture grid.affine .*positive and finite/
    );
    check(
      {...baseline, grid: {...baseline.grid, affine: [1, 0.25, 0, 0, -1, 0]}},
      /^runoff-fixture grid.affine .*orthogonal/
    );
    check(
      {
        ...baseline,
        grid: {...baseline.grid, affine: [0, 1, 0, 1, 0, 0]},
        cellSizeMode: 'geographic'
      },
      /^runoff-fixture geographic cell sizes need an axis-aligned grid/
    );
    check(
      {
        ...baseline,
        grid: {...baseline.grid, affine: [1, 0, 0, 0, -1, 91]},
        cellSizeMode: 'geographic'
      },
      /^runoff-fixture grid.affine geographic row edges .*\[-90, 90\]/
    );
    check({...baseline, cellSizeMode: 'screen' as never}, /^runoff-fixture cellSizeMode .*uniform/);
    check({...baseline, boundary: 'wrap' as never}, /^runoff-fixture boundary .*closed or open/);
    check(
      {...baseline, timeStepping: 'implicit' as never},
      /^runoff-fixture timeStepping .*adaptive or fixed/
    );
    check({...baseline, stepCount: -1}, /^runoff-fixture stepCount .*0/);
    check(
      {...baseline, stepCount: GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT + 1},
      /^runoff-fixture stepCount .*256/
    );
    check({...baseline, parameters: short}, /^runoff-fixture parameters must have 10 rows/);
    check(
      {...baseline, state: {...baseline.state, faceDischarge: short}},
      /^runoff-fixture state.faceDischarge must have 12 rows/
    );
    check(
      {...baseline, state: {...baseline.state, depth: wrongFormat}},
      /^runoff-fixture state.depth .*packed.*float32/
    );
    check(
      {...baseline, rainfall: {...baseline.elevation, validity: context.view('uint32', 2)}},
      /^runoff-fixture rainfall.validity must have 4 rows/
    );
    check(
      {...baseline, roughness: {...baseline.elevation, scale: Infinity}},
      /^runoff-fixture roughness scale and offset must be finite/
    );
    check(
      {...baseline, infiltration: {...baseline.elevation, id: ''}},
      /^runoff-fixture infiltration band requires an identifier/
    );
    check(
      {
        ...baseline,
        rainfall: {id: 'short-band', format: 'float32', storage: {kind: 'buffer', values: short}}
      },
      /^runoff-fixture rainfall values must cover the raster grid/
    );
    check(
      {...baseline, output: {...baseline.output, validity: context.view('uint32', 2)}},
      /^runoff-fixture output.validity must have 4 rows/
    );
    for (const [port, length] of [
      ['depth', 4],
      ['depthRemainder', 4],
      ['maximumDepth', 4],
      ['faceDischarge', 12]
    ] as const) {
      check(
        {...baseline, state: {...baseline.state, [port]: context.view('float32', length)}},
        new RegExp(`^runoff-fixture state\.${port} must use a persistent .* graph buffer`)
      );
    }
    check(
      {
        ...baseline,
        elevation: {
          id: 'oversized',
          format: 'float32',
          storage: {kind: 'buffer', values: context.view('float32', 5)}
        }
      },
      /^runoff-fixture elevation.storage.values must have 4 rows/
    );
    check(
      {...baseline, elevation: {...baseline.elevation, scale: 1e50}},
      /^runoff-fixture elevation.scale must be a finite number/
    );
    check(
      {...baseline, elevation: {...baseline.elevation, offset: -1e50}},
      /^runoff-fixture elevation.offset must be a finite number/
    );
    check(
      {
        ...baseline,
        elevation: {
          id: 'integer-elevation',
          format: 'uint32',
          noDataValue: 4294967296,
          storage: {kind: 'buffer', values: context.view('uint32', 4)}
        }
      },
      /^runoff-fixture elevation .*nodata must fit in uint32/
    );
    const surplusStatus = {...baseline.output.status, converged: context.view('uint32', 1)};
    check(
      {...baseline, output: {...baseline.output, status: surplusStatus}},
      /^runoff-fixture output.status must contain only supported/
    );
    const surplusMass = {...baseline.output.status.massBalance, depth: short};
    check(
      {
        ...baseline,
        output: {...baseline.output, status: {...baseline.output.status, massBalance: surplusMass}}
      },
      /^runoff-fixture output.status.massBalance must contain only supported/
    );
    check(
      {
        ...baseline,
        output: {
          ...baseline.output,
          status: {...baseline.output.status, lastTimeStep: baseline.state.depth}
        }
      },
      /^runoff-fixture output.status.lastTimeStep must have 1 rows/
    );
    check(
      {...baseline, state: {...baseline.state, maximumDepth: baseline.state.depth}},
      /^runoff-fixture state.maximumDepth must use a distinct physical buffer; conflicts with state.depth/
    );
    check(
      {...baseline, elevation: makeGPURasterBand(baseline.state.depth, baseline.grid)},
      /^runoff-fixture state.depth must use a distinct physical buffer; conflicts with elevation.storage.values/
    );
  } finally {
    context.device.destroy();
  }
});

it('packs non-square grid geometry and rejects unrepresentable physical parameters', () => {
  const grid = makeGPURasterMetadata({width: 3, height: 2, cellSize: [5, 2], origin: [50, 60]});
  const values = getGPUTerrainSurfaceRunoffParameterValues(
    {rainfallRate: 0.25, timeStep: 2, courantFactor: 1},
    grid
  );
  expect([...values]).toEqual([5, 2, 60, 56, 0.25, Math.fround(0.03), 0, 2, 1, Math.fround(1e-5)]);
  expect(getGPUTerrainSurfaceRunoffFaceCount(3, 2)).toBe(17);
  for (const [key, value] of [
    ['timeStep', Number.MIN_VALUE],
    ['courantFactor', 0],
    ['courantFactor', 1.01],
    ['rainfallRate', -1],
    ['dryDepth', Infinity],
    ['manningRoughness', -1],
    ['infiltrationRate', 1e50]
  ] as const satisfies readonly (readonly [keyof GPUTerrainSurfaceRunoffSettings, number])[]) {
    expect(() => getGPUTerrainSurfaceRunoffParameterValues({[key]: value}, grid)).toThrow(
      new RegExp(`^GPUTerrainSurfaceRunoff ${key} .* (?:positive|finite)`)
    );
  }
});

it('snapshots shape and nested ports, gates trial and reduction passes, and parses maximal-route WGSL', () => {
  const context = createKernelAuditContext('runoff-kernels');
  try {
    const props = createRunoffProps(context, 257, 2);
    const outputVelocity = props.output.velocityMagnitude;
    const residual = props.output.status.massBalance.residual;
    props.elevation.validity = context.view('uint32', 514);
    props.rainfall = props.elevation;
    props.roughness = props.elevation;
    props.infiltration = props.elevation;
    props.boundary = 'open';
    props.timeStepping = 'fixed';
    props.cellSizeMode = 'geographic';
    const contributor = new GPUTerrainSurfaceRunoff(props);
    props.grid.width = 7;
    props.stepCount = 5;
    props.output.status.massBalance.residual = context.view('float32', 1);
    props.output.velocityMagnitude = context.view('float32', 514);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.size).toBe(nodes.length);
    expect(sources.get('runoff-fixture-step-1-candidate-faces')).toContain(
      'const WIDTH: u32 = 257u;'
    );
    expect(sources.get('runoff-fixture-step-1-select-duration')).toContain(
      'if (requested > bound)'
    );
    expect(sources.get('runoff-fixture-step-1-accept')).toContain(
      'dispatch[dispatchOffset + 0u] = 0u;'
    );
    expect(nodes.some(node => node.id.includes('step-2-'))).toBe(false);
    const trialNodes = nodes.filter(node =>
      /step-0-(maximum-depth|numerical-check|commit|candidate-faces|sum-)/.test(node.id)
    );
    expect(trialNodes).toHaveLength(24);
    expect(
      trialNodes.every(
        node =>
          node.type === 'compute' &&
          node.condition?.source === 'gpu' &&
          node.condition.mode === 'indirect'
      )
    ).toBe(true);
    const acceptIndex = nodes.findIndex(node => node.id.endsWith('step-0-accept'));
    for (const node of trialNodes.filter(node => node.id.includes('step-0-sum-'))) {
      expect(nodes.indexOf(node)).toBeLessThan(acceptIndex);
    }
    for (const node of trialNodes.filter(node => node.id.includes('step-0-commit'))) {
      expect(nodes.indexOf(node)).toBeGreaterThan(acceptIndex);
    }
    expect(
      nodes
        .find(node => node.id.endsWith('publish-velocity'))!
        .resources?.some(resource => 'buffer' in resource && resource.buffer === outputVelocity)
    ).toBe(true);
    expect(
      nodes
        .filter(node => node.id.includes('sum-residual'))
        .some(node =>
          node.resources?.some(resource => 'buffer' in resource && resource.buffer === residual)
        )
    ).toBe(true);
    for (const {id, source} of sources.configurations)
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
  } finally {
    context.device.destroy();
  }
});

it('reports binding caps before declaring any scratch or compute nodes', () => {
  const context = createKernelAuditContext('runoff-bindings');
  try {
    const contributor = new GPUTerrainSurfaceRunoff(createRunoffProps(context, 10, 10));
    Object.defineProperty(context.device, 'limits', {
      value: {...context.device.limits, maxStorageBufferBindingSize: 1024}
    });
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      /^runoff-fixture cell budgets, ledger and forcing planes needs 3200 bytes in one binding \(limit 1024\)/
    );
  } finally {
    context.device.destroy();
  }
});

it('rejects unsupported inherited status and mass balance fields without reading their getters', () => {
  const context = createKernelAuditContext('runoff-inherited-ports');
  try {
    const props = createRunoffProps(context);
    const status = props.output.status;
    const get = () => {
      throw new Error('read unsupported property');
    };
    const statusPrototype = Object.defineProperty({}, 'converged', {get});
    const unsupportedStatus = Object.assign(Object.create(statusPrototype), status);
    expect(
      () =>
        new GPUTerrainSurfaceRunoff({
          ...props,
          output: {...props.output, status: unsupportedStatus}
        })
    ).toThrow(/^runoff-fixture output.status must contain only supported/);

    const massPrototype = Object.defineProperty({}, 'depth', {get});
    const massBalance = Object.assign(Object.create(massPrototype), status.massBalance);
    expect(
      () =>
        new GPUTerrainSurfaceRunoff({
          ...props,
          output: {...props.output, status: {...status, massBalance}}
        })
    ).toThrow(/^runoff-fixture output.status.massBalance must contain only supported/);
  } finally {
    context.device.destroy();
  }
});

it('preflights the raster dispatch before declaring scratch so the same ID can be retried', () => {
  const context = createKernelAuditContext('runoff-wide-dispatch');
  try {
    const width = context.device.limits.maxComputeWorkgroupsPerDimension * 8 + 1;
    const wide = new GPUTerrainSurfaceRunoff(createRunoffProps(context, width, 1));
    const smaller = new GPUTerrainSurfaceRunoff(createRunoffProps(context, 2, 1, '-small'));
    const before = getAuditResourceCounts(context);
    for (let attempt = 0; attempt < 2; attempt++) {
      expect(() => wide.getCommandNodes(context.graph)).toThrow(/dem-elevation.*dispatch limits/);
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
    expect(smaller.getCommandNodes(context.graph).length).toBeGreaterThan(0);
  } finally {
    context.device.destroy();
  }
});

it('preflights optional buffer converters before registering an integer DEM route', () => {
  const context = createKernelAuditContext('runoff-optional-converter');
  try {
    const props = createRunoffProps(context);
    props.rainfall = props.elevation;
    props.elevation = makeGPURasterBand(context.view('sint32', 4), props.grid, {
      noDataValue: -2147483648,
      scale: -1
    });
    const contributor = new GPUTerrainSurfaceRunoff(props);
    const originalLimits = context.device.limits;
    Object.defineProperty(context.device, 'limits', {
      value: {...originalLimits, maxComputeWorkgroupStorageSize: 511}
    });
    const before = getAuditResourceCounts(context);
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      /rainfall-elevation.*workgroup storage limit/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.defineProperty(context.device, 'limits', {value: originalLimits});
    const sources = getParsedKernelSources(contributor.getCommandNodes(context.graph));
    expect(sources.get('runoff-fixture-initialize-cells')).toContain(
      'rawSample != (-2147483647i - 1i)'
    );
    expect(sources.get('runoff-fixture-step-0-candidate-faces')).toContain(
      'max(firstBed, secondBed) - min(firstBed, secondBed)'
    );
  } finally {
    context.device.destroy();
  }
});

it('gathers an integer DEM texture without converting samples to float32', () => {
  const context = createKernelAuditContext('runoff-integer-texture');
  try {
    const props = createRunoffProps(context);
    const view = context.graph.createTextureView(context.texture('r32uint', 2, 2));
    props.elevation = {
      id: 'integer-dem',
      format: 'uint32',
      storage: {kind: 'texture', view},
      offset: -16777216,
      noDataValue: 0xffffffff
    };
    const sources = getParsedKernelSources(
      new GPUTerrainSurfaceRunoff(props).getCommandNodes(context.graph)
    );
    const gather = sources.get('runoff-fixture-dem-elevation');
    expect(gather).toContain('outputValues: array<u32>');
    expect(gather).toContain('rawSample != 4294967295u');
    expect(sources.get('runoff-fixture-initialize-cells')).toContain('sourceValues: array<u32>');
  } finally {
    context.device.destroy();
  }
});

it('keeps a lake over a variable bed exactly at rest and retains its history', () => {
  const result = computeSurfaceRunoff({
    ...BASE,
    width: 4,
    height: 1,
    spacing: [[2, 3]],
    elevation: [0, 1, 2, NaN],
    depth: [2, 1, 0, 9],
    maximumDepth: [3, 0, 0, 9],
    stepCount: 10
  });
  expect(result.depth).toEqual([2, 1, 0, 0]);
  expect(result.maximumDepth).toEqual([3, 1, 0, 0]);
  expect(result.faceDischarge.every(value => value === 0)).toBe(true);
  expect(result.velocityMagnitude).toEqual([0, 0, 0, 0]);
  expect(result.validity).toEqual([1, 1, 1, 0]);
  expect(result.massBalance).toEqual({
    initialStorage: 18,
    rainIn: 0,
    infiltrationLoss: 0,
    outflow: 0,
    stored: 18,
    residual: 0
  });
});

it('uses the rectangular face width and Manning drag on the stored face momentum', () => {
  const input: RunoffOracleInput = {
    ...BASE,
    width: 2,
    height: 1,
    spacing: [[2, 3]],
    elevation: [0, 0],
    depth: [1, 1],
    manningRoughness: 0.1,
    faceDischarge: [0, 3, 0, 0, 0, 0, 0]
  };
  const result = computeSurfaceRunoff(input);
  const expectedDischarge = 3 / (1 + 9.81 * 0.1 * 0.1 ** 2);
  expect(result.faceDischarge[1]).toBeCloseTo(expectedDischarge, 10);
  expect(result.depth[0]).toBeCloseTo(1 - (expectedDischarge * 0.1) / 6, 10);
  expect(result.depth[1]).toBeCloseTo(1 + (expectedDischarge * 0.1) / 6, 10);
  expect(result.massBalance.residual).toBeCloseTo(0, 12);
});

it('limits four competing drains to the donor volume while preserving their signs', () => {
  const result = computeSurfaceRunoff({
    ...BASE,
    width: 1,
    height: 1,
    spacing: [[1, 1]],
    elevation: [0],
    depth: [1],
    open: true,
    faceDischarge: [-10, 10, -10, 10]
  });
  expect(result.depth[0]).toBeCloseTo(0, 12);
  expect(result.maximumDepth[0]).toBe(1);
  result.faceDischarge.forEach((value, index) =>
    expect(value).toBeCloseTo(index % 2 ? 2.5 : -2.5, 12)
  );
  expect(result.massBalance.outflow).toBeCloseTo(1, 12);
  expect(result.massBalance.residual).toBeCloseTo(0, 12);
});

it('counts gross rain and caps infiltration at available water, excluding masked cells', () => {
  const result = computeSurfaceRunoff({
    ...BASE,
    width: 3,
    height: 1,
    spacing: [[2, 3]],
    elevation: [2, 5, 0],
    mask: [1, 1, 0],
    depth: [0, 0, 4],
    rainfallRate: 2,
    rain: [1, -5, 10],
    infiltrationRate: 0.5,
    infiltration: [20, NaN, 0]
  });
  expect(result.massBalance.rainIn).toBeCloseTo(1.8, 12);
  expect(result.massBalance.infiltrationLoss).toBeCloseTo(0.9, 12);
  expect(result.massBalance.stored).toBeCloseTo(0.9, 12);
  expect(result.massBalance.residual).toBeCloseTo(0, 12);
  expect(result.depth).toEqual([0, 0.15000000000000002, 0]);
});

it('rejects a fixed step after wetting raises the CFL depth and clips the adaptive step', () => {
  const input: RunoffOracleInput = {
    ...BASE,
    width: 1,
    height: 1,
    spacing: [[1, 2]],
    elevation: [3],
    depth: [0],
    rainfallRate: 2,
    timeStep: 0.5,
    stepCount: 2
  };
  const fixed = computeSurfaceRunoff({...input, fixed: true});
  expect(fixed.depth).toEqual([1]);
  expect(fixed.iterationCount).toBe(1);
  expect(fixed.cflExceeded).toBe(1);
  expect(fixed.lastTimeStep).toBe(0.5);
  const adaptive = computeSurfaceRunoff(input);
  expect(adaptive.iterationCount).toBe(2);
  expect(adaptive.lastTimeStep).toBeCloseTo(0.5 / Math.sqrt(9.81 * (1 + 1 / 4)), 12);
  expect(adaptive.depth[0]).toBeCloseTo(1 + 2 * adaptive.lastTimeStep, 12);
});

it('spreads a flat-bed dam break into the Ritter rarefaction shape within the local-inertial approximation', () => {
  const width = 160;
  const cellSize = 0.25;
  const result = computeSurfaceRunoff({
    ...BASE,
    width,
    height: 1,
    spacing: [[cellSize, 1]],
    elevation: new Array<number>(width).fill(0),
    depth: Array.from({length: width}, (_, column) => (column < width / 2 ? 1 : 0)),
    timeStep: 0.02,
    stepCount: 100
  });
  expect(result.depth[0]).toBeCloseTo(1, 10);
  expect(result.depth[width - 1]).toBe(0);
  expect(result.depth[width / 2 + 7]).toBeGreaterThan(0.1);
  expect(result.depth[width / 2 - 32]).toBeGreaterThan(result.depth[width / 2 + 7]);
  // Compare the full dry-bed fan, from -sqrt(g*h)*t to 2*sqrt(g*h)*t. The approximation
  // should outperform leaving the dam intact, even though local-inertial fronts are slower.
  let profileError = 0;
  let intactDamError = 0;
  let sampleCount = 0;
  const waveDistance = Math.sqrt(9.81) * result.simulatedTime;
  result.depth.forEach((value, column) => {
    const position = (column + 0.5 - width / 2) * cellSize;
    if (position < -waveDistance || position > 2 * waveDistance) return;
    const analytical = getRitterDepth(position, result.simulatedTime, 1);
    profileError += Math.abs(value - analytical);
    intactDamError += Math.abs(Number(position < 0) - analytical);
    sampleCount++;
  });
  expect(profileError / sampleCount).toBeLessThan(0.16);
  expect(profileError).toBeLessThan(0.8 * intactDamError);
  expect(result.massBalance.residual).toBeCloseTo(0, 10);
});

it('uses the two-axis CFL limit for shallow checkerboard perturbations', () => {
  const width = 16;
  const height = 16;
  const input: RunoffOracleInput = {
    ...BASE,
    width,
    height,
    spacing: Array.from({length: height}, () => [1, 1]),
    elevation: new Array<number>(width * height).fill(0),
    courantFactor: 1,
    timeStep: 0.3,
    depth: Array.from({length: width * height}, (_, cell) =>
      (Math.floor(cell / width) + (cell % width)) % 2 === 0 ? 1.0001 : 0.9999
    )
  };
  const fixed = computeSurfaceRunoff({...input, fixed: true});
  expect(fixed.iterationCount).toBe(0);
  expect(fixed.cflExceeded).toBe(1);
  expect(fixed.depth).toEqual(input.depth);
  const adaptive = computeSurfaceRunoff(input);
  expect(adaptive.iterationCount).toBe(1);
  expect(adaptive.lastTimeStep).toBeCloseTo(1 / Math.sqrt(2 * 9.81 * 1.0001), 12);
});
