// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTerrainHydraulicErosion,
  type GPUTerrainHydraulicErosionProps
} from '../../../src/gpu-terrain/hydraulic-erosion/gpu-terrain-hydraulic-erosion';
import {
  getGPUTerrainHydraulicErosionParameterValues,
  GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH,
  type GPUTerrainHydraulicErosionSettings
} from '../../../src/gpu-terrain/hydraulic-erosion/terrain-hydraulic-erosion-parameters';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createOutputBuffer,
  getParsedKernelSources,
  getStorageBindingCount,
  readUint32
} from '../../utils/gpu-contributor-test-utils';
import {
  computeHydraulicErosion,
  DIAGONAL_REMAP_INPUT,
  EROSION_TEST_SETTINGS,
  SMALL_CAPACITY_INPUT,
  SMALL_INFLOW_INPUT,
  SYMMETRIC_DRAIN_INPUT
} from './hydraulic-erosion-oracle';

function makeProps(
  context: KernelAuditContext,
  width = 2,
  height = 2
): GPUTerrainHydraulicErosionProps {
  const grid = makeGPURasterMetadata({width, height});
  const count = width * height;
  const scalar = () => context.view('float32', 1);
  const word = () => context.view('uint32', 1);
  return {
    id: 'erosion-fixture',
    grid,
    parameters: context.view('float32', GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH),
    stepCount: 2,
    output: {
      elevation: makeGPURasterBand(context.view('float32', count), grid, {
        validity: context.view('uint32', count)
      }),
      waterDepth: context.view('float32', count),
      sediment: context.view('float32', count),
      outflowFlux: context.view('float32', 4 * count),
      velocity: context.view('float32', 2 * count),
      status: {
        complete: word(),
        approximation: word(),
        iterationCount: word(),
        validity: word(),
        massBalanceExceeded: word(),
        massBalance: {
          initialMaterial: scalar(),
          storedMaterial: scalar(),
          outflow: scalar(),
          residual: scalar()
        }
      }
    }
  };
}

it('refuses malformed compile-time inputs and caller destinations with named limits', () => {
  const context = createKernelAuditContext('erosion-validation');
  try {
    const props = makeProps(context);
    const {grid, output} = props;
    const {status, elevation} = output;
    const check = (replacement: Partial<GPUTerrainHydraulicErosionProps>, message: RegExp) =>
      expect(() => new GPUTerrainHydraulicErosion({...props, ...replacement})).toThrow(message);
    const checkOutput = (replacement: Partial<typeof output>, message: RegExp) =>
      check({output: {...output, ...replacement}}, message);
    const checkBand = (replacement: Partial<typeof elevation>, message: RegExp) =>
      checkOutput({elevation: {...elevation, ...replacement}}, message);
    const checkStatus = (replacement: Partial<typeof status>, message: RegExp) =>
      checkOutput({status: {...status, ...replacement}}, message);
    check({grid: undefined as never}, /^erosion-fixture grid must supply raster metadata/);
    check({grid: {...grid, width: 0}}, /^erosion-fixture grid.width .*1/);
    check({grid: {...grid, height: 1.25}}, /^erosion-fixture grid.height .*integer/);
    check(
      {grid: {...grid, width: GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_CELL_COUNT}},
      /^erosion-fixture grid cell count .*4194304/
    );
    check(
      {grid: {...grid, affine: [1, 0, 0, 0, -1, NaN]}},
      /^erosion-fixture grid affine must be six finite values/
    );
    check(
      {grid: {...grid, affine: [0, 0, 0, 0, -1, 0]}},
      /^erosion-fixture grid.affine .*positive and finite/
    );
    check(
      {grid: {...grid, affine: [1, 0.25, 0, 0, -1, 0]}},
      /^erosion-fixture grid.affine .*orthogonal/
    );
    check(
      {grid: {...grid, affine: [1e-7, 0, 0, 0, -1, 0]}},
      /^erosion-fixture grid.affine column spacing .*finite number/
    );
    check(
      {grid: {...grid, affine: [1, 0, 0, 0, -1e11, 0]}},
      /^erosion-fixture grid.affine row spacing .*10000000000/
    );
    check(
      {grid: {...grid, affine: [0, 1, 0, 1, 0, 0]}, cellSizeMode: 'geographic'},
      /^erosion-fixture geographic cell sizes need an axis-aligned grid/
    );
    check(
      {grid: {...grid, affine: [1, 0, 0, 0, -1, 91]}, cellSizeMode: 'geographic'},
      /^erosion-fixture grid.affine geographic row edges .*90/
    );
    check(
      {grid: {...grid, pixelInterpretation: 'unknown' as never}},
      /^erosion-fixture grid.pixelInterpretation must be area or point/
    );
    check({cellSizeMode: 'screen' as never}, /^erosion-fixture cellSizeMode .*uniform/);
    check({boundary: 'wrap' as never}, /^erosion-fixture boundary must be closed or open/);
    check({thermalErosion: 1 as never}, /^erosion-fixture thermalErosion must be boolean/);
    check({stepCount: -1}, /^erosion-fixture stepCount .*0/);
    check(
      {stepCount: GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT + 1},
      /^erosion-fixture stepCount .*128/
    );
    check(
      {parameters: context.view('float32', 14)},
      /^erosion-fixture parameters must have 15 rows/
    );
    check(
      {parameters: context.view('uint32', 15) as never},
      /^erosion-fixture parameters .*packed.*float32/
    );
    check(
      {output: undefined as never},
      /^erosion-fixture output must supply mutable state views and status/
    );
    checkOutput(
      {elevation: undefined as never},
      /^erosion-fixture output.elevation must supply a float32 raster band/
    );
    checkBand({id: ''}, /^erosion-fixture output.elevation band id must be nonempty/);
    checkBand(
      {format: 'uint32' as never},
      /^erosion-fixture output.elevation must have float32 buffer storage/
    );
    checkBand({scale: 2}, /^erosion-fixture output.elevation scale must be 1 and offset must be 0/);
    checkBand(
      {noDataValue: -9999},
      /^erosion-fixture output.elevation noDataValue must be omitted or NaN/
    );
    checkBand(
      {validity: context.view('uint32', 3)},
      /^erosion-fixture output.elevation.validity must have 4 rows/
    );
    checkOutput(
      {outflowFlux: context.view('float32', 4)},
      /^erosion-fixture output.outflowFlux must have 16 rows/
    );
    checkOutput(
      {velocity: context.view('float32', 4)},
      /^erosion-fixture output.velocity must have 8 rows/
    );
    checkOutput(
      {sediment: output.waterDepth},
      /^erosion-fixture output.sediment must use a distinct physical buffer; conflicts with output.waterDepth/
    );
    checkOutput(
      {status: undefined as never},
      /^erosion-fixture output.status must supply erosion status views/
    );
    checkOutput(
      {status: {...status, overflow: status.complete} as typeof status},
      /^erosion-fixture output.status must contain only supported/
    );
    checkStatus(
      {complete: context.view('float32', 1) as never},
      /^erosion-fixture output.status.complete .*packed.*uint32/
    );
    checkStatus(
      {massBalance: undefined as never},
      /^erosion-fixture output.status.massBalance must supply material volume views/
    );
    checkStatus(
      {
        massBalance: {
          ...status.massBalance,
          waterLoss: status.massBalance.outflow
        } as typeof status.massBalance
      },
      /^erosion-fixture output.status.massBalance must contain only supported/
    );
    checkStatus(
      {massBalance: {...status.massBalance, residual: context.view('float32', 2)}},
      /^erosion-fixture output.status.massBalance.residual must have 1 rows/
    );
  } finally {
    context.device.destroy();
  }
});

it('packs anisotropic geometry and bounds every numeric control in float32', () => {
  const grid = makeGPURasterMetadata({width: 2, height: 3, cellSize: [5, 2], origin: [8, 60]});
  const values = getGPUTerrainHydraulicErosionParameterValues(
    {timeStep: 0.125, rainfallRate: 0.25, sedimentCapacity: 2, talusAngle: 40},
    grid
  );
  expect([...values]).toEqual([
    5,
    2,
    60,
    54,
    0.125,
    0.25,
    1,
    2,
    1,
    1,
    Math.fround(0.01),
    Math.fround(1e-5),
    40,
    1,
    Math.fround(0.001)
  ]);
  for (const [name, value] of [
    ['timeStep', 0],
    ['rainfallRate', -1],
    ['pipeArea', Infinity],
    ['sedimentCapacity', 1001],
    ['dissolutionRate', -1],
    ['depositionRate', NaN],
    ['evaporationRate', 1001],
    ['dryDepth', Number.MIN_VALUE],
    ['talusAngle', 90],
    ['thermalRate', 1001],
    ['massTolerance', -1]
  ] as const satisfies readonly (readonly [keyof GPUTerrainHydraulicErosionSettings, number])[]) {
    expect(() => getGPUTerrainHydraulicErosionParameterValues({[name]: value}, grid)).toThrow(
      new RegExp(`^GPUTerrainHydraulicErosion ${name} must be a finite number in`)
    );
  }
});

it('snapshots the graph shape and ports and parses the gated thermal and open-boundary WGSL route', () => {
  const context = createKernelAuditContext('erosion-kernels');
  try {
    const props = makeProps(context, 257, 2);
    props.boundary = 'open';
    props.thermalErosion = true;
    props.cellSizeMode = 'geographic';
    const originalVelocity = props.output.velocity;
    const originalResidual = props.output.status.massBalance.residual;
    const contributor = new GPUTerrainHydraulicErosion(props);
    props.grid.width = 7;
    props.stepCount = 0;
    props.thermalErosion = false;
    props.boundary = 'closed';
    props.output.velocity = context.view('float32', 2 * 514);
    props.output.status.massBalance.residual = context.view('float32', 1);
    const nodes = contributor.getCommandNodes(context.graph);
    const sources = getParsedKernelSources(nodes);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(sources.size).toBe(nodes.length);
    expect(sources.get('erosion-fixture-step-1-virtual-pipes')).toContain(
      'const GRID_WIDTH: u32 = 257u;'
    );
    expect(sources.get('erosion-fixture-step-1-virtual-pipes')).toContain(
      'neighbor == GRID_NONE || isActive(neighbor)'
    );
    expect(sources.get('erosion-fixture-step-1-accept')).toContain(
      'dispatch[dispatchOffset + 0u] = 0u;'
    );
    expect(sources.get('erosion-fixture-step-1-validate-trial')).toMatch(
      /\bfn isFiniteValue\(value: f32\) -> bool/
    );
    expect(sources.has('erosion-fixture-step-1-thermal-gather')).toBe(true);
    expect(sources.get('erosion-fixture-accumulate-material')).toContain('multiplyUint32Wide');
    expect(sources.get('erosion-fixture-publish-material')).toContain(
      'combineMaterial(stored, initial, true)'
    );
    expect(nodes.some(node => node.id.includes('-sum-'))).toBe(false);
    const steps = nodes.filter(node => node.id.includes('-step-'));
    expect(steps).toHaveLength(24);
    for (const node of steps.filter(node => !node.id.endsWith('-accept'))) {
      expect(
        node.type === 'compute' &&
          node.condition?.source === 'gpu' &&
          node.condition.mode === 'indirect'
      ).toBe(true);
    }
    expect(
      nodes
        .find(node => node.id.endsWith('step-0-commit-flow'))
        ?.resources?.some(resource => 'buffer' in resource && resource.buffer === originalVelocity)
    ).toBe(true);
    expect(
      nodes
        .find(node => node.id.endsWith('publish-material'))
        ?.resources?.some(resource => 'buffer' in resource && resource.buffer === originalResidual)
    ).toBe(true);
    for (const {id, source, constants} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    context.device.destroy();
  }
});

it('checks graph ownership and thermal scratch bounds before creating resources', () => {
  const context = createKernelAuditContext('erosion-bindings');
  const other = createKernelAuditContext('erosion-foreign');
  try {
    const props = makeProps(context, 10, 10);
    const before = getAuditResourceCounts(context);
    const wrongGraph = new GPUTerrainHydraulicErosion({
      ...props,
      parameters: other.view('float32', GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH)
    });
    expect(() => wrongGraph.getCommandNodes(context.graph)).toThrow(
      /^erosion-fixture views must belong to the target graph/
    );
    Object.defineProperty(context.device, 'limits', {
      value: {...context.device.limits, maxStorageBufferBindingSize: 2048}
    });
    const hydraulicOnly = new GPUTerrainHydraulicErosion(props);
    expect(() => hydraulicOnly.getCommandNodes(context.graph)).toThrow(
      /^erosion-fixture erosion hydraulic trial needs 3200 bytes in one binding/
    );
    const withThermal = new GPUTerrainHydraulicErosion({...props, thermalErosion: true});
    expect(() => withThermal.getCommandNodes(context.graph)).toThrow(
      /^erosion-fixture erosion thermal transfers needs 3200 bytes in one binding \(limit 2048\)/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
    other.device.destroy();
  }
});

it('keeps flat dry terrain at rest and applies rainfall before evaporation', () => {
  const flat = {
    ...EROSION_TEST_SETTINGS,
    width: 2,
    height: 1,
    spacing: () => [1, 1] as const,
    elevation: [3, 3],
    waterDepth: [0, 0],
    sediment: [0, 0]
  };
  const dry = computeHydraulicErosion(flat);
  expect(dry.elevation).toEqual([3, 3]);
  expect(dry.waterDepth).toEqual([0, 0]);
  expect(dry.sediment).toEqual([0, 0]);
  expect(dry.outflowFlux).toEqual(Array<number>(8).fill(0));
  const rain = computeHydraulicErosion({
    ...flat,
    timeStep: 0.25,
    rainfallRate: 0.5,
    evaporationRate: 0.1
  });
  expect(rain.waterDepth).toEqual([0.121875, 0.121875]);
  expect(rain.elevation).toEqual(flat.elevation);
});

it('limits donor water, moves the sediment downhill, and accounts for symmetric exterior loss', () => {
  const input = {
    ...EROSION_TEST_SETTINGS,
    width: 2,
    height: 1,
    spacing: () => [1, 1] as const,
    elevation: [1, 0],
    waterDepth: [0.1, 0],
    sediment: [0.3, 0]
  };
  const closed = computeHydraulicErosion(input);
  expect(closed.waterDepth).toEqual([0, 0.1]);
  expect(closed.outflowFlux).toEqual([0.2, 0, 0, 0, 0, 0, 0, 0]);
  expect(closed.sediment).toEqual([0, 0.3]);
  expect(closed.massBalance).toEqual({
    initialMaterial: 1.3,
    storedMaterial: 1.3,
    outflow: 0,
    residual: 0
  });

  const open = computeHydraulicErosion({
    ...input,
    width: 1,
    elevation: [1],
    waterDepth: [0.1],
    sediment: [0.3],
    boundary: 'open'
  });
  expect(open.waterDepth[0]).toBeCloseTo(0, 12);
  expect(open.waterOutflow).toBeCloseTo(0.1, 12);
  expect(open.velocity).toEqual([0, 0]);
  expect(open.sediment[0]).toBeCloseTo(0, 12);
  expect(open.massBalance.outflow).toBeCloseTo(0.3, 12);
  expect(open.massBalance.residual).toBeCloseTo(0, 12);
});

it('relaxes only an above-talus edge and leaves a masked wall unchanged', () => {
  const thermal = computeHydraulicErosion({
    ...EROSION_TEST_SETTINGS,
    width: 5,
    height: 1,
    spacing: () => [1, 1],
    elevation: [0, 0.25, 2.25, 8, 9],
    waterDepth: [0, 0, 0, -7, 0],
    sediment: [0, 0, 0, -1, 0],
    mask: [1, 1, 1, 0, 1],
    thermalErosion: true
  });
  expect(thermal.elevation).toEqual([0, 0.3125, 2.1875, 8, 9]);
  expect(thermal.waterDepth).toEqual([0, 0, 0, -7, 0]);
  expect(thermal.sediment).toEqual([0, 0, 0, -1, 0]);
  expect(thermal.massBalance.storedMaterial).toBe(11.5);
  expect(thermal.massBalance.residual).toBe(0);
});

it('splits a diagonal characteristic into four bilinear portions and returns blocked mass', () => {
  const input = DIAGONAL_REMAP_INPUT;
  const openCorner = computeHydraulicErosion(input);
  expect(openCorner.sediment).toEqual([49 / 64, 7 / 64, 7 / 64, 1 / 64]);
  const wall = computeHydraulicErosion({...input, mask: [1, 1, 1, 0]});
  expect(wall.sediment).toEqual([50 / 64, 7 / 64, 7 / 64, 0]);
  expect(wall.massBalance.residual).toBe(0);
});

it('applies separate dissolution and deposition rates and closes the resulting material budget', () => {
  const result = computeHydraulicErosion({
    ...EROSION_TEST_SETTINGS,
    width: 2,
    height: 1,
    spacing: () => [1, 1],
    elevation: [1, 0],
    waterDepth: [0.1, 0],
    sediment: [0, 1.25],
    sedimentCapacity: 0.5,
    dissolutionRate: 1,
    depositionRate: 0.4
  });
  const capacity = Math.SQRT1_2;
  const dissolved = capacity / 2;
  const deposited = (1.25 - capacity) / 5;
  expect(result.elevation[0]).toBeCloseTo(1 - dissolved, 12);
  expect(result.elevation[1]).toBeCloseTo(deposited, 12);
  expect(result.sediment[0]).toBeCloseTo(0, 12);
  expect(result.sediment[1]).toBeCloseTo(1.25 + dissolved - deposited, 12);
  expect(result.massBalance.storedMaterial).toBeCloseTo(2.25, 12);
  expect(result.massBalance.residual).toBeCloseTo(0, 12);
});

it('rejects known below-limit spacing in both latitude-dependent modes', () => {
  const context = createKernelAuditContext('erosion-ground-spacing');
  try {
    for (const cellSizeMode of ['geographic', 'web-mercator'] as const) {
      const props = makeProps(context, 1, 1);
      const grid = makeGPURasterMetadata({
        width: 1,
        height: 1,
        cellSize: cellSizeMode === 'geographic' ? [1e-13, 1e-4] : [1e-7, 1]
      });
      const refusal = /grid.affine column spacing must be a finite number in/;
      expect(
        () => new GPUTerrainHydraulicErosion({...props, grid, cellSizeMode, stepCount: 0})
      ).toThrow(refusal);
      expect(() => getGPUTerrainHydraulicErosionParameterValues({}, grid, cellSizeMode)).toThrow(
        refusal
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('refuses an unsupported storage count or dispatch before reserving graph resources', () => {
  const context = createKernelAuditContext('erosion-route-preflight');
  try {
    const props = makeProps(context, 257, 2);
    delete props.output.elevation.validity;
    const contributor = new GPUTerrainHydraulicErosion(props);
    const before = getAuditResourceCounts(context);
    const originalLimits = context.device.limits;
    Object.defineProperty(context.device, 'limits', {
      configurable: true,
      value: {...originalLimits, maxStorageBuffersPerShaderStage: 7}
    });
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      /^erosion-fixture erosion storage bindings per shader stage .*7/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.defineProperty(context.device, 'limits', {
      configurable: true,
      value: {...originalLimits, maxComputeWorkgroupsPerDimension: 1}
    });
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      /exceeding the 3D dispatch limit \(maxComputeWorkgroupsPerDimension 1\)/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.defineProperty(context.device, 'limits', {value: originalLimits});
    expect(contributor.getCommandNodes(context.graph)).toHaveLength(
      contributor.estimatedCommandNodeCount
    );
  } finally {
    context.device.destroy();
  }
});

it('carries sediment through symmetric faces for full and nearly full discharge', () => {
  for (const rate of [0.25, 0.25 - 2 ** -26]) {
    const result = computeHydraulicErosion({
      ...SYMMETRIC_DRAIN_INPUT,
      outflowFlux: SYMMETRIC_DRAIN_INPUT.outflowFlux.map(value => (value ? rate : 0))
    });
    expect(result.waterDepth).toEqual([0, rate, 0, rate, 1 - 4 * rate, rate, 0, rate, 0]);
    expect(result.velocity.slice(8, 10)).toEqual([0, 0]);
    expect(result.sediment[4]).toBeLessThan(2 ** -20);
    for (const cell of [1, 3, 5, 7]) {
      expect(Math.abs(result.sediment[cell] - 0.25)).toBeLessThan(2 ** -22);
    }
    expect(result.elevation).toEqual(SYMMETRIC_DRAIN_INPUT.elevation);
    expect(result.massBalance.residual).toBeCloseTo(0, 12);
  }
});

it('preserves tiny incoming water and a positive full-deposition endpoint', () => {
  expect(computeHydraulicErosion(SMALL_INFLOW_INPUT).waterDepth).toEqual([0, 2 ** -26, 1]);
  const result = computeHydraulicErosion(SMALL_CAPACITY_INPUT);
  const capacity = 2 ** -25 * Math.SQRT1_2;
  expect(result.sediment[0]).toBe(0);
  expect(Math.abs(result.sediment[1] - capacity)).toBeLessThan(1e-15);
});

it('rejects inherited unsupported status and mass-balance destinations before snapshotting', async () => {
  const context = createKernelAuditContext('erosion-inherited-status');
  const buffer = createOutputBuffer(context.device, 1);
  try {
    buffer.write(Uint32Array.of(73));
    const staleView = importGraphBuffer(context.graph, 'stale-status', buffer, 'uint32', 1);
    const props = makeProps(context);
    const {status} = props.output;
    expect(
      () =>
        new GPUTerrainHydraulicErosion({
          ...props,
          output: {...props.output, status: Object.create(status)}
        })
    ).not.toThrow();
    const inheritedStatus = Object.assign(Object.create({overflow: staleView}), status);
    expect(
      () =>
        new GPUTerrainHydraulicErosion({
          ...props,
          output: {...props.output, status: inheritedStatus}
        })
    ).toThrow(/output.status must contain only supported fields, received overflow/);

    const prototype = Object.defineProperty({}, 'waterLoss', {value: staleView});
    const massBalance = Object.assign(Object.create(Object.create(prototype)), status.massBalance);
    expect(
      () =>
        new GPUTerrainHydraulicErosion({
          ...props,
          output: {...props.output, status: {...status, massBalance}}
        })
    ).toThrow(/output.status.massBalance must contain only supported fields, received waterLoss/);
    expect(await readUint32(buffer, 1)).toEqual([73]);
  } finally {
    buffer.destroy();
    context.device.destroy();
  }
});
