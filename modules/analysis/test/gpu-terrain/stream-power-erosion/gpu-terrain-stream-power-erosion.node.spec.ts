// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUTerrainStreamPowerErosion,
  type GPUTerrainStreamPowerErosionProps
} from '../../../src/gpu-terrain/stream-power-erosion/gpu-terrain-stream-power-erosion';
import {
  getGPUTerrainStreamPowerErosionParameterValues,
  GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_ITERATIONS,
  GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH,
  STREAM_POWER_CONTROLS
} from '../../../src/gpu-terrain/stream-power-erosion/terrain-stream-power-erosion-parameters';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CHAIN,
  computeStreamPowerReference,
  LINEAR_UPLIFT_CANCELLATION,
  makeCone,
  makeSteadyTree,
  PARTIAL_BASINS,
  SIGNED_UPLIFT_CANCELLATION,
  STRONG_NONLINEAR_INCISION,
  THERMAL_CANCELLING_TRANSFERS,
  THERMAL_ONE_CUBIC_METER_LOSS,
  WEAK_NONLINEAR_INCISION
} from './stream-power-oracle';

function makeProps(
  context: KernelAuditContext,
  width = 2,
  height = 2
): GPUTerrainStreamPowerErosionProps {
  const grid = makeGPURasterMetadata({width, height});
  const cells = width * height;
  const word = () => context.view('uint32', 1);
  return {
    id: 'stream-power-fixture',
    grid,
    maximumIterations: 2,
    elevation: makeGPURasterBand(context.view('float32', cells), grid, {
      validity: context.view('uint32', cells)
    }),
    flowDirections: context.view('uint32', cells),
    drainageArea: context.view('float32', cells),
    parameters: context.view('float32', GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH),
    output: {
      elevation: context.view('float32', cells),
      validity: context.view('uint32', cells),
      status: {
        iterationCount: word(),
        iterationLimitReached: word(),
        converged: word(),
        validity: word(),
        massResidual: context.view('float32', 1)
      }
    }
  };
}

it('refuses malformed construction props and destinations with named limits', () => {
  const context = createKernelAuditContext('stream-power-validation');
  try {
    const props = makeProps(context);
    const {grid, elevation, output} = props;
    const check = (replacement: Partial<typeof props>, message: RegExp) => {
      expect(() => new GPUTerrainStreamPowerErosion({...props, ...replacement})).toThrow(message);
    };
    const checkStatus = (replacement: Partial<typeof output.status>, message: RegExp) => {
      check({output: {...output, status: {...output.status, ...replacement}}}, message);
    };
    check({grid: undefined as never}, /^stream-power-fixture grid must supply raster metadata/);
    check(
      {grid: {...grid, width: 0}},
      /^stream-power-fixture grid dimensions must be positive integers/
    );
    check(
      {grid: {...grid, affine: null as never}},
      /^stream-power-fixture grid.affine must contain six finite values/
    );
    check(
      {grid: {...grid, affine: [1, 0, 0, 0, -1, NaN]}},
      /^stream-power-fixture grid affine must be six finite values/
    );
    check(
      {grid: {...grid, width: GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_CELL_COUNT}},
      /^stream-power-fixture grid cell count .*1048576/
    );
    check(
      {grid: {...grid, affine: [1, 0.5, 0, 0, -1, 0]}},
      /^stream-power-fixture grid.affine must have orthogonal pixel axes/
    );
    check(
      {grid: {...grid, affine: [0, 1, 0, 1, 0, 0]}, cellSizeMode: 'geographic'},
      /^stream-power-fixture geographic cell sizes need an axis-aligned grid/
    );
    check(
      {grid: {...grid, affine: [1, 0, 0, 0, -1, 91]}, cellSizeMode: 'geographic'},
      /^stream-power-fixture grid.affine first row edge .*90/
    );
    check(
      {grid: {...grid, affine: [0.0001, 0, 0, 0, -1, 0]}},
      /^stream-power-fixture grid.affine ground column spacing .*finite number/
    );
    check(
      {grid: {...grid, affine: [1, 0, 0, 0, -1e8, 0]}},
      /^stream-power-fixture grid.affine ground row spacing .*10000000/
    );
    check(
      {grid: {...grid, pixelInterpretation: 'other' as never}},
      /^stream-power-fixture grid.pixelInterpretation must be area or point/
    );
    check({cellSizeMode: 'screen' as never}, /^stream-power-fixture cellSizeMode .*uniform/);
    check({maximumIterations: -1}, /^stream-power-fixture maximumIterations .*0/);
    check(
      {maximumIterations: GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_ITERATIONS + 1},
      /^stream-power-fixture maximumIterations .*512/
    );
    check(
      {elevation: undefined as never},
      /^stream-power-fixture elevation must supply a float32 raster band/
    );
    check(
      {elevation: {...elevation, id: ''}},
      /^stream-power-fixture elevation.id must be nonempty/
    );
    check(
      {elevation: {...elevation, storage: undefined as never}},
      /^stream-power-fixture elevation.storage must supply float32 buffer storage/
    );
    check(
      {elevation: {...elevation, format: 'uint32' as never}},
      /^stream-power-fixture elevation must have float32 buffer storage/
    );
    check(
      {elevation: {...elevation, scale: 2}},
      /^stream-power-fixture elevation scale must be 1 and offset must be 0/
    );
    check(
      {elevation: {...elevation, noDataValue: -9999}},
      /^stream-power-fixture elevation.noDataValue must be omitted or NaN/
    );
    check(
      {elevation: {...elevation, validity: context.view('uint32', 3)}},
      /^stream-power-fixture elevation.validity must have 4 rows/
    );
    check(
      {flowDirections: context.view('float32', 4) as never},
      /^stream-power-fixture flowDirections .*packed.*uint32/
    );
    check(
      {drainageArea: context.view('float32', 3)},
      /^stream-power-fixture drainageArea must have 4 rows/
    );
    check(
      {parameters: context.view('float32', 10)},
      /^stream-power-fixture parameters must have 11 rows/
    );
    check(
      {output: undefined as never},
      /^stream-power-fixture output must supply elevation, validity, and status views/
    );
    check(
      {output: {...output, status: undefined as never}},
      /^stream-power-fixture output.status must supply erosion status views/
    );
    const unsupportedStatus = {...output.status, overflow: output.status.validity};
    checkStatus(unsupportedStatus, /^stream-power-fixture output.status.overflow is unsupported/);
    check(
      {output: {...output, elevation: elevation.storage.values}},
      /^stream-power-fixture output.elevation must use a distinct physical buffer; conflicts with elevation.storage.values/
    );
    check(
      {output: {...output, validity: context.view('uint32', 3)}},
      /^stream-power-fixture output.validity must have 4 rows/
    );
    checkStatus(
      {massResidual: context.view('float32', 2)},
      /^stream-power-fixture output.status.massResidual must have 1 rows/
    );
    checkStatus(
      {converged: output.status.iterationCount},
      /^stream-power-fixture output.status.converged must use a distinct physical buffer; conflicts with output.status.iterationCount/
    );
  } finally {
    context.device.destroy();
  }
});

it('packs affine-derived spacing and checks each numeric range', () => {
  const grid = makeGPURasterMetadata({width: 3, height: 2, cellSize: [3, 2], origin: [0, 70]});
  const packed = getGPUTerrainStreamPowerErosionParameterValues({}, grid, 'geographic');
  expect([...packed]).toEqual([3, 2, 70, 66, 1, 0, 1, 0.5, 1, 35, 0]);
  for (const [name, [, , minimum, maximum]] of Object.entries(STREAM_POWER_CONTROLS)) {
    for (const value of [minimum - 1, maximum + 1, NaN]) {
      expect(() =>
        getGPUTerrainStreamPowerErosionParameterValues({[name]: value}, grid, 'geographic')
      ).toThrow(new RegExp(`^GPUTerrainStreamPowerErosion ${name} .*finite number`));
    }
  }
});

it('checks device limits and graph membership before declaring work', () => {
  const context = createKernelAuditContext('stream-power-storage');
  const foreign = createKernelAuditContext('stream-power-foreign');
  try {
    const props = makeProps(context, 64, 32);
    const contributor = new GPUTerrainStreamPowerErosion(props);
    const originalLimits = context.device.limits;
    const initialCounts = getAuditResourceCounts(context);
    const refuseLimit = (limits: Partial<typeof originalLimits>, message: RegExp) => {
      Object.defineProperty(context.device, 'limits', {value: {...originalLimits, ...limits}});
      expect(() => contributor.getCommandNodes(context.graph)).toThrow(message);
      expect(getAuditResourceCounts(context)).toEqual(initialCounts);
    };
    refuseLimit(
      {maxStorageBufferBindingSize: 32768},
      /^stream-power-fixture thermal edge volumes .*32768/
    );
    refuseLimit(
      {maxStorageBuffersPerShaderStage: 7},
      /^stream-power-fixture erosion storage bindings per shader stage must be at most 7/
    );
    refuseLimit(
      {maxComputeInvocationsPerWorkgroup: 128},
      /^stream-power-fixture workgroupSize must be at most 128/
    );
    expect(() => contributor.getCommandNodes(foreign.graph)).toThrow(
      /^stream-power-fixture .*target graph/
    );
    Object.defineProperty(context.device, 'limits', {value: originalLimits});
    expect(contributor.getCommandNodes(context.graph)).toHaveLength(
      contributor.estimatedCommandNodeCount
    );
  } finally {
    context.device.destroy();
    foreign.device.destroy();
  }
});

it('snapshots nested bindings, gates both level sweeps, and stays within the node and storage budgets', () => {
  const context = createKernelAuditContext('stream-power-shaders');
  try {
    const props = makeProps(context, 17, 17);
    props.cellSizeMode = 'geographic';
    props.maximumIterations = 5;
    const contributor = new GPUTerrainStreamPowerErosion(props);
    props.maximumIterations = 0;
    props.grid.width = 1;
    props.elevation.validity = undefined;
    props.output.status.iterationCount = context.view('uint32', 5);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.endsWith('-assign-level'))).toHaveLength(5);
    expect(nodes.filter(node => node.id.endsWith('-solve'))).toHaveLength(5);
    const sweepNodes = nodes.filter(node => /-(?:forward|reverse)-\d+-/.test(node.id));
    for (const node of sweepNodes) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    const advanceNodes = sweepNodes.filter(node => node.id.endsWith('-advance'));
    expect(advanceNodes).toHaveLength(10);
    const advanceSlots = new Set<string>();
    for (const node of advanceNodes) {
      const condition = node.condition;
      if (condition?.source !== 'gpu' || condition.mode !== 'indirect') {
        throw new Error(`${node.id} is missing its indirect dispatch arguments`);
      }
      const {buffer, byteOffset} = condition;
      advanceSlots.add(`${buffer.id}:${byteOffset}`);
      expect(node.resources).toContainEqual(
        expect.objectContaining({buffer: expect.objectContaining({buffer}), usage: 'indirect'})
      );
      expect(node.resources).not.toContainEqual(
        expect.objectContaining({
          buffer: expect.objectContaining({buffer}),
          usage: 'storage-read-write'
        })
      );
    }
    expect(advanceSlots.size).toBe(advanceNodes.length);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('stream-power-fixture-initialize-routes')).toContain(
      'GRID_WIDTH: u32 = 17u'
    );
    expect(sources.get('stream-power-fixture-initialize-routes')).toContain(
      'inputMask[inputMaskOffset + cell]'
    );
    expect(sources.get('stream-power-fixture-initialize-control')).toContain(
      'hasValidGroundSpacing(equator)'
    );
    expect(sources.get('stream-power-fixture-reverse-0-solve')).toContain(
      'levels[levelsOffset + receiver] <= level'
    );
    expect(sources.get('stream-power-fixture-thermal-gather')).toContain('(direction + 4u) % 8u');
    for (const [name, source] of sources.entries()) {
      expect(getStorageBindingCount(source), name).toBeLessThanOrEqual(8);
      if (!name.includes('-maximum-')) {
        expect(auditWGSLModule(source, sources.constantsById.get(name)), name).toEqual([]);
      }
    }
    context.graph.add(nodes);
  } finally {
    context.device.destroy();
  }
});

it('solves the new receiver before its donor and supports a nonlinear slope exponent', () => {
  expect([...computeStreamPowerReference(CHAIN).elevation]).toEqual([6.5, 3, 0]);
  const pair = {
    ...CHAIN,
    grid: makeGPURasterMetadata({width: 2, height: 1}),
    elevation: [6, 0],
    directions: [1, 0],
    drainageArea: [1, 2],
    settings: {...CHAIN.settings, slopeExponent: 2}
  };
  expect([...computeStreamPowerReference(pair).elevation]).toEqual([2, 0]);
  expect([
    ...computeStreamPowerReference({
      ...pair,
      elevation: [1, 4],
      settings: {...pair.settings, upliftRate: 1}
    }).elevation
  ]).toEqual([2, 4]);
});

it('preserves the analytic slope–area profile for both linear and nonlinear incision', () => {
  for (const exponent of [1, 2]) {
    const fixture = makeSteadyTree(exponent);
    const result = computeStreamPowerReference(fixture);
    expect(result.converged).toBe(1);
    expect(result.iterationCount).toBe(3);
    for (const cell of [0, 2, 4, 5]) {
      expect(result.elevation[cell]).toBeCloseTo(fixture.elevation[cell], 5);
    }
    expect(result.elevation[1]).toBeNaN();
    expect(result.elevation[3]).toBeNaN();
  }
});

it('publishes finished basins at the level limit and diagnoses cycles when progress stops', () => {
  const partial = computeStreamPowerReference(PARTIAL_BASINS);
  expect([...partial.elevation]).toEqual([10, 6, 0, NaN, 4, 0]);
  expect(partial).toMatchObject({
    iterationCount: 2,
    converged: 0,
    iterationLimitReached: 1,
    statusValidity: 1
  });
  expect(computeStreamPowerReference({...CHAIN, maximumIterations: 0})).toMatchObject({
    iterationCount: 0,
    converged: 0,
    iterationLimitReached: 1,
    statusValidity: 1
  });
  const cycle = computeStreamPowerReference({...CHAIN, directions: [1, 1, 16]});
  expect([...cycle.elevation]).toEqual(CHAIN.elevation);
  expect(cycle).toMatchObject({
    iterationCount: 1,
    converged: 0,
    iterationLimitReached: 0,
    statusValidity: 0
  });
});

it('keeps an angle-of-repose cone fixed and conserves material while lowering an over-steep peak', () => {
  const repose = makeCone(1);
  const steep = makeCone(3);
  expect([...computeStreamPowerReference(repose).elevation]).toEqual(repose.elevation);
  const eroded = computeStreamPowerReference(steep);
  const expectedPeak = 9 - (4 * 2 + 4 * Math.sqrt(2) * 2) / 16;
  expect(eroded.elevation[12]).toBeCloseTo(expectedPeak, 6);
  // The corner collects two cardinal transfers and one diagonal, with no exterior loss.
  const corner = steep.elevation[0];
  const expectedCorner =
    corner +
    (2 * (steep.elevation[1] - corner - 1) + (steep.elevation[6] - corner - Math.sqrt(2))) / 16;
  expect(eroded.elevation[0]).toBeCloseTo(expectedCorner, 6);
  // Bound closure by the sum of rounding errors when the CPU oracle stores float32 heights.
  const roundingBound = eroded.elevation.reduce(
    (sum, value) => sum + Math.abs(value) * 2 ** -24,
    0
  );
  expect(Math.abs(eroded.massResidual)).toBeLessThanOrEqual(roundingBound);
});

it('measures mass closure against the incised bed when both stages are active', () => {
  const fixture = {
    ...CHAIN,
    settings: {...CHAIN.settings, talusAngle: 0, thermalRelaxation: 1}
  };
  const result = computeStreamPowerReference(fixture);
  expect([...result.elevation]).toEqual([6.28125, 3.03125, 0.1875]);
  expect(result.massResidual).toBe(0);
});

it('retains a one cubic meter storage loss beneath large cancelling transfers', () => {
  const result = computeStreamPowerReference(THERMAL_ONE_CUBIC_METER_LOSS);
  expect([...result.elevation]).toEqual([15, 1]);
  expect(result.massResidual).toBe(-1);
});

it('computes the exact rise from a small deposit between large cancelling transfers', () => {
  expect(computeStreamPowerReference(THERMAL_CANCELLING_TRANSFERS).elevation[0]).toBe(2 ** -16);
});

it('resolves representable uplift and incision across very different float32 scales', () => {
  const linear = computeStreamPowerReference(LINEAR_UPLIFT_CANCELLATION).elevation[0];
  expect(linear).toBe(2 ** -12);
  expect([...computeStreamPowerReference(SIGNED_UPLIFT_CANCELLATION).elevation]).toEqual([
    -0.5, -1
  ]);

  const weak = -computeStreamPowerReference(WEAK_NONLINEAR_INCISION).elevation[0];
  const weakResidual = weak - 2 ** -14 * (1 - weak / 4096) ** 2;
  expect(Math.abs(weakResidual) / 2 ** -14).toBeLessThan(1e-6);

  const strong = computeStreamPowerReference(STRONG_NONLINEAR_INCISION).elevation[0];
  expect(Math.abs(strong / 2 ** -100 - 1)).toBeLessThan(1e-6);
  expect(Math.abs(strong + 2 ** 50 * Math.sqrt(strong) - 1)).toBeLessThan(1e-6);
});
