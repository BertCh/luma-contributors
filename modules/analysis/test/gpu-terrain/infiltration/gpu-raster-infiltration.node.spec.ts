// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPURaster, type GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {ScalarData, WgslExec, WgslParser} from 'wgsl_reflect';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterInfiltration,
  type GPURasterInfiltrationProps
} from '../../../src/gpu-terrain/infiltration/gpu-raster-infiltration';
import {
  INFILTRATION_GREEN_AMPT_WGSL,
  INFILTRATION_STEP_WGSL
} from '../../../src/gpu-terrain/infiltration/raster-infiltration-kernels';
import {
  getGPURasterInfiltrationParameterValues,
  GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT,
  GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS,
  GPU_RASTER_INFILTRATION_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/infiltration/raster-infiltration-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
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
  computeCurveNumberEventExcess,
  CURVE_NUMBER_TABLE,
  DRY_EVENT,
  DRY_LOW_CONDUCTIVITY_INFILTRATION,
  GREEN_AMPT_SOIL,
  IMMEDIATE_PONDING_EXCESS_RATE,
  METERS_PER_INCH,
  NEAR_PONDING_EXCESS_RATE,
  stepInfiltrationOnCPU,
  SUBNORMAL_CONDUCTIVITY_TIME_INFILTRATED_FRACTION
} from './infiltration-oracle';

function makeProps(
  context: KernelAuditContext,
  width = 2,
  height = 2
): GPURasterInfiltrationProps & {rainfall: GPURasterBufferBand<'float32'>} {
  const cellCount = width * height;
  const band = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: context.view('float32', cellCount)},
    validity: context.view('uint32', cellCount)
  });
  return {
    id: 'infiltration-fixture',
    grid: {...makeGPURasterMetadata({width, height}), affine: [4, 2, 20, 0, -3, 40]},
    rainfall: band('rainfall'),
    model: {
      method: 'green-ampt',
      hydraulicConductivity: band('hydraulic-conductivity'),
      wettingFrontSuctionHead: band('suction'),
      moistureDeficit: band('deficit')
    },
    parameters: context.view('float32', GPU_RASTER_INFILTRATION_PARAMETER_LENGTH),
    maximumIterations: GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS,
    state: {
      eventDepths: importGraphBuffer(
        context.graph,
        'persistent-event-depths',
        context.device.createBuffer({byteLength: 16 * cellCount, usage: Buffer.STORAGE}),
        'float32x4',
        cellCount
      )
    },
    output: {
      infiltrationRate: context.view('float32', cellCount),
      cumulativeInfiltration: context.view('float32', cellCount),
      rainfallExcessRate: context.view('float32', cellCount),
      validity: context.view('uint32', cellCount),
      status: {
        iterationCount: context.view('uint32', 1),
        converged: context.view('uint32', 1),
        iterationLimitReached: context.view('uint32', 1)
      }
    }
  };
}

it('refuses invalid grid metadata, method, budget, band shape and bindings at construction', () => {
  const context = createKernelAuditContext('infiltration-validation');
  try {
    const props = makeProps(context);
    const {grid, rainfall, output} = props;
    const check = (replacement: Partial<typeof props>, message: RegExp) => {
      expect(() => new GPURasterInfiltration({...props, ...replacement})).toThrow(message);
    };
    check({grid: undefined as never}, /^infiltration-fixture grid must supply raster metadata/);
    check(
      {grid: {...grid, width: 0}},
      /^infiltration-fixture grid dimensions must be positive integers/
    );
    check(
      {grid: {...grid, affine: null as never}},
      /^infiltration-fixture grid.affine must contain six finite values/
    );
    check(
      {grid: {...grid, affine: [1, 0, 0, 0, -1, NaN]}},
      /^infiltration-fixture grid affine must be six finite values/
    );
    check(
      {grid: {...grid, width: GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT}},
      /^infiltration-fixture grid cell count .*1048576/
    );
    check(
      {grid: {...grid, pixelInterpretation: 'vertex' as never}},
      /^infiltration-fixture grid.pixelInterpretation must be area or point/
    );
    check({maximumIterations: -1}, /^infiltration-fixture maximumIterations .*0.*64/);
    check({maximumIterations: 65}, /^infiltration-fixture maximumIterations .*0.*64/);
    check(
      {rainfall: undefined as never},
      /^infiltration-fixture rainfall must supply a raster band/
    );
    check({rainfall: {...rainfall, id: ''}}, /^infiltration-fixture rainfall.id must be nonempty/);
    check(
      {rainfall: {...rainfall, storage: undefined as never}},
      /^infiltration-fixture rainfall.storage must supply buffer or texture storage/
    );
    check(
      {rainfall: {...rainfall, format: 'float64' as never}},
      /^infiltration-fixture rainfall.format must be float32, sint32 or uint32/
    );
    check(
      {rainfall: {...rainfall, offset: Infinity}},
      /^infiltration-fixture rainfall.offset must be a finite number/
    );
    check(
      {rainfall: {...rainfall, validity: context.view('uint32', 3)}},
      /^infiltration-fixture rainfall.validity must have 4 rows/
    );
    check(
      {model: undefined as never},
      /^infiltration-fixture model must supply a rainfall loss method/
    );
    check(
      {model: {method: 'unknown'} as never},
      /^infiltration-fixture model.method must be green-ampt or scs-curve-number/
    );
    check(
      {
        model: {method: 'scs-curve-number', curveNumber: {...rainfall, scale: NaN}}
      },
      /^infiltration-fixture model.curveNumber.scale must be a finite number/
    );
    check(
      {parameters: context.view('float32', 5)},
      /^infiltration-fixture parameters must have 6 rows/
    );
    check(
      {state: undefined as never},
      /^infiltration-fixture state must supply an eventDepths view/
    );
    check(
      {state: {eventDepths: undefined as never}},
      /^infiltration-fixture state.eventDepths must be a view/
    );
    check(
      {state: {eventDepths: context.view('float32', 4) as never}},
      /^infiltration-fixture state.eventDepths .*packed.*float32x4/
    );
    check(
      {state: {eventDepths: context.view('float32x4', 4)}},
      /^infiltration-fixture state.eventDepths must use a persistent \(non-transient\) graph buffer/
    );
    check(
      {output: undefined as never},
      /^infiltration-fixture output must supply three raster views/
    );
    check(
      {output: {...output, status: undefined as never}},
      /^infiltration-fixture output.status must supply iteration status views/
    );
    const unsupportedStatus = {...output.status, complete: output.status.converged};
    check(
      {output: {...output, status: unsupportedStatus}},
      /^infiltration-fixture output.status.complete is unsupported/
    );
    check(
      {output: {...output, status: {...output.status, converged: context.view('uint32', 2)}}},
      /^infiltration-fixture output.status.converged must have 1 rows/
    );
    check(
      {output: {...output, infiltrationRate: rainfall.storage.values}},
      /^infiltration-fixture output.infiltrationRate must use a distinct physical buffer; conflicts with rainfall.storage.values/
    );
    check(
      {output: {...output, rainfallExcessRate: output.cumulativeInfiltration}},
      /^infiltration-fixture output.rainfallExcessRate must use a distinct physical buffer; conflicts with output.cumulativeInfiltration/
    );
  } finally {
    context.device.destroy();
  }
});

it('checks finite scalar controls and the encoded default abstraction ratio', () => {
  const pack = getGPURasterInfiltrationParameterValues;
  expect(Array.from(pack({timeStep: 10, ...GREEN_AMPT_SOIL}))).toEqual([
    10,
    Math.fround(2e-6),
    Math.fround(0.12),
    0.25,
    NaN,
    Math.fround(0.2)
  ]);
  expect(pack({timeStep: 10, curveNumber: 85, initialAbstractionRatio: 0})[5]).toBe(0);
  expect(() => pack({timeStep: 0})).toThrow(
    /^raster-infiltration timeStep must be a finite number in/
  );
  expect(() => pack({timeStep: 1e9})).toThrow(/^raster-infiltration timeStep .*100000000/);
  expect(() => pack({timeStep: 1, hydraulicConductivity: 101})).toThrow(
    /^raster-infiltration hydraulicConductivity .*\[0, 100\]/
  );
  expect(() => pack({timeStep: 1, wettingFrontSuctionHead: Infinity})).toThrow(
    /^raster-infiltration wettingFrontSuctionHead .*1000000/
  );
  expect(() => pack({timeStep: 1, moistureDeficit: -0.5})).toThrow(
    /^raster-infiltration moistureDeficit .*\[0, 1\]/
  );
  expect(() => pack({timeStep: 1, curveNumber: 0})).toThrow(
    /^raster-infiltration curveNumber .*\[1, 100\]/
  );
  expect(() => pack({timeStep: 1, initialAbstractionRatio: 2})).toThrow(
    /^raster-infiltration initialAbstractionRatio .*\[0, 1\]/
  );
});

it('captures grid and ports and parses the maximal Green-Ampt and raster SCS shaders', () => {
  const context = createKernelAuditContext('infiltration-green-ampt');
  const scsContext = createKernelAuditContext('infiltration-scs');
  try {
    const props = makeProps(context, 1024, 1024);
    const originalExcess = props.output.rainfallExcessRate;
    const originalValidity = props.output.validity;
    const contributor = new GPURasterInfiltration(props);
    const initialAffine = [...props.grid.affine];
    props.grid.affine = [1, 0, 0, 0, -1, 0];
    props.rainfall.validity = undefined;
    props.state.eventDepths = context.view('float32x4', 1);
    props.output.rainfallExcessRate = context.view('float32', 1);
    props.maximumIterations = 0;
    if (props.model.method === 'green-ampt') props.model.hydraulicConductivity = undefined;

    expect(contributor.raster.metadata.affine).toEqual(initialAffine);
    const excess = contributor.raster.getBand('rainfallExcessRate');
    expect(excess.storage.kind).toBe('buffer');
    if (excess.storage.kind === 'buffer') expect(excess.storage.values).toBe(originalExcess);
    expect(excess.validity).toBe(originalValidity);

    Object.assign(context.device.limits, {maxStorageBuffersPerShaderStage: 7});
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.constantsById.get('infiltration-fixture-advance')?.['MAXIMUM_ITERATIONS']).toBe(
      64
    );
    for (const {source} of sources.getConfigurations('infiltration-fixture-prepare-soil')) {
      expect(getStorageBindingCount(source)).toBe(7);
      expect(source).not.toContain('settings');
    }
    for (const {source} of sources.getConfigurations('infiltration-fixture-advance')) {
      expect(getStorageBindingCount(source)).toBe(7);
      expect(source).toContain('getAdditionRoundingError');
      expect(source).toContain('pondedCurvature');
    }
    expect(sources.get('infiltration-fixture-publish-status')).toContain('iterationLimitReached');
    for (const item of sources.configurations.filter(
      item => !item.id.includes('reduce-iterations')
    )) {
      expect(auditWGSLModule(item.source, item.constants)).toEqual([]);
    }

    const scsProps = makeProps(scsContext, 3, 2);
    scsProps.model = {method: 'scs-curve-number', curveNumber: scsProps.rainfall};
    const scsNodes = new GPURasterInfiltration(scsProps).getCommandNodes(scsContext.graph);
    const scsSources = getParsedKernelSources(scsNodes);
    for (const {source, constants} of scsSources.getConfigurations(
      'infiltration-fixture-advance'
    )) {
      expect(source).toContain('curveNumberStep');
      expect(source).not.toContain('greenAmptStep');
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
  } finally {
    context.device.destroy();
    scsContext.device.destroy();
  }
});

it('preflights graph membership and device limits before declaring resources', () => {
  const context = createKernelAuditContext('infiltration-device-limits');
  const other = createKernelAuditContext('infiltration-other-graph');
  try {
    const props = makeProps(context, 1024, 1024);
    const contributor = new GPURasterInfiltration(props);
    expect(() => contributor.getCommandNodes(other.graph)).toThrow(
      /^infiltration-fixture views must belong to the target graph/
    );
    const before = getAuditResourceCounts(context);
    const originalLimit = context.device.limits.maxStorageBuffersPerShaderStage;
    Object.assign(context.device.limits, {maxStorageBuffersPerShaderStage: 6});
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      /^infiltration-fixture infiltration storage bindings per shader stage .*6/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.assign(context.device.limits, {
      maxStorageBuffersPerShaderStage: originalLimit,
      maxStorageBufferBindingSize: 1024
    });
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      /^infiltration-fixture rainfall.storage.values chunk 0 needs 4194304 bytes in one binding \(limit 1024\)/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
    other.device.destroy();
  }
});

it('matches sampled Green-Ampt roots through the 500-second ponding threshold', () => {
  const rainfall = 1.2e-5;
  let previous = DRY_EVENT;
  for (const [duration, expectedDepth] of [
    [200, 0.0024],
    [300, 0.006],
    [100, 0.007115353998527],
    [1500, 0.017544270423471],
    [3000, 0.031040616405819]
  ]) {
    const step = stepInfiltrationOnCPU(previous, GREEN_AMPT_SOIL, rainfall, duration);
    expect(Math.abs(step.infiltration - expectedDepth)).toBeLessThan(1e-13);
    expect(step.infiltrationRate + step.rainfallExcessRate).toBeCloseTo(rainfall, 15);
    previous = step;
  }
  const wholeStorm = stepInfiltrationOnCPU(DRY_EVENT, GREEN_AMPT_SOIL, rainfall, 5100);
  expect(wholeStorm.infiltration).toBeCloseTo(previous.infiltration, 13);
  const dry = stepInfiltrationOnCPU(previous, GREEN_AMPT_SOIL, 0, 60);
  expect(dry.infiltrationRate).toBe(0);
  expect(dry.infiltration).toBe(previous.infiltration);
  const unpondedAgain = stepInfiltrationOnCPU(dry, GREEN_AMPT_SOIL, 1e-6, 60);
  expect(unpondedAgain.rainfallExcessRate).toBe(0);
});

it('matches SCS table values and telescopes interval runoff to total event runoff', () => {
  for (const {rainfallInches, curveNumber, excessInches} of CURVE_NUMBER_TABLE) {
    const total = rainfallInches * METERS_PER_INCH;
    let previous = DRY_EVENT;
    let excess = 0;
    for (const fraction of [0.25, 0.25, 0.5]) {
      const step = stepInfiltrationOnCPU(
        previous,
        {method: 'scs-curve-number', curveNumber},
        (total * fraction) / 20,
        20
      );
      excess += 20 * step.rainfallExcessRate;
      previous = step;
    }
    expect(excess).toBeCloseTo(computeCurveNumberEventExcess(total, curveNumber), 14);
    expect(Math.abs(excess / METERS_PER_INCH - excessInches)).toBeLessThanOrEqual(0.005);
  }
  expect(computeCurveNumberEventExcess(0.02, 100)).toBe(0.02);
  expect(computeCurveNumberEventExcess(0.01, 75)).toBe(0);
  expect(computeCurveNumberEventExcess(0.01, 75, 0)).toBeGreaterThan(0);
});

it('budgets calibrated buffer and texture inputs obtained through GPURaster.getBand', () => {
  const context = createKernelAuditContext('infiltration-calibrated');
  try {
    const props = makeProps(context);
    const input = new GPURaster({
      metadata: props.grid,
      bands: [
        {
          id: 'calibrated-rain',
          format: 'uint32',
          storage: {kind: 'buffer', values: context.view('uint32', 4)},
          scale: 0.001,
          offset: 0.01,
          noDataValue: 65535
        },
        {
          id: 'texture-head',
          format: 'float32',
          storage: {
            kind: 'texture',
            view: context.graph.createTextureView(context.texture('r32float', 2, 2))
          }
        }
      ]
    });
    const contributor = new GPURasterInfiltration({
      ...props,
      rainfall: input.getBand('calibrated-rain'),
      model: {method: 'green-ampt', wettingFrontSuctionHead: input.getBand('texture-head')}
    });
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.some(node => node.id.startsWith('infiltration-fixture-rainfall-elevation'))).toBe(
      true
    );
    expect(
      nodes.some(node =>
        node.id.startsWith('infiltration-fixture-wettingFrontSuctionHead-elevation')
      )
    ).toBe(true);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    for (const {source} of sources.getConfigurations('infiltration-fixture-prepare-soil')) {
      expect(getStorageBindingCount(source)).toBe(4);
      expect(source).toContain('settings[');
    }
  } finally {
    context.device.destroy();
  }
});

it('matches high-precision Green-Ampt roots when the residual or the excess is tiny', () => {
  const lowConductivity = stepInfiltrationOnCPU(
    DRY_EVENT,
    {
      ...GREEN_AMPT_SOIL,
      hydraulicConductivity: 2 ** -71,
      wettingFrontSuctionHead: 1,
      moistureDeficit: 1
    },
    2 ** -21,
    2 ** -19
  );
  expect(
    Math.abs(lowConductivity.infiltration / DRY_LOW_CONDUCTIVITY_INFILTRATION - 1)
  ).toBeLessThan(1e-12);
  const nearPonding = stepInfiltrationOnCPU(
    {rainfall: 0.25, infiltration: 0.25},
    {
      ...GREEN_AMPT_SOIL,
      hydraulicConductivity: 2 ** -26,
      wettingFrontSuctionHead: 0.25,
      moistureDeficit: 1
    },
    2 ** -25,
    1
  );
  expect(Math.abs(nearPonding.rainfallExcessRate / NEAR_PONDING_EXCESS_RATE - 1)).toBeLessThan(
    1e-6
  );
});

it('preserves runoff when the infiltrated depth rounds to the entire rainfall in binary64', () => {
  const rainRate = 2 ** -43;
  const step = stepInfiltrationOnCPU(
    {rainfall: 0.25, infiltration: 0.25},
    {
      method: 'green-ampt',
      hydraulicConductivity: 2 ** -44,
      wettingFrontSuctionHead: 0.25,
      moistureDeficit: 1
    },
    rainRate,
    2 ** -19
  );
  expect(Math.abs(step.rainfallExcessRate / IMMEDIATE_PONDING_EXCESS_RATE - 1)).toBeLessThan(1e-12);
});

function createInfiltrationProbe(source: string): WgslExec {
  // wgsl_reflect does not implement frexp or ldexp. This probe only splits normal inputs.
  const executable =
    source.replace(/\bfrexp\(/g, 'probeFrexp(') +
    /* wgsl */ `
struct ProbeParts { fract: f32, exp: i32 }
fn probeFrexp(value: f32) -> ProbeParts {
  let bits = bitcast<u32>(value);
  return ProbeParts(bitcast<f32>((bits & 0x7fffffu) | 0x3f000000u), i32(bits >> 23u) - 126);
}`;
  const executor = new WgslExec(new WgslParser().parse(executable));
  executor.builtins.Ldexp = (call, context) => {
    const value = executor.evalExpression(call.args![0], context) as ScalarData;
    const exponent = executor.evalExpression(call.args![1], context) as ScalarData;
    return new ScalarData(value.value * 2 ** exponent.value, value.typeInfo);
  };
  return executor;
}

it('partitions dry-soil rainfall under square-root reassociation and flush-to-zero', () => {
  // Exercise the fast-math rewrite of a product of square roots before emulating subnormal flush.
  const reassociatedGreenAmpt = INFILTRATION_GREEN_AMPT_WGSL.replace(
    /\bsqrt\((\w+)\)\s*\*\s*sqrt\((\w+)\)/g,
    'sqrt($1 * $2)'
  );
  const executor = createInfiltrationProbe(/* wgsl */ `
${INFILTRATION_STEP_WGSL}
${reassociatedGreenAmpt}
@group(0) @binding(0) var<storage, read_write> values: array<f32>;
@compute @workgroup_size(1) fn main() {
  let step = greenAmptStep(vec2<f32>(0.0), values[0], values[1], values[2], values[3], 1.0);
  values[4] = step.infiltrated;
  values[5] = step.excess;
  values[6] = f32(step.iterationStatus);
}`);
  const evaluateBinary = executor._evalBinaryOp.bind(executor);
  executor._evalBinaryOp = (node, context) => {
    const result = evaluateBinary(node, context);
    if (node.operator === '*' && result instanceof ScalarData && result.typeInfo.name === 'f32') {
      if (Math.abs(result.value) < 2 ** -126) result.value = 0;
    }
    return result;
  };
  const rainDepth = 2 ** -71;
  const values = Float32Array.of(2 ** -52, rainDepth, 2 ** -19, 2 ** -126, NaN, NaN, NaN);
  executor.dispatchWorkgroups('main', 1, {0: {0: values}}, {constants: {MAXIMUM_ITERATIONS: 32}});
  const expected = SUBNORMAL_CONDUCTIVITY_TIME_INFILTRATED_FRACTION;
  expect(Math.abs(values[4] / rainDepth / expected - 1)).toBeLessThan(2e-6);
  expect(Math.abs(values[5] / rainDepth / (1 - expected) - 1)).toBeLessThan(2e-6);
  expect(values[6]).toBeGreaterThan(0);
  expect(values[6]).toBeLessThan(32);
});

it('preserves both high and low words while replaying quarter-ulp increments below 2^-103', () => {
  const executor = createInfiltrationProbe(/* wgsl */ `
${INFILTRATION_STEP_WGSL}
@group(0) @binding(0) var<storage, read_write> values: array<f32>;
@compute @workgroup_size(1) fn main() {
  let rain = advanceEventDepth(vec2<f32>(values[0], values[1]), values[4]);
  let infiltration = advanceEventDepth(vec2<f32>(values[2], values[3]), values[4]);
  values[0] = rain.x;
  values[1] = rain.y;
  values[2] = infiltration.x;
  values[3] = infiltration.y;
}`);
  const initial = 2 ** -80;
  const increment = 2 ** -105;
  const values = Float32Array.of(initial, 0, initial, 0, increment);
  for (let step = 1; step <= 4; step++) {
    executor.dispatchWorkgroups('main', 1, {0: {0: values}});
    const total = initial + step * increment;
    const high = Math.fround(total);
    const low = total - high;
    expect([...values.slice(0, 4)]).toEqual([high, low, high, low]);
  }
});

it('preserves SCS interval partition when binary64 event totals coincide', () => {
  const prior = {rainfall: 16, infiltration: 0};
  const rainRate = 2 ** -31;
  const timeStep = 2 ** -19;
  const impervious = stepInfiltrationOnCPU(
    prior,
    {method: 'scs-curve-number', curveNumber: 100},
    rainRate,
    timeStep
  );
  expect(impervious.rainfall).toBe(16);
  expect(impervious.infiltrationRate).toBe(0);
  expect(impervious.rainfallExcessRate).toBe(rainRate);
  const permeable = stepInfiltrationOnCPU(
    prior,
    {method: 'scs-curve-number', curveNumber: 75},
    rainRate,
    timeStep
  );
  expect(permeable.rainfall).toBe(16);
  expect(permeable.rainfallExcessRate).toBeGreaterThan(0.99 * rainRate);
  expect(permeable.rainfallExcessRate).toBeLessThan(rainRate);
  expect(permeable.infiltrationRate).toBeGreaterThan(0);
  expect(
    Math.abs((permeable.rainfallExcessRate + permeable.infiltrationRate) / rainRate - 1)
  ).toBeLessThan(1e-14);
});
