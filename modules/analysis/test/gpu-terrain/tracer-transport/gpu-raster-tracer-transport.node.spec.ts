// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterTracerTransport,
  getGPURasterTracerTransportParameterValues,
  GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT,
  GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS,
  GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH,
  type GPURasterTracerTransportProps,
  type GPURasterTracerTransportSettings
} from '../../../src/gpu-terrain/tracer-transport';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  computeTracerTransportOnCPU,
  makeBoundaryDecayCase,
  makeGaussianTransportCase,
  makeIncreasingLatitudeTransportCase,
  makeLargeDecayCase,
  makeLongIntervalCase,
  makeRotatingConeCase,
  makeRunoffHandoffCase,
  makeSmallCarrierCase,
  makeSubUlpTransferCase,
  makeTracerCase,
  relativeTracerError
} from './raster-tracer-transport-oracle';

function createProps(
  context: ReturnType<typeof createKernelAuditContext>
): GPURasterTracerTransportProps {
  const floats = () => context.view('float32', 1);
  const words = () => context.view('uint32', 1);
  // Match the runoff producer's single physical discharge buffer, including an unaligned split.
  const faceBuffer = context.buffer(12 * 4);
  return {
    id: 'transport-fixture',
    grid: makeTracerCase(2, 2).grid,
    depth: {
      id: 'depth',
      format: 'float32',
      storage: {kind: 'buffer', values: context.view('float32', 4)}
    },
    mass: context.view('float32', 4),
    faceDischargeX: context.graph.createDataView(faceBuffer, {format: 'float32', length: 6}),
    faceDischargeY: context.graph.createDataView(faceBuffer, {
      format: 'float32',
      byteOffset: 6 * 4,
      length: 6
    }),
    parameters: context.view('float32', GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH),
    maximumIterations: 4,
    output: {
      mass: context.view('float32', 4),
      concentration: context.view('float32', 4),
      validity: context.view('uint32', 4),
      status: {
        complete: words(),
        approximation: words(),
        iterationCount: words(),
        converged: words(),
        iterationLimitReached: words(),
        validity: words(),
        boundViolationCount: words(),
        simulatedTime: floats(),
        massBalance: {
          initialMass: floats(),
          totalMass: floats(),
          inflow: floats(),
          outflow: floats(),
          reactionLoss: floats(),
          residual: floats()
        }
      }
    }
  };
}

it('refuses invalid grid, band and view contracts at construction with named limits', () => {
  const context = createKernelAuditContext('transport-construction');
  try {
    const props = createProps(context);
    const {depth, grid, output} = props;
    const {status} = output;
    const short = context.view('float32', 1);
    const wrong = context.view('uint32', 4) as unknown as GraphDataView<'float32'>;
    const verify = (overrides: Partial<GPURasterTracerTransportProps>, message: string) => {
      const before = getAuditResourceCounts(context);
      expect(() => new GPURasterTracerTransport({...props, ...overrides})).toThrow(
        new RegExp(`^transport-fixture ${message}`)
      );
      expect(getAuditResourceCounts(context)).toEqual(before);
    };
    verify({grid: null as never}, 'grid must supply raster metadata');
    verify({grid: {...grid, width: 0}}, 'grid.width .*1');
    verify({grid: {...grid, height: 1.5}}, 'grid.height .*integer');
    verify(
      {grid: {...grid, width: GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT}},
      'grid cell count .*4194304'
    );
    verify({grid: {...grid, affine: null as never}}, 'grid.affine .*six finite');
    verify({grid: {...grid, affine: [1, 0, 0, 0, -1, NaN]}}, 'grid affine .*six finite');
    verify({grid: {...grid, affine: [0, 0, 0, 0, -1, 0]}}, 'grid.affine .*positive and finite');
    verify({grid: {...grid, affine: [1, 0.25, 0, 0, -1, 0]}}, 'grid.affine .*orthogonal');
    verify(
      {grid: {...grid, pixelInterpretation: 'line' as never}},
      'grid.pixelInterpretation .*area or point'
    );
    verify({cellSizeMode: 'arbitrary' as never}, 'cellSizeMode .*uniform');
    verify(
      {grid: {...grid, affine: [0, 1, 0, 1, 0, 0]}, cellSizeMode: 'geographic'},
      'geographic cell sizes .*axis-aligned'
    );
    verify(
      {grid: {...grid, affine: [1, 0, 0, 0, -1, 91]}, cellSizeMode: 'geographic'},
      'grid.affine geographic row edges .*90'
    );
    verify({boundary: 'reflective' as never}, 'boundary .*closed, open or periodic');
    verify(
      {boundary: 'periodic', cellSizeMode: 'geographic'},
      'cellSizeMode must be uniform for a periodic boundary'
    );
    verify({scheme: 'centered' as never}, 'scheme .*upwind or muscl');
    verify({carrier: 'unknown' as never}, 'carrier .*fixed-depth or continuity');
    verify({maximumIterations: -1}, 'maximumIterations .*0');
    verify(
      {maximumIterations: GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS + 1},
      'maximumIterations .*256'
    );
    verify({depth: null as never}, 'depth must supply a raster band');
    verify({depth: {...depth, id: ''}}, 'depth.id .*nonempty');
    verify(
      {depth: {...depth, storage: {kind: 'texture'} as never}},
      'depth must use a float32 buffer'
    );
    verify({depth: {...depth, scale: 1e50}}, 'depth.scale must be a finite number');
    verify({depth: {...depth, offset: Infinity}}, 'depth.offset must be a finite number');
    verify({depth: {...depth, noDataValue: Infinity}}, 'depth.noDataValue must be a finite number');
    verify(
      {depth: {...depth, storage: {...depth.storage, values: short}}},
      'depth.storage.values must have 4 rows'
    );
    verify(
      {depth: {...depth, storage: {...depth.storage, values: wrong}}},
      'depth.storage.values .*packed.*float32'
    );
    verify(
      {depth: {...depth, validity: context.view('uint32', 3)}},
      'depth.validity must have 4 rows'
    );
    verify({mass: wrong}, 'mass .*packed.*float32');
    verify({faceDischargeX: short}, 'faceDischargeX must have 6 rows');
    verify({faceDischargeY: short}, 'faceDischargeY must have 6 rows');
    verify({parameters: short}, 'parameters must have 12 rows');
    verify({output: null as never}, 'output must supply mass');
    verify({output: {...output, status: null as never}}, 'output.status must supply');
    verify({output: {...output, mass: short}}, 'output.mass must have 4 rows');
    verify({output: {...output, concentration: wrong}}, 'output.concentration .*packed.*float32');
    verify({output: {...output, validity: short as never}}, 'output.validity must have 4 rows');
    verify(
      {output: {...output, mass: props.mass}},
      'outputs must not share buffers with inputs: output.mass conflicts with mass'
    );
    verify(
      {output: {...output, concentration: output.mass}},
      'output.mass.*overlap|.*output.concentration.*overlap'
    );
    verify(
      {output: {...output, status: {...status, truncated: short} as typeof status}},
      'output.status.truncated must be a supported status field'
    );
    verify(
      {output: {...output, status: {...status, complete: short as never}}},
      'output.status.complete .*packed.*uint32'
    );
    verify(
      {output: {...output, status: {...status, simulatedTime: output.mass}}},
      'output.status.simulatedTime must have 1 rows'
    );
    verify(
      {output: {...output, status: {...status, massBalance: null as never}}},
      'output.status.massBalance must supply'
    );
    verify(
      {
        output: {
          ...output,
          status: {
            ...status,
            massBalance: {...status.massBalance, lost: short} as typeof status.massBalance
          }
        }
      },
      'output.status.massBalance.lost must be a supported mass-balance field'
    );
    expect(() => new GPURasterTracerTransport(props)).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('rejects ports with incompatible buffer usage or graph ownership at construction', () => {
  const context = createKernelAuditContext('transport-incompatible-ports');
  try {
    const props = createProps(context);
    const foreign = new GPUCommandGraph(context.device, {id: 'foreign-transport'});
    const length = GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH;
    const importedView = (graph: GPUCommandGraph, id: string, rows: number, usage: number) =>
      graph.createDataView(
        graph.importBuffer({id, byteLength: rows * Float32Array.BYTES_PER_ELEMENT, usage}),
        {format: 'float32', length: rows}
      );
    const copyOnly = importedView(context.graph, 'copy-only-parameters', length, Buffer.COPY_DST);
    const foreignParameters = importedView(foreign, 'parameters', length, Buffer.STORAGE);
    const copyOnlyMass = importedView(context.graph, 'copy-only-mass', 4, Buffer.COPY_DST);
    const foreignMass = importedView(foreign, 'mass', 4, Buffer.STORAGE);

    expect(() => new GPURasterTracerTransport({...props, parameters: copyOnly})).toThrow(
      'transport-fixture parameters buffer usage must include Buffer.STORAGE'
    );
    expect(() => new GPURasterTracerTransport({...props, parameters: foreignParameters})).toThrow(
      'transport-fixture parameters must belong to the same graph as depth'
    );
    expect(
      () => new GPURasterTracerTransport({...props, output: {...props.output, mass: copyOnlyMass}})
    ).toThrow('transport-fixture output.mass buffer usage must include Buffer.STORAGE');
    expect(
      () => new GPURasterTracerTransport({...props, output: {...props.output, mass: foreignMass}})
    ).toThrow('transport-fixture output.mass must belong to the same graph as depth');
    const contributor = new GPURasterTracerTransport(props);
    expect(() => contributor.getCommandNodes(foreign)).toThrow(
      'transport-fixture views must belong to the target graph'
    );
  } finally {
    context.device.destroy();
  }
});

it('packs non-square, north-increasing raster geometry and refuses invalid scalar settings', () => {
  const grid = {...makeTracerCase(3, 2).grid, affine: [5, 0, 30, 0, 2, 60] as const};
  expect([
    ...getGPURasterTracerTransportParameterValues(
      {
        timeStep: 2,
        diffusivity: 0.5,
        decayRate: 0.25,
        settlingVelocity: 0.125,
        dryDepth: 0,
        maximumConcentration: 4,
        boundTolerance: 0.0625,
        inflowConcentration: 3
      },
      grid
    )
  ]).toEqual([5, 2, 60, 64, 2, 0.5, 0.25, 0.125, 0, 4, 0.0625, 3]);
  for (const [key, value] of [
    ['timeStep', 0],
    ['timeStep', Number.MIN_VALUE],
    ['timeStep', 1e50],
    ['diffusivity', -1],
    ['decayRate', NaN],
    ['settlingVelocity', -1],
    ['dryDepth', Infinity],
    ['maximumConcentration', -1],
    ['boundTolerance', -1],
    ['inflowConcentration', -1]
  ] as const satisfies readonly (readonly [keyof GPURasterTracerTransportSettings, number])[]) {
    expect(() => getGPURasterTracerTransportParameterValues({[key]: value}, grid)).toThrow(
      new RegExp(`^GPURasterTracerTransport ${key} must be a finite number in`)
    );
  }
});

it.each([
  ['fixed-depth', 'open'],
  ['continuity', 'open'],
  ['fixed-depth', 'periodic'],
  ['continuity', 'periodic']
] as const)('snapshots graph shape, audits WGSL and gates %s with a %s boundary', (carrier, boundary) => {
  const context = createKernelAuditContext('transport-kernels');
  try {
    const props = createProps(context);
    props.scheme = 'muscl';
    props.boundary = boundary;
    props.carrier = carrier;
    const depth = props.depth.storage.values;
    const residual = props.output.status.massBalance.residual;
    const contributor = new GPURasterTracerTransport(props);
    props.grid.width = 17;
    props.maximumIterations = 0;
    props.scheme = 'upwind';
    props.carrier = carrier === 'continuity' ? 'fixed-depth' : 'continuity';
    props.depth.storage.values = context.view('float32', 17);
    props.output.status.massBalance.residual = context.view('float32', 2);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const predict = nodes.filter(node => node.id.includes('-predict-'));
    const commit = nodes.filter(node => node.id.includes('-commit-'));
    expect(predict).toHaveLength(4);
    expect(commit).toHaveLength(predict.length);
    for (const [index, node] of predict.entries()) {
      expect(node.condition).toMatchObject({mode: 'indirect', byteOffset: index * 12});
      expect(commit[index].condition).toEqual(node.condition);
    }
    expect(nodes.find(node => node.id.endsWith('-initialize'))?.resources).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: depth})])
    );
    expect(nodes.find(node => node.id.endsWith('-publish-ledger'))?.resources).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: residual})])
    );
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('transport-fixture-predict-0')).toContain('const WIDTH: u32 = 2u;');
    const predictor = sources.get('transport-fixture-predict-0');
    expect(predictor).toContain('getReconstructedConcentration');
    expect(predictor?.includes('(column + 1u) % WIDTH')).toBe(boundary === 'periodic');
    expect(predictor?.includes('let inflow = settings')).toBe(boundary === 'open');
    expect(predictor?.includes('current.depth = addRunoffFaceChanges')).toBe(
      carrier === 'continuity'
    );
    expect(sources.get('transport-fixture-commit-0')).toContain(
      '0.5 * (advanced.mass.x - original.mass.x)'
    );
    expect(sources.get('transport-fixture-commit-0')).toContain('reactTracer(transported');
    expect(sources.get('transport-fixture-gate-substeps')).toContain('index < u32(control');
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    context.device.destroy();
  }
});

it('uses signed face flux, keeps wet-to-dry mass, and conserves a closed ledger', () => {
  const result = computeTracerTransportOnCPU(
    makeTracerCase(3, 1, {
      depth: [2, 1, 0],
      mass: [6, 1, 4],
      faceDischargeX: [99, 0.5, 0.25, -99],
      settings: {timeStep: 0.5}
    })
  );
  expect([...result.mass]).toEqual([5.25, 1.625, 4.125]);
  expect([...result.concentration]).toEqual([2.625, 1.625, NaN]);
  expect([...result.validity]).toEqual([1, 1, 0]);
  expect(result.massBalance).toEqual({
    initialMass: 11,
    totalMass: 11,
    inflow: 0,
    outflow: 0,
    reactionLoss: 0,
    residual: 0
  });

  const reverse = computeTracerTransportOnCPU(
    makeTracerCase(1, 2, {
      depth: [2, 1],
      mass: [1, 3],
      faceDischargeY: [0, -0.5, 0],
      settings: {timeStep: 0.5}
    })
  );
  expect([...reverse.mass]).toEqual([1.75, 2.25]);
});

it('limits diffusion by geometry and publishes only the stable prefix at exhaustion', () => {
  const nonSquare = computeTracerTransportOnCPU(
    makeTracerCase(2, 1, {
      grid: {width: 2, height: 1, affine: [2, 0, 0, 0, -3, 0], pixelInterpretation: 'area'},
      depth: [2, 1],
      mass: [6, 1],
      settings: {timeStep: 0.5, diffusivity: 0.5}
    })
  );
  expect([...nonSquare.mass]).toEqual([5.875, 1.125]);
  expect(nonSquare.massBalance.totalMass).toBe(42);

  const limited = computeTracerTransportOnCPU(
    makeTracerCase(3, 3, {
      mass: [0, 0, 0, 0, 1, 0, 0, 0, 0],
      settings: {timeStep: 1, diffusivity: 1},
      maximumIterations: 1
    })
  );
  expect(limited.simulatedTime).toBe(0.245);
  expect(limited.iterationCount).toBe(1);
  expect(limited.iterationLimitReached).toBe(1);
  expect(limited.converged).toBe(0);
  expect(limited.complete).toBe(0);
  expect(limited.mass[4]).toBeCloseTo(0.02, 12);
  expect(limited.mass[3]).toBeCloseTo(0.245, 12);
  expect(limited.massBalance.totalMass).toBeCloseTo(1, 12);
});

it('matches independent WGS84 face transfers with and without diffusion on an increasing-latitude grid', () => {
  const {input, expectedWithDiffusion, expectedAdvectionOnly} =
    makeIncreasingLatitudeTransportCase();
  const diffused = computeTracerTransportOnCPU(input);
  const advected = computeTracerTransportOnCPU({
    ...input,
    settings: {...input.settings, diffusivity: 0}
  });
  expect(diffused.iterationCount).toBe(1);
  expect(advected.iterationCount).toBe(1);
  for (const [cell, expectedMass] of expectedWithDiffusion.entries()) {
    expect(diffused.mass[cell]).toBeCloseTo(expectedMass, 8);
    expect(advected.mass[cell]).toBeCloseTo(expectedAdvectionOnly[cell], 8);
  }
});

it('keeps constant concentration under signed, divergence-free circulation at unequal depths', () => {
  for (const scheme of ['upwind', 'muscl'] as const) {
    const result = computeTracerTransportOnCPU(
      makeTracerCase(2, 2, {
        depth: [1, 2, 3, 4],
        mass: [0.5, 1, 1.5, 2],
        faceDischargeX: [0, 1, 0, 0, -1, 0],
        faceDischargeY: [0, 0, -1, 1, 0, 0],
        scheme,
        settings: {timeStep: 0.75, diffusivity: 0.5}
      })
    );
    expect([...result.concentration]).toEqual([0.5, 0.5, 0.5, 0.5]);
    expect(result.massBalance.totalMass).toBe(5);
    expect(result.complete).toBe(1);
  }
});

it('accounts for inflow, outflow, still-water exponential settling and dry-cell decay', () => {
  const open = computeTracerTransportOnCPU(
    makeTracerCase(1, 1, {
      depth: [2],
      mass: [4],
      faceDischargeX: [1, 0.5],
      boundary: 'open',
      settings: {timeStep: 0.5, inflowConcentration: 3}
    })
  );
  expect(open.massBalance).toEqual({
    initialMass: 4,
    totalMass: 5,
    inflow: 1.5,
    outflow: 0.5,
    reactionLoss: 0,
    residual: 0
  });
  const reacting = computeTracerTransportOnCPU(
    makeTracerCase(3, 1, {
      depth: [2, 0, NaN],
      mass: [2, 2, 2],
      settings: {timeStep: 2, decayRate: 0.125, settlingVelocity: 0.75}
    })
  );
  // The wet-cell exponential is the constant-velocity still-water check in FluxCell verification.
  expect(reacting.mass[0]).toBeCloseTo(2 / Math.E, 12);
  expect(reacting.mass[1]).toBeCloseTo(2 * Math.exp(-0.25), 12);
  expect(reacting.mass[2]).toBe(2);
  expect(reacting.massBalance.residual).toBeCloseTo(0, 12);
});

it('clamps concentration only for flux and reports final violations outside tolerance', () => {
  const result = computeTracerTransportOnCPU(
    makeTracerCase(3, 1, {
      mass: [2, 0, -0.03125],
      faceDischargeX: [0, 1, 0, 0],
      settings: {timeStep: 0.5, maximumConcentration: 1, boundTolerance: 0.0625}
    })
  );
  expect([...result.mass]).toEqual([1.5, 0.5, -0.03125]);
  expect(result.boundViolationCount).toBe(1);
  expect(result.complete).toBe(0);
  expect(result.converged).toBe(1);
  const checkpoint = computeTracerTransportOnCPU(
    makeTracerCase(2, 1, {
      mass: [1.03125, -0.125],
      maximumIterations: 0,
      settings: {timeStep: 0.5, decayRate: 5, maximumConcentration: 1, boundTolerance: 0.0625}
    })
  );
  expect([...checkpoint.mass]).toEqual([1.03125, -0.125]);
  expect(checkpoint.boundViolationCount).toBe(1);
  expect(checkpoint.iterationLimitReached).toBe(1);
  expect(checkpoint.simulatedTime).toBe(0);
});

it('agrees with independent analytic Gaussian and solid-body rotation solutions', () => {
  const gaussian = makeGaussianTransportCase();
  const pulse = computeTracerTransportOnCPU(gaussian.input);
  expect(pulse.complete).toBe(1);
  expect(relativeTracerError(pulse.concentration, gaussian.exact)).toBeLessThan(0.025);
  expect(Math.abs(pulse.massBalance.residual)).toBeLessThan(1e-10);

  const cone = makeRotatingConeCase();
  const rotated = computeTracerTransportOnCPU(cone.input);
  expect(rotated.complete).toBe(1);
  expect(relativeTracerError(rotated.concentration, cone.exact)).toBeLessThan(0.3);
  expect(Math.abs(rotated.massBalance.residual)).toBeLessThan(1e-10);
});

it('reconstructs a monotone face with minmod and averages the two SSP RK2 stages', () => {
  const result = computeTracerTransportOnCPU(
    makeTracerCase(4, 1, {
      mass: [0, 1, 2, 3],
      faceDischargeX: [0, 0, 1, 0, 0],
      scheme: 'muscl',
      settings: {timeStep: 0.5}
    })
  );
  // The predictor exports 0.75, its Euler successor exports 0.1875, and RK2 averages
  // that successor with the initial state. Piecewise-constant upwind exports 0.5.
  expect([...result.mass]).toEqual([0, 0.53125, 2.46875, 3]);
  expect(result.iterationCount).toBe(1);
});

it('accepts disjoint output slices in separate dispatches and refuses overlap within a dispatch', () => {
  const context = createKernelAuditContext('transport-sliced-status');
  try {
    const props = createProps(context);
    const status = props.output.status;
    const packed = context.buffer(8);
    status.complete = context.graph.createDataView(packed, {format: 'uint32', length: 1});
    status.simulatedTime = context.graph.createDataView(packed, {
      format: 'float32',
      byteOffset: 4,
      length: 1
    });
    expect(() => new GPURasterTracerTransport(props).getCommandNodes(context.graph)).not.toThrow();

    status.converged = context.graph.createDataView(packed, {
      format: 'uint32',
      byteOffset: 4,
      length: 1
    });
    status.simulatedTime = context.view('float32', 1);
    expect(() => new GPURasterTracerTransport(props)).toThrow(
      /^transport-fixture .*output.status.(?:converged|complete).*aligned binding.*overlap/
    );
  } finally {
    context.device.destroy();
  }
});

it('converges to the balanced boundary integral when reaction runs in every substep', () => {
  const input = makeBoundaryDecayCase();
  const coarse = computeTracerTransportOnCPU(input);
  const analytic = -8 * Math.expm1(-1);
  const coarseQuadrature = analytic / (-9 * Math.expm1(-1 / 9));
  expect(coarse.iterationCount).toBe(9);
  expect(coarse.mass[0]).toBeCloseTo(Math.exp(-1), 12);
  expect(coarse.massBalance.inflow).toBeCloseTo(coarseQuadrature, 12);
  expect(coarse.massBalance.outflow).toBeCloseTo(coarseQuadrature, 12);

  const fineCount = 16;
  const settings = {...input.settings, timeStep: 1 / fineCount};
  let mass = [...input.mass];
  let inflow = 0;
  let outflow = 0;
  for (let interval = 0; interval < fineCount; interval++) {
    const fine = computeTracerTransportOnCPU({...input, settings, mass});
    expect(fine.iterationCount).toBe(1);
    mass = Array.from(fine.mass);
    inflow += fine.massBalance.inflow;
    outflow += fine.massBalance.outflow;
  }
  const fineQuadrature = analytic / (-fineCount * Math.expm1(-1 / fineCount));
  expect(inflow).toBeCloseTo(fineQuadrature, 6);
  expect(outflow).toBeCloseTo(fineQuadrature, 6);
  expect(Math.abs(outflow - analytic)).toBeLessThan(
    0.58 * Math.abs(coarse.massBalance.outflow - analytic)
  );
});

it('matches both mass and concentration after a two-cell runoff redistribution', () => {
  for (const scheme of ['upwind', 'muscl'] as const) {
    const result = computeTracerTransportOnCPU(makeRunoffHandoffCase(scheme));
    expect(result.complete).toBe(1);
    expect(result.mass[0]).toBeCloseTo(1 - Math.fround(0.99), 12);
    expect(result.mass[1]).toBeCloseTo(1 + Math.fround(0.99), 12);
    for (const concentration of result.concentration) expect(concentration).toBeCloseTo(1, 12);
  }
});

it('matches analytic equilibria and transfers at extreme mass, time and carrier scales', () => {
  const smallCarrier = computeTracerTransportOnCPU(makeSmallCarrierCase());
  expect([...smallCarrier.mass]).toEqual([0.5, 0.5]);
  expect(smallCarrier.complete).toBe(1);
  const long = computeTracerTransportOnCPU(makeLongIntervalCase());
  expect(long.statusValidity).toBe(1);
  expect(long.iterationLimitReached).toBe(1);
  expect(long.simulatedTime).toBe(0.245);
  expect(long.mass[0]).toBeCloseTo(0.02, 12);
  const decayed = computeTracerTransportOnCPU(makeLargeDecayCase());
  expect(decayed.mass[0] / (Math.fround(1e30) * Math.exp(-110))).toBeCloseTo(1, 12);

  const rounding = computeTracerTransportOnCPU(makeSubUlpTransferCase());
  expect(rounding.iterationCount).toBe(256);
  expect(rounding.mass[1]).toBeCloseTo(3 * 2 ** -19, 10);
  expect(rounding.massBalance.totalMass).toBeCloseTo(1, 12);
  expect(rounding.massBalance.residual).toBeCloseTo(0, 12);
});

it('uses the packed dry threshold and emits an invalid checkpoint for bad inputs', () => {
  const input = makeBoundaryDecayCase();
  const dry = computeTracerTransportOnCPU({
    ...input,
    depth: [0.1],
    settings: {...input.settings, dryDepth: 0.1}
  });
  expect([...dry.validity]).toEqual([0]);
  expect(dry.complete).toBe(1);
  for (const invalid of [{depth: [-1]}, {mass: [NaN]}, {faceDischargeX: [8, Infinity]}]) {
    const result = computeTracerTransportOnCPU({...input, ...invalid});
    expect(result).toMatchObject({
      iterationCount: 0,
      iterationLimitReached: 0,
      simulatedTime: 0,
      complete: 0,
      converged: 0,
      statusValidity: 0,
      massBalance: {inflow: 0, outflow: 0, reactionLoss: 0, residual: 0}
    });
    expect([...result.validity]).toEqual([0]);
  }
});
