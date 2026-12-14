// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  getGPUTerrainSedimentTransportParameterValues,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
  GPUTerrainSedimentTransport,
  type GPUTerrainSedimentTransportFlow,
  type GPUTerrainSedimentTransportProps
} from '../../../src/gpu-terrain/sediment-transport/index';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeSedimentReference,
  getSedimentCourantEdgeFixture,
  SEDIMENT_ADVECTION_FIXTURE,
  SEDIMENT_CFL_FIXTURE,
  SEDIMENT_DRY_DISCHARGE_FIXTURE,
  SEDIMENT_EXCHANGE_FIXTURE,
  SEDIMENT_INVALID_FORCING_FIXTURE,
  SEDIMENT_INVALID_STATE_FIXTURE
} from './terrain-sediment-transport-oracle';

function createProps(context: ReturnType<typeof createKernelAuditContext>, width = 2, height = 2) {
  const grid = makeGPURasterMetadata({width, height, origin: [0, 60]});
  const cells = width * height;
  const scalar = () => context.view('float32', 1);
  const word = () => context.view('uint32', 1);
  const elevation = makeGPURasterBand(context.view('float32', cells), grid, {
    validity: context.view('uint32', cells)
  });
  const depth = makeGPURasterBand(context.view('float32', cells), grid, {
    noDataValue: -9999,
    validity: context.view('uint32', cells)
  });
  const flowSteps = [
    {
      depth,
      timeStep: scalar(),
      velocity: context.view('float32x2', cells)
    },
    {
      depth,
      faceDischarge: context.view('float32', (width + 1) * height + width * (height + 1))
    }
  ] satisfies GPUTerrainSedimentTransportFlow[];
  const props = {
    grid,
    elevation,
    sediment: context.view('float32', cells),
    parameters: context.view('float32', GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH),
    flowSteps,
    output: {
      elevation: context.view('float32', cells),
      sediment: context.view('float32', cells),
      validity: context.view('uint32', cells),
      status: {
        complete: word(),
        approximation: word(),
        stepCount: word(),
        validity: word(),
        cflExceeded: word(),
        massBalanceExceeded: word(),
        massBalance: {
          initialMaterial: scalar(),
          storedMaterial: scalar(),
          outflow: scalar(),
          residual: scalar()
        }
      }
    }
  } satisfies GPUTerrainSedimentTransportProps;
  return {props, flowSteps, depth};
}

it('rejects invalid raster, forcing, buffer, and status contracts at construction', () => {
  const context = createKernelAuditContext('sediment-validation');
  const foreign = createKernelAuditContext('sediment-foreign');
  try {
    const {props, flowSteps, depth} = createProps(context);
    const check = (overrides: Partial<GPUTerrainSedimentTransportProps>, message: string) =>
      expect(() => new GPUTerrainSedimentTransport({...props, ...overrides})).toThrow(
        `GPUTerrainSedimentTransport ${message}`
      );
    check({grid: null as unknown as typeof props.grid}, 'grid must supply raster metadata');
    check(
      {
        grid: {...props.grid, affine: null as unknown as typeof props.grid.affine}
      },
      'grid.affine must contain six finite values'
    );
    check(
      {grid: {...props.grid, affine: [1, 0, NaN, 0, 1, 0]}},
      'grid affine must be six finite values'
    );
    check(
      {grid: {...props.grid, affine: [1, 1, 0, 0, 1, 0]}},
      'grid.affine must have orthogonal pixel axes'
    );
    check(
      {grid: {...props.grid, width: GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_CELL_COUNT}},
      'grid cell count'
    );
    check(
      {grid: {...props.grid, affine: [1e9, 0, 0, 0, 1, 0]}},
      'grid.affine axis 0 spacing must be a finite number'
    );
    check(
      {flowSteps: null as unknown as typeof flowSteps},
      'flowSteps must supply an ordered array'
    );
    check(
      {flowSteps: Array(GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT + 1).fill(flowSteps[0])},
      'flowSteps.length'
    );
    check({flowSteps: Array(1)}, 'flowSteps[0] must supply a depth and flow field');
    check(
      {flowSteps: [{depth} as GPUTerrainSedimentTransportFlow]},
      'flowSteps[0] must supply exactly one of velocity and faceDischarge'
    );
    check(
      {
        flowSteps: [
          {
            ...flowSteps[0],
            faceDischarge: context.view('float32', 12)
          } as GPUTerrainSedimentTransportFlow
        ]
      },
      'flowSteps[0] must supply exactly one of velocity and faceDischarge'
    );
    check(
      {
        flowSteps: [
          {depth, velocity: context.view('float32', 4) as unknown as GraphDataView<'float32x2'>}
        ]
      },
      'flowSteps[0].velocity must be packed'
    );
    check(
      {flowSteps: [{depth, faceDischarge: context.view('float32', 11)}]},
      'flowSteps[0].faceDischarge must have 12 rows'
    );
    check(
      {flowSteps: [{depth, velocity: context.view('float32x2', 4), timeStep: props.sediment}]},
      'flowSteps[0].timeStep must have 1 rows'
    );
    check(
      {elevation: null as unknown as typeof props.elevation},
      'elevation must supply a raster band'
    );
    check(
      {elevation: {...props.elevation, format: 'uint32'} as unknown as typeof props.elevation},
      'elevation must use float32 buffer storage'
    );
    check({elevation: {...props.elevation, id: ''}}, 'elevation.id must be nonempty');
    check(
      {elevation: {...props.elevation, scale: 2}},
      'elevation scale and offset must be 1 and 0 when supplied'
    );
    check(
      {elevation: {...props.elevation, noDataValue: Infinity}},
      'elevation.noDataValue must be a finite number'
    );
    check(
      {elevation: {...props.elevation, validity: context.view('uint32', 1)}},
      'elevation.validity must have 4 rows'
    );
    check({parameters: context.view('float32', 1)}, 'parameters must have 11 rows');
    check(
      {sediment: foreign.view('float32', 4)},
      'sediment must belong to the same graph as elevation'
    );
    const noStorage = context.graph.createDataView(
      context.graph.importBuffer({
        id: 'without-storage',
        byteLength: 16,
        usage: Buffer.COPY_DST
      }),
      {format: 'float32', length: 4}
    );
    check({sediment: noStorage}, 'sediment must include Buffer.STORAGE');
    check(
      {output: null as unknown as typeof props.output},
      'output must supply elevation, sediment, validity and status'
    );
    check(
      {
        output: {...props.output, status: null as unknown as typeof props.output.status}
      },
      'output.status must supply sediment status views'
    );
    const extraStatus = {...props.output.status, overflow: context.view('uint32', 1)};
    check({output: {...props.output, status: extraStatus}}, 'output.status.overflow has no writer');
    const massBalance = props.output.status.massBalance;
    check(
      {
        output: {
          ...props.output,
          status: {...props.output.status, massBalance: null as unknown as typeof massBalance}
        }
      },
      'output.status.massBalance must supply material volume views'
    );
    const extraMass = {...massBalance, rain: context.view('float32', 1)};
    check(
      {
        output: {...props.output, status: {...props.output.status, massBalance: extraMass}}
      },
      'output.status.massBalance.rain has no writer'
    );
    check(
      {output: {...props.output, sediment: props.sediment}},
      'output.sediment must use a distinct physical buffer; conflicts with sediment'
    );
    expect(() => new GPUTerrainSedimentTransport(props)).not.toThrow();
  } finally {
    context.device.destroy();
    foreign.device.destroy();
  }
});

it('packs the affine and all seven controls in shader order', () => {
  const grid = makeGPURasterMetadata({width: 2, height: 3, cellSize: [2, 5], origin: [10, 40]});
  const values = getGPUTerrainSedimentTransportParameterValues(
    {
      timeStep: 0.5,
      sedimentCapacity: 2,
      erosionRate: 3,
      depositionRate: 4,
      maximumBedChange: 0.125,
      dryDepth: 0.25,
      massTolerance: 0
    },
    grid
  );
  expect([...values]).toEqual([2, 5, 40, 25, 0.5, 2, 3, 4, 0.125, 0.25, 0]);
  for (const [name, value] of [
    ['timeStep', 0],
    ['sedimentCapacity', -1],
    ['erosionRate', 1e10],
    ['depositionRate', NaN],
    ['maximumBedChange', -1],
    ['dryDepth', 0],
    ['massTolerance', Infinity]
  ] as const) {
    expect(() => getGPUTerrainSedimentTransportParameterValues({[name]: value}, grid)).toThrow(
      `GPUTerrainSedimentTransport ${name} must be a finite number`
    );
  }
});

it('captures exactly the validated number of indexed flow entries', () => {
  const context = createKernelAuditContext('sediment-step-snapshot');
  try {
    const {props, flowSteps, depth} = createProps(context);
    const template = flowSteps[0];
    const baseline = new GPUTerrainSedimentTransport({...props, flowSteps: [template]});
    const repeated = [template];
    Object.defineProperty(repeated, Symbol.iterator, {
      value: function* () {
        for (let step = 0; step <= GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT; step++) {
          yield template;
        }
      }
    });
    const growing: GPUTerrainSedimentTransportFlow[] = [
      {
        ...template,
        get depth() {
          growing.push(...Array(GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT).fill(template));
          return depth;
        }
      }
    ];
    for (const [index, sequence] of [repeated, growing].entries()) {
      const id = `sediment-indexed-${index}`;
      const contributor = new GPUTerrainSedimentTransport({...props, id, flowSteps: sequence});
      expect(contributor.estimatedCommandNodeCount).toBe(baseline.estimatedCommandNodeCount);
      const nodes = contributor.getCommandNodes(context.graph);
      expect(
        nodes.filter(node => node.id.startsWith(`${id}-step-`) && node.id.endsWith('-commit'))
      ).toHaveLength(1);
    }
    expect(growing).toHaveLength(GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT + 1);
  } finally {
    context.device.destroy();
  }
});

it('allows writable-status metadata and rejects destinations inserted by supported getters', () => {
  const context = createKernelAuditContext('sediment-writable-status');
  try {
    const {props} = createProps(context);
    const original = props.output.status;
    const labeled = {
      ...original,
      label: 'run A',
      massBalance: {...original.massBalance, label: 'cubic meters'}
    };
    expect(
      () =>
        new GPUTerrainSedimentTransport({
          ...props,
          output: {...props.output, status: labeled}
        })
    ).not.toThrow();

    const lateStatus = {
      ...original,
      get validity() {
        Object.defineProperty(this, 'unexpected', {value: original.validity});
        return original.validity;
      }
    };
    expect(
      () =>
        new GPUTerrainSedimentTransport({
          ...props,
          output: {...props.output, status: lateStatus}
        })
    ).toThrow('GPUTerrainSedimentTransport output.status.unexpected was added or removed');

    const lateMass = {
      ...original.massBalance,
      get residual() {
        Object.defineProperty(this, 'unexpected', {value: original.massBalance.residual});
        return original.massBalance.residual;
      }
    };
    expect(
      () =>
        new GPUTerrainSedimentTransport({
          ...props,
          output: {...props.output, status: {...original, massBalance: lateMass}}
        })
    ).toThrow(
      'GPUTerrainSedimentTransport output.status.massBalance.unexpected was added or removed'
    );
  } finally {
    context.device.destroy();
  }
});

it('reserves internal IDs even when the caller has imported plain owner-prefixed buffers', () => {
  const context = createKernelAuditContext('sediment-resource-names');
  try {
    const {props} = createProps(context);
    const state = context.graph.importBuffer({
      id: 'river-state',
      byteLength: 16,
      usage: Buffer.STORAGE
    });
    context.graph.importBuffer({id: 'river-dispatch', byteLength: 16, usage: Buffer.STORAGE});
    const sediment = context.graph.createDataView(state, {format: 'float32', length: 4});
    const nodes = new GPUTerrainSedimentTransport({
      ...props,
      id: 'river',
      sediment
    }).getCommandNodes(context.graph);
    const initialize = nodes.find(node => node.id === 'river-initialize-cells');
    expect(
      initialize?.resources?.some(resource => 'buffer' in resource && resource.buffer === sediment)
    ).toBe(true);
    expect(nodes.some(node => node.id.startsWith('river-internal-check-initial-state'))).toBe(true);
    expect(nodes.find(node => node.id === 'river-step-0-trial')).toMatchObject({
      type: 'compute',
      condition: {buffer: {id: 'river-internal-dispatch'}}
    });
  } finally {
    context.device.destroy();
  }
});

it('declares both forcing variants, snapshots mutable ports, and gates the trial and commit kernels', () => {
  const context = createKernelAuditContext('sediment-kernels');
  try {
    const {props, flowSteps, depth} = createProps(context, 257, 2);
    const residual = props.output.status.massBalance.residual;
    const contributor = new GPUTerrainSedimentTransport({...props, cellSizeMode: 'geographic'});
    flowSteps.pop();
    props.grid.width = 1;
    depth.noDataValue = -5;
    props.output.status.massBalance.residual = props.sediment;
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const name = (suffix: string) => `GPUTerrainSedimentTransport-${suffix}`;
    expect(sources.get(name('step-0-prepare-flow'))).toContain('2u * index');
    expect(sources.get(name('step-0-prepare-flow'))).toContain('-9999.0');
    expect(sources.get(name('step-0-face-flux'))).toContain('const WIDTH: u32 = 257u');
    expect(sources.get(name('step-0-trial'))).toContain('exceedsDonorBudget');
    expect(sources.get(name('step-1-face-flux'))).toContain(
      'waterDischarge[waterDischargeOffset + index]'
    );
    expect(sources.get(name('publish-material'))).toContain(
      'combineMaterial(stored, initial, true)'
    );
    const publication = nodes.find(node => node.id === name('publish-material'));
    expect(
      publication?.resources?.some(resource => 'buffer' in resource && resource.buffer === residual)
    ).toBe(true);
    expect(
      publication?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === props.sediment
      )
    ).toBe(false);
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(7);
    }
    for (const suffix of ['prepare-flow', 'face-flux', 'trial', 'apply-exchange', 'commit']) {
      expect(nodes.find(node => node.id === name(`step-0-${suffix}`))).toMatchObject({
        type: 'compute',
        condition: {source: 'gpu', mode: 'indirect'}
      });
    }
  } finally {
    context.device.destroy();
  }
});

it('rejects impossible dry discharge and distinguishes exact Courant equality from a half-ulp excess', () => {
  const dry = computeSedimentReference(SEDIMENT_DRY_DISCHARGE_FIXTURE);
  expect(dry).toMatchObject({usable: false, cflExceeded: 1, stepCount: 0, sediment: [1, 0]});
  const equal = computeSedimentReference(getSedimentCourantEdgeFixture(0));
  expect(equal).toMatchObject({
    usable: true,
    cflExceeded: 0,
    stepCount: 1,
    sediment: [0, 0.5, 0.5, 0]
  });
  const excess = computeSedimentReference(getSedimentCourantEdgeFixture(2 ** -24));
  expect(excess).toMatchObject({
    usable: false,
    cflExceeded: 1,
    stepCount: 0,
    sediment: [1, 0, 0, 0]
  });
});

it('distinguishes an invalid initial row from rejected forcing after a valid step', () => {
  const invalidState = computeSedimentReference(SEDIMENT_INVALID_STATE_FIXTURE);
  expect(invalidState).toMatchObject({
    usable: false,
    cflExceeded: 0,
    stepCount: 0,
    validity: [0],
    initialMaterial: 0,
    storedMaterial: 0
  });
  expect(invalidState.elevation).toEqual([NaN]);
  expect(invalidState.sediment).toEqual([NaN]);
  const invalidForcing = computeSedimentReference(SEDIMENT_INVALID_FORCING_FIXTURE);
  expect(invalidForcing).toMatchObject({
    usable: false,
    cflExceeded: 0,
    stepCount: 1,
    validity: [1, 1],
    elevation: [0, 0],
    sediment: [0.75, 0.25]
  });
});

it('matches hand-calculated exchange, signed two-axis advection and the accepted prefix', () => {
  const exchange = computeSedimentReference(SEDIMENT_EXCHANGE_FIXTURE);
  expect(exchange.elevation).toEqual([3.75, 2.25]);
  expect(exchange.sediment).toEqual([0.25, 1.75]);
  expect(exchange.initialMaterial).toBe(16);
  expect(exchange.residual).toBe(0);
  expect(computeSedimentReference(SEDIMENT_ADVECTION_FIXTURE).sediment).toEqual([
    4.5, 5.25, 1.5, 0.75
  ]);
  const partial = computeSedimentReference(SEDIMENT_CFL_FIXTURE);
  expect(partial.sediment).toEqual([6, 2, 0, 0]);
  expect(partial.stepCount).toBe(1);
  expect(partial.cflExceeded).toBe(1);
});
