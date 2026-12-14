// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
  GPUTerrainSedimentTransport,
  type GPUTerrainSedimentTransportFlow,
  type GPUTerrainSedimentTransportProps,
  type GPUTerrainSedimentTransportWaterSources
} from '../../../src/gpu-terrain/sediment-transport/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CLEAN_RAIN,
  FULL_INFILTRATION,
  INFILTRATION,
  LIMITED_REVERSE_TRANSFER,
  RAIN_AND_DEPOSITION,
  TWO_CELL_WATER_TRANSFER,
  computeSedimentWaterSourceReference
} from './terrain-sediment-water-sources-oracle';

function makeProps(context: ReturnType<typeof createKernelAuditContext>) {
  const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: [2, 2]});
  const cell = () => context.view('float32', 2);
  const scalar = () => context.view('float32', 1);
  const statusWord = () => context.view('uint32', 1);
  const depth = makeGPURasterBand(cell(), grid);
  const waterSources = {
    rainfall: cell(),
    infiltration: cell(),
    rainfallConcentration: cell(),
    depthRemainder: cell(),
    status: {complete: statusWord(), iterationCount: statusWord()}
  };
  const flow = {depth, faceDischarge: context.view('float32', 7), timeStep: scalar(), waterSources};
  const massBalance = {
    initialMaterial: scalar(),
    storedMaterial: scalar(),
    outflow: scalar(),
    residual: scalar(),
    rainIn: scalar(),
    infiltrationLoss: scalar(),
    bedExchange: scalar()
  };
  const props = {
    grid,
    elevation: makeGPURasterBand(cell(), grid),
    sediment: cell(),
    flowSteps: [flow],
    parameters: context.view('float32', GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH),
    output: {
      elevation: cell(),
      sediment: cell(),
      validity: context.view('uint32', 2),
      status: {
        complete: statusWord(),
        approximation: statusWord(),
        validity: statusWord(),
        stepCount: statusWord(),
        cflExceeded: statusWord(),
        massBalanceExceeded: statusWord(),
        massBalance
      }
    }
  } satisfies GPUTerrainSedimentTransportProps;
  return {props, flow, waterSources, massBalance};
}

it('refuses incomplete sourced handoffs and invalid forcing or ledger views at construction', () => {
  const context = createKernelAuditContext('sediment-water-source-validation');
  try {
    const {props, flow, waterSources, massBalance} = makeProps(context);
    const check = (changed: GPUTerrainSedimentTransportFlow, message: string) => {
      expect(() => new GPUTerrainSedimentTransport({...props, flowSteps: [changed]})).toThrow(
        `GPUTerrainSedimentTransport flowSteps[0].${message}`
      );
    };
    check(
      {
        depth: flow.depth,
        velocity: context.view('float32x2', 2),
        waterSources
      } as unknown as GPUTerrainSedimentTransportFlow,
      'waterSources requires faceDischarge forcing'
    );
    check(
      {...flow, waterSources: null as unknown as typeof waterSources},
      'waterSources must supply runoff inputs'
    );
    check(
      {...flow, waterSources: {status: waterSources.status}},
      'waterSources must supply rainfall or infiltration'
    );
    check(
      {
        ...flow,
        waterSources: {...waterSources, sourceOrder: 'unsupported' as 'after-advection'}
      },
      "waterSources.sourceOrder must be 'before-advection' or 'after-advection'"
    );
    check(
      {...flow, waterSources: {...waterSources, rainfall: undefined}},
      'waterSources.rainfallConcentration requires rainfall'
    );
    check({...flow, timeStep: undefined}, 'timeStep is required with waterSources');
    check(
      {
        ...flow,
        waterSources: {...waterSources, status: null as unknown as typeof waterSources.status}
      },
      'waterSources.status must supply runoff complete and iterationCount views'
    );
    for (const name of [
      'rainfall',
      'infiltration',
      'rainfallConcentration',
      'depthRemainder'
    ] as const) {
      check(
        {...flow, waterSources: {...waterSources, [name]: context.view('float32', 1)}},
        `waterSources.${name} must have 2 rows`
      );
    }
    check(
      {
        ...flow,
        waterSources: {
          ...waterSources,
          rainfall: context.view('uint32', 2) as unknown as GraphDataView<'float32'>
        }
      },
      'waterSources.rainfall must be packed'
    );
    for (const name of ['complete', 'iterationCount'] as const) {
      check(
        {
          ...flow,
          waterSources: {
            ...waterSources,
            status: {...waterSources.status, [name]: context.view('uint32', 2)}
          }
        },
        `waterSources.status.${name} must have 1 rows`
      );
    }
    const withMass = (mass: GPUTerrainSedimentTransportProps['output']['status']['massBalance']) =>
      new GPUTerrainSedimentTransport({
        ...props,
        output: {...props.output, status: {...props.output.status, massBalance: mass}}
      });
    for (const name of ['rainIn', 'infiltrationLoss', 'bedExchange'] as const) {
      expect(() => withMass({...massBalance, [name]: undefined})).toThrow(
        `GPUTerrainSedimentTransport output.status.massBalance.${name} is required with waterSources`
      );
    }
    expect(() => withMass({...massBalance, rainIn: props.sediment})).toThrow(
      'GPUTerrainSedimentTransport output.status.massBalance.rainIn must have 1 rows'
    );
    expect(() => withMass({...massBalance, rainIn: flow.timeStep})).toThrow(
      'GPUTerrainSedimentTransport output.status.massBalance.rainIn must use a distinct physical buffer'
    );
  } finally {
    context.device.destroy();
  }
});

it('captures the selected source order and declares the Tier B transport, source and bed passes in order', () => {
  const context = createKernelAuditContext('sediment-after-advection');
  try {
    const {props, flow, waterSources} = makeProps(context);
    const sources: GPUTerrainSedimentTransportWaterSources = {
      ...waterSources,
      sourceOrder: 'after-advection'
    };
    const contributor = new GPUTerrainSedimentTransport({
      ...props,
      flowSteps: [{...flow, waterSources: sources}]
    });
    sources.sourceOrder = 'before-advection';
    const nodes = contributor.getCommandNodes(context.graph);
    const name = (suffix: string) => `${contributor.id}-step-0-${suffix}`;
    const phases = ['face-flux', 'advect', 'apply-water-sources', 'trial', 'apply-exchange'];
    const positions = phases.map(phase => nodes.findIndex(node => node.id === name(phase)));
    expect(positions.every(position => position >= 0)).toBe(true);
    expect(positions).toEqual([...positions].sort((left, right) => left - right));
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.get(name('prepare-flow'))).toContain(
      'depthRemainder[depthRemainderOffset + index]'
    );
    expect(kernels.get(name('advect'))).toContain(
      'addRunoffFaceChanges(localFlow.xz, -movedDepths)'
    );
    expect(kernels.get(name('apply-water-sources'))).toContain('let start = current.xz;');
    expect(kernels.get(name('commit'))).toContain(
      'transportedFlow[transportedFlowOffset + 4u * index + 1u]'
    );
    for (const {id, source} of kernels.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
  } finally {
    context.device.destroy();
  }
});

it('snapshots source and status views and gates external mass booking on commit', () => {
  const context = createKernelAuditContext('sediment-water-source-kernels');
  try {
    const {props, waterSources, massBalance} = makeProps(context);
    const rainfall = waterSources.rainfall;
    const upstreamComplete = waterSources.status.complete;
    const sink = massBalance.infiltrationLoss;
    const contributor = new GPUTerrainSedimentTransport(props);
    waterSources.rainfall = props.sediment;
    waterSources.status.complete = props.output.status.complete;
    massBalance.infiltrationLoss = massBalance.residual;
    const nodes = contributor.getCommandNodes(context.graph);
    const name = (suffix: string) => `${contributor.id}-${suffix}`;
    expect(nodes.findIndex(node => node.id === name('step-0-apply-water-sources'))).toBeLessThan(
      nodes.findIndex(node => node.id === name('step-0-face-flux'))
    );
    const resources = (suffix: string) => nodes.find(node => node.id === name(suffix))?.resources;
    expect(resources('step-0-apply-water-sources')).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: rainfall})])
    );
    expect(resources('step-0-accept')).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: upstreamComplete})])
    );
    expect(resources('publish-external-material')).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: sink})])
    );
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const sourceKernel = sources.get(name('step-0-apply-water-sources'));
    expect(sourceKernel).toContain('let supplied = addRunoffChange');
    expect(sourceKernel).toContain('fraction < MINIMUM_SOURCED_WATER_FRACTION');
    expect(sources.get(name('step-0-face-flux'))).toContain('duration * abs(discharge) / area');
    expect(sources.get(name('step-0-face-flux'))).toContain(
      'fraction < MINIMUM_SOURCED_WATER_FRACTION'
    );
    expect(sources.get(name('step-0-trial'))).toContain(
      'addRunoffFaceChanges(localFlow.xz, -outgoingDepths)'
    );
    expect(sources.get(name('step-0-accept'))).toContain('runoffSteps[runoffStepsOffset] == 1u');
    expect(sources.get(name('step-0-accept'))).toContain(
      'runoffComplete[runoffCompleteOffset] == 1u'
    );
    const commitKernel = sources.get(name('step-0-commit')) ?? '';
    expect(commitKernel).toContain('accumulateMaterialProduct(4u, startingSuspension, area)');
    expect(commitKernel).toContain('accumulateMaterialProduct(4u, rain, area)');
    expect(commitKernel.indexOf('let startingSuspension')).toBeLessThan(
      commitKernel.indexOf('let destination = stateOffset')
    );
    expect(sources.get(name('publish-material'))).toContain(
      'combineMaterial(delta, readMaterial(3u), true)'
    );
    expect(nodes.find(node => node.id === name('step-0-commit'))).toMatchObject({
      type: 'compute',
      condition: {source: 'gpu', mode: 'indirect'}
    });
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
  } finally {
    context.device.destroy();
  }
});

it('matches hand budgets for clean rain, incoming material, and limited infiltration', () => {
  expect(computeSedimentWaterSourceReference(CLEAN_RAIN)).toMatchObject({
    depth: [1.5],
    sediment: [1],
    initialMaterial: 16,
    storedMaterial: 16,
    rainIn: 0,
    residual: 0
  });
  expect(computeSedimentWaterSourceReference(RAIN_AND_DEPOSITION)).toMatchObject({
    depth: [0.5],
    elevation: [3.125],
    sediment: [0.125],
    initialMaterial: 12,
    storedMaterial: 13,
    rainIn: 1,
    infiltrationLoss: 0,
    bedExchange: -0.5,
    residual: 0
  });
  expect(computeSedimentWaterSourceReference(INFILTRATION)).toMatchObject({
    depth: [0.75],
    sediment: [0.75],
    initialMaterial: 16,
    storedMaterial: 15,
    infiltrationLoss: 1,
    residual: 0
  });
  expect(computeSedimentWaterSourceReference(FULL_INFILTRATION)).toMatchObject({
    depth: [0],
    sediment: [0],
    initialMaterial: 14,
    storedMaterial: 12,
    rainIn: 6,
    infiltrationLoss: 8,
    residual: 0
  });
});

it('uses the donor concentration after mixing and moves one material volume in opposite directions', () => {
  expect(computeSedimentWaterSourceReference(TWO_CELL_WATER_TRANSFER)).toMatchObject({
    depth: [1.25, 1.25],
    sediment: [0.625, 0.375],
    initialMaterial: 29,
    storedMaterial: 28,
    infiltrationLoss: 1,
    residual: 0
  });
  expect(computeSedimentWaterSourceReference(LIMITED_REVERSE_TRANSFER)).toMatchObject({
    depth: [1.25, 0],
    sediment: [0.25, 0],
    initialMaterial: 28,
    storedMaterial: 25,
    infiltrationLoss: 3,
    residual: 0
  });
});
