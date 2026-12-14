// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUTerrainShallowWaterRunoff,
  type GPUTerrainShallowWaterRunoffProps
} from '../../../src/gpu-terrain/surface-runoff/shock-flow/index';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters';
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
  getClosedDryFrontStep,
  getLinearVelocityFaceDischarge,
  getRitterCellAverage,
  getStokerWave,
  getStillWaterDepth
} from './shallow-water-runoff-oracle';

function createProps(
  context: ReturnType<typeof createKernelAuditContext>,
  width = 3,
  height = 2
): GPUTerrainShallowWaterRunoffProps {
  const grid = makeGPURasterMetadata({width, height});
  const cellCount = width * height;
  const persistent = <Format extends 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) =>
    context.graph.createDataView(
      context.graph.importBuffer({
        id: name,
        usage: Buffer.STORAGE,
        byteLength: (format === 'float32' ? 4 : 8) * length
      }),
      {format, length}
    );
  const word = () => context.view('uint32', 1);
  const scalar = () => context.view('float32', 1);
  return {
    id: 'shock-flow-fixture',
    grid,
    elevation: makeGPURasterBand(context.view('float32', cellCount), grid),
    parameters: context.view('float32', GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH),
    stepCount: 1,
    maximumIterations: 2,
    maximumRetries: 1,
    state: {
      depth: persistent('depth', 'float32', cellCount),
      depthRemainder: persistent('remainder', 'float32', cellCount),
      momentum: persistent('momentum', 'float32x2', cellCount),
      faceDischarge: persistent(
        'discharge',
        'float32',
        getGPUTerrainSurfaceRunoffFaceCount(width, height)
      ),
      maximumDepth: persistent('history', 'float32', cellCount)
    },
    output: {
      velocityMagnitude: context.view('float32', cellCount),
      validity: context.view('uint32', cellCount),
      status: {
        complete: word(),
        approximation: word(),
        iterationCount: word(),
        converged: word(),
        iterationLimitReached: word(),
        validity: word(),
        cflExceeded: word(),
        rejectionCount: word(),
        retryLimitReached: word(),
        minimumDurationReached: word(),
        simulatedTime: scalar(),
        lastTimeStep: scalar(),
        massBalance: {
          initialStorage: scalar(),
          stored: scalar(),
          rainIn: scalar(),
          infiltrationLoss: scalar(),
          outflow: scalar(),
          residual: scalar()
        }
      }
    }
  };
}

it('refuses malformed grid, mode and attempt budgets with named limits', () => {
  const context = createKernelAuditContext('shock-flow-limits');
  try {
    const props = createProps(context);
    const check = (override: Partial<GPUTerrainShallowWaterRunoffProps>, message: string) =>
      expect(() => new GPUTerrainShallowWaterRunoff({...props, ...override})).toThrow(
        `shock-flow-fixture ${message}`
      );
    check({grid: {...props.grid, width: 0}}, 'grid.width must be an integer in [1, 16777216]');
    check({grid: undefined as never}, 'grid must supply raster metadata');
    check(
      {grid: {...props.grid, affine: undefined as never}},
      'grid.affine must contain six finite values'
    );
    check({elevation: undefined as never}, 'elevation must supply a raster band');
    check(
      {elevation: {...props.elevation, storage: undefined as never}},
      'elevation.storage must be a buffer or texture'
    );
    check(
      {rainfall: {...props.elevation, storage: {kind: 'buffer'} as never}},
      'rainfall.storage.values must be a view'
    );
    check({state: undefined as never}, 'state must supply depth');
    check({output: undefined as never}, 'output must supply velocityMagnitude');
    check({stepCount: 257}, 'stepCount must be an integer in [0, 256]');
    check({maximumIterations: 265}, 'maximumIterations must be an integer in [0, 264]');
    check({maximumIterations: -1}, 'maximumIterations must be an integer in [0, 264]');
    check({maximumRetries: 9}, 'maximumRetries must be an integer in [0, 8]');
    check({maximumRetries: 0.5}, 'maximumRetries must be an integer in [0, 8]');
    check({timeStepping: 'fixed'}, 'maximumRetries must be an integer in [0, 0]');
    check({boundary: 'periodic' as never}, 'boundary must be closed or open');
    check({timeStepping: 'implicit' as never}, 'timeStepping must be fixed or adaptive');
  } finally {
    context.device.destroy();
  }
});

it('validates packed bindings, persistent state, distinct writable buffers and writable status', () => {
  const context = createKernelAuditContext('shock-flow-views');
  try {
    const props = createProps(context);
    const {state, output} = props;
    const check = (
      override: Partial<GPUTerrainShallowWaterRunoffProps>,
      message: string | RegExp
    ) => expect(() => new GPUTerrainShallowWaterRunoff({...props, ...override})).toThrow(message);
    check(
      {parameters: context.view('float32', 9)},
      'shock-flow-fixture parameters must have 10 rows'
    );
    check(
      {state: {...state, momentum: context.view('float32x2', 5)}},
      'shock-flow-fixture state.momentum must have 6 rows'
    );
    check(
      {state: {...state, momentum: state.depth as unknown as GraphDataView<'float32x2'>}},
      /^shock-flow-fixture state.momentum .*packed.*float32x2/
    );
    check(
      {state: {...state, faceDischarge: context.view('float32', 6)}},
      'shock-flow-fixture state.faceDischarge must have 17 rows'
    );
    check(
      {state: {...state, maximumDepth: context.view('float32', 6)}},
      'shock-flow-fixture state.maximumDepth must use a persistent graph buffer'
    );
    check(
      {output: {...output, velocityMagnitude: state.depth}},
      'shock-flow-fixture output.velocityMagnitude must use a distinct physical buffer; conflicts with state.depth'
    );
    check(
      {output: {...output, validity: context.view('uint32', 5)}},
      'shock-flow-fixture output.validity must have 6 rows'
    );
    check(
      {output: {...output, status: undefined as never}},
      'shock-flow-fixture output.status must supply'
    );
    check(
      {output: {...output, status: {...output.status, massBalance: undefined as never}}},
      'shock-flow-fixture output.status.massBalance must supply'
    );
    check(
      {output: {...output, status: {...output.status, rejectionCount: context.view('uint32', 2)}}},
      'shock-flow-fixture output.status.rejectionCount must have 1 rows'
    );
    const status = {...output.status, overflow: context.view('uint32', 1)};
    check({output: {...output, status}}, 'shock-flow-fixture output.status.overflow has no writer');
    const massBalance = {...output.status.massBalance, seepage: context.view('float32', 1)};
    check(
      {output: {...output, status: {...output.status, massBalance}}},
      'shock-flow-fixture output.status.massBalance.seepage has no writer'
    );
    check(
      {rainfall: {...props.elevation, validity: context.view('uint32', 5)}},
      'shock-flow-fixture rainfall.validity must have 6 rows'
    );
    check(
      {roughness: {...props.elevation, scale: Infinity}},
      'shock-flow-fixture roughness scale and offset must be finite'
    );
  } finally {
    context.device.destroy();
  }
});

it('captures bindings and gates both commits separately from observations of the tentative state', () => {
  const context = createKernelAuditContext('shock-flow-kernels');
  try {
    const props = createProps(context, 17, 17);
    const boundMomentum = props.state.momentum;
    const contributor = new GPUTerrainShallowWaterRunoff(props);
    props.grid.width = 5;
    props.maximumIterations = 1;
    props.state.momentum = context.view('float32x2', 17 * 17);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const predict = sources.get('shock-flow-fixture-attempt-1-predict');
    expect(predict).toContain('const WIDTH: u32 = 17u;');
    expect(predict).toContain('halfDuration');
    expect(predict).toContain('const PREDICTED_WORDS: u32 = 16u;');
    expect(sources.get('shock-flow-fixture-attempt-1-solve-faces')).toContain('fn hllc(');
    expect(sources.get('shock-flow-fixture-measure-retained-faces')).toContain(
      '!isFiniteValue(discharge'
    );
    const decide = sources.get('shock-flow-fixture-attempt-1-decide');
    expect(decide).toContain('commitDispatch');
    expect(decide).toContain('let elapsed = addRunoffChange(');
    expect(decide).toContain('fn addRunoffChange(');
    expect(sources.get('shock-flow-fixture-attempt-2-predict')).toBeUndefined();
    const decision = nodes.findIndex(node => node.id.endsWith('attempt-1-decide'));
    const tentative = nodes.findIndex(node => node.id.endsWith('attempt-1-project-ledger'));
    const cellCommit = nodes.findIndex(node => node.id.endsWith('attempt-1-commit-cells'));
    const faceCommit = nodes.findIndex(node => node.id.endsWith('attempt-1-commit-faces'));
    expect(tentative).toBeGreaterThanOrEqual(0);
    expect(tentative).toBeLessThan(decision);
    expect(decision).toBeLessThan(cellCommit);
    expect(decision).toBeLessThan(faceCommit);
    const isIndirect = (node: (typeof nodes)[number]) =>
      node.type === 'compute' &&
      node.condition?.source === 'gpu' &&
      node.condition.mode === 'indirect';
    expect([tentative, cellCommit, faceCommit].every(index => isIndirect(nodes[index]))).toBe(true);
    expect(
      nodes
        .find(node => node.id.endsWith('publish-cells'))
        ?.resources?.some(resource => 'buffer' in resource && resource.buffer === boundMomentum)
    ).toBe(true);
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
  } finally {
    context.device.destroy();
  }
});

it('pins analytical lake, dry-front and Ritter results independently of the WGSL', () => {
  expect(getStillWaterDepth([0.5, 2.5, 1.5, NaN], 2, [1, 1, 0, 1])).toEqual([1.5, 0, 0, 0]);
  const dryFront = getClosedDryFrontStep(1, 1, 0.06);
  expect(dryFront.depth[0] + dryFront.depth[1]).toBe(1);
  expect(dryFront.depth[1]).toBeCloseTo(0.04 * Math.sqrt(9.81), 12);
  expect(dryFront.normalMomentum[1]).toBeCloseTo(0.1962, 12);
  expect(getLinearVelocityFaceDischarge(0)).toBe(0.75);
  expect(getLinearVelocityFaceDischarge(0.04)).toBeLessThan(0.75);

  // Pick t so that the fan is exactly [-1, 2]. Its mean depth is 1/3, volume 1.
  const time = 1 / Math.sqrt(9.81);
  expect(getRitterCellAverage(-3, -2, time, 1)).toEqual({depth: 1, momentum: 0});
  expect(getRitterCellAverage(2, 3, time, 1)).toEqual({depth: 0, momentum: 0});
  const fan = getRitterCellAverage(-1, 2, time, 1);
  expect(fan.depth).toBeCloseTo(1 / 3, 12);
  expect(fan.momentum).toBeCloseTo(Math.sqrt(9.81) / 6, 12);

  const shock = getStokerWave(1, 0.25);
  expect(shock.depth).toBeGreaterThan(0.5);
  expect(shock.depth).toBeLessThan(0.6);
  // The momentum Rankine–Hugoniot condition across the wet-bed shock.
  expect(shock.shockSpeed * shock.depth * shock.velocity).toBeCloseTo(
    shock.depth * shock.velocity ** 2 + (9.81 / 2) * (shock.depth ** 2 - 0.25 ** 2),
    12
  );
});
