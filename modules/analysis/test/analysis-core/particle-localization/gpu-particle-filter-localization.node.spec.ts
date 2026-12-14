// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPUParticleFilterLocalizationParameterValues,
  getGPUParticleFilterLocalizationRandomKeyValues,
  getGPUParticleFilterLocalizationRangeValues,
  GPUParticleFilterLocalization,
  type GPUParticleFilterLocalizationObservation,
  type GPUParticleFilterLocalizationProps
} from '../../../src/analysis-core/ensemble-kalman/particle-localization/index';
import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/index';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  createKernelAuditContext,
  type KernelAuditContext
} from '../kernel-audit/kernel-audit-context';
import {auditWGSLModule, type WGSLDeclaredBinding} from '../kernel-audit/kernel-audit-wgsl';
import {computeParticleLocalizationOracle} from './particle-localization-oracle';

function createProps(
  context: KernelAuditContext,
  particleCount = 4
): GPUParticleFilterLocalizationProps {
  return {
    particleCount,
    poses: context.view('float32x3', particleCount),
    weights: context.view('float32', particleCount),
    parameters: context.view('float32', 7),
    randomKey: context.view('uint32', 3),
    observation: {kind: 'range', values: context.view('float32x4', 1)},
    output: {
      poses: context.view('float32x3', particleCount),
      weights: context.view('float32', particleCount),
      posteriorWeights: context.view('float32', particleCount),
      ancestorIds: context.view('uint32', particleCount),
      validity: context.view('uint32', particleCount),
      estimate: context.view('float32x3', 1),
      effectiveSampleSize: context.view('float32', 1),
      resampled: context.view('uint32', 1),
      status: {
        approximation: context.view('uint32', 1),
        complete: context.view('uint32', 1),
        invalidCount: context.view('uint32', 1),
        unresolvedCount: context.view('uint32', 1)
      }
    }
  };
}

function createOccupancy(
  context: KernelAuditContext
): Extract<GPUParticleFilterLocalizationObservation, {kind: 'occupancy'}> {
  return {
    kind: 'occupancy',
    grid: {width: 3, height: 2, affine: [0, -2, 12, 2, 0, 20], pixelInterpretation: 'point'},
    band: {
      id: 'occupancy',
      format: 'float32',
      storage: {kind: 'buffer', values: context.view('float32', 6)},
      validity: context.view('uint32', 6),
      noDataValue: -9999
    }
  };
}

it('refuses invalid construction views, ranges and writable aliases with the contributor ID', () => {
  const context = createKernelAuditContext('particle-filter-validation');
  const {device, graph} = context;
  try {
    const props = createProps(context);
    const {output} = props;
    const refuse = (overrides: Partial<GPUParticleFilterLocalizationProps>, message: string) =>
      expect(() => new GPUParticleFilterLocalization({...props, ...overrides})).toThrow(
        `particle-filter-localization ${message}`
      );
    refuse({particleCount: 0}, 'particleCount must be an integer in [1, 4096]');
    refuse({particleCount: 4097}, 'particleCount must be an integer in [1, 4096]');
    refuse(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      'does not support longitude-latitude coordinates'
    );
    refuse(
      {poses: context.view('float32x4', 4) as unknown as GraphDataView<'float32x3'>},
      'poses must be packed'
    );
    refuse({poses: context.view('float32x3', 3)}, 'poses must have 4 rows');
    refuse({weights: context.view('float32', 3)}, 'weights must have 4 rows');
    refuse({parameters: context.view('float32', 6)}, 'parameters must have 7 rows');
    refuse({randomKey: context.view('uint32', 2)}, 'randomKey must have 3 rows');
    refuse(
      {observation: undefined!},
      'observation must provide an occupancy band and grid or one range row'
    );
    refuse(
      {
        observation: {
          ...props.observation,
          kind: 'beacon'
        } as unknown as GPUParticleFilterLocalizationObservation
      },
      'observation.kind must be occupancy or range'
    );
    refuse(
      {
        observation: {
          kind: 'range',
          values: context.view('float32x3', 1) as unknown as GraphDataView<'float32x4'>
        }
      },
      'observation.values must be packed'
    );
    refuse(
      {observation: {kind: 'range', values: context.view('float32x4', 2)}},
      'observation.values must have 1 rows'
    );
    refuse({output: undefined!}, 'output must provide the particle, estimate and status views');
    refuse(
      {output: {...output, status: undefined!}},
      'output.status must provide the named uint32 scalar views'
    );
    for (const [field, format] of [
      ['poses', 'float32x3'],
      ['weights', 'float32'],
      ['posteriorWeights', 'float32'],
      ['ancestorIds', 'uint32'],
      ['validity', 'uint32']
    ] as const) {
      refuse(
        {output: {...output, [field]: context.view(format, 3)}},
        `output.${field} must have at least 4 rows`
      );
    }
    for (const [field, format] of [
      ['estimate', 'float32x3'],
      ['effectiveSampleSize', 'float32'],
      ['resampled', 'uint32']
    ] as const) {
      refuse(
        {output: {...output, [field]: context.view(format, 2)}},
        `output.${field} must have 1 rows`
      );
    }
    refuse(
      {output: {...output, status: {...output.status, complete: context.view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    );
    const unsupportedStatus = {...output.status, overflow: context.view('uint32', 1)};
    refuse(
      {output: {...output, status: unsupportedStatus}},
      'output.status.overflow has no writer'
    );
    refuse(
      {output: {...output, poses: props.poses}},
      'outputs must not share buffers with inputs: output.poses conflicts with poses'
    );
    refuse(
      {output: {...output, posteriorWeights: output.weights}},
      'output.weights chunk 0 and output.posteriorWeights chunk 0 aligned binding byte ranges must not overlap'
    );

    const physical = device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
    const firstHandle = graph.importBuffer(
      {id: 'status-first', byteLength: 260, usage: physical.usage},
      physical
    );
    const secondHandle = graph.importBuffer(
      {id: 'status-second', byteLength: 260, usage: physical.usage},
      physical
    );
    refuse(
      {
        output: {
          ...output,
          status: {
            ...output.status,
            approximation: graph.createDataView(firstHandle, {format: 'uint32', length: 1}),
            complete: graph.createDataView(secondHandle, {
              format: 'uint32',
              byteOffset: 256,
              length: 1
            })
          }
        }
      },
      'output.status.complete and output.status.approximation must use one graph handle'
    );
    const copyBuffer = device.createBuffer({byteLength: 12, usage: Buffer.COPY_DST});
    const copyHandle = graph.importBuffer(
      {id: 'copy-only', byteLength: 12, usage: copyBuffer.usage},
      copyBuffer
    );
    refuse(
      {randomKey: graph.createDataView(copyHandle, {format: 'uint32', length: 3})},
      'randomKey buffer usage must include Buffer.STORAGE'
    );
  } finally {
    device.destroy();
  }
});

it('refuses occupancy shapes and packing outside the affine and raw probability contract', () => {
  const context = createKernelAuditContext('particle-filter-raster-validation');
  try {
    const props = createProps(context);
    const observation = createOccupancy(context);
    const {band, grid} = observation;
    const refuse = (overrides: Partial<typeof observation>, message: string) =>
      expect(
        () =>
          new GPUParticleFilterLocalization({...props, observation: {...observation, ...overrides}})
      ).toThrow(`particle-filter-localization observation.${message}`);
    refuse({grid: undefined!}, 'grid must provide width, height, affine and pixelInterpretation');
    refuse({grid: {...grid, width: 0}}, 'grid.width must be an integer in [1, 16777216]');
    refuse({grid: {...grid, height: 1.5}}, 'grid.height must be an integer in [1, 16777216]');
    refuse(
      {grid: {...grid, width: 16777216}},
      'grid.width * height must be an integer in [1, 16777216]'
    );
    refuse(
      {grid: {...grid, pixelInterpretation: 'corner' as 'area'}},
      'grid.pixelInterpretation must be area or point'
    );
    refuse(
      {grid: {...grid, affine: [1, 0, 0] as unknown as typeof grid.affine}},
      'grid.affine must have six finite coefficients'
    );
    refuse(
      {grid: {...grid, affine: [1, 0, 0, 0, Infinity, 0]}},
      'grid.affine must have six finite coefficients'
    );
    refuse(
      {grid: {...grid, affine: [1, 2, 0, 2, 4, 0]}},
      'grid.affine must have a nonsingular float32 inverse'
    );
    refuse(
      {grid: {...grid, affine: [2 ** -25, 0, 0, 0, 1, 0]}},
      'grid.affine must have a nonsingular float32 inverse'
    );
    refuse(
      {grid: {...grid, affine: [1, 0, 1e9, 0, 1, 0]}},
      'grid.affine originX must be a finite number'
    );
    refuse(
      {grid: {...grid, affine: [1, 0, 0, 0, 1, -1e9]}},
      'grid.affine originY must be a finite number'
    );
    refuse({band: undefined!}, 'band must provide a packed float32 occupancy band');
    refuse({band: {...band, format: 'uint32' as 'float32'}}, 'band.format must be float32');
    refuse(
      {band: {...band, storage: {...band.storage, kind: 'texture' as 'buffer'}}},
      'band.storage must be buffer'
    );
    refuse({band: {...band, scale: 2}}, 'band.scale must be omitted or 1');
    refuse({band: {...band, offset: 1}}, 'band.offset must be omitted or 0');
    refuse({band: {...band, noDataValue: Infinity}}, 'band.noDataValue must be a finite number');
    refuse(
      {band: {...band, storage: {...band.storage, values: context.view('float32', 5)}}},
      'band.storage.values must have 6 rows'
    );
    refuse(
      {band: {...band, validity: context.view('uint32', 5)}},
      'band.validity must have 6 rows'
    );
  } finally {
    context.device.destroy();
  }
});

it('packs the caller-owned parameters and rejects every invalid numeric field', () => {
  expect(getGPUParticleFilterLocalizationParameterValues()).toEqual(
    Float32Array.of(0, 0, 0, 0, 0, 0, 0.5)
  );
  expect(
    getGPUParticleFilterLocalizationParameterValues({
      forward: -1,
      lateral: 2,
      headingDelta: 0.25,
      forwardStandardDeviation: 3,
      lateralStandardDeviation: 4,
      headingStandardDeviation: 0.5,
      resampleThreshold: 0.75
    })
  ).toEqual(Float32Array.of(-1, 2, 0.25, 3, 4, 0.5, 0.75));
  for (const [field, value] of [
    ['forward', Infinity],
    ['lateral', -1e10],
    ['headingDelta', 7],
    ['forwardStandardDeviation', -1],
    ['lateralStandardDeviation', NaN],
    ['headingStandardDeviation', 7],
    ['resampleThreshold', 1.1]
  ] as const) {
    expect(() => getGPUParticleFilterLocalizationParameterValues({[field]: value})).toThrow(
      `particle-filter-localization ${field} must be a finite number`
    );
  }
  expect(
    getGPUParticleFilterLocalizationRandomKeyValues({seed: 0xffffffff, scenario: 3, step: 4})
  ).toEqual(Uint32Array.of(0xffffffff, 3, 4));
  for (const [field, value] of [
    ['seed', -1],
    ['scenario', 0x100000000],
    ['step', 0.5]
  ] as const) {
    expect(() =>
      getGPUParticleFilterLocalizationRandomKeyValues({seed: 1, [field]: value})
    ).toThrow(`particle-filter-localization ${field} must be an integer`);
  }
  const range = {landmarkX: 1, landmarkY: -2, range: 3, standardDeviation: 0.5};
  expect(getGPUParticleFilterLocalizationRangeValues(range)).toEqual(
    Float32Array.of(1, -2, 3, 0.5)
  );
  for (const [field, value] of [
    ['landmarkX', 1e10],
    ['landmarkY', NaN],
    ['range', -1],
    ['standardDeviation', 0]
  ] as const) {
    expect(() => getGPUParticleFilterLocalizationRangeValues({...range, [field]: value})).toThrow(
      `particle-filter-localization ${field} must be a finite number`
    );
  }
});

it('snapshots construction and audits the maximal particle scan and occupancy binding route', () => {
  const context = createKernelAuditContext('particle-filter-maximal');
  try {
    const props = createProps(context, 4096);
    const observation = createOccupancy(context);
    observation.grid.width = 4096;
    observation.grid.height = 4096;
    observation.band.storage.values = context.view('float32', 2 ** 24);
    observation.band.validity = context.view('uint32', 2 ** 24);
    props.observation = observation;
    const contributor = new GPUParticleFilterLocalization(props);
    props.particleCount = 1;
    observation.grid.width = 2;
    observation.band.validity = undefined;
    props.output.status.complete = context.view('uint32', 2);
    const nodes = contributor.getCommandNodes(context.graph);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.includes('prefix-scan'))).toHaveLength(3);
    const score = kernels.find(kernel => kernel.source.includes('fn getObservationScore'))!;
    expect(score.source).toContain('const PARTICLE_COUNT = 4096u;');
    expect(score.source).toContain('const MASS_SCALE = 524288u;');
    expect(score.source).toContain('u32(cell.y) * 4096u');
    expect(score.source).toContain('observationValidity[observationValidityOffset + cellRow]');
    const moments = kernels.find(kernel => kernel.source.includes('let tileRow = workgroupIndex'))!;
    expect(moments.source).toContain('workgroupBarrier()');
    expect(moments.source).not.toContain('if (index >= INVOCATION_COUNT)');
    const publish = kernels.find(kernel => kernel.source.includes('fn upperBoundPrefixes'))!;
    expect(publish.source).toContain('philoxMulHiLo(resampleTotal, randomFraction).x');
    expect(publish.source).toContain('upperBoundPrefixes(0u, PARTICLE_COUNT, threshold)');
    for (const kernel of kernels.filter(kernel => kernel.source.includes('const PARTICLE_COUNT'))) {
      const layout = kernel.shaderLayout as {bindings: WGSLDeclaredBinding[]};
      expect(auditWGSLModule(kernel.source, kernel.constants, layout.bindings), kernel.id).toEqual(
        []
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('matches a hand-computed prior-weighted posterior and uses one shared systematic offset', () => {
  const randomKey = {seed: 13, scenario: 2, step: 7};
  const result = computeParticleLocalizationOracle({
    poses: [
      [0, 0, 0],
      [1, 0, 0],
      [2, 0, 0],
      [3, 0, 0]
    ],
    weights: [3, 1, 3, 1],
    observation: {
      kind: 'occupancy',
      grid: {width: 4, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      values: [0, 0, 0, 0]
    },
    parameters: {resampleThreshold: 1},
    randomKey
  });
  for (const [index, weight] of [3 / 8, 1 / 8, 3 / 8, 1 / 8].entries()) {
    expect(result.posteriorWeights[index]).toBeCloseTo(weight, 14);
  }
  expect(result.effectiveSampleSize).toBeCloseTo(16 / 5, 14);
  expect(result.estimate[0]).toBeCloseTo(1.25, 14);
  const offset = getCounterRandomSample({...randomKey, cell: 0, draw: 3}).uniform;
  // The two fractional boundaries lie exactly halfway inside their strata. Both slots switch
  // together, which would generally fail with a fresh uniform per slot.
  expect(result.ancestorIds).toEqual(offset < 0.5 ? [0, 0, 2, 2] : [0, 1, 2, 3]);
  expect(result.weights).toEqual([0.25, 0.25, 0.25, 0.25]);
});

it('rotates body-frame odometry and detects an undefined circular heading', () => {
  const moved = computeParticleLocalizationOracle({
    poses: [[1, 2, Math.PI / 2]],
    weights: [1],
    observation: {kind: 'range', landmarkX: 0, landmarkY: 0, range: 5, standardDeviation: 1},
    parameters: {forward: 3, lateral: 2, headingDelta: Math.PI},
    randomKey: {seed: 0}
  });
  expect(moved.poses[0][0]).toBeCloseTo(-1, 14);
  expect(moved.poses[0][1]).toBeCloseTo(5, 14);
  expect(moved.poses[0][2]).toBeCloseTo(-Math.PI / 2, 14);
  const opposed = computeParticleLocalizationOracle({
    poses: [
      [1, 0, 0],
      [-1, 0, Math.PI]
    ],
    weights: [1, 1],
    observation: {kind: 'range', landmarkX: 0, landmarkY: 0, range: 1, standardDeviation: 1},
    parameters: {resampleThreshold: 1},
    randomKey: {seed: 0}
  });
  expect(opposed.effectiveSampleSize).toBe(2);
  expect(opposed.resampled).toBe(0);
  expect(opposed.estimate.slice(0, 2)).toEqual([0, 0]);
  expect(opposed.estimate[2]).toBeNaN();
});

it('compares finite occupancy no-data in storage precision before float64 weighting', () => {
  const result = computeParticleLocalizationOracle({
    poses: [
      [0, 0, 0],
      [1, 0, 0]
    ],
    weights: [1, 1],
    observation: {
      kind: 'occupancy',
      grid: {width: 2, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      noDataValue: 0.1,
      values: [Math.fround(0.1), 0]
    },
    parameters: {resampleThreshold: 0},
    randomKey: {seed: 0}
  });
  expect(result.posteriorWeights).toEqual([0, 1]);
  expect(result.ancestorIds).toEqual([0xffffffff, 1]);
});

it('preserves exact prior odds in a common extreme Gaussian tail in the float64 oracle', () => {
  const result = computeParticleLocalizationOracle({
    poses: [
      [0, 0, 0],
      [0, 0, 0]
    ],
    weights: [1, 3],
    observation: {
      kind: 'range',
      landmarkX: 0,
      landmarkY: 0,
      range: 8192,
      standardDeviation: 2 ** -16
    },
    parameters: {resampleThreshold: 0},
    randomKey: {seed: 0}
  });
  expect(result.posteriorWeights[0]).toBeCloseTo(0.25, 14);
  expect(result.posteriorWeights[1]).toBeCloseTo(0.75, 14);
});
