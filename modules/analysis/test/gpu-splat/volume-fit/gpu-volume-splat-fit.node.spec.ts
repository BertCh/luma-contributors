// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUVolumeSplatFit,
  getGPUVolumeSplatFitParameterValues,
  type GPUVolumeSplatFitProps
} from '../../../src/splat-analysis/volume-fit/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createNullWebGPUDevice,
  getGPUCommandNodePipelineKeys,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  drawReferenceRank,
  evaluateGaussianSum,
  fitReferenceVolume,
  measureReferenceVolume
} from './volume-splat-fit-reference';

const IDENTIFIER = 'volume-fit-test';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `test-volume-fit-view-${viewCount++}`, format, length);
  }
  function props(splatCount = 2): GPUVolumeSplatFitProps {
    return {
      id: IDENTIFIER,
      search: 'exhaustive',
      dimensions: [3, 1, 1],
      splatCount,
      batchSize: 3,
      maximumIterations: 2,
      volume: {values: view('float32', 3), validity: view('uint32', 3)},
      parameters: view('float32', 9),
      output: {
        splats: {
          positions: view('float32x3', splatCount),
          scales: view('float32x3', splatCount),
          rotations: view('float32x4', splatCount),
          opacities: view('float32', splatCount)
        },
        densityScale: view('float32', 1),
        error: {
          maximumAbsoluteError: view('float32', 1),
          rootMeanSquaredError: view('float32', 1),
          peakSignalToNoiseRatio: view('float32', 1),
          validCount: view('uint32', 1),
          precisionLimited: view('uint32', 1)
        },
        status: {
          validity: view('uint32', 1),
          iterationCount: view('uint32', 1),
          converged: view('uint32', 1),
          iterationLimitReached: view('uint32', 1),
          invalidCount: view('uint32', 1),
          approximation: view('uint32', 1)
        }
      }
    };
  }
  return {device, graph, props, view};
}

it('refuses invalid shapes, coordinate contexts, packed views and unsupported status', () => {
  const {device, props, view} = makeFixture();
  try {
    const base = props();
    const packedMismatch = view('uint32', 3) as unknown as typeof base.volume.values;
    const cases = [
      [{search: 'grid' as 'exhaustive'}, /search must be 'exhaustive'/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /does not support longitude-latitude coordinates/
      ],
      [{dimensions: [] as unknown as typeof base.dimensions}, /dimensions must have 3 axes/],
      [{dimensions: [1, 1, 8193]}, /dimensions\[2\] must be an integer in \[1, 8192\]/],
      [{dimensions: [128, 128, 65]}, /dimensions voxel count must be an integer in \[1, 1048576\]/],
      [{splatCount: 65}, /splatCount must be an integer in \[1, 64\]/],
      [{batchSize: 257}, /batchSize must be an integer in \[1, 256\]/],
      [{maximumIterations: -1}, /maximumIterations must be an integer in \[0, 128\]/],
      [{maximumIterations: 129}, /maximumIterations must be an integer in \[0, 128\]/],
      [{volume: undefined}, /volume must be given/],
      [{volume: {values: packedMismatch}}, /volume\.values must be packed, uint32-aligned float32/],
      [{volume: {values: view('float32', 2)}}, /volume\.values must have 3 rows/],
      [
        {volume: {...base.volume, validity: view('uint32', 2)}},
        /volume\.validity must have 3 rows/
      ],
      [{parameters: view('float32', 8)}, /parameters must have 9 rows/],
      [{output: undefined}, /output must be given/],
      [{output: {...base.output, splats: undefined}}, /output\.splats must be given/],
      [{output: {...base.output, error: undefined}}, /output\.error must be given/],
      [{output: {...base.output, status: undefined}}, /output\.status must be an object/],
      [
        {
          output: {...base.output, splats: {...base.output.splats, rotations: view('float32x4', 3)}}
        },
        /output\.splats\.rotations must have 2 rows/
      ],
      [
        {output: {...base.output, densityScale: view('float32', 2)}},
        /output\.densityScale must have 1 rows/
      ],
      [
        {output: {...base.output, error: {...base.output.error, validCount: view('uint32', 2)}}},
        /output\.error\.validCount must have 1 rows/
      ],
      [
        {
          output: {
            ...base.output,
            error: {...base.output.error, precisionLimited: view('uint32', 2)}
          }
        },
        /output\.error\.precisionLimited must have 1 rows/
      ],
      [
        {output: {...base.output, status: {...base.output.status, validity: view('uint32', 2)}}},
        /output\.status\.validity must have 1 rows/
      ],
      [
        {output: {...base.output, status: {...base.output.status, overflow: view('uint32', 1)}}},
        /output\.status\.overflow has no writer/
      ]
    ] as const;
    for (const [change, message] of cases) {
      expect(() => new GPUVolumeSplatFit({...base, ...change} as GPUVolumeSplatFitProps)).toThrow(
        new RegExp(`^${IDENTIFIER} ${message.source}`)
      );
    }
  } finally {
    device.destroy();
  }
});

it('rejects aliasing and checks device limits before building scratch', () => {
  const {device, graph, props, view} = makeFixture();
  const other = makeFixture();
  try {
    const base = props();
    const sameInput = props(3);
    sameInput.output.splats.opacities = sameInput.volume.values;
    expect(() => new GPUVolumeSplatFit(sameInput)).toThrow(
      /^volume-fit-test outputs must not share buffers with inputs: output.splats.opacities conflicts with volume.values/
    );
    const aliased = {...base.output.splats, scales: base.output.splats.positions};
    expect(
      () => new GPUVolumeSplatFit({...base, output: {...base.output, splats: aliased}})
    ).toThrow(/^volume-fit-test .*aligned binding.*must not overlap/);
    const shared = view('uint32', 65);
    const coBound = props();
    coBound.output.status.validity = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    coBound.output.splats.opacities = graph.createDataView(shared.buffer, {
      format: 'float32',
      length: 2
    });
    expect(() => new GPUVolumeSplatFit(coBound)).toThrow(
      /^volume-fit-test output\.splats\.opacities must not share a buffer with read-only output\.status\.validity/
    );
    expect(() =>
      new GPUVolumeSplatFit({...base, parameters: other.view('float32', 9)}).getCommandNodes(graph)
    ).toThrow(/^volume-fit-test views must belong to the target graph/);
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 4096}
    });
    expect(() => new GPUVolumeSplatFit(props(64)).getCommandNodes(graph)).toThrow(
      /^volume-fit-test batch terms scratch needs 5388 bytes in one binding \(limit 4096\)/
    );
  } finally {
    other.device.destroy();
    device.destroy();
  }
});

it('packs live settings in float32 and preserves both seed halves', () => {
  expect([
    ...getGPUVolumeSplatFitParameterValues({
      origin: [-2, 7, 3],
      cellSize: 2,
      initialSigma: 1.5,
      learningRate: 0.125,
      tolerance: 0.25,
      seed: 0xfedc0123
    })
  ]).toEqual([-2, 7, 3, 2, 1.5, 0.125, 0.25, 0x0123, 0xfedc]);
  const cases = [
    [{cellSize: 0}, 'cellSize'],
    [{origin: [0, 0, 65537]}, 'origin\\[2\\]'],
    [{initialSigma: 0.125}, 'initialSigma'],
    [{learningRate: 2}, 'learningRate'],
    [{tolerance: NaN}, 'tolerance'],
    [{seed: 0x100000000}, 'seed']
  ] as const;
  for (const [settings, name] of cases) {
    expect(() => getGPUVolumeSplatFitParameterValues(settings)).toThrow(
      new RegExp(`^volume-splat-fit ${name} must be`)
    );
  }
  expect(() =>
    getGPUVolumeSplatFitParameterValues({
      origin: [] as unknown as readonly [number, number, number]
    })
  ).toThrow(/^volume-splat-fit origin must have exactly 3 coordinates/);
});

it('snapshots shapes and nested views, gates the GPU batch work and stays within the node estimate', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const options = props();
    const oldDensity = options.volume.values;
    const oldRotations = options.output.splats.rotations;
    const mutableDimensions: [number, number, number] = [3, 1, 1];
    options.dimensions = mutableDimensions;
    const contributor = new GPUVolumeSplatFit(options);
    mutableDimensions[0] = 7;
    options.volume.values = view('float32', 7);
    options.output.splats.rotations = view('float32x4', 7);
    options.maximumIterations = 0;
    recordWGSLKernelNodes(graph);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    for (const [suffix, original] of [
      ['classify-density', oldDensity],
      ['publish-splats', oldRotations]
    ] as const) {
      const node = nodes.find(candidate => candidate.id === `${IDENTIFIER}-${suffix}`);
      expect(
        node?.resources?.some(resource => 'buffer' in resource && resource.buffer === original)
      ).toBe(true);
    }
    const work = nodes.filter(node =>
      /round-[01]-(sample-and-evaluate|differentiate|sums-tiles|project|adam-update)$/.test(node.id)
    );
    expect(work).toHaveLength(10);
    expect(work.every(node => node.condition?.source === 'gpu')).toBe(true);
    expect(getWGSLKernelNodeRecord(graph, `${IDENTIFIER}-round-0-sums-tiles`)?.indirect).toBe(true);
    expect(nodes.some(node => node.id === `${IDENTIFIER}-final-adam-control`)).toBe(true);
    expect(nodes.some(node => node.id === `${IDENTIFIER}-final-adam-update`)).toBe(false);
    const kernels = getParsedKernelSources(
      nodes.filter(node => !/-scan|-peak|-invalid-count/.test(node.id))
    );
    const batch = kernels.configurations.find(kernel =>
      kernel.id.endsWith('round-0-sample-and-evaluate')
    );
    expect(batch?.constants['COLUMNS']).toBe(3);
    expect(batch?.source).toContain('upperBoundEligiblePrefix');
    expect(kernels.get(`${IDENTIFIER}-round-0-differentiate`)).toContain(
      'scaledGradient * inSigmas * inSigmas'
    );
    for (const {id, source, constants} of kernels.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('covers the scan and reduction command allowance at the maximum voxel count', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const options = props(64);
    options.dimensions = [128, 128, 64];
    options.batchSize = 256;
    options.maximumIterations = 0;
    options.volume = {
      values: view('float32', 1_048_576),
      validity: view('uint32', 1_048_576)
    };
    options.output.error = {
      maximumAbsoluteError: view('float32', 16_384),
      rootMeanSquaredError: view('float32', 16_384),
      peakSignalToNoiseRatio: view('float32', 16_384),
      validCount: view('uint32', 16_384),
      precisionLimited: view('uint32', 16_384)
    };
    const contributor = new GPUVolumeSplatFit(options);
    expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
  } finally {
    device.destroy();
  }
});

it('uses one sampling pipeline configuration across optimizer budgets', () => {
  const first = makeFixture();
  const second = makeFixture();
  try {
    const getSamplingPipelines = (
      fixture: ReturnType<typeof makeFixture>,
      maximumIterations: number
    ) => {
      const contributor = new GPUVolumeSplatFit({...fixture.props(), maximumIterations});
      const nodes = contributor.getCommandNodes(fixture.graph);
      return getGPUCommandNodePipelineKeys(
        nodes.filter(node => node.id.endsWith('sample-and-evaluate'))
      );
    };
    const firstKeys = getSamplingPipelines(first, 1);
    expect(firstKeys.size).toBe(1);
    expect(getSamplingPipelines(second, 7)).toEqual(firstKeys);
  } finally {
    first.device.destroy();
    second.device.destroy();
  }
});

it('pins a minibatch rank that rejects its first Philox word', () => {
  const count = 1_000_000n;
  const firstProduct = 4_135_289_002n * count;
  expect(firstProduct % (1n << 32n)).toBe(130_688n);
  expect((1n << 32n) % count).toBe(967_296n);
  expect(firstProduct >> 32n).toBe(962_822n);
  expect(drawReferenceRank(1943, 0, 0, 4, count)).toBe(161_537n);
});

it('the CPU oracle distinguishes a sum from opacity compositing and predicts the first Adam step', () => {
  const geometry = {centre: [0.5, 0.5, 0.5], sigma: [1, 1, 1]} as const;
  const gaussians = [
    {...geometry, amplitude: 2},
    {...geometry, amplitude: 2}
  ];
  expect(evaluateGaussianSum([0.5, 0.5, 0.5], gaussians)).toBe(4);
  const volume = {dimensions: [3, 1, 1] as const, values: new Float32Array([4, 0, 0])};
  const expectedSquares = 16 * (Math.exp(-1) + Math.exp(-4));
  const report = measureReferenceVolume(volume, gaussians);
  expect(report.tiles[0].maximumAbsoluteError).toBeCloseTo(4 * Math.exp(-0.5), 12);
  expect(report.tiles[0].rootMeanSquaredError).toBeCloseTo(Math.sqrt(expectedSquares / 3), 12);
  expect(report.tiles[0].peakSignalToNoiseRatio).toBeCloseTo(
    10 * Math.log10(16 / (expectedSquares / 3)),
    12
  );
  // At x = 1.5 and 2.5 the residual is positive, so the first update decreases
  // amplitude and x sigma. The centre gradient would move below 0.5 and is projected.
  const fit = fitReferenceVolume(volume, {
    seed: 77,
    initialSigma: 1,
    learningRate: 0.1,
    splatCount: 1,
    batchSize: 3,
    maximumIterations: 1
  });
  expect(fit[0].centre).toEqual([0.5, 0.5, 0.5]);
  expect(fit[0].sigma[0]).toBeCloseTo(Math.exp(-0.1), 7);
  expect(fit[0].sigma.slice(1)).toEqual([1, 1]);
  expect(fit[0].amplitude).toBeCloseTo(3.6, 7);
});
