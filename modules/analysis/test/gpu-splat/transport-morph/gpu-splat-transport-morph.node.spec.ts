// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatTransportMorph,
  getGPUSplatTransportMorphParameterValues,
  type GPUSplatTransportMorphProps
} from '../../../src/splat-analysis/transport-morph/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  coincidentAnisotropicScenes,
  getReferenceMarginalError,
  rectangularScenes,
  referenceMorph,
  referencePair,
  splat
} from './splat-transport-morph-reference';

const IDENTIFIER = 'splat-morph-test';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32' | 'unorm8x4'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `morph-test-view-${nextView++}`, format, length);
  }
  function scene(length: number) {
    return {
      positions: view('float32x3', length),
      scales: view('float32x3', length),
      rotations: view('float32x4', length),
      opacities: view('float32', length),
      colors: view('unorm8x4', length),
      mask: view('uint32', length)
    };
  }
  function props(sourceCount = 2, destinationCount = 3): GPUSplatTransportMorphProps {
    const pairCount = sourceCount * destinationCount;
    return {
      id: IDENTIFIER,
      search: 'exhaustive',
      source: scene(sourceCount),
      destination: scene(destinationCount),
      parameters: view('float32', 3),
      maximumIterations: 2,
      output: {
        positions: view('float32x3', pairCount),
        scales: view('float32x3', pairCount),
        rotations: view('float32x4', pairCount),
        opacities: view('float32', pairCount),
        colors: view('float32x4', pairCount),
        transportMass: view('float32', pairCount),
        validity: view('uint32', pairCount),
        sourceRows: view('uint32', pairCount),
        destinationRows: view('uint32', pairCount),
        barycentricPositions: view('float32x3', sourceCount),
        maximumMarginalError: view('float32', 1),
        status: {
          iterationCount: view('uint32', 1),
          converged: view('uint32', 1),
          iterationLimitReached: view('uint32', 1),
          invalidCount: view('uint32', 1),
          unresolvedCount: view('uint32', 1),
          complete: view('uint32', 1),
          approximation: view('uint32', 1)
        }
      }
    };
  }
  return {device, graph, props, view};
}

it('rejects unsupported search, coordinate model, packed formats, sizes and budget', () => {
  const fixture = makeFixture();
  try {
    const {props, view} = fixture;
    const base = props();
    expect(() => new GPUSplatTransportMorph({...base, search: 'grid' as 'exhaustive'})).toThrow(
      /^splat-morph-test search must be 'exhaustive'/
    );
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^splat-morph-test does not support longitude-latitude coordinates/);
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          destinationSpatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^splat-morph-test destinationSpatialContext/);
    const equalArea = {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {id: 'equal-area', kind: 'local-lambert-equal-area'}
    } as const;
    expect(() => new GPUSplatTransportMorph({...base, spatialContext: equalArea})).toThrow(
      /^splat-morph-test measures distance;.*lambert-equal-area/
    );
    expect(
      () => new GPUSplatTransportMorph({...base, destinationSpatialContext: equalArea})
    ).toThrow(/^splat-morph-test destinationSpatialContext measures distance;.*lambert-equal-area/);
    expect(() => new GPUSplatTransportMorph(props(0, 3))).toThrow(
      /^splat-morph-test source\.positions\.length must be an integer in \[1, 64\]/
    );
    expect(() => new GPUSplatTransportMorph(props(2, 65))).toThrow(
      /^splat-morph-test destination\.positions\.length must be an integer in \[1, 64\]/
    );
    expect(() => new GPUSplatTransportMorph({...base, maximumIterations: 257})).toThrow(
      /^splat-morph-test maximumIterations must be an integer in \[0, 256\]/
    );
    expect(
      () => new GPUSplatTransportMorph({...base, source: {...base.source, colors: undefined}})
    ).toThrow(/^splat-morph-test source scene\.colors must be given/);
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          destination: {...base.destination, rotations: view('float32x4', 2)}
        })
    ).toThrow(/^splat-morph-test destination scene\.rotations.*3/);
    expect(() => new GPUSplatTransportMorph({...base, parameters: view('float32', 2)})).toThrow(
      /^splat-morph-test parameters.*3/
    );
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          parameters: view('uint32', 3) as unknown as typeof base.parameters
        })
    ).toThrow(/^splat-morph-test parameters must be packed, uint32-aligned float32 GPU data/);
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          output: {...base.output, validity: view('uint32', 5)}
        })
    ).toThrow(/^splat-morph-test output\.validity.*6/);
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          output: {...base.output, sourceRows: view('uint32', 5)}
        })
    ).toThrow(/^splat-morph-test output\.sourceRows.*6/);
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          output: {
            ...base.output,
            status: {...base.output.status, converged: view('uint32', 2)}
          }
        })
    ).toThrow(/^splat-morph-test output\.status\.converged.*1/);
    const unsupportedStatus = {...base.output.status, overflow: view('uint32', 1)};
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          output: {...base.output, status: unsupportedStatus}
        })
    ).toThrow(/^splat-morph-test output\.status\.overflow is unsupported/);
  } finally {
    fixture.device.destroy();
  }
});

it('rejects logical output aliases, input aliases and incompatible storage usage', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const base = props(1, 2);
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          output: {...base.output, positions: base.destination.positions}
        })
    ).toThrow(/^splat-morph-test outputs must not share buffers with inputs/);
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          output: {...base.output, scales: base.output.positions}
        })
    ).toThrow(
      /^splat-morph-test.*output\.(scales|positions).*logical byte ranges must not overlap/
    );
    const shared = view('float32', 4);
    const opacities = graph.createDataView(shared.buffer, {
      format: 'float32',
      length: 2,
      byteOffset: 8
    });
    const transportMass = graph.createDataView(shared.buffer, {format: 'float32', length: 2});
    expect(
      () =>
        new GPUSplatTransportMorph({
          ...base,
          output: {...base.output, transportMass, opacities}
        })
    ).toThrow(
      /^splat-morph-test output\.opacities must not share a buffer with read-only output\.transportMass/
    );
  } finally {
    device.destroy();
  }
});

it('encodes and validates the three float32 per-frame settings', () => {
  expect([
    ...getGPUSplatTransportMorphParameterValues({t: 0, epsilon: 2, tolerance: 0.01})
  ]).toEqual([0, 2, Math.fround(0.01)]);
  expect(() => getGPUSplatTransportMorphParameterValues({t: 2})).toThrow(
    /^gpu-splat-transport-morph t must be a finite number in \[0, 1\]/
  );
  expect(() => getGPUSplatTransportMorphParameterValues({epsilon: 0})).toThrow(
    /^gpu-splat-transport-morph epsilon must be a finite number in/
  );
  expect(() => getGPUSplatTransportMorphParameterValues({tolerance: NaN})).toThrow(
    /^gpu-splat-transport-morph tolerance must be a finite number in/
  );
});

it('preflights graph membership and pair storage limits before declaring kernels', () => {
  const fixture = makeFixture();
  const other = makeFixture();
  try {
    const base = fixture.props(64, 64);
    expect(() =>
      new GPUSplatTransportMorph({
        ...base,
        parameters: other.view('float32', 3)
      }).getCommandNodes(fixture.graph)
    ).toThrow(/^splat-morph-test views must belong to the target graph/);
    Object.defineProperty(fixture.device, 'limits', {
      value: {...fixture.device.limits, maxStorageBufferBindingSize: 100_000}
    });
    expect(() => new GPUSplatTransportMorph(base).getCommandNodes(fixture.graph)).toThrow(
      /^splat-morph-test pairs needs 131072 bytes in one binding \(limit 100000\)/
    );
  } finally {
    fixture.device.destroy();
    other.device.destroy();
  }
});

it('refuses device limits before reserving scratch and lets the same producer retry', () => {
  const {device, graph, props} = makeFixture();
  try {
    const originalLimits = device.limits;
    const morph = new GPUSplatTransportMorph(props(64, 64));
    const setLimits = (overrides: Partial<typeof originalLimits>) =>
      Object.defineProperty(device, 'limits', {
        value: {...originalLimits, ...overrides},
        configurable: true
      });
    setLimits({maxStorageBuffersPerShaderStage: 7});
    expect(() => morph.getCommandNodes(graph)).toThrow(
      /^splat-morph-test storage bindings must be at most 7/
    );
    setLimits({maxComputeWorkgroupSizeX: 128});
    expect(() => morph.getCommandNodes(graph)).toThrow(
      /^splat-morph-test workgroupSize \(X\) must be at most 128/
    );
    setLimits({maxComputeInvocationsPerWorkgroup: 128});
    expect(() => morph.getCommandNodes(graph)).toThrow(
      /^splat-morph-test workgroupSize \(invocations\) must be at most 128/
    );
    setLimits({maxComputeWorkgroupStorageSize: 512});
    expect(() => morph.getCommandNodes(graph)).toThrow(
      /^splat-morph-test workgroup storage byteLength must be at most 512/
    );
    setLimits({maxComputeWorkgroupsPerDimension: 4});
    expect(() => morph.getCommandNodes(graph)).toThrow(
      /^splat-morph-test dispatch workgroups must be at most 64/
    );
    setLimits({maxBufferSize: 100_000});
    expect(() => morph.getCommandNodes(graph)).toThrow(
      /^splat-morph-test pairs buffer byteLength must be at most 100000/
    );
    setLimits({});
    expect(morph.getCommandNodes(graph)).toHaveLength(morph.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('captures nested destinations, gates all round work and stays inside its node estimate', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const options = props();
    const originalStatus = options.output.status.converged;
    const originalPositions = options.source.positions;
    const morph = new GPUSplatTransportMorph(options);
    options.maximumIterations = 256;
    options.source.positions = view('float32x3', 7);
    options.output.status.converged = view('uint32', 2);
    const nodes = morph.getCommandNodes(graph);
    expect(morph.output.status.converged).toBe(originalStatus);
    expect(
      nodes[0].resources?.some(
        resource => 'buffer' in resource && resource.buffer === originalPositions
      )
    ).toBe(true);
    expect(nodes).toHaveLength(morph.estimatedCommandNodeCount);
    const gated = nodes.filter(
      node =>
        node.id.startsWith(`${IDENTIFIER}-update-`) ||
        node.id.startsWith(`${IDENTIFIER}-publish-plan-`) ||
        node.id.startsWith(`${IDENTIFIER}-measure-marginals-`)
    );
    expect(gated).toHaveLength(8);
    expect(gated.every(node => node.condition?.source === 'gpu')).toBe(true);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.get(`${IDENTIFIER}-prepare-pairs`)).toContain('index % DESTINATION_COUNT');
    expect(kernels.get(`${IDENTIFIER}-center-log-kernel`)).toContain('logKernel - rowMaximum');
    expect(kernels.get(`${IDENTIFIER}-update-source-0`)).toContain('exp(logTerm - maximum)');
    expect(kernels.get(`${IDENTIFIER}-measure-published-marginals`)).toContain('transportMass[');
    expect(kernels.get(`${IDENTIFIER}-prepare-source`)).toContain('unpack4x8unorm');
    for (const {id, source, constants} of kernels.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('anchors the float64 oracle to diagonal geodesics and a rotated 2x2 covariance square root', () => {
  const first = splat([0, 0, 0], {scale: [1, 2, 3]});
  const second = splat([2, 0, 0], {scale: [3, 4, 5]});
  const diagonal = referencePair(first, second, 0.5);
  expect(diagonal.cost).toBeCloseTo(16, 12);
  expect(diagonal.position).toEqual([1, 0, 0]);
  diagonal.covariance.forEach((value, index) => {
    expect(value).toBeCloseTo([4, 0, 0, 0, 9, 0, 0, 0, 16][index], 12);
  });

  const {source, destination} = coincidentAnisotropicScenes();
  const cost = 10 - 2 * Math.sqrt(20.5);
  expect(referencePair(source[0], destination[0], 0.5).cost).toBeCloseTo(cost, 12);
  const epsilon = 0.5;
  const match = 0.5 / (1 + Math.exp(-cost / epsilon));
  const result = referenceMorph(source, destination, 0.5, epsilon, 4, 1e-7);
  expect(result.iterationCount).toBe(1);
  expect(result.mass).toEqual([0.5 - match, match, match, 0.5 - match].map(Math.fround));
});

it('distinguishes a single sweep from convergence in a physical rectangular batch', () => {
  const {source, destination} = rectangularScenes();
  const first = referenceMorph(source, destination, 0.4, 2.5, 1, 1e-6);
  expect(first.converged).toBe(false);
  expect(first.maximumMarginalError).toBeGreaterThan(0.01);
  const final = referenceMorph(source, destination, 0.4, 2.5, 64, 1e-6);
  expect(final.converged).toBe(true);
  expect(final.maximumMarginalError).toBeLessThanOrEqual(1e-6);
  expect(final.pairs).toHaveLength(6);
  expect(final.pairs[3]?.position[0]).toBeCloseTo(1.8, 12);
  expect(final.barycentricPositions[0]).toBeLessThan(final.barycentricPositions[3]);
});

it('anchors the oracle at cost 900, the publication cutoff, invalid rows and zero budget', () => {
  const source = [splat([0, 0, 0])];
  const destination = [splat([30, 0, 0])];
  expect(referenceMorph(source, destination, 0.5, 1, 2, 1e-5).mass).toEqual([1]);

  const separated = [splat([0, 0, 0]), splat([10, 0, 0])];
  const cutoff = referenceMorph(separated, separated, 0.5, 1, 2, 1e-5);
  expect(cutoff.mass).toEqual([0.5, 0, 0, 0.5]);

  const invalid = [splat([0, 0, 0], {scale: [-1, 1, 1]}), splat([3, 0, 0])];
  const eligible = referenceMorph(invalid, destination, 0.5, 1, 2, 1e-5);
  expect(eligible.mass).toEqual([0, 1]);
  expect(eligible.barycentricPositions.slice(0, 3).every(Number.isNaN)).toBe(true);

  const repeated = Array.from({length: 3}, () => splat([32, 0, 0]));
  const zero = referenceMorph(source, repeated, 0.5, 1, 0, 1e-5);
  expect(zero.mass).toEqual(new Array<number>(3).fill(Math.fround(1 / 3)));
  expect(zero.maximumMarginalError).toBe(2 ** -25);
  expect(getReferenceMarginalError(zero.mass, source, repeated)).toBe(2 ** -25);
});
