// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it, vi} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUGraphFourier,
  type GPUGraphFourierProps
} from '../../../src/gpu-network/graph-signal-filter/graph-fourier/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  getCycleFourierFixture,
  getWeightedPathFourierFixture,
  projectGraphSignal,
  reconstructGraphSignal
} from './graph-fourier-oracle';

function createContext(vertexCount = 4, modeCount = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `view-${viewCount++}`, format, length);
  const props: GPUGraphFourierProps = {
    id: 'fourier-test',
    signal: view('float32', vertexCount),
    basis: {
      vectors: view('float32', vertexCount * modeCount),
      status: {complete: view('uint32', 1)}
    },
    output: {
      coefficients: view('float32', modeCount),
      basisNormSquared: view('float32', modeCount),
      validity: view('uint32', modeCount),
      status: {
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        inputIncomplete: view('uint32', 1)
      }
    }
  };
  return {device, graph, props, view};
}

type Context = ReturnType<typeof createContext>;

describe('GPUGraphFourier construction', () => {
  const invalidModeCount = /basis\.vectors\.length \/ signal\.length.*\[1, 4\]/;
  const refusals: [string, (context: Context) => void, RegExp][] = [
    [
      'empty signal',
      ({props, view}) => {
        props.signal = view('float32', 0);
      },
      /signal\.length.*\[1, 16384\]/
    ],
    [
      'vertex cap',
      ({props, view}) => {
        props.signal = view('float32', 16_385);
      },
      /signal\.length.*\[1, 16384\]/
    ],
    [
      'signal format',
      ({props, view}) => {
        props.signal = view('uint32', 4) as unknown as GraphDataView<'float32'>;
      },
      /signal must be packed.*float32/
    ],
    ['missing basis', ({props}) => Reflect.deleteProperty(props, 'basis'), /basis must supply/],
    [
      'basis format',
      ({props, view}) => {
        props.basis.vectors = view('uint32', 8) as unknown as GraphDataView<'float32'>;
      },
      /basis\.vectors must be packed.*float32/
    ],
    [
      'basis binding cap',
      ({props, view}) => {
        props.basis.vectors = view('float32', 4_194_305);
      },
      /basis\.vectors\.length must be at most 4194304/
    ],
    [
      'zero modes',
      ({props, view}) => {
        props.basis.vectors = view('float32', 0);
      },
      invalidModeCount
    ],
    [
      'partial mode',
      ({props, view}) => {
        props.basis.vectors = view('float32', 7);
      },
      invalidModeCount
    ],
    [
      'too many modes',
      ({props, view}) => {
        props.basis.vectors = view('float32', 20);
      },
      invalidModeCount
    ],
    [
      'malformed certificate',
      ({props}) => Object.assign(props.basis, {status: null}),
      /basis\.status must supply complete/
    ],
    [
      'certificate format',
      ({props, view}) => {
        props.basis.status!.complete = view('float32', 1) as unknown as GraphDataView<'uint32'>;
      },
      /basis\.status\.complete must be packed.*uint32/
    ],
    [
      'missing certificate word',
      ({props}) => Reflect.deleteProperty(props.basis.status!, 'complete'),
      /basis\.status\.complete must be one packed view/
    ],
    [
      'certificate length',
      ({props, view}) => {
        props.basis.status!.complete = view('uint32', 2);
      },
      /basis\.status\.complete must have 1 rows/
    ],
    [
      'missing output',
      ({props}) => Reflect.deleteProperty(props, 'output'),
      /output must be supplied/
    ],
    [
      'missing status',
      ({props}) => Reflect.deleteProperty(props.output, 'status'),
      /output\.status must supply/
    ],
    [
      'unknown output status',
      ({props, view}) => Object.assign(props.output.status, {overflow: view('uint32', 1)}),
      /output\.status\.overflow is unsupported/
    ],
    [
      'output status installed by a getter',
      ({props, view}) => {
        const {status} = props.output;
        const {complete} = status;
        const overflow = view('uint32', 1);
        Object.defineProperty(status, 'complete', {
          get() {
            Object.assign(status, {overflow});
            return complete;
          }
        });
      },
      /output\.status\.overflow was added or removed/
    ],
    [
      'coefficient length',
      ({props, view}) => {
        props.output.coefficients = view('float32', 1);
      },
      /output\.coefficients must have 2 rows/
    ],
    [
      'norm length',
      ({props, view}) => {
        props.output.basisNormSquared = view('float32', 3);
      },
      /output\.basisNormSquared must have 2 rows/
    ],
    [
      'validity length',
      ({props, view}) => {
        props.output.validity = view('uint32', 1);
      },
      /output\.validity must have 2 rows/
    ],
    [
      'status length',
      ({props, view}) => {
        props.output.status.complete = view('uint32', 2);
      },
      /output\.status\.complete must have 1 rows/
    ],
    [
      'overlapping outputs',
      ({props}) => {
        props.output.basisNormSquared = props.output.coefficients;
      },
      /.*aligned binding byte ranges must not overlap/
    ],
    [
      'output aliases input',
      ({graph, props}) => {
        props.output.coefficients = graph.createDataView(props.signal.buffer, {
          format: 'float32',
          length: 2
        });
      },
      /.*output\.coefficients conflicts with signal/
    ]
  ];

  it.each(refusals)('refuses %s', (_, change, message) => {
    const context = createContext();
    try {
      change(context);
      expect(() => new GPUGraphFourier(context.props)).toThrow(
        new RegExp(`^fourier-test ${message.source}`)
      );
    } finally {
      context.device.destroy();
    }
  });

  it.each([
    ['maxComputeWorkgroupSizeX', 128],
    ['maxComputeInvocationsPerWorkgroup', 128],
    ['maxComputeWorkgroupStorageSize', 1024]
  ] as const)('preflights %s before creating scratch', (name, limit) => {
    const {device, graph, props} = createContext(1, 1);
    const createScratch = vi.spyOn(graph, 'createTransientBuffer');
    try {
      Object.assign(device.limits, {[name]: limit});
      const producer = new GPUGraphFourier(props);
      expect(() => producer.getCommandNodes(graph)).toThrow(
        new RegExp(`^fourier-test .*${name} must be at most ${limit}`)
      );
      expect(createScratch).not.toHaveBeenCalled();
    } finally {
      createScratch.mockRestore();
      device.destroy();
    }
  });

  it('can retry without the certificate on a six-binding device', () => {
    const {device, graph, props} = createContext(1, 1);
    const createScratch = vi.spyOn(graph, 'createTransientBuffer');
    try {
      Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 6});
      const certified = new GPUGraphFourier(props);
      expect(() => certified.getCommandNodes(graph)).toThrow(
        /^fourier-test .*maxStorageBuffersPerShaderStage must be at most 6/
      );
      expect(createScratch).not.toHaveBeenCalled();
      delete props.basis.status;
      const uncertified = new GPUGraphFourier(props);
      expect(uncertified.getCommandNodes(graph).length).toBeGreaterThan(0);
    } finally {
      createScratch.mockRestore();
      device.destroy();
    }
  });

  it.each([
    [16_384, 256, 12],
    [2_048, 2_048, 13]
  ])('snapshots ports and bounds the %i vertex, %i mode declaration', (vertexCount, modeCount, nodeCount) => {
    const {device, graph, props, view} = createContext(vertexCount, modeCount);
    try {
      recordWGSLKernelNodes(graph);
      const {signal} = props;
      const {vectors} = props.basis;
      const certificate = props.basis.status!.complete;
      const {invalidCount} = props.output.status;
      const producer = new GPUGraphFourier(props);
      props.signal = view('float32', 1);
      props.basis.vectors = view('float32', 1);
      props.basis.status!.complete = view('uint32', 2);
      props.output.status.invalidCount = view('uint32', 2);
      const nodes = producer.getCommandNodes(graph);
      expect(producer.vertexCount).toBe(vertexCount);
      expect(producer.modeCount).toBe(modeCount);
      expect(producer.normalization).toBe('orthonormal');
      expect(nodes).toHaveLength(nodeCount);
      expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
      expect(
        nodes.filter(node => node.workload?.operation === 'GPUSegmentedReduction')
      ).toHaveLength(1);
      const projections = nodes.filter(node => node.workload?.operation === 'GPUMatVec');
      expect(projections).toHaveLength(1);
      expect(projections[0].resources).toEqual(
        expect.arrayContaining([
          {buffer: vectors, usage: 'storage-read'},
          {buffer: signal, usage: 'storage-read'}
        ])
      );
      const offsets = getWGSLKernelNodeRecord(graph, 'fourier-test-write-mode-offsets');
      expect(offsets?.constants['INVOCATION_COUNT']).toBe(modeCount + 1);
      expect(offsets?.body).toContain('index * VERTEX_COUNT');
      expect(offsets?.constants['VERTEX_COUNT']).toBe(vertexCount);
      const squares = getWGSLKernelNodeRecord(graph, 'fourier-test-write-squares');
      expect(squares?.constants['INVOCATION_COUNT']).toBe(4_194_304);
      expect(squares?.bindings.find(binding => binding.name === 'basisVectors')?.view).toBe(
        vectors
      );
      const publish = getWGSLKernelNodeRecord(graph, 'fourier-test-publish-modes');
      expect(publish?.bindings.find(binding => binding.name === 'basisComplete')?.view).toBe(
        certificate
      );
      expect(
        publish?.bindings.find(binding => binding.name === 'invalidVertexCount')?.view.buffer
      ).not.toBe(invalidCount.buffer);
      const status = getWGSLKernelNodeRecord(graph, 'fourier-test-publish-status');
      expect(status?.bindings.find(binding => binding.name === 'invalidCount')?.view).toBe(
        invalidCount
      );
    } finally {
      device.destroy();
    }
  });
});

describe('dense graph Fourier oracle', () => {
  it('uses the rounded float32 squared norm for the two-vertex cutoff fixture', () => {
    const basis = Float32Array.of(1, 0.01);
    // The exact norm lies just below 1.0001. The nearest float32 is 839 ULPs above one.
    expect(1 + basis[1] ** 2).toBeLessThan(1.0001);
    expect(839 * 2 ** -23).toBeGreaterThan(1e-4);
    const result = projectGraphSignal(Float32Array.of(1, 2), basis);
    expect(result.complete).toBe(0);
    expect(Array.from(result.validity)).toEqual([0]);
  });

  it('uses the normalized weighted path and a zero-eigenvalue isolate', () => {
    const {signal, basis, laplacian, eigenvalues} = getWeightedPathFourierFixture();
    for (const [mode, eigenvalue] of eigenvalues.entries()) {
      const vector = basis.slice(mode * 4, (mode + 1) * 4);
      for (const [vertex, row] of laplacian.entries()) {
        const product = row.reduce((sum, value, column) => sum + value * vector[column], 0);
        expect(product).toBeCloseTo(eigenvalue * vector[vertex], 6);
      }
    }
    const result = projectGraphSignal(signal, basis);
    const weightedEndpoints = Math.sqrt(2 / 5) + 2 * Math.sqrt(3 / 5);
    const expected = [
      (weightedEndpoints - 3) / Math.SQRT2,
      7,
      Math.sqrt(3 / 5) - 2 * Math.sqrt(2 / 5),
      (weightedEndpoints + 3) / Math.SQRT2
    ];
    result.coefficients.forEach((value, mode) => expect(value).toBeCloseTo(expected[mode], 6));
    const reconstruction = reconstructGraphSignal(4, basis, result.coefficients);
    reconstruction.forEach((value, vertex) => expect(value).toBeCloseTo(signal[vertex], 6));
  });

  it('preserves eigenvalue-one energy when C4 modes rotate', () => {
    const original = getCycleFourierFixture(false);
    const rotated = getCycleFourierFixture(true);
    const first = projectGraphSignal(original.signal, original.basis).coefficients;
    const second = projectGraphSignal(rotated.signal, rotated.basis).coefficients;
    expect(first[1]).toBeCloseTo(Math.SQRT2, 6);
    expect(first[2]).toBeCloseTo(-3 * Math.SQRT2, 6);
    expect(Array.from(second)).toEqual([3, -2, -4, 1]);
    expect(first[1] ** 2 + first[2] ** 2).toBeCloseTo(20, 5);
    expect(second[1] ** 2 + second[2] ** 2).toBe(20);
  });

  it('distinguishes bad basis modes from bad signal vertices and certificates', () => {
    const signal = Float32Array.of(3, 4);
    const basis = Float32Array.of(1, 0, 0, 2);
    const ordinary = projectGraphSignal(signal, basis);
    expect(ordinary.coefficients[0]).toBe(3);
    expect(ordinary.coefficients[1]).toBeNaN();
    expect(Array.from(ordinary.validity)).toEqual([1, 0]);
    const noCertificate = projectGraphSignal(signal, basis, 0);
    expect(noCertificate).toMatchObject({inputIncomplete: 1, complete: 0, invalidCount: 0});
    signal[1] = NaN;
    const invalidSignal = projectGraphSignal(signal, basis, 1);
    expect(invalidSignal).toMatchObject({inputIncomplete: 0, complete: 0, invalidCount: 1});
    expect(invalidSignal.coefficients.every(Number.isNaN)).toBe(true);
  });
});
