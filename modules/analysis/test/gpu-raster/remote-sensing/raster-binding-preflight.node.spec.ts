// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {
  GPUCommandGraph,
  createTransientView,
  getGPUCommandGraphExecutionPlan,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {WgslReflect} from 'wgsl_reflect';
import {GPURasterConservativeRemapping} from '../../../src/raster-analysis/remote-sensing/gpu-raster-conservative-remapping';
import {GPURasterRegistration} from '../../../src/raster-analysis/remote-sensing/gpu-raster-registration';
import {GPURasterSpectralUnmixing} from '../../../src/raster-analysis/remote-sensing/gpu-raster-spectral-unmixing';
import {GPURasterTexture} from '../../../src/raster-analysis/remote-sensing/gpu-raster-texture';
import {validateRasterRegistrationFFT} from '../../../src/raster-analysis/remote-sensing/raster-binding-validation';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getBatchedMaskedRegistrationNodes} from './remote-sensing-test-utils';

const CASES = [
  'texture',
  'unmixing',
  'remapping-internal',
  'remapping-prepare',
  'remapping-reuse',
  'periodic',
  'masked'
] as const;
type CaseName = (typeof CASES)[number];
type Format = 'float32' | 'float32x2' | 'uint32';
let serial = 0;
function createCase(
  graph: GPUCommandGraph,
  name: CaseName,
  replace?: (name: string, format: Format, length: number) => GraphDataView | undefined,
  dimension = 4,
  upsampleFactor = 1
) {
  const views = new Map<string, GraphDataView>();
  const view = <ViewFormat extends Format>(field: string, format: ViewFormat, length: number) => {
    const result =
      replace?.(field, format, length) ??
      createTransientView(graph, `binding-${serial++}`, format, length);
    views.set(field, result);
    return result as GraphDataView<ViewFormat>;
  };
  let contributor: GPUCommandNodeProducer;
  if (name === 'texture') {
    contributor = new GPURasterTexture({
      grid: makeGPURasterMetadata({width: 2, height: 2}),
      values: view('values', 'float32', 4),
      mask: view('mask', 'uint32', 4),
      levels: 4,
      range: [0, 4],
      radius: 1,
      offset: [1, 0],
      features: view('features', 'float32', 28),
      pairCount: view('pairCount', 'uint32', 4)
    });
  } else if (name === 'unmixing') {
    contributor = new GPURasterSpectralUnmixing({
      cellCount: 2,
      bandCount: 2,
      endmemberCount: 2,
      values: view('values', 'float32', 4),
      endmembers: view('endmembers', 'float32', 4),
      mask: view('mask', 'uint32', 4),
      output: {
        abundances: view('abundances', 'float32', 4),
        residual: view('residual', 'float32', 2),
        status: view('status', 'uint32', 2),
        iterationCounts: view('iterationCounts', 'uint32', 2)
      }
    });
  } else if (name.startsWith('remapping')) {
    const grid = {width: 2, height: 2, origin: [0, 0] as const, spacing: [1, 1] as const};
    contributor = new GPURasterConservativeRemapping({
      source: grid,
      destination: grid,
      normalization: 'covered-area',
      values: view('values', 'float32', 4),
      mask: view('mask', 'uint32', 4),
      ...(name === 'remapping-internal'
        ? {}
        : {
            weightMode: name === 'remapping-reuse' ? ('reuse' as const) : ('prepare' as const),
            preparedWeights: {
              indices: view('indices', 'uint32', 16),
              areas: view('areas', 'float32', 16)
            }
          }),
      output: {
        values: view('result', 'float32', 4),
        coveredArea: view('coveredArea', 'float32', 4),
        status: view('status', 'uint32', 4)
      }
    });
  } else {
    contributor = new GPURasterRegistration({
      mode: name === 'masked' ? 'masked-linear' : 'periodic',
      grid: makeGPURasterMetadata({width: dimension, height: dimension}),
      reference: view('reference', 'float32', dimension ** 2),
      moving: view('moving', 'float32', dimension ** 2),
      upsampleFactor,
      ...(name === 'masked'
        ? {
            referenceMask: view('referenceMask', 'uint32', dimension ** 2),
            movingMask: view('movingMask', 'uint32', dimension ** 2)
          }
        : {}),
      output: {
        shift: view('shift', 'float32x2', 1),
        peak: view('peak', 'float32', 1),
        status: view('status', 'uint32', 1),
        secondPeakRatio: view('secondPeakRatio', 'float32', 1),
        ...(name === 'masked' ? {overlap: view('overlap', 'uint32', 1)} : {})
      }
    });
  }
  return {contributor, views};
}

function expectUnchanged(
  graph: GPUCommandGraph,
  contributor: GPUCommandNodeProducer,
  message: RegExp
) {
  const createBuffer = vi.spyOn(graph, 'createTransientBuffer');
  const createView = vi.spyOn(graph, 'createDataView');
  const add = vi.spyOn(graph, 'add');
  expect(() => contributor.getCommandNodes(graph)).toThrow(message);
  expect(createBuffer).not.toHaveBeenCalled();
  expect(createView).not.toHaveBeenCalled();
  expect(add).not.toHaveBeenCalled();
}

for (const name of CASES) {
  it(`${name}: preflights each caller's aligned binding independently before mutation`, () => {
    const device = createNullWebGPUDevice();
    try {
      const registration = name === 'periodic' || name === 'masked';
      const limit = registration ? 4096 : 192;
      Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: limit});
      const baseline = createCase(new GPUCommandGraph(device), name);
      for (const field of baseline.views.keys()) {
        const graph = new GPUCommandGraph(device);
        const {contributor} = createCase(graph, name, (candidate, format, length) => {
          if (candidate !== field) return;
          const byteOffset = registration ? 4 : 196;
          const badLength = registration ? 1025 : length;
          const bytes = badLength * (format === 'float32x2' ? 8 : 4) + byteOffset;
          const backing = createTransientView(
            graph,
            `oversized-${serial++}`,
            'uint32',
            Math.ceil(bytes / 4)
          );
          return graph.createDataView(backing.buffer, {format, length: badLength, byteOffset});
        });
        expectUnchanged(graph, contributor, new RegExp(`limit ${limit}`));
      }
    } finally {
      device.destroy();
    }
  });
  it(`${name}: rejects missing STORAGE on each caller field before mutation`, () => {
    const device = createNullWebGPUDevice();
    try {
      const baseline = createCase(new GPUCommandGraph(device), name);
      for (const field of baseline.views.keys()) {
        const graph = new GPUCommandGraph(device);
        const {contributor, views} = createCase(graph, name);
        Object.defineProperty(views.get(field)!.buffer, 'usage', {value: Buffer.COPY_SRC});
        expectUnchanged(graph, contributor, /Buffer.STORAGE/);
      }
    } finally {
      device.destroy();
    }
  });
  it(`${name}: accepts valid packed writable subviews with one physical import`, () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      // All outputs in the single-dispatch classes share an import. Registration's status is
      // read-only in periodic finish, so it has its own buffer; ratio is a separate output stage.
      const buffer = device.createBuffer({byteLength: 4096, usage: Buffer.STORAGE});
      const handle = graph.importBuffer(
        {id: `packed-${serial++}`, byteLength: 4096, usage: Buffer.STORAGE},
        buffer
      );
      let byteOffset = 0;
      const writableFields = new Set([
        'features',
        'pairCount',
        'abundances',
        'residual',
        'iterationCounts',
        'result',
        'coveredArea',
        'shift',
        'peak',
        'overlap',
        ...(name === 'periodic' ? [] : ['status'])
      ]);
      try {
        const {contributor} = createCase(graph, name, (field, format, length) => {
          if (!writableFields.has(field)) return;
          const result = graph.createDataView(handle, {format, length, byteOffset});
          byteOffset += 256;
          return result;
        });
        expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
      } finally {
        buffer.destroy();
      }
    } finally {
      device.destroy();
    }
  });
}

it('remapping preflights derived weight scratch even when caller bindings fit', () => {
  const device = createNullWebGPUDevice();
  try {
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 48});
    const graph = new GPUCommandGraph(device);
    expectUnchanged(
      graph,
      createCase(graph, 'remapping-internal').contributor,
      /prepared indices and areas scratch.*64.*limit 48/
    );
  } finally {
    device.destroy();
  }
});

for (const mode of ['periodic', 'masked'] as const) {
  it(`${mode}: preflights nested FFT and refinement scratch before declarations`, () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const {contributor} = createCase(graph, mode, undefined, 4, 32);
      Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 4096});
      expectUnchanged(graph, contributor, /refin.*limit 4096/);
    } finally {
      device.destroy();
    }
    const fftDevice = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(fftDevice);
      const {contributor} = createCase(graph, mode);
      Object.defineProperty(fftDevice.limits, 'maxUniformBufferBindingSize', {value: 16});
      expectUnchanged(graph, contributor, /GPUFFT2D parameter binding/);
    } finally {
      fftDevice.destroy();
    }
  });
}

it.each([
  {width: 4, storage: 128, allocation: 128, uniform: 48},
  {
    width: 4,
    storage: 127,
    allocation: 128,
    uniform: 48,
    error: /GPUFFT2D device limits/
  },
  {
    width: 4,
    storage: 128,
    allocation: 127,
    uniform: 48,
    error: /GPUFFT2D device limits/
  },
  {
    width: 2,
    storage: 32,
    allocation: 32,
    uniform: 48,
    error: /GPUFFT2D parameter allocation/
  },
  {
    width: 2,
    storage: 32,
    allocation: 47,
    uniform: 48,
    error: /GPUFFT2D parameter allocation/
  },
  {
    width: 2,
    storage: 32,
    allocation: 48,
    uniform: 47,
    error: /GPUFFT2D parameter binding/
  },
  {width: 2, storage: 32, allocation: 48, uniform: 48}
])('preflights storage $storage, allocation $allocation and uniform $uniform', limits => {
  const device = createNullWebGPUDevice();
  try {
    Object.defineProperty(device, 'limits', {
      value: {
        ...device.limits,
        maxStorageBufferBindingSize: limits.storage,
        maxBufferSize: limits.allocation,
        maxUniformBufferBindingSize: limits.uniform
      }
    });
    const graph = new GPUCommandGraph(device);
    const check = () =>
      validateRasterRegistrationFFT(graph, 'registration', limits.width, limits.width);
    const createBuffer = vi.spyOn(graph, 'createTransientBuffer');
    const createView = vi.spyOn(graph, 'createDataView');
    const addPass = vi.spyOn(graph, 'addComputePass');
    if (limits.error) expect(check).toThrow(limits.error);
    else expect(check).not.toThrow();
    expect(createBuffer).not.toHaveBeenCalled();
    expect(createView).not.toHaveBeenCalled();
    expect(addPass).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('keeps masked forward-only plans within the three-plane submission budget', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {contributor} = createCase(graph, 'masked', undefined, 256);
    const forwards = contributor
      .getCommandNodes(graph)
      .filter(node => /-masked-(reference|moving)-fft-/.test(node.id));
    for (const node of forwards) graph.add({...node, compile: () => ({encode() {}})});
    const compiled = graph.compile();
    try {
      expect(
        compiled.getExecutionPlan({maximumInvocationCount: 512 * 512 * 3}).oversizedStepCount
      ).toBe(0);
      expect(forwards).toHaveLength(40);
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('the masked parity graph substitutes one six-plane forward and exceeds the three-plane cap', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {contributor} = createCase(graph, 'masked', undefined, 256);
    if (!(contributor instanceof GPURasterRegistration)) {
      throw new Error('Expected a masked registration contributor');
    }
    const nodes = getBatchedMaskedRegistrationNodes(graph, contributor);
    const forwards = nodes.filter(node => node.id.includes('-parity-fft-'));
    expect(forwards).toHaveLength(20);
    expect(nodes.filter(node => /-masked-(reference|moving)-fft-/.test(node.id))).toHaveLength(0);
    for (const node of nodes) graph.add({...node, compile: () => ({encode() {}})});
    const compiled = graph.compile();
    try {
      expect(
        compiled.getExecutionPlan({maximumInvocationCount: 512 * 512 * 6}).oversizedStepCount
      ).toBe(0);
      const forwardIds = new Set(forwards.map(node => node.id));
      const forwardPlan = getGPUCommandGraphExecutionPlan(
        {
          nodes: compiled.preflight.nodes.filter(node => forwardIds.has(node.id)),
          annotatedNodeCount: forwards.length
        },
        {maximumInvocationCount: 512 * 512 * 3}
      );
      expect(forwardPlan.oversizedStepCount).toBe(20);
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('preserves the periodic reference screen workload', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {contributor} = createCase(graph, 'periodic', undefined, 256);
    const node = contributor
      .getCommandNodes(graph)
      .find(node => node.id.endsWith('-reference-nonfinite-count'));
    expect(node?.workload).toMatchObject({
      maximumInvocationCount: 65536,
      readByteLength: 262144,
      writeByteLength: 4
    });
  } finally {
    device.destroy();
  }
});

it('keeps complete masked and periodic registration within their existing submission bounds', () => {
  const device = createNullWebGPUDevice();
  try {
    const masked = new GPUCommandGraph(device);
    createTransientView(masked, 'raster-registration-masked-forward-fft-scratch', 'uint32', 1);
    const {contributor} = createCase(masked, 'masked', undefined, 256);
    const nodes = contributor.getCommandNodes(masked);
    const forwards = nodes.filter(node => /-masked-(reference|moving)-fft-/.test(node.id));
    const inverse = nodes.filter(node => node.id.includes('-inverse-fft-'));
    expect(forwards.filter(node => node.id.includes('-reference-fft-'))).toHaveLength(20);
    expect(forwards.filter(node => node.id.includes('-moving-fft-'))).toHaveLength(20);
    expect(inverse).toHaveLength(20);
    for (const node of forwards) {
      expect(node.workload?.maximumInvocationCount).toBe(512 * 512 * 3);
    }
    for (const node of nodes) masked.add({...node, compile: () => ({encode() {}})});
    const compiledMasked = masked.compile();
    try {
      expect(
        compiledMasked.getExecutionPlan({
          maximumInvocationCount: 512 * 512 * 6,
          maximumWriteByteLength: 512 * 512 * 6 * 8
        }).oversizedStepCount
      ).toBe(0);
    } finally {
      compiledMasked.destroy();
    }

    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 524288}
    });
    const periodic = new GPUCommandGraph(device);
    createTransientView(periodic, 'raster-registration-forward-fft-scratch', 'uint32', 1);
    const periodicNodes = createCase(
      periodic,
      'periodic',
      undefined,
      256
    ).contributor.getCommandNodes(periodic);
    expect(periodicNodes.filter(node => node.id.includes('-moving-fft-'))).toHaveLength(18);
    expect(
      periodicNodes.filter(node => /-(nonfinite|different)-count(-clear)?$/.test(node.id))
    ).toHaveLength(8);
    expect(periodicNodes.find(node => node.id.endsWith('-pack'))?.workload?.writeByteLength).toBe(
      1048576
    );
    for (const node of periodicNodes) periodic.add({...node, compile: () => ({encode() {}})});
    const compiledPeriodic = periodic.compile();
    try {
      expect(
        compiledPeriodic.getExecutionPlan({
          maximumInvocationCount: 65536,
          maximumWriteByteLength: 1048576
        }).oversizedStepCount
      ).toBe(0);
    } finally {
      compiledPeriodic.destroy();
    }
  } finally {
    device.destroy();
  }
});

it.each([
  {storage: 768, dispatch: 6},
  {storage: 767, dispatch: 6, error: /masked correlation fields.*limit 767/},
  {storage: 768, dispatch: 5, error: /GPUFFT2D device limits: maxComputeWorkgroupsPerDimension/}
])('keeps masked preflight at six planes (binding $storage, dispatch $dispatch)', limits => {
  const device = createNullWebGPUDevice();
  try {
    Object.defineProperty(device, 'limits', {
      value: {
        ...device.limits,
        maxStorageBufferBindingSize: limits.storage,
        maxComputeWorkgroupsPerDimension: limits.dispatch
      }
    });
    const graph = new GPUCommandGraph(device);
    const {contributor} = createCase(graph, 'masked', undefined, 2);
    if (limits.error) expectUnchanged(graph, contributor, limits.error);
    else {
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.filter(node => node.id.includes('-reference-fft-'))).toHaveLength(6);
      expect(nodes.filter(node => node.id.includes('-moving-fft-'))).toHaveLength(6);
    }
  } finally {
    device.destroy();
  }
});

it('GPU-01 uses fixed-order parallel means and paired moments, with full WGSL identifier audits', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {contributor} = createCase(graph, 'masked', undefined, 129, 32);
    const nodes = contributor.getCommandNodes(graph);
    const reductionNodes = nodes.filter(node =>
      /masked-(mean-groups|statistics|refine-groups|refine)$/.test(node.id)
    );
    expect(reductionNodes).toHaveLength(4);
    const kernels = getGPUCommandNodeKernelSources(reductionNodes);
    expect(kernels).toHaveLength(4);
    for (const kernel of kernels) {
      expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      expect(kernel.source).toContain('@workgroup_size(256)');
      expect(kernel.source).toContain('workgroupBarrier()');
      expect(kernel.source).not.toMatch(/for\s*\(var cell\s*=/);
    }
    const groupKernel = kernels.find(kernel => kernel.id.endsWith('refine-groups'))!;
    expect(groupKernel.constants['INVOCATION_COUNT']).toBe(1089 * Math.ceil(129 ** 2 / 256) * 256);
    expect(groupKernel.source).toContain('if (workgroupIndex >= 71874u) { return; }');
    // Candidate and tile IDs are computed in the kernel; the graph never unrolls candidates.
    expect(new Set(kernels.map(kernel => kernel.source)).size).toBe(4);
  } finally {
    device.destroy();
  }
});

for (const mode of ['periodic', 'masked'] as const) {
  it(`${mode}: accepts a shared physical buffer used by read and write in separate dispatches`, () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const backing = createTransientView(graph, `separate-phases-${serial++}`, 'uint32', 128);
      const {contributor} = createCase(graph, mode, (field, format, length) => {
        if (field !== 'reference' && field !== 'shift') return;
        return graph.createDataView(backing.buffer, {
          format,
          length,
          byteOffset: field === 'reference' ? 0 : 256
        });
      });
      expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
    } finally {
      device.destroy();
    }
  });
}

it('rejects read-only and writable ranges of one buffer in a single dispatch, even when aligned ranges are disjoint', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const backing = createTransientView(graph, 'texture-mixed-usage', 'uint32', 128);
    expect(() =>
      createCase(graph, 'texture', (field, format, length) => {
        if (field !== 'values' && field !== 'features') return;
        return graph.createDataView(backing.buffer, {
          format,
          length,
          byteOffset: field === 'values' ? 0 : 256
        });
      })
    ).toThrow(/same physical buffer/);
  } finally {
    device.destroy();
  }
});

it('accepts separate graph handles when the physical buffer is only read', () => {
  const device = createNullWebGPUDevice();
  const buffer = device.createBuffer({byteLength: 128, usage: Buffer.STORAGE});
  try {
    const graph = new GPUCommandGraph(device);
    const {contributor} = createCase(graph, 'texture', (field, format, length) => {
      if (field !== 'values' && field !== 'mask') return;
      const handle = graph.importBuffer(
        {id: `duplicate-import-${serial++}`, byteLength: 128, usage: Buffer.STORAGE},
        buffer
      );
      return graph.createDataView(handle, {
        format,
        length,
        byteOffset: field === 'values' ? 0 : 64
      });
    });
    expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('requires one imported graph handle when the physical buffer is writable', () => {
  const device = createNullWebGPUDevice();
  const buffer = device.createBuffer({byteLength: 4096, usage: Buffer.STORAGE});
  try {
    const graph = new GPUCommandGraph(device);
    expect(() =>
      createCase(graph, 'texture', (field, format, length) => {
        if (field !== 'features' && field !== 'pairCount') return;
        const handle = graph.importBuffer(
          {id: `writable-import-${serial++}`, byteLength: 4096, usage: Buffer.STORAGE},
          buffer
        );
        return graph.createDataView(handle, {
          format,
          length,
          byteOffset: field === 'features' ? 0 : 256
        });
      })
    ).toThrow(
      /views for one physical buffer that participates in a write must use one imported handle/
    );
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('audits every registration kernel and large numeric literals in unmixing and texture', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const name of CASES) {
      const graph = new GPUCommandGraph(device);
      const original = createCase(graph, name).contributor;
      const contributor =
        original instanceof GPURasterSpectralUnmixing
          ? new GPURasterSpectralUnmixing({
              ...original.props,
              constraint: 'simplex',
              tolerance: 1e20
            })
          : original instanceof GPURasterTexture
            ? new GPURasterTexture({...original.props, range: [1e20, 2e20]})
            : original;
      const nodes = contributor.getCommandNodes(graph);
      const kernels = getGPUCommandNodeKernelSources(
        nodes.filter(node => node.workload?.operation !== 'GPUFFT2D')
      );
      expect(kernels.length).toBeGreaterThan(0);
      for (const kernel of kernels) {
        expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
        expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
        expect(kernel.source, kernel.id).not.toMatch(/\b100000000000000000000\b/);
      }
    }
  } finally {
    device.destroy();
  }
});

it('quantizes wide texture ranges against finite upward-rounded boundaries without a reciprocal', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const original = createCase(graph, 'texture').contributor as GPURasterTexture;
    const contributor = new GPURasterTexture({
      ...original.props,
      range: [0, Math.fround(3.402823466e38)]
    });
    const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    expect(kernels).toHaveLength(1);
    const source = kernels[0].source;
    // Four levels over [0, max-f32]: boundaries are ceil-f32(max-f32 * k/4), k=1,2,3.
    // max-f32=(2^24-1)*2^104. The first two quarters are exact; the third rounds upward.
    const boundaries = Array.from(source.matchAll(/value >= ([\d.eE+-]+)/g), match =>
      Number(match[1])
    );
    expect(boundaries).toEqual([
      8.5070586659632215e37, 1.7014117331926443e38, 2.5521177519070385e38
    ]);
    expect(boundaries.every(Number.isFinite)).toBe(true);
    expect(source.includes('getScaledQuotient(value - ')).toBe(false);
    expect(auditWGSLModule(source, kernels[0].constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('rejects texture ranges whose endpoints collapse to one float32 value', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const original = createCase(graph, 'texture').contributor as GPURasterTexture;
    for (const range of [
      [0, 1e-50],
      [1, 1 + Number.EPSILON]
    ] as const)
      expect(() => new GPURasterTexture({...original.props, range})).toThrow(
        /^raster-texture range/
      );
  } finally {
    device.destroy();
  }
});
