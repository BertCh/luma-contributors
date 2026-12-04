// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPURasterQualityMask,
  getGPURasterQualityMaskParameterValues,
  MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT,
  type GPURasterQualityMaskProps
} from '../../../src/raster-analysis/quality-mask/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {decodeQualityMaskOnCPU, makeQualityMaskScene} from './raster-quality-mask-oracle';
import {
  RASTER_QUALITY_MASK_AUDIT_CASES,
  RASTER_QUALITY_MASK_AUDIT_REJECTION_CONTRACTS,
  RASTER_QUALITY_MASK_AUDIT_REJECTIONS
} from './raster-quality-mask-kernel-audit';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'sint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `view-${serial++}`, format, length);
  const props = {
    id: 'quality-test',
    grid: makeGPURasterMetadata({width: 3, height: 2}),
    input: {
      id: 'flags',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', 6)},
      validity: view('uint32', 6),
      noDataValue: 0xffffffff
    },
    parameters: view('uint32', 2),
    output: {
      outputMask: view('uint32', 6),
      validity: view('uint32', 6),
      status: {invalidInput: view('uint32', 1)}
    }
  } satisfies GPURasterQualityMaskProps;
  return {device, graph, props, view};
}

it('packs raw uint32 masks and rejects invalid policies', () => {
  expect(getGPURasterQualityMaskParameterValues()).toEqual(Uint32Array.of(0, 0));
  expect(
    getGPURasterQualityMaskParameterValues({requiredBits: 0x80000001, rejectedBits: 6})
  ).toEqual(Uint32Array.of(0x80000001, 6));
  expect(getGPURasterQualityMaskParameterValues({rejectedBits: 0xffffffff})).toEqual(
    Uint32Array.of(0, 0xffffffff)
  );
  for (const name of ['requiredBits', 'rejectedBits'] as const) {
    for (const badValue of [-1, 0.5, NaN, Infinity, 0x100000000]) {
      expect(() => getGPURasterQualityMaskParameterValues({[name]: badValue})).toThrow(
        `raster-quality-mask ${name} must be an integer in [0, 4294967295]`
      );
    }
  }
  expect(() =>
    getGPURasterQualityMaskParameterValues({requiredBits: 0x80000000, rejectedBits: 0x80000000})
  ).toThrow('raster-quality-mask requiredBits and rejectedBits must be disjoint');
});

it('checks the CPU oracle against hand-selected survivors for every four-bit word', () => {
  const {values, validity, noDataWord} = makeQualityMaskScene();
  const result = decodeQualityMaskOnCPU(values, validity, noDataWord, 5, 2);
  expect(result.mask.flatMap((value, index) => (value ? [index] : []))).toEqual([5, 13, 34, 36]);
  expect(result.validity).toEqual([
    ...new Array(16).fill(1),
    ...new Array(16).fill(0),
    0,
    1,
    1,
    1,
    1,
    1,
    1,
    1
  ]);
  const signed = new Int32Array(values.buffer);
  const highBits = decodeQualityMaskOnCPU(signed, validity, -0x80000000, 0x80000001, 2);
  expect(highBits.mask.flatMap((value, index) => (value ? [index] : []))).toEqual([33, 34, 36]);
  expect(highBits.validity).toEqual(result.validity);
  const endpoints = Uint32Array.of(0, 0xffffffff);
  const unconstrained = decodeQualityMaskOnCPU(endpoints, undefined, undefined, 0, 0);
  expect(unconstrained).toEqual({mask: [1, 1], validity: [1, 1], invalidInput: 0});
  const contradictory = decodeQualityMaskOnCPU(endpoints, undefined, undefined, 1, 1);
  expect(contradictory).toEqual({mask: [0, 0], validity: [1, 1], invalidInput: 1});
});

it('rejects invalid grids and flag metadata before graph declaration', () => {
  const {device, props, view} = createFixture();
  const {input, grid} = props;
  try {
    expect(() => new GPURasterQualityMask({...props, grid: {...grid, width: 0}})).toThrow(
      'quality-test grid dimensions must be positive integers'
    );
    expect(
      () =>
        new GPURasterQualityMask({
          ...props,
          grid: {...grid, width: MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT + 1, height: 1}
        })
    ).toThrow(
      `quality-test grid cell count must be at most ${MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT}`
    );
    expect(
      () => new GPURasterQualityMask({...props, grid: {...grid, affine: [1, 0, 0, 0, Infinity, 0]}})
    ).toThrow('quality-test grid affine must be six finite values');
    expect(
      () => new GPURasterQualityMask({...props, grid: {...grid, affine: [1, 0, 0, 0, 0, 0]}})
    ).toThrow('quality-test input affine must be invertible');
    const declare = (band: unknown) =>
      new GPURasterQualityMask({...props, input: band as GPURasterQualityMaskProps['input']});
    expect(() =>
      declare({...input, format: 'float32', storage: {kind: 'buffer', values: view('float32', 6)}})
    ).toThrow('quality-test input.format must be uint32 or sint32');
    expect(() => declare({...input, scale: 2})).toThrow('quality-test input.scale must be 1');
    expect(() => declare({...input, offset: -1})).toThrow('quality-test input.offset must be 0');
    expect(() => declare({...input, noDataValue: NaN})).toThrow(
      'quality-test input.noDataValue must be an integer in [0, 4294967295]'
    );
    expect(() =>
      declare({
        ...input,
        format: 'sint32',
        storage: {kind: 'buffer', values: view('sint32', 6)},
        noDataValue: 0x80000000
      })
    ).toThrow('quality-test input.noDataValue must be an integer in [-2147483648, 2147483647]');
  } finally {
    device.destroy();
  }
});

const bufferRefusals: {
  label: string;
  overrides: (fixture: ReturnType<typeof createFixture>) => object;
  message: string;
}[] = [
  {
    label: 'an empty band ID',
    overrides: () => ({id: ''}),
    message: 'quality-test input  band requires an identifier'
  },
  {
    label: 'a mismatched buffer format',
    overrides: ({view}) => ({storage: {kind: 'buffer', values: view('sint32', 6)}}),
    message: 'quality-test input flags values must be packed, uint32-aligned uint32 GPU data'
  },
  {
    label: 'a short source buffer',
    overrides: ({view}) => ({storage: {kind: 'buffer', values: view('uint32', 5)}}),
    message: 'quality-test input flags values must contain exactly one sample per pixel'
  },
  {
    label: 'strided source rows',
    overrides: ({graph, view}) => ({
      storage: {
        kind: 'buffer',
        values: graph.createDataView(view('uint32', 12).buffer, {
          format: 'uint32',
          length: 6,
          byteStride: 8
        })
      }
    }),
    message: 'quality-test input flags values must be packed, uint32-aligned uint32 GPU data'
  },
  {
    label: 'a short source validity view',
    overrides: ({view}) => ({validity: view('uint32', 5)}),
    message: 'quality-test input flags validity must contain exactly one flag per pixel'
  },
  {
    label: 'a floating-point source validity view',
    overrides: ({view}) => ({validity: view('float32', 6)}),
    message: 'quality-test input flags validity must be packed, uint32-aligned uint32 GPU data'
  },
  {
    label: 'a source validity view owned by another graph',
    overrides: ({device}) => ({
      validity: createTransientView(new GPUCommandGraph(device), 'other-validity', 'uint32', 6)
    }),
    message: 'quality-test input flags validity must belong to the same graph'
  }
];

it.each(bufferRefusals)('rejects $label', ({overrides, message}) => {
  const fixture = createFixture();
  const {device, props} = fixture;
  try {
    const input = {...props.input, ...overrides(fixture)} as GPURasterQualityMaskProps['input'];
    expect(() => new GPURasterQualityMask({...props, input})).toThrow(message);
  } finally {
    device.destroy();
  }
});

const textureRefusals = [
  {
    label: 'a texture without sample usage',
    descriptor: {usage: Texture.COPY_DST},
    channel: 0,
    message: 'quality-test input.storage.view.texture.usage must include Texture.SAMPLE'
  },
  {
    label: 'a texture with the wrong extent',
    descriptor: {width: 2},
    channel: 0,
    message: 'quality-test input flags texture extent must match the raster grid'
  },
  {
    label: 'a texture with the wrong integer format',
    descriptor: {format: 'r32sint'},
    channel: 0,
    message: 'quality-test input flags texture format must preserve uint32 samples'
  },
  {
    label: 'a texture view with multiple mips',
    descriptor: {mipLevels: 2},
    channel: 0,
    message: 'quality-test input flags texture must select one 2D mip and array layer'
  },
  {
    label: 'a channel absent from a scalar texture',
    descriptor: {},
    channel: 1,
    message: 'quality-test input flags channel exceeds the texture channel count'
  }
] as const;

it.each(textureRefusals)('rejects $label', ({descriptor, channel, message}) => {
  const {device, graph, props} = createFixture();
  try {
    const textureDescriptor = {
      id: 'flags-texture',
      format: 'r32uint' as const,
      width: 3,
      height: 2,
      usage: Texture.SAMPLE,
      ...descriptor
    };
    const texture = graph.createTransientTexture(textureDescriptor);
    const input = {
      ...props.input,
      storage: {kind: 'texture', view: graph.createTextureView(texture), channel}
    } as GPURasterQualityMaskProps['input'];
    expect(() => new GPURasterQualityMask({...props, input})).toThrow(message);
  } finally {
    device.destroy();
  }
});

it.each([
  ['grid', undefined, 'quality-test grid must provide raster metadata'],
  ['grid', {width: 3, height: 2}, 'quality-test grid.affine must be six finite values'],
  ['input', undefined, 'quality-test input must provide a raster band'],
  [
    'input',
    {format: 'uint32'},
    'quality-test input.storage must be a buffer or texture descriptor'
  ],
  [
    'input',
    {format: 'uint32', storage: {kind: 'buffer'}},
    'quality-test input.storage.values must be a graph data view'
  ],
  [
    'input',
    {format: 'uint32', storage: {kind: 'texture'}},
    'quality-test input.storage.view must be a graph texture view'
  ],
  ['output', undefined, 'quality-test output must provide caller-owned views']
] as const)('reports a named construction refusal for untyped %s (%#)', (port, value, message) => {
  const {device, props} = createFixture();
  try {
    const incomplete = {...props, [port]: value} as GPURasterQualityMaskProps;
    expect(() => new GPURasterQualityMask(incomplete)).toThrow(message);
  } finally {
    device.destroy();
  }
});

it('rejects incompatible storage views, destinations and aliases', () => {
  const {device, props, graph, view} = createFixture();
  const {output} = props;
  const declare = (destinations: unknown) =>
    new GPURasterQualityMask({
      ...props,
      output: destinations as GPURasterQualityMaskProps['output']
    });
  try {
    expect(() => new GPURasterQualityMask({...props, parameters: view('uint32', 3)})).toThrow(
      'quality-test parameters must have 2 rows'
    );
    expect(
      () =>
        new GPURasterQualityMask({
          ...props,
          parameters: view('sint32', 2) as unknown as typeof props.parameters
        })
    ).toThrow(/^quality-test parameters.*uint32/);
    expect(() => declare({...output, outputMask: undefined})).toThrow(
      /^quality-test output\.outputMask.*packed/
    );
    expect(() => declare({...output, outputMask: view('uint32', 5)})).toThrow(
      'quality-test output.outputMask must hold at least 6 rows'
    );
    expect(() => declare({...output, validity: view('float32', 6)})).toThrow(
      /^quality-test output\.validity.*uint32/
    );
    expect(() => declare({...output, status: null})).toThrow(
      'quality-test output.status must be a record of named scalar views'
    );
    expect(() => declare({...output, status: {invalidInput: view('uint32', 2)}})).toThrow(
      'quality-test output.status.invalidInput must have 1 rows'
    );
    expect(() => declare({...output, status: {invalidInput: view('sint32', 1)}})).toThrow(
      /^quality-test output\.status\.invalidInput.*uint32/
    );
    expect(() => declare({...output, status: {complete: view('uint32', 1)}})).toThrow(
      'quality-test output.status.complete has no writer'
    );
    expect(() => declare({...output, outputMask: props.input.storage.values})).toThrow(
      /^quality-test outputs must not share buffers with inputs: output\.outputMask conflicts with input\.storage\.values/
    );
    expect(() => declare({...output, validity: output.outputMask})).toThrow(
      /^quality-test outputs must not share buffers with inputs: output\.outputMask conflicts with output\.validity/
    );
    const statusAlias = graph.createDataView(output.validity.buffer, {format: 'uint32', length: 1});
    expect(() => declare({...output, status: {invalidInput: statusAlias}})).toThrow(
      'quality-test outputs must not share buffers with inputs: output.validity conflicts with output.status.invalidInput'
    );
    const otherGraph = new GPUCommandGraph(device);
    const foreignView = createTransientView(otherGraph, 'foreign-view', 'uint32', 6);
    expect(() => declare({...output, outputMask: foreignView})).toThrow(
      'quality-test output.outputMask must belong to the input graph'
    );
    const copyBuffer = graph.createTransientBuffer({
      id: 'copy-only',
      byteLength: 24,
      usage: Buffer.COPY_DST
    });
    expect(() =>
      declare({
        ...output,
        outputMask: graph.createDataView(copyBuffer, {format: 'uint32', length: 6})
      })
    ).toThrow('quality-test output.outputMask must use Buffer.STORAGE');
    expect(() => new GPURasterQualityMask(props).getCommandNodes(otherGraph)).toThrow(
      'quality-test input and output must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('captures the validated nested ports and builds a single guarded integer decode kernel', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const originalMask = props.output.outputMask;
    const originalStatus = props.output.status.invalidInput;
    const originalSource = props.input.storage.values;
    const contributor = new GPURasterQualityMask(props);
    props.grid.width = 8;
    props.input.storage.values = view('uint32', 8);
    props.input.noDataValue = 1;
    props.output.outputMask = view('uint32', 8);
    props.output.status.invalidInput = view('uint32', 2);

    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(1);
    expect(contributor.output.outputMask).toBe(originalMask);
    expect(contributor.output.status?.invalidInput).toBe(originalStatus);
    expect(
      nodes[0].resources?.some(
        resource => 'buffer' in resource && resource.buffer === originalSource
      )
    ).toBe(true);
    const sources = getParsedKernelSources(nodes);
    const [kernel] = sources.getConfigurations('quality-test-decode');
    expect(kernel.constants).toMatchObject({INVOCATION_COUNT: 6, NO_DATA_WORD: 0xffffffff});
    expect(kernel.source).toContain('if (index >= INVOCATION_COUNT)');
    expect(kernel.source).toContain('(word & requiredBits) == requiredBits');
    expect(kernel.source).toContain('(word & rejectedBits) == 0u');
    expect(kernel.source).toContain('if (index == 0u)');
    expect(kernel.source).not.toMatch(/f32|atomic|workgroupBarrier/);
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('captures the native texture gather before decoding and reuses its graph nodes', () => {
  const {device, graph, props} = createFixture();
  try {
    const texture = graph.createTransientTexture({
      id: 'signed-flags',
      format: 'rgba32sint',
      width: 3,
      height: 2,
      usage: Texture.SAMPLE
    });
    const contributor = new GPURasterQualityMask({
      ...props,
      input: {
        ...props.input,
        format: 'sint32',
        storage: {kind: 'texture', view: graph.createTextureView(texture), channel: 2},
        noDataValue: -0x80000000
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(2);
    expect(contributor.getCommandNodes(graph)).toBe(nodes);
    const sources = getParsedKernelSources(nodes);
    const gather = sources.get('quality-test-texture-gather');
    expect(gather).toContain('texture_2d<i32>');
    expect(gather).toMatch(/textureLoad\(.*\)\.z/);
    const [decoder] = sources.getConfigurations('quality-test-decode');
    expect(decoder.source).toContain('bitcast<u32>(sourceWords[');
    expect(decoder.source).toContain('sourceValidity[sourceValidityOffset + index] != 0u');
    expect(decoder.constants).not.toHaveProperty('NO_DATA_WORD');
    expect(auditWGSLModule(decoder.source, decoder.constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('preflights the texture route before registering scratch', () => {
  const {device, graph, props} = createFixture();
  try {
    const contributor = createTextureContributor(graph, props);
    const originalLimit = device.limits.maxStorageBuffersPerShaderStage;
    const before = getAuditResourceCounts({graph, device});
    Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {value: 5});
    try {
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        'quality-test texture route decoder storage bindings per shader stage must be at most 5'
      );
      expect(getAuditResourceCounts({graph, device})).toEqual(before);
    } finally {
      Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {
        value: originalLimit
      });
    }
    expect(contributor.getCommandNodes(graph)).toHaveLength(2);
    expect(getAuditResourceCounts({graph, device}).buffers).toBe(before.buffers + 2);
  } finally {
    device.destroy();
  }
});

it('retries texture declaration on the same graph after a partial scratch registration', () => {
  const {device, graph, props} = createFixture();
  try {
    const contributor = createTextureContributor(graph, props);
    const callerWords = createTransientView(graph, 'quality-test-texture-words', 'uint32', 6);
    const callerValidity = createTransientView(graph, 'quality-test-texture-validity', 'uint32', 6);
    const before = getAuditResourceCounts({graph, device});
    const createBuffer = graph.createTransientBuffer.bind(graph);
    const register = vi.spyOn(graph, 'createTransientBuffer').mockImplementation(descriptor => {
      if (descriptor.id === 'quality-test-texture-validity-1') {
        throw new Error('injected scratch registration failure');
      }
      return createBuffer(descriptor);
    });
    try {
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        'injected scratch registration failure'
      );
      expect(getAuditResourceCounts({graph, device})).toEqual({
        ...before,
        buffers: before.buffers + 1
      });
    } finally {
      register.mockRestore();
    }
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(2);
    expect(getAuditResourceCounts({graph, device})).toEqual({
      ...before,
      buffers: before.buffers + 2
    });
    const writtenScratchIds = nodes[0].resources?.flatMap(resource => {
      if (!('buffer' in resource) || resource.usage !== 'storage-write') return [];
      const {buffer} = resource;
      return ['buffer' in buffer ? buffer.buffer.id : buffer.id];
    });
    expect(writtenScratchIds).toEqual([
      `${callerWords.buffer.id}-1`,
      `${callerValidity.buffer.id}-1`
    ]);
    expect(contributor.getCommandNodes(graph)).toBe(nodes);
  } finally {
    device.destroy();
  }
});

function createTextureContributor(
  graph: GPUCommandGraph,
  props: ReturnType<typeof createFixture>['props']
) {
  const texture = graph.createTransientTexture({
    id: 'qa-flags',
    format: 'r32uint',
    width: props.grid.width,
    height: props.grid.height,
    usage: Texture.SAMPLE
  });
  return new GPURasterQualityMask({
    ...props,
    input: {...props.input, storage: {kind: 'texture', view: graph.createTextureView(texture)}}
  });
}

it('matches the keyed audit contract against the actual above-limit construction refusal', () => {
  const context = createKernelAuditContext('quality-mask-limit');
  try {
    const [rejection] = RASTER_QUALITY_MASK_AUDIT_REJECTIONS;
    const label = `${rejection.exportName} ${rejection.name}`;
    expect(Object.keys(RASTER_QUALITY_MASK_AUDIT_REJECTION_CONTRACTS)).toEqual([label]);
    const [contract] = Object.values(RASTER_QUALITY_MASK_AUDIT_REJECTION_CONTRACTS);
    const auditCase = RASTER_QUALITY_MASK_AUDIT_CASES.find(
      entry => entry.exportName === rejection.exportName && entry.name === rejection.name
    );
    expect(auditCase).toBeDefined();
    expect(() => auditCase?.build(context)).toThrow(
      `raster-quality-mask grid cell count must be at most ${MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT}`
    );
    expect(context.rejectionObservation?.phase).toBe(contract.phase);
    expect(context.rejectionObservation?.error).toMatchObject(contract.validation);
  } finally {
    context.device.destroy();
  }
});
