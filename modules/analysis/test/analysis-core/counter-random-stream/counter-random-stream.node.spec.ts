// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {maskWGSLComments} from '@luma.gl/shaders/wgsl';
import {expect, it} from 'vitest';
import {
  GPUCounterRandomStream,
  type GPUCounterRandomStreamProps
} from '../../../src/analysis-core/counter-random-stream/gpu-counter-random-stream';
import {
  COUNTER_RANDOM_DOMAIN,
  getCounterRandomExponentialFromWord,
  getCounterRandomFloatFromFixed,
  getCounterRandomNormalFromWords,
  getCounterRandomSample
} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';
import {
  getGPUCounterRandomStreamParameterValues,
  MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT
} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-parameters';
import {PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {GOLDEN_COUNTERS, GOLDEN_ROUNDING, GOLDEN_WORDS} from './counter-random-stream-goldens';
import {
  STATISTIC_CELL,
  STATISTIC_SCENARIO,
  STATISTIC_SEED,
  STATISTIC_STEP,
  expectSampleStatistics,
  getFloat32Bits,
  getReferenceSample
} from './counter-random-stream-oracle';

function createFixture(drawCount = 3) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props: GPUCounterRandomStreamProps = {
    keys: createTransientView(graph, 'keys', 'uint32x4', drawCount),
    parameters: createTransientView(graph, 'parameters', 'uint32', 1),
    workgroupSize: 32,
    output: {
      uint32: createTransientView(graph, 'uint32', 'uint32', 3),
      uniform: createTransientView(graph, 'uniform', 'float32', 3),
      normal: createTransientView(graph, 'normal', 'float32', 3),
      exponential: createTransientView(graph, 'exponential', 'float32', 3),
      status: {
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        approximation: createTransientView(graph, 'approximation', 'uint32', 1)
      }
    }
  };
  return {device, graph, props};
}

it('pins the uint32 and all three float32 outputs for fixed keys', () => {
  for (const {
    key: [seed, scenario, cell, step, draw],
    bits
  } of GOLDEN_COUNTERS) {
    const key = {seed, scenario, cell, step, draw};
    const sample = getCounterRandomSample(key);
    expect([
      sample.uint32,
      ...getFloat32Bits([sample.uniform, sample.normal, sample.exponential])
    ]).toEqual(bits);
    expect(getCounterRandomSample({...key})).toEqual(sample);
  }
});

it('pins transform bits at logarithm endpoints, quadrant boundaries and rounding ties', () => {
  for (const {
    words: [radiusWord, angleWord, exponentialWord],
    bits
  } of GOLDEN_WORDS) {
    expect([
      ...getFloat32Bits([
        getCounterRandomNormalFromWords(radiusWord, angleWord),
        getCounterRandomExponentialFromWord(exponentialWord)
      ])
    ]).toEqual(bits);
  }
  for (const {magnitude, bits} of GOLDEN_ROUNDING) {
    expect(getFloat32Bits([getCounterRandomFloatFromFixed(magnitude)])[0]).toBe(bits);
  }
});

it('matches an independent Philox and analytic distribution oracle', () => {
  for (const {
    key: [seed, scenario, cell, step, draw]
  } of GOLDEN_COUNTERS) {
    const key = {seed, scenario, cell, step, draw};
    const reference = getReferenceSample(key);
    const sample = getCounterRandomSample(key);
    expect(sample.uint32).toBe(reference.uint32);
    expect(sample.uniform).toBe(reference.uniform);
    expect(Math.abs(sample.normal - reference.normal)).toBeLessThan(0.000005);
    expect(Math.abs(sample.exponential - reference.exponential)).toBeLessThan(0.000002);
  }
});

it('reserves a distinct domain and requires the exact Philox record for a wired export', () => {
  const expected = {id: 0x43525331, word: 'counter'};
  const registryEntry = Object.getOwnPropertyDescriptor(PHILOX_PURPOSES, 'counterRandomStream');
  const familyBarrel = readFileSync(
    new URL('../../../src/analysis-core/index.ts', import.meta.url),
    'utf8'
  );
  const wired = /\bfrom\s*['"]\.\/counter-random-stream(?:\/|['"])/.test(familyBarrel);
  if (registryEntry || wired) expect(registryEntry?.value).toEqual(expected);
  expect(COUNTER_RANDOM_DOMAIN).toBe(expected.id);
  for (const [name, purpose] of Object.entries(PHILOX_PURPOSES)) {
    if (name !== 'counterRandomStream') expect(purpose.id).not.toBe(COUNTER_RANDOM_DOMAIN);
  }
});

it('checks fixed-seed uniformity, normal moments and exponential mean on 2^20 CPU draws', () => {
  expectSampleStatistics(draw =>
    getCounterRandomSample({
      seed: STATISTIC_SEED,
      scenario: STATISTIC_SCENARIO,
      cell: STATISTIC_CELL,
      step: STATISTIC_STEP,
      draw
    })
  );
});

it('rejects seed and key fields outside uint32 without lossy packing', () => {
  expect(getGPUCounterRandomStreamParameterValues(0xffffffff)).toEqual(Uint32Array.of(0xffffffff));
  const key = {seed: 0, scenario: 0, cell: 0, step: 0, draw: 0};
  for (const invalid of [-1, 0x100000000, 0.5, NaN, Infinity]) {
    expect(() => getGPUCounterRandomStreamParameterValues(invalid)).toThrow(
      'counter-random-stream seed must be an integer in [0, 4294967295]'
    );
    for (const name of Object.keys(key)) {
      expect(() => getCounterRandomSample({...key, [name]: invalid})).toThrow(
        `counter-random-stream ${name} must be an integer in [0, 4294967295]`
      );
    }
  }
});

it('rejects invalid input, output and status bindings at construction', () => {
  const {graph, props, device} = createFixture();
  try {
    const invalidKeys = createTransientView(graph, 'invalid-keys', 'uint32', 3);
    const unalignedKeyRows = graph.createDataView(props.keys.buffer, {
      format: 'uint32x4',
      length: 2,
      byteStride: 20
    });
    for (const keys of [invalidKeys as unknown as typeof props.keys, unalignedKeyRows]) {
      expect(() => new GPUCounterRandomStream({...props, keys})).toThrow(
        'counter-random-stream keys must be packed, uint32-aligned uint32x4 GPU data'
      );
    }
    const largeKeys = createTransientView(
      graph,
      'too-many-keys',
      'uint32x4',
      MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT + 1
    );
    expect(() => new GPUCounterRandomStream({...props, keys: largeKeys})).toThrow(
      'counter-random-stream keys.length must be an integer in [0, 8388608]'
    );
    expect(() => new GPUCounterRandomStream({...props, parameters: props.output.uint32})).toThrow(
      'counter-random-stream parameters must have 1 rows'
    );
    const floatParameters = props.output.uniform as unknown as typeof props.parameters;
    expect(() => new GPUCounterRandomStream({...props, parameters: floatParameters})).toThrow(
      'counter-random-stream parameters must be packed, uint32-aligned uint32 GPU data'
    );
    for (const workgroupSize of [0, 1, 3, 257, 1.5]) {
      expect(() => new GPUCounterRandomStream({...props, workgroupSize})).toThrow(
        'counter-random-stream workgroupSize must be a power of two in [2, 256]'
      );
    }
    expect(() => new GPUCounterRandomStream({...props, output: undefined!})).toThrow(
      'counter-random-stream output must provide four views and status'
    );
    const shortFloatOutput = createTransientView(graph, 'short-float', 'float32', 2);
    const shortWordOutput = createTransientView(graph, 'short-word', 'uint32', 2);
    for (const name of ['uniform', 'normal', 'exponential', 'uint32'] as const) {
      const shortView = name === 'uint32' ? shortWordOutput : shortFloatOutput;
      const wrongView = name === 'uint32' ? props.output.uniform : props.output.uint32;
      expect(
        () => new GPUCounterRandomStream({...props, output: {...props.output, [name]: shortView}})
      ).toThrow(`counter-random-stream output.${name} must have at least 3 rows`);
      expect(
        () => new GPUCounterRandomStream({...props, output: {...props.output, [name]: wrongView}})
      ).toThrow(
        `counter-random-stream output.${name} must be packed, uint32-aligned ${shortView.format} GPU data`
      );
    }
    for (const name of ['complete', 'approximation'] as const) {
      const withStatus = (value: typeof props.parameters) => ({
        ...props,
        output: {...props.output, status: {...props.output.status, [name]: value}}
      });
      expect(() => new GPUCounterRandomStream(withStatus(shortWordOutput))).toThrow(
        `counter-random-stream output.status.${name} must have 1 rows`
      );
      expect(() => new GPUCounterRandomStream(withStatus(floatParameters))).toThrow(
        `counter-random-stream output.status.${name} must be packed, uint32-aligned uint32 GPU data`
      );
    }
    expect(
      () =>
        new GPUCounterRandomStream({
          ...props,
          output: {...props.output, status: {...props.output.status, complete: props.parameters}}
        })
    ).toThrow(/counter-random-stream .*output\.status\.complete conflicts with parameters/);
    expect(
      () =>
        new GPUCounterRandomStream({
          ...props,
          output: {...props.output, normal: props.output.uniform}
        })
    ).toThrow(
      /counter-random-stream output\.uniform.*output\.normal.*aligned binding byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it('rejects inherited and non-enumerable status fields before reading their getters', () => {
  const {props, device} = createFixture();
  try {
    const {status} = props.output;
    let getterReads = 0;
    const getter = () => {
      getterReads++;
      return status.complete;
    };
    const supplied: GPUCounterRandomStreamProps['output']['status'][] = [
      {...status, overflow: status.complete} as typeof status,
      Object.assign(Object.create({overflow: status.complete}), status),
      Object.defineProperty({...status}, 'overflow', {value: status.complete}),
      Object.defineProperty({...status}, 'overflow', {get: getter}),
      Object.assign(Object.create(Object.defineProperty({}, 'overflow', {get: getter})), status)
    ];
    for (const unsupported of supplied) {
      expect(
        () => new GPUCounterRandomStream({...props, output: {...props.output, status: unsupported}})
      ).toThrow('counter-random-stream output.status.overflow has no writer');
    }
    expect(getterReads).toBe(0);
    const supported = Object.defineProperty(
      Object.create({complete: status.complete}),
      'approximation',
      {value: status.approximation}
    );
    expect(
      new GPUCounterRandomStream({...props, output: {...props.output, status: supported}}).props
        .output.status
    ).toEqual(status);
  } finally {
    device.destroy();
  }
});

it.each([
  0, 3
])('requires one writable import handle for disjoint status views with %i draws', drawCount => {
  const {graph, props, device} = createFixture(drawCount);
  const descriptor = {byteLength: 512, usage: Buffer.STORAGE};
  const buffer = device.createBuffer(descriptor);
  try {
    const completeHandle = graph.importBuffer({id: 'status', ...descriptor}, buffer);
    const aliasHandle = graph.importBuffer({id: 'status-alias', ...descriptor}, buffer);
    const complete = graph.createDataView(completeHandle, {format: 'uint32', length: 1});
    const approximation = graph.createDataView(aliasHandle, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUCounterRandomStream({
          ...props,
          output: {...props.output, status: {complete, approximation}}
        })
    ).toThrow(
      'counter-random-stream output.status.approximation and output.status.complete must use one graph handle for the same writable physical buffer'
    );

    const sharedApproximation = graph.createDataView(completeHandle, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    const contributor = new GPUCounterRandomStream({
      ...props,
      output: {...props.output, status: {complete, approximation: sharedApproximation}}
    });
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('requires storage usage at construction for nonempty outputs and empty status', () => {
  const {graph, props, device} = createFixture();
  try {
    const copyOnly = graph.createDataView(
      graph.createTransientBuffer({id: 'copy-only', byteLength: 12, usage: Buffer.COPY_DST}),
      {format: 'uint32', length: 3}
    );
    const output = {...props.output, uint32: copyOnly};
    expect(() => new GPUCounterRandomStream({...props, output})).toThrow(
      'counter-random-stream output.uint32 buffer usage must include Buffer.STORAGE'
    );

    const keys = createTransientView(graph, 'zero-keys', 'uint32x4', 0);
    const copyOnlyStatus = graph.createDataView(copyOnly.buffer, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPUCounterRandomStream({
          ...props,
          keys,
          output: {...props.output, status: {...output.status, complete: copyOnlyStatus}}
        })
    ).toThrow(
      'counter-random-stream output.status.complete buffer usage must include Buffer.STORAGE'
    );
    expect(
      new GPUCounterRandomStream({...props, keys, output}).getCommandNodes(graph)
    ).toHaveLength(1);
  } finally {
    device.destroy();
  }
});

it('rejects foreign empty key and sample views even though the kernel skips their bindings', () => {
  const {graph, props, device} = createFixture(0);
  try {
    const foreignGraph = new GPUCommandGraph(device);
    const keys = createTransientView(foreignGraph, 'foreign-keys', 'uint32x4', 0);
    const foreignOutput = createTransientView(foreignGraph, 'foreign-samples', 'float32', 3);
    for (const supplied of [
      {...props, keys},
      {...props, output: {...props.output, normal: foreignOutput}}
    ]) {
      const contributor = new GPUCounterRandomStream(supplied);
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        'counter-random-stream views must belong to the target graph'
      );
    }
  } finally {
    device.destroy();
  }
});

it('snapshots validated bindings and emits bounded stateless WGSL and an empty status kernel', () => {
  const {graph, props, device} = createFixture();
  try {
    const contributor = new GPUCounterRandomStream(props);
    const originalComplete = props.output.status.complete;
    props.output.status.complete = props.parameters;
    props.keys = createTransientView(graph, 'replacement-keys', 'uint32x4', 0);
    props.workgroupSize = 256;
    expect(contributor.props.output.status.complete).toBe(originalComplete);
    const shader = getParsedKernelSources(contributor.getCommandNodes(graph)).get(contributor.id)!;
    expect(shader).toContain('@workgroup_size(32)');
    expect(shader).toContain('let row = keysOffset + 4u * index');
    expect(shader).toContain('let counter = vec4<u32>(key.cell, key.step, key.draw,');
    expect(shader).toContain('philox4x32(counter, vec2<u32>(key.seed, key.scenario))');
    expect(shader).toContain('counterRandomNormalFromWords(words.z, words.w)');
    expect(maskWGSLComments(shader)).not.toMatch(/\b(?:log|sqrt|cos)\(/);
    expect(shader).toContain('complete[completeOffset] = 1u');
    const empty = new GPUCounterRandomStream({
      ...props,
      output: {...props.output, status: {...props.output.status, complete: originalComplete}}
    });
    const emptyShader = getParsedKernelSources(empty.getCommandNodes(graph)).get(empty.id);
    expect(emptyShader).toContain('complete[completeOffset] = 1u');
    expect(emptyShader).toContain('approximation[approximationOffset] = 0u');
    expect(emptyShader).not.toContain('philox4x32');
  } finally {
    device.destroy();
  }
});

it('checks graph ownership and physical device limits at node declaration', () => {
  const {graph, props, device} = createFixture();
  try {
    const contributor = new GPUCounterRandomStream(props);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'counter-random-stream views must belong to the target graph'
    );
    const initialLimits = device.limits;
    Object.defineProperty(device, 'limits', {
      value: {...initialLimits, maxStorageBufferBindingSize: 47}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'counter-random-stream keys chunk 0 needs 48 bytes in one binding (limit 47)'
    );
    Object.defineProperty(device, 'limits', {
      value: {...initialLimits, maxComputeWorkgroupSizeX: 16}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'counter-random-stream workgroupSize must be at most 16'
    );
  } finally {
    device.destroy();
  }
});
