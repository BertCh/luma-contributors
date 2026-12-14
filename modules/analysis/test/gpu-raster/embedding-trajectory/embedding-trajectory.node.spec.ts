// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {
  getGPURasterEmbeddingTrajectoryParameterValues,
  GPURasterEmbeddingTrajectory,
  type GPURasterEmbeddingTrajectoryOutput,
  type GPURasterEmbeddingTrajectoryProps
} from '../../../src/raster-analysis/embedding-trajectory/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createVectorView, getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  computeEmbeddingTrajectoryReference,
  getEmbeddingTrajectoryFixture
} from './embedding-trajectory-oracle';

const devices: KernelAuditContext['device'][] = [];
const NO_STEP = 0xffffffff;
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function getConstructionFixture() {
  const context = createKernelAuditContext('embedding-trajectory');
  devices.push(context.device);
  const props: GPURasterEmbeddingTrajectoryProps = {
    id: 'trajectory-test',
    pixelCount: 2,
    yearCount: 3,
    dimensions: 2,
    vectors: context.view('float32', 12),
    mask: context.view('uint32', 6),
    parameters: context.view('uint32', 1),
    output: {
      similarity: context.view('float32', 6),
      similarityValidity: context.view('uint32', 6),
      netAngle: context.view('float32', 2),
      largestStepYearIndex: context.view('uint32', 2),
      largestStepAngle: context.view('float32', 2),
      cumulativeAngle: context.view('float32', 2),
      validity: context.view('uint32', 2)
    }
  };
  return {context, props};
}

it.each([
  ['pixelCount', 0, '1, 4294967295'],
  ['yearCount', 0, '1, 64'],
  ['yearCount', 65, '1, 64'],
  ['yearCount', 2.5, '1, 64'],
  ['dimensions', 0, '1, 1024'],
  ['dimensions', 1025, '1, 1024']
] as const)('checks the %s bound for %d', (name, value, limit) => {
  const {props} = getConstructionFixture();
  expect(() => new GPURasterEmbeddingTrajectory({...props, [name]: value})).toThrow(
    `trajectory-test ${name} must be an integer in [${limit}]`
  );
});

it('validates the base year parameter packer, packed view format and exact length', () => {
  const {context, props} = getConstructionFixture();
  const pack = getGPURasterEmbeddingTrajectoryParameterValues;
  expect(pack(2, 3)).toEqual(Uint32Array.of(2));
  for (const baseYearIndex of [-1, 3, 1.5, NaN]) {
    expect(() => pack(baseYearIndex, 3)).toThrow(
      'getGPURasterEmbeddingTrajectoryParameterValues baseYearIndex must be an integer in [0, 2]'
    );
  }
  expect(() => pack(0, 65)).toThrow(
    'getGPURasterEmbeddingTrajectoryParameterValues yearCount must be an integer in [1, 64]'
  );
  expect(
    () => new GPURasterEmbeddingTrajectory({...props, parameters: context.view('uint32', 2)})
  ).toThrow('trajectory-test parameters must hold exactly one uint32 base year index');
  expect(
    () =>
      new GPURasterEmbeddingTrajectory({
        ...props,
        parameters: context.view('float32', 1) as unknown as GraphDataView<'uint32'>
      })
  ).toThrow('trajectory-test parameters must have format uint32');
  expect(() => new GPURasterEmbeddingTrajectory({...props, parameters: undefined!})).toThrow(
    'trajectory-test parameters must be a data graph view of uint32'
  );
});

it('requires each output and checks its scalar format and exact pixel layout', () => {
  const {context, props} = getConstructionFixture();
  expect(() => new GPURasterEmbeddingTrajectory({...props, output: undefined!})).toThrow(
    'trajectory-test output must be a map of caller-owned graph views'
  );
  const outputFields = Object.keys(props.output) as (keyof GPURasterEmbeddingTrajectoryOutput)[];
  for (const field of outputFields) {
    const {format, length} = props.output[field];
    expect(
      () =>
        new GPURasterEmbeddingTrajectory({...props, output: {...props.output, [field]: undefined}})
    ).toThrow(`trajectory-test output.${field} must be a either graph view of ${format}`);
    const wrongFormat = format === 'float32' ? 'uint32' : 'float32';
    expect(
      () =>
        new GPURasterEmbeddingTrajectory({
          ...props,
          output: {...props.output, [field]: context.view(wrongFormat, length)}
        })
    ).toThrow(`trajectory-test output.${field} must have format ${format}`);
    expect(
      () =>
        new GPURasterEmbeddingTrajectory({
          ...props,
          output: {...props.output, [field]: context.view(format, length + 1)}
        })
    ).toThrow(
      `trajectory-test output.${field} chunk 0 must hold complete pixel records matching vectors`
    );
  }
});

it('refuses inconsistent input shapes and partial pixel chunks', () => {
  const {context, props} = getConstructionFixture();
  expect(() => new GPURasterEmbeddingTrajectory({...props, vectors: undefined!})).toThrow(
    'trajectory-test vectors must be a either graph view of float32'
  );
  const strided = context.graph.createDataView(context.buffer(96), {
    format: 'float32',
    length: 12,
    byteStride: 8
  });
  expect(() => new GPURasterEmbeddingTrajectory({...props, vectors: strided})).toThrow(
    'trajectory-test vectors chunk 0 must be packed, uint32-aligned float32 GPU data'
  );
  expect(
    () => new GPURasterEmbeddingTrajectory({...props, vectors: context.view('float32', 11)})
  ).toThrow(
    'trajectory-test vectors must hold pixelCount times yearCount times dimensions entries'
  );
  expect(
    () => new GPURasterEmbeddingTrajectory({...props, mask: context.view('uint32', 5)})
  ).toThrow('trajectory-test mask chunk 0 must hold complete pixel records matching vectors');
  expect(
    () =>
      new GPURasterEmbeddingTrajectory({
        ...props,
        mask: context.view('float32', 6) as unknown as GraphDataView<'uint32'>
      })
  ).toThrow('trajectory-test mask must have format uint32');
  expect(
    () =>
      new GPURasterEmbeddingTrajectory({
        ...props,
        vectors: createVectorView('partial', 'float32', [
          context.view('float32', 5),
          context.view('float32', 7)
        ])
      })
  ).toThrow('trajectory-test vectors chunk 0 pixelCount must be an integer');
  expect(
    () =>
      new GPURasterEmbeddingTrajectory({
        ...props,
        vectors: createVectorView('split', 'float32', [
          context.view('float32', 6),
          context.view('float32', 6)
        ])
      })
  ).toThrow('trajectory-test mask must match vectors chunk topology');
});

it('refuses overlapping writable views and a binding from another graph', () => {
  const {context, props} = getConstructionFixture();
  expect(
    () =>
      new GPURasterEmbeddingTrajectory({
        ...props,
        output: {...props.output, cumulativeAngle: props.output.largestStepAngle}
      })
  ).toThrow(/trajectory-test output\[\d+\] chunk 0 logical byte ranges must not overlap/);
  const foreign = createKernelAuditContext('foreign-trajectory');
  devices.push(foreign.device);
  const contributor = new GPURasterEmbeddingTrajectory({
    ...props,
    parameters: foreign.view('uint32', 1)
  });
  const before = getAuditResourceCounts(context);
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    'trajectory-test views must belong to the target graph'
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('snapshots validated props and output views and declares two bounded kernels per chunk', () => {
  const {context, props} = getConstructionFixture();
  const similarity = props.output.similarity;
  const contributor = new GPURasterEmbeddingTrajectory(props);
  props.yearCount = 64;
  props.dimensions = 1024;
  props.mask = undefined;
  props.output.similarity = context.view('float32', 1);
  const nodes = contributor.getCommandNodes(context.graph);
  expect(nodes.map(node => node.id)).toEqual([
    'trajectory-test-dispatch-upload',
    'trajectory-test-chunk-0-compare-base',
    'trajectory-test-chunk-0-summarize-steps'
  ]);
  expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
  expect(nodes[1].resources).toContainEqual({buffer: similarity, usage: 'storage-read-write'});
  const {configurations} = getParsedKernelSources(nodes);
  expect(configurations).toHaveLength(2);
  for (const kernel of configurations) {
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
    expect(kernel.source).toContain('const YEAR_COUNT = 3u;');
    expect(kernel.source).toContain('const DIMENSIONS = 2u;');
    expect(kernel.source).toContain('var<storage, read> mask:');
    expect(kernel.source).toContain('var<storage, read> vectors: array<u32>;');
    expect(kernel.source).toContain('guardedAtan2(chords.x, chords.y)');
  }
});

it('packs annual decoder views and their optional masks before both trajectory stages', () => {
  const {context, props} = getConstructionFixture();
  const common = {...props, vectors: undefined, mask: undefined};
  const annual = Array.from({length: 3}, () => ({
    vectors: context.view('float32', 4),
    mask: context.view('uint32', 2)
  }));
  const finalYear = {vectors: annual[2].vectors};
  const annualInputs = [annual[0], annual[1], finalYear];
  const malformed = context.view('float32', 3);
  const replacement = context.view('float32', 4);
  const before = getAuditResourceCounts(context);
  expect(
    () => new GPURasterEmbeddingTrajectory({...common, annual: annualInputs.slice(1)})
  ).toThrow('trajectory-test annual must contain exactly yearCount entries');
  expect(
    () =>
      new GPURasterEmbeddingTrajectory({
        ...common,
        annual: [...annualInputs.slice(0, 2), {vectors: malformed}]
      })
  ).toThrow('trajectory-test annual.2.vectors chunk 0 must hold complete pixel records');
  expect(getAuditResourceCounts(context)).toEqual(before);

  const contributor = new GPURasterEmbeddingTrajectory({...common, annual: annualInputs});
  const finalVectors = finalYear.vectors;
  finalYear.vectors = replacement;
  const nodes = contributor.getCommandNodes(context.graph);
  expect(nodes.map(node => node.id)).toEqual([
    'trajectory-test-dispatch-upload',
    'trajectory-test-chunk-0-pack-year-0',
    'trajectory-test-chunk-0-pack-year-1',
    'trajectory-test-chunk-0-pack-year-2',
    'trajectory-test-chunk-0-compare-base',
    'trajectory-test-chunk-0-summarize-steps'
  ]);
  expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
  expect(nodes[3].resources).toContainEqual({buffer: finalVectors, usage: 'storage-read'});
  expect(nodes[3].resources).not.toContainEqual({buffer: replacement, usage: 'storage-read'});
  const {configurations} = getParsedKernelSources(nodes);
  // The first two years share the masked packing pipeline.
  expect(configurations).toHaveLength(4);
  for (const kernel of configurations) {
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
  }
  expect(configurations[0].source).toContain('var<storage, read> annualVectors: array<u32>;');
  expect(configurations[0].source).toContain('var<storage, read> annualMask: array<u32>;');
  expect(configurations[1].source).not.toContain('var<storage, read> annualMask:');
  expect(configurations[1].source).toMatch(/mask\[.* \+ pixelYear\] = 1u;/);
});

it('refuses more than 16,383 nonempty chunks before graph declaration', () => {
  const {context, props} = getConstructionFixture();
  const pixelCount = 16384;
  const {yearCount, dimensions} = props;
  const split = <Format extends 'float32' | 'uint32'>(format: Format, width: number) =>
    createVectorView(
      'split',
      format,
      new Array<GraphDataView<Format>>(pixelCount).fill(context.view(format, width))
    );
  expect(
    () =>
      new GPURasterEmbeddingTrajectory({
        ...props,
        pixelCount,
        vectors: split('float32', yearCount * dimensions),
        mask: split('uint32', yearCount),
        output: {
          similarity: split('float32', yearCount),
          similarityValidity: split('uint32', yearCount),
          netAngle: split('float32', 1),
          largestStepYearIndex: split('uint32', 1),
          largestStepAngle: split('float32', 1),
          cumulativeAngle: split('float32', 1),
          validity: split('uint32', 1)
        }
      })
  ).toThrow(/trajectory-test estimated command node count.*32768/);
});

it('checks ownership but binds only the nonempty chunk in a [1, 0] pixel layout', () => {
  const {context, props} = getConstructionFixture();
  const foreign = createKernelAuditContext('foreign-empty-trajectory');
  devices.push(foreign.device);
  const split = <Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    emptyContext = context
  ) =>
    createVectorView(format, format, [
      context.view(format, length),
      emptyContext.graph.createDataView(emptyContext.buffer(4), {
        format,
        length: 0,
        byteOffset: 4
      })
    ]);
  const chunked = {
    ...props,
    pixelCount: 1,
    vectors: split('float32', 6),
    mask: split('uint32', 3),
    output: {
      similarity: split('float32', 3),
      similarityValidity: split('uint32', 3),
      netAngle: split('float32', 1),
      largestStepYearIndex: split('uint32', 1),
      largestStepAngle: split('float32', 1),
      cumulativeAngle: split('float32', 1),
      validity: split('uint32', 1)
    }
  };

  const wrongGraph = new GPURasterEmbeddingTrajectory({
    ...chunked,
    vectors: split('float32', 6, foreign)
  });
  const before = getAuditResourceCounts(context);
  expect(() => wrongGraph.getCommandNodes(context.graph)).toThrow(
    'trajectory-test views must belong to the target graph'
  );
  expect(getAuditResourceCounts(context)).toEqual(before);

  const contributor = new GPURasterEmbeddingTrajectory(chunked);
  expect(contributor.estimatedCommandNodeCount).toBe(3);
  expect(contributor.getCommandNodes(context.graph).map(node => node.id)).toEqual([
    'trajectory-test-dispatch-upload',
    'trajectory-test-chunk-0-compare-base',
    'trajectory-test-chunk-0-summarize-steps'
  ]);
});

it('ranks near-antipodal steps before converting them to rounded radians', () => {
  const gap = 2 ** -60;
  const vectors = Float32Array.of(1, 0, -1, gap, 1, -gap);
  const result = computeEmbeddingTrajectoryReference(vectors, 2, 3, 0);
  expect(result.largestStepYearIndex[0]).toBe(2);
  expect(result.largestStepAngle[0]).toBe(Math.PI);
});

it('pins identical years, a half turn, a return to base and the lowest tied step', () => {
  const {vectors, dimensions, yearCount, mask} = getEmbeddingTrajectoryFixture();
  const result = computeEmbeddingTrajectoryReference(vectors, dimensions, yearCount, 0, mask);
  expect(Array.from(result.validity)).toEqual([1, 1, 1, 1, 0, 0, 0, 1]);
  expect(Array.from(result.largestStepYearIndex)).toEqual([
    1,
    2,
    2,
    1,
    NO_STEP,
    NO_STEP,
    NO_STEP,
    4
  ]);
  expect(Array.from(result.similarity.slice(0, 2 * yearCount))).toEqual([
    1, 1, 1, 1, 1, 1, 1, -1, -1, -1
  ]);
  expect(result.largestStepAngle[0]).toBe(0);
  expect(result.netAngle[0]).toBe(0);
  expect(result.largestStepAngle[1]).toBe(Math.PI);
  expect(result.cumulativeAngle[1]).toBe(Math.PI);
  expect(result.netAngle[1]).toBe(Math.PI);
  expect(result.largestStepAngle[2]).toBeCloseTo((25 * Math.PI) / 180, 6);
  expect(result.cumulativeAngle[2]).toBeCloseTo((70 * Math.PI) / 180, 6);
  expect(result.netAngle[2]).toBe(0);
  expect(result.cumulativeAngle[3]).toBeCloseTo(Math.PI, 14);
  expect(result.netAngle[3]).toBe(0);
  expect(result.netAngle[7]).toBeCloseTo(6e-6, 12);
});

it('keeps valid endpoint pairs without publishing a partial or gap-bridged path', () => {
  const {vectors, dimensions, yearCount, mask} = getEmbeddingTrajectoryFixture();
  const result = computeEmbeddingTrajectoryReference(vectors, dimensions, yearCount, 0, mask);
  expect(Array.from(result.similarityValidity.slice(4 * yearCount, 7 * yearCount))).toEqual([
    1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0
  ]);
  expect(result.similarity[4 * yearCount + 2]).toBeNaN();
  expect(result.cumulativeAngle[4]).toBeNaN();
  expect(result.netAngle[4]).toBeCloseTo(Math.PI / 2, 14);
  expect(result.netAngle[5]).toBeNaN();
  expect(result.netAngle[6]).toBeNaN();
  const secondBase = computeEmbeddingTrajectoryReference(vectors, dimensions, yearCount, 2, mask);
  expect(secondBase.netAngle[2]).toBeCloseTo((35 * Math.PI) / 180, 6);
  expect(secondBase.netAngle[4]).toBeNaN();
  expect(secondBase.netAngle[5]).toBe(0);
});

it('defines the no-step outputs for a single usable year', () => {
  const result = computeEmbeddingTrajectoryReference(Float32Array.of(4, 5), 2, 1, 0);
  expect(Array.from(result.similarity)).toEqual([1]);
  expect(Array.from(result.similarityValidity)).toEqual([1]);
  expect(Array.from(result.netAngle)).toEqual([0]);
  expect(Array.from(result.largestStepYearIndex)).toEqual([NO_STEP]);
  expect(result.largestStepAngle[0]).toBeNaN();
  expect(Array.from(result.cumulativeAngle)).toEqual([0]);
  expect(Array.from(result.validity)).toEqual([1]);
});
