// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  composePoseRecords,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  invertPoseRecord,
  packGPUFrameStamp
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUPlaceRecognition,
  getGPUPlaceRecognitionParameterValues,
  GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT,
  GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT,
  type GPUPlaceRecognitionProps
} from '../../../src/raster-analysis/place-recognition/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  computePlaceDescriptorReference,
  PlaceRecognitionReference
} from './place-recognition-reference';

const contexts: ReturnType<typeof createKernelAuditContext>[] = [];
afterEach(() => {
  for (const {device} of contexts.splice(0)) device.destroy();
});

function fixture(capacity = 4) {
  const context = createKernelAuditContext('place-recognition');
  contexts.push(context);
  const {graph, view} = context;
  function persistent<Format extends 'float32' | 'uint32' | 'uint32x2'>(
    id: string,
    format: Format,
    length: number
  ) {
    const byteLength = length * (format === 'uint32x2' ? 8 : 4);
    const handle = graph.importBuffer({id, byteLength, usage: Buffer.STORAGE});
    return graph.createDataView(handle, {format, length});
  }
  const props: GPUPlaceRecognitionProps = {
    id: 'place-test',
    patchCount: 65,
    embeddingWidth: 3,
    patches: {
      patchEmbeddings: view('float32', 195),
      patchValidity: view('uint32', 65),
      status: {complete: view('uint32', 1)}
    },
    frameStamp: view('uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
    parameters: view('uint32', GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT),
    database: {
      capacity,
      descriptors: persistent('database-descriptors', 'float32', capacity * 2),
      frameIndices: persistent('database-indices', 'uint32x2', capacity),
      state: persistent('database-state', 'uint32', GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT)
    },
    whitening: {dimensions: 2, matrix: view('float32', 6), mean: view('float32', 3)},
    output: {
      descriptor: view('float32', 2),
      validity: view('uint32', 1),
      ids: view('uint32x2', 2),
      similarity: view('float32', 2),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
  return {...context, props};
}

it('checks the CPU reference against hand-calculated GeM, PCA and invalid descriptors', () => {
  const patches = {
    rows: [
      [0, 2],
      [NaN, Infinity],
      [4, 2]
    ],
    validity: [1, 0, 5]
  };
  const arithmetic = computePlaceDescriptorReference(patches, 1);
  expect(arithmetic?.[0]).toBeCloseTo(1 / Math.sqrt(2), 14);
  expect(arithmetic?.[1]).toBeCloseTo(1 / Math.sqrt(2), 14);
  const quadratic = computePlaceDescriptorReference(patches, 2);
  expect(quadratic?.[0]).toBeCloseTo(Math.sqrt(2 / 3), 14);
  expect(quadratic?.[1]).toBeCloseTo(Math.sqrt(1 / 3), 14);

  const whitened = computePlaceDescriptorReference(
    {
      rows: [
        [3, -7, 0],
        [0, 4, 0]
      ]
    },
    2,
    {
      matrix: [
        [0, 2, 0],
        [-1, 0, 3]
      ],
      mean: [0.1, 0.3, 0]
    }
  );
  expect(whitened?.[0]).toBeCloseTo(2 / Math.sqrt(5), 14);
  expect(whitened?.[1]).toBeCloseTo(-1 / Math.sqrt(5), 14);
  expect(computePlaceDescriptorReference({rows: [[0, -7]]}, 3)).toBeUndefined();
  expect(computePlaceDescriptorReference({rows: [[3, NaN]]}, 3)).toBeUndefined();
  expect(computePlaceDescriptorReference({...patches, complete: 0}, 3)).toEqual(
    computePlaceDescriptorReference({...patches, complete: 1}, 3)
  );
});

it('checks exact-age exclusion, oldest eviction, tie order, and replay in the CPU reference', () => {
  const reference = new PlaceRecognitionReference(3, 2);
  const horizontal = {rows: [[1, 0]], complete: 1};
  const vertical = {rows: [[0, 1]], complete: 1};
  expect(reference.submit(horizontal, {frameIndex: 7})).toMatchObject({
    ids: [],
    count: 0,
    complete: 1
  });
  expect(reference.submit(vertical, {frameIndex: 11, recentFrameWindow: 4}).count).toBe(0);
  expect(reference.submit(horizontal, {frameIndex: 13}).similarity).toEqual([1, 0]);
  expect(
    reference.submit(horizontal, {
      frameIndex: 16,
      recentFrameWindow: 3,
      insertKeyframe: false
    }).ids
  ).toEqual([7n, 11n]);
  expect(reference.submit(horizontal, {frameIndex: 16})).toMatchObject({
    ids: [7n, 13n],
    count: 2,
    requiredCount: 3,
    overflow: 1,
    complete: 1
  });
  expect(reference.submit(horizontal, {frameIndex: 13, insertKeyframe: false}).ids).toEqual([11n]);
  expect(reference.submit(horizontal, {frameIndex: 16}).complete).toBe(0);
  expect(reference.submit(horizontal, {frameIndex: 17, insertKeyframe: false}).ids).toEqual([
    13n,
    16n
  ]);
  expect(reference.submit(horizontal, {frameIndex: 18, power: 1}).complete).toBe(0);
  reference.reset();
  expect(reference.submit(vertical, {frameIndex: 0, power: 1}).complete).toBe(1);
});

it('keeps usable uncertified CPU descriptors and preserves the keyframe list', () => {
  const reference = new PlaceRecognitionReference(2, 2);
  const rows = [[1, 0]];
  for (const complete of [undefined, 0, 2]) {
    expect(reference.submit({rows, complete}, {frameIndex: 7})).toMatchObject({
      descriptor: [1, 0],
      count: 0,
      complete: 0
    });
  }
  expect(reference.submit({rows, complete: 1}, {frameIndex: 7})).toMatchObject({
    descriptor: [1, 0],
    count: 0,
    complete: 1
  });
  expect(reference.submit({rows}, {frameIndex: 8})).toMatchObject({
    ids: [7n],
    count: 1,
    complete: 0
  });
  expect(
    reference.submit({rows, complete: 1}, {frameIndex: 9, insertKeyframe: false})
  ).toMatchObject({
    ids: [7n],
    count: 1,
    complete: 1
  });
});

it('packs control words separately from the shared frame stamp', () => {
  const values = getGPUPlaceRecognitionParameterValues({
    recentFrameWindow: 5,
    insertKeyframe: false,
    power: 2.5
  });
  expect(Array.from(values)).toEqual([5, 0, 0x40200000]);
  expect(Array.from(getGPUPlaceRecognitionParameterValues({}))).toEqual([0, 1, 0x40400000]);
  const rollover = 1n << 32n;
  expect(
    Array.from(packGPUFrameStamp({frameIndex: rollover - 1n, timestampMicroseconds: 0}))
  ).toEqual([0xffffffff, 0, 0, 0]);
  expect(Array.from(packGPUFrameStamp({frameIndex: rollover, timestampMicroseconds: -1}))).toEqual([
    0, 1, 0xffffffff, 0xffffffff
  ]);
  const invalidCases = [
    [{recentFrameWindow: -1}, 'recentFrameWindow must be an integer in [0, 4294967295]'],
    [{insertKeyframe: 1 as unknown as boolean}, 'insertKeyframe must be a boolean'],
    [{power: NaN}, 'power must be a finite number in [1, 16]'],
    [{power: 17}, 'power must be a finite number in [1, 16]']
  ] as const;
  for (const [settings, message] of invalidCases) {
    expect(() => getGPUPlaceRecognitionParameterValues(settings, 'place-test')).toThrow(
      `place-test ${message}`
    );
  }
});

it('refuses malformed dimensions, view shapes, usage, graph ownership and aliased outputs', () => {
  const {graph, props, view} = fixture();
  const other = fixture();
  const withoutStorage = graph.importBuffer({
    id: 'no-storage',
    byteLength: 12,
    usage: Buffer.COPY_DST
  });
  const overlappingState = graph.createDataView(props.database.frameIndices.buffer, {
    format: 'uint32',
    length: GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT
  });
  const invalidCases: [GPUPlaceRecognitionProps, RegExp][] = [
    [{...props, patchCount: 4097}, /patchCount must be an integer in \[1, 4096\]/],
    [{...props, embeddingWidth: 1025}, /embeddingWidth must be an integer in \[1, 1024\]/],
    [{...props, patches: undefined!}, /patches must supply patchEmbeddings/],
    [{...props, database: undefined!}, /database must supply capacity/],
    [{...props, output: undefined!}, /output must supply descriptor/],
    [
      {...props, whitening: {...props.whitening!, dimensions: 4}},
      /whitening.dimensions must be an integer in \[1, 3\]/
    ],
    [
      {...props, database: {...props.database, capacity: 2049}},
      /database.capacity must be an integer in \[1, 2048\]/
    ],
    [
      {...props, output: {...props.output, ids: view('uint32x2', 33)}},
      /output.ids length must be an integer in \[1, 32\]/
    ],
    [
      {
        ...props,
        output: {...props.output, ids: view('uint32', 2) as unknown as GraphDataView<'uint32x2'>}
      },
      /output.ids must be packed, uint32-aligned uint32x2 GPU data/
    ],
    [{...props, output: {...props.output, status: undefined!}}, /output.status must supply count/],
    [
      {
        ...props,
        patches: {
          ...props.patches,
          patchEmbeddings: view('uint32', 195) as unknown as GraphDataView<'float32'>
        }
      },
      /patches.patchEmbeddings must be packed, uint32-aligned float32 GPU data/
    ],
    [
      {...props, patches: {...props.patches, patchEmbeddings: view('float32', 194)}},
      /patches.patchEmbeddings must have 195 rows/
    ],
    [
      {...props, patches: {...props.patches, patchValidity: view('uint32', 64)}},
      /patches.patchValidity must have 65 rows/
    ],
    [
      {...props, patches: {...props.patches, status: {complete: view('uint32', 2)}}},
      /patches.status.complete must have 1 rows/
    ],
    [{...props, frameStamp: view('uint32', 2)}, /frameStamp must have 4 rows/],
    [{...props, parameters: view('uint32', 4)}, /parameters must have 3 rows/],
    [
      {...props, parameters: graph.createDataView(withoutStorage, {format: 'uint32', length: 3})},
      /parameters buffer usage must include Buffer.STORAGE/
    ],
    [
      {...props, whitening: {...props.whitening!, matrix: view('float32', 5)}},
      /whitening.matrix must have 6 rows/
    ],
    [
      {...props, whitening: {...props.whitening!, mean: view('float32', 2)}},
      /whitening.mean must have 3 rows/
    ],
    [
      {...props, database: {...props.database, descriptors: view('float32', 8)}},
      /database.descriptors must use an imported persistent buffer/
    ],
    [
      {...props, database: {...props.database, frameIndices: view('uint32x2', 4)}},
      /database.frameIndices must use an imported persistent buffer/
    ],
    [
      {...props, database: {...props.database, state: overlappingState}},
      /database.(state|frameIndices).*database.(state|frameIndices)/
    ],
    [
      {...props, output: {...props.output, similarity: props.output.descriptor}},
      /output.(descriptor|similarity).*output.(descriptor|similarity)/
    ],
    [
      {...props, output: {...props.output, ids: other.view('uint32x2', 2)}},
      /output.ids must belong to the parameters graph/
    ],
    [
      {
        ...props,
        output: {...props.output, status: {...props.output.status, count: view('uint32', 2)}}
      },
      /output.status.count must have 1 rows/
    ]
  ];
  for (const [options, message] of invalidCases) {
    expect(() => new GPUPlaceRecognition(options)).toThrow(
      new RegExp(`^place-test.*${message.source}`)
    );
  }
});

it('preflights the graph before allocating and emits a fixed workgroup tree and bounded upstream search tiles', () => {
  const {graph, device, props, view} = fixture(129);
  const before = getAuditResourceCounts({graph, device});
  const contributor = new GPUPlaceRecognition(props);
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
  Object.defineProperty(device, 'limits', {
    configurable: true,
    value: {...device.limits, maxStorageBufferBindingSize: 512}
  });
  expect(() => contributor.getCommandNodes(graph)).toThrow(/^place-test.*storage bindings/);
  expect(getAuditResourceCounts({graph, device})).toEqual(before);

  Object.defineProperty(device, 'limits', {
    configurable: true,
    value: {...device.limits, maxStorageBufferBindingSize: 128 * 1024 ** 2}
  });
  createTransientView(graph, 'place-test-internal-pooled', 'float32', 3);
  props.patchCount = 1;
  props.whitening!.dimensions = 1;
  props.patches.patchEmbeddings = view('float32', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.getCommandNodes(graph)).toBe(nodes);
  expect(contributor.descriptorWidth).toBe(2);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  for (const {source, id, constants} of kernels.filter(kernel => !kernel.id.includes('-cosine-'))) {
    expect(() => new WgslReflect(source), id).not.toThrow();
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const pool = kernels.find(kernel => kernel.id === 'place-test-pool');
  expect(pool?.constants).toMatchObject({PATCH_COUNT: 65, EMBEDDING_WIDTH: 3});
  expect(pool?.source).toContain('workgroupBarrier()');
  expect(nodes.filter(node => node.id.includes('-cosine-search-dataset-'))).toHaveLength(2);
  expect(nodes.at(-1)?.id).toBe('place-test-commit');
});

it('accepts packed destinations across passes and rejects logical, aligned and usage conflicts', () => {
  const {graph, props} = fixture();
  const packed = graph.importBuffer({id: 'packed', byteLength: 288, usage: Buffer.STORAGE});
  const ids = graph.createDataView(packed, {format: 'uint32x2', length: 2});
  const state = graph.createDataView(packed, {format: 'uint32', length: 5, byteOffset: 256});
  const accepted = new GPUPlaceRecognition({
    ...props,
    database: {...props.database, state},
    output: {...props.output, ids}
  });
  expect(accepted.getCommandNodes(graph)).toHaveLength(accepted.estimatedCommandNodeCount);

  const overlappingState = graph.createDataView(packed, {format: 'uint32', length: 5});
  expect(
    () =>
      new GPUPlaceRecognition({
        ...props,
        database: {...props.database, state: overlappingState},
        output: {...props.output, ids}
      })
  ).toThrow(/^place-test.*output.ids.*database.state.*logical byte ranges/);

  const scores = graph.createDataView(packed, {format: 'float32', length: 2});
  const adjacentCount = graph.createDataView(packed, {format: 'uint32', length: 1, byteOffset: 8});
  expect(
    () =>
      new GPUPlaceRecognition({
        ...props,
        output: {
          ...props.output,
          similarity: scores,
          status: {...props.output.status, count: adjacentCount}
        }
      })
  ).toThrow(/^place-test.*output.similarity.*output.status.count.*aligned binding byte ranges/);

  const coBoundFrameIndices = graph.createDataView(packed, {
    format: 'uint32x2',
    length: 4,
    byteOffset: 256
  });
  expect(
    () =>
      new GPUPlaceRecognition({
        ...props,
        database: {...props.database, frameIndices: coBoundFrameIndices},
        output: {...props.output, ids}
      })
  ).toThrow(/^place-test.*output.ids.*read-only database.frameIndices/);
});

it('recovers from early and late delegated scratch collisions without leaking graph resources', () => {
  const clean = fixture(129);
  const cleanBefore = getAuditResourceCounts(clean);
  const cleanContributor = new GPUPlaceRecognition(clean.props);
  cleanContributor.getCommandNodes(clean.graph);
  const cleanAfter = getAuditResourceCounts(clean);

  const colliding = fixture(129);
  const {graph, props} = colliding;
  const originalFactory = graph.createTransientBuffer;
  for (const name of ['query-metadata-0', 'eligible-source-ids-1']) {
    createTransientView(graph, `place-test-internal-cosine-${name}`, 'uint32', 1);
  }
  const before = getAuditResourceCounts(colliding);
  const contributor = new GPUPlaceRecognition(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(graph.createTransientBuffer).toBe(originalFactory);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const after = getAuditResourceCounts(colliding);
  expect(after).toEqual({
    ...before,
    buffers: before.buffers + cleanAfter.buffers - cleanBefore.buffers
  });
  expect(contributor.getCommandNodes(graph)).toBe(nodes);
  expect(getAuditResourceCounts(colliding)).toEqual(after);
});

it('uses full indices for chronological ordering and age in the CPU oracle', () => {
  const reference = new PlaceRecognitionReference(3, 2);
  const patches = {rows: [[1, 0]], complete: 1};
  const rollover = 1n << 32n;
  const previous = rollover - 1n;
  reference.submit(patches, {frameIndex: 0});
  reference.submit(patches, {frameIndex: previous});
  expect(
    reference.submit(patches, {frameIndex: rollover, recentFrameWindow: 0xffffffff})
  ).toMatchObject({ids: [0n], count: 1, complete: 1});
  expect(reference.submit(patches, {frameIndex: rollover + 1n})).toMatchObject({
    ids: [0n, previous],
    requiredCount: 3
  });
  expect(
    reference.submit(patches, {frameIndex: rollover + 2n, insertKeyframe: false})
  ).toMatchObject({ids: [previous, rollover], requiredCount: 3});
});

it('derives the optimizer layout from the 12-word PnP prefix', () => {
  // The loop-pose composition spec exercises the resident edge, including its quaternion round trip.
  const worldToCurrentWithFocalScale = Float32Array.of(1, 0, 0, -12, 0, 1, 0, 0, 0, 0, 1, 0, 1.25);
  const wordCount = GPU_POSE_RECORD_LAYOUT.wordCount;
  const worldToCurrent = worldToCurrentWithFocalScale.subarray(0, wordCount);
  const nominalFocalLength = 500;
  expect(nominalFocalLength * worldToCurrentWithFocalScale[wordCount]).toBe(625);
  const currentToWorld = invertPoseRecord(worldToCurrent);
  expect(currentToWorld[3]).toBe(12);
  const worldToCandidate = Float32Array.of(1, 0, 0, -10, 0, 1, 0, 0, 0, 0, 1, 0);
  const aligned = composePoseRecords(currentToWorld, worldToCandidate);
  expect([aligned[3], aligned[7], aligned[11]]).toEqual([2, 0, 0]);

  // Same centres, with candidate local axes rotated +90 degrees around world Z.
  const worldToRotatedCandidate = Float32Array.of(0, 1, 0, 0, -1, 0, 0, 10, 0, 0, 1, 0);
  const measurement = composePoseRecords(currentToWorld, worldToRotatedCandidate);
  expect([...measurement]).toEqual([0, 1, 0, 0, -1, 0, 0, -2, 0, 0, 1, 0]);
});
