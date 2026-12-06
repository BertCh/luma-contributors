// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {
  OBJECT_RELATIONS_BOX_WGSL,
  OBJECT_RELATIONS_PARAMETERS_WGSL
} from '../../../src/pointcloud-analysis/object-relations/object-relations-kernels';
import {
  queryPointDistance,
  sampleQueryPoint
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-geometry';
import type {GPUQueryStatusViews} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-scene-ports';
import {GPUQueryScope} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-scope';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  readMolmoGrounding,
  SpatialPerceptionQuery,
  type SpatialQueryPixel
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/index';
import {
  captureQueryObjects,
  combineQueryStatus,
  queryObjectCenter,
  QUERY_OBJECT_CENTER_COMPLETE_WORD,
  getBoxDistanceStatus
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-objects';
import {
  getCompositionReference,
  makeBoxSamples,
  MEDIA
} from './object-geometry-composition-fixture';

it('derives the rotated asymmetric boxes and off-axis metric attributes from the fixed samples', () => {
  const reference = getCompositionReference(makeBoxSamples());
  expect(reference.boxes).toEqual([
    {lower: [0, 0, 6], upper: [2, 4, 7], center: [1, 2, 6.5]},
    {lower: [0, -5, 6], upper: [2, -1, 7], center: [1, -3, 6.5]}
  ]);
  expect(reference.clearance).toBe(1);
  expect(reference.sampleDepth).toBe(4);
  expect(reference.sampleRange).toBe(5);
  expect(reference.sampleDistance).toBe(3);
});

it('routes box measurements to the pair publication and relation requests to the scene publication', async () => {
  const {clearance} = getCompositionReference(makeBoxSamples());
  const query = new SpatialPerceptionQuery({
    openQuery: () => ({
      objectDistance(first, second) {
        expect([first, second]).toEqual([0, 27]);
        return {read: () => ({value: {distanceMeters: clearance}, status: {complete: 1}})};
      },
      objectRelations(first, second) {
        expect([first, second]).toEqual([0, 27]);
        return {
          read: () => ({
            value: {distanceMeters: clearance, relations: ['left']},
            status: {complete: 0, invalidCount: 1}
          })
        };
      },
      submit() {},
      close() {}
    })
  });
  expect(
    await query.dispatch({
      name: 'measure',
      arguments: {a: {kind: 'object', objectId: 0}, b: {kind: 'object', objectId: 27}}
    })
  ).toEqual({
    name: 'measure',
    value: {kind: 'box-to-box', distanceMeters: 1},
    status: {complete: 1}
  });
  expect(await query.dispatch({name: 'relate', arguments: {a: 0, b: 27}})).toMatchObject({
    value: {relations: ['left'], distanceMeters: 1},
    status: {complete: 0, invalidCount: 1}
  });
});

it('retains the largest invalid count from overlapping stage reports and clears pair completeness', () => {
  expect(combineQueryStatus({}, {}).invalidCount).toBeUndefined();
  expect(combineQueryStatus({}, {invalidCount: 0}).invalidCount).toBe(0);
  expect(combineQueryStatus({invalidCount: 2}, {invalidCount: 0}).invalidCount).toBe(2);
  expect(combineQueryStatus({invalidCount: 1}, {invalidCount: 3}).invalidCount).toBe(3);
  expect(getBoxDistanceStatus({invalidCount: 1}, true)).toMatchObject({
    complete: 0,
    invalidCount: 1
  });
});

it('writes original-media edge coordinates once and carries native axial depth into grounding', async () => {
  const {sampleDepth, sampleDistance} = getCompositionReference(makeBoxSamples());
  const query = new SpatialPerceptionQuery<SpatialQueryPixel>({
    openQuery: () => ({
      samplePoint: point => point,
      pointDistance: (first, second) => ({
        read: () => ({
          value: {
            distanceMeters: sampleDistance,
            depthPoints: [first, second].map(({x, y}) => ({
              mm_ix: 0,
              x,
              y,
              media: MEDIA,
              pixelOrigin: 'center',
              depth: sampleDepth
            }))
          },
          status: {complete: 1}
        })
      }),
      submit() {},
      close() {}
    })
  });
  const request = {
    name: 'measure',
    arguments: {
      a: {kind: 'point', point: {x: 5, y: 1, view: 'source'}},
      b: {kind: 'point', point: {x: 6, y: 1, view: 'source'}}
    }
  } as const;
  const native = await query.dispatch(request);
  expect(native.value.depthPoints?.[0]).toMatchObject({
    x: 5,
    y: 1,
    depth: 4,
    pixelOrigin: 'center'
  });
  const grounding = readMolmoGrounding(await query.dispatchGrounding(request));
  expect(grounding.multi_modal[0]).toMatchObject({
    type: 'points_3d',
    coordinates: [
      {x: 5.5, y: 1.5, x_norm: 5.5 / 12, y_norm: 1.5 / 4, depth: 4},
      {x: 6.5, y: 1.5, x_norm: 6.5 / 12, y_norm: 1.5 / 4, depth: 4}
    ]
  });
});

it('requires evidence from both endpoint samplers and counts a shared unresolved word once', async () => {
  const {device} = createKernelAuditContext('point-evidence');
  const scope = new GPUQueryScope(device, 'point-evidence');
  const lossBuffer = scope.graph.createTransientBuffer({
    id: 'first-loss',
    byteLength: 8,
    usage: Buffer.STORAGE
  });
  const firstLoss = scope.graph.createDataView(lossBuffer, {
    format: 'uint32',
    length: 1
  });
  const secondLoss = createTransientView(scope.graph, 'second-loss', 'uint32', 1);
  const complete = createTransientView(scope.graph, 'complete', 'uint32', 1);
  const equivalentLossView = scope.graph.createDataView(lossBuffer, {
    format: 'uint32',
    length: 1
  });
  const offsetLoss = scope.graph.createDataView(lossBuffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const secondComplete = createTransientView(scope.graph, 'second-complete', 'uint32', 1);
  const output = scope.output.bind(scope);
  vi.spyOn(scope, 'output').mockImplementation((name, count) => {
    const result = output(name, count);
    return {
      ...result,
      read: async () => Uint32Array.of(0x7fc00000, 1, 0x40000000, 0, 0, 0, 0, 0, 0, 0, 0, 1)
    };
  });
  vi.spyOn(scope, 'copyWords').mockReturnValue(async () => Uint32Array.of(1));
  const sample = (status?: GPUQueryStatusViews) =>
    sampleQueryPoint(
      scope,
      {
        media: {kind: 'image', width: 1, height: 1, mediaIndex: 0},
        metricFrame: 'world',
        pointGrid: {
          positions: createTransientView(scope.graph, scope.name('positions'), 'float32x3', 1),
          normals: createTransientView(scope.graph, scope.name('normals'), 'float32x3', 1),
          depth: createTransientView(scope.graph, scope.name('depth'), 'float32', 1),
          validity: createTransientView(scope.graph, scope.name('validity'), 'uint32', 1),
          status
        }
      },
      {x: 0, y: 0, view: 'camera'}
    );
  try {
    const known = sample({complete});
    const unknown = sample();
    for (const [first, second] of [
      [known, unknown],
      [unknown, known]
    ]) {
      const result = await queryPointDistance(scope, first, second).read();
      expect(result.value.distanceMeters).toBeNull();
      expect.soft(result.status.complete).toBeUndefined();
    }
    const box = {
      words: createTransientView(scope.graph, 'certified-box-center', 'uint32', 9),
      frame: 'world',
      readStatus: async () => ({complete: 1 as const})
    };
    for (const [first, second] of [
      [box, unknown],
      [unknown, box]
    ]) {
      const result = await queryPointDistance(scope, first, second).read();
      expect(result.value.distanceMeters).toBeNull();
      expect.soft(result.status.complete).toBeUndefined();
    }
    expect((await queryPointDistance(scope, box, known).read()).status.complete).toBe(1);

    const absent = await queryPointDistance(
      scope,
      known,
      sample({complete: secondComplete})
    ).read();
    expect(absent.value.distanceMeters).toBeNull();
    expect(absent.status.complete).toBe(1);

    const first = sample({unresolvedCount: firstLoss});
    const shared = await queryPointDistance(
      scope,
      first,
      sample({unresolvedCount: equivalentLossView})
    ).read();
    const independent = await queryPointDistance(
      scope,
      first,
      sample({unresolvedCount: secondLoss})
    ).read();
    const adjacent = await queryPointDistance(
      scope,
      first,
      sample({unresolvedCount: offsetLoss})
    ).read();
    expect(shared.status).toMatchObject({complete: 0, unresolvedCount: 1});
    expect(independent.status).toMatchObject({
      complete: 0,
      unresolvedCount: 2
    });
    expect(adjacent.status).toMatchObject({complete: 0, unresolvedCount: 2});
  } finally {
    scope.close();
    device.destroy();
  }
});

it('packs the selected raster cell without rounding the input across a half pixel', () => {
  const {device} = createKernelAuditContext('grid-pixel');
  const scope = new GPUQueryScope(device, 'grid-pixel');
  const pixels = vi.spyOn(scope, 'pixels');
  const view = {
    media: {kind: 'image', width: 2, height: 1, mediaIndex: 0} as const,
    metricFrame: 'world',
    pointGrid: {
      positions: createTransientView(scope.graph, 'grid-positions', 'float32x3', 2),
      normals: createTransientView(scope.graph, 'grid-normals', 'float32x3', 2),
      depth: createTransientView(scope.graph, 'grid-depth', 'float32', 2),
      validity: createTransientView(scope.graph, 'grid-validity', 'uint32', 2)
    }
  };
  try {
    for (const value of [0.5 - 2 ** -27, 0.5, -0.5, -0.5 - 2 ** -27, 1.5 - 2 ** -27, 1.5]) {
      expect(sampleQueryPoint(scope, view, {x: value, y: 0, view: 'camera'}).point?.x).toBe(value);
    }
    expect(pixels.mock.calls).toEqual([
      [0, 0],
      [1, 0],
      [0, 0],
      [-1, 0],
      [1, 0],
      [2, 0]
    ]);
  } finally {
    scope.close();
    device.destroy();
  }
});

it('leaves the self-measurement endpoint invalid for a nonfinite yaw or zero up', () => {
  const {device} = createKernelAuditContext('self-orientation');
  const scope = new GPUQueryScope(device, 'self-orientation');
  const kernel = vi.spyOn(scope, 'kernel');
  try {
    const capture = captureQueryObjects(scope, {
      boxes: createTransientView(scope.graph, 'self-box', 'uint32', BOX.strideWords),
      identities: createTransientView(scope.graph, 'self-identity', 'uint32x2', 1),
      classNames: new Map(),
      metricFrame: 'world'
    });
    const endpoint = queryObjectCenter(scope, capture, 5, true);
    const [, {body, declarations, constants}] = kernel.mock.calls[0];
    const source = `
@group(0) @binding(0) var<storage, read> objectIds: array<u32>;
@group(0) @binding(1) var<storage, read> boxWords: array<u32>;
@group(0) @binding(2) var<storage, read_write> answerWords: array<u32>;
const objectIdsOffset = 0u;
const boxWordsOffset = 0u;
const answerWordsOffset = 0u;
${declarations}
@compute @workgroup_size(1) fn main() {
${body}
}`;
    const execution = new WgslExec(new WgslParser().parse(source));
    // Execute the production reader's guard with a scalar return. The interpreter
    // cannot evaluate the matrix construction in its successful struct return.
    const relationGuard = OBJECT_RELATIONS_BOX_WGSL.slice(
      0,
      OBJECT_RELATIONS_BOX_WGSL.indexOf('  let basis = getObjectBoxAxes(rawUp, 0.0);')
    )
      .replace('-> ObjectBox {', '-> bool {')
      .replace('  var result: ObjectBox;', '')
      .replaceAll('return result;', 'return false;');
    const relationReader = new WgslExec(
      new WgslParser().parse(`
@group(0) @binding(0) var<storage, read> boxes: array<u32>;
@group(0) @binding(1) var<storage, read_write> usable: array<u32>;
@group(0) @binding(2) var<storage, read> parameters: array<f32>;
const boxesOffset = 0u;
const parametersOffset = 0u;
${OBJECT_RELATIONS_PARAMETERS_WGSL}
${relationGuard}
  return true;
}
@compute @workgroup_size(1) fn main() {
  usable[0] = u32(getObjectBox(0u));
}`)
    );
    for (const {yaw, up, usable} of [
      {yaw: 0, up: [0, -1, 0], usable: 1},
      {yaw: Math.fround(Math.PI / 2), up: [0, -1, 0], usable: 0},
      {yaw: Math.fround(Math.PI / 2) - 2 ** -23, up: [0, -1, 0], usable: 1},
      {yaw: NaN, up: [0, -1, 0], usable: 0},
      {yaw: 0, up: [0, 0, 0], usable: 0},
      {yaw: 0, up: [0.5, 0, 0], usable: 0},
      {yaw: 2, up: [0, -1, 0], usable: 0},
      {yaw: 0.5, up: [0.5, -0.25, 0], usable: 1}
    ]) {
      const box = new Uint32Array(BOX.strideWords);
      const geometry = new Float32Array(box.buffer);
      geometry.set([3, 5, 7], BOX.center);
      geometry.set([1, 2, 3], BOX.size);
      geometry.set(up, BOX.up);
      geometry[BOX.yaw] = yaw;
      box[BOX.status] = GPU_OBJECT_BOX_STATUS.ok;
      box[BOX.flags] = GPU_OBJECT_BOX_FLAGS.occupied;
      const answer = new Uint32Array(endpoint.length).fill(0xdeadbeef);
      execution.dispatchWorkgroups(
        'main',
        1,
        {0: {0: Uint32Array.of(5, 0), 1: box, 2: answer}},
        {constants}
      );
      const relationUsable = Uint32Array.of(0xdeadbeef);
      relationReader.dispatchWorkgroups('main', 1, {
        0: {0: box, 1: relationUsable, 2: new Float32Array(1)}
      });
      expect(relationUsable[0]).toBe(usable);
      expect.soft(answer[3]).toBe(usable);
      expect.soft(answer[QUERY_OBJECT_CENTER_COMPLETE_WORD]).toBe(usable);
    }
  } finally {
    scope.close();
    device.destroy();
  }
});

it('gathers seeded asymmetric pixel rows and refuses malformed geometry before publication', () => {
  const {device} = createKernelAuditContext('sampled-geometry');
  const scope = new GPUQueryScope(device, 'sampled-geometry');
  const kernel = vi.spyOn(scope, 'kernel');
  const width = 3;
  const height = 2;
  const pointCount = width * height;
  const view = {
    media: {kind: 'image', width, height, mediaIndex: 0} as const,
    metricFrame: 'world',
    pointGrid: {
      positions: createTransientView(scope.graph, 'geometry-positions', 'float32x3', pointCount),
      normals: createTransientView(scope.graph, 'geometry-normals', 'float32x3', pointCount),
      depth: createTransientView(scope.graph, 'geometry-depth', 'float32', pointCount),
      validity: createTransientView(scope.graph, 'geometry-validity', 'uint32', pointCount)
    }
  };
  const asWords = (values: Float32Array) =>
    new Uint32Array(values.buffer, values.byteOffset, values.length);
  let seed = 0xeccf017a;
  const next = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  try {
    sampleQueryPoint(scope, view, {x: 0, y: 0, view: 'camera'});
    const [, {body, declarations, constants, bindings}] = kernel.mock.calls[0];
    const ports = bindings
      .map(
        ({name, access}, index) =>
          `@group(0) @binding(${index}) var<storage, ${access}> ${name}: array<u32>;
       const ${name}Offset = 1u;`
      )
      .join('\n');
    const execution = new WgslExec(
      new WgslParser().parse(`
${ports}
${declarations}
@compute @workgroup_size(1) fn main() {
${body}
}`)
    );
    for (let trial = 0; trial < 28; trial++) {
      const x = Math.floor(next() * width);
      const y = Math.floor(next() * height);
      const referenceRow = y * width + x;
      const positions = Float32Array.from({length: 1 + pointCount * 3}, () => 10 * next() - 5);
      const normals = Float32Array.from({length: 1 + pointCount * 3}, () => next() - 0.5);
      const depth = Float32Array.from({length: 1 + pointCount}, (_, row) => row + 1);
      const validity = new Uint32Array(1 + pointCount).fill(1);
      const query = Float32Array.of(NaN, x, y);
      const answer = new Uint32Array(10).fill(0xdeadbeef);
      const vectorOffset = 1 + 3 * referenceRow;
      const depthOffset = 1 + referenceRow;
      if (trial === 0) validity[depthOffset] = 0;
      if (trial >= 1 && trial <= 4) depth[depthOffset] = [NaN, Infinity, 0, -1][trial - 1];
      if (trial === 5) positions[vectorOffset + 2] = Infinity;
      if (trial === 6) query[2] = height;
      if (trial === 7) query[1] = -1;
      execution.dispatchWorkgroups(
        'main',
        1,
        {
          0: {
            0: asWords(query),
            1: asWords(positions),
            2: asWords(depth),
            3: asWords(normals),
            4: validity,
            5: answer
          }
        },
        {constants}
      );
      expect([answer[0], answer[9]]).toEqual([0xdeadbeef, 0xdeadbeef]);
      const expected =
        trial < 8
          ? new Array<number>(8).fill(0)
          : [
              ...asWords(positions).slice(vectorOffset, vectorOffset + 3),
              1,
              asWords(depth)[depthOffset],
              ...asWords(normals).slice(vectorOffset, vectorOffset + 3)
            ];
      expect.soft(Array.from(answer.slice(1, 9)), `sample case ${trial}`).toEqual(expected);
    }
  } finally {
    scope.close();
    device.destroy();
  }
});

it('keeps the on-demand sampler on the original side of both image borders', () => {
  const {device} = createKernelAuditContext('sample-border');
  const scope = new GPUQueryScope(device, 'sample-border');
  const pixels = vi.spyOn(scope, 'pixels');
  const kernel = vi.spyOn(scope, 'kernel');
  const view = {
    media: {kind: 'image', width: 2, height: 1, mediaIndex: 0} as const,
    metricFrame: 'world',
    samplePoints: () => ({
      positions: createTransientView(scope.graph, scope.name('positions'), 'float32x3', 1),
      normals: createTransientView(scope.graph, scope.name('normals'), 'float32x3', 1),
      depth: createTransientView(scope.graph, scope.name('depth'), 'float32', 1),
      validity: createTransientView(scope.graph, scope.name('validity'), 'uint32', 1)
    })
  };
  const coordinates = [1.5 - 2 ** -27, 1.5, -0.5 - 2 ** -27, -0.5, 0.25];
  try {
    for (const x of coordinates) {
      expect(sampleQueryPoint(scope, view, {x, y: 0, view: 'camera'}).point?.x).toBe(x);
    }
    expect(pixels.mock.calls.map(([x]) => Math.fround(x))).toEqual([
      1.5 - 2 ** -23,
      1.5,
      -0.5 - 2 ** -24,
      -0.5,
      0.25
    ]);
    // A sampler may return a usable row for every request. The public query must
    // still enforce its own footprint using the original host coordinates.
    const {body, declarations, bindings} = kernel.mock.calls[0][1];
    const ports = bindings
      .map(
        ({name, access}, index) =>
          `@group(0) @binding(${index}) var<storage, ${access}> ${name}: array<u32>;
const ${name}Offset = 0u;`
      )
      .join('\n');
    const execution = new WgslExec(
      new WgslParser().parse(`
${ports}
${declarations}
@compute @workgroup_size(1) fn main() {
${body}
}`)
    );
    for (const [index, [, kernelProps]] of kernel.mock.calls.entries()) {
      const answer = new Uint32Array(8);
      const asWords = (values: Float32Array) => new Uint32Array(values.buffer);
      execution.dispatchWorkgroups(
        'main',
        1,
        {
          0: {
            0: asWords(Float32Array.of(...pixels.mock.calls[index])),
            1: asWords(Float32Array.of(0, 0, 2)),
            2: asWords(Float32Array.of(2)),
            3: asWords(Float32Array.of(0, 0, -1)),
            4: Uint32Array.of(1),
            5: answer
          }
        },
        {constants: kernelProps.constants}
      );
      expect.soft(answer[3]).toBe([1, 0, 0, 1, 1][index]);
    }
  } finally {
    scope.close();
    device.destroy();
  }
});
