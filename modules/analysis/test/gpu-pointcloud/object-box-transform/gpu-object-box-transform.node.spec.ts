// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {OBJECT_BOX_TRANSFORM_MERGE_DECLARATIONS} from '../../../src/pointcloud-analysis/object-box-transform/object-box-transform-kernels';
import {GPU_POSE_RECORD_LAYOUT} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  getGPUObjectBoxTransformParameterValues,
  GPU_OBJECT_BOX_TRANSFORM_FLAGS as TRANSFORM_FLAGS,
  GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS,
  GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS,
  GPUObjectBoxTransform,
  type GPUObjectBoxTransformProps
} from '../../../src/pointcloud-analysis/object-box-transform/index';
import {MINIMUM_RIGIDITY_TOLERANCE} from '../../../src/pointcloud-analysis/object-box-transform/object-box-transform-parameters';
import {
  GPU_OBJECT_BOX_FLAGS as BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  IDENTITY_POSE,
  makeBox,
  makeMergeFixture,
  makeSeededTransformPairs,
  TRANSLATED_QUARTER_TURN,
  makeTransformFixture,
  makeWeightedCenterFixture,
  SMALL_ROTATION_PERTURBATION,
  SMALL_ROTATION_RESIDUAL_POSE
} from './object-box-transform-fixtures';
import {
  mergeReferenceBoxes,
  packReferenceBoxes,
  transformReferenceBoxes,
  unpackReferenceBoxes
} from './object-box-transform-reference';

function makeNodeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `box-transform-view-${serial++}`, format, length);
  const props = {
    id: 'box-transform-test',
    boxes: view('uint32', 2 * BOX.strideWords),
    objectCount: 2,
    sourceToTarget: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    output: {boxes: view('uint32', 2 * BOX.strideWords)}
  } satisfies GPUObjectBoxTransformProps;
  const mergeOutput = {
    boxes: view('uint32', 2 * BOX.strideWords),
    sourceRows: view('uint32', 2),
    status: {
      count: view('uint32', 1),
      requiredCount: view('uint32', 1),
      overflow: view('uint32', 1),
      approximation: view('uint32', 1)
    }
  };
  return {device, graph, view, props, mergeOutput};
}

it('checks the float64 transform against hand-derived poses, yaw and refusal geometry', () => {
  const {boxes, poses, poseIndices} = makeTransformFixture();
  const transformed = transformReferenceBoxes(unpackReferenceBoxes(boxes), poses, poseIndices);
  expect(transformed[0]).toMatchObject({
    center: [8, 21, 33],
    size: [4, 2, 1],
    up: [1, 0, 0],
    objectId: 0,
    classId: 47,
    status: BOX_STATUS.partial,
    flags: BOX_FLAGS.touchesImageBorder
  });
  // After rotating about Z, heading points halfway from +Z toward +Y. Positive yaw at +X up
  // points toward −Y, so the target-frame yaw is negative.
  expect(transformed[0].yaw).toBeCloseTo(-Math.PI / 4, 6);
  expect(transformed[1].yaw).toBeCloseTo(Math.PI / 4, 6);
  expect(transformed[2].flags).toBe(0);
  const expectedNonRigid = TRANSFORM_FLAGS.nonRigidTransform;
  expect(transformed[3].flags).toBe(expectedNonRigid);
  expect(transformed[3].center).toEqual([-1, 2, 3]);
  expect(transformed[3].yaw).toBeCloseTo(-Math.PI / 4, 6);
  expect(transformed[4].flags).toBe(expectedNonRigid | TRANSFORM_FLAGS.invalidPose);
  expect(transformed[4].center).toEqual([NaN, NaN, NaN]);
  expect(transformed[4].up).toEqual([0, -1, 0]);
  expect(transformed[5].flags).toBe(TRANSFORM_FLAGS.invalidPose);
  expect(transformed[5].up).toEqual([NaN, NaN, NaN]);
  expect(transformed[6].status).toBe(BOX_STATUS.tooFewPoints);
  expect(transformed[6].up).toEqual([1, 0, 0]);
  expect(transformed[7].flags).toBe(TRANSFORM_FLAGS.invalidPose);
  expect(transformed[8].center).toEqual([3.5, 2, 3]);
  expect(transformed[8].flags).toBe(expectedNonRigid);
  expect(transformed[9].flags).toBe(BOX_FLAGS.uncertifiedGeometry);
  expect(transformed[10]).toMatchObject({
    center: [NaN, NaN, NaN],
    yaw: NaN,
    flags: expectedNonRigid | TRANSFORM_FLAGS.invalidPose
  });
  expect(transformed[11].flags).toBe(expectedNonRigid);
  expect(transformed[12].flags).toBe(expectedNonRigid);
  const strict = transformReferenceBoxes(unpackReferenceBoxes(boxes), poses, poseIndices, 0.0001);
  expect(strict[2].flags).toBe(expectedNonRigid);
});

it('refuses unsupported zero tolerance for a pose with a sub-ulp Gram violation', () => {
  const exactResidual = 1 + SMALL_ROTATION_PERTURBATION ** 2 - 1;
  expect(exactResidual).toBe(2 ** -26);
  expect(Math.fround(1 + exactResidual)).toBe(1);
  const source = [makeBox()];
  const [invalid] = transformReferenceBoxes(source, SMALL_ROTATION_RESIDUAL_POSE, undefined, 0);
  expect(invalid).toMatchObject({center: [NaN, NaN, NaN], flags: BOX_FLAGS.invalidParameters});
  const [accepted] = transformReferenceBoxes(
    source,
    SMALL_ROTATION_RESIDUAL_POSE,
    undefined,
    MINIMUM_RIGIDITY_TOLERANCE
  );
  expect(accepted.flags).toBe(0);
  expect(() => getGPUObjectBoxTransformParameterValues({rigidityTolerance: 0})).toThrow(
    `rigidityTolerance must be a finite number in [${MINIMUM_RIGIDITY_TOLERANCE}, 0.125]`
  );
});

it('encloses rotated members around the support mean and keeps failed and missing-ID rows', () => {
  const {boxes, poses, poseIndices} = makeMergeFixture();
  const transformed = transformReferenceBoxes(unpackReferenceBoxes(boxes), poses, poseIndices);
  const merged = mergeReferenceBoxes(transformed);
  expect(merged).toMatchObject({
    sourceRows: [0, 1, 3, 5, 6, 7],
    count: 6,
    requiredCount: 6,
    overflow: 0,
    approximation: 1
  });
  expect(merged.boxes[0]).toMatchObject({
    center: [4.5, 0, 0],
    supportPixelCount: 4,
    yaw: 0,
    classId: 47,
    confidence: 0.75,
    objectId: 0,
    status: BOX_STATUS.partial,
    flags: BOX_FLAGS.touchesImageBorder | TRANSFORM_FLAGS.mergedApproximation
  });
  // The leading box starts at X = -1 and the rotated member reaches X = 9. At X = 4.5,
  // the farther endpoint is 5.5 away, so the weighted-center envelope needs width 11.
  expect(merged.boxes[0].size[0]).toBeCloseTo(11, 6);
  expect(merged.boxes[0].size[1]).toBeCloseTo(4, 6);
  expect(merged.boxes[0].size[2]).toBeCloseTo(2, 5);
  expect(merged.boxes[1].center).toEqual([1, 0, 0]);
  // The second square is rotated by 45 degrees, so its horizontal projections have radius √2.
  expect(merged.boxes[1].size[0]).toBeCloseTo(2 + 2 * Math.SQRT2, 6);
  expect(merged.boxes[1].size[1]).toBe(2);
  expect(merged.boxes[1].size[2]).toBeCloseTo(2 * Math.SQRT2, 6);
  expect(merged.boxes[1].supportPixelCount).toBe(0);
  expect(merged.boxes[2].status).toBe(BOX_STATUS.tooFewPoints);
  expect(merged.boxes[5].flags).toBe(
    TRANSFORM_FLAGS.invalidPose | TRANSFORM_FLAGS.nonRigidTransform
  );
  expect(mergeReferenceBoxes(transformed, 1)).toMatchObject({
    sourceRows: [0],
    count: 1,
    requiredCount: 6,
    overflow: 1,
    approximation: 1
  });
});

it('uses the sole positive support center in either source order', () => {
  const {boxes} = makeWeightedCenterFixture();
  const merged = mergeReferenceBoxes(
    transformReferenceBoxes(unpackReferenceBoxes(boxes), IDENTITY_POSE)
  );
  expect(merged.sourceRows).toEqual([0, 2]);
  expect(merged.boxes.map(box => box.center)).toEqual([
    [2 ** -10, 0, 0],
    [2 ** -10, 0, 0]
  ]);
});

it('refuses invalid shapes, layouts, settings and output ownership with named limits', () => {
  const {device, graph, view, props, mergeOutput} = makeNodeFixture();
  try {
    const refusals: [Partial<GPUObjectBoxTransformProps>, RegExp][] = [
      [{objectCount: 0}, /^box-transform-test objectCount must be an integer in \[1, 2097152\]/],
      [
        {objectCount: GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS + 1},
        /^box-transform-test objectCount must be an integer/
      ],
      [
        {objectCount: 257, merge: true},
        /^box-transform-test objectCount with merge enabled must be at most 256/
      ],
      [{merge: 1 as unknown as boolean}, /^box-transform-test merge must be a boolean/],
      [{boxes: view('uint32', 31)}, /^box-transform-test boxes must have at least 32 rows/],
      [
        {boxes: view('float32', 32) as unknown as typeof props.boxes},
        /^box-transform-test boxes must be packed/
      ],
      [
        {sourceToTarget: view('uint32', 12) as unknown as typeof props.sourceToTarget},
        /^box-transform-test sourceToTarget must be packed/
      ],
      [
        {sourceToTarget: view('float32', 11)},
        /^box-transform-test sourceToTarget pose count \(whole 12-word records\) must be an integer/
      ],
      [
        {sourceToTarget: view('float32', 24)},
        /^box-transform-test sourceToTarget without poseIndices must have 12 rows/
      ],
      [{poseIndices: view('uint32', 3)}, /^box-transform-test poseIndices must have 2 rows/],
      [{parameters: view('float32', 2)}, /^box-transform-test parameters must have 1 rows/],
      [{rigidityTolerance: NaN}, /^box-transform-test rigidityTolerance must be a finite number/],
      [{rigidityTolerance: -0.01}, /^box-transform-test rigidityTolerance must be a finite number/],
      [{rigidityTolerance: 0.2}, /^box-transform-test rigidityTolerance must be a finite number/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /^box-transform-test spatialContext must be local planar with native metric and meter coordinates/
      ],
      [{output: undefined}, /^box-transform-test output must supply boxes/],
      [
        {output: {boxes: view('uint32', 30)}},
        /^box-transform-test output.boxes must have at least 32 rows/
      ],
      [
        {merge: true, output: {boxes: view('uint32', 15)}},
        /^box-transform-test output.boxes must have at least 16 rows/
      ],
      [
        {output: {boxes: props.boxes}},
        /^box-transform-test outputs must not share buffers with inputs/
      ],
      [
        {output: mergeOutput},
        /^box-transform-test output.sourceRows and output.status require merge enabled/
      ],
      [
        {merge: true},
        /^box-transform-test output.sourceRows must supply a packed uint32 view in merge mode/
      ],
      [
        {merge: true, output: {...mergeOutput, sourceRows: view('uint32', 1)}},
        /^box-transform-test output.sourceRows must have at least 2 rows/
      ],
      [
        {merge: true, output: {...mergeOutput, status: undefined}},
        /^box-transform-test output.status in merge mode must supply count, requiredCount, overflow and approximation/
      ],
      [
        {
          merge: true,
          output: {...mergeOutput, status: {...mergeOutput.status, count: view('uint32', 2)}}
        },
        /^box-transform-test output.status.count must have 1 rows/
      ],
      [
        {
          merge: true,
          output: {
            ...mergeOutput,
            status: Object.assign({complete: view('uint32', 1)}, mergeOutput.status)
          }
        },
        /^box-transform-test output.status.complete has no writer; supported fields/
      ],
      [
        {
          merge: true,
          output: {
            ...mergeOutput,
            status: {...mergeOutput.status, overflow: mergeOutput.status.count}
          }
        },
        /^box-transform-test output.status.count.*output.status.overflow.*must not overlap/
      ]
    ];
    for (const [overrides, message] of refusals) {
      expect(() => new GPUObjectBoxTransform({...props, ...overrides})).toThrow(message);
    }
    const foreignGraph = new GPUCommandGraph(device);
    const sourceToTarget = createTransientView(
      foreignGraph,
      'foreign-pose',
      'float32',
      GPU_POSE_RECORD_LAYOUT.wordCount
    );
    expect(() =>
      new GPUObjectBoxTransform({...props, sourceToTarget}).getCommandNodes(graph)
    ).toThrow(/^box-transform-test views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it('accepts logically disjoint outputs across dispatches and checks aligned overlap within each dispatch', () => {
  const {device, graph, view, props, mergeOutput} = makeNodeFixture();
  try {
    const backing = view('uint32', BOX.strideWords + 2);
    const boxes = graph.createDataView(backing.buffer, {format: 'uint32', length: BOX.strideWords});
    const scalarAt = (byteOffset: number) =>
      graph.createDataView(backing.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset
      });
    const count = scalarAt(BOX.strideBytes);
    const nextScalar = scalarAt(BOX.strideBytes + Uint32Array.BYTES_PER_ELEMENT);
    const status = {...mergeOutput.status, count};
    const output = {...mergeOutput, boxes, status};
    const merge = {...props, objectCount: 1, merge: true, output};
    expect(() => new GPUObjectBoxTransform(merge).getCommandNodes(graph)).not.toThrow();
    expect(
      () => new GPUObjectBoxTransform({...merge, output: {...output, sourceRows: nextScalar}})
    ).toThrow(/output.boxes.*output.sourceRows.*aligned binding byte ranges must not overlap/);
    expect(
      () =>
        new GPUObjectBoxTransform({
          ...merge,
          output: {...output, status: {...status, overflow: nextScalar}}
        })
    ).toThrow(
      /output.status.count.*output.status.overflow.*aligned binding byte ranges must not overlap/
    );
    expect(
      () =>
        new GPUObjectBoxTransform({
          ...merge,
          output: {...output, status: {...status, count: scalarAt(0)}}
        })
    ).toThrow(/output.boxes.*output.status.count.*logical byte ranges must not overlap/);
  } finally {
    device.destroy();
  }
});

it('snapshots shapes and bindings and declares bounded, auditable kernel variants', () => {
  const {device, graph, view, props, mergeOutput} = makeNodeFixture();
  try {
    const single = new GPUObjectBoxTransform({...props, parameters: view('float32', 1)});
    const singleNodes = single.getCommandNodes(graph);
    expect(singleNodes).toHaveLength(1);
    const singleSources = getParsedKernelSources(singleNodes);
    expect(singleSources.get('box-transform-test-transform')).not.toContain('poseIndicesOffset');

    const objectCount = GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS;
    const mergeProps = {
      ...props,
      id: 'box-transform-merge-test',
      merge: true,
      objectCount,
      boxes: view('uint32', objectCount * BOX.strideWords),
      poseIndices: view('uint32', objectCount),
      sourceToTarget: view('float32', 2 * GPU_POSE_RECORD_LAYOUT.wordCount),
      output: mergeOutput
    };
    const merged = new GPUObjectBoxTransform(mergeProps);
    mergeProps.objectCount = 123;
    mergeProps.poseIndices = view('uint32', 1);
    mergeProps.output.sourceRows = view('uint32', 1);
    mergeProps.output.status.count = view('uint32', 2);
    const mergeNodes = merged.getCommandNodes(graph);
    expect(mergeNodes.length).toBeLessThanOrEqual(merged.estimatedCommandNodeCount);
    const mergeSources = getParsedKernelSources(mergeNodes);
    expect(mergeSources.get('box-transform-merge-test-transform')).toContain(
      'poseIndicesOffset + index'
    );
    expect(mergeSources.get('box-transform-merge-test-transform')).toContain(
      'guardedAtan2(axisY, axisX)'
    );
    expect(mergeSources.get('box-transform-merge-test-merge')).toContain(
      'member < MAXIMUM_MERGE_OBJECTS'
    );
    expect(mergeSources.get('box-transform-merge-test-publish-status')).toContain(
      'requiredCount > OUTPUT_CAPACITY'
    );
    expect(mergeSources.constantsById.get('box-transform-merge-test-merge')).toMatchObject({
      OBJECT_COUNT: objectCount,
      OUTPUT_CAPACITY: 2
    });
    for (const {source, constants} of [
      ...singleSources.configurations,
      ...mergeSources.configurations
    ]) {
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
    expect(Array.from(getGPUObjectBoxTransformParameterValues({rigidityTolerance: 0.125}))).toEqual(
      [0.125]
    );
  } finally {
    device.destroy();
  }
});

it('matches analytic quarter-turn poses and weighted unions for 24 seeded pairs', () => {
  const {boxes, expected, fused} = makeSeededTransformPairs();
  const transformed = transformReferenceBoxes(boxes, TRANSLATED_QUARTER_TURN);
  const merged = mergeReferenceBoxes(transformed);
  transformed.forEach((box, row) => {
    expect(box.center).toEqual(expected[row].center);
    expect(box.size).toEqual(expected[row].size);
    expect(box.up).toEqual([1, 0, 0]);
  });
  expect(merged).toMatchObject({
    count: 24,
    requiredCount: 24,
    overflow: 0,
    approximation: 1
  });
  merged.boxes.forEach((box, row) => {
    expect(box.center).toEqual(fused[row].center);
    // The float64 reference rotates the explicit corners. Twelve roundoffs on
    // coordinates below 64 m cover the matrix and subsequent subtractions.
    box.size.forEach((extent, axis) =>
      expect(Math.abs(extent - fused[row].size[axis])).toBeLessThanOrEqual(12 * 64 * Number.EPSILON)
    );
  });
});

it('executes the merge accumulator against exact weighted means in both orders', () => {
  const source = `
    fn interpreterUnsignedShift(value: u32, count: u32) -> u32 {
      let low = (value & 0x7fffffffu) >> count;
      return low | (u32((value & 0x80000000u) != 0u) << (31u - count));
    }
    const boxesOffset: u32 = 0u;
    const leadersOffset: u32 = 0u;
    const resultBoxesOffset: u32 = 0u;
    @group(0) @binding(0) var<storage, read> boxes: array<u32>;
    @group(0) @binding(1) var<storage, read> leaders: array<u32>;
    @group(0) @binding(2) var<storage, read_write> resultBoxes: array<u32>;
    ${OBJECT_BOX_TRANSFORM_MERGE_DECLARATIONS}
    @compute @workgroup_size(1) fn main() {
      resultBoxes[0] = bitcast<u32>(getRoundedMergeCenter(0u, 0u, true));
    }
  `;
  // The interpreter can alias an array element read and sign-extend a component
  // in a vector shift. Use equivalent scalar-copy and logical-shift expressions.
  const executable = new WgslExec(
    new WgslParser().parse(
      source
        .replace(
          'let previous = (*accumulator)[word];',
          'let previous = (*accumulator)[word] + 0u;'
        )
        .replace(
          'vec4u(0u, magnitude) >> vec4u(32u - bit)',
          'vec4u(0u, interpreterUnsignedShift(magnitude.x, 32u - bit), interpreterUnsignedShift(magnitude.y, 32u - bit), interpreterUnsignedShift(magnitude.z, 32u - bit))'
        )
    )
  );
  for (const [first, second, firstWeight, secondWeight, expected] of [
    [1, -1 + 2 ** -24, 1, 1, 2 ** -25],
    [-1 + 2 ** -24, 1, 1, 1, 2 ** -25],
    [65536, 1, 1, 511, 128.998046875],
    [1, 65536, 511, 1, 128.998046875],
    [1, 1 + 2 ** -23, 1, 1, 1],
    [1 + 2 ** -22, 1 + 2 ** -23, 1, 1, 1 + 2 ** -22],
    [-(1 + 2 ** -22), -(1 + 2 ** -23), 1, 1, -(1 + 2 ** -22)]
  ]) {
    const boxes = packReferenceBoxes([
      makeBox({center: [first, 0, 4], supportPixelCount: firstWeight}),
      makeBox({center: [second, 0, 4], supportPixelCount: secondWeight})
    ]);
    const result = Uint32Array.of(0xdeadbeef);
    executable.dispatchWorkgroups(
      'main',
      [1, 1, 1],
      {
        0: {0: boxes, 1: Uint32Array.of(0, 0), 2: result}
      },
      {constants: {OBJECT_COUNT: 2, OUTPUT_CAPACITY: 1}}
    );
    expect(new Float32Array(result.buffer)[0], `first center ${first}`).toBe(expected);
  }
});

it('accepts the last legal dense transform row at construction', () => {
  const {device, view, props} = makeNodeFixture();
  try {
    const objectCount = GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS;
    const words = objectCount * BOX.strideWords;
    expect(
      () =>
        new GPUObjectBoxTransform({
          ...props,
          objectCount,
          boxes: view('uint32', words),
          output: {boxes: view('uint32', words)}
        })
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('preserves a usable v1 source yaw seed between the seed and pose cutoffs', () => {
  const source = makeBox({up: [0.5, 65 * 2 ** -27, 0], yaw: 0});
  const [result] = transformReferenceBoxes([source], IDENTITY_POSE);
  expect(result.flags).toBe(0);
  expect(result.center).toEqual(source.center);
  expect(Number.isFinite(result.yaw)).toBe(true);
});
