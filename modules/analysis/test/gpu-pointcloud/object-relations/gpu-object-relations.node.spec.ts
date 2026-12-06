// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {OPERATION_FORM_CONTRACTS} from '../../../src/gpu-spatial-analysis/ontology/all-entry-points/operation-form-contracts';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {
  GPU_OBJECT_RELATION_FLAGS as RELATION,
  GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT,
  GPU_OBJECT_RELATIONS_MISSING_ROW,
  GPU_OBJECT_RELATIONS_PARAMETER_LENGTH,
  GPUObjectRelations,
  getGPUObjectRelationsParameterValues,
  type GPUObjectRelationsProps
} from '../../../src/pointcloud-analysis/object-relations/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeObjectRelationsReference,
  packRelationFixtureBoxes
} from './object-relations-reference';
import {
  CROSSING_SUPPORT_BOXES,
  DEGENERATE_SEED_BOXES,
  DIAGONALLY_SEPARATED_BOXES,
  EQUAL_ENTRY_BOXES,
  MIXED_UP_BOXES,
  MIXED_UP_CUBES,
  MIXED_UP_EDGE_BOXES,
  MIXED_UP_INTERSECTING_BOXES,
  NEARLY_ALIGNED_GRAVITY_BOXES,
  OPPOSITE_UP_BOXES,
  PARALLEL_ROTATED_STRIPS,
  POSITIVE_THRESHOLD_BOXES,
  RANKED_BOXES,
  ROUNDED_DISTANCE_TIE_BOXES,
  SEED_THRESHOLD_BOXES,
  SMALL_SEPARATED_BOXES,
  STACKED_BOXES,
  THIN_CONTAINMENT_BOXES,
  makeSeededAxisRelations,
  STRICT_VISIBILITY_BOXES
} from './object-relations-scenes';

function makeNodeFixture(objectCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `relations-view-${serial++}`, format, length);
  const pairCount = objectCount ** 2;
  const props = {
    id: 'scene-test',
    boxes: view('uint32', objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
    output: {
      flags: view('uint32', pairCount),
      distance: view('float32', pairCount),
      nearestRows: view('uint32', pairCount),
      visibility: view('uint32', objectCount),
      status: {
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1)
      }
    }
  } satisfies GPUObjectRelationsProps;
  return {graph, view, props};
}

it('uses rotated box surfaces and combines orthogonal distances in quadrature', () => {
  const parameters = getGPUObjectRelationsParameterValues();
  const diagonal = computeObjectRelationsReference(
    packRelationFixtureBoxes(DIAGONALLY_SEPARATED_BOXES),
    parameters
  );
  expect(diagonal.distance[1]).toBeCloseTo(Math.hypot(2 - Math.SQRT2, 1), 6);
  expect(diagonal.distance[2]).toBe(diagonal.distance[1]);
  expect(diagonal.flags[1] & RELATION.below).toBe(RELATION.below);
  expect(diagonal.flags[2] & RELATION.above).toBe(RELATION.above);
  const strips = computeObjectRelationsReference(
    packRelationFixtureBoxes(PARALLEL_ROTATED_STRIPS),
    parameters
  );
  expect(strips.distance[1]).toBeCloseTo(0.5, 5);
  expect(strips.flags[1] & RELATION.inside).toBe(0);
  const seeded = computeObjectRelationsReference(
    packRelationFixtureBoxes(SEED_THRESHOLD_BOXES),
    parameters
  );
  expect(seeded.distance[1]).toBeCloseTo(2, 6);
});

it('requires footprint support, uses directed volume fraction and separates contact from above', () => {
  const words = packRelationFixtureBoxes(STACKED_BOXES);
  const count = STACKED_BOXES.length;
  const halfSupport = computeObjectRelationsReference(
    words,
    getGPUObjectRelationsParameterValues({
      minimumSupportFraction: 0.5,
      minimumContainmentFraction: 0.75
    })
  );
  expect(halfSupport.flags[count] & (RELATION.on | RELATION.above)).toBe(RELATION.on);
  expect(halfSupport.flags[2 * count] & RELATION.on).toBe(RELATION.on);
  expect(halfSupport.flags[3 * count] & RELATION.on).toBe(0);
  expect(halfSupport.flags[4 * count] & RELATION.inside).toBe(RELATION.inside);
  expect(halfSupport.flags[4] & RELATION.inside).toBe(0);
  expect(halfSupport.flags[5 * count] & RELATION.above).toBe(RELATION.above);
  expect(halfSupport.distance[5 * count]).toBe(3.5);
  const stricter = computeObjectRelationsReference(
    words,
    getGPUObjectRelationsParameterValues({
      minimumSupportFraction: 0.51,
      minimumContainmentFraction: 0.76
    })
  );
  expect(stricter.flags[2 * count] & RELATION.on).toBe(0);
  expect(stricter.flags[4 * count] & RELATION.inside).toBe(0);
  const crossed = packRelationFixtureBoxes(CROSSING_SUPPORT_BOXES);
  expect(
    computeObjectRelationsReference(
      crossed,
      getGPUObjectRelationsParameterValues({
        minimumSupportFraction: 0.24
      })
    ).flags[2] & RELATION.on
  ).toBe(RELATION.on);
  expect(
    computeObjectRelationsReference(
      crossed,
      getGPUObjectRelationsParameterValues({
        minimumSupportFraction: 0.26
      })
    ).flags[2] & RELATION.on
  ).toBe(0);
});

it('orders by surface distance and input row, retains unknown classes and uses the first box hit', () => {
  const words = packRelationFixtureBoxes(RANKED_BOXES);
  const result = computeObjectRelationsReference(words, getGPUObjectRelationsParameterValues());
  expect([...result.nearestRows.slice(0, 5)]).toEqual([
    2,
    3,
    1,
    4,
    GPU_OBJECT_RELATIONS_MISSING_ROW
  ]);
  expect([...result.visibility]).toEqual([0, 1, 1, 1, 0]);
  expect(result.flags[2] & RELATION.nearestOfClass).toBe(RELATION.nearestOfClass);
  expect(result.flags[3] & RELATION.nearestOfClass).toBe(0);
  expect(result.flags[4] & RELATION.nearestOfClass).toBe(0);
  expect(result.flags[1] & RELATION.behind).toBe(RELATION.behind);
  expect(result.flags[4] & RELATION.inFront).toBe(RELATION.inFront);
  const rotatedCamera = computeObjectRelationsReference(
    words,
    getGPUObjectRelationsParameterValues({
      cameraRight: [0, 0, 2],
      cameraForward: [3, 0, 0],
      visibilityTolerance: 20
    })
  );
  expect(rotatedCamera.flags[1] & (RELATION.right | RELATION.behind)).toBe(RELATION.right);
  expect(rotatedCamera.flags[2] & (RELATION.left | RELATION.inFront)).toBe(RELATION.inFront);
  expect([...rotatedCamera.visibility]).toEqual([1, 1, 1, 1, 1]);
  const equalEntry = computeObjectRelationsReference(
    packRelationFixtureBoxes(EQUAL_ENTRY_BOXES),
    getGPUObjectRelationsParameterValues({minimumContainmentFraction: 1})
  );
  expect([...equalEntry.visibility]).toEqual([1, 1]);
  expect(equalEntry.flags[1] & RELATION.inside).toBe(RELATION.inside);
  expect(equalEntry.flags[2] & RELATION.inside).toBe(0);
});

it('reports malformed records and mismatched gravity without letting an invalid blocker hide a box', () => {
  const result = computeObjectRelationsReference(
    packRelationFixtureBoxes(MIXED_UP_BOXES),
    getGPUObjectRelationsParameterValues()
  );
  expect(result.invalidCount).toBe(1);
  expect(result.unresolvedCount).toBe(4);
  expect(result.complete).toBe(0);
  expect(result.flags[4] & RELATION.on).toBe(RELATION.on);
  expect(result.flags[2] & (RELATION.valid | RELATION.inFront)).toBe(
    RELATION.valid | RELATION.inFront
  );
  expect(result.distance[2]).toBeCloseTo(Math.hypot(4, 3), 6);
  expect(result.flags[3]).toBe(0);
  expect(result.distance[3]).toBeNaN();
  expect(result.visibility[0]).toBe(1);
  expect(result.visibility[3]).toBe(0);
});

it('preserves distance, camera directions and nearest-class flags between different up axes', () => {
  const parameters = getGPUObjectRelationsParameterValues();
  const cubes = computeObjectRelationsReference(
    packRelationFixtureBoxes(MIXED_UP_CUBES),
    parameters
  );
  expect([...cubes.distance.slice(1, 3)]).toEqual([2, 2]);
  expect(cubes.flags[1] & (RELATION.left | RELATION.nearestOfClass)).toBe(
    RELATION.left | RELATION.nearestOfClass
  );
  expect(cubes.flags[2] & RELATION.right).toBe(RELATION.right);
  expect(cubes.flags[1] & (RELATION.above | RELATION.below | RELATION.on | RELATION.inside)).toBe(
    0
  );
  expect([...cubes.nearestRows]).toEqual([
    1,
    GPU_OBJECT_RELATIONS_MISSING_ROW,
    0,
    GPU_OBJECT_RELATIONS_MISSING_ROW
  ]);
  expect(cubes.unresolvedCount).toBe(2);
  const edgeGap = computeObjectRelationsReference(
    packRelationFixtureBoxes(MIXED_UP_EDGE_BOXES),
    parameters
  );
  expect(edgeGap.distance[1]).toBe(2);
  const intersection = computeObjectRelationsReference(
    packRelationFixtureBoxes(MIXED_UP_INTERSECTING_BOXES),
    parameters
  );
  expect(intersection.distance[1]).toBe(0);
});

it('levels only co-directed up axes within the angular tolerance and keeps physical distance', () => {
  const boxes = packRelationFixtureBoxes(NEARLY_ALIGNED_GRAVITY_BOXES);
  const tolerated = computeObjectRelationsReference(
    boxes,
    getGPUObjectRelationsParameterValues({contactTolerance: 0.3})
  );
  const strict = computeObjectRelationsReference(
    boxes,
    getGPUObjectRelationsParameterValues({contactTolerance: 0.3, maximumUpAngleDegrees: 0.5})
  );
  const exact = computeObjectRelationsReference(
    boxes,
    getGPUObjectRelationsParameterValues({contactTolerance: 0.3, maximumUpAngleDegrees: 0})
  );
  const opposite = computeObjectRelationsReference(
    packRelationFixtureBoxes(OPPOSITE_UP_BOXES),
    getGPUObjectRelationsParameterValues({contactTolerance: 0.3, maximumUpAngleDegrees: 15})
  );
  const gravity = RELATION.above | RELATION.on | RELATION.approximation;
  expect(tolerated.flags[2] & gravity).toBe(gravity);
  expect(tolerated.flags[1] & (RELATION.below | RELATION.approximation)).toBe(
    RELATION.below | RELATION.approximation
  );
  expect([tolerated.complete, tolerated.unresolvedCount]).toEqual([1, 0]);
  expect(strict.flags[2] & gravity).toBe(0);
  expect([strict.complete, strict.unresolvedCount]).toEqual([0, 2]);
  expect([exact.complete, exact.unresolvedCount]).toEqual([0, 2]);
  expect([opposite.complete, opposite.unresolvedCount]).toEqual([0, 2]);
  expect(opposite.flags[2] & gravity).toBe(0);
  // The original subject's lowest corner extends cos(theta) + sin(theta) in camera Y.
  expect(tolerated.distance[2]).toBeCloseTo(1.25 - 65 / Math.hypot(64, 1), 6);
  expect(strict.distance[2]).toBe(tolerated.distance[2]);
});

it('accepts a full 128-slot relation and query scene', () => {
  const {props} = makeNodeFixture(GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT);
  expect(new GPUObjectRelations(props).objectCount).toBe(128);
});

it('breaks a distance tie after rounding to float32', () => {
  const result = computeObjectRelationsReference(
    packRelationFixtureBoxes(ROUNDED_DISTANCE_TIE_BOXES),
    getGPUObjectRelationsParameterValues()
  );
  expect([...result.distance.slice(1, 3)]).toEqual([1, 1]);
  expect([...result.nearestRows.slice(0, 3)]).toEqual([1, 2, GPU_OBJECT_RELATIONS_MISSING_ROW]);
  expect(result.flags[1] & RELATION.nearestOfClass).toBe(RELATION.nearestOfClass);
  expect(result.flags[2] & RELATION.nearestOfClass).toBe(0);
});

it('rejects unusable yaw frames and diagnoses unsupported gravity at extreme extent ratios', () => {
  const parameters = getGPUObjectRelationsParameterValues({minimumContainmentFraction: 0.25});
  const degenerate = computeObjectRelationsReference(
    packRelationFixtureBoxes(DEGENERATE_SEED_BOXES),
    parameters
  );
  expect([degenerate.complete, degenerate.invalidCount, degenerate.unresolvedCount]).toEqual([
    0, 2, 0
  ]);
  expect([...degenerate.flags]).toEqual([0, 0, 0, 0]);
  expect([...degenerate.visibility]).toEqual([0, 0]);
  expect(degenerate.distance[1]).toBeNaN();
  const thin = computeObjectRelationsReference(
    packRelationFixtureBoxes(THIN_CONTAINMENT_BOXES),
    parameters
  );
  expect([thin.complete, thin.invalidCount, thin.unresolvedCount]).toEqual([0, 0, 2]);
  expect(thin.flags[1] & RELATION.inside).toBe(0);
  expect(thin.distance[1]).toBe(0);
  const small = computeObjectRelationsReference(
    packRelationFixtureBoxes(SMALL_SEPARATED_BOXES),
    parameters
  );
  expect([small.complete, small.invalidCount, small.unresolvedCount]).toEqual([1, 0, 0]);
  expect(small.distance[1]).toBe(2 ** -21);
});

it('applies nonzero vertical and camera cutoffs without changing the surface gap', () => {
  const boxes = packRelationFixtureBoxes(POSITIVE_THRESHOLD_BOXES);
  const decisions = RELATION.above | RELATION.right | RELATION.behind;
  const baseline = computeObjectRelationsReference(boxes, getGPUObjectRelationsParameterValues());
  const thresholded = computeObjectRelationsReference(
    boxes,
    getGPUObjectRelationsParameterValues({verticalGapThreshold: 0.25, directionTolerance: 0.5})
  );
  expect(baseline.flags[2] & decisions).toBe(decisions);
  expect(thresholded.flags[2] & decisions).toBe(0);
  expect(thresholded.distance[2]).toBe(0.125);
});

it('refuses malformed inputs, destinations and status at construction', () => {
  const {view, props} = makeNodeFixture();
  const check = (patch: Partial<GPUObjectRelationsProps>, message: RegExp) =>
    expect(() => new GPUObjectRelations({...props, ...patch})).toThrow(message);
  const wrongFormat = view('float32', 32) as unknown as typeof props.boxes;
  check({boxes: wrongFormat}, /^scene-test boxes must be packed, uint32-aligned uint32 GPU data/);
  check({boxes: view('uint32', 31)}, /^scene-test boxes.length must be a multiple of 16 words/);
  check({boxes: view('uint32', 129 * 16)}, /^scene-test boxes object count must be at most 128/);
  check({parameters: view('float32', 15)}, /^scene-test parameters must have 16 rows/);
  check({inputComplete: view('uint32', 2)}, /^scene-test inputComplete must have 1 rows/);
  check(
    {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'native'}},
    /^scene-test units native are not supported; results are in meters/
  );
  check(
    {output: null as unknown as typeof props.output},
    /^scene-test output must be a record of caller-owned views/
  );
  check(
    {output: {...props.output, status: null as unknown as typeof props.output.status}},
    /^scene-test output.status must be a record of caller-owned uint32 scalar views/
  );
  check(
    {output: {...props.output, flags: view('uint32', 3)}},
    /^scene-test output.flags must have 4 rows/
  );
  check(
    {output: {...props.output, distance: view('float32', 3)}},
    /^scene-test output.distance must have 4 rows/
  );
  check(
    {output: {...props.output, nearestRows: view('uint32', 3)}},
    /^scene-test output.nearestRows must have 4 rows/
  );
  check(
    {output: {...props.output, visibility: view('uint32', 3)}},
    /^scene-test output.visibility must have 2 rows/
  );
  check(
    {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
    /^scene-test output.status.complete must have 1 rows/
  );
  const unsupported = {...props.output.status, uncertainCount: view('uint32', 1)};
  check(
    {output: {...props.output, status: unsupported}},
    /^scene-test output.status.uncertainCount is unsupported/
  );
  check(
    {output: {...props.output, nearestRows: props.output.flags}},
    /^scene-test .*output.flags.*output.nearestRows/
  );
  check(
    {inputComplete: props.output.status.complete},
    /^scene-test outputs must not share buffers with inputs: output.status.complete conflicts with inputComplete/
  );
});

it('allows aligned-range overlap only for disjoint outputs used in separate dispatches', () => {
  const {graph, view, props} = makeNodeFixture();
  const backing = view('uint32', 8);
  const flags = graph.createDataView(backing.buffer, {format: 'uint32', length: 4, byteOffset: 0});
  const nearestRows = graph.createDataView(backing.buffer, {
    format: 'uint32',
    length: 4,
    byteOffset: 16
  });
  const distance = graph.createDataView(backing.buffer, {
    format: 'float32',
    length: 4,
    byteOffset: 16
  });
  const contributor = new GPUObjectRelations({
    ...props,
    output: {...props.output, flags, nearestRows}
  });
  expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(
    () => new GPUObjectRelations({...props, output: {...props.output, flags, distance}})
  ).toThrow(
    /^scene-test .*output.flags.*output.distance.*aligned binding byte ranges must not overlap/
  );
});

it('validates every numeric settings range and encodes normalized runtime axes', () => {
  const {props} = makeNodeFixture();
  for (const name of [
    'verticalGapThreshold',
    'contactTolerance',
    'directionTolerance',
    'visibilityTolerance',
    'minimumSupportFraction',
    'minimumContainmentFraction'
  ] as const) {
    expect(() => new GPUObjectRelations({...props, [name]: -1})).toThrow(
      `scene-test ${name} must be a finite number in`
    );
  }
  expect(() => new GPUObjectRelations({...props, minimumSupportFraction: 2})).toThrow(
    'scene-test minimumSupportFraction'
  );
  expect(() => new GPUObjectRelations({...props, minimumContainmentFraction: NaN})).toThrow(
    'scene-test minimumContainmentFraction'
  );
  expect(() => new GPUObjectRelations({...props, viewpoint: [Infinity, 0, 0]})).toThrow(
    'scene-test viewpoint[0]'
  );
  expect(() => new GPUObjectRelations({...props, cameraRight: [0, 0, 0]})).toThrow(
    'scene-test cameraRight length'
  );
  expect(() => new GPUObjectRelations({...props, cameraForward: [0, 0, 0]})).toThrow(
    'scene-test cameraForward length'
  );
  expect(() => new GPUObjectRelations({...props, cameraForward: [1, 0, 0]})).toThrow(
    'scene-test cameraRight and cameraForward must have absolute normalized dot product'
  );
  for (const maximumUpAngleDegrees of [-1, 16, NaN]) {
    expect(() => new GPUObjectRelations({...props, maximumUpAngleDegrees})).toThrow(
      'scene-test maximumUpAngleDegrees must be a finite number in [0, 15]'
    );
  }
  const values = getGPUObjectRelationsParameterValues({
    cameraRight: [0, 0, 2],
    cameraForward: [-3, 0, 0]
  });
  expect(values).toHaveLength(GPU_OBJECT_RELATIONS_PARAMETER_LENGTH);
  expect([...values.slice(3, 9)]).toEqual([0, 0, 1, -1, 0, 0]);
});

it('captures supplied shapes once and declares bounded kernels including both stable sorts', () => {
  const {graph, props, view} = makeNodeFixture(5);
  const originalBoxes = props.boxes;
  const originalDistance = props.output.distance;
  const originalComplete = props.output.status.complete;
  const contributor = new GPUObjectRelations(props);
  expect(contributor.spatialContext.units).toBe('meters');
  props.boxes = view('uint32', 3 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords);
  props.output.distance = view('float32', 9);
  props.output.status.complete = view('uint32', 2);
  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.objectCount).toBe(5);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes.map(node => node.id)).toEqual(
    expect.arrayContaining([
      'scene-test-rank-distance-bitonic-local-8',
      'scene-test-rank-class-bitonic-local-8'
    ])
  );
  const geometry = nodes.find(node => node.id === 'scene-test-pair-geometry');
  const initialize = nodes.find(node => node.id === 'scene-test-initialize');
  expect(
    geometry?.resources?.some(resource => 'buffer' in resource && resource.buffer === originalBoxes)
  ).toBe(true);
  expect(
    geometry?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === originalDistance
    )
  ).toBe(true);
  expect(
    initialize?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === originalComplete
    )
  ).toBe(true);
  const sources = [...getParsedKernelSources(nodes).values()];
  expect(
    sources.some(
      source =>
        source.includes('const OBJECT_COUNT: u32 = 5u;') &&
        source.includes('getSeparatedFootprintSquaredDistance')
    )
  ).toBe(true);
  expect(sources.some(source => source.includes('atomicOr(&occluded'))).toBe(true);
});

it('compares the one-metre lead between first faces strictly', () => {
  const records = packRelationFixtureBoxes(STRICT_VISIBILITY_BOXES);
  // Along +Z, the two first faces are at 10 - 2 and 8 - 1 metres.
  for (const [tolerance, visible] of [
    [1, 1],
    [0.999, 0]
  ]) {
    const result = computeObjectRelationsReference(
      records,
      getGPUObjectRelationsParameterValues({visibilityTolerance: tolerance})
    );
    expect(result.visibility[0]).toBe(visible);
  }
});

it('rejects yaw beyond the v1 axial range', () => {
  const result = computeObjectRelationsReference(
    packRelationFixtureBoxes([{center: [0, 0, 5], size: [2, 2, 2], yaw: 2}]),
    getGPUObjectRelationsParameterValues()
  );
  expect(result).toMatchObject({
    invalidCount: 1,
    complete: 0,
    visibility: Uint32Array.of(0)
  });
});

it('validates the live count as a one-word GPU scalar', () => {
  const {view, props} = makeNodeFixture();
  const wrongLength = {liveCount: view('uint32', 2)};
  expect(() => new GPUObjectRelations({...props, ...wrongLength})).toThrow(
    /^scene-test liveCount must have 1 rows/
  );
  const wrongFormat = view('float32', 1) as unknown as NonNullable<
    GPUObjectRelationsProps['liveCount']
  >;
  expect(() => new GPUObjectRelations({...props, liveCount: wrongFormat})).toThrow(
    /^scene-test liveCount must be packed.*uint32/
  );
  expect(() => new GPUObjectRelations({...props, liveCount: props.output.status.complete})).toThrow(
    /^scene-test outputs must not share buffers with inputs: output.status.complete conflicts with liveCount/
  );
});

it('packs a viewpoint in a rigid transform destination beyond the fitter coordinate limit', () => {
  const viewpoint = [2 ** 24 + 2, -(2 ** 24), 8] as const;
  expect([...getGPUObjectRelationsParameterValues({viewpoint}).slice(0, 3)]).toEqual(viewpoint);
  expect(() => getGPUObjectRelationsParameterValues({viewpoint: [2 ** 32 + 512, 0, 0]})).toThrow(
    'gpu-object-relations viewpoint[0] must be a finite number in [-4294967296, 4294967296]'
  );
});

it('ranks 24 seeded boxes by analytic AABB clearance', () => {
  const {boxes, clearance, order} = makeSeededAxisRelations();
  const expected = computeObjectRelationsReference(
    packRelationFixtureBoxes(boxes),
    getGPUObjectRelationsParameterValues()
  );
  // The reference uses polygon features; two float32 ulps cover the final cast.
  clearance.forEach((value, row) =>
    expect(Math.abs(expected.distance[row + 1] - value)).toBeLessThanOrEqual(
      2 * 2 ** -23 * Math.max(1, value)
    )
  );
  expect([...expected.nearestRows.slice(0, order.length)]).toEqual(order);
  expect(expected.complete).toBe(1);
});

it('keeps a singleton fused extent even when it exceeds the settings coordinate limit', () => {
  const result = computeObjectRelationsReference(
    packRelationFixtureBoxes([{center: [0, 0, 8], size: [2 ** 24 + 32, 32, 32], flags: 1}]),
    getGPUObjectRelationsParameterValues()
  );
  expect(result.invalidCount).toBe(0);
  expect(result.complete).toBe(0);
  expect([...result.visibility]).toEqual([1]);
});

it('lists the optional compact count in the named relations invocation contract', () => {
  const contract =
    OPERATION_FORM_CONTRACTS[
      '@luma-contributors/analysis/pointcloud-analysis:GPUObjectRelationsOperation'
    ];
  expect(contract.supportedInputs).toEqual(
    expect.arrayContaining([expect.stringContaining('liveCount')])
  );
});
