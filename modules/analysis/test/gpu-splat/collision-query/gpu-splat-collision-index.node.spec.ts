// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatCollisionQuery,
  GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE,
  type GPUSplatCollisionQueryProps
} from '../../../src/splat-analysis/collision-query/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  getCollisionScoreIdCases,
  getIndexedCollisionFixture,
  MISSING_SCENE_ID,
  referenceIndexedCollision,
  SPHERE_CERTIFICATION_SEPARATION
} from './splat-collision-index-reference';
import {ellipsoid, getPairMargin, getPairScore} from './splat-collision-reference';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `collision-index-view-${viewCount++}`, format, length);
  }
  function props(sceneCount: number, queryCount: number): GPUSplatCollisionQueryProps {
    return {
      id: 'collision-index',
      search: 'indexed',
      scene: {
        positions: view('float32x3', sceneCount),
        scales: view('float32x3', sceneCount),
        rotations: view('float32x4', sceneCount),
        opacities: view('float32', sceneCount)
      },
      queries: {
        positions: view('float32x3', queryCount),
        radii: view('float32x3', queryCount),
        rotations: view('float32x4', queryCount)
      },
      sourceIds: view('uint32', sceneCount),
      output: {
        collides: view('uint32', queryCount),
        collisionCount: view('uint32', queryCount),
        nearestMargin: view('float32', queryCount),
        nearestSourceIds: view('uint32', queryCount),
        validity: view('uint32', queryCount),
        status: {
          invalidCount: view('uint32', 1),
          unresolvedCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      }
    };
  }
  return {graph, view, props, destroy: () => device.destroy()};
}

it('validates source ID formats, lengths, and aliasing at construction', () => {
  const fixture = makeFixture();
  try {
    const {graph, view, props} = fixture;
    const base = props(5, 1);
    expect(() => new GPUSplatCollisionQuery({...base, sourceIds: view('uint32', 4)})).toThrow(
      /^collision-index sourceIds must have 5 rows/
    );
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          sourceIds: view('float32', 5) as unknown as typeof base.sourceIds
        })
    ).toThrow(/^collision-index sourceIds must be packed.*uint32/);
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {...base.output, nearestSourceIds: view('uint32', 2)}
        })
    ).toThrow(/^collision-index output\.nearestSourceIds must have 1 rows/);
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {
            ...base.output,
            nearestSourceIds: view('float32', 1) as unknown as typeof base.output.nearestSourceIds
          }
        })
    ).toThrow(/^collision-index output\.nearestSourceIds must be packed.*uint32/);

    const shared = view('uint32', 5);
    const sourceIdOutput = graph.createDataView(shared.buffer, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          sourceIds: shared,
          output: {...base.output, nearestSourceIds: sourceIdOutput}
        })
    ).toThrow(
      /^collision-index outputs must not share buffers with inputs: output\.nearestSourceIds conflicts with sourceIds/
    );
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {...base.output, validity: sourceIdOutput, nearestSourceIds: sourceIdOutput}
        })
    ).toThrow(/^collision-index .*byte ranges must not overlap/);
    const disjointIdOutput = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {...base.output, validity: sourceIdOutput, nearestSourceIds: disjointIdOutput}
        })
    ).toThrow(
      /^collision-index output\.nearestSourceIds must not share a buffer with read-only output\.validity/
    );
  } finally {
    fixture.destroy();
  }
});

it('allows more raw pairs on indexed search and enforces the padded subtree task cap', () => {
  const fixture = makeFixture();
  try {
    // 33 source rows reserve two subtrees even though the second subtree has one live row.
    const allowed = fixture.props(33, 32_000);
    expect(() => new GPUSplatCollisionQuery(allowed)).not.toThrow();
    expect(() => new GPUSplatCollisionQuery({...allowed, search: 'exhaustive'})).toThrow(
      /^collision-index queries\.positions\.length \* scene\.positions\.length must be an integer in \[0, 1048576\]/
    );
    const limit = fixture.props(129, 131_072);
    expect(() => new GPUSplatCollisionQuery(limit)).not.toThrow();
    expect(() => new GPUSplatCollisionQuery(fixture.props(129, 131_073))).toThrow(
      /^collision-index queries\.positions\.length \* scene subtree count must be an integer in \[0, 1048576\]/
    );
  } finally {
    fixture.destroy();
  }
});

it('preflights indexed storage bindings before reserving scratch for a same-ID fallback', () => {
  const fixture = makeFixture();
  try {
    const {graph, props} = fixture;
    const indexed = props(1, 1);
    Object.defineProperty(graph.device, 'limits', {
      value: {...graph.device.limits, maxStorageBuffersPerShaderStage: 7}
    });
    expect(() => graph.add(new GPUSplatCollisionQuery(indexed))).toThrow(
      /^collision-index indexed search storage bindings must be at most 7/
    );
    expect(() =>
      graph.add(new GPUSplatCollisionQuery({...indexed, search: 'exhaustive'}))
    ).not.toThrow();
  } finally {
    fixture.destroy();
  }
});

it('checks ownership without preflighting unbound end-of-buffer scene IDs', () => {
  const fixture = makeFixture();
  const other = makeFixture();
  try {
    const base = fixture.props(0, 1);
    const buffer = fixture.view('uint32', 2).buffer;
    const sourceIds = fixture.graph.createDataView(buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: buffer.byteLength
    });
    const foreignIds = other.view('uint32', 0);
    for (const search of ['exhaustive', 'indexed'] as const) {
      const id = `collision-index-${search}`;
      expect(() =>
        new GPUSplatCollisionQuery({...base, id, search, sourceIds: foreignIds}).getCommandNodes(
          fixture.graph
        )
      ).toThrow(new RegExp(`^${id} views must belong to the target graph`));
      const nodes = new GPUSplatCollisionQuery({...base, id, search, sourceIds}).getCommandNodes(
        fixture.graph
      );
      const publication = nodes.find(node => node.id === `${id}-publish-source-ids`);
      expect(publication?.resources).toEqual([
        expect.objectContaining({buffer: base.output.nearestSourceIds, usage: 'storage-read-write'})
      ]);
    }
  } finally {
    fixture.destroy();
    other.destroy();
  }
});

it('declares two public refits, bounded walks and source selection with snapshotted views', () => {
  const fixture = makeFixture();
  try {
    const base = fixture.props(129, 3);
    const originalIds = base.sourceIds;
    const originalDestination = base.output.nearestSourceIds;
    const contributor = new GPUSplatCollisionQuery(base);
    base.search = 'exhaustive';
    base.sourceIds = fixture.view('uint32', 1);
    base.output.nearestSourceIds = undefined;
    const nodes = contributor.getCommandNodes(fixture.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.startsWith('collision-index-centre-bvh-'))).toBe(true);
    expect(nodes.some(node => node.id.startsWith('collision-index-radius-bvh-'))).toBe(true);
    const kernels = getParsedKernelSources(nodes);
    const walk = kernels.get('collision-index-index-walk');
    expect(walk).toContain('MAXIMUM_SUBTREE_VISITS: u32 = 63u');
    expect(walk).toContain('getCollisionContactScore(query, readSplatShape(sceneBase)');
    expect(walk).toContain('bitcast<u32>(scoreFloor) > best');
    expect(kernels.constantsById.get('collision-index-index-walk')).toMatchObject({
      SUBTREE_COUNT: 8,
      INTERNAL_NODE_COUNT: 255,
      SCENE_COUNT: 129,
      QUERY_COUNT: 3
    });
    expect(kernels.has('collision-index-test-pairs')).toBe(false);
    expect(nodes.find(node => node.id === 'collision-index-publish-source-ids')?.resources).toEqual(
      expect.arrayContaining([
        expect.objectContaining({buffer: originalIds, usage: 'storage-read'}),
        expect.objectContaining({buffer: originalDestination, usage: 'storage-read-write'})
      ])
    );
  } finally {
    fixture.destroy();
  }
});

it('distinguishes grazing from separation, rotated contact from a bounds overlap, and row ties from ID order', () => {
  const {queries, splats, sourceIds} = getIndexedCollisionFixture();
  const result = referenceIndexedCollision(
    queries,
    splats,
    1,
    1,
    GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE,
    sourceIds
  );
  expect(result.rows.map(row => row.collides)).toEqual([1, 1, 0, 1, 0, 1, 0, 0]);
  expect(result.rows.map(row => row.collisionCount)).toEqual([1, 1, 0, 1, 0, 1, 0, 0]);
  expect(result.rows[0].nearestMargin).toBeCloseTo(-0.75, 10);
  expect(result.rows[1].nearestMargin).toBeGreaterThan(0);
  expect(result.rows[1].nearestMargin).toBeLessThan(GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE);
  expect(result.rows[4].nearestMargin).toBeCloseTo(0.44, 6);
  // The centre at 170 is farther than the centre at 40, but its radius gives a smaller score.
  expect(result.rows[6].nearestMargin).toBeCloseTo((70 / 4.5) ** 2 - 1, 9);
  expect(result.nearestSourceIds).toEqual([900, 934, 934, 933, 933, 969, 964, MISSING_SCENE_ID]);
  expect(result).toMatchObject({invalidCount: 2, unresolvedCount: 0, overflow: 1});
});

it('keeps a distant unresolved pair observable even when a nearer pair collides', () => {
  const pose = ellipsoid([0, 0, 0], [1, 1, 1]);
  const far = ellipsoid([1000, 0, 0], [1, 1e-6, 1]);
  const result = referenceIndexedCollision(
    [pose],
    [pose, far],
    1,
    2,
    GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE
  );
  expect(result.rows).toEqual([{collides: 1, collisionCount: 1, nearestMargin: NaN, validity: 0}]);
  expect(result.unresolvedCount).toBe(1);
  expect(result.nearestSourceIds).toEqual([MISSING_SCENE_ID]);
});

it('ranks scores before subtracting one and ties subnormal scores with zero', () => {
  for (const {id, pose, splats, sourceIds, score, expectedId} of getCollisionScoreIdCases()) {
    expect(getPairScore(pose, splats[0]) / score, id).toBeCloseTo(1, 12);
    expect(getPairScore(pose, splats[1]), id).toBe(0);
    expect(
      splats.map(splat => getPairMargin(pose, splat)),
      id
    ).toEqual([-1, -1]);
    const result = referenceIndexedCollision(
      [pose],
      splats,
      1,
      2,
      GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE,
      sourceIds
    );
    expect(result.nearestSourceIds, id).toEqual([expectedId]);
  }
});

it('separates the exact geometric miss from the uncertified sphere decision', () => {
  const tolerance = GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE;
  const separation = SPHERE_CERTIFICATION_SEPARATION;
  const pose = ellipsoid([0, 0, 0], [1, 1, 1]);
  const splat = ellipsoid([separation, 0, 0], [1, 1, 1]);
  const distance = separation / 2;
  const thresholdGap = distance - Math.sqrt(1 + tolerance);
  const centreAndRoundingGuard = 2 ** -22 * separation + 2 ** -20 * distance;
  const sphereRelativeGuard = (1 - Math.sqrt(1 - 2 ** -18)) * distance;
  expect(getPairScore(pose, splat)).toBeCloseTo(distance ** 2, 12);
  expect(getPairMargin(pose, splat)).toBeGreaterThan(tolerance);
  expect(thresholdGap).toBeGreaterThan(centreAndRoundingGuard);
  expect(thresholdGap).toBeLessThan(centreAndRoundingGuard + sphereRelativeGuard);
  const result = referenceIndexedCollision([pose], [splat], 1, 1, tolerance, [67]);
  expect(result.rows).toEqual([{collides: 0, collisionCount: 0, nearestMargin: NaN, validity: 0}]);
  expect(result.unresolvedCount).toBe(1);
  expect(result.nearestSourceIds).toEqual([MISSING_SCENE_ID]);
});
