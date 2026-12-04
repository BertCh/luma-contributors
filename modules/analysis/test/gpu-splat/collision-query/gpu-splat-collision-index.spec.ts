// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUSplatCollisionQuery,
  GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE,
  getGPUSplatCollisionQueryParameterValues,
  type GPUSplatCollisionQueryOutput,
  type GPUSplatCollisionQueryProps
} from '../../../src/splat-analysis/collision-query/index';
import {SPLAT_COLLISION_INDEX_RESULT_WORDS} from '../../../src/splat-analysis/collision-query/splat-collision-index-kernels';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {
  getCollisionScoreIdCases,
  getIndexedCollisionFixture,
  MISSING_SCENE_ID,
  referenceIndexedCollision,
  SPHERE_CERTIFICATION_SEPARATION
} from './splat-collision-index-reference';
import {
  collisionPrecisionCases,
  ellipsoid,
  type Ellipsoid,
  type SplatEllipsoid
} from './splat-collision-reference';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;
const DESTINATION_GUARD = 379;
const TOLERANCE = GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE;
const POSITION_OFFSET = 8;
const MASK_OFFSET = 12;
const PARAMETER_OFFSET = 16;

function addCollisionWithWalkCounts(fixture: SpatialFixture, contributor: GPUSplatCollisionQuery) {
  const {graph} = fixture;
  recordWGSLKernelNodes(graph);
  const nodes = contributor.getCommandNodes(graph);
  const walkId = `${contributor.id}-index-walk`;
  const walk = getWGSLKernelNodeRecord(graph, walkId);
  const walkResults = walk?.bindings.find(binding => binding.name === 'walkResults')?.view;
  if (!walk || !walkResults) throw new Error(`Missing recorded collision walk ${walkId}`);

  // Count only the walk's narrow-phase calls. The separate seed may evaluate one more pair.
  // Use unused upper bits of its hit word to keep the original eight-binding layout.
  // A test-only pass extracts the count and restores the hit word before the ordinary unpack.
  const countShift = 16;
  const body = walk.body
    .replace('var hits = 0u;', 'var hits = 0u;\nvar evaluationCount = 0u;')
    .replace(
      'pairScore = getCollisionContactScore(',
      'evaluationCount++;\n      pairScore = getCollisionContactScore('
    )
    .replace(
      'walkResults[base + 1u] = hits;',
      `walkResults[base + 1u] = hits | (evaluationCount << ${countShift}u);`
    );
  const evaluations = fixture.view('uint32', new Uint32Array(walk.invocationCount));
  for (const node of nodes) {
    if (node.id !== walkId) {
      graph.add(node);
      continue;
    }
    graph.add(
      createWGSLKernelNode(graph, {
        id: walkId,
        operation: walk.operation,
        invocationCount: walk.invocationCount,
        workgroupSize: walk.workgroupSize[0],
        bindings: walk.bindings,
        constants: walk.constants,
        declarations: walk.declarations,
        body
      })
    );
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${walkId}-read-counts`,
        operation: walk.operation,
        invocationCount: walk.invocationCount,
        bindings: [
          getWGSLKernelBinding('walkResults', walkResults, 'read_write'),
          getWGSLKernelBinding('evaluations', evaluations.view, 'read_write')
        ],
        constants: {QUERY_COUNT: walk.constants['QUERY_COUNT']},
        declarations: 'override QUERY_COUNT: u32;',
        body: /* wgsl */ `
        let hitOffset = walkResultsOffset + QUERY_COUNT + index * ${SPLAT_COLLISION_INDEX_RESULT_WORDS}u + 1u;
        let hitWord = walkResults[hitOffset];
        evaluations[evaluationsOffset + index] = hitWord >> ${countShift}u;
        walkResults[hitOffset] = hitWord & 0xffffu;
      `
      })
    );
  }
  return () => readIntegers(evaluations.buffer);
}

function uploadShapes(fixture: SpatialFixture, shapes: readonly Ellipsoid[]) {
  const positions = fixture.view(
    'float32x3',
    new Float32Array(shapes.flatMap(shape => shape.position)),
    POSITION_OFFSET
  );
  const rotationWords = new Float32Array(Math.max(4, shapes.length * 4));
  rotationWords.set(shapes.flatMap(shape => shape.rotation));
  const rotationData = fixture.view('float32', rotationWords, 16);
  return {
    positions,
    radii: fixture.view('float32x3', new Float32Array(shapes.flatMap(shape => shape.radii)), 12)
      .view,
    rotations: fixture.graph.createDataView(rotationData.view.buffer, {
      format: 'float32x4',
      length: shapes.length,
      byteOffset: 16
    })
  };
}

function addBothRoutes(
  fixture: SpatialFixture,
  id: string,
  poseRows: readonly Ellipsoid[],
  sceneRows: readonly SplatEllipsoid[],
  sigmaLevel: number,
  maximumCollisionCount: number,
  options: {stableIds?: readonly number[]; countWalkEvaluations?: boolean} = {}
) {
  const poses = uploadShapes(fixture, poseRows);
  const splats = uploadShapes(fixture, sceneRows);
  const mask = fixture.view(
    'uint32',
    new Uint32Array(sceneRows.map(shape => shape.mask ?? 1)),
    MASK_OFFSET
  );
  const opacities = fixture.view(
    'float32',
    new Float32Array(sceneRows.map(shape => shape.opacity ?? 1)),
    4
  );
  const {stableIds} = options;
  const sourceIds = stableIds
    ? fixture.graph.createDataView(
        fixture.view('uint32', new Uint32Array([0, 0, ...stableIds])).view.buffer,
        {format: 'uint32', length: stableIds.length, byteOffset: 8}
      )
    : undefined;
  if (sourceIds?.length === 0) expect(sourceIds.byteOffset).toBe(sourceIds.buffer.byteLength);
  const parameters = fixture.view(
    'float32',
    getGPUSplatCollisionQueryParameterValues({sigmaLevel, maximumCollisionCount}),
    PARAMETER_OFFSET
  );
  const queryCount = poseRows.length;
  const routes = (['exhaustive', 'indexed'] as const).map(search => {
    const outputRows = (format: 'uint32' | 'float32', offset: number) =>
      fixture.view(format, new Uint32Array(queryCount + 1).fill(DESTINATION_GUARD), offset);
    // Float and integer destinations use the same raw guard word.
    const collides = outputRows('uint32', 4);
    const counts = outputRows('uint32', 8);
    const validity = outputRows('uint32', 12);
    const nearestSourceIds = outputRows('uint32', 16);
    const nearestMargin = outputRows('float32', 20);
    const status = fixture.view('uint32', new Uint32Array(3).fill(DESTINATION_GUARD));
    const statusWord = (byteOffset: number) =>
      fixture.graph.createDataView(status.view.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset
      });
    const destination = <Format extends 'uint32' | 'float32'>(
      entry: typeof collides,
      format: Format
    ) =>
      fixture.graph.createDataView(entry.view.buffer, {
        format,
        length: queryCount,
        byteOffset: entry.view.byteOffset
      });
    const output: GPUSplatCollisionQueryOutput = {
      collides: destination(collides, 'uint32'),
      collisionCount: destination(counts, 'uint32'),
      validity: destination(validity, 'uint32'),
      nearestSourceIds: destination(nearestSourceIds, 'uint32'),
      nearestMargin: destination(nearestMargin, 'float32'),
      status: {invalidCount: statusWord(0), unresolvedCount: statusWord(4), overflow: statusWord(8)}
    };
    const props: GPUSplatCollisionQueryProps = {
      id: `${id}-${search}`,
      search,
      scene: {
        positions: splats.positions.view,
        scales: splats.radii,
        rotations: splats.rotations,
        opacities: opacities.view,
        mask: mask.view
      },
      queries: {positions: poses.positions.view, radii: poses.radii, rotations: poses.rotations},
      parameters: parameters.view,
      sourceIds,
      output
    };
    const contributor = new GPUSplatCollisionQuery(props);
    const readWalkEvaluations =
      search === 'indexed' && options.countWalkEvaluations
        ? addCollisionWithWalkCounts(fixture, contributor)
        : undefined;
    if (!readWalkEvaluations) fixture.graph.add(contributor);
    async function read() {
      const [flags, collisionCounts, validities, ids, marginWords, diagnostics] = await Promise.all(
        [
          readIntegers(collides.buffer, 4),
          readIntegers(counts.buffer, 8),
          readIntegers(validity.buffer, 12),
          readIntegers(nearestSourceIds.buffer, 16),
          readIntegers(nearestMargin.buffer, 20),
          readIntegers(status.buffer)
        ]
      );
      for (const column of [flags, collisionCounts, validities, ids, marginWords]) {
        expect(column).toHaveLength(queryCount + 1);
        expect(column.pop()).toBe(DESTINATION_GUARD);
      }
      return {flags, collisionCounts, validities, ids, marginWords, diagnostics};
    }
    return {read, readWalkEvaluations};
  });
  return {
    routes,
    readWalkEvaluations: routes[1].readWalkEvaluations,
    updateScenePosition: (row: number, position: Ellipsoid['position']) =>
      splats.positions.buffer.write(new Float32Array(position), POSITION_OFFSET + row * 12),
    updateSceneMask: (row: number, value: number) =>
      mask.buffer.write(new Uint32Array([value]), MASK_OFFSET + row * 4),
    updateParameters: (sigma: number, cap: number) =>
      parameters.buffer.write(new Float32Array([sigma, cap]), PARAMETER_OFFSET)
  };
}

async function compareBoth(
  batch: ReturnType<typeof addBothRoutes>,
  expected: ReturnType<typeof referenceIndexedCollision>
) {
  const [exhaustive, indexed] = await Promise.all(batch.routes.map(route => route.read()));
  expect(indexed).toEqual(exhaustive);
  expect(indexed.flags).toEqual(expected.rows.map(row => row.collides));
  expect(indexed.collisionCounts).toEqual(expected.rows.map(row => row.collisionCount));
  expect(indexed.validities).toEqual(expected.rows.map(row => row.validity));
  expect(indexed.ids).toEqual(expected.nearestSourceIds);
  expect(indexed.diagnostics).toEqual([
    expected.invalidCount,
    expected.unresolvedCount,
    expected.overflow
  ]);
  const margins = new Float32Array(new Uint32Array(indexed.marginWords).buffer);
  expected.rows.forEach((row, index) => {
    if (Number.isNaN(row.nearestMargin)) {
      expect(margins[index]).toBeNaN();
    } else if (row.nearestMargin === Infinity) {
      expect(margins[index]).toBe(Infinity);
    } else {
      expect(Number.isFinite(margins[index])).toBe(true);
      expect(Math.abs(margins[index] - row.nearestMargin)).toBeLessThanOrEqual(
        3e-5 * Math.max(1, Math.abs(row.nearestMargin))
      );
    }
  });
  return indexed;
}

it('matches exhaustive flags, counts, margin words and stable IDs across refits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {queries, splats, sourceIds} = getIndexedCollisionFixture();
    const batch = addBothRoutes(fixture, 'replayed', queries, splats, 1, 1, {stableIds: sourceIds});
    const replays = [
      {sigma: 1, cap: 1, mask: 1, east: 40},
      {sigma: 0.5, cap: 2, mask: 0, east: 41.5},
      {sigma: NaN, cap: 2, mask: 1, east: 40},
      {sigma: 1, cap: 1, mask: 1, east: 40}
    ];
    for (const replay of replays) {
      batch.updateParameters(replay.sigma, replay.cap);
      batch.updateSceneMask(0, replay.mask);
      batch.updateScenePosition(34, [replay.east, 0, 0]);
      const current = [...splats];
      current[0] = {...splats[0], mask: replay.mask};
      current[34] = {...splats[34], position: [replay.east, 0, 0]};
      await fixture.run();
      const expected = referenceIndexedCollision(
        queries,
        current,
        replay.sigma,
        replay.cap,
        TOLERANCE,
        sourceIds
      );
      const result = await compareBoth(batch, expected);
      if (replay.sigma === 1) {
        expect(result.flags).toEqual([1, 1, 0, 1, 0, 1, 0, 0]);
        expect(result.ids).toEqual([900, 934, 934, 933, 933, 969, 964, MISSING_SCENE_ID]);
      } else if (replay.sigma === 0.5) {
        expect(result.ids[0]).toBe(5);
        expect(result.flags[2]).toBe(1);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('prunes a separated cluster and refits a move from that cluster onto the pose', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const pose = ellipsoid([0, 0, 0], [1, 1, 1]);
    // 129 rows reserve 256 leaves, forcing the level refit and eight walk tasks.
    const splats = Array.from({length: 129}, (_, row) => ellipsoid([100 + row, 0, 0], [1, 1, 1]));
    splats[0] = ellipsoid([1, 0, 0], [1, 1, 1]);
    const batch = addBothRoutes(fixture, 'pruning-refit', [pose], splats, 1, 2, {
      countWalkEvaluations: true
    });
    await fixture.run();
    const first = await compareBoth(
      batch,
      referenceIndexedCollision([pose], splats, 1, 2, TOLERANCE)
    );
    expect(first.ids).toEqual([0]);
    expect(first.collisionCounts).toEqual([1]);
    expect(await batch.readWalkEvaluations?.()).toEqual([1, 0, 0, 0, 0, 0, 0, 0]);

    batch.updateScenePosition(32, pose.position);
    const movedSplats = [...splats];
    movedSplats[32] = pose;
    await fixture.run();
    const moved = await compareBoth(
      batch,
      referenceIndexedCollision([pose], movedSplats, 1, 2, TOLERANCE)
    );
    // The old bound excludes this subtree. The new winning ID is a scene row because
    // this batch omits sourceIds.
    expect(moved.ids).toEqual([32]);
    expect(moved.collisionCounts).toEqual([2]);
    expect(await batch.readWalkEvaluations?.()).toEqual([1, 1, 0, 0, 0, 0, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves ID ordering at tiny scores and leaves the threshold boundary unresolved', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const idCases = getCollisionScoreIdCases().map(testCase => ({
      ...testCase,
      batch: addBothRoutes(fixture, testCase.id, [testCase.pose], testCase.splats, 1, 2, {
        stableIds: testCase.sourceIds
      })
    }));
    const pose = ellipsoid([0, 0, 0], [1, 1, 1]);
    const splat = ellipsoid([SPHERE_CERTIFICATION_SEPARATION, 0, 0], [1, 1, 1]);
    const boundary = addBothRoutes(fixture, 'sphere-certificate', [pose], [splat], 1, 1, {
      stableIds: [67]
    });
    await fixture.run();
    for (const {pose: query, splats, sourceIds, batch, expectedId} of idCases) {
      const expected = referenceIndexedCollision([query], splats, 1, 2, TOLERANCE, sourceIds);
      const result = await compareBoth(batch, expected);
      expect(result.ids).toEqual([expectedId]);
      expect(result.marginWords).toEqual([0xbf800000]);
      expect(result.collisionCounts).toEqual([2]);
    }
    const expected = referenceIndexedCollision([pose], [splat], 1, 1, TOLERANCE, [67]);
    const result = await compareBoth(boundary, expected);
    expect(result.flags).toEqual([0]);
    expect(result.validities).toEqual([0]);
    expect(result.ids).toEqual([MISSING_SCENE_ID]);
    expect(result.diagnostics).toEqual([0, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('tests distant uncertified pairs and preserves empty, masked and extreme-range results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const pose = ellipsoid([0, 0, 0], [1, 1, 1]);
    const farThin = ellipsoid([1000, 0, 0], [1, 1e-6, 1]);
    const cases = [
      {id: 'empty-end-source-ids', queries: [pose], splats: [], sigmaLevel: 1},
      {id: 'masked', queries: [pose], splats: [{...farThin, mask: 0}], sigmaLevel: 1},
      {
        id: 'distant-unresolved',
        queries: [pose],
        splats: [
          pose,
          ...Array.from({length: 32}, (_, row) => ellipsoid([100 + row, 0, 0], [1, 1, 1])),
          farThin
        ],
        sigmaLevel: 1
      },
      ...collisionPrecisionCases()
    ].map(testCase => ({
      ...testCase,
      batch: addBothRoutes(
        fixture,
        testCase.id,
        testCase.queries,
        testCase.splats,
        testCase.sigmaLevel,
        2,
        testCase.id === 'empty-end-source-ids' ? {stableIds: []} : undefined
      )
    }));
    await fixture.run();
    for (const testCase of cases) {
      const expected = referenceIndexedCollision(
        testCase.queries,
        testCase.splats,
        testCase.sigmaLevel,
        2,
        TOLERANCE
      );
      const result = await compareBoth(testCase.batch, expected);
      if (testCase.id === 'empty-end-source-ids') {
        expect(result.flags).toEqual([0]);
        expect(result.collisionCounts).toEqual([0]);
        expect(result.validities).toEqual([1]);
        expect(result.ids).toEqual([MISSING_SCENE_ID]);
        expect(result.diagnostics).toEqual([0, 0, 0]);
      }
      if (testCase.id === 'distant-unresolved') {
        expect(result.flags).toEqual([1]);
        expect(result.validities).toEqual([0]);
        expect(result.ids).toEqual([MISSING_SCENE_ID]);
        expect(result.diagnostics).toEqual([0, 1, 0]);
      }
    }
  } finally {
    fixture.destroy();
  }
});
