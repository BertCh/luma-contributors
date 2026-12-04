// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUPointCloudClothGround,
  getGPUPointCloudClothGroundParameterValues
} from '../../../src/pointcloud-analysis/cloth-ground/index';
import {GPUPointCloudFeatures} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-features';
import {GPUPointCloudHeight} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-height';
import {getGPUPointCloudGridParameterValues} from '../../../src/pointcloud-analysis/operations/pointcloud-grid-parameters';
import {GPUPointCloudPlaneSegmentation} from '../../../src/pointcloud-analysis/plane-segmentation/index';
import {
  addPointCloudRuleClassificationRecipe,
  getGPUPointCloudRuleClassificationParameterValues,
  GPUPointCloudRuleClassification
} from '../../../src/pointcloud-analysis/rule-classification/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  CLIPPED_PLANE_ROWS,
  countFixtureAgreement,
  evaluateRuleFixture,
  HAND_COUNTED_CONFUSION_MATRIX,
  PDAL_RULE_LABELS,
  RULE_FIXTURE,
  RULE_PLANE_ROWS,
  RULE_SETTINGS
} from './rule-classification-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const MISSING = 0xffffffff;
const OFFSET = 4;

function makeClassificationOutputs(fixture: Fixture, pointCount: number) {
  const unsigned = (length: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(777), OFFSET);
  const classifications = unsigned(pointCount);
  const validity = unsigned(pointCount);
  const complete = unsigned(1);
  const invalidCount = unsigned(1);
  const inputIncomplete = unsigned(1);
  return {
    output: {
      classifications: classifications.view,
      validity: validity.view,
      status: {
        complete: complete.view,
        invalidCount: invalidCount.view,
        inputIncomplete: inputIncomplete.view
      }
    },
    async check(
      expected: readonly number[],
      status: {complete: number; invalidCount: number; inputIncomplete: number}
    ) {
      if (pointCount > 0) {
        expect(await readIntegers(classifications.buffer, OFFSET)).toEqual(expected);
        expect(await readIntegers(validity.buffer, OFFSET)).toEqual(
          expected.map(label => Number(label !== MISSING))
        );
      }
      expect(await readIntegers(complete.buffer, OFFSET)).toEqual([status.complete]);
      expect(await readIntegers(invalidCount.buffer, OFFSET)).toEqual([status.invalidCount]);
      expect(await readIntegers(inputIncomplete.buffer, OFFSET)).toEqual([status.inputIncomplete]);
    }
  };
}

function makeAgreementOutputs(fixture: Fixture) {
  const floating = (length: number) =>
    fixture.view('float32', new Float32Array(length).fill(NaN), OFFSET);
  const unsigned = (length: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(777), OFFSET);
  const confusionMatrix = floating(16);
  const overallAccuracy = floating(1);
  const validCount = unsigned(1);
  const invalidCount = unsigned(1);
  return {
    confusionMatrix,
    overallAccuracy,
    validCount,
    invalidCount,
    output: {
      confusionMatrix: confusionMatrix.view,
      support: floating(4).view,
      precision: floating(4).view,
      recall: floating(4).view,
      f1: floating(4).view,
      intersectionOverUnion: floating(4).view,
      validity: unsigned(4).view,
      overallAccuracy: overallAccuracy.view,
      kappa: floating(1).view,
      status: {
        validCount: validCount.view,
        invalidCount: invalidCount.view,
        complete: unsigned(1).view,
        code: unsigned(1).view
      }
    }
  };
}

it('matches explicit PDAL labels and asymmetric agreement, then refreshes live memberships and statuses', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const unsigned = (values: readonly number[]) =>
      fixture.view('uint32', Uint32Array.from(values), OFFSET);
    const originalLabels = RULE_FIXTURE.map(row => row[0]);
    const reference = unsigned(originalLabels);
    const result = makeClassificationOutputs(fixture, RULE_FIXTURE.length);
    const agreement = makeAgreementOutputs(fixture);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudRuleClassificationParameterValues(RULE_SETTINGS),
      OFFSET
    );
    const shapes = fixture.view(
      'float32x3',
      Float32Array.from(RULE_FIXTURE.flatMap(row => [0.9, row[4], 0.1])),
      12
    );
    const heights = fixture.view(
      'float32',
      Float32Array.from(RULE_FIXTURE.map(row => row[6])),
      OFFSET
    );
    const sourceRows = unsigned(RULE_PLANE_ROWS);
    const count = unsigned([RULE_PLANE_ROWS.length]);
    const requiredCount = unsigned([RULE_PLANE_ROWS.length]);
    const overflow = unsigned([0]);
    const planeCode = unsigned([0]);
    const planeValidity = unsigned([1]);
    const recipe = addPointCloudRuleClassificationRecipe(fixture.graph, {
      id: 'fixture-rules',
      classification: {
        returnNumber: unsigned(RULE_FIXTURE.map(row => row[8])).view,
        mask: unsigned(RULE_FIXTURE.map(row => row[1])).view,
        features: {
          shapes: shapes.view,
          status: unsigned(RULE_FIXTURE.map(row => row[5])).view
        },
        height: {
          heights: heights.view,
          status: unsigned(RULE_FIXTURE.map(row => row[7])).view
        },
        ground: {
          kind: 'ground',
          groundMask: unsigned(RULE_FIXTURE.map(row => row[2])).view,
          status: unsigned(RULE_FIXTURE.map(row => row[3])).view
        },
        plane: {
          sourceRows: sourceRows.view,
          validity: planeValidity.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            code: planeCode.view,
            iterationCount: unsigned([1]).view,
            converged: unsigned([0]).view,
            iterationLimitReached: unsigned([1]).view,
            approximation: unsigned([1]).view
          }
        },
        parameters: parameters.view,
        output: result.output
      },
      referenceLabels: {values: reference.view},
      agreement: agreement.output
    });
    expect(recipe.status.stages.map(stage => stage.stage)).toEqual([
      'plane',
      'classification',
      'agreement'
    ]);
    await fixture.run();
    await result.check(PDAL_RULE_LABELS, {complete: 0, invalidCount: 5, inputIncomplete: 0});
    expect(await readFloats(agreement.confusionMatrix.buffer, OFFSET)).toEqual(
      HAND_COUNTED_CONFUSION_MATRIX
    );
    expect((await readFloats(agreement.overallAccuracy.buffer, OFFSET))[0]).toBeCloseTo(7 / 13, 6);
    expect(await readIntegers(agreement.validCount.buffer, OFFSET)).toEqual([13]);
    expect(await readIntegers(agreement.invalidCount.buffer, OFFSET)).toEqual([0]);

    // Only the support threshold changes. The four building labels become three unknowns
    // and one vegetation label on the row that satisfies both point rules.
    parameters.buffer.write(
      getGPUPointCloudRuleClassificationParameterValues({
        ...RULE_SETTINGS,
        minimumPlaneSupport: 8
      }),
      OFFSET
    );
    await fixture.run();
    await result.check(
      [2, 1, 1, 5, 5, 1, 1, 1, 5, 1, MISSING, MISSING, MISSING, MISSING, MISSING, MISSING, 1, 1, 1],
      {complete: 0, invalidCount: 5, inputIncomplete: 0}
    );

    // Keep row 1 in the same plane at height 2 and return 1. Lower only its planarity.
    parameters.buffer.write(
      getGPUPointCloudRuleClassificationParameterValues(RULE_SETTINGS),
      OFFSET
    );
    const rowOnePlanarityOffset = 12 + (3 * 1 + 1) * Float32Array.BYTES_PER_ELEMENT;
    shapes.buffer.write(Float32Array.of(0.25), rowOnePlanarityOffset);
    await fixture.run();
    await result.check(
      [2, 1, 6, 5, 5, 1, 1, 1, 6, 6, MISSING, MISSING, MISSING, MISSING, MISSING, MISSING, 1, 1, 1],
      {complete: 0, invalidCount: 5, inputIncomplete: 0}
    );
    shapes.buffer.write(Float32Array.of(0.5), rowOnePlanarityOffset);

    // The three vegetation source classes [3, 4, 5] now all predict 5.
    const vegetationSettings = {...RULE_SETTINGS, minimumVegetationReturnNumber: 1};
    parameters.buffer.write(
      getGPUPointCloudRuleClassificationParameterValues(vegetationSettings),
      OFFSET
    );
    await fixture.run();
    const vegetationPredictions = [...PDAL_RULE_LABELS];
    vegetationPredictions[17] = 5;
    await result.check(vegetationPredictions, {complete: 0, invalidCount: 5, inputIncomplete: 0});
    expect((await readFloats(agreement.confusionMatrix.buffer, OFFSET))[10]).toBe(3);
    expect(await readIntegers(agreement.validCount.buffer, OFFSET)).toEqual([13]);
    expect(await readIntegers(agreement.invalidCount.buffer, OFFSET)).toEqual([0]);

    const shortenedSettings = {...RULE_SETTINGS, minimumPlaneSupport: 3};
    parameters.buffer.write(
      getGPUPointCloudRuleClassificationParameterValues(shortenedSettings),
      OFFSET
    );
    count.buffer.write(Uint32Array.of(3), OFFSET);
    requiredCount.buffer.write(Uint32Array.of(3), OFFSET);
    // Poison the unused tail with an in-range candidate, an out-of-range ID and stale memberships.
    sourceRows.buffer.write(Uint32Array.of(5, MISSING), OFFSET + 3 * Uint32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    const shortened = evaluateRuleFixture({
      settings: shortenedSettings,
      planeRows: RULE_PLANE_ROWS.slice(0, 3)
    });
    await result.check(shortened, {complete: 0, invalidCount: 5, inputIncomplete: 0});
    expect(await readFloats(agreement.confusionMatrix.buffer, OFFSET)).toEqual(
      countFixtureAgreement(shortened)
    );

    // Seven live rows of an eight-inlier plane. Rows 3 and 4 remain vegetation. Row 5 is
    // outside the retained prefix and precedes its endpoint, so only row 9 may be a lost building.
    parameters.buffer.write(
      getGPUPointCloudRuleClassificationParameterValues({
        ...RULE_SETTINGS,
        minimumPlaneSupport: 8
      }),
      OFFSET
    );
    sourceRows.buffer.write(Uint32Array.from(CLIPPED_PLANE_ROWS), OFFSET);
    count.buffer.write(Uint32Array.of(7), OFFSET);
    requiredCount.buffer.write(Uint32Array.of(8), OFFSET);
    overflow.buffer.write(Uint32Array.of(1), OFFSET);
    await fixture.run();
    await result.check(
      PDAL_RULE_LABELS.map((label, index) => (index === 9 ? MISSING : label)),
      {complete: 0, invalidCount: 6, inputIncomplete: 1}
    );
    expect((await readFloats(agreement.confusionMatrix.buffer, OFFSET))[10]).toBe(2);
    expect(await readIntegers(agreement.validCount.buffer, OFFSET)).toEqual([12]);

    // With ten omitted members and ten source rows after the prefix, row 9 is known to belong.
    requiredCount.buffer.write(Uint32Array.of(17), OFFSET);
    await fixture.run();
    await result.check(PDAL_RULE_LABELS, {complete: 0, invalidCount: 5, inputIncomplete: 1});

    // Isolate bad ordering, bad bounds and each malformed scalar word in turn.
    parameters.buffer.write(
      getGPUPointCloudRuleClassificationParameterValues(shortenedSettings),
      OFFSET
    );
    overflow.buffer.write(Uint32Array.of(0), OFFSET);
    count.buffer.write(Uint32Array.of(3), OFFSET);
    requiredCount.buffer.write(Uint32Array.of(3), OFFSET);
    const malformed = evaluateRuleFixture({
      settings: shortenedSettings,
      planeEvidence: 'malformed'
    });
    for (const badRows of [
      [1, 1, 3],
      [1, 2, MISSING]
    ]) {
      sourceRows.buffer.write(Uint32Array.from(badRows), OFFSET);
      await fixture.run();
      await result.check(malformed, {complete: 0, invalidCount: 10, inputIncomplete: 1});
    }
    sourceRows.buffer.write(Uint32Array.of(1, 2, 4, 5), OFFSET);
    for (const [buffer, bad, original] of [
      [count.buffer, 4, 3],
      [requiredCount.buffer, 4, 3],
      [overflow.buffer, 1, 0],
      [planeCode.buffer, 3, 0],
      [planeValidity.buffer, 0, 1]
    ] as const) {
      buffer.write(Uint32Array.of(bad), OFFSET);
      await fixture.run();
      await result.check(malformed, {complete: 0, invalidCount: 10, inputIncomplete: 1});
      buffer.write(Uint32Array.of(original), OFFSET);
    }

    // Row 7 has vegetation planarity and return number. Its zero height would pass a flushed
    // threshold, so upload the smallest positive float32 subnormal as a raw parameter word.
    heights.buffer.write(Float32Array.of(0), OFFSET + 7 * Float32Array.BYTES_PER_ELEMENT);
    parameters.buffer.write(Uint32Array.of(1), OFFSET + 5 * Uint32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    await result.check([2, ...Array(18).fill(MISSING)], {
      complete: 0,
      invalidCount: 17,
      inputIncomplete: 0
    });

    parameters.buffer.write(
      getGPUPointCloudRuleClassificationParameterValues(shortenedSettings),
      OFFSET
    );
    heights.buffer.write(Uint32Array.of(1), OFFSET + 7 * Float32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    await result.check(
      shortened.map((label, index) => (index === 7 ? MISSING : label)),
      {complete: 0, invalidCount: 6, inputIncomplete: 0}
    );

    heights.buffer.write(Float32Array.of(-0.5), OFFSET + 7 * Float32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    await result.check(shortened, {complete: 0, invalidCount: 5, inputIncomplete: 0});
    expect(await readIntegers(reference.buffer, OFFSET)).toEqual(originalLabels);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'roof found',
    planePointCount: 4,
    mask: undefined,
    planeCode: 0,
    attempted: 1,
    roofClass: 6
  },
  {
    name: 'only proposal masked',
    planePointCount: 4,
    mask: [0, 1, 1, 1],
    planeCode: 1,
    attempted: 1,
    roofClass: 1
  },
  {
    name: 'fewer than three plane points',
    planePointCount: 2,
    mask: undefined,
    planeCode: 1,
    attempted: 0,
    roofClass: 1
  }
])('consumes live cloth, height, features and plane evidence for $name', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {graph} = fixture;
    // The first four source rows are a square roof; the last four are the matching ground returns.
    const horizontal = [
      [0.5, 0.5],
      [1.5, 0.5],
      [0.5, 1.5],
      [1.5, 1.5]
    ];
    const positions = fixture.view(
      'float32x3',
      Float32Array.from(
        [4, 0].flatMap(elevation => horizontal.flatMap(point => [...point, elevation]))
      )
    ).view;
    const unsigned = (length: number) => fixture.view('uint32', new Uint32Array(length)).view;
    const floating = (length: number) => fixture.view('float32', new Float32Array(length)).view;
    const triples = (length: number) =>
      fixture.view('float32x3', new Float32Array(3 * length)).view;
    const grid = {origin: [0, 0] as const, cellSize: 1, width: 2, height: 2};

    const cloth = {
      groundSurface: floating(4),
      groundMask: unsigned(8),
      validity: unsigned(8),
      status: {
        iterationCount: unsigned(1),
        converged: unsigned(1),
        iterationLimitReached: unsigned(1),
        complete: unsigned(1),
        approximation: unsigned(1)
      }
    };
    const gridParameters = fixture.view('float32', getGPUPointCloudGridParameterValues(grid)).view;
    graph.add(
      new GPUPointCloudClothGround({
        grid,
        gridParameters,
        positions,
        maximumIterations: 2,
        parameters: fixture.view('float32', getGPUPointCloudClothGroundParameterValues()).view,
        output: cloth
      })
    );

    const height = {heights: floating(8), status: unsigned(8)};
    graph.add(
      new GPUPointCloudHeight({
        positions,
        grid,
        gridParameters,
        terrain: cloth.groundSurface,
        coverage: fixture.view('uint32', Uint32Array.of(1, 1, 1, 1)).view,
        output: height
      })
    );

    const features = {
      normals: triples(8),
      eigenvalues: triples(8),
      shapes: triples(8),
      status: unsigned(8)
    };
    // Four same-height neighbors give population covariance diag(0.25, 0.25, 0),
    // and the planarity is therefore 1 for each row.
    const indices = fixture.view(
      'uint32',
      Uint32Array.from({length: 32}, (_, lane) => (lane < 16 ? 0 : 4) + (lane % 4))
    ).view;
    graph.add(
      new GPUPointCloudFeatures({
        positions,
        indices,
        counts: fixture.view('uint32', new Uint32Array(8).fill(4)).view,
        capacity: 4,
        output: features
      })
    );

    const planeCode = fixture.view('uint32', Uint32Array.of(99));
    const iterationCount = fixture.view('uint32', Uint32Array.of(99));
    const iterationLimitReached = fixture.view('uint32', Uint32Array.of(99));
    const approximation = fixture.view('uint32', Uint32Array.of(99));
    const plane = {
      coefficients: graph.createDataView(floating(4).buffer, {format: 'float32x4', length: 1}),
      anchor: triples(1),
      rootMeanSquareError: floating(1),
      sourceRows: unsigned(4),
      validity: unsigned(1),
      status: {
        count: unsigned(1),
        requiredCount: unsigned(1),
        overflow: unsigned(1),
        converged: unsigned(1),
        iterationCount: iterationCount.view,
        iterationLimitReached: iterationLimitReached.view,
        approximation: approximation.view,
        code: planeCode.view
      }
    };
    // Restrict the search to the roof prefix, whose row IDs equal their full-cloud source IDs.
    // For four input rows, seed 23 samples [0, 1, 2]. Masking row 0 loses the only
    // proposal even though rows 1, 2, and 3 still form a noncollinear eligible triangle.
    graph.add(
      new GPUPointCloudPlaneSegmentation({
        positions: graph.createDataView(positions.buffer, {
          format: 'float32x3',
          length: scene.planePointCount
        }),
        mask: scene.mask ? fixture.view('uint32', Uint32Array.from(scene.mask)).view : undefined,
        seed: 23,
        maximumIterations: 1,
        output: plane
      })
    );

    const result = makeClassificationOutputs(fixture, 8);
    const reference = fixture.view('uint32', Uint32Array.of(6, 6, 6, 6, 2, 2, 2, 2)).view;
    const recipe = addPointCloudRuleClassificationRecipe(graph, {
      classification: {
        returnNumber: fixture.view('uint32', new Uint32Array(8).fill(1)).view,
        features,
        height,
        ground: {kind: 'cloth', ...cloth},
        plane,
        parameters: fixture.view(
          'float32',
          getGPUPointCloudRuleClassificationParameterValues({
            ...RULE_SETTINGS,
            minimumPlaneSupport: 4
          })
        ).view,
        output: result.output
      },
      referenceLabels: {values: reference},
      agreement: makeAgreementOutputs(fixture).output
    });
    const stage = recipe.status.stages.find(resultStage => resultStage.stage === 'plane');
    expect(stage?.code).toBe(planeCode.view);
    expect(stage?.status.iterationCount).toBe(iterationCount.view);
    expect(stage?.status.iterationLimitReached).toBe(iterationLimitReached.view);
    expect(stage?.status.approximation).toBe(approximation.view);
    await fixture.run();
    expect(await readIntegers(planeCode.buffer)).toEqual([scene.planeCode]);
    expect(await readIntegers(iterationCount.buffer)).toEqual([scene.attempted]);
    expect(await readIntegers(iterationLimitReached.buffer)).toEqual([scene.attempted]);
    expect(await readIntegers(approximation.buffer)).toEqual([scene.attempted]);
    await result.check([...Array(4).fill(scene.roofClass), 2, 2, 2, 2], {
      complete: 1,
      invalidCount: 0,
      inputIncomplete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  0, 2
])('honors the cloth completeness certificate for %i rows on replay', async pointCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const countView = (value: number) => fixture.view('uint32', Uint32Array.of(value));
    const unsigned = (values: number[]) => fixture.view('uint32', Uint32Array.from(values)).view;
    const emptyBacking = countView(0);
    const empty = fixture.graph.createDataView(emptyBacking.view.buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: 4
    });
    const rows = pointCount === 0 ? [] : [0, 0];
    const clean = unsigned(rows);
    const groundComplete = countView(1);
    const result = makeClassificationOutputs(fixture, pointCount);
    fixture.graph.add(
      new GPUPointCloudRuleClassification({
        returnNumber: unsigned(rows.map(() => 1)),
        features: {
          shapes: fixture.view('float32x3', Float32Array.from(rows.flatMap(() => [0, 0.875, 0])))
            .view,
          status: clean
        },
        height: {
          heights: fixture.view('float32', Float32Array.from(rows.map(() => 4))).view,
          status: clean
        },
        ground: {
          kind: 'cloth',
          groundMask: unsigned(rows.map((_, index) => Number(index === 0))),
          validity: unsigned(rows.map(() => 1)),
          status: {complete: groundComplete.view}
        },
        plane: {
          sourceRows: empty,
          validity: countView(0).view,
          status: {
            count: countView(0).view,
            requiredCount: countView(0).view,
            overflow: countView(0).view,
            code: countView(1).view,
            iterationCount: countView(0).view,
            converged: countView(0).view,
            iterationLimitReached: countView(0).view,
            approximation: countView(0).view
          }
        },
        parameters: fixture.view(
          'float32',
          getGPUPointCloudRuleClassificationParameterValues(RULE_SETTINGS)
        ).view,
        output: result.output
      })
    );
    await fixture.run();
    await result.check(pointCount ? [2, 1] : [], {
      complete: 1,
      invalidCount: 0,
      inputIncomplete: 0
    });
    groundComplete.buffer.write(Uint32Array.of(0));
    await fixture.run();
    await result.check(
      rows.map(() => MISSING),
      {complete: 0, invalidCount: pointCount, inputIncomplete: 1}
    );
  } finally {
    fixture.destroy();
  }
});
