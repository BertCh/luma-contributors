// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {packGPUPinholeRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUAbsolutePoseConsensusParameterValues} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus-parameters';
import {GPUAbsolutePoseConsensus} from '../../../src/gpu-spatial-analysis/absolute-pose-consensus/gpu-absolute-pose-consensus';
import {
  GPURigExtrinsicCalibration,
  type GPURigExtrinsicCalibrationProps,
  type GPURigExtrinsicMatchObservation,
  type GPURigExtrinsicTargetObservation
} from '../../../src/raster-analysis/rig-extrinsic-calibration/gpu-rig-extrinsic-calibration';
import {
  getGPURigExtrinsicCalibrationParameterValues,
  RIG_CALIBRATION_EDGE_STATUS,
  RIG_CALIBRATION_STATUS,
  type GPURigExtrinsicCalibrationParameters
} from '../../../src/raster-analysis/rig-extrinsic-calibration/rig-extrinsic-calibration-parameters';
import {RIG_ESSENTIAL_RANK_WGSL} from '../../../src/raster-analysis/rig-extrinsic-calibration/rig-essential-wgsl';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  composeOraclePoses,
  fitOracleTranslationRig,
  getCameraPoint,
  getOracleTranslationResiduals,
  getRigScenePoints,
  getTargetToCameraWords,
  makeEpipolarRankFixture,
  makeOracleMatches,
  ORACLE_HUBER_EDGES,
  ORACLE_INTRINSICS,
  ORACLE_RIG,
  projectOraclePoint,
  rotateOracleVector,
  type OraclePose,
  type Triple
} from './rig-calibration-oracle';
import {withRigTestGraph, type RigTestFixture} from './rig-calibration-test-utils';

type MatchData = Pick<
  ReturnType<typeof makeOracleMatches>,
  'leftPixels' | 'rightPixels' | 'leftRows' | 'rightRows' | 'depth' | 'baseline'
>;

function expectCameraTransform(
  transforms: readonly number[],
  camera: number,
  expected: OraclePose,
  radians: number,
  metres: number
) {
  const words = transforms.slice(camera * 12, (camera + 1) * 12);
  expect(words).toHaveLength(12);
  expect(words.every(Number.isFinite)).toBe(true);
  const basis: Triple[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ];
  const columns = basis.map(axis => rotateOracleVector(expected.rotation, axis));
  const rotationError = basis.flatMap((_, row) =>
    columns.map((column, index) => words[4 * row + index] - column[row])
  );
  const angleError = 2 * Math.asin(Math.min(1, Math.hypot(...rotationError) / Math.sqrt(8)));
  expect(angleError).toBeLessThan(radians);
  const translationError = expected.translation.map((value, row) => words[4 * row + 3] - value);
  expect(Math.hypot(...translationError)).toBeLessThan(metres);
}

function makeMatchInputs(
  fixture: RigTestFixture,
  name: string,
  data: MatchData,
  leftCamera: number,
  rightCamera: number,
  frameSet: number,
  withDepth: boolean
) {
  const {input} = fixture;
  const capacity = data.leftRows.length;
  const count = input(`${name}-count`, 'uint32', Uint32Array.of(capacity));
  const requiredCount = input(`${name}-required`, 'uint32', Uint32Array.of(capacity));
  const overflow = input(`${name}-overflow`, 'uint32', Uint32Array.of(0));
  const complete = input(`${name}-complete`, 'uint32', Uint32Array.of(1));
  const observation: GPURigExtrinsicMatchObservation = {
    kind: 'matches',
    frameSet,
    leftCamera,
    rightCamera,
    leftCoordinates: input(`${name}-left-xy`, 'float32', data.leftPixels).view,
    rightCoordinates: input(`${name}-right-xy`, 'float32', data.rightPixels).view,
    matches: {
      leftRows: input(`${name}-left-rows`, 'uint32', data.leftRows).view,
      rightRows: input(`${name}-right-rows`, 'uint32', data.rightRows).view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: overflow.view,
        complete: complete.view
      }
    },
    scale: withDepth
      ? {kind: 'depth', depth: input(`${name}-depth`, 'float32', data.depth).view}
      : {
          kind: 'baseline',
          baseline: input(`${name}-baseline`, 'float32', Float32Array.of(data.baseline)).view
        }
  };
  return {observation, count, requiredCount, overflow, complete};
}

function getRigIntrinsics(fixture: RigTestFixture, count: number) {
  const words = ORACLE_INTRINSICS.slice(0, count).flatMap(([fx, fy, cx, cy]) =>
    Array.from(packGPUPinholeRecord({fx, fy, cx, cy}))
  );
  return fixture.input('rig-optics', 'float32x4', Float32Array.from(words)).view;
}

async function fitTargetObservations(
  device: Device,
  measurements: readonly OraclePose[],
  options: Pick<GPURigExtrinsicCalibrationProps, 'maximumIterations'> & {
    reverse?: boolean;
    settings?: GPURigExtrinsicCalibrationParameters;
  }
) {
  return withRigTestGraph(device, 2, measurements.length, async (fixture, compile) => {
    const observations = measurements.map((pose, frameSet): GPURigExtrinsicTargetObservation => {
      const observe = (camera: OraclePose, side: string) => ({
        targetToCamera: fixture.input(
          `pnp-${frameSet}-${side}`,
          'float32',
          getTargetToCameraWords(camera, [0, 0, 3])
        ).view,
        validity: fixture.input(`valid-${frameSet}-${side}`, 'uint32', Uint32Array.of(1)).view
      });
      const anchor = observe(ORACLE_RIG[0], 'anchor');
      const moving = observe(pose, 'moving');
      return options.reverse
        ? {
            kind: 'known-target',
            frameSet,
            leftCamera: 1,
            rightCamera: 0,
            leftPose: moving,
            rightPose: anchor
          }
        : {
            kind: 'known-target',
            frameSet,
            leftCamera: 0,
            rightCamera: 1,
            leftPose: anchor,
            rightPose: moving
          };
    });
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 2,
        observations,
        maximumIterations: options.maximumIterations,
        parameters: fixture.input(
          'rig-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues(options.settings)
        ).view,
        output: fixture.rigOutput
      })
    );
    submitGraph(device, compile());
    return fixture.read();
  });
}

it('estimates metric, directed camera poses from noisy LightGlue-layout overlaps and clears them on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 3, 2, async (fixture, compile) => {
    const first = makeOracleMatches(0, 1, 0.17, true);
    const second = makeOracleMatches(1, 2, 0.61, true);
    // Two absent depths and an order-of-magnitude error distinguish a median from a mean.
    second.depth[second.leftRows[0]] = Number.NaN;
    second.depth[second.leftRows[1]] = 0;
    second.depth[second.leftRows[2]] *= 10;
    const baseline = makeMatchInputs(fixture, 'first', first, 0, 1, 0, false);
    const depth = makeMatchInputs(fixture, 'second', second, 1, 2, 1, true);
    const parameters = fixture.input(
      'rig-parameters',
      'uint32',
      getGPURigExtrinsicCalibrationParameterValues({
        seed: 19,
        scenario: 4008,
        maximumSampsonError: 0.5,
        minimumInliers: 16
      })
    );
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 3,
        intrinsics: getRigIntrinsics(fixture, 3),
        hypothesisCount: 96,
        maximumIterations: 6,
        observations: [baseline.observation, depth.observation],
        parameters: parameters.view,
        output: fixture.rigOutput
      })
    );
    const compiled = compile();
    submitGraph(device, compiled);
    const result = await fixture.read();
    expect(result.validity).toEqual([1, 1, 1]);
    expect(result.edgeStatus).toEqual([
      RIG_CALIBRATION_EDGE_STATUS.ok,
      RIG_CALIBRATION_EDGE_STATUS.ok
    ]);
    expect(result.edgeCounts).toEqual([1, 2, 1]);
    expect(result.cameraToRig.slice(0, 12)).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);
    expectCameraTransform(result.cameraToRig, 1, first.oracle, 0.024, 0.027);
    expectCameraTransform(
      result.cameraToRig,
      2,
      composeOraclePoses(first.oracle, second.oracle),
      0.036,
      0.055
    );
    expect(result.residuals.every(value => Number.isFinite(value) && value < 1e-4)).toBe(true);
    expect(result.status).toMatchObject({
      complete: 1,
      inputIncomplete: 0,
      converged: 1,
      iterationLimitReached: 0
    });
    expect(result.status.code).toBe(RIG_CALIBRATION_STATUS.ok);

    // A zero completeness certificate must suppress an otherwise sufficient valid compact prefix.
    depth.complete.buffer.write(Uint32Array.of(0));
    submitGraph(device, compiled);
    const replay = await fixture.read();
    expect(replay.validity).toEqual([1, 1, 0]);
    expect(replay.edgeStatus).toEqual([
      RIG_CALIBRATION_EDGE_STATUS.ok,
      RIG_CALIBRATION_EDGE_STATUS.inputIncomplete
    ]);
    expect(replay.cameraToRig.slice(24).every(Number.isNaN)).toBe(true);
    expect(replay.residuals.slice(4).every(Number.isNaN)).toBe(true);
    expect(replay.status).toMatchObject({
      complete: 0,
      inputIncomplete: 1,
      code: RIG_CALIBRATION_STATUS.partial
    });

    depth.complete.buffer.write(Uint32Array.of(1));
    depth.count.buffer.write(Uint32Array.of(6));
    depth.requiredCount.buffer.write(Uint32Array.of(6));
    submitGraph(device, compiled);
    const insufficient = await fixture.read();
    expect(insufficient.edgeStatus[1]).toBe(RIG_CALIBRATION_EDGE_STATUS.insufficientOverlap);
    expect(insufficient.status.inputIncomplete).toBe(0);

    parameters.buffer.write(new Uint32Array(8));
    submitGraph(device, compiled);
    const invalidParameters = await fixture.read();
    expect(invalidParameters.validity).toEqual([1, 0, 0]);
    expect(invalidParameters.edgeStatus).toEqual([
      RIG_CALIBRATION_EDGE_STATUS.invalidInput,
      RIG_CALIBRATION_EDGE_STATUS.invalidInput
    ]);
    expect(invalidParameters.status).toMatchObject({
      code: RIG_CALIBRATION_STATUS.invalidInput,
      complete: 0,
      inputIncomplete: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
  });
});

it('rejects pure rotation, tilted planar support and a zero metric baseline', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 2, 3, async (fixture, compile) => {
    const rotatingRig: OraclePose[] = [ORACLE_RIG[0], {...ORACLE_RIG[1], translation: [0, 0, 0]}];
    const pureRotation = makeMatchInputs(
      fixture,
      'rotation',
      makeOracleMatches(0, 1, 0.21, false, rotatingRig),
      0,
      1,
      0,
      false
    );
    const noScale = makeMatchInputs(
      fixture,
      'no-scale',
      {...makeOracleMatches(0, 1, 0.52, false), baseline: 0},
      0,
      1,
      1,
      false
    );
    const tiltedPlane = getRigScenePoints(0.74).map(
      ([x, y]): Triple => [x, y, 4.8 + 0.31 * x - 0.27 * y]
    );
    const planar = makeMatchInputs(
      fixture,
      'plane',
      makeOracleMatches(0, 1, 0.74, false, ORACLE_RIG, tiltedPlane),
      0,
      1,
      2,
      false
    );
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 2,
        intrinsics: getRigIntrinsics(fixture, 2),
        observations: [pureRotation.observation, noScale.observation, planar.observation],
        hypothesisCount: 64,
        maximumIterations: 3,
        parameters: fixture.input(
          'rig-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues({
            seed: 8,
            minimumInliers: 18
          })
        ).view,
        output: fixture.rigOutput
      })
    );
    const compiled = compile();
    submitGraph(device, compiled);
    const result = await fixture.read();
    expect(result.edgeStatus).toEqual([
      RIG_CALIBRATION_EDGE_STATUS.degenerateGeometry,
      RIG_CALIBRATION_EDGE_STATUS.missingMetricScale,
      RIG_CALIBRATION_EDGE_STATUS.degenerateGeometry
    ]);
    expect(result.validity).toEqual([1, 0]);
    expect(result.cameraToRig.slice(12).every(Number.isNaN)).toBe(true);
    expect(result.status).toMatchObject({
      code: RIG_CALIBRATION_STATUS.partial,
      complete: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
  });
});

it('classifies a near-zero unresolved eigenpair as degenerate without accepting weak fits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 2, 1, async (fixture, compile) => {
    const spectrum = fixture.input(
      'spectra',
      'float32x3',
      Float32Array.of(
        1.2e-7,
        2.3e-7,
        1, // A repeated nullspace lifted across the old rank cutoff.
        0,
        2.3e-7,
        1, // A genuinely separated near-zero eigenpair.
        1e-3,
        1.0001e-3,
        1 // A shallow gap away from zero.
      )
    ).view;
    const codes = fixture.output('spectrum-codes', 'uint32', 3);
    fixture.graph.add(
      createWGSLKernelNode(fixture.graph, {
        id: 'rig-rank-classification-fixture',
        operation: 'RigRankClassificationFixture',
        invocationCount: 3,
        declarations: RIG_ESSENTIAL_RANK_WGSL,
        bindings: [
          {name: 'spectra', view: spectrum, type: 'f32', access: 'read'},
          {name: 'codes', view: codes.view, type: 'u32', access: 'read_write'}
        ],
        body: `
        let offset = spectraOffset + 3u * index;
        let rank = classifyRigEssentialRank(spectra[offset], spectra[offset + 1u], spectra[offset + 2u]);
        codes[codesOffset + index] = select(0u, 1u, rank.usable) | select(0u, 2u, rank.deficient);
      `
      })
    );
    submitGraph(device, compile());
    expect(await codes.read()).toEqual([2, 1, 0]);
  });
});

it('distinguishes a degenerate retained consensus from an unlucky single draw', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 2, 3, async (fixture, compile) => {
    const cases = ['rank-deficient-support', 'rank-deficient-draw', 'full-rank-draw'] as const;
    const observations = cases.map(
      (kind, index) =>
        makeMatchInputs(fixture, kind, makeEpipolarRankFixture(kind, index), 0, 1, index, false)
          .observation
    );
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 2,
        observations,
        hypothesisCount: 1,
        maximumIterations: 0,
        intrinsics: fixture.input(
          'rig-optics',
          'float32x4',
          Float32Array.of(128, 128, 0, 0, 128, 128, 0, 0)
        ).view,
        parameters: fixture.input(
          'rig-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues({
            seed: 17,
            maximumSampsonError: 0.05
          })
        ).view,
        output: fixture.rigOutput
      })
    );
    submitGraph(device, compile());
    const result = await fixture.read();
    expect(result.edgeStatus).toEqual([
      RIG_CALIBRATION_EDGE_STATUS.degenerateGeometry,
      RIG_CALIBRATION_EDGE_STATUS.noConsensus,
      RIG_CALIBRATION_EDGE_STATUS.ok
    ]);
    expect(result.edgeCounts).toEqual([1, 1]);
    expectCameraTransform(
      result.cameraToRig,
      1,
      {rotation: [0, 0, 0, 1], translation: [1, 0, 0]},
      0.004,
      0.002
    );
  });
});

it('uses a bounded prefix of a larger LightGlue allocation and preserves its original loss evidence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 2, 1, async (fixture, compile) => {
    const data = makeOracleMatches(0, 1, 0.22, false);
    const {observation, count, requiredCount} = makeMatchInputs(
      fixture,
      'lightglue',
      data,
      0,
      1,
      0,
      false
    );
    const prefix = (side: string, rows: Uint32Array) => {
      const storage = new Uint32Array(1024 + 4).fill(0xffffffff);
      storage.set(rows, 4);
      const view = fixture.input(`large-${side}-rows`, 'uint32', storage).view;
      const largeMatchRows = fixture.graph.createDataView(view.buffer, {
        format: 'uint32',
        byteOffset: 16,
        length: 1024
      });
      return fixture.graph.createDataView(largeMatchRows.buffer, {
        format: 'uint32',
        byteOffset: largeMatchRows.byteOffset,
        length: 256
      });
    };
    observation.matches.leftRows = prefix('left', data.leftRows);
    observation.matches.rightRows = prefix('right', data.rightRows);
    const converged = fixture.input('lightglue-converged', 'uint32', Uint32Array.of(0));
    const exhausted = fixture.input('lightglue-iteration-limit', 'uint32', Uint32Array.of(1));
    delete observation.matches.status.complete;
    observation.matches.status.converged = converged.view;
    observation.matches.status.iterationLimitReached = exhausted.view;
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 2,
        observations: [observation],
        maximumIterations: 4,
        intrinsics: getRigIntrinsics(fixture, 2),
        parameters: fixture.input(
          'rig-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues()
        ).view,
        output: fixture.rigOutput
      })
    );
    const compiled = compile();
    submitGraph(device, compiled);
    const incomplete = await fixture.read();
    expect(incomplete.edgeStatus).toEqual([RIG_CALIBRATION_EDGE_STATUS.inputIncomplete]);
    expect(incomplete.validity).toEqual([1, 0]);
    expect(incomplete.status).toMatchObject({complete: 0, inputIncomplete: 1});

    converged.buffer.write(Uint32Array.of(1));
    exhausted.buffer.write(Uint32Array.of(0));
    submitGraph(device, compiled);
    const complete = await fixture.read();
    expect(complete.edgeStatus).toEqual([RIG_CALIBRATION_EDGE_STATUS.ok]);
    expect(complete.validity).toEqual([1, 1]);
    expect(complete.status).toMatchObject({complete: 1, inputIncomplete: 0});

    // LightGlue had space for this many matches, but the bounded consumer does not.
    count.buffer.write(Uint32Array.of(257));
    requiredCount.buffer.write(Uint32Array.of(257));
    submitGraph(device, compiled);
    const overBudget = await fixture.read();
    expect(overBudget.edgeStatus).toEqual([RIG_CALIBRATION_EDGE_STATUS.inputIncomplete]);
    expect(overBudget.validity).toEqual([1, 0]);
    expect(overBudget.cameraToRig.slice(12).every(Number.isNaN)).toBe(true);
    expect(overBudget.status).toMatchObject({complete: 0, inputIncomplete: 1});
  });
});

it('jointly refines a known-target rig with reversed edges, inconsistent cycles and a bad frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 3, ORACLE_HUBER_EDGES.length, async (fixture, compile) => {
    const observations = ORACLE_HUBER_EDGES.map(
      ([leftCamera, rightCamera, metres], frameSet): GPURigExtrinsicTargetObservation => {
        const anchor: OraclePose = {rotation: [0, 0, 0, 1], translation: [0, 0, 0]};
        const right: OraclePose = {rotation: [0, 0, 0, 1], translation: [metres, 0, 0]};
        const origin: Triple = [frameSet * 0.25, -0.4, 2.5 + frameSet];
        const observe = (pose: OraclePose, side: string) => ({
          targetToCamera: fixture.input(
            `${frameSet}-${side}-pnp`,
            'float32',
            getTargetToCameraWords(pose, origin)
          ).view,
          validity: fixture.input(`${frameSet}-${side}-valid`, 'uint32', Uint32Array.of(1)).view
        });
        return {
          kind: 'known-target',
          frameSet,
          leftCamera,
          rightCamera,
          leftPose: observe(anchor, 'left'),
          rightPose: observe(right, 'right')
        };
      }
    );
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 3,
        observations,
        maximumIterations: 18,
        parameters: fixture.input(
          'rig-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues({
            huberThreshold: 0.2,
            convergenceTolerance: 3e-5
          })
        ).view,
        output: fixture.rigOutput
      })
    );
    const compiled = compile();
    submitGraph(device, compiled);
    const result = await fixture.read();
    const positions = fitOracleTranslationRig(3, ORACLE_HUBER_EDGES, 0.2);
    const residuals = getOracleTranslationResiduals(positions, ORACLE_HUBER_EDGES);
    for (const [camera, position] of positions.entries()) {
      expectCameraTransform(
        result.cameraToRig,
        camera,
        {rotation: [0, 0, 0, 1], translation: [position, 0, 0]},
        2e-5,
        2e-4
      );
      expect(result.residuals[camera * 2]).toBeCloseTo(0, 6);
      expect(result.residuals[camera * 2 + 1]).toBeCloseTo(residuals[camera], 4);
    }
    expect(result.edgeCounts).toEqual([4, 4, 2]);
    expect(result.validity).toEqual([1, 1, 1]);
    expect(result.edgeStatus).toEqual(ORACLE_HUBER_EDGES.map(() => RIG_CALIBRATION_EDGE_STATUS.ok));
    expect(result.status).toMatchObject({complete: 1, converged: 1, iterationLimitReached: 0});
    expect(result.status.iterationCount).toBeGreaterThan(1);
    expect(result.status.iterationCount).toBeLessThan(18);
  });
});

it('publishes four row-major camera-to-rig records with stable gauge and disconnected slots', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 4, 3, async (fixture, compile) => {
    const quarter = Math.SQRT1_2;
    const cameras: OraclePose[] = [
      ORACLE_RIG[0],
      {rotation: [0, 0, quarter, quarter], translation: [-2, 0.5, 3]},
      {rotation: [-quarter, 0, 0, quarter], translation: [0.25, 4, -2]}
    ];
    const targetPoses = cameras.map((pose, camera) => ({
      targetToCamera: fixture.input(
        `pnp-${camera}`,
        'float32',
        getTargetToCameraWords(pose, [0, 0, 3])
      ).view,
      validity: fixture.input(`valid-${camera}`, 'uint32', Uint32Array.of(1)).view
    }));
    const observations = [
      [0, 1],
      [2, 1]
    ].map(
      ([leftCamera, rightCamera]): GPURigExtrinsicTargetObservation => ({
        kind: 'known-target',
        frameSet: 0,
        leftCamera,
        rightCamera,
        leftPose: targetPoses[leftCamera],
        rightPose: targetPoses[rightCamera]
      })
    );
    observations.push({
      kind: 'known-target',
      frameSet: 0,
      leftCamera: 0,
      rightCamera: 3,
      leftPose: targetPoses[0],
      rightPose: {
        targetToCamera: targetPoses[0].targetToCamera,
        validity: fixture.input('unavailable-target', 'uint32', Uint32Array.of(0)).view
      }
    });
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 4,
        observations,
        maximumIterations: 0,
        parameters: fixture.input(
          'rig-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues()
        ).view,
        output: fixture.rigOutput
      })
    );
    submitGraph(device, compile());
    const result = await fixture.read();
    const expected = [
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, -2, 1, 0, 0, 0.5, 0, 0, 1, 3, 1, 0, 0, 0.25, 0,
      0, 1, 4, 0, -1, 0, -2
    ];
    expect(result.cameraToRig).toHaveLength(48);
    for (const [index, word] of expected.entries()) {
      expect(result.cameraToRig[index]).toBeCloseTo(word, 5);
    }
    expect(result.validity).toEqual([1, 1, 1, 0]);
    expect(result.edgeStatus).toEqual([
      RIG_CALIBRATION_EDGE_STATUS.ok,
      RIG_CALIBRATION_EDGE_STATUS.ok,
      RIG_CALIBRATION_EDGE_STATUS.unavailable
    ]);
    expect(result.cameraToRig.slice(36).every(Number.isNaN)).toBe(true);
  });
});

it('consumes GPUAbsolutePoseConsensus P3P results for disjoint feature sets without CPU staging', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 2, 1, async (fixture, compile) => {
    const getPnP = (cameraIndex: number) => {
      const name = `camera-${cameraIndex}`;
      const world = getRigScenePoints(0.32 + cameraIndex, 12);
      const lens = ORACLE_INTRINSICS[cameraIndex];
      const [focalLengthX, focalLengthY, principalPointX, principalPointY] = lens;
      const pixels = world.flatMap(point =>
        projectOraclePoint(getCameraPoint(ORACLE_RIG[cameraIndex], point), lens)
      );
      const output = {
        transform: fixture.output(`${name}-transform`, 'float32', 13).view,
        inliers: fixture.output(`${name}-inliers`, 'uint32', world.length).view,
        inlierCount: fixture.output(`${name}-inlier-count`, 'uint32', 1).view,
        truncatedCost: fixture.output(`${name}-truncated-cost`, 'float32', 1).view,
        validity: fixture.output(`${name}-validity`, 'uint32', 1).view,
        status: {
          iterationCount: fixture.output(`${name}-iteration-count`, 'uint32', 1).view,
          converged: fixture.output(`${name}-converged`, 'uint32', 1).view,
          iterationLimitReached: fixture.output(`${name}-iteration-limit`, 'uint32', 1).view
        }
      };
      fixture.graph.add(
        new GPUAbsolutePoseConsensus({
          id: name,
          mode: 'p3p',
          hypothesisCount: 24,
          maximumIterations: 0,
          source: fixture.input(`${name}-world`, 'float32x3', Float32Array.from(world.flat())).view,
          target: fixture.input(`${name}-pixels`, 'float32x2', Float32Array.from(pixels)).view,
          parameters: fixture.input(
            `${name}-parameters`,
            'uint32',
            getGPUAbsolutePoseConsensusParameterValues('p3p', {
              correspondenceCount: world.length,
              inlierThreshold: 0.75,
              seed: 31,
              scenario: cameraIndex,
              camera: {focalLengthX, focalLengthY, principalPointX, principalPointY}
            })
          ).view,
          output
        })
      );
      return output;
    };
    const first = getPnP(0);
    const second = getPnP(1);
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 2,
        maximumIterations: 0,
        observations: [
          {
            kind: 'known-target',
            frameSet: 0,
            leftCamera: 1,
            rightCamera: 0,
            leftPose: second,
            rightPose: first
          }
        ],
        parameters: fixture.input(
          'rig-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues()
        ).view,
        output: fixture.rigOutput
      })
    );
    const compiled = compile();
    submitGraph(device, compiled);
    const result = await fixture.read();
    expect(result.validity).toEqual([1, 1]);
    expect(result.edgeStatus).toEqual([RIG_CALIBRATION_EDGE_STATUS.ok]);
    expectCameraTransform(result.cameraToRig, 1, ORACLE_RIG[1], 0.01, 0.025);
    expect(result.status).toMatchObject({
      code: RIG_CALIBRATION_STATUS.notConverged,
      iterationCount: 0,
      iterationLimitReached: 1,
      converged: 0,
      complete: 0
    });
  });
});

it('refines signed rotation without shifting the agreed camera centre', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const angles = [0.02, 0.14, -0.04];
  await withRigTestGraph(device, 2, angles.length, async (fixture, compile) => {
    const centre: Triple = [0.84, -0.26, 0.17];
    const observations = angles.map((angle, frameSet): GPURigExtrinsicTargetObservation => {
      const yaw: OraclePose = {
        rotation: [0, Math.sin(0.5 * angle), 0, Math.cos(0.5 * angle)],
        translation: centre
      };
      const origin: Triple = [-0.3 + frameSet, 0.5, 2.8 - 0.2 * frameSet];
      const observe = (pose: OraclePose, side: string) => ({
        targetToCamera: fixture.input(
          `angle-${frameSet}-${side}`,
          'float32',
          getTargetToCameraWords(pose, origin)
        ).view,
        validity: fixture.input(`valid-${frameSet}-${side}`, 'uint32', Uint32Array.of(1)).view
      });
      return {
        kind: 'known-target',
        frameSet,
        leftCamera: 0,
        rightCamera: 1,
        leftPose: observe(ORACLE_RIG[0], 'anchor'),
        rightPose: observe(yaw, 'offset')
      };
    });
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 2,
        observations,
        maximumIterations: 8,
        parameters: fixture.input(
          'rig-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues({
            huberThreshold: 0.5
          })
        ).view,
        output: fixture.rigOutput
      })
    );
    const compiled = compile();
    submitGraph(device, compiled);
    const result = await fixture.read();
    const mean = angles.reduce((sum, angle) => sum + angle, 0) / angles.length;
    expectCameraTransform(
      result.cameraToRig,
      1,
      {
        rotation: [0, Math.sin(0.5 * mean), 0, Math.cos(0.5 * mean)],
        translation: centre
      },
      6e-5,
      3e-5
    );
    const angleRms = Math.hypot(...angles.map(angle => angle - mean)) / Math.sqrt(angles.length);
    expect(result.residuals[2]).toBeCloseTo(angleRms, 5);
    expect(result.residuals[3]).toBeCloseTo(0, 5);
    expect(result.status).toMatchObject({converged: 1, complete: 1});
  });
});

it('preserves the optimum and residuals when both known-target pairs are reversed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const measurements = [-Math.PI / 6, Math.PI / 6].map(
    (angle): OraclePose => ({
      rotation: [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)],
      translation: [1, 0, 0]
    })
  );
  for (const reverse of [false, true]) {
    const result = await fitTargetObservations(device, measurements, {
      reverse,
      maximumIterations: 12,
      settings: {huberThreshold: 10, translationScale: 1}
    });
    expectCameraTransform(
      result.cameraToRig,
      1,
      {rotation: [0, 0, 0, 1], translation: [1, 0, 0]},
      2e-5,
      1e-5
    );
    expect(result.residuals[2]).toBeCloseTo(Math.PI / 6, 5);
    expect(result.residuals[3]).toBeCloseTo(0, 5);
    expect(result.status).toMatchObject({complete: 1, converged: 1});
  }
});

it.each([
  {separation: 1, huberThreshold: 1e-5, translationScale: 1},
  {separation: 0.1, huberThreshold: 10, translationScale: 0.001}
])('reaches the clipped-gradient optimum with separation $separation and scale $translationScale', async ({
  separation,
  huberThreshold,
  translationScale
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const measurements = [0, separation, separation].map(
    (position): OraclePose => ({
      rotation: [0, 0, 0, 1],
      translation: [position, 0, 0]
    })
  );
  const result = await fitTargetObservations(device, measurements, {
    maximumIterations: 32,
    settings: {huberThreshold, translationScale, convergenceTolerance: 3e-5}
  });
  // One clipped residual plus two quadratic residuals gives
  // huberThreshold * translationScale + 2 * (x - separation) = 0.
  const optimum = separation - (huberThreshold * translationScale) / 2;
  expectCameraTransform(
    result.cameraToRig,
    1,
    {rotation: [0, 0, 0, 1], translation: [optimum, 0, 0]},
    2e-5,
    2e-6
  );
  expect(result.status).toMatchObject({complete: 1, converged: 1, iterationLimitReached: 0});
  expect(result.status.iterationCount).toBeGreaterThan(1);
});

it('publishes finite angular and linear diagnostics at a half-turn', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const measurements: OraclePose[] = [
    {rotation: [0, 0, 0, 1], translation: [1, 0, 0]},
    {rotation: [0, 0, 1, 0], translation: [1, 0, 0]}
  ];
  const result = await fitTargetObservations(device, measurements, {maximumIterations: 4});
  expect(result.validity).toEqual([1, 1]);
  expect(result.edgeCounts).toEqual([2, 2]);
  for (const offset of [0, 2]) {
    expect(result.residuals[offset]).toBeCloseTo(Math.PI / Math.sqrt(2), 5);
    expect(result.residuals[offset + 1]).toBeCloseTo(0, 6);
  }
  expect(result.status).toMatchObject({
    code: RIG_CALIBRATION_STATUS.numericalFailure,
    complete: 0,
    converged: 0
  });
});
