// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  packGPUPinholeRecord,
  validateGPUPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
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
import {createSeededRandom} from '../../utils/wgsl-module-harness';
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
  const scaleInput = withDepth
    ? input(`${name}-depth`, 'float32', data.depth)
    : input(`${name}-baseline`, 'float32', Float32Array.of(data.baseline));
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
      ? {kind: 'depth', depth: scaleInput.view}
      : {kind: 'baseline', baseline: scaleInput.view}
  };
  return {observation, count, requiredCount, overflow, complete, scaleInput};
}

function getRigIntrinsics(fixture: RigTestFixture, count: number) {
  const words = ORACLE_INTRINSICS.slice(0, count).flatMap(([fx, fy, cx, cy]) =>
    Array.from(packGPUPinholeRecord({fx, fy, cx, cy}))
  );
  return fixture.input('rig-optics', 'float32x4', Float32Array.from(words)).view;
}

async function withTargetObservations<Result>(
  device: Device,
  measurements: readonly OraclePose[],
  options: Pick<GPURigExtrinsicCalibrationProps, 'maximumIterations'> & {
    reverse?: boolean;
    targetOrigin?: Triple;
    settings?: GPURigExtrinsicCalibrationParameters;
  },
  run: (
    submit: (measurements?: readonly OraclePose[]) => ReturnType<RigTestFixture['read']>
  ) => Promise<Result>
) {
  return withRigTestGraph(device, 2, measurements.length, async (fixture, compile) => {
    const movingBuffers: ReturnType<RigTestFixture['input']>['buffer'][] = [];
    const targetOrigin = options.targetOrigin ?? [0, 0, 3];
    const observations = measurements.map((pose, frameSet): GPURigExtrinsicTargetObservation => {
      const observe = (camera: OraclePose, side: string) => {
        const input = fixture.input(
          `pnp-${frameSet}-${side}`,
          'float32',
          getTargetToCameraWords(camera, targetOrigin)
        );
        if (side === 'moving') movingBuffers.push(input.buffer);
        return {
          targetToCamera: input.view,
          validity: fixture.input(`valid-${frameSet}-${side}`, 'uint32', Uint32Array.of(1)).view
        };
      };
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
    const compiled = compile();
    return run(updated => {
      updated?.forEach((pose, index) =>
        movingBuffers[index].write(getTargetToCameraWords(pose, targetOrigin))
      );
      submitGraph(device, compiled);
      return fixture.read();
    });
  });
}

function fitTargetObservations(
  device: Device,
  measurements: readonly OraclePose[],
  options: Parameters<typeof withTargetObservations>[2]
) {
  return withTargetObservations(device, measurements, options, submit => submit());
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

    for (const invalidDepth of [NaN, Infinity, -1, 0]) {
      depth.count.buffer.write(Uint32Array.of(second.leftRows.length));
      depth.requiredCount.buffer.write(Uint32Array.of(second.leftRows.length));
      depth.scaleInput.buffer.write(new Float32Array(second.depth.length).fill(invalidDepth));
      submitGraph(device, compiled);
      const missing = await fixture.read();
      expect(missing.edgeStatus).toEqual([
        RIG_CALIBRATION_EDGE_STATUS.ok,
        RIG_CALIBRATION_EDGE_STATUS.missingMetricScale
      ]);
      expect(missing.validity).toEqual([1, 1, 0]);
      expect(missing.cameraToRig.slice(24).every(Number.isNaN)).toBe(true);
      expect(missing.status).toMatchObject({
        complete: 0,
        inputIncomplete: 0,
        code: RIG_CALIBRATION_STATUS.partial
      });
    }
    depth.scaleInput.buffer.write(second.depth);
    const capacity = second.leftRows.length;
    let retained: number[] | undefined;
    for (const count of [capacity, capacity + 1, 0, 1, capacity]) {
      depth.count.buffer.write(Uint32Array.of(count));
      depth.requiredCount.buffer.write(Uint32Array.of(count));
      submitGraph(device, compiled);
      const current = await fixture.read();
      const atCapacity = count === capacity;
      expect(current.edgeStatus).toEqual([
        RIG_CALIBRATION_EDGE_STATUS.ok,
        atCapacity
          ? RIG_CALIBRATION_EDGE_STATUS.ok
          : count > capacity
            ? RIG_CALIBRATION_EDGE_STATUS.inputIncomplete
            : RIG_CALIBRATION_EDGE_STATUS.insufficientOverlap
      ]);
      expect(current.validity).toEqual([1, 1, Number(atCapacity)]);
      expect(current.status.complete).toBe(Number(atCapacity));
      if (atCapacity) {
        if (retained) expect(current.cameraToRig).toEqual(retained);
        else retained = current.cameraToRig;
      } else {
        // The unaffected edge seeds camera 1 from the same input; camera 2 is invalid.
        expect(current.cameraToRig.slice(0, 24)).toEqual(replay.cameraToRig.slice(0, 24));
        expectCameraTransform(current.cameraToRig, 1, first.oracle, 0.024, 0.027);
        expect(current.cameraToRig.slice(24).every(Number.isNaN)).toBe(true);
      }
    }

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

it('preserves the signed stereo baseline for either match endpoint order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 2, 3, async (fixture, compile) => {
    const forwardData = makeEpipolarRankFixture('full-rank-draw', 0);
    const reverseDraw = makeEpipolarRankFixture('full-rank-draw', 1);
    const reversedData = {
      ...reverseDraw,
      leftPixels: reverseDraw.rightPixels,
      rightPixels: reverseDraw.leftPixels,
      leftRows: reverseDraw.rightRows,
      rightRows: reverseDraw.leftRows
    };
    const forward = makeMatchInputs(fixture, 'forward', forwardData, 0, 1, 2, false);
    const reverse = makeMatchInputs(fixture, 'reverse', reversedData, 1, 0, 3, false);
    const depthDraw = makeEpipolarRankFixture('full-rank-draw', 2);
    const depth = makeMatchInputs(fixture, 'depth', depthDraw, 0, 1, 4, true);
    // Rays in this fixture obey disparity = baseline / axial depth under one shared lens.
    const unitAxialDepth = Float32Array.from(
      depthDraw.leftRows,
      row => 128 / (depthDraw.leftPixels[2 * row] - depthDraw.rightPixels[2 * row])
    );
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 2,
        observations: [forward.observation, reverse.observation, depth.observation],
        hypothesisCount: 1,
        maximumIterations: 0,
        intrinsics: fixture.input(
          'stereo-optics',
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
    const compiled = compile();
    const random = createSeededRandom(0x718dab);
    const scales = [1, ...Array.from({length: 24}, () => (16 + Math.floor(random() * 33)) / 32)];
    for (const [scenario, metres] of scales.entries()) {
      for (const active of scenario === 0 ? [0, 1, 2] : [0, 2]) {
        forward.complete.buffer.write(Uint32Array.of(Number(active === 0)));
        reverse.complete.buffer.write(Uint32Array.of(Number(active === 1)));
        depth.complete.buffer.write(Uint32Array.of(Number(active === 2)));
        forward.scaleInput.buffer.write(Float32Array.of(metres));
        reverse.scaleInput.buffer.write(Float32Array.of(metres));
        depth.scaleInput.buffer.write(unitAxialDepth.map(value => value * metres));
        submitGraph(device, compiled);
        const result = await fixture.read();
        expect(result.edgeStatus).toEqual(
          [0, 1, 2].map(index =>
            index === active
              ? RIG_CALIBRATION_EDGE_STATUS.ok
              : RIG_CALIBRATION_EDGE_STATUS.inputIncomplete
          )
        );

        expect(result.validity).toEqual([1, 1]);
        expect(result.status).toMatchObject({complete: 0, inputIncomplete: 1});
        // The fixture has u_left - u_right = baseline/Z. Factor out the
        // metric scale and allow 0.002 per word for the f32 nullspace and cheirality solve.
        const expected = [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0];
        for (const [word, value] of expected.entries()) {
          const actual = result.cameraToRig[12 + word] / (word % 4 === 3 ? metres : 1);
          expect(Math.abs(actual - value)).toBeLessThan(0.002);
        }
      }
    }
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

    for (const [didConverge, didExhaust] of [
      [0, 0],
      [1, 1]
    ]) {
      converged.buffer.write(Uint32Array.of(didConverge));
      exhausted.buffer.write(Uint32Array.of(didExhaust));
      submitGraph(device, compiled);
      const result = await fixture.read();
      expect(result.edgeStatus).toEqual([RIG_CALIBRATION_EDGE_STATUS.inputIncomplete]);
      expect(result.validity).toEqual([1, 0]);
      expect(result.status).toMatchObject({complete: 0, inputIncomplete: 1});
    }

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

it('validates raw rotation rows and is invariant to the known-target origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRigTestGraph(device, 2, 1, async (fixture, compile) => {
    const translated = (position: number) =>
      Float32Array.of(1, 0, 0, position, 0, 1, 0, 0, 0, 0, 1, 0);
    const left = fixture.input('target-left', 'float32', translated(1));
    const right = fixture.input('target-right', 'float32', translated(0));
    const validity = fixture.input('target-available', 'uint32', Uint32Array.of(1));
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount: 2,
        maximumIterations: 0,
        observations: [
          {
            kind: 'known-target',
            frameSet: 0,
            leftCamera: 0,
            rightCamera: 1,
            leftPose: {targetToCamera: left.view, validity: validity.view},
            rightPose: {targetToCamera: right.view, validity: validity.view}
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
    const original = await fixture.read();
    expect(original.edgeStatus).toEqual([RIG_CALIBRATION_EDGE_STATUS.ok]);
    expect(original.validity).toEqual([1, 1]);
    expect(original.cameraToRig.slice(12)).toEqual([...translated(1)]);

    left.buffer.write(translated(100001));
    right.buffer.write(translated(100000));
    submitGraph(device, compiled);
    expect(await fixture.read()).toEqual(original); // Exactly representable relative pose and diagnostics.

    const random = createSeededRandom(0x16e9ff);
    for (let scene = 0; scene < 24; scene++) {
      const centre = [2 * random() - 1, 5 * random() - 2, 3 * random() - 1];
      const angle = 2 * random() - 1;
      const cosine = Math.cos(angle);
      const sine = Math.sin(angle);
      left.buffer.write(
        Float32Array.of(1, 0, 0, centre[0], 0, 1, 0, centre[1], 0, 0, 1, centre[2])
      );
      right.buffer.write(Float32Array.of(cosine, sine, 0, 0, -sine, cosine, 0, 0, 0, 0, 1, 0));
      submitGraph(device, compiled);
      const result = await fixture.read();
      expect(result.edgeStatus).toEqual([RIG_CALIBRATION_EDGE_STATUS.ok]);
      expect(result.validity).toEqual([1, 1]);
      expect(result.status).toMatchObject({complete: 0, converged: 0, iterationLimitReached: 1});
      const expected = [
        cosine,
        -sine,
        0,
        centre[0],
        sine,
        cosine,
        0,
        centre[1],
        0,
        0,
        1,
        centre[2]
      ];
      for (const [word, value] of expected.entries()) {
        // Rotation goes through one matrix/quaternion round trip for |angle| <= 1.
        // Bound its per-word error by 24 float32 unit roundoffs, comfortably above
        // the one rounding of each direct translation word.
        expect(Math.abs(result.cameraToRig[12 + word] - value)).toBeLessThan(24 * 2 ** -24);
      }
    }
    left.buffer.write(translated(1));
    right.buffer.write(translated(0));
    submitGraph(device, compiled);
    expect(await fixture.read()).toEqual(original);

    const short = Math.sqrt(0.5);
    const long = Math.sqrt(1.003 / 2);
    const nonrigid = Float32Array.of(long, long, 0, 0, -short, short, 0, 0, 0, 0, 1, 0);
    expect(() => validateGPUPoseRecord('fixture-rig', 'targetToCamera', nonrigid)).toThrow(
      /orthonormal/
    );
    for (const invalid of [
      nonrigid,
      Float32Array.of(1, 0, 0, Number.NaN, 0, 1, 0, 0, 0, 0, 1, 0),
      translated(Infinity),
      translated(100001)
    ]) {
      left.buffer.write(invalid);
      right.buffer.write(translated(0));
      submitGraph(device, compiled);
      const result = await fixture.read();
      expect(result.edgeStatus).toEqual([RIG_CALIBRATION_EDGE_STATUS.invalidInput]);
      expect(result.validity).toEqual([1, 0]);
      expect(result.cameraToRig.slice(12).every(Number.isNaN)).toBe(true);
      expect(result.status.complete).toBe(0);
    }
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

it('reaches the angular optimum with an agreed centre and a large scaled lever arm', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const centre: Triple = [100, 0, 0];
  const measures = [0, 0.24].map(
    (angle): OraclePose => ({
      rotation: [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)],
      translation: centre
    })
  );
  const result = await fitTargetObservations(device, measures, {
    maximumIterations: 8,
    targetOrigin: centre,
    settings: {translationScale: 0.001, huberThreshold: 1, convergenceTolerance: 0.01}
  });
  // With a shared centre, the sum of squared signed yaw errors is minimized at their mean.
  const words = result.cameraToRig.slice(12);
  expect(Math.abs(Math.atan2(words[4], words[0]) - 0.12)).toBeLessThan(0.01);
  expect(Math.abs(result.residuals[2] - 0.12)).toBeLessThan(0.001);
  // 100 m is exactly representable. Allow two f32 ULPs there for composed position.
  expect(Math.hypot(words[3] - 100, words[7], words[11])).toBeLessThan(2 ** -16);
  expect(result.status).toMatchObject({code: RIG_CALIBRATION_STATUS.ok, complete: 1, converged: 1});
});

it('escapes a sub-ULP IRLS step at a nonzero seed and reaches the representable optimum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const measurements = [1, 2, 2].map(
    (position): OraclePose => ({
      rotation: [0, 0, 0, 1],
      translation: [position, 0, 0]
    })
  );
  const result = await fitTargetObservations(device, measurements, {
    maximumIterations: 32,
    settings: {translationScale: 0.001, huberThreshold: 1e-5}
  });
  // One clipped residual and two quadratic residuals give x = 2 - 5e-9,
  // which rounds to 2. A 1e-6 bound allows fewer than nine adjacent f32 steps.
  expect(Math.abs(result.cameraToRig[15] - 2)).toBeLessThan(1e-6);
  expect(result.status).toMatchObject({code: RIG_CALIBRATION_STATUS.ok, complete: 1, converged: 1});
});

it('converges on both signed sides of the rotation-log half-turn', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const measurements = (angle: number): OraclePose[] => [
    ORACLE_RIG[0],
    {rotation: [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)], translation: [0, 0, 0]}
  ];
  await withTargetObservations(
    device,
    measurements(0),
    {maximumIterations: 12, settings: {huberThreshold: 10}},
    async submit => {
      for (const angle of [Math.PI - 1e-6, -Math.PI + 1e-6]) {
        const result = await submit(measurements(angle));
        const words = result.cameraToRig.slice(12);
        // The unique shortest-arc mean is the signed half-angle. The 1e-4 bound
        // covers the default step tolerance plus float32 log and matrix conversion.
        expect(Math.abs(Math.atan2(words[4], words[0]) - angle / 2)).toBeLessThan(1e-4);
        expect(result.status).toMatchObject({
          code: RIG_CALIBRATION_STATUS.ok,
          complete: 1,
          converged: 1
        });
      }
    }
  );
});

type RawTargetPair = readonly [Float32Array, Float32Array];

function rawTargetWords(angle: number, position = 0): Float32Array {
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  return Float32Array.of(cosine, -sine, 0, position, sine, cosine, 0, 0, 0, 0, 1, 0);
}

async function withRawTargetReplay(
  device: Device,
  cameraCount: number,
  endpoints: readonly (readonly [number, number])[],
  maximumIterations: number,
  settings: GPURigExtrinsicCalibrationParameters,
  run: (
    submit: (pairs: readonly RawTargetPair[]) => ReturnType<RigTestFixture['read']>
  ) => Promise<void>
) {
  await withRigTestGraph(device, cameraCount, endpoints.length, async (fixture, compile) => {
    const validity = fixture.input('raw-target-valid', 'uint32', Uint32Array.of(1)).view;
    const ports = endpoints.map(
      (_, index) =>
        [
          fixture.input(`raw-target-left-${index}`, 'float32', rawTargetWords(0)),
          fixture.input(`raw-target-right-${index}`, 'float32', rawTargetWords(0))
        ] as const
    );
    fixture.graph.add(
      new GPURigExtrinsicCalibration({
        cameraCount,
        maximumIterations,
        observations: endpoints.map(([leftCamera, rightCamera], frameSet) => ({
          kind: 'known-target',
          frameSet,
          leftCamera,
          rightCamera,
          leftPose: {targetToCamera: ports[frameSet][0].view, validity},
          rightPose: {targetToCamera: ports[frameSet][1].view, validity}
        })),
        parameters: fixture.input(
          'raw-target-parameters',
          'uint32',
          getGPURigExtrinsicCalibrationParameterValues(settings)
        ).view,
        output: fixture.rigOutput
      })
    );
    const compiled = compile();
    await run(pairs => {
      for (const [index, [left, right]] of pairs.entries()) {
        ports[index][0].buffer.write(left);
        ports[index][1].buffer.write(right);
      }
      submitGraph(device, compiled);
      return fixture.read();
    });
  });
}

it('publishes the rounded clipped optimum across wider plateaus and mixed pose updates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRawTargetReplay(
    device,
    2,
    [
      [0, 1],
      [0, 1],
      [0, 1]
    ],
    32,
    {huberThreshold: 1e-5, translationScale: 0.001},
    async submit => {
      for (const [distance, angles] of [
        [2, [0, 0, 0]],
        [8, [0, 0, 0]],
        [2, [0.2, 0.201, 0.201]]
      ] as const) {
        const result = await submit(
          angles.map((angle, index) => [
            rawTargetWords(0, index === 0 ? 1 : distance),
            rawTargetWords(-angle)
          ])
        );
        expect(result.status).toMatchObject({
          code: RIG_CALIBRATION_STATUS.ok,
          complete: 1,
          converged: 1
        });
        // The metric Huber transition is 1e-8. One clipped and two quadratic
        // residuals place the optimum within 5e-9 m of the duplicated position.
        expect(result.cameraToRig[15]).toBe(Math.fround(distance - 5e-9));
        // The far angular residual is downweighted by <= 1e-8. Allow eight
        // binary32 unit roundoffs for normalized composition and extracting yaw.
        const yaw = Math.atan2(result.cameraToRig[16], result.cameraToRig[12]);
        expect(Math.abs(yaw - angles[1])).toBeLessThan(8 * 2 ** -24);
      }
    }
  );
});

it('carries a 200 m child baseline through a jointly fitted parent rotation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRawTargetReplay(
    device,
    3,
    [
      [0, 1],
      [0, 1],
      [1, 2]
    ],
    8,
    {huberThreshold: 1, translationScale: 0.001, convergenceTolerance: 0.01},
    async submit => {
      const identity = rawTargetWords(0);
      const result = await submit([
        [identity, identity],
        [identity, rawTargetWords(-0.24)],
        [rawTargetWords(0, 200), identity]
      ]);
      expect(result.edgeStatus).toEqual([0, 0, 0]);
      expect(result.validity).toEqual([1, 1, 1]);
      expect(result.status).toMatchObject({
        code: RIG_CALIBRATION_STATUS.ok,
        complete: 1,
        converged: 1
      });
      for (const base of [12, 24]) {
        // Damping 1e-4 on the 0.12 rad step costs 1.2e-5 rad. The bound
        // also covers float32 normalization and matrix publication.
        expect(
          Math.abs(Math.atan2(result.cameraToRig[base + 4], result.cameraToRig[base]) - 0.12)
        ).toBeLessThan(3e-5);
      }
      // 200 m times the damped angle error (< 2e-5 rad) contributes < 4 mm;
      // allow a further millimetre for float32 trial and publication.
      expect(
        Math.hypot(
          result.cameraToRig[27] - 200 * Math.cos(0.12),
          result.cameraToRig[31] - 200 * Math.sin(0.12),
          result.cameraToRig[35]
        )
      ).toBeLessThan(0.005);
    }
  );
});

it('preserves the signed large-origin baseline and the exact rotation cut in either target basis', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withRawTargetReplay(
    device,
    2,
    [
      [0, 1],
      [0, 1]
    ],
    12,
    {huberThreshold: 10},
    async submit => {
      for (const offset of [0, 2 ** 24]) {
        const left = Float32Array.of(0, -1, 0, 1, 1, 0, 0, offset, 0, 0, 1, 0);
        const right = rawTargetWords(0, offset);
        const result = await submit([
          [left, right],
          [left, right]
        ]);
        expect(result.edgeStatus).toEqual([0, 0]);
        expect(result.status).toMatchObject({
          code: RIG_CALIBRATION_STATUS.ok,
          complete: 1,
          converged: 1
        });
        // Integer signed-permutation rotation and subtraction are exact here.
        expect([result.cameraToRig[15], result.cameraToRig[19], result.cameraToRig[23]]).toEqual([
          1, 0, 0
        ]);
      }
      const identity = rawTargetWords(0);
      const rotatedBasis = Float32Array.of(
        2 / 7,
        -6 / 7,
        3 / 7,
        0,
        6 / 7,
        3 / 7,
        2 / 7,
        0,
        -3 / 7,
        2 / 7,
        6 / 7,
        0
      );
      for (const basis of [identity, rotatedBasis]) {
        const reversedAxes = basis.map((word, index) => (index < 8 ? -word : word));
        const result = await submit([
          [identity, identity],
          [reversedAxes, basis]
        ]);
        expect(result.status).toMatchObject({
          code: RIG_CALIBRATION_STATUS.numericalFailure,
          complete: 0,
          converged: 0
        });
        expect(result.validity).toEqual([1, 1]);
      }
    }
  );
});
