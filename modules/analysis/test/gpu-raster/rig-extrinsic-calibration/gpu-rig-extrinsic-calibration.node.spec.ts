// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {describe, expect, it, vi} from 'vitest';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPURigExtrinsicCalibration,
  type GPURigExtrinsicCalibrationProps,
  type GPURigExtrinsicMatchObservation,
  type GPURigExtrinsicTargetObservation
} from '../../../src/raster-analysis/rig-extrinsic-calibration/gpu-rig-extrinsic-calibration';
import {getGPURigExtrinsicCalibrationParameterValues} from '../../../src/raster-analysis/rig-extrinsic-calibration/rig-extrinsic-calibration-parameters';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  fitOracleRelativePose,
  fitOracleTranslationRig,
  getCameraPoint,
  getRigScenePoints,
  ORACLE_HUBER_EDGES,
  ORACLE_RIG,
  projectOraclePoint
} from './rig-calibration-oracle';
import {createRigTestGraph, withRigTestGraph} from './rig-calibration-test-utils';

function makeViews() {
  const fixture = createRigTestGraph(createNullWebGPUDevice(), 2, 1);
  const {graph, rigOutput} = fixture;
  let counter = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `input-${counter++}`, format, length);
  const observation: GPURigExtrinsicMatchObservation = {
    kind: 'matches',
    frameSet: 5,
    leftCamera: 0,
    rightCamera: 1,
    leftCoordinates: view('float32', 32),
    rightCoordinates: view('float32', 30),
    matches: {
      leftRows: view('uint32', 12),
      rightRows: view('uint32', 12),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        complete: view('uint32', 1)
      }
    },
    scale: {kind: 'baseline', baseline: view('float32', 1)}
  };
  const target: GPURigExtrinsicTargetObservation = {
    kind: 'known-target',
    frameSet: 7,
    leftCamera: 0,
    rightCamera: 1,
    leftPose: {transform: view('float32', 13), validity: view('uint32', 1)},
    rightPose: {transform: view('float32', 13), validity: view('uint32', 1)}
  };
  const props: GPURigExtrinsicCalibrationProps = {
    id: 'fixture-rig',
    cameraCount: 2,
    intrinsics: view('float32x4', 2),
    observations: [observation],
    parameters: view('uint32', 8),
    hypothesisCount: 16,
    maximumIterations: 3,
    output: rigOutput
  };
  return {...fixture, view, observation, target, props};
}

describe('GPURigExtrinsicCalibration construction', () => {
  it('refuses invalid shapes, ports, observation types and endpoints with named limits', () => {
    const {view, props, observation, target, destroy} = makeViews();
    const check = (overrides: Partial<GPURigExtrinsicCalibrationProps>, message: string) => {
      expect(() => new GPURigExtrinsicCalibration({...props, ...overrides})).toThrow(
        `fixture-rig ${message}`
      );
    };
    const pair = (overrides: Partial<GPURigExtrinsicMatchObservation>, message: string) =>
      check({observations: [{...observation, ...overrides}]}, `observations[0].${message}`);
    try {
      check({cameraCount: 7}, 'cameraCount');
      check({hypothesisCount: 257}, 'hypothesisCount');
      check({maximumIterations: -1}, 'maximumIterations');
      check({observations: []}, 'observations.length');
      check({observations: Array.from({length: 33}, () => observation)}, 'observations.length');
      check({intrinsics: undefined}, 'intrinsics must supply a packed float32x4 graph view');
      check({intrinsics: view('float32x4', 1)}, 'intrinsics must have 2 rows');
      check({parameters: view('uint32', 7)}, 'parameters must have 8 rows');
      check(
        {observations: [observation, {...observation, leftCamera: 1, rightCamera: 0}]},
        'observations[1].frameSet must have at most one observation'
      );
      pair({frameSet: -1}, 'frameSet');
      pair({leftCamera: 2}, 'leftCamera');
      pair({rightCamera: -1}, 'rightCamera');
      pair({rightCamera: 0}, 'rightCamera must differ from leftCamera');
      pair({kind: 'unrecognized' as 'matches'}, 'kind must be matches or known-target');
      pair({leftCoordinates: view('float32', 31)}, 'leftCoordinates keypoint count');
      pair(
        {rightCoordinates: view('uint32', 30) as unknown as GraphDataView<'float32'>},
        'rightCoordinates must be packed, uint32-aligned float32 GPU data'
      );
      pair(
        {matches: {...observation.matches, leftRows: view('uint32', 257)}},
        'matches.leftRows.length'
      );
      pair(
        {matches: {...observation.matches, rightRows: view('uint32', 11)}},
        'matches.rightRows must have 12 rows'
      );
      pair(
        {
          matches: {
            ...observation.matches,
            status: {...observation.matches.status, complete: view('uint32', 2)}
          }
        },
        'matches.status.complete must have 1 rows'
      );
      for (const flag of ['converged', 'iterationLimitReached'] as const) {
        pair(
          {
            matches: {
              ...observation.matches,
              status: {...observation.matches.status, [flag]: view('uint32', 2)}
            }
          },
          `matches.status.${flag} must have 1 rows`
        );
      }
      pair(
        {scale: undefined as unknown as GPURigExtrinsicMatchObservation['scale']},
        'scale must supply'
      );
      pair(
        {scale: {kind: 'baseline', baseline: view('float32', 2)}},
        'scale.baseline must have 1 rows'
      );
      pair({scale: {kind: 'depth', depth: view('float32', 15)}}, 'scale.depth must have 16 rows');
      check(
        {
          intrinsics: undefined,
          observations: [
            {
              ...target,
              leftPose: {validity: target.leftPose.validity, transform: view('float32', 12)}
            }
          ]
        },
        'observations[0].leftPose.transform must have 13 rows'
      );
      check(
        {
          intrinsics: undefined,
          observations: [
            {
              ...target,
              leftPose: {validity: target.leftPose.validity, targetToCamera: view('float32', 13)}
            }
          ]
        },
        'observations[0].leftPose.targetToCamera must have 12 rows'
      );
      check(
        {output: {...props.output, cameraToRig: view('float32', 14)}},
        'output.cameraToRig must have 24 rows'
      );
      check(
        {output: {...props.output, edgeCounts: props.output.validity}},
        'output.edgeCounts must use a distinct output buffer'
      );
      check(
        {output: {...props.output, edgeStatus: observation.matches.status.count}},
        'outputs must not share buffers with inputs: output.edgeStatus conflicts with observations[0].matches.status.count'
      );
      check(
        {
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              overflow: view('uint32', 1)
            } as typeof props.output.status
          }
        },
        'output.status'
      );
    } finally {
      destroy();
    }
  });

  it('binds a shared target-to-camera record alongside a fixed-intrinsics P3P result', () => {
    const {graph, props, target, view, destroy} = makeViews();
    try {
      const targetToCamera = view('float32', GPU_POSE_RECORD_LAYOUT.wordCount);
      const contributor = new GPURigExtrinsicCalibration({
        ...props,
        intrinsics: undefined,
        observations: [
          {
            ...target,
            leftPose: {targetToCamera, validity: target.leftPose.validity}
          }
        ]
      });
      recordWGSLKernelNodes(graph);
      contributor.getCommandNodes(graph);
      const kernel = getWGSLKernelNodeRecord(graph, 'fixture-rig-edge-0-target-pose')!;
      expect(kernel.bindings.find(binding => binding.name === 'leftTransform')?.view).toBe(
        targetToCamera
      );
      expect(kernel.declarations).toContain('poseRecordRotation(pose)');
      expect(kernel.declarations).toContain('rightTransform[offset + 12u] != 1.0');
      expect(kernel.declarations).not.toContain('leftTransform[offset + 12u]');
    } finally {
      destroy();
    }
  });

  it('accepts a bounded prefix of oversized LightGlue rows with the original status views', () => {
    const {graph, view, props, observation, destroy} = makeViews();
    try {
      const status = observation.matches.status;
      const leftRows = view('uint32', 1024);
      const rightRows = view('uint32', 1024);
      observation.matches = {leftRows, rightRows, status};
      expect(() => new GPURigExtrinsicCalibration(props)).toThrow(
        'fixture-rig observations[0].matches.leftRows.length'
      );
      const prefix = (rows: GraphDataView<'uint32'>) =>
        graph.createDataView(rows.buffer, {
          format: 'uint32',
          length: 256,
          byteOffset: rows.byteOffset
        });
      observation.matches = {leftRows: prefix(leftRows), rightRows: prefix(rightRows), status};
      const contributor = new GPURigExtrinsicCalibration(props);
      const captured = contributor.props.observations[0] as GPURigExtrinsicMatchObservation;
      expect(captured.matches.leftRows.buffer).toBe(leftRows.buffer);
      expect(captured.matches.rightRows.buffer).toBe(rightRows.buffer);
      expect(captured.matches.status.count).toBe(status.count);
      expect(captured.matches.status.requiredCount).toBe(status.requiredCount);
      expect(captured.matches.status.overflow).toBe(status.overflow);
      expect(captured.matches.status.complete).toBe(status.complete);
    } finally {
      destroy();
    }
  });

  it('rejects a foreign graph view before declaring scratch', () => {
    const fixture = makeViews();
    const other = makeViews();
    try {
      const contributor = new GPURigExtrinsicCalibration({
        ...fixture.props,
        parameters: other.props.parameters
      });
      expect(() => contributor.getCommandNodes(fixture.graph)).toThrow(
        'fixture-rig views must belong'
      );
    } finally {
      fixture.destroy();
      other.destroy();
    }
  });

  it('keeps captured nested views and topology, and declares the exact gated node budget', () => {
    const {graph, props, observation, view, destroy} = makeViews();
    try {
      const converged = view('uint32', 1);
      const exhausted = view('uint32', 1);
      observation.matches.status.converged = converged;
      observation.matches.status.iterationLimitReached = exhausted;
      const contributor = new GPURigExtrinsicCalibration(props);
      const count = observation.matches.status.count;
      observation.matches.status.count = view('uint32', 1);
      delete observation.matches.status.converged;
      delete observation.matches.status.iterationLimitReached;
      observation.rightCamera = 0;
      props.maximumIterations = 0;
      recordWGSLKernelNodes(graph);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes).toHaveLength(15);
      expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
      const header = getWGSLKernelNodeRecord(graph, 'fixture-rig-edge-0-match-header')!;
      expect(header.bindings.find(binding => binding.name === 'countIn')?.view).toBe(count);
      expect(header.bindings.find(binding => binding.name === 'convergedIn')?.view).toBe(converged);
      expect(header.bindings.find(binding => binding.name === 'exhaustedIn')?.view).toBe(exhausted);
      const hypotheses = getWGSLKernelNodeRecord(graph, 'fixture-rig-edge-0-hypotheses')!;
      expect(hypotheses.constants['RIGHT_CAMERA']).toBe(1);
      expect(hypotheses.invocationCount).toBe(16);
      expect(hypotheses.source).toContain('counterRandomUint32(CounterRandomKey');
      expect(hypotheses.source).toContain('getSymmetricEigen_9');
      const refinement = getWGSLKernelNodeRecord(graph, 'fixture-rig-refine-0')!;
      const gather = getWGSLKernelNodeRecord(graph, 'fixture-rig-edge-0-gather-matches')!;
      const publish = getWGSLKernelNodeRecord(graph, 'fixture-rig-publish-cameras')!;
      expect(publish.bindings.find(binding => binding.name === 'cameraToRigOut')?.view).toBe(
        props.output.cameraToRig
      );
      expect(publish.body).toContain(`index * ${GPU_POSE_RECORD_LAYOUT.wordCount}u`);
      expect(publish.body).toContain('makePoseRecord(quaternionToRotation(pose.rotation)');
      expect(gather.declarations).toContain(
        `intrinsicsOffset + ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}u * camera`
      );
      expect(gather.body).toContain('unprojectPinhole(');
      for (const shader of [gather, refinement, publish]) {
        expect(shader.declarations).toContain('fn getNaN()');
        expect(shader.source).not.toContain('bitcast<f32>(RIG_MISSING)');
      }
      expect(refinement.indirect).toBe(true);
      expect(refinement.source).toContain('rightRigRotationLogDerivative(error.rotation');
      expect(refinement.source).toContain('factorDenseCholesky_6');
      for (const node of nodes) {
        const shader = getWGSLKernelNodeRecord(graph, node.id)!;
        expect(shader.bindings.length).toBeLessThanOrEqual(8);
        expect(findReservedIdentifiers(stripWGSLComments(shader.source))).toEqual([]);
      }
    } finally {
      destroy();
    }
  });
});

it('releases test buffers even if graph declaration or compilation throws', async () => {
  for (const stage of ['declaration', 'compilation']) {
    const failure = new Error(stage);
    const destroyed = vi.fn();
    await expect(
      withRigTestGraph(createNullWebGPUDevice(), 2, 1, async (fixture, compile) => {
        const cleanup = fixture.destroy;
        vi.spyOn(fixture, 'destroy').mockImplementation(() => {
          destroyed();
          cleanup();
        });
        if (stage === 'declaration') throw failure;
        vi.spyOn(fixture.graph, 'compile').mockImplementation(() => {
          throw failure;
        });
        compile();
      })
    ).rejects.toBe(failure);
    expect(destroyed).toHaveBeenCalledTimes(1);
  }
});

it('packs counter keys exactly and validates every numerical setting', () => {
  const words = getGPURigExtrinsicCalibrationParameterValues({
    seed: 0xffffffff,
    scenario: 0xfedcba98,
    minimumInliers: 17,
    maximumSampsonError: 0.25,
    minimumParallax: 0.125,
    translationScale: 2,
    huberThreshold: 0.5,
    convergenceTolerance: 0.0625
  });
  const floats = new Float32Array(words.buffer);
  expect([words[0], words[1], words[4]]).toEqual([0xffffffff, 0xfedcba98, 17]);
  expect([floats[2], floats[3], floats[5], floats[6], floats[7]]).toEqual([
    0.25, 0.125, 0.5, 2, 0.0625
  ]);
  const badParameters = {
    seed: -1,
    scenario: 0x100000000,
    minimumInliers: 7,
    maximumSampsonError: 0,
    minimumParallax: Number.NaN,
    huberThreshold: Number.POSITIVE_INFINITY,
    translationScale: 0,
    convergenceTolerance: 1
  };
  for (const [name, value] of Object.entries(badParameters)) {
    expect(() => getGPURigExtrinsicCalibrationParameterValues({[name]: value})).toThrow(
      `rig-extrinsic-calibration ${name}`
    );
  }
});

it('checks the float64 rigid oracle against a signed camera transform and hand projection', () => {
  const points = getRigScenePoints(0, 12);
  const camera = ORACLE_RIG[1];
  const cameraPoints = points.map(point => getCameraPoint(camera, point));
  const result = fitOracleRelativePose(cameraPoints, points);
  for (const [index, value] of [...camera.rotation, ...camera.translation].entries()) {
    expect([...result.rotation, ...result.translation][index]).toBeCloseTo(value, 11);
  }
  expect(projectOraclePoint([2, -1, 4], [80, 40, 12, 3])).toEqual([52, -7]);
});

it('checks the coupled float64 Huber oracle against its closed-form active set', () => {
  const [anchor, first, second] = fitOracleTranslationRig(3, ORACLE_HUBER_EDGES, 0.2);
  expect(anchor).toBe(0);
  expect(first).toBeCloseTo(1.128, 11);
  expect(second).toBeCloseTo(1.864, 11);
});
