// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {describe, expect, it, vi} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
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
import {
  getGPURigExtrinsicCalibrationParameterValues,
  RIG_CALIBRATION_EDGE_STATUS,
  RIG_CALIBRATION_STATUS,
  type GPURigExtrinsicCalibrationParameters
} from '../../../src/raster-analysis/rig-extrinsic-calibration/rig-extrinsic-calibration-parameters';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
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
  it('enforces the observation cap on the captured iterator entries', () => {
    const {view, props, target, destroy} = makeViews();
    const observations = [target];
    Object.defineProperty(observations, Symbol.iterator, {
      value: function* () {
        for (let frameSet = 0; frameSet < 33; frameSet++) yield {...target, frameSet};
      }
    });
    try {
      expect(
        () =>
          new GPURigExtrinsicCalibration({
            ...props,
            observations,
            output: {...props.output, edgeStatus: view('uint32', 33)}
          })
      ).toThrow(/fixture-rig observations\.length.*32/);
    } finally {
      destroy();
    }
  });

  it('constructs exactly 32 observations and 32 iterations for six cameras', () => {
    const {graph, view, props, target, destroy} = makeViews();
    try {
      const rig = new GPURigExtrinsicCalibration({
        ...props,
        cameraCount: 6,
        intrinsics: undefined,
        hypothesisCount: 256,
        maximumIterations: 32,
        observations: Array.from({length: 32}, (_, frameSet) => ({...target, frameSet})),
        output: {
          ...props.output,
          cameraToRig: view('float32', 72),
          validity: view('uint32', 6),
          residuals: view('float32x2', 6),
          edgeCounts: view('uint32', 6),
          edgeStatus: view('uint32', 32)
        }
      });
      expect(rig.estimatedCommandNodeCount).toBe(32 + 4 + 2 * 32);
      expect(rig.getCommandNodes(graph)).toHaveLength(100);
    } finally {
      destroy();
    }
  });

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

  it('identifies missing, oversized or ambiguous construction ports by name', () => {
    const {view, props, observation, target, destroy} = makeViews();
    const constructors = [
      [{observations: null}, 'observations must be an array of 1 to 32 pairs'],
      [{observations: [null]}, 'observations[0] must supply an observation'],
      [
        {observations: [{...target, leftPose: undefined}]},
        'observations[0].leftPose and rightPose must supply target-to-camera transform and validity views'
      ],
      [
        {observations: [{...target, rightPose: {validity: target.rightPose.validity}}]},
        'observations[0].rightPose must supply exactly one targetToCamera record or fixed-intrinsics P3P transform'
      ],
      [
        {
          observations: [
            {...target, rightPose: {...target.rightPose, targetToCamera: view('float32', 12)}}
          ]
        },
        'observations[0].rightPose must supply exactly one targetToCamera record or fixed-intrinsics P3P transform'
      ],
      [
        {observations: [{...observation, matches: undefined}]},
        'observations[0].matches must supply row views and compact status'
      ],
      [
        {observations: [{...observation, matches: {...observation.matches, status: undefined}}]},
        'observations[0].matches.status must supply count, requiredCount and overflow'
      ],
      [
        {observations: [{...observation, scale: {kind: 'unknown'}}]},
        'observations[0].scale.kind must be baseline or depth'
      ],
      [
        {observations: [{...observation, rightCoordinates: view('float32', 131074)}]},
        'observations[0].rightCoordinates keypoint count must be an integer in [1, 65536]'
      ],
      [
        {output: undefined},
        'output must supply cameraToRig, validity, residuals, edgeCounts, edgeStatus and status views'
      ],
      [
        {output: {...props.output, status: undefined}},
        'output.status must supply code, complete, inputIncomplete and iteration status views'
      ],
      [
        {output: {...props.output, validity: view('uint32', 3)}},
        'output.validity must have 2 rows'
      ],
      [
        {output: {...props.output, residuals: view('float32x2', 3)}},
        'output.residuals must have 2 rows'
      ],
      [
        {output: {...props.output, edgeCounts: view('uint32', 3)}},
        'output.edgeCounts must have 2 rows'
      ],
      [
        {output: {...props.output, edgeStatus: view('uint32', 2)}},
        'output.edgeStatus must have 1 rows'
      ]
    ] as const;
    try {
      for (const [patch, message] of constructors) {
        expect(
          () =>
            new GPURigExtrinsicCalibration({...props, ...patch} as GPURigExtrinsicCalibrationProps)
        ).toThrow(`fixture-rig ${message}`);
      }
      for (const name of ['count', 'requiredCount', 'overflow'] as const) {
        expect(
          () =>
            new GPURigExtrinsicCalibration({
              ...props,
              observations: [
                {
                  ...observation,
                  matches: {
                    ...observation.matches,
                    status: {...observation.matches.status, [name]: view('uint32', 2)}
                  }
                }
              ]
            })
        ).toThrow(`fixture-rig observations[0].matches.status.${name} must have 1 rows`);
      }
      for (const name of Object.keys(props.output.status)) {
        expect(
          () =>
            new GPURigExtrinsicCalibration({
              ...props,
              output: {...props.output, status: {...props.output.status, [name]: view('uint32', 2)}}
            })
        ).toThrow(`fixture-rig output.status.${name} must have 1 rows`);
      }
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

describe('rig WGSL on the CPU interpreter', () => {
  function runKernel(
    record: NonNullable<ReturnType<typeof getWGSLKernelNodeRecord>>,
    ...buffers: (Float32Array | Uint32Array)[]
  ) {
    // The interpreter does not represent bool in local structs or handle ++ on a storage element.
    const source = record.source
      .replace(/^\s*_ = .*;$/gm, '')
      .replace(/control\[([^\]]+)\]\+\+;/g, 'control[$1] = control[$1] + 1u;')
      .replace('differentiable: bool', 'differentiable: u32')
      .replace(/(principal\.w > .*?finiteVec3\(translation\))\);/, 'u32($1));')
      .replace(/!(error|previous|proposal)\.differentiable/g, '$1.differentiable == 0u');
    const executable = new WgslExec(new WgslParser().parse(source));
    executable.dispatchWorkgroups(
      record.entryPoint,
      1,
      {0: buffers},
      {constants: record.constants}
    );
  }

  it('checks raw pose row rigidity and relative rather than absolute translation', () => {
    const {graph, props, target, destroy} = makeViews();
    try {
      recordWGSLKernelNodes(graph);
      new GPURigExtrinsicCalibration({...props, observations: [target]}).getCommandNodes(graph);
      const kernel = getWGSLKernelNodeRecord(graph, 'fixture-rig-edge-0-target-pose')!;
      const translated = (position: number) =>
        Float32Array.of(1, 0, 0, position, 0, 1, 0, 0, 0, 0, 1, 0, 1);
      const left = translated(100001);
      const right = translated(100000);
      const valid = Uint32Array.of(1);
      const edge = new Uint32Array(11).fill(0xdeadbeef);
      runKernel(kernel, left, right, valid, valid, edge);
      expect.soft(edge[2]).toBe(RIG_CALIBRATION_EDGE_STATUS.ok);
      expect.soft(new Float32Array(edge.buffer)[8]).toBe(1);

      const long = Math.sqrt(1.003 / 2);
      const short = Math.sqrt(0.5);
      left.set([long, long, 0, 0, -short, short, 0, 0, 0, 0, 1, 0, 1]);
      runKernel(kernel, left, translated(0), valid, valid, edge);
      expect.soft(edge[2]).toBe(RIG_CALIBRATION_EDGE_STATUS.invalidInput);
    } finally {
      destroy();
    }
  });

  it('matches independently composed random asymmetric target transforms', () => {
    const {graph, props, target, destroy} = makeViews();
    try {
      recordWGSLKernelNodes(graph);
      new GPURigExtrinsicCalibration({...props, observations: [target]}).getCommandNodes(graph);
      const kernel = getWGSLKernelNodeRecord(graph, 'fixture-rig-edge-0-target-pose')!;
      const random = createSeededRandom(0xdb151a);
      const valid = Uint32Array.of(1);
      const edge = new Uint32Array(11);
      for (let scene = 0; scene < 24; scene++) {
        const centre = [2 * random() - 1, 3 * random() - 1, 4 - 7 * random()];
        const angle = 2 * random() - 1;
        // A_left = [I | centre], A_right = [Rz(-angle) | 0].
        const left = Float32Array.of(1, 0, 0, centre[0], 0, 1, 0, centre[1], 0, 0, 1, centre[2], 1);
        const cosine = Math.cos(angle);
        const sine = Math.sin(angle);
        const right = Float32Array.of(cosine, sine, 0, 0, -sine, cosine, 0, 0, 0, 0, 1, 0, 1);
        edge.fill(0xdeadbeef);
        runKernel(kernel, left, right, valid, valid, edge);
        expect([...edge.slice(0, 4)]).toEqual([0, 1, RIG_CALIBRATION_EDGE_STATUS.ok, 0]);
        const values = new Float32Array(edge.buffer);
        // Four rounded input matrix words and the trace-to-quaternion conversion
        // amplify error by < 16 unit roundoffs for |angle| <= 1.
        expect(Math.abs(2 * Math.atan2(values[6], values[7]) - angle)).toBeLessThan(16 * 2 ** -24);
        expect([...values.slice(8)]).toEqual(centre.map(Math.fround));
      }
    } finally {
      destroy();
    }
  });

  it('steps toward the physical optimum when damping and float32 quantization dominate', () => {
    const {graph, view, props, target, destroy} = makeViews();
    try {
      recordWGSLKernelNodes(graph);
      new GPURigExtrinsicCalibration({
        ...props,
        maximumIterations: 1,
        observations: [target, {...target, frameSet: 8}, {...target, frameSet: 9}],
        output: {...props.output, edgeStatus: view('uint32', 3)}
      }).getCommandNodes(graph);
      const kernel = getWGSLKernelNodeRecord(graph, 'fixture-rig-refine-0')!;
      const fit = (
        angles: number[],
        positions: number[],
        settings: GPURigExtrinsicCalibrationParameters
      ) => {
        const edges = new Uint32Array(33);
        const values = new Float32Array(edges.buffer);
        for (const [index, angle] of angles.entries()) {
          const start = index * 11;
          edges[start + 1] = 1;
          values.set(
            [0, 0, Math.sin(angle / 2), Math.cos(angle / 2), positions[index], 0, 0],
            start + 4
          );
        }
        if (angles.length < 3) edges[24] = RIG_CALIBRATION_EDGE_STATUS.unavailable;
        const poses = Float32Array.of(0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, positions[0], 0, 0);
        const control = Uint32Array.of(3, 0, 0, 0, 0, 1);
        const parameters = getGPURigExtrinsicCalibrationParameterValues(settings);
        for (let iteration = 0; iteration < 32 && !control[1] && !control[3]; iteration++) {
          runKernel(kernel, edges, poses, control, parameters);
        }
        return {
          yaw: 2 * Math.atan2(poses[9], poses[10]),
          position: poses[11],
          code: control[1],
          converged: control[3]
        };
      };
      const lever = fit([0, 0.24], [100, 100], {
        huberThreshold: 1,
        translationScale: 0.001,
        convergenceTolerance: 0.01
      });
      expect.soft(Math.abs(lever.yaw - 0.12)).toBeLessThan(0.01);
      expect.soft(lever.converged).toBe(1);
      const clipped = fit([0, 0, 0], [1, 2, 2], {huberThreshold: 1e-5, translationScale: 0.001});
      expect.soft(clipped.code).toBe(0);
      expect.soft(clipped.position).toBe(2);
      expect.soft(clipped.converged).toBe(1);
      const nearCut = fit([0, Math.PI - 1e-6], [0, 0], {huberThreshold: 10});
      expect.soft(nearCut.code).toBe(0);
      expect.soft(Math.abs(nearCut.yaw - (Math.PI - 1e-6) / 2)).toBeLessThan(1e-4);
    } finally {
      destroy();
    }
  });

  it('replays clipped fits with metre-scale seed plateaus and small signed rotations', () => {
    const {graph, view, props, target, destroy} = makeViews();
    try {
      recordWGSLKernelNodes(graph);
      new GPURigExtrinsicCalibration({
        ...props,
        maximumIterations: 1,
        observations: [target, {...target, frameSet: 8}, {...target, frameSet: 9}],
        output: {...props.output, edgeStatus: view('uint32', 3)}
      }).getCommandNodes(graph);
      for (const [distance, yaws] of [
        [2, [0, 0, 0]],
        [8, [0, 0, 0]],
        [2, [0.2, 0.201, 0.201]]
      ] as const) {
        const left = [1, distance, distance].map(position => targetWords(0, position));
        const right = yaws.map(yaw => targetWords(-yaw, 0));
        const {poses, control} = fitRawTargets(graph, 2, left, right, {
          translationScale: 0.001,
          huberThreshold: 1e-5
        });
        expect.soft(control[1]).toBe(0);
        expect.soft(control[3]).toBe(1);
        // With two coincident measurements and one saturated one, the metric
        // displacement from the duplicated translation is at most h*scale/2.
        expect.soft(poses[11]).toBe(Math.fround(distance - (1e-5 * 0.001) / 2));
        // The distant edge's angular gradient is downweighted by <= h/1000.
        // Quaternion word rounding and extraction of atan2 cost < 1e-7 rad here.
        expect.soft(Math.abs(2 * Math.atan2(poses[9], poses[10]) - yaws[1])).toBeLessThan(1e-7);
      }
    } finally {
      destroy();
    }
  });

  it('rotates a long downstream baseline with the fitted parent yaw', () => {
    const {graph, view, props, target, destroy} = makeViews();
    try {
      recordWGSLKernelNodes(graph);
      new GPURigExtrinsicCalibration({
        ...props,
        cameraCount: 3,
        intrinsics: undefined,
        maximumIterations: 1,
        observations: [
          target,
          {...target, frameSet: 8},
          {...target, frameSet: 9, leftCamera: 1, rightCamera: 2}
        ],
        output: {
          ...props.output,
          cameraToRig: view('float32', 36),
          validity: view('uint32', 3),
          residuals: view('float32x2', 3),
          edgeCounts: view('uint32', 3),
          edgeStatus: view('uint32', 3)
        }
      }).getCommandNodes(graph);
      const {poses, control} = fitRawTargets(
        graph,
        3,
        [targetWords(0, 0), targetWords(0, 0), targetWords(0, 200)],
        [targetWords(0, 0), targetWords(-0.24, 0), targetWords(0, 0)],
        {translationScale: 0.001, huberThreshold: 1, convergenceTolerance: 0.01}
      );
      expect.soft(control[1]).toBe(0);
      expect.soft(control[3]).toBe(1);
      for (const start of [7, 14]) {
        expect
          .soft(Math.abs(2 * Math.atan2(poses[start + 2], poses[start + 3]) - 0.12))
          .toBeLessThan(3e-5);
      }
      // An accepted damped step leaves < 2e-5 rad of yaw error. At 200 m
      // that contributes < 0.004 m, plus less than 0.001 m for f32 composition.
      expect
        .soft(
          Math.hypot(poses[18] - 200 * Math.cos(0.12), poses[19] - 200 * Math.sin(0.12), poses[20])
        )
        .toBeLessThan(0.005);
    } finally {
      destroy();
    }
  });

  it('keeps quarter-turn target origin changes from rotating the baseline', () => {
    const {graph, props, target, destroy} = makeViews();
    try {
      recordWGSLKernelNodes(graph);
      new GPURigExtrinsicCalibration({
        ...props,
        maximumIterations: 1,
        observations: [target]
      }).getCommandNodes(graph);
      for (const offset of [0, 2 ** 24]) {
        const {edges, poses, control} = fitRawTargets(
          graph,
          2,
          [Float32Array.of(0, -1, 0, 1, 1, 0, 0, offset, 0, 0, 1, 0, 1)],
          [targetWords(0, offset)],
          {}
        );
        expect.soft(edges[2]).toBe(RIG_CALIBRATION_EDGE_STATUS.ok);
        expect.soft([...poses.slice(11, 14)]).toEqual([1, 0, 0]);
        expect.soft(control[1]).toBe(0);
        expect.soft(control[3]).toBe(1);
      }
    } finally {
      destroy();
    }
  });

  it('rejects the exact half-turn after a change of target axes', () => {
    const {graph, view, props, target, destroy} = makeViews();
    try {
      recordWGSLKernelNodes(graph);
      new GPURigExtrinsicCalibration({
        ...props,
        maximumIterations: 1,
        observations: [target, {...target, frameSet: 8}],
        output: {...props.output, edgeStatus: view('uint32', 2)}
      }).getCommandNodes(graph);
      const basis = Float32Array.of(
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
        0,
        1
      );
      for (const right of [targetWords(0, 0), basis]) {
        const left = right.map((word, index) => (index < 8 ? -word : word));
        const {control} = fitRawTargets(
          graph,
          2,
          [targetWords(0, 0), left],
          [targetWords(0, 0), right],
          {huberThreshold: 10}
        );
        expect.soft(control[1]).toBe(RIG_CALIBRATION_STATUS.numericalFailure);
        expect.soft(control[3]).toBe(0);
      }
    } finally {
      destroy();
    }
  });

  function targetWords(angle: number, position: number) {
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    return Float32Array.of(cosine, -sine, 0, position, sine, cosine, 0, 0, 0, 0, 1, 0, 1);
  }

  function fitRawTargets(
    graph: ReturnType<typeof makeViews>['graph'],
    cameraCount: number,
    left: Float32Array[],
    right: Float32Array[],
    settings: GPURigExtrinsicCalibrationParameters
  ) {
    const getKernel = (suffix: string) => getWGSLKernelNodeRecord(graph, `fixture-rig-${suffix}`)!;
    const valid = Uint32Array.of(1);
    const edges = new Uint32Array(11 * left.length).fill(0xdeadbeef);
    for (const [index, words] of left.entries()) {
      runKernel(getKernel(`edge-${index}-target-pose`), words, right[index], valid, valid, edges);
    }
    const parameters = getGPURigExtrinsicCalibrationParameterValues(settings);
    const poses = new Float32Array(7 * cameraCount);
    const control = new Uint32Array(6);
    runKernel(getKernel('seed'), edges, poses, control, parameters, new Uint32Array(3));
    for (let iteration = 0; iteration < 32 && !control[1] && !control[3]; iteration++) {
      runKernel(getKernel('refine-0'), edges, poses, control, parameters);
    }
    return {edges, poses, control};
  }
});
