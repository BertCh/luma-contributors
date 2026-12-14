// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getGPUSkylineCameraPoseParameterValues,
  GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH,
  GPUSkylineCameraPose,
  polishSkylineCameraPose,
  type GPUSkylineCameraPoseProps
} from '../../../src/gpu-terrain/skyline-camera-pose/index';
import {
  createSkylineColumnEvaluator,
  toSkylineCameraState
} from '../../../src/gpu-terrain/skyline-camera-pose/skyline-camera-model';
import {SKYLINE_PARAMETER_SLOTS} from '../../../src/gpu-terrain/skyline-camera-pose/skyline-camera-pose-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {getRasterPipelines} from '../../gpu-raster/raster-pipeline-count';
import {
  createHorizonEndpointFixture,
  createInvertedSkylineFixture,
  createNarrowFieldOfViewFixture,
  createNorthSeamFixture,
  createOffAxisSkylineFixture,
  createRepeatingSkylineFixture,
  createRepeatingSkylineGridFixture,
  createSkylineFixture,
  createSteepSegmentFixture,
  renderSkylineRows,
  scoreSkylineGridOnCPU
} from './skyline-camera-pose-oracle';

function createProps() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUSkylineCameraPoseProps = {
    device,
    grid: {yawCount: 13, pitchCount: 3, rollCount: 3, fieldOfViewCount: 3},
    skylineRows: view('skyline', 'float32', 129),
    horizonAngles: view('horizon', 'float32', 36),
    azimuthCount: 36,
    parameters: view('parameters', 'float32', GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH),
    maximumCandidates: 4,
    output: {
      yawCosts: view('yaw-costs', 'float32', 13),
      scores: view('scores', 'float32', 351),
      candidates: {
        ids: view('ids', 'uint32', 3),
        status: {
          count: view('count', 'uint32', 1),
          requiredCount: view('required', 'uint32', 1),
          overflow: view('overflow', 'uint32', 1)
        }
      }
    }
  };
  return {device, graph, props, view};
}

it('rejects invalid grid dimensions, formats, shapes, status destinations and aliases at construction', () => {
  const {props, view} = createProps();
  const {output} = props;
  const {candidates} = output;
  const {status} = candidates;
  const refusal = (changes: Partial<GPUSkylineCameraPoseProps>, message: string) =>
    expect(() => new GPUSkylineCameraPose({...props, ...changes})).toThrow(
      `skyline-camera-pose ${message}`
    );
  for (const name of ['yawCount', 'pitchCount', 'rollCount', 'fieldOfViewCount'] as const) {
    refusal({grid: {...props.grid, [name]: 0}}, `grid.${name} must be an integer in [1, 16777216]`);
  }
  refusal(
    {grid: {...props.grid, yawCount: 16777216, pitchCount: 16777216}},
    'grid cell count must be at most 4294967295'
  );
  refusal({maximumCandidates: 352}, 'maximumCandidates must be an integer in [1, 351]');
  refusal(
    {skylineRows: view('short-skyline', 'float32', 3)},
    'skylineRows length must be an integer in [4, 16777216]'
  );
  refusal(
    {skylineRows: candidates.ids as unknown as GraphDataView<'float32'>},
    'skylineRows must be packed, uint32-aligned float32 GPU data'
  );
  refusal(
    {horizonAngles: candidates.ids as unknown as GraphDataView<'float32'>},
    'horizonAngles must be packed, uint32-aligned float32 GPU data'
  );
  refusal(
    {horizonAngles: view('short-horizon', 'float32', 1)},
    'horizonAngles length must be an integer in [2, 36]'
  );
  refusal({azimuthCount: 1}, 'azimuthCount must be an integer in [2, 16777216]');
  refusal({parameters: output.yawCosts}, 'parameters must have 12 rows');
  refusal({output: {...output, yawCosts: props.parameters}}, 'output.yawCosts must have 13 rows');
  refusal({output: {...output, scores: output.yawCosts}}, 'output.scores must have 351 rows');
  refusal(
    {output: {...output, candidates: {...candidates, ids: view('oversized-ids', 'uint32', 352)}}},
    'output.candidates.ids length must be an integer in [1, 351]'
  );
  refusal(
    {output: {...output, candidates: {...candidates, status: {...status, count: candidates.ids}}}},
    'output.candidates.status.count must contain one uint32 row'
  );
  refusal(
    {
      output: {
        ...output,
        candidates: {
          ...candidates,
          status: {...status, requiredCount: undefined as unknown as typeof status.requiredCount}
        }
      }
    },
    'output.candidates.status.requiredCount must be one packed view'
  );
  const unsupported = {...status, approximation: status.count};
  refusal(
    {output: {...output, candidates: {...candidates, status: unsupported}}},
    'output.candidates.status.approximation is unsupported'
  );
  refusal(
    {output: {...output, candidates: {...candidates, status: {...status, overflow: status.count}}}},
    'output.candidates.status.count'
  );
  refusal({horizonAngles: output.yawCosts}, 'outputs must not share buffers with inputs');
});

it('refuses score scratch beyond the device storage and buffer limits before declaring graph nodes', () => {
  const {props, device} = createProps();
  const limits = {...device.limits};
  Object.defineProperty(device, 'limits', {value: {...limits, maxStorageBufferBindingSize: 4096}});
  expect(() => new GPUSkylineCameraPose(props)).toThrow(
    'skyline-camera-pose grid × skylineRows score scratch needs 12636 bytes in one binding (limit 4096)'
  );
  Object.defineProperty(device, 'limits', {value: {...limits, maxBufferSize: 4096}});
  expect(() => new GPUSkylineCameraPose(props)).toThrow(
    'skyline-camera-pose grid × skylineRows score scratch bytes must be at most 4096'
  );
});

it('checks the aligned range of an observer window at construction', () => {
  const {props, device, graph, view} = createProps();
  const limits = {...device.limits};
  Object.defineProperty(device, 'limits', {
    value: {...limits, maxStorageBufferBindingSize: 540}
  });
  const profile = view('observer-profiles', 'float32', 136);
  const horizonAngles = graph.createDataView(profile.buffer, {
    format: 'float32',
    length: 128,
    byteOffset: 32
  });
  const input = {
    ...props,
    grid: {yawCount: 1, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1},
    azimuthCount: 128,
    horizonAngles,
    maximumCandidates: 1,
    output: {
      yawCosts: view('single-yaw', 'float32', 1),
      candidates: {...props.output.candidates, ids: view('single-id', 'uint32', 1)}
    }
  };
  // The 512-byte logical slice fits, but the storage binding also includes its 32-byte prefix.
  expect(() => new GPUSkylineCameraPose(input)).toThrow(
    'skyline-camera-pose horizonAngles needs 544 bytes in one binding (limit 540)'
  );
  Object.defineProperty(device, 'limits', {value: limits});
  expect(new GPUSkylineCameraPose(input).getCommandNodes(graph).length).toBeGreaterThan(0);
});

it('snapshots graph topology, emits tiled WGSL reductions, and bounds its sort node count', () => {
  const {props, graph, view} = createProps();
  const contributor = new GPUSkylineCameraPose(props);
  props.grid.yawCount = 2;
  props.maximumCandidates = 1;
  props.output.candidates.status.count = view('replacement-count', 'uint32', 1);
  props.output.scores = undefined;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const pipelines = getRasterPipelines(nodes);
  expect(pipelines.length).toBeGreaterThan(5);
  for (const pipeline of pipelines)
    expect(() => new WgslReflect(pipeline.source), pipeline.id).not.toThrow();
  const score = pipelines.find(pipeline => pipeline.id.includes('score-columns'));
  const merge = pipelines.find(pipeline => pipeline.id.includes('merge-tiles'));
  const rank = pipelines.find(pipeline => pipeline.id.includes('rank-grid'));
  const publish = pipelines.find(pipeline => pipeline.id.includes('publish-shortlist'));
  expect(score?.source).toContain('workgroupBarrier()');
  expect(score?.source).toContain('guardedAtan2');
  expect(score?.key).toContain('["YAW_COUNT",13]');
  expect(merge?.key).toContain('["INPUT_TILE_COUNT",3]');
  expect(rank?.source).toContain('atomicMin(&yawKeys');
  expect(rank?.source).toContain('scores[scoresOffset + index]');
  expect(publish?.key).toContain('["INVOCATION_COUNT",4]');
  expect(
    nodes
      .find(node => node.id.includes('publish-shortlist'))
      ?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === props.output.candidates.status.count
      )
  ).toBe(false);
  const unrelatedGraph = new GPUCommandGraph(graph.device);
  expect(() => contributor.getCommandNodes(unrelatedGraph)).toThrow(
    'skyline-camera-pose views must belong to the target graph'
  );
});

it('packs only representable camera grids and overlap settings', () => {
  const grid = {yawCount: 2, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const settings = {
    yaw: {start: 355, step: 10},
    pitch: {start: 0, step: 0},
    roll: {start: 0, step: 0},
    horizontalFieldOfView: {start: 30, step: 0},
    imageHeight: 24
  };
  expect(Array.from(getGPUSkylineCameraPoseParameterValues(grid, settings))).toEqual([
    355, 10, 0, 0, 0, 0, 30, 0, 24, 4, 0.5, 0
  ]);
  expect(
    getGPUSkylineCameraPoseParameterValues(grid, {...settings, firstAzimuthIndex: 35}, 36)[11]
  ).toBe(35);
  for (const firstAzimuthIndex of [-1, 0.5, 36]) {
    expect(() =>
      getGPUSkylineCameraPoseParameterValues(grid, {...settings, firstAzimuthIndex}, 36)
    ).toThrow('skyline-camera-pose firstAzimuthIndex must be an integer in [0, 35]');
  }
  for (const [changes, message] of [
    [{yaw: {start: 355, step: 360}}, 'yaw must have a start'],
    [{pitch: {start: -90, step: 0}}, 'pitch must have a start'],
    [{roll: {start: 0, step: 1}}, 'roll must have a start'],
    [{horizontalFieldOfView: {start: 180, step: 0}}, 'horizontalFieldOfView must have a start'],
    [{imageHeight: 2.25}, 'imageHeight must be an integer'],
    [{truncationPixels: 0}, 'truncationPixels must be in (0, 16777216]'],
    [{minimumOverlap: 1.1}, 'minimumOverlap must be a finite number']
  ] as const) {
    expect(() => getGPUSkylineCameraPoseParameterValues(grid, {...settings, ...changes})).toThrow(
      `skyline-camera-pose ${message}`
    );
  }
});

it('orders zero and clipped costs, and exposes unobservable yaw on a flat horizon', () => {
  const grid = {yawCount: 2, pitchCount: 2, rollCount: 1, fieldOfViewCount: 1};
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    yaw: {start: 0, step: 90},
    pitch: {start: 0, step: 35},
    roll: {start: 0, step: 0},
    horizontalFieldOfView: {start: 30, step: 0},
    imageHeight: 20
  });
  const input = {
    grid,
    parameters,
    skylineRows: new Float32Array(5).fill(10),
    horizonAngles: new Float32Array(4),
    azimuthCount: 4
  };
  const oracle = scoreSkylineGridOnCPU(input, 4);
  expect(Array.from(oracle.scores)).toEqual([0, 0, 4, 4]);
  expect(Array.from(oracle.ids)).toEqual([0, 1, 2, 3]);
  const result = polishSkylineCameraPose({
    ...input,
    yawCosts: oracle.yawCosts,
    candidates: {ids: oracle.ids, count: 1, overflow: 1}
  });
  expect(result.pose?.yaw).toBe(0);
  expect(result.confidence).toMatchObject({
    score: 0,
    peakToSidelobeRatio: NaN,
    modeRatio: 0,
    covariance: null
  });
  expect(result.status.candidateOverflow).toBe(1);
});

it('matches centered finite differences for all four analytic derivatives', () => {
  const fixture = createSkylineFixture();
  const model = {width: fixture.skylineRows.length, height: 87, ...fixture, firstAzimuthIndex: 0};
  const state = toSkylineCameraState(fixture.truth, model.width);
  const jacobian = new Float64Array(4);
  const row = fixture.skylineRows[39] + 1;
  createSkylineColumnEvaluator(state, model)(39, row, jacobian);
  for (let parameter = 0; parameter < 4; parameter++) {
    const lower = state.slice();
    const upper = state.slice();
    lower[parameter] -= 1e-6;
    upper[parameter] += 1e-6;
    const derivative =
      (createSkylineColumnEvaluator(upper, model)(39, row, undefined) -
        createSkylineColumnEvaluator(lower, model)(39, row, undefined)) /
      2e-6;
    expect(Number.isFinite(jacobian[parameter])).toBe(true);
    expect(jacobian[parameter]).toBeCloseTo(derivative, 5);
  }
});

it('recovers all four angles from a noisy and partly occluded skyline', () => {
  const fixture = createSkylineFixture();
  const oracle = scoreSkylineGridOnCPU(fixture, 4);
  const input = {
    ...fixture,
    yawCosts: oracle.yawCosts,
    candidates: {ids: oracle.ids, count: 4, overflow: 0}
  };
  const coarse = polishSkylineCameraPose({...input, maximumIterations: 0});
  expect(coarse.status).toMatchObject({iterationCount: 0, converged: 0, iterationLimitReached: 1});
  expect(coarse.pose).not.toBeNull();
  expect(
    Math.abs(coarse.pose!.horizontalFieldOfView - fixture.truth.horizontalFieldOfView)
  ).toBeGreaterThan(1);
  const result = polishSkylineCameraPose({...input, maximumIterations: 96});
  expect(result.pose).not.toBeNull();
  for (const name of ['yaw', 'pitch', 'roll', 'horizontalFieldOfView'] as const) {
    expect(Math.abs(result.pose![name] - fixture.truth[name]), name).toBeLessThan(0.18);
  }
  expect(result.confidence.inlierFraction).toBeGreaterThan(0.8);
  expect(result.confidence.inlierFraction).toBeLessThan(0.9);
  expect(result.confidence.covariance?.length).toBe(16);
  expect(result.confidence.covariance?.every(Number.isFinite)).toBe(true);
  expect(result.confidence.score).toBeGreaterThan(0.05);
  expect(result.status.iterationCount).toBeLessThanOrEqual(96);
  expect(result.status).toMatchObject({converged: 1, iterationLimitReached: 0});
  const flatSidelobes = polishSkylineCameraPose({
    ...input,
    yawCosts: oracle.yawCosts.slice().fill(4),
    maximumIterations: 96
  });
  expect(flatSidelobes.pose).toEqual(result.pose);
  expect(flatSidelobes.confidence).toMatchObject({
    peakToSidelobeRatio: NaN,
    modeRatio: result.confidence.modeRatio,
    score: 0
  });
  const one = polishSkylineCameraPose({...input, maximumIterations: 1});
  expect(one.status).toMatchObject({iterationCount: 1, converged: 0, iterationLimitReached: 1});
  expect(one.pose).not.toBeNull();
  expect(() => polishSkylineCameraPose({...input, maximumIterations: -1})).toThrow(
    'skyline-camera-pose maximumIterations'
  );
  expect(() =>
    polishSkylineCameraPose({...input, candidates: {...input.candidates, count: 5}})
  ).toThrow('skyline-camera-pose candidates.count');
  expect(() =>
    polishSkylineCameraPose({
      ...input,
      candidates: {...input.candidates, ids: Uint32Array.of(0xffffffff), count: 1}
    })
  ).toThrow('skyline-camera-pose candidates.ids[0]');
});

it('returns no pose for an empty shortlist or when the supplied skyline has no usable rows', () => {
  const fixture = createSkylineFixture();
  const oracle = scoreSkylineGridOnCPU(fixture, 1);
  const input = {
    ...fixture,
    yawCosts: oracle.yawCosts,
    candidates: {ids: oracle.ids, count: 1, overflow: 0}
  };
  const empty = polishSkylineCameraPose({...input, candidates: {...input.candidates, count: 0}});
  const noRows = polishSkylineCameraPose({
    ...input,
    skylineRows: fixture.skylineRows.slice().fill(NaN)
  });
  expect(empty).toEqual(noRows);
  expect(empty).toMatchObject({
    pose: null,
    confidence: {score: 0, inlierFraction: 0, covariance: null},
    status: {iterationCount: 0, converged: 0, iterationLimitReached: 0, candidateOverflow: 0}
  });
});

it('keeps the true 60-degree seed ahead of a level horizon at a one-degree field of view', () => {
  const fixture = createNarrowFieldOfViewFixture();
  const result = scoreSkylineGridOnCPU(fixture, 1);
  expect(fixture.skylineRows.every(row => Number.isFinite(row) && Math.abs(row - 50) <= 15)).toBe(
    true
  );
  // Under angular loss the wrong yaw can keep all errors below the true pose's 0.2° cost.
  expect((Math.atan(15 / (100 / Math.tan(Math.PI / 360))) * 180) / Math.PI).toBeLessThan(0.2);
  expect(Array.from(result.ids)).toEqual([2]);
  expect(result.scores[2]).toBeCloseTo(0.8, 2);
  expect(result.scores[1]).toBeGreaterThan(4);
});

it('publishes no fitted pose when DEM coverage exists but no rows support Tukey refinement', () => {
  const grid = {yawCount: 1, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    yaw: {start: 0, step: 0},
    pitch: {start: 89, step: 0},
    roll: {start: 0, step: 0},
    horizontalFieldOfView: {start: 1, step: 0},
    imageHeight: 20
  });
  const fixture = {
    grid,
    parameters,
    skylineRows: new Float32Array(5).fill(10),
    horizonAngles: new Float32Array(36).fill(89.75),
    azimuthCount: 36
  };
  const oracle = scoreSkylineGridOnCPU(fixture, 1);
  expect(oracle.ids).toEqual(Uint32Array.of(0));
  const result = polishSkylineCameraPose({
    ...fixture,
    yawCosts: oracle.yawCosts,
    candidates: {ids: oracle.ids, count: 1, overflow: 0},
    residualScalePixels: 0.01
  });
  expect(result.pose).toBeNull();
  expect(result.confidence).toMatchObject({inlierFraction: 0, score: 0, covariance: null});
  expect(result.status.iterationCount).toBeGreaterThan(0);
  expect(result.status).toMatchObject({converged: 0, iterationLimitReached: 0});
});

it('matches the hand-computed north-seam cost for the zero- and full-turn grid samples', () => {
  for (const validYaw of [0, 1]) {
    const fixture = createNorthSeamFixture(validYaw * 180);
    const result = scoreSkylineGridOnCPU(fixture, 1);
    expect(result.ids).toEqual(Uint32Array.of(validYaw));
    expect(Math.abs(result.scores[validYaw] - fixture.expectedCost)).toBeLessThan(0.01);
    expect(result.scores[1 - validYaw]).toBeNaN();
  }
});

it('detects equally supported refined yaw modes despite unequal coarse scores', () => {
  const fixture = createRepeatingSkylineFixture();
  const oracle = scoreSkylineGridOnCPU(fixture, 2);
  expect(oracle.scores[1] - oracle.scores[0]).toBeGreaterThan(0.15);
  const initial = {...fixture, yawCosts: oracle.yawCosts, maximumIterations: 48};
  const refine = (ids: Uint32Array) =>
    polishSkylineCameraPose({
      ...initial,
      candidates: {ids, count: ids.length, overflow: 0}
    });
  expect(refine(Uint32Array.of(0)).pose?.yaw).toBeCloseTo(12, 2);
  expect(refine(Uint32Array.of(1)).pose?.yaw).toBeCloseTo(192, 2);
  expect(refine(Uint32Array.of(0, 0)).confidence.modeRatio).toBe(0);
  const both = refine(oracle.ids);
  expect(both.confidence.modeRatio).toBeCloseTo(1, 5);
  expect(both.confidence.score).toBeLessThan(1e-5);
  expect(both.status).toMatchObject({converged: 1, iterationLimitReached: 0});
});

it('keeps advancing a slow seed after the other seed converges', () => {
  const fixture = createRepeatingSkylineFixture(184);
  const oracle = scoreSkylineGridOnCPU(fixture, 2);
  const polish = (ids: Uint32Array, maximumIterations: number) =>
    polishSkylineCameraPose({
      ...fixture,
      yawCosts: oracle.yawCosts,
      maximumIterations,
      candidates: {ids, count: ids.length, overflow: 0}
    });
  const slow = polish(Uint32Array.of(1), 6);
  const quick = polish(Uint32Array.of(0), 6);
  expect(slow.status).toMatchObject({iterationCount: 6, iterationLimitReached: 1});
  expect(quick.status.converged).toBe(1);
  expect(quick.status.iterationCount).toBeLessThan(6);
  const both = polish(oracle.ids, 12);
  expect(both.status.iterationCount).toBeGreaterThan(6 + quick.status.iterationCount);
  expect(both.status.iterationCount).toBeLessThanOrEqual(12);
  expect(both.status).toMatchObject({converged: 1, iterationLimitReached: 0});
  expect(both.confidence.modeRatio).toBeCloseTo(1, 5);
});

it('keeps covariance comparable when each source noise sample is repeated across eight columns', () => {
  const fixture = createSkylineFixture();
  const sourceWidth = 161;
  const sourceHeight = 103;
  const errors = Float64Array.from(
    {length: sourceWidth},
    (_, column) => 0.45 * Math.sin((column + 1) ** 2 * 1.137)
  );
  const grid = {yawCount: 1, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const refine = (factor: number, omitAlternatingColumns = false) => {
    const imageHeight = sourceHeight * factor;
    const rows = renderSkylineRows(
      fixture.truth,
      sourceWidth * factor,
      imageHeight,
      fixture.horizonAngles
    );
    for (let column = 0; column < rows.length; column++) {
      rows[column] += factor * errors[Math.floor(column / factor)];
      if (omitAlternatingColumns && column % 2) rows[column] = NaN;
    }
    const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
      imageHeight,
      yaw: {start: fixture.truth.yaw, step: 0},
      pitch: {start: fixture.truth.pitch, step: 0},
      roll: {start: fixture.truth.roll, step: 0},
      horizontalFieldOfView: {start: fixture.truth.horizontalFieldOfView, step: 0}
    });
    return polishSkylineCameraPose({
      ...fixture,
      grid,
      parameters,
      skylineRows: rows,
      yawCosts: Float32Array.of(0),
      candidates: {ids: Uint32Array.of(0), count: 1, overflow: 0},
      residualScalePixels: factor,
      maximumIterations: 40
    });
  };
  const original = refine(1);
  const duplicated = refine(8);
  const alternating = refine(8, true);
  expect(original.status.converged).toBe(1);
  expect(duplicated.status.converged).toBe(1);
  expect(alternating.status.converged).toBe(1);
  expect(original.confidence.covariance).not.toBeNull();
  expect(duplicated.confidence.covariance).not.toBeNull();
  expect(alternating.confidence.covariance).not.toBeNull();
  for (const diagonal of [0, 5, 10, 15]) {
    expect(original.confidence.covariance![diagonal]).toBeGreaterThan(0);
    const ratio =
      duplicated.confidence.covariance![diagonal] / original.confidence.covariance![diagonal];
    expect(ratio).toBeGreaterThan(0.55);
    expect(ratio).toBeLessThan(1.5);
    const alternatingRatio =
      alternating.confidence.covariance![diagonal] / duplicated.confidence.covariance![diagonal];
    expect(alternatingRatio).toBeGreaterThan(0.85);
    expect(alternatingRatio).toBeLessThan(1.2);
  }
});

it('withholds PSR for a single sidelobe and for a clipped plateau, and measures a varying profile', () => {
  const fixture = createSkylineFixture();
  const oracle = scoreSkylineGridOnCPU(fixture, 1);
  const winnerYaw = oracle.ids[0] % fixture.grid.yawCount;
  const makeCosts = (sidelobes: number[]) => {
    const yawCosts = new Float32Array(fixture.grid.yawCount).fill(NaN);
    yawCosts[winnerYaw] = 0;
    yawCosts.set(sidelobes, 0); // First yaws are more than eight degrees from the winning seed.
    return yawCosts;
  };
  for (const [sidelobes, expected] of [
    [[4], NaN],
    [[4, 4, 4], NaN],
    [[2, 4], 3]
  ] as const) {
    const result = polishSkylineCameraPose({
      ...fixture,
      yawCosts: makeCosts([...sidelobes]),
      candidates: {ids: oracle.ids, count: 1, overflow: 0},
      maximumIterations: 64
    });
    expect(result.status.converged).toBe(1);
    expect(result.confidence.peakToSidelobeRatio).toBe(expected);
    if (Number.isNaN(expected)) expect(result.confidence.score).toBe(0);
  }
});

it('selects the forward-projected skyline over an extrapolation across many steep DEM segments', () => {
  const fixture = createSteepSegmentFixture();
  expect(
    fixture.wrongRows.every((row, column) => Math.abs(row - fixture.skylineRows[column]) > 4)
  ).toBe(true);
  const oracle = scoreSkylineGridOnCPU(fixture, 1);
  expect(oracle.ids).toEqual(Uint32Array.of(0));
  expect(oracle.scores[0]).toBeCloseTo(0.8, 3);
  expect(oracle.scores[1]).toBe(4);

  const model = {width: fixture.skylineRows.length, height: 200, ...fixture, firstAzimuthIndex: 0};
  const evaluate = createSkylineColumnEvaluator(
    toSkylineCameraState({...fixture.truth, yaw: 180}, model.width),
    model,
    4
  );
  const wrongCost =
    fixture.skylineRows.reduce((sum, row, column) => {
      const residual = evaluate(column, row, undefined);
      return sum + (Number.isFinite(residual) ? Math.min(Math.abs(residual), 4) : 4);
    }, 0) / model.width;
  expect(wrongCost).toBe(4);
});

it('rejects an inverted camera tracing the same skyline with the sky below it', () => {
  const fixture = createInvertedSkylineFixture();
  const oracle = scoreSkylineGridOnCPU(fixture, 1);
  expect(oracle.ids).toEqual(Uint32Array.of(3));
  expect(oracle.scores[0]).toBeNaN();
  const result = polishSkylineCameraPose({
    ...fixture,
    yawCosts: oracle.yawCosts,
    candidates: {ids: Uint32Array.of(0), count: 1, overflow: 0}
  });
  expect(result.pose).toBeNull();
});

it('uses the incoming segment at an exact window endpoint and before nodata', () => {
  const fixture = createHorizonEndpointFixture(7, 1, 1, 5);
  for (const horizonAngles of [fixture.horizonAngles, Float32Array.of(0, 0, -90)]) {
    const input = {...fixture, horizonAngles};
    const oracle = scoreSkylineGridOnCPU(input, 1);
    expect(oracle.scores).toEqual(Float32Array.of(0));
    const result = polishSkylineCameraPose({
      ...input,
      yawCosts: oracle.yawCosts,
      candidates: {ids: Uint32Array.of(0), count: 1, overflow: 0}
    });
    expect(result.pose?.yaw).toBe(0);
    expect(result.confidence.inlierFraction).toBe(1);
  }
});

it('requires five out of six columns to satisfy the actual packed overlap threshold', () => {
  const overlap = 0.8333333730697632;
  expect(5 / 6).toBeLessThan(overlap);
  expect(Math.fround(6 * overlap)).toBe(5);
  for (const [threshold, accepted] of [
    [Math.fround(5 / 6), true],
    [overlap, false]
  ] as const) {
    const fixture = createHorizonEndpointFixture(7, threshold, 0, 6);
    expect(scoreSkylineGridOnCPU(fixture, 1).ids.length).toBe(Number(accepted));
    const result = polishSkylineCameraPose({
      ...fixture,
      yawCosts: Float32Array.of(0),
      candidates: {ids: Uint32Array.of(0), count: 1, overflow: 0}
    });
    expect(result.pose !== null).toBe(accepted);
  }
});

it('recovers a narrow-field pitch from Huber residuals larger than the image height', () => {
  const width = 201;
  const height = 80;
  const truth = {yaw: 12, pitch: 2, roll: 0, horizontalFieldOfView: 1};
  const azimuthCount = 14400;
  const horizonAngles = Float32Array.from(
    {length: azimuthCount},
    (_, index) => 2 + 0.04 * Math.cos(index * 0.41) + 0.035 * Math.sin(index * 0.28)
  );
  const skylineRows = renderSkylineRows(truth, width, height, horizonAngles);
  expect(skylineRows.every(row => row >= 0 && row < height)).toBe(true);
  const grid = {yawCount: 1, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    imageHeight: height,
    yaw: {start: truth.yaw, step: 0},
    pitch: {start: truth.pitch + 1, step: 0},
    roll: {start: truth.roll, step: 0},
    horizontalFieldOfView: {start: truth.horizontalFieldOfView, step: 0}
  });
  const evaluate = createSkylineColumnEvaluator(
    toSkylineCameraState({...truth, pitch: truth.pitch + 1}, width),
    {width, height, horizonAngles, azimuthCount, firstAzimuthIndex: 0}
  );
  expect(skylineRows.every((row, column) => evaluate(column, row, undefined) > height)).toBe(true);
  const result = polishSkylineCameraPose({
    grid,
    parameters,
    skylineRows,
    horizonAngles,
    azimuthCount,
    yawCosts: Float32Array.of(0),
    candidates: {ids: Uint32Array.of(0), count: 1, overflow: 0}
  });
  expect(result.status.converged).toBe(1);
  expect(result.pose?.pitch).toBeCloseTo(truth.pitch, 4);
});

it('refines both yaw minima even when the ranked cells come from one yaw', () => {
  const input = createRepeatingSkylineGridFixture();
  const {grid} = input;
  const oracle = scoreSkylineGridOnCPU(input, 2);
  expect(Array.from(oracle.ids, index => index % grid.yawCount)).toEqual([0, 0]);
  const result = polishSkylineCameraPose({
    ...input,
    yawCosts: oracle.yawCosts,
    yawBestIds: oracle.yawBestIds,
    candidates: {ids: oracle.ids, count: 2, overflow: 0}
  });
  expect(result.status).toMatchObject({
    converged: 1,
    iterationLimitReached: 0,
    candidateOverflow: 0
  });
  expect(result.confidence.modeRatio).toBeCloseTo(1, 5);
  expect(result.confidence.score).toBeLessThan(1e-5);
});

it('withholds ambiguity while an unfinished competitor can still match the winning fit', () => {
  const fixture = createRepeatingSkylineFixture();
  const oracle = scoreSkylineGridOnCPU(fixture, 2);
  const input = {
    ...fixture,
    yawCosts: oracle.yawCosts,
    candidates: {ids: oracle.ids, count: 2, overflow: 0}
  };
  const incumbent = polishSkylineCameraPose({
    ...input,
    candidates: {...input.candidates, count: 1},
    maximumIterations: 3
  });
  expect(incumbent.status.converged).toBe(1);
  const provisional = polishSkylineCameraPose({...input, maximumIterations: 5});
  expect(provisional.pose).not.toBeNull();
  expect(provisional.status).toMatchObject({converged: 0, iterationLimitReached: 1});
  expect(provisional.confidence.modeRatio).toBeNaN();
  expect(provisional.confidence.score).toBe(0);
  const complete = polishSkylineCameraPose(input);
  expect(complete.status.converged).toBe(1);
  expect(complete.confidence.modeRatio).toBeCloseTo(1, 5);
});

it('allows disjoint output words across dispatches and rejects co-bound shortlist aliases', () => {
  const {props, graph, view} = createProps();
  const packed = view('packed-scores-and-yaws', 'float32', 2);
  const slice = (byteOffset: number) =>
    graph.createDataView(packed.buffer, {format: 'float32', length: 1, byteOffset});
  const input = {
    ...props,
    maximumCandidates: 1,
    grid: {yawCount: 1, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1},
    output: {
      ...props.output,
      scores: slice(0),
      yawCosts: slice(4),
      candidates: {...props.output.candidates, ids: view('one-id', 'uint32', 1)}
    }
  };
  expect(new GPUSkylineCameraPose(input).getCommandNodes(graph).length).toBeGreaterThan(0);
  expect(
    () => new GPUSkylineCameraPose({...input, output: {...input.output, yawCosts: slice(0)}})
  ).toThrow('logical byte ranges must not overlap');
  const shortlist = view('packed-shortlist', 'uint32', 2);
  const statusWord = (byteOffset: number) =>
    graph.createDataView(shortlist.buffer, {format: 'uint32', length: 1, byteOffset});
  expect(
    () =>
      new GPUSkylineCameraPose({
        ...input,
        output: {
          ...input.output,
          candidates: {
            ids: statusWord(0),
            status: {...input.output.candidates.status, count: statusWord(4)}
          }
        }
      })
  ).toThrow('aligned binding byte ranges must not overlap');
});

it('preserves the independently calculated level rows in the high-density off-axis fixture', () => {
  const fixture = createOffAxisSkylineFixture();
  const {props, graph} = createProps();
  const contributor = new GPUSkylineCameraPose({...props, azimuthCount: fixture.azimuthCount});
  const shader = getRasterPipelines(contributor.getCommandNodes(graph)).find(pipeline =>
    pipeline.id.includes('score-columns')
  );
  expect(shader?.source).toContain('mul_fp64(camera.preciseBinRadians');
  expect(() => new WgslReflect(shader!.source)).not.toThrow();
  expect(fixture.bins[0]).toBeCloseTo(2525095.8244145, 5);
  expect(scoreSkylineGridOnCPU(fixture, 1).scores[0]).toBeLessThan(1e-4);
  const settings = fixture.parameters.slice();
  settings[SKYLINE_PARAMETER_SLOTS.firstAzimuthIndex] = fixture.azimuthCount;
  expect(() =>
    polishSkylineCameraPose({
      ...fixture,
      parameters: settings,
      yawCosts: Float32Array.of(0),
      candidates: {ids: Uint32Array.of(0), count: 1, overflow: 0}
    })
  ).toThrow('firstAzimuthIndex must be an integer');
});

it('finds a nearby projected crossing after the local estimate leaves its segment', () => {
  const width = 200;
  const height = 200;
  const azimuthCount = 720;
  const horizonAngles = new Float32Array(azimuthCount).fill(2);
  const pose = {yaw: 0, pitch: 0, roll: 30, horizontalFieldOfView: 60};
  const projected = renderSkylineRows(pose, width, height, horizonAngles);
  const evaluate = createSkylineColumnEvaluator(
    toSkylineCameraState(pose, width),
    {
      width,
      height,
      horizonAngles,
      azimuthCount,
      firstAzimuthIndex: 0
    },
    4
  );
  // This column's azimuth at the observed row belongs to a different half-degree segment.
  const column = 99;
  expect(evaluate(column, projected[column] + 3.5, undefined)).toBeCloseTo(-3.5, 3);
});
