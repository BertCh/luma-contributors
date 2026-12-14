// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SEGMENT_WORKGROUP_SIZE} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  POSE_MODEL_WGSL,
  POSE_MODEL_WORDS,
  POSE_PARAMETERS_WGSL,
  POSE_SCORE_WGSL,
  POSE_STATE_WORDS,
  POSE_STATISTIC_MAX_WGSL,
  POSE_STATISTIC_SUM_WGSL,
  POSE_SUM_WGSL,
  getPoseCorrespondenceWGSL,
  getPoseStorageWGSL
} from './absolute-pose-consensus-kernels';
import {
  ABSOLUTE_POSE_TRANSFORM_LENGTH,
  ABSOLUTE_POSE_WORKGROUP_SIZE,
  POSE_STATISTIC_COUNT,
  getAbsolutePoseModeCode,
  getPoseLocalIterationBudget
} from './absolute-pose-consensus-parameters';
import {getAbsolutePoseMinimalWGSL} from './absolute-pose-minimal-kernels';
import {
  POSE_CAMERA_DEPTH_STATISTIC_WGSL,
  POSE_CAMERA_PROPOSAL_WGSL,
  POSE_CAMERA_STATISTIC_WGSL,
  POSE_READ_SCALE_WGSL,
  POSE_RIGID_CENTER_STATISTIC_WGSL,
  POSE_RIGID_COVARIANCE_STATISTIC_WGSL,
  POSE_RIGID_PROPOSAL_WGSL
} from './absolute-pose-refinement-kernels';
import type {GPUAbsolutePoseConsensus} from './gpu-absolute-pose-consensus';

const OPERATION = 'GPUAbsolutePoseConsensus';
const WORKGROUP_SIZE = ABSOLUTE_POSE_WORKGROUP_SIZE;
const TRIAL_SCORE_WORDS = 5;

export function getAbsolutePoseConsensusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUAbsolutePoseConsensus
): GPUCommandNode<Parameters>[] {
  const {
    id,
    props,
    hypothesisSlotCount: slotCount,
    hypothesisBatchSize,
    correspondenceTileCount: tileCount,
    maximumIterations
  } = contributor;
  const {source, target, mode, hypothesisCount, mask, output} = props;
  const rowCount = source.length;
  const rigid = mode === 'rigid';
  const statisticCount = rigid ? 9 : POSE_STATISTIC_COUNT;
  const batchSize = hypothesisBatchSize;
  const slotsPerSample = mode === 'p3p' ? 4 : 1;
  const batchCount = Math.ceil(hypothesisCount / batchSize);
  const batchSlotCount = batchSize * slotsPerSample;
  const localBudget = getPoseLocalIterationBudget(maximumIterations);
  const localPerBatch = Math.ceil(localBudget / batchCount);
  const statisticTileCount = Math.ceil(rowCount / SEGMENT_WORKGROUP_SIZE);
  const sampleSize = mode === 'dlt' ? 6 : 3;
  const nodes: GPUCommandNode<Parameters>[] = [];

  const common = /* wgsl */ `
const ROW_COUNT = ${rowCount}u;
const SAMPLE_SIZE = ${sampleSize}u;
const MODE = ${getAbsolutePoseModeCode(mode)}u;
const TILE_COUNT = ${tileCount}u;
${POSE_MODEL_WGSL}`;
  const correspondence = `${POSE_PARAMETERS_WGSL}
${getPoseCorrespondenceWGSL(mode === 'rigid' ? 3 : 2, Boolean(mask))}`;
  const inputBindings = [
    getWGSLKernelBinding('sourcePoints', source),
    getWGSLKernelBinding('targetPoints', target),
    getWGSLKernelBinding('parameters', props.parameters),
    ...(mask ? [getWGSLKernelBinding('mask', mask)] : [])
  ];
  const hypotheses = createTransientView(
    graph,
    `${id}-hypotheses`,
    'float32',
    batchSlotCount * POSE_MODEL_WORDS
  );
  const models = createTransientView(graph, `${id}-models`, 'float32', POSE_MODEL_WORDS * 4);
  const state = createTransientView(graph, `${id}-state`, 'uint32', POSE_STATE_WORDS);
  const initialScores = makeTileLevels('scores', tileCount, batchSlotCount, 2, 'uint32');
  const finalScores = initialScores[initialScores.length - 1].view;
  const rankKeys = createTransientView(graph, `${id}-rank-keys`, 'uint32', batchSlotCount);
  const minimumCost = createTransientView(graph, `${id}-rank-minimum-cost`, 'uint32', 1);
  const maximumCount = createTransientView(graph, `${id}-rank-maximum-count`, 'uint32', 1);
  const winner = createTransientView(graph, `${id}-rank-winner`, 'uint32', 1);

  function makeTileLevels<Format extends 'uint32' | 'float32'>(
    name: string,
    count: number,
    groupCount: number,
    words: number,
    format: Format,
    workgroupSize = WORKGROUP_SIZE
  ): {count: number; view: GraphDataView<Format>}[] {
    const levels = [];
    let levelCount = count;
    for (;;) {
      levels.push({
        count: levelCount,
        view: createTransientView(
          graph,
          `${id}-${name}-${levels.length}`,
          format,
          groupCount * levelCount * words
        )
      });
      if (levelCount === 1) return levels;
      levelCount = Math.ceil(levelCount / workgroupSize);
    }
  }

  function addNode(
    name: string,
    bindings: WGSLKernelBinding[],
    invocationCount: number,
    declarations: string,
    body: string,
    cooperative = false,
    gating?: Pick<WGSLKernelProps<Parameters>, 'condition' | 'extraResources'>,
    workgroupSize = WORKGROUP_SIZE
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        bindings,
        invocationCount,
        workgroupSize,
        declarations: `${common}\n${declarations}`,
        body,
        guardIndex: !cooperative,
        ...gating
      })
    );
  }

  const fitSample =
    mode === 'rigid'
      ? 'writeHypotheses(index, fitRigidSample(points, targets));'
      : mode === 'dlt'
        ? 'writeHypotheses(index, fitNormalizedDLT(points, targets, camera));'
        : /* wgsl */ `
    let solutions = fitGrunert(points, targets);
    for (var root = 0u; root < 4u; root++) { writeHypotheses(index * 4u + root, solutions[root]); }`;
  const sampleRows = output.hypotheses?.sampleRows;
  function addGeneration(name: string, firstSample: number, liveSamples: number) {
    addNode(
      `${name}-generate`,
      [
        ...inputBindings,
        getWGSLKernelBinding('hypotheses', hypotheses, 'read_write'),
        ...(sampleRows ? [getWGSLKernelBinding('sampleRows', sampleRows, 'read_write')] : [])
      ],
      liveSamples,
      `${correspondence}
${getPoseStorageWGSL('hypotheses', true)}
${getAbsolutePoseMinimalWGSL(mode)}`,
      /* wgsl */ `
let camera = readPoseParameters();
let globalSample = index + ${firstSample}u;
let sample = drawPoseSample(globalSample, camera);
var points: array<vec3f, SAMPLE_SIZE>;
var targets: array<${mode === 'dlt' ? 'vec2f' : 'vec3f'}, SAMPLE_SIZE>;
var valid = camera.valid;
for (var item = 0u; item < SAMPLE_SIZE; item++) {
  ${sampleRows ? 'sampleRows[sampleRowsOffset + globalSample * SAMPLE_SIZE + item] = sample[item];' : ''}
  let correspondenceRow = readPoseCorrespondence(sample[item]);
  valid = valid && correspondenceRow.eligible;
  points[item] = correspondenceRow.sourcePoint;
  targets[item] = ${
    mode === 'rigid'
      ? 'correspondenceRow.targetPoint'
      : mode === 'dlt'
        ? 'correspondenceRow.targetPoint.xy'
        : 'normalize(vec3f((correspondenceRow.targetPoint.xy - camera.principalPoint) / camera.focalLength, 1.0))'
  };
}
if (!valid) {
  ${
    mode === 'p3p'
      ? 'for (var root = 0u; root < 4u; root++) { writeHypotheses(index * 4u + root, PoseModel()); }'
      : 'writeHypotheses(index, PoseModel());'
  }
  return;
}
${fitSample}`
    );
  }

  const getScoreStore = (expanded: boolean) => /* wgsl */ `
fn storePoseScore(outputIndex: u32) {
  let start = partialScoresOffset + outputIndex * ${expanded ? TRIAL_SCORE_WORDS : 2}u;
  partialScores[start] = poseCounts[0];
  partialScores[start + 1u] = bitcast<u32>(poseCosts[0].x);
  ${expanded ? 'partialScores[start + 2u] = bitcast<u32>(poseCosts[0].y); partialScores[start + 3u] = bitcast<u32>(poseCosts[0].z); partialScores[start + 4u] = poseInvalidProjections[0];' : ''}
}`;

  function addCorrespondenceScore(
    name: string,
    destination: GraphDataView<'uint32'>,
    scoredSlots: number,
    trial = false,
    gating?: Pick<WGSLKernelProps<Parameters>, 'condition' | 'extraResources'>
  ) {
    const modelName = trial ? 'models' : 'hypotheses';
    addNode(
      name,
      [
        ...inputBindings,
        getWGSLKernelBinding(modelName, trial ? models : hypotheses),
        getWGSLKernelBinding('partialScores', destination, 'read_write'),
        ...(trial ? [getWGSLKernelBinding('state', state)] : [])
      ],
      scoredSlots * tileCount * WORKGROUP_SIZE,
      `${correspondence}
${getPoseStorageWGSL(modelName)}
${POSE_SCORE_WGSL}
${POSE_SUM_WGSL}
${getScoreStore(trial)}`,
      /* wgsl */ `
let slot = workgroupIndex / TILE_COUNT;
let tile = workgroupIndex % TILE_COUNT;
let row = tile * ${WORKGROUP_SIZE}u + localInvocationIndex;
var count = 0u;
var costs = vec3f(0.0);
var invalidProjection = 0u;
if (row < ROW_COUNT && slot < ${scoredSlots}u) {
  let camera = readPoseParameters();
  let pose = ${trial ? 'readModels(TRIAL_MODEL)' : 'readHypotheses(slot)'};
  let correspondenceRow = readPoseCorrespondence(row);
  if (camera.valid && correspondenceRow.eligible && pose.focalScale > 0.0) {
    let error = getPoseSquaredError(camera, pose, correspondenceRow);
    count = select(0u, 1u, isPoseInlier(error, camera.thresholdSquared));
    costs.x = select(camera.thresholdSquared, error, count != 0u);
    ${
      trial && rigid
        ? /* wgsl */ `
    let oldError = getPoseSquaredError(camera, readModels(CURRENT_MODEL), correspondenceRow);
    let oldCost = select(camera.thresholdSquared, oldError, isPoseInlier(oldError, camera.thresholdSquared));
    // Cancel common truncated penalties before the reduction rounds away small improvements.
    costs.y = costs.x - oldCost;`
        : trial
          ? /* wgsl */ `
    let finalPhase = state[stateOffset + PHASE] == FINAL_PHASE;
    if (!finalPhase || isPoseInlier(getPoseSquaredError(camera, readModels(ANCHOR_MODEL), correspondenceRow), camera.thresholdSquared)) {
      let current = readModels(CURRENT_MODEL);
      let previousResidual = getPosePixelResidual(camera, current,
        current.rotation * correspondenceRow.sourcePoint + current.translation, correspondenceRow.targetPoint.xy);
      let trialResidual = getPosePixelResidual(camera, pose,
        pose.rotation * correspondenceRow.sourcePoint + pose.translation, correspondenceRow.targetPoint.xy);
      let threshold = sqrt(camera.thresholdSquared);
      if (finalPhase) {
        invalidProjection = select(0u, 1u, !trialResidual.projectable || !previousResidual.projectable);
        if (invalidProjection == 0u) {
          let scale = threshold * 0.5;
          costs.y = poseCauchyLoss(previousResidual.difference.x, scale) + poseCauchyLoss(previousResidual.difference.y, scale);
          costs.z = poseCauchyLoss(trialResidual.difference.x, scale) + poseCauchyLoss(trialResidual.difference.y, scale);
        }
      } else {
        costs.y = select(2.0, poseTruncatedLoss(previousResidual.difference, threshold), previousResidual.projectable);
        costs.z = select(2.0, poseTruncatedLoss(trialResidual.difference, threshold), trialResidual.projectable);
      }
    }`
          : ''
    }
  }
}
sumPoseScore(localInvocationIndex, count, costs, invalidProjection);
if (localInvocationIndex == 0u && workgroupIndex < ${scoredSlots}u * TILE_COUNT) {
  storePoseScore(workgroupIndex);
}`,
      true,
      gating
    );
  }

  function addFoldScores(
    name: string,
    levels: ReturnType<typeof makeTileLevels<'uint32'>>,
    groupCount: number,
    expanded: boolean,
    gating?: (level: number) => Pick<WGSLKernelProps<Parameters>, 'condition' | 'extraResources'>
  ) {
    for (let level = 1; level < levels.length; level++) {
      const previous = levels[level - 1];
      const next = levels[level];
      addNode(
        `${name}-${level}`,
        [
          getWGSLKernelBinding('previousScores', previous.view),
          getWGSLKernelBinding('partialScores', next.view, 'read_write')
        ],
        groupCount * next.count * WORKGROUP_SIZE,
        `${POSE_SUM_WGSL}\n${getScoreStore(expanded)}`,
        /* wgsl */ `
let slot = workgroupIndex / ${next.count}u;
let tile = (workgroupIndex % ${next.count}u) * ${WORKGROUP_SIZE}u + localInvocationIndex;
var count = 0u;
var costs = vec3f(0.0);
var invalidProjection = 0u;
if (slot < ${groupCount}u && tile < ${previous.count}u) {
  let position = previousScoresOffset + (slot * ${previous.count}u + tile) * ${expanded ? TRIAL_SCORE_WORDS : 2}u;
  count = previousScores[position];
  costs.x = bitcast<f32>(previousScores[position + 1u]);
  ${expanded ? 'costs.y = bitcast<f32>(previousScores[position + 2u]); costs.z = bitcast<f32>(previousScores[position + 3u]); invalidProjection = previousScores[position + 4u];' : ''}
}
sumPoseScore(localInvocationIndex, count, costs, invalidProjection);
if (localInvocationIndex == 0u && workgroupIndex < ${groupCount * next.count}u) {
  storePoseScore(workgroupIndex);
}`,
        true,
        gating?.(level)
      );
    }
  }

  const modelsStorage = getPoseStorageWGSL('models', true);
  const stateBinding = getWGSLKernelBinding('state', state, 'read_write');
  const modelsBinding = getWGSLKernelBinding('models', models, 'read_write');
  // The three upstream scalar reductions rank a single bounded batch lexicographically.
  const rankBindings = [
    getWGSLKernelBinding('scores', finalScores),
    getWGSLKernelBinding('keys', rankKeys, 'read_write')
  ];
  function rankBatch(name: string, liveSlots: number) {
    const scoreStart = 'let start = scoresOffset + index * 2u;';
    const minimumCostBinding = getWGSLKernelBinding('minimumCost', minimumCost);
    const maximumCountBinding = getWGSLKernelBinding('maximumCount', maximumCount);
    const reduceRankKey = (
      suffix: string,
      operation: 'min' | 'max',
      row: GraphDataView<'uint32'>
    ) => {
      const reduction = new GPUReduction({
        id: `${id}-${name}-${suffix}`,
        input: rankKeys,
        output: row,
        operation
      });
      nodes.push(...reduction.getCommandNodes(graph));
    };

    addNode(
      `${name}-rank-costs`,
      rankBindings,
      batchSlotCount,
      '',
      /* wgsl */ `
var key = 0xffffffffu;
if (index < ${liveSlots}u) {
  ${scoreStart}
  key = select(key, scores[start + 1u], scores[start] >= SAMPLE_SIZE);
}
keys[keysOffset + index] = key;`
    );
    reduceRankKey('rank-min-cost', 'min', minimumCost);

    addNode(
      `${name}-rank-counts`,
      [...rankBindings, minimumCostBinding],
      batchSlotCount,
      '',
      /* wgsl */ `
var key = 0u;
if (index < ${liveSlots}u) {
  ${scoreStart}
  let count = scores[start];
  key = select(key, count, count >= SAMPLE_SIZE && scores[start + 1u] == minimumCost[minimumCostOffset]);
}
keys[keysOffset + index] = key;`
    );
    reduceRankKey('rank-max-count', 'max', maximumCount);

    addNode(
      `${name}-rank-slots`,
      [...rankBindings, minimumCostBinding, maximumCountBinding],
      batchSlotCount,
      '',
      /* wgsl */ `
var key = 0xffffffffu;
if (index < ${liveSlots}u) {
  ${scoreStart}
  let count = scores[start];
  let eligible = count >= SAMPLE_SIZE && count == maximumCount[maximumCountOffset] &&
    scores[start + 1u] == minimumCost[minimumCostOffset];
  key = select(key, index, eligible);
}
keys[keysOffset + index] = key;`
    );
    reduceRankKey('rank-first-slot', 'min', winner);
  }

  const scaleComponentCount = rigid ? 2 : 1;
  const refinementScales =
    maximumIterations > 0
      ? makeTileLevels(
          'refinement-scales',
          statisticTileCount,
          scaleComponentCount,
          1,
          'float32',
          SEGMENT_WORKGROUP_SIZE
        )
      : [];
  const scaleBinding = refinementScales.length
    ? getWGSLKernelBinding('refinementScales', refinementScales[refinementScales.length - 1].view)
    : undefined;
  const statistics =
    maximumIterations > 0
      ? makeTileLevels(
          'statistics',
          statisticTileCount,
          statisticCount,
          1,
          'float32',
          SEGMENT_WORKGROUP_SIZE
        )
      : [];
  const rigidCenters =
    maximumIterations > 0 && rigid
      ? makeTileLevels('rigid-centers', statisticTileCount, 7, 1, 'float32', SEGMENT_WORKGROUP_SIZE)
      : [];
  const centerBinding = rigidCenters.length
    ? getWGSLKernelBinding('centerSums', rigidCenters[rigidCenters.length - 1].view)
    : undefined;
  const trialScores =
    maximumIterations > 0
      ? makeTileLevels('trial-scores', tileCount, 1, TRIAL_SCORE_WORDS, 'uint32')
      : [];
  const gate =
    maximumIterations > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-active-dispatch`,
          operation: OPERATION,
          shapes: [
            ...refinementScales.map(
              level =>
                [
                  level.count * scaleComponentCount * SEGMENT_WORKGROUP_SIZE,
                  SEGMENT_WORKGROUP_SIZE
                ] as const
            ),
            ...rigidCenters.map(
              level => [level.count * 7 * SEGMENT_WORKGROUP_SIZE, SEGMENT_WORKGROUP_SIZE] as const
            ),
            ...statistics.map(
              level =>
                [
                  level.count * statisticCount * SEGMENT_WORKGROUP_SIZE,
                  SEGMENT_WORKGROUP_SIZE
                ] as const
            ),
            [1, WORKGROUP_SIZE],
            ...trialScores.map(level => [level.count * WORKGROUP_SIZE, WORKGROUP_SIZE] as const)
          ]
        })
      : undefined;

  // Each round owns a triplet. Alternating buffers lets an indirect commit arm the next
  // round without storage-writing its own indirect buffer or leaving any future triplet armed.
  const firstFinalRound = batchCount * localPerBatch;
  const scheduledRounds = firstFinalRound + maximumIterations;
  const commitShape = [1, WORKGROUP_SIZE] as const;
  const commitGates = [Math.ceil(scheduledRounds / 2), Math.floor(scheduledRounds / 2)].map(
    (count, bank) =>
      count > 0
        ? createWGSLDispatchGate(graph, {
            id: `${id}-commit-dispatch-${bank}`,
            operation: OPERATION,
            shapes: Array.from({length: count}, () => commitShape)
          })
        : undefined
  );
  const getCommitBinding = (round: number) => ({
    ...commitGates[round % 2]!.binding,
    name: 'commitDispatch'
  });
  const armCommit = (round: string) => /* wgsl */ `
state[stateOffset + COMMIT_ROUND] = ${round};
let commitStart = commitDispatchOffset + (${round} / 2u) * 3u;
commitDispatch[commitStart] = 1u;
commitDispatch[commitStart + 1u] = 1u;
commitDispatch[commitStart + 2u] = 1u;`;
  addNode(
    'initialize-incumbent',
    [
      stateBinding,
      ...commitGates.flatMap((bank, index) =>
        bank ? [{...bank.binding, name: `commitBank${index}`}] : []
      )
    ],
    Math.max(1, Math.ceil(scheduledRounds / 2)),
    '',
    /* wgsl */ `
if (index == 0u) {
  state[stateOffset + ITERATION] = 0u;
  state[stateOffset + INCUMBENT_COUNT] = 0u;
  state[stateOffset + INCUMBENT_COST] = 0xffffffffu;
}
${commitGates
  .map((bank, index) =>
    bank
      ? `if (index < ${bank.view.length / 3}u) { commitBank${index}[commitBank${index}Offset + index * 3u] = 0u; }`
      : ''
  )
  .join('\n')}`
  );

  function addStatisticReduction(
    name: string,
    levels: ReturnType<typeof makeTileLevels<'float32'>>,
    components: number,
    gateStart: number,
    extra: WGSLKernelBinding[],
    declarations: string,
    evaluate: string,
    reduction: 'sum' | 'max' = 'sum'
  ) {
    const reductionWGSL = reduction === 'sum' ? POSE_STATISTIC_SUM_WGSL : POSE_STATISTIC_MAX_WGSL;
    const reduce = reduction === 'sum' ? 'sumPoseStatistic' : 'maxPoseStatistic';
    addNode(
      name,
      [
        ...inputBindings,
        getWGSLKernelBinding('models', models),
        ...(rigid ? [] : [getWGSLKernelBinding('state', state)]),
        getWGSLKernelBinding('partialStatistics', levels[0].view, 'read_write'),
        ...extra
      ],
      statisticTileCount * components * SEGMENT_WORKGROUP_SIZE,
      `${correspondence}
${getPoseStorageWGSL('models')}
${reductionWGSL}
${declarations}`,
      /* wgsl */ `
let component = workgroupIndex / ${statisticTileCount}u;
let row = (workgroupIndex % ${statisticTileCount}u) * ${SEGMENT_WORKGROUP_SIZE}u + localInvocationIndex;
var value = 0.0;
if (row < ROW_COUNT && component < ${components}u) {
  let correspondenceRow = readPoseCorrespondence(row);
  if (correspondenceRow.eligible) {
    let camera = readPoseParameters();
    let pose = readModels(CURRENT_MODEL);
    ${evaluate}
  }
}
${reduce}(localInvocationIndex, value);
if (localInvocationIndex == 0u && component < ${components}u) {
  partialStatistics[partialStatisticsOffset + workgroupIndex] = partialSums[0];
}`,
      true,
      gate!.getGate(gateStart),
      SEGMENT_WORKGROUP_SIZE
    );

    for (let level = 1; level < levels.length; level++) {
      const previous = levels[level - 1];
      const next = levels[level];
      addNode(
        `${name}-fold-${level}`,
        [
          getWGSLKernelBinding('previousStatistics', previous.view),
          getWGSLKernelBinding('partialStatistics', next.view, 'read_write')
        ],
        next.count * components * SEGMENT_WORKGROUP_SIZE,
        reductionWGSL,
        /* wgsl */ `
let component = workgroupIndex / ${next.count}u;
let tile = (workgroupIndex % ${next.count}u) * ${SEGMENT_WORKGROUP_SIZE}u + localInvocationIndex;
var value = 0.0;
if (component < ${components}u && tile < ${previous.count}u) {
  value = previousStatistics[previousStatisticsOffset + component * ${previous.count}u + tile];
}
${reduce}(localInvocationIndex, value);
if (localInvocationIndex == 0u && component < ${components}u) {
  partialStatistics[partialStatisticsOffset + workgroupIndex] = partialSums[0];
}`,
        true,
        gate!.getGate(gateStart + level),
        SEGMENT_WORKGROUP_SIZE
      );
    }
  }

  function addRefinementRound(name: string, round: number, nextRound?: number) {
    const includeInlier =
      'isPoseInlier(getPoseSquaredError(camera, pose, correspondenceRow), camera.thresholdSquared)';
    addStatisticReduction(
      `${name}-scales`,
      refinementScales,
      scaleComponentCount,
      0,
      [],
      rigid ? '' : POSE_CAMERA_DEPTH_STATISTIC_WGSL,
      rigid
        ? `if (${includeInlier}) {
          value = maxAbsPosePoint(select(correspondenceRow.sourcePoint, correspondenceRow.targetPoint, component == 1u));
        }`
        : 'value = getCameraDepthStatistic(camera, pose, readModels(ANCHOR_MODEL), state[stateOffset + PHASE], correspondenceRow);',
      'max'
    );
    if (centerBinding) {
      addStatisticReduction(
        `${name}-rigid-centers`,
        rigidCenters,
        7,
        refinementScales.length,
        [scaleBinding!],
        `${POSE_READ_SCALE_WGSL}\n${POSE_RIGID_CENTER_STATISTIC_WGSL}`,
        `if (${includeInlier}) { value = getRigidCenterStatistic(component, correspondenceRow); }`
      );
    }
    addStatisticReduction(
      `${name}-statistics`,
      statistics,
      statisticCount,
      refinementScales.length + rigidCenters.length,
      [scaleBinding!, ...(centerBinding ? [centerBinding] : [])],
      `${POSE_READ_SCALE_WGSL}\n${rigid ? POSE_RIGID_COVARIANCE_STATISTIC_WGSL : POSE_CAMERA_STATISTIC_WGSL}`,
      rigid
        ? `if (${includeInlier}) { value = getRigidCovarianceStatistic(component, correspondenceRow); }`
        : 'value = getCameraStatistic(component, camera, pose, readModels(ANCHOR_MODEL), state[stateOffset + PHASE], correspondenceRow);'
    );

    const proposalSlot = refinementScales.length + rigidCenters.length + statistics.length;
    // Camera proposals solve over POSE_CAMERA_MAXIMUM_PARAMETER_COUNT = 7 coefficients.
    // Rigid proposals use POSE_HORN_ORDER = 4 with POSE_HORN_MAXIMUM_SWEEPS = 24.
    // Both read folded statistics and serialize only the 12 transform components in the writer loop.
    // contract-allow: single-invocation
    addNode(
      `${name}-propose`,
      [
        getWGSLKernelBinding('parameters', props.parameters),
        modelsBinding,
        stateBinding,
        getWGSLKernelBinding('foldedStatistics', statistics[statistics.length - 1].view),
        scaleBinding!,
        ...(centerBinding ? [centerBinding] : [])
      ],
      1,
      `${POSE_PARAMETERS_WGSL}
${modelsStorage}
${POSE_READ_SCALE_WGSL}
${rigid ? POSE_RIGID_PROPOSAL_WGSL : POSE_CAMERA_PROPOSAL_WGSL}`,
      /* wgsl */ `
let pose = readModels(CURRENT_MODEL);
let trial = ${rigid ? 'proposeRigid(pose)' : 'proposeCamera(readPoseParameters(), pose, bitcast<f32>(state[stateOffset + DAMPING]))'};
writeModels(TRIAL_MODEL, trial);`,
      false,
      gate!.getGate(proposalSlot)
    );

    const scoreSlot = proposalSlot + 1;
    addCorrespondenceScore(`${name}-score`, trialScores[0].view, 1, true, gate!.getGate(scoreSlot));
    addFoldScores(`${name}-fold-score`, trialScores, 1, true, level =>
      gate!.getGate(scoreSlot + level)
    );

    addNode(
      `${name}-commit`,
      [
        getWGSLKernelBinding('parameters', props.parameters),
        modelsBinding,
        stateBinding,
        getWGSLKernelBinding('trialScores', trialScores[trialScores.length - 1].view),
        gate!.binding,
        ...(nextRound === undefined ? [] : [getCommitBinding(nextRound)])
      ],
      1,
      `${POSE_PARAMETERS_WGSL}\n${modelsStorage}\n${POSE_SCORE_WGSL}`,
      /* wgsl */ `
let phase = state[stateOffset + PHASE];
let budget = select(${maximumIterations}u, ${localBudget}u, phase == LOCAL_PHASE);
if (phase >= CONVERGED_PHASE || state[stateOffset + ITERATION] >= budget) { return; }
state[stateOffset + ITERATION]++;
let camera = readPoseParameters();
let trial = readModels(TRIAL_MODEL);
let current = vec2u(state[stateOffset + INLIER_COUNT], state[stateOffset + TRUNCATED_COST]);
let proposed = vec2u(trialScores[trialScoresOffset], trialScores[trialScoresOffset + 1u]);
var oldObjective = bitcast<f32>(current.y);
var newObjective = bitcast<f32>(proposed.y);
var improved = false;
if (MODE == 3u) {
  let difference = bitcast<f32>(trialScores[trialScoresOffset + 2u]);
  improved = difference < 0.0 || (difference == 0.0 && proposed.x > current.x);
} else {
  oldObjective = bitcast<f32>(trialScores[trialScoresOffset + 2u]);
  newObjective = bitcast<f32>(trialScores[trialScoresOffset + 3u]);
  improved = newObjective < oldObjective;
}
let requiresSupport = MODE == 3u || phase == FINAL_PHASE;
let usable = trial.focalScale > 0.0 && (!requiresSupport || proposed.x >= SAMPLE_SIZE) &&
  trialScores[trialScoresOffset + 4u] == 0u;
let accepted = usable && improved;
var damping = bitcast<f32>(state[stateOffset + DAMPING]);
if (accepted) {
  writeModels(CURRENT_MODEL, trial);
  state[stateOffset + INLIER_COUNT] = proposed.x;
  state[stateOffset + TRUNCATED_COST] = proposed.y;
  damping = max(damping * 0.25, 1e-9);
  let incumbent = vec2u(state[stateOffset + INCUMBENT_COUNT], state[stateOffset + INCUMBENT_COST]);
  if (phase == LOCAL_PHASE && proposed.x >= SAMPLE_SIZE && (MODE == 3u || poseCostBetter(proposed, incumbent))) {
    writeModels(INCUMBENT_MODEL, trial);
    state[stateOffset + INCUMBENT_COUNT] = proposed.x;
    state[stateOffset + INCUMBENT_COST] = proposed.y;
  }
} else {
  damping = min(damping * 8.0, 1e8);
}
state[stateOffset + DAMPING] = bitcast<u32>(damping);
let small = usable && bitcast<f32>(state[stateOffset + STEP]) <= camera.tolerance;
let objectiveFlat = MODE != 3u && accepted && oldObjective - newObjective <= camera.tolerance * max(1e-12, oldObjective);
let stationary = small || objectiveFlat;
if (stationary) {
  state[stateOffset + PHASE] = CONVERGED_PHASE;
}
if (stationary || state[stateOffset + ITERATION] >= budget) {
  ${gate!.disarmWGSL}
  return;
}
${
  nextRound === undefined
    ? ''
    : `let nextRound = state[stateOffset + COMMIT_ROUND] + 1u;
${armCommit('nextRound')}`
}`,
      false,
      commitGates[round % 2]!.getGate(Math.floor(round / 2))
    );
  }

  function addAudit(name: string, firstSlot: number, liveSlots: number) {
    if (!output.hypotheses) return;
    addNode(
      `${name}-publish-hypotheses`,
      [
        getWGSLKernelBinding('hypotheses', hypotheses),
        getWGSLKernelBinding('scores', finalScores),
        getWGSLKernelBinding('outputHypotheses', output.hypotheses.transforms, 'read_write'),
        getWGSLKernelBinding('outputCounts', output.hypotheses.inlierCount, 'read_write'),
        getWGSLKernelBinding('outputCosts', output.hypotheses.truncatedCost, 'read_write')
      ],
      liveSlots,
      getPoseStorageWGSL('hypotheses'),
      /* wgsl */ `
let pose = readHypotheses(index);
let globalSlot = index + ${firstSlot}u;
outputCounts[outputCountsOffset + globalSlot] = scores[scoresOffset + 2u * index];
outputCosts[outputCostsOffset + globalSlot] = select(getNaN(), bitcast<f32>(scores[scoresOffset + 2u * index + 1u]), pose.focalScale > 0.0);
for (var component = 0u; component < 13u; component++) {
  outputHypotheses[outputHypothesesOffset + 13u * globalSlot + component] = packPoseComponent(pose, component);
}`
    );
  }

  // Every improving batch can use local attempts while the shared local budget lasts.
  for (let batch = 0; batch < batchCount; batch++) {
    const name = `batch-${batch}`;
    const firstSlot = batch * batchSlotCount;
    const firstSample = batch * batchSize;
    const firstRound = batch * localPerBatch;
    const liveSlots = Math.min(batchSlotCount, slotCount - firstSlot);
    addGeneration(name, firstSample, Math.min(batchSize, hypothesisCount - firstSample));
    addCorrespondenceScore(`${name}-score`, initialScores[0].view, liveSlots);
    addFoldScores(`${name}-fold-scores`, initialScores, liveSlots, false);
    addAudit(name, firstSlot, liveSlots);
    rankBatch(name, liveSlots);
    addNode(
      `${name}-begin`,
      [
        getWGSLKernelBinding('winner', winner),
        getWGSLKernelBinding('hypotheses', hypotheses),
        getWGSLKernelBinding('scores', finalScores),
        modelsBinding,
        stateBinding,
        ...(gate ? [gate.binding, getCommitBinding(firstRound)] : [])
      ],
      1,
      `${getPoseStorageWGSL('hypotheses')}\n${modelsStorage}\n${POSE_SCORE_WGSL}`,
      /* wgsl */ `
state[stateOffset + PHASE] = INVALID_PHASE;
${gate?.disarmWGSL ?? ''}
let slot = winner[winnerOffset];
if (slot == 0xffffffffu) { return; }
let candidate = vec2u(scores[scoresOffset + slot * 2u], scores[scoresOffset + slot * 2u + 1u]);
let incumbent = vec2u(state[stateOffset + INCUMBENT_COUNT], state[stateOffset + INCUMBENT_COST]);
if (!poseCostBetter(candidate, incumbent)) { return; }
let model = readHypotheses(slot);
writeModels(INCUMBENT_MODEL, model);
state[stateOffset + INCUMBENT_COUNT] = candidate.x;
state[stateOffset + INCUMBENT_COST] = candidate.y;
${
  localPerBatch > 0
    ? /* wgsl */ `
if (state[stateOffset + ITERATION] >= ${localBudget}u) { return; }
writeModels(CURRENT_MODEL, model);
writeModels(ANCHOR_MODEL, model);
state[stateOffset + INLIER_COUNT] = candidate.x;
state[stateOffset + TRUNCATED_COST] = candidate.y;
state[stateOffset + DAMPING] = bitcast<u32>(0.001);
state[stateOffset + PHASE] = LOCAL_PHASE;
${gate!.armWGSL}
${armCommit(`${firstRound}u`)}`
    : ''
}`
    );
    for (let round = 0; round < localPerBatch; round++) {
      addRefinementRound(
        `${name}-refine-${round}`,
        firstRound + round,
        round + 1 < localPerBatch ? firstRound + round + 1 : undefined
      );
    }
  }

  addNode(
    'begin-final',
    [
      modelsBinding,
      stateBinding,
      ...(gate ? [gate.binding, getCommitBinding(firstFinalRound)] : [])
    ],
    1,
    modelsStorage,
    /* wgsl */ `
let count = state[stateOffset + INCUMBENT_COUNT];
state[stateOffset + INLIER_COUNT] = count;
state[stateOffset + TRUNCATED_COST] = bitcast<u32>(getNaN());
state[stateOffset + PHASE] = INVALID_PHASE;
${gate?.disarmWGSL ?? ''}
if (count < SAMPLE_SIZE) {
  writeModels(CURRENT_MODEL, PoseModel());
  return;
}
let best = readModels(INCUMBENT_MODEL);
writeModels(CURRENT_MODEL, best);
writeModels(ANCHOR_MODEL, best);
state[stateOffset + TRUNCATED_COST] = state[stateOffset + INCUMBENT_COST];
state[stateOffset + DAMPING] = bitcast<u32>(0.001);
state[stateOffset + PHASE] = FINAL_PHASE;
${
  gate
    ? `if (state[stateOffset + ITERATION] < ${maximumIterations}u) {
  ${gate.armWGSL}
  ${armCommit(`${firstFinalRound}u`)}
}`
    : ''
}`
  );
  for (let round = 0; round < maximumIterations; round++) {
    addRefinementRound(
      `final-refine-${round}`,
      firstFinalRound + round,
      round + 1 < maximumIterations ? firstFinalRound + round + 1 : undefined
    );
  }

  addNode(
    'publish-transform-mask',
    [
      ...inputBindings,
      getWGSLKernelBinding('models', models),
      getWGSLKernelBinding('outputTransform', output.transform, 'read_write'),
      getWGSLKernelBinding('outputInliers', output.inliers, 'read_write')
    ],
    Math.max(rowCount, ABSOLUTE_POSE_TRANSFORM_LENGTH),
    `${correspondence}\n${getPoseStorageWGSL('models')}`,
    /* wgsl */ `
let pose = readModels(CURRENT_MODEL);
if (index < 13u) { outputTransform[outputTransformOffset + index] = packPoseComponent(pose, index); }
if (index < ROW_COUNT) {
  let camera = readPoseParameters();
  let correspondenceRow = readPoseCorrespondence(index);
  var inlier = false;
  if (correspondenceRow.eligible && pose.focalScale > 0.0) {
    inlier = isPoseInlier(getPoseSquaredError(camera, pose, correspondenceRow), camera.thresholdSquared);
  }
  outputInliers[outputInliersOffset + index] = select(0u, 1u, inlier);
}`
  );

  addNode(
    'publish-summary',
    [
      getWGSLKernelBinding('state', state),
      getWGSLKernelBinding('outputInlierCount', output.inlierCount, 'read_write'),
      getWGSLKernelBinding('outputCost', output.truncatedCost, 'read_write'),
      getWGSLKernelBinding('outputValidity', output.validity, 'read_write'),
      getWGSLKernelBinding('outputIteration', output.status.iterationCount, 'read_write'),
      getWGSLKernelBinding('outputConverged', output.status.converged, 'read_write'),
      getWGSLKernelBinding('outputLimit', output.status.iterationLimitReached, 'read_write')
    ],
    1,
    '',
    /* wgsl */ `
let phase = state[stateOffset + PHASE];
outputInlierCount[outputInlierCountOffset] = state[stateOffset + INLIER_COUNT];
outputCost[outputCostOffset] = bitcast<f32>(state[stateOffset + TRUNCATED_COST]);
outputValidity[outputValidityOffset] = select(1u, 0u, phase == INVALID_PHASE);
outputIteration[outputIterationOffset] = state[stateOffset + ITERATION];
outputConverged[outputConvergedOffset] = select(0u, 1u, phase == CONVERGED_PHASE);
outputLimit[outputLimitOffset] = select(0u, 1u, phase < CONVERGED_PHASE);`
  );

  return nodes;
}
