// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {SAMPLE_MOVING_WGSL, getRasterGeometryWGSL} from './similarity-registration-kernels';
import {
  SIMILARITY_MAXIMUM_SCALE,
  SIMILARITY_REGISTRATION_OPERATION
} from './similarity-registration-parameters';

export const PERIODIC_SHIFT_CANDIDATE_COUNT = 4;
/** Two shifts may differ by the period but fit equally well on separate parts of the image. */
const PERIODIC_SHIFT_SCORE_TOLERANCE = 1e-4;
const CENTERED_MOMENTS_WORKGROUP_SIZE = 128;
const CENTERED_MOMENT_WORD_COUNT = 6;
// Pad the projected footprint by one pixel to cover float32 boundary rounding.
const SHIFT_FOOTPRINT_PADDING = 1;

export function getGaussianShiftCandidateShape(width: number, height: number): [number, number] {
  const maximumProjectedSpan = SIMILARITY_MAXIMUM_SCALE * Math.hypot(width - 1, height - 1);
  const axisCount = (side: number) =>
    1 + Math.floor((side - 1 + maximumProjectedSpan + 2 * SHIFT_FOOTPRINT_PADDING) / side);
  return [axisCount(width), axisCount(height)];
}

type PeriodicShiftProps = {
  id: string;
  width: number;
  height: number;
  reference: GraphDataView<'float32'>;
  moving: GraphDataView<'float32'>;
  phase: {shift: GraphDataView<'float32x2'>; peak: GraphDataView<'float32'>};
  parameters: GraphDataView<'float32'>;
  /** Global candidates sample the original moving raster through the proposed orientation. */
  polar?: GraphDataView<'float32'>;
  halfTurn?: boolean;
  /** Multiplier from the translation in the polar view to this grid’s pixel units. */
  seedMultiplier?: 0 | 1 | 2;
};

/**
 * Scores the four periodic representatives with nonwrapped rectangular support. Correlation
 * of matched forward differences is insensitive to a constant intensity offset. When either
 * gradient has zero energy, use centered correlation over the paired samples instead. A footprint
 * without variation in either image cannot certify a shift, regardless of paired sample count.
 * The returned row is (column shift, row shift, phase peak, paired count).
 */
export function resolvePeriodicSimilarityShift<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  {
    id,
    width,
    height,
    reference,
    moving,
    phase,
    parameters,
    polar,
    halfTurn,
    seedMultiplier = 0
  }: PeriodicShiftProps
): GraphDataView<'float32'> {
  const count = width * height;
  const operation = SIMILARITY_REGISTRATION_OPERATION;
  const candidateWords = 4;
  const [candidateColumns, candidateRows] =
    seedMultiplier === 1 ? getGaussianShiftCandidateShape(width, height) : [2, 2];
  const candidateCount = candidateColumns * candidateRows;
  const candidates = createTransientView(
    graph,
    `${id}-candidates`,
    'float32',
    candidateCount * candidateWords
  );
  const resolved = createTransientView(graph, `${id}-resolved`, 'float32', candidateWords);
  const momentNames = ['referenceEnergy', 'movingEnergy', 'crossEnergy', 'support'] as const;
  const moments = momentNames.map(name => ({
    name,
    values: createTransientView(graph, `${id}-${name}`, 'float32', count),
    sum: createTransientView(graph, `${id}-${name}-sum`, 'float32', 1)
  }));
  // For a global candidate, only the final coordinates must lie on the moving raster.
  const pairedValues = `
fn pairedValues(position: vec2<f32>, displacement: vec2<f32>) -> vec2<f32> {
  if (any(position >= GRID_SIZE)) { return vec2<f32>(missing()); }
  let pixel = vec2<u32>(position);
  let referenceValue = reference[referenceOffset + pixel.y * GRID_WIDTH + pixel.x];
  let shifted = position - displacement;
  ${
    polar
      ? `let rotation = getOrientationRotation(polar[polarOffset + 1u], ${Boolean(halfTurn)});
  let source = inverseSimilarity(shifted, polar[polarOffset], rotation);`
      : 'let source = shifted;'
  }
  return vec2<f32>(referenceValue, sampleMoving(source, 1.0));
}`;
  const groupCount = Math.ceil(count / CENTERED_MOMENTS_WORKGROUP_SIZE);
  const centeredPartials = createTransientView(
    graph,
    `${id}-centered-partials`,
    'float32',
    groupCount * CENTERED_MOMENT_WORD_COUNT
  );
  const correlation = createTransientView(graph, `${id}-correlation`, 'float32', 1);
  const [referenceEnergy, movingEnergy, crossEnergy, support] = moments;
  for (let candidate = 0; candidate < candidateCount; candidate++) {
    const shift =
      seedMultiplier === 1
        ? getGaussianShiftWGSL(
            candidate % candidateColumns,
            Math.floor(candidate / candidateColumns)
          )
        : getPeriodicShiftWGSL(candidate, seedMultiplier);
    const rasterBindings = [
      binding('reference', reference),
      binding('moving', moving),
      binding('phaseShift', phase.shift),
      ...(polar ? [binding('polar', polar)] : [])
    ];
    const sampling =
      RASTER_FINITE_WGSL +
      getRasterGeometryWGSL(width, height) +
      SAMPLE_MOVING_WGSL +
      shift +
      pairedValues;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${candidate}-measure`,
        operation,
        invocationCount: count,
        bindings: [
          ...rasterBindings,
          ...moments.map(({name, values}) => binding(name, values, 'read_write'))
        ],
        declarations:
          sampling +
          `
fn pairedDifference(centerValue: vec2<f32>, neighbor: vec2<f32>) -> vec2<f32> {
  if (!finite(neighbor.x) || !finite(neighbor.y)) { return vec2<f32>(0.0); }
  return neighbor - centerValue;
}
`,
        body: `
var totals = vec3<f32>(0.0);
var paired = 0.0;
let displacement = equivalentShift();
if (finite(displacement.x) && finite(displacement.y)${polar ? ' && finite(polar[polarOffset])' : ''}) {
  let position = cellPosition(index);
  let observed = pairedValues(position, displacement);
  if (finite(observed.x) && finite(observed.y)) {
    paired = 1.0;
    let horizontal = pairedDifference(observed, pairedValues(position + vec2<f32>(1.0, 0.0), displacement));
    let vertical = pairedDifference(observed, pairedValues(position + vec2<f32>(0.0, 1.0), displacement));
    totals = vec3<f32>(
      dot(vec2<f32>(horizontal.x, vertical.x), vec2<f32>(horizontal.x, vertical.x)),
      dot(vec2<f32>(horizontal.y, vertical.y), vec2<f32>(horizontal.y, vertical.y)),
      horizontal.x * horizontal.y + vertical.x * vertical.y);
  }
}
referenceEnergy[referenceEnergyOffset + index] = totals.x;
movingEnergy[movingEnergyOffset + index] = totals.y;
crossEnergy[crossEnergyOffset + index] = totals.z;
support[supportOffset + index] = paired;
`
      }),
      ...moments.flatMap(({name, values, sum}) =>
        new GPUReduction({
          id: `${id}-${candidate}-sum-${name}`,
          input: values,
          output: sum,
          operation: 'sum'
        }).getCommandNodes(graph)
      ),
      createWGSLKernelNode(graph, {
        id: `${id}-${candidate}-centered-groups`,
        operation,
        invocationCount: count,
        workgroupSize: CENTERED_MOMENTS_WORKGROUP_SIZE,
        guardIndex: false,
        bindings: [
          ...rasterBindings,
          binding('referenceEnergy', referenceEnergy.sum),
          binding('movingEnergy', movingEnergy.sum),
          binding('support', support.sum),
          binding('centeredPartials', centeredPartials, 'read_write')
        ],
        declarations: sampling + CENTERED_MOMENTS_WGSL,
        body: `
var moments: CenteredMoments;
let paired = support[supportOffset];
let hasGradients = referenceEnergy[referenceEnergyOffset] > 0.0 && movingEnergy[movingEnergyOffset] > 0.0;
if (index < ${count}u && paired > 1.0 && !hasGradients) {
  let observed = pairedValues(cellPosition(index), equivalentShift());
  if (finite(observed.x) && finite(observed.y)) {
    moments = CenteredMoments(1.0, observed, vec2<f32>(0.0), 0.0);
  }
}
${REDUCE_CENTERED_MOMENTS_WGSL}
if (localInvocationIndex == 0u && workgroupIndex < ${groupCount}u) {
  let total = sharedMoments[0];
  let base = centeredPartialsOffset + workgroupIndex * ${CENTERED_MOMENT_WORD_COUNT}u;
  centeredPartials[base] = total.count;
  centeredPartials[base + 1u] = total.mean.x;
  centeredPartials[base + 2u] = total.mean.y;
  centeredPartials[base + 3u] = total.energy.x;
  centeredPartials[base + 4u] = total.energy.y;
  centeredPartials[base + 5u] = total.crossEnergy;
}
`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-${candidate}-correlation`,
        operation,
        invocationCount: CENTERED_MOMENTS_WORKGROUP_SIZE,
        workgroupSize: CENTERED_MOMENTS_WORKGROUP_SIZE,
        guardIndex: false,
        bindings: [
          binding('centeredPartials', centeredPartials),
          ...[referenceEnergy, movingEnergy, crossEnergy].map(({name, sum}) => binding(name, sum)),
          binding('correlation', correlation, 'read_write')
        ],
        declarations: RASTER_FINITE_WGSL + CENTERED_MOMENTS_WGSL,
        body: `
var moments: CenteredMoments;
for (var group = localInvocationIndex; group < ${groupCount}u; group += ${CENTERED_MOMENTS_WORKGROUP_SIZE}u) {
  let base = centeredPartialsOffset + group * ${CENTERED_MOMENT_WORD_COUNT}u;
  let partial = CenteredMoments(centeredPartials[base],
    vec2<f32>(centeredPartials[base + 1u], centeredPartials[base + 2u]),
    vec2<f32>(centeredPartials[base + 3u], centeredPartials[base + 4u]), centeredPartials[base + 5u]);
  moments = mergeCenteredMoments(moments, partial);
}
${REDUCE_CENTERED_MOMENTS_WGSL}
if (localInvocationIndex == 0u) {
  let total = sharedMoments[0];
  var score = missing();
  let referenceTotal = referenceEnergy[referenceEnergyOffset];
  let movingTotal = movingEnergy[movingEnergyOffset];
  if (referenceTotal > 0.0 && movingTotal > 0.0) {
    score = clamp(crossEnergy[crossEnergyOffset] / sqrt(referenceTotal) / sqrt(movingTotal), -1.0, 1.0);
  } else if (all(total.energy > vec2<f32>(0.0))) {
    score = clamp(total.crossEnergy / sqrt(total.energy.x) / sqrt(total.energy.y), -1.0, 1.0);
  }
  correlation[correlationOffset] = score;
}
`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-${candidate}-score`,
        operation,
        invocationCount: 1,
        bindings: [
          binding('phaseShift', phase.shift),
          binding('parameters', parameters),
          ...(seedMultiplier && polar ? [binding('polar', polar)] : []),
          binding('correlation', correlation),
          binding('support', support.sum),
          binding('candidates', candidates, 'read_write')
        ],
        declarations: RASTER_FINITE_WGSL + getRasterGeometryWGSL(width, height) + shift,
        body: `
let paired = support[supportOffset];
let score = select(missing(), correlation[correlationOffset], paired / ${count}.0 >= parameters[parametersOffset + 2u]);
let displacement = equivalentShift();
let base = candidatesOffset + ${candidate * candidateWords}u;
candidates[base] = displacement.x;
candidates[base + 1u] = displacement.y;
candidates[base + 2u] = score;
candidates[base + 3u] = paired;
`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-select-shift`,
      operation,
      invocationCount: 1,
      bindings: [
        binding('candidates', candidates),
        binding('peak', phase.peak),
        binding('resolved', resolved, 'read_write')
      ],
      declarations:
        RASTER_FINITE_WGSL +
        `
fn positiveScore(candidate: u32) -> f32 {
  let score = candidates[candidatesOffset + candidate * ${candidateWords}u + 2u];
  return select(0.0, score, finite(score) && score > 0.0);
}
`,
      body: `
${seedMultiplier === 1 ? getGaussianWinnerWGSL(candidateCount) : LEGACY_SHIFT_WINNER_WGSL}
let selected = candidatesOffset + winner * ${candidateWords}u;
let phasePeak = peak[peakOffset];
let valid = finite(phasePeak) && bestScore > 0.0
  && bestScore - secondScore > ${PERIODIC_SHIFT_SCORE_TOLERANCE};
resolved[resolvedOffset] = select(missing(), candidates[selected], valid);
resolved[resolvedOffset + 1u] = select(missing(), candidates[selected + 1u], valid);
resolved[resolvedOffset + 2u] = select(missing(), phasePeak, valid);
resolved[resolvedOffset + 3u] = select(0.0, candidates[selected + 3u], valid);
`
    })
  );
  return resolved;
}

const LEGACY_SHIFT_WINNER_WGSL = `// The runner-up is the better of the losing pair's winner and the winning pair's loser.
let firstPair = vec2<f32>(positiveScore(0u), positiveScore(1u));
let secondPair = vec2<f32>(positiveScore(2u), positiveScore(3u));
let firstWinner = max(firstPair.x, firstPair.y);
let secondWinner = max(secondPair.x, secondPair.y);
let firstPairWins = firstWinner >= secondWinner;
let bestScore = max(firstWinner, secondWinner);
let winningPairLoser = select(min(secondPair.x, secondPair.y), min(firstPair.x, firstPair.y), firstPairWins);
let secondScore = max(min(firstWinner, secondWinner), winningPairLoser);
let winner = select(
  select(2u, 3u, secondPair.y > secondPair.x),
  select(0u, 1u, firstPair.y > firstPair.x),
  firstPairWins);
`;

function getGaussianWinnerWGSL(candidateCount: number): string {
  return `
var winner = 0u;
var bestScore = 0.0;
var secondScore = 0.0;
for (var candidate = 0u; candidate < ${candidateCount}u; candidate++) {
  let score = positiveScore(candidate);
  if (score > bestScore) {
    secondScore = bestScore;
    bestScore = score;
    winner = candidate;
  } else {
    secondScore = max(secondScore, score);
  }
}
`;
}

function getGaussianShiftWGSL(column: number, row: number): string {
  return `
fn equivalentShift() -> vec2<f32> {
  let residual = vec2<f32>(phaseShift[phaseShiftOffset], phaseShift[phaseShiftOffset + 1u]);
  let seed = vec2<f32>(polar[polarOffset + 2u], polar[polarOffset + 3u]);
  let total = seed + residual;
  let basis = abs(rotationBasis(polar[polarOffset + 1u]));
  let reach = GRID_CENTER + polar[polarOffset] *
    (basis.x * GRID_CENTER + basis.y * GRID_CENTER.yx) + ${SHIFT_FOOTPRINT_PADDING}.0;
  // The transformed moving rectangle can intersect the reference only within ±reach.
  // Start at the first period representative at or above the lower projected bound.
  let first = total - GRID_SIZE * floor((total + reach) / GRID_SIZE);
  return first + GRID_SIZE * vec2<f32>(${column}.0, ${row}.0);
}
`;
}

function getPeriodicShiftWGSL(candidate: number, seedMultiplier: 0 | 1 | 2): string {
  return `
fn equivalentShift() -> vec2<f32> {
  let shift = vec2<f32>(phaseShift[phaseShiftOffset], phaseShift[phaseShiftOffset + 1u]);
  let wrapped = shift + select(GRID_SIZE, -GRID_SIZE, shift > vec2<f32>(0.0));
  return vec2<f32>(${candidate & 1 ? 'wrapped.x' : 'shift.x'}, ${candidate & 2 ? 'wrapped.y' : 'shift.y'})${seedMultiplier ? ` + ${seedMultiplier}.0 * vec2<f32>(polar[polarOffset + 2u], polar[polarOffset + 3u])` : ''};
}
`;
}

// Pairwise centered moments preserve zero variance on constant paired samples.
const CENTERED_MOMENTS_WGSL = `
struct CenteredMoments {
  count: f32,
  mean: vec2<f32>,
  energy: vec2<f32>,
  crossEnergy: f32,
}
var<workgroup> sharedMoments: array<CenteredMoments, ${CENTERED_MOMENTS_WORKGROUP_SIZE}>;
fn mergeCenteredMoments(first: CenteredMoments, second: CenteredMoments) -> CenteredMoments {
  if (first.count == 0.0) { return second; }
  if (second.count == 0.0) { return first; }
  let count = first.count + second.count;
  let fraction = second.count / count;
  let weight = first.count * fraction;
  let delta = second.mean - first.mean;
  return CenteredMoments(count, first.mean + delta * fraction,
    first.energy + second.energy + delta * delta * weight,
    first.crossEnergy + second.crossEnergy + delta.x * delta.y * weight);
}
`;

const REDUCE_CENTERED_MOMENTS_WGSL = `
sharedMoments[localInvocationIndex] = moments;
workgroupBarrier();
for (var stride = ${CENTERED_MOMENTS_WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    sharedMoments[localInvocationIndex] = mergeCenteredMoments(
      sharedMoments[localInvocationIndex], sharedMoments[localInvocationIndex + stride]);
  }
  workgroupBarrier();
}
`;
