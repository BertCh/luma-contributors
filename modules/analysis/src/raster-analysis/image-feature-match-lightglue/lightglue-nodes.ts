// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {GPUMatMul, GPUScan} from '@luma.gl/graph/gpu-primitives';
import type {WGSLKernelProps} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {NEURAL_POWER_OF_TWO_SCALE_WGSL} from '../../analysis-core/neural-kernels/neural-kernel';
import {createLightGlueDispatch, getLightGlueDispatchWriter} from './lightglue-dispatch';
import {SIGMOID_WGSL, SMALL_EXPM1_WGSL} from './aliked-kernels';
import type {AlikedFeatures} from './aliked-nodes';
import {
  LIGHTGLUE_ATTENTION_TILE,
  LIGHTGLUE_ATTENTION_TILE_WORDS,
  type LightGluePlan
} from './gpu-image-feature-match-lightglue';
import {
  ALIKED_DESCRIPTOR_DIMENSIONS,
  LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH,
  LIGHTGLUE_ASSIGNMENT_WEIGHTS,
  LIGHTGLUE_DIMENSIONS as DIMENSIONS,
  LIGHTGLUE_HEAD_COUNT as HEAD_COUNT,
  LIGHTGLUE_HEAD_DIMENSIONS as HEAD_DIMENSIONS,
  LIGHTGLUE_LAYER_COUNT,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_PROJECTION_WEIGHTS
} from './image-feature-match-lightglue-parameters';
import {
  binding,
  type FloatView,
  type LightGlueCommands,
  type UIntView,
  validateLightGlueParametersOnGPU
} from './image-feature-match-lightglue-nodes';
import {
  LIGHTGLUE_ARGMAX_WGSL,
  LIGHTGLUE_GELU_WGSL,
  LIGHTGLUE_REDUCTIONS_WGSL,
  LIGHTGLUE_SMALL_LOG_ONE_PLUS_WGSL,
  LIGHTGLUE_WORKGROUP_SIZE as LANES
} from './lightglue-kernels';

type Side = 0 | 1;
const SIDES = [0, 1] as const;
const STATE = {
  activeFirst: 0,
  activeSecond: 1,
  runFirst: 2,
  runSecond: 3,
  originalCount: 4,
  iterationCount: 5,
  converged: 6,
  iterationLimitReached: 7,
  previousFirst: 8,
  previousSecond: 9,
  roundingZero: 10
} as const;
const HIDDEN_DIMENSIONS = DIMENSIONS * 2;
const ASSIGNMENT_PROJECTION_SCALE = (DIMENSIONS ** -0.25).toPrecision(10);
const ATTENTION_SCALE_EXPONENT = Math.log2(Math.sqrt(HEAD_DIMENSIONS));

type AttentionMatrix = {view: FloatView; stride: number; start: number};

export function matchLightGlue<Parameters>(
  commands: LightGlueCommands<Parameters>,
  plan: LightGluePlan,
  features: readonly [AlikedFeatures, AlikedFeatures],
  parameterValidity: UIntView = validateLightGlueParametersOnGPU(commands, plan.parameters)
) {
  const {graph, nodes, kernel, floats, words, copy, observe} = commands;
  const {keypointCount: capacity, attentionTiles, maximumIterations, parameters, weights} = plan;
  const state = words('matcher-state', Object.keys(STATE).length);
  const activeRows = SIDES.map(side => words(`active-rows-${side}`, capacity));
  const prefixes = SIDES.map(side => words(`feature-prefix-${side}`, capacity));
  const embeddings = SIDES.map(side => floats(`embedding-${side}`, capacity * DIMENSIONS));
  const tileInvocations = attentionTiles * LANES;
  const layerDispatch = Array.from({length: maximumIterations}, (_, layer) =>
    createLightGlueDispatch(commands, `round-dispatch-${layer}`, capacity, [
      1,
      LANES,
      DIMENSIONS,
      DIMENSIONS * 2,
      DIMENSIONS * 3,
      HEAD_COUNT * tileInvocations
    ])
  );
  const widthDispatch = createLightGlueDispatch(commands, 'width-dispatch', capacity, [1]);
  const assignmentDispatch = createLightGlueDispatch(commands, 'assignment-dispatch', capacity, [
    1,
    LANES,
    DIMENSIONS,
    capacity,
    tileInvocations
  ]);

  // On replay a previously armed tail must start disarmed, even if the new frame exits earlier.
  // Clearing runs once before inference. Subsequent banks are armed only by a reached transition.
  const resetBanks = [...layerDispatch.slice(1), widthDispatch];
  const bindingLimit = 8;
  for (let firstBank = 0; firstBank < resetBanks.length; firstBank += bindingLimit) {
    const banks = resetBanks.slice(firstBank, firstBank + bindingLimit);
    kernel(`reset-round-dispatches-${firstBank}`, {
      invocationCount: Math.max(...banks.map(bank => bank.view.length)),
      bindings: banks.map((bank, index) => bank.bind(`bank${index}`)),
      body: banks
        .map(
          (bank, index) =>
            `if (index < ${bank.view.length}u) { bank${index}[bank${index}Offset + index] = 0u; }`
        )
        .join('\n  ')
    });
  }

  for (const side of SIDES) {
    nodes.push(
      ...new GPUScan({
        id: `${plan.id}-validity-scan-${side}`,
        input: features[side].validity,
        output: prefixes[side]
      }).getCommandNodes(graph)
    );
    kernel(`initial-row-map-${side}`, {
      invocationCount: capacity,
      bindings: [
        binding('validity', features[side].validity),
        binding('prefix', prefixes[side]),
        binding('rows', activeRows[side], 'read_write')
      ],
      body: `if (validity[validityOffset + index] != 0u) {
    rows[rowsOffset + prefix[prefixOffset + index]] = index;
  }`
    });
    const projection = LIGHTGLUE_PROJECTION_WEIGHTS.get('input_proj.weight');
    const right = graph.createDataView(weights.projection.buffer, {
      format: 'float32',
      length: projection.length,
      byteOffset: weights.projection.byteOffset + projection.offset * 4
    });
    const raw = floats(`input-projection-${side}`, embeddings[side].length);
    nodes.push(
      ...new GPUMatMul({
        id: `${plan.id}-input-projection-${side}`,
        left: features[side].descriptors,
        right,
        output: raw,
        m: capacity,
        k: ALIKED_DESCRIPTOR_DIMENSIONS,
        n: DIMENSIONS
      }).getCommandNodes(graph)
    );
    const bias = LIGHTGLUE_PROJECTION_WEIGHTS.get('input_proj.bias');
    kernel(`input-projection-bias-${side}`, {
      invocationCount: raw.length,
      bindings: [
        binding('raw', raw),
        binding('weights', weights.projection),
        binding('result', embeddings[side], 'read_write')
      ],
      body: `result[resultOffset + index] = raw[rawOffset + index] +
    weights[weightsOffset + ${bias.offset}u + index % ${DIMENSIONS}u];`
    });
  }

  kernel('initialize-matcher', {
    invocationCount: 1,
    bindings: [
      binding('firstPrefix', prefixes[0]),
      binding('secondPrefix', prefixes[1]),
      binding('firstValidity', features[0].validity),
      binding('secondValidity', features[1].validity),
      binding('parameterValid', parameterValidity),
      binding('state', state, 'read_write'),
      layerDispatch[0].bind('roundDispatch')
    ],
    declarations: getLightGlueDispatchWriter('roundDispatch'),
    body: `
  let firstCount = firstPrefix[firstPrefixOffset + ${capacity - 1}u] + firstValidity[firstValidityOffset + ${capacity - 1}u];
  let secondCount = secondPrefix[secondPrefixOffset + ${capacity - 1}u] + secondValidity[secondValidityOffset + ${capacity - 1}u];
  let valid = parameterValid[parameterValidOffset] != 0u;
  let running = valid && firstCount != 0u && secondCount != 0u;
  state[stateOffset + ${STATE.activeFirst}u] = select(0u, firstCount, running);
  state[stateOffset + ${STATE.activeSecond}u] = select(0u, secondCount, running);
  state[stateOffset + ${STATE.runFirst}u] = select(0u, firstCount, running);
  state[stateOffset + ${STATE.runSecond}u] = select(0u, secondCount, running);
  state[stateOffset + ${STATE.originalCount}u] = firstCount + secondCount;
  state[stateOffset + ${STATE.iterationCount}u] = 0u;
  state[stateOffset + ${STATE.converged}u] = select(0u, 1u, valid && !running);
  state[stateOffset + ${STATE.iterationLimitReached}u] = 0u;
  state[stateOffset + ${STATE.roundingZero}u] = 0u;
  ${layerDispatch[0].write('roundDispatch', 'select(0u, firstCount, running)', 'select(0u, secondCount, running)')}`
  });

  type KernelProps = Omit<
    WGSLKernelProps<Parameters>,
    'id' | 'operation' | 'invocationCount' | 'workgroupSize' | 'condition' | 'extraResources'
  >;
  const active = (side: Side) => `state[stateOffset + ${side}u]`;
  const running = (side: Side) => `state[stateOffset + ${STATE.runFirst + side}u]`;
  function gated(
    stage: string,
    side: Side,
    dispatch: typeof widthDispatch,
    invocationsPerRow: number,
    props: KernelProps
  ) {
    kernel(stage, {
      ...dispatch.forRows(side, invocationsPerRow),
      invocationCount: capacity * invocationsPerRow,
      workgroupSize: LANES,
      ...props
    });
  }

  // Build each static layer with GPU-resident live row counts. The same run counts both
  // zero the indirect dispatch after depth exit and shrink dispatches after width pruning.
  for (let layer = 0; layer < maximumIterations; layer++) {
    const prefix = `layer-${layer}`;
    const layerWeights = weights.layers[layer];
    const layout = LIGHTGLUE_LAYER_WEIGHTS[layer];
    const selfName = `transformers.${layer}.self_attn`;
    const crossName = `transformers.${layer}.cross_attn`;
    const dispatch = layerDispatch[layer];
    const run = (name: string, side: Side, perRow: number, props: KernelProps) =>
      gated(`${prefix}-${name}-${side}`, side, dispatch, perRow, props);
    const stageFloats = (name: string, side: Side, columns: number) =>
      floats(`${prefix}-${name}-${side}`, capacity * columns);

    function linear(
      side: Side,
      stage: string,
      tensorName: string,
      source: FloatView,
      residual?: FloatView
    ) {
      const weight = layout.get(`${tensorName}.weight`);
      const bias = layout.get(`${tensorName}.bias`);
      const [columns, inputs] = weight.shape;
      const result = stageFloats(stage, side, columns);
      run(stage, side, columns, {
        bindings: [
          binding('state', state),
          binding('source', source),
          binding('weights', layerWeights),
          ...(residual ? [binding('residual', residual)] : []),
          binding('result', result, 'read_write')
        ],
        body: `
  let row = index / ${columns}u;
  if (row >= ${running(side)}) { return; }
  let column = index % ${columns}u;
  let weightBase = weightsOffset + ${weight.offset}u + column * ${inputs}u;
  var sum = weights[weightsOffset + ${bias.offset}u + column];
  for (var channel = 0u; channel < ${inputs}u; channel++) {
    sum += source[sourceOffset + row * ${inputs}u + channel] * weights[weightBase + channel];
  }
  result[resultOffset + index] = sum${residual ? ' + residual[residualOffset + index]' : ''};`
      });
      return result;
    }

    function feedForward(
      side: Side,
      stage: string,
      tensorName: string,
      source: FloatView,
      message: FloatView
    ) {
      const combined = stageFloats(`${stage}-concatenate`, side, HIDDEN_DIMENSIONS);
      run(`${stage}-concatenate`, side, HIDDEN_DIMENSIONS, {
        bindings: [
          binding('state', state),
          binding('source', source),
          binding('message', message),
          binding('result', combined, 'read_write')
        ],
        body: `
  let row = index / ${HIDDEN_DIMENSIONS}u;
  if (row >= ${running(side)}) { return; }
  let column = index % ${HIDDEN_DIMENSIONS}u;
  let inputIndex = row * ${DIMENSIONS}u + column % ${DIMENSIONS}u;
  result[resultOffset + index] = select(source[sourceOffset + inputIndex], message[messageOffset + inputIndex],
    column >= ${DIMENSIONS}u);`
      });
      const hidden = linear(side, `${stage}-hidden`, `${tensorName}.ffn.0`, combined);
      const normalized = stageFloats(`${stage}-gelu`, side, HIDDEN_DIMENSIONS);
      const scale = layout.get(`${tensorName}.ffn.1.weight`);
      const bias = layout.get(`${tensorName}.ffn.1.bias`);
      run(`${stage}-norm`, side, LANES, {
        guardIndex: false,
        bindings: [
          binding('state', state),
          binding('hidden', hidden),
          binding('weights', layerWeights),
          binding('result', normalized, 'read_write')
        ],
        declarations:
          LIGHTGLUE_REDUCTIONS_WGSL + LIGHTGLUE_GELU_WGSL + NEURAL_POWER_OF_TWO_SCALE_WGSL,
        body: `
  let row = index / ${LANES}u;
  let lane = index % ${LANES}u;
  let present = row < ${running(side)};
  let base = hiddenOffset + min(row, ${capacity - 1}u) * ${HIDDEN_DIMENSIONS}u;
  var magnitude = 0.0;
  for (var column = lane; column < ${HIDDEN_DIMENSIONS}u; column += ${LANES}u) {
    magnitude = max(magnitude, abs(select(0.0, hidden[base + column], present)));
  }
  let epsilonRoot = sqrt(1e-5);
  let exponent = frexp(max(groupMaximum(magnitude, lane), epsilonRoot)).exp;
  let anchor = shrinkNeuralValue(select(0.0, hidden[base], present), exponent);
  let roundingZero = state[stateOffset + ${STATE.roundingZero}u];
  var relative: array<f32, ${HIDDEN_DIMENSIONS / LANES}>;
  var total = 0.0;
  for (var column = lane; column < ${HIDDEN_DIMENSIONS}u; column += ${LANES}u) {
    let delta = shrinkNeuralValue(select(0.0, hidden[base + column], present), exponent) - anchor;
    let rounded = bitcast<f32>(bitcast<u32>(delta) ^ roundingZero);
    relative[column / ${LANES}u] = rounded;
    total += rounded;
  }
  let mean = groupSum(total, lane) / ${HIDDEN_DIMENSIONS}.0;
  var squared = 0.0;
  for (var column = lane; column < ${HIDDEN_DIMENSIONS}u; column += ${LANES}u) {
    let delta = relative[column / ${LANES}u] - mean;
    squared += delta * delta;
  }
  let scaledEpsilonRoot = shrinkNeuralValue(epsilonRoot, exponent);
  let variance = groupSum(squared, lane) / ${HIDDEN_DIMENSIONS}.0;
  let stabilized = variance + scaledEpsilonRoot * scaledEpsilonRoot;
  // A constant row can have both zero variance and an underflowed scaled epsilon.
  var inverseDeviation = 0.0;
  if (stabilized > 0.0) { inverseDeviation = inverseSqrt(stabilized); }
  if (present) {
    for (var column = lane; column < ${HIDDEN_DIMENSIONS}u; column += ${LANES}u) {
      let centered = (relative[column / ${LANES}u] - mean) * inverseDeviation;
      let transformed = centered * weights[weightsOffset + ${scale.offset}u + column] +
        weights[weightsOffset + ${bias.offset}u + column];
      result[resultOffset + row * ${HIDDEN_DIMENSIONS}u + column] = gelu(transformed);
    }
  }`
      });
      observe(`${prefix}-${stage}-gelu-${side}`, normalized);
      return linear(side, `${stage}-residual`, `${tensorName}.ffn.3`, normalized, source);
    }

    function attention(
      side: Side,
      other: Side,
      stage: string,
      query: AttentionMatrix,
      key: AttentionMatrix,
      value: AttentionMatrix
    ) {
      const tileColumns = HEAD_COUNT * attentionTiles * LIGHTGLUE_ATTENTION_TILE_WORDS;
      const partial = stageFloats(`${stage}-tiles`, side, tileColumns);
      const context = stageFloats(`${stage}-context`, side, DIMENSIONS);
      run(`${stage}-tiles`, side, HEAD_COUNT * attentionTiles * LANES, {
        guardIndex: false,
        bindings: [
          binding('state', state),
          binding('queries', query.view),
          binding('keys', key.view),
          binding('values', value.view),
          binding('tiles', partial, 'read_write')
        ],
        declarations:
          LIGHTGLUE_REDUCTIONS_WGSL +
          NEURAL_POWER_OF_TWO_SCALE_WGSL +
          `\nvar<workgroup> attentionWeight: array<f32, ${LIGHTGLUE_ATTENTION_TILE}>;`,
        body: `
  let group = index / ${LANES}u;
  let lane = index % ${LANES}u;
  let row = group / ${HEAD_COUNT * attentionTiles}u;
  let head = (group / ${attentionTiles}u) % ${HEAD_COUNT}u;
  let columnBase = (group % ${attentionTiles}u) * ${LIGHTGLUE_ATTENTION_TILE}u;
  let column = columnBase + lane;
  let present = row < ${running(side)} && column < ${running(other)};
  var logit = NEGATIVE_FLOOR;
  if (present) {
    let queryBase = queriesOffset + row * ${query.stride}u + head * ${HEAD_DIMENSIONS}u + ${query.start}u;
    let keyBase = keysOffset + column * ${key.stride}u + head * ${HEAD_DIMENSIONS}u + ${key.start}u;
    var product = 0.0;
    for (var component = 0u; component < ${HEAD_DIMENSIONS}u; component++) {
      let scaledQuery = shrinkNeuralValue(queries[queryBase + component], ${ATTENTION_SCALE_EXPONENT});
      product += scaledQuery * keys[keyBase + component];
    }
    logit = product;
  }
  let maximum = groupMaximum(logit, lane);
  var weight = 0.0;
  if (present) { weight = exp(logit - maximum); }
  let denominator = groupSum(weight, lane);
  attentionWeight[lane] = weight / max(denominator, 1e-30);
  workgroupBarrier();
  if (row < ${running(side)}) {
    let count = min(${LIGHTGLUE_ATTENTION_TILE}u, ${running(other)} - min(columnBase, ${running(other)}));
    var mean = 0.0;
    for (var keyLane = 0u; keyLane < count; keyLane++) {
      let valueIndex = valuesOffset + (columnBase + keyLane) * ${value.stride}u +
        head * ${HEAD_DIMENSIONS}u + ${value.start}u + lane;
      mean += attentionWeight[keyLane] * values[valueIndex];
    }
    let base = tilesOffset + group * ${LIGHTGLUE_ATTENTION_TILE_WORDS}u;
    tiles[base + 2u + lane] = mean;
    if (lane == 0u) { tiles[base] = maximum; tiles[base + 1u] = denominator; }
  }`
      });
      run(`${stage}-merge`, side, DIMENSIONS, {
        bindings: [
          binding('state', state),
          binding('tiles', partial),
          binding('result', context, 'read_write')
        ],
        body: `
  let row = index / ${DIMENSIONS}u;
  if (row >= ${running(side)}) { return; }
  let head = (index / ${HEAD_DIMENSIONS}u) % ${HEAD_COUNT}u;
  let lane = index % ${HEAD_DIMENSIONS}u;
  let tilesUsed = (${running(other)} + ${LIGHTGLUE_ATTENTION_TILE - 1}u) / ${LIGHTGLUE_ATTENTION_TILE}u;
  let first = tilesOffset + (row * ${HEAD_COUNT}u + head) * ${attentionTiles * LIGHTGLUE_ATTENTION_TILE_WORDS}u;
  var maximum = tiles[first];
  var mean = tiles[first + 2u + lane];
  var mass = tiles[first + 1u];
  for (var tile = 1u; tile < tilesUsed; tile++) {
    let base = first + tile * ${LIGHTGLUE_ATTENTION_TILE_WORDS}u;
    let nextMaximum = max(maximum, tiles[base]);
    let previousMass = mass * exp(maximum - nextMaximum);
    let tileMass = tiles[base + 1u] * exp(tiles[base] - nextMaximum);
    mass = previousMass + tileMass;
    let divisor = max(mass, 1e-30);
    mean = mean * (previousMass / divisor) + tiles[base + 2u + lane] * (tileMass / divisor);
    maximum = nextMaximum;
  }
  result[resultOffset + index] = mean;`
      });
      observe(`${prefix}-${stage}-context-${side}`, context);
      return context;
    }

    const selfFeatures = SIDES.map(side => {
      observe(`${prefix}-input-row-map-${side}`, activeRows[side]);
      const compact = stageFloats('compact', side, DIMENSIONS);
      run('gather', side, DIMENSIONS, {
        bindings: [
          binding('state', state),
          binding('rows', activeRows[side]),
          binding('embeddings', embeddings[side]),
          binding('result', compact, 'read_write')
        ],
        body: `
  let row = index / ${DIMENSIONS}u;
  if (row >= ${running(side)}) { return; }
  let original = rows[rowsOffset + row];
  result[resultOffset + index] = embeddings[embeddingsOffset + original * ${DIMENSIONS}u + index % ${DIMENSIONS}u];`
      });
      const qkv = linear(side, 'qkv', `${selfName}.Wqkv`, compact);
      const rotated = stageFloats('rotary', side, DIMENSIONS * 3);
      const fourier = LIGHTGLUE_PROJECTION_WEIGHTS.get('posenc.Wr.weight');
      const {width, height} = side === 0 ? plan.first : plan.second;
      run('rotary', side, DIMENSIONS * 3, {
        bindings: [
          binding('state', state),
          binding('qkv', qkv),
          binding('rows', activeRows[side]),
          binding('coordinates', features[side].coordinates),
          binding('weights', weights.projection),
          binding('result', rotated, 'read_write')
        ],
        body: `
  let row = index / ${DIMENSIONS * 3}u;
  if (row >= ${running(side)}) { return; }
  let value = qkv[qkvOffset + index];
  let column = index % ${DIMENSIONS * 3}u;
  if (column >= ${DIMENSIONS * 2}u) { result[resultOffset + index] = value; return; }
  let pair = (column % ${HEAD_DIMENSIONS}u) / 2u;
  let original = rows[rowsOffset + row];
  let location = vec2f(coordinates[coordinatesOffset + original * 2u], coordinates[coordinatesOffset + original * 2u + 1u]);
  let normalized = (location - vec2f(${width}.0, ${height}.0) * 0.5) / (${Math.max(width, height)}.0 * 0.5);
  let basis = weightsOffset + ${fourier.offset}u + pair * 2u;
  let phase = dot(normalized, vec2f(weights[basis], weights[basis + 1u]));
  let sibling = qkv[qkvOffset + (index ^ 1u)];
  result[resultOffset + index] = value * cos(phase) +
    select(-sibling, sibling, column % 2u == 1u) * sin(phase);`
      });
      observe(`${prefix}-rotary-${side}`, rotated);
      const source = {view: rotated, stride: DIMENSIONS * 3, start: 0};
      const context = attention(
        side,
        side,
        'self',
        source,
        {...source, start: DIMENSIONS},
        {...source, start: DIMENSIONS * 2}
      );
      const message = linear(side, 'self-message', `${selfName}.out_proj`, context);
      return feedForward(side, 'self', selfName, compact, message);
    });
    const crossKeys = SIDES.map(side => ({
      view: linear(side, 'cross-qk', `${crossName}.to_qk`, selfFeatures[side]),
      stride: DIMENSIONS,
      start: 0
    }));
    const crossValues = SIDES.map(side => ({
      view: linear(side, 'cross-value', `${crossName}.to_v`, selfFeatures[side]),
      stride: DIMENSIONS,
      start: 0
    }));
    const roundResults = SIDES.map(side => {
      const other: Side = side === 0 ? 1 : 0;
      const context = attention(
        side,
        other,
        'cross',
        crossKeys[side],
        crossKeys[other],
        crossValues[other]
      );
      const message = linear(side, 'cross-message', `${crossName}.to_out`, context);
      const result = feedForward(side, 'cross', crossName, selfFeatures[side], message);
      run('scatter', side, DIMENSIONS, {
        bindings: [
          binding('state', state),
          binding('rows', activeRows[side]),
          binding('source', result),
          binding('embeddings', embeddings[side], 'read_write')
        ],
        body: `
  let row = index / ${DIMENSIONS}u;
  if (row >= ${running(side)}) { return; }
  let original = rows[rowsOffset + row];
  embeddings[embeddingsOffset + original * ${DIMENSIONS}u + index % ${DIMENSIONS}u] = source[sourceOffset + index];`
      });
      return result;
    });

    const last = layer + 1 === maximumIterations;
    if (layer + 1 === LIGHTGLUE_LAYER_COUNT) {
      kernel(`${prefix}-finish`, {
        ...dispatch.control(),
        invocationCount: 1,
        bindings: [binding('state', state, 'read_write')],
        body: `
  if (${running(0)} == 0u) { return; }
  state[stateOffset + ${STATE.iterationCount}u] = ${layer + 1}u;
  state[stateOffset + ${STATE.converged}u] = 1u;
  state[stateOffset + ${STATE.runFirst}u] = 0u;
  state[stateOffset + ${STATE.runSecond}u] = 0u;`
      });
      continue;
    }

    const proposedCounts = words(`${prefix}-proposed-counts`, 3);
    const keepFlags = last
      ? undefined
      : SIDES.map(side => words(`${prefix}-keep-flags-${side}`, capacity));
    kernel(`${prefix}-reset-proposed-counts`, {
      ...dispatch.control(),
      invocationCount: 3,
      bindings: [binding('counters', proposedCounts, 'read_write')],
      body: 'counters[countersOffset + index] = 0u;'
    });
    const confidence = layout.get(`token_confidence.${layer}.token.0.weight`);
    const confidenceBias = layout.get(`token_confidence.${layer}.token.0.bias`);
    const matchability = LIGHTGLUE_ASSIGNMENT_WEIGHTS.get(
      `log_assignment.${layer}.matchability.weight`
    );
    const matchabilityBias = LIGHTGLUE_ASSIGNMENT_WEIGHTS.get(
      `log_assignment.${layer}.matchability.bias`
    );
    const threshold = Math.fround(0.8 + 0.1 * Math.exp((-4 * layer) / LIGHTGLUE_LAYER_COUNT));
    for (const side of SIDES) {
      run('classify', side, 1, {
        bindings: [
          binding('state', state),
          binding('source', roundResults[side]),
          binding('weights', layerWeights),
          {name: 'counters', view: proposedCounts, type: 'atomic<u32>', access: 'read_write'},
          ...(keepFlags
            ? [
                binding('heads', weights.assignment),
                binding('parameters', parameters),
                binding('keepFlags', keepFlags[side], 'read_write')
              ]
            : [])
        ],
        declarations: SIGMOID_WGSL,
        body: `
  if (index >= ${running(side)}) { return; }
  var certainty = weights[weightsOffset + ${confidenceBias.offset}u];
  ${keepFlags ? `var matchable = heads[headsOffset + ${matchabilityBias.offset}u];` : ''}
  for (var channel = 0u; channel < ${DIMENSIONS}u; channel++) {
    let value = source[sourceOffset + index * ${DIMENSIONS}u + channel];
    certainty += value * weights[weightsOffset + ${confidence.offset}u + channel];
    ${keepFlags ? `matchable += value * heads[headsOffset + ${matchability.offset}u + channel];` : ''}
  }
  let confidence = sigmoid(certainty);
  if (confidence < ${threshold}) { _ = atomicAdd(&counters[countersOffset + 2u], 1u); }
  ${
    keepFlags
      ? `let width = parameters[parametersOffset + 3u];
  let keep = width >= 1.0 || confidence <= ${threshold} || sigmoid(matchable) > 1.0 - width;
  keepFlags[keepFlagsOffset + index] = select(0u, 1u, keep);
  if (keep) { _ = atomicAdd(&counters[countersOffset + ${side}u], 1u); }`
      : ''
  }`
      });
    }
    const depthStatus = `
  state[stateOffset + ${STATE.iterationCount}u] = ${layer + 1}u;
  let original = state[stateOffset + ${STATE.originalCount}u];
  let confidence = 1.0 - f32(counters[countersOffset + 2u]) / f32(original);
  let depthStop = confidence > parameters[parametersOffset + 2u];`;
    if (!keepFlags) {
      // The last available confidence head still gets to stop the matcher. Width pruning
      // prepares the next transformer layer, so it only runs when another layer can execute.
      kernel(`${prefix}-budget`, {
        ...dispatch.control(),
        invocationCount: 1,
        bindings: [
          binding('counters', proposedCounts),
          binding('parameters', parameters),
          binding('state', state, 'read_write')
        ],
        body: `${depthStatus}
  state[stateOffset + ${STATE.converged}u] = select(0u, 1u, depthStop);
  state[stateOffset + ${STATE.iterationLimitReached}u] = select(1u, 0u, depthStop);
  state[stateOffset + ${STATE.runFirst}u] = 0u;
  state[stateOffset + ${STATE.runSecond}u] = 0u;`
      });
      continue;
    }
    const next = layerDispatch[layer + 1];
    kernel(`${prefix}-adapt`, {
      ...dispatch.control(),
      invocationCount: 1,
      bindings: [
        binding('counters', proposedCounts),
        binding('parameters', parameters),
        binding('state', state, 'read_write'),
        widthDispatch.bind('widthDispatch'),
        next.bind('nextDispatch')
      ],
      declarations:
        getLightGlueDispatchWriter('widthDispatch') + getLightGlueDispatchWriter('nextDispatch'),
      body: `${depthStatus}
  let previousFirst = ${running(0)};
  let previousSecond = ${running(1)};
  let firstCount = select(counters[countersOffset], previousFirst, depthStop);
  let secondCount = select(counters[countersOffset + 1u], previousSecond, depthStop);
  let havePair = firstCount != 0u && secondCount != 0u;
  let running = !depthStop && havePair;
  let nextFirst = select(0u, firstCount, running);
  let nextSecond = select(0u, secondCount, running);
  let compactFirst = select(0u, previousFirst, running && firstCount < previousFirst);
  let compactSecond = select(0u, previousSecond, running && secondCount < previousSecond);
  state[stateOffset + ${STATE.activeFirst}u] = firstCount;
  state[stateOffset + ${STATE.activeSecond}u] = secondCount;
  state[stateOffset + ${STATE.previousFirst}u] = previousFirst;
  state[stateOffset + ${STATE.previousSecond}u] = previousSecond;
  state[stateOffset + ${STATE.runFirst}u] = nextFirst;
  state[stateOffset + ${STATE.runSecond}u] = nextSecond;
  state[stateOffset + ${STATE.converged}u] = select(1u, 0u, running);
  ${widthDispatch.write('widthDispatch', 'compactFirst', 'compactSecond')}
  ${next.write('nextDispatch', 'nextFirst', 'nextSecond')}`
    });
    for (const side of SIDES) {
      const tileTotals = words(`${prefix}-width-tile-totals-${side}`, attentionTiles);
      const localRanks = words(`${prefix}-width-ranks-${side}`, capacity);
      const nextRows = words(`${prefix}-next-rows-${side}`, capacity);
      const previousCount = `state[stateOffset + ${STATE.previousFirst + side}u]`;
      const compact = (stage: string, props: KernelProps) =>
        gated(`${prefix}-width-${stage}-${side}`, side, widthDispatch, 1, props);
      compact('local-scan', {
        guardIndex: false,
        bindings: [
          binding('state', state),
          binding('keepFlags', keepFlags[side]),
          binding('ranks', localRanks, 'read_write'),
          binding('tileTotals', tileTotals, 'read_write')
        ],
        declarations: `var<workgroup> scanValues: array<u32, ${LANES}>;`,
        body: `
  let lane = index % ${LANES}u;
  var keep = 0u;
  if (index < ${previousCount}) { keep = keepFlags[keepFlagsOffset + index]; }
  scanValues[lane] = keep;
  workgroupBarrier();
  for (var stride = 1u; stride < ${LANES}u; stride <<= 1u) {
    var addend = 0u;
    if (lane >= stride) { addend = scanValues[lane - stride]; }
    workgroupBarrier();
    scanValues[lane] += addend;
    workgroupBarrier();
  }
  if (index < ${previousCount}) { ranks[ranksOffset + index] = scanValues[lane] - keep; }
  let tile = index / ${LANES}u;
  if (lane == ${LANES - 1}u && tile * ${LANES}u < ${previousCount}) {
    tileTotals[tileTotalsOffset + tile] = scanValues[lane];
  }`
      });
      compact('scatter', {
        guardIndex: false,
        bindings: [
          binding('state', state),
          binding('keepFlags', keepFlags[side]),
          binding('ranks', localRanks),
          binding('tileTotals', tileTotals),
          binding('rows', activeRows[side]),
          binding('nextRows', nextRows, 'read_write')
        ],
        declarations: `var<workgroup> prefixSums: array<u32, ${LANES}>;`,
        body: `
  let lane = index % ${LANES}u;
  let tile = index / ${LANES}u;
  var sum = 0u;
  for (var preceding = lane; preceding < min(tile, ${attentionTiles}u); preceding += ${LANES}u) {
    sum += tileTotals[tileTotalsOffset + preceding];
  }
  prefixSums[lane] = sum;
  workgroupBarrier();
  for (var stride = ${LANES / 2}u; stride != 0u; stride >>= 1u) {
    if (lane < stride) { prefixSums[lane] += prefixSums[lane + stride]; }
    workgroupBarrier();
  }
  if (index < ${previousCount} && keepFlags[keepFlagsOffset + index] != 0u) {
    let slot = prefixSums[0] + ranks[ranksOffset + index];
    nextRows[nextRowsOffset + slot] = rows[rowsOffset + index];
  }`
      });
      compact('adopt', {
        bindings: [
          binding('state', state),
          binding('nextRows', nextRows),
          binding('rows', activeRows[side], 'read_write')
        ],
        body: `if (index < ${running(side)}) { rows[rowsOffset + index] = nextRows[nextRowsOffset + index]; }`
      });
    }
  }

  for (const [layer, dispatch] of layerDispatch.entries()) {
    observe(`round-dispatch-${layer}`, dispatch.view);
  }
  observe('width-dispatch', widthDispatch.view);
  kernel('finalize-live-counts', {
    invocationCount: 1,
    bindings: [binding('state', state, 'read_write'), assignmentDispatch.bind('finalDispatch')],
    declarations: getLightGlueDispatchWriter('finalDispatch'),
    body: `
  if (${active(0)} == 0u || ${active(1)} == 0u) {
    state[stateOffset] = 0u;
    state[stateOffset + 1u] = 0u;
  }
  ${assignmentDispatch.write('finalDispatch', active(0), active(1))}`
  });
  const final = (stage: string, side: Side, perRow: number, props: KernelProps) =>
    gated(`assignment-${stage}-${side}`, side, assignmentDispatch, perRow, props);
  const projected = SIDES.map(side =>
    floats(`assignment-projected-${side}`, capacity * DIMENSIONS)
  );
  const logMatch = SIDES.map(side => floats(`assignment-matchability-${side}`, capacity));
  const scaleWeight = LIGHTGLUE_ASSIGNMENT_WEIGHTS.get('log_assignment.0.final_proj.weight');
  const scaleBias = LIGHTGLUE_ASSIGNMENT_WEIGHTS.get('log_assignment.0.final_proj.bias');
  const matchWeight = LIGHTGLUE_ASSIGNMENT_WEIGHTS.get('log_assignment.0.matchability.weight');
  const matchBias = LIGHTGLUE_ASSIGNMENT_WEIGHTS.get('log_assignment.0.matchability.bias');
  for (const side of SIDES) {
    const headBindings = [
      binding('state', state),
      binding('rows', activeRows[side]),
      binding('embeddings', embeddings[side]),
      binding('weights', weights.assignment)
    ];
    const headInput = `
  if (row >= ${active(side)}) { return; }
  let original = rows[rowsOffset + row];
  let layer = state[stateOffset + ${STATE.iterationCount}u] - 1u;
  let weightsBase = weightsOffset + layer * ${LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH}u;
  let inputBase = embeddingsOffset + original * ${DIMENSIONS}u;`;
    final('projection', side, DIMENSIONS, {
      bindings: [...headBindings, binding('result', projected[side], 'read_write')],
      body: `
  let row = index / ${DIMENSIONS}u;
  ${headInput}
  let column = index % ${DIMENSIONS}u;
  let weightBase = weightsBase + ${scaleWeight.offset}u + column * ${DIMENSIONS}u;
  var value = weights[weightsBase + ${scaleBias.offset}u + column];
  for (var channel = 0u; channel < ${DIMENSIONS}u; channel++) {
    value += embeddings[inputBase + channel] * weights[weightBase + channel];
  }
  result[resultOffset + index] = value * ${ASSIGNMENT_PROJECTION_SCALE};`
    });
    final('log-matchability', side, 1, {
      bindings: [...headBindings, binding('result', logMatch[side], 'read_write')],
      declarations: LIGHTGLUE_SMALL_LOG_ONE_PLUS_WGSL,
      body: `
  let row = index;
  ${headInput}
  var value = weights[weightsBase + ${matchBias.offset}u];
  for (var channel = 0u; channel < ${DIMENSIONS}u; channel++) {
    value += embeddings[inputBase + channel] * weights[weightsBase + ${matchWeight.offset}u + channel];
  }
  let correction = exp(-abs(value));
  let penalty = select(log(1.0 + correction), smallLogOnePlus(correction), correction <= 0.0625);
  result[resultOffset + index] = min(value, 0.0) - penalty;`
    });
  }

  const similarities = floats('assignment-similarity', capacity ** 2);
  final('similarity', 0, capacity, {
    bindings: [
      binding('state', state),
      binding('first', projected[0]),
      binding('second', projected[1]),
      binding('result', similarities, 'read_write')
    ],
    body: `
  let row = index / ${capacity}u;
  let column = index % ${capacity}u;
  if (row >= ${active(0)} || column >= ${active(1)}) { return; }
  let firstBase = firstOffset + row * ${DIMENSIONS}u;
  let secondBase = secondOffset + column * ${DIMENSIONS}u;
  var value = 0.0;
  for (var channel = 0u; channel < ${DIMENSIONS}u; channel++) {
    value += first[firstBase + channel] * second[secondBase + channel];
  }
  result[resultOffset + index] = value;`
  });
  const normalization = SIDES.map(side => floats(`assignment-normalization-${side}`, capacity * 2));
  const matrixIndex = (side: Side, row: string, column: string) =>
    side === 0 ? `${row} * ${capacity}u + ${column}` : `${column} * ${capacity}u + ${row}`;
  for (const side of SIDES) {
    const other: Side = side === 0 ? 1 : 0;
    const partial = floats(`assignment-normalization-tiles-${side}`, capacity * attentionTiles * 2);
    final('normalize-tiles', side, tileInvocations, {
      guardIndex: false,
      bindings: [
        binding('state', state),
        binding('similarity', similarities),
        binding('partial', partial, 'read_write')
      ],
      declarations: LIGHTGLUE_REDUCTIONS_WGSL,
      body: `
  let group = index / ${LANES}u;
  let lane = index % ${LANES}u;
  let row = group / ${attentionTiles}u;
  let firstColumn = (group % ${attentionTiles}u) * ${LANES}u;
  let column = firstColumn + lane;
  let present = row < ${active(side)} && column < ${active(other)};
  var value = NEGATIVE_FLOOR;
  if (present) { value = similarity[similarityOffset + ${matrixIndex(side, 'row', 'column')}]; }
  let maximum = groupMaximum(value, lane);
  let sum = groupSum(select(0.0, exp(value - maximum), present), lane);
  if (lane == 0u && row < ${active(side)} && firstColumn < ${active(other)}) {
    partial[partialOffset + group * 2u] = maximum;
    partial[partialOffset + group * 2u + 1u] = sum;
  }`
    });
    // At most 16 summaries per lane even at the uint32 indexing ceiling for K² storage.
    final('normalize', side, LANES, {
      guardIndex: false,
      bindings: [
        binding('state', state),
        binding('partial', partial),
        binding('result', normalization[side], 'read_write')
      ],
      declarations: LIGHTGLUE_REDUCTIONS_WGSL,
      body: `
  let row = index / ${LANES}u;
  let lane = index % ${LANES}u;
  let tilesUsed = (${active(other)} + ${LANES - 1}u) / ${LANES}u;
  let present = row < ${active(side)};
  let base = partialOffset + row * ${attentionTiles * 2}u;
  var maximum = NEGATIVE_FLOOR;
  if (present) {
    for (var tile = lane; tile < tilesUsed; tile += ${LANES}u) {
      maximum = max(maximum, partial[base + tile * 2u]);
    }
  }
  let sharedMaximum = groupMaximum(maximum, lane);
  var sum = 0.0;
  if (present) {
    for (var tile = lane; tile < tilesUsed; tile += ${LANES}u) {
      let tileOffset = base + tile * 2u;
      sum += partial[tileOffset + 1u] * exp(partial[tileOffset] - sharedMaximum);
    }
  }
  let denominator = groupSum(sum, lane);
  if (present && lane == 0u) {
    result[resultOffset + row * 2u] = sharedMaximum;
    result[resultOffset + row * 2u + 1u] = log(denominator);
  }`
    });
    observe(`assignment-normalization-${side}`, normalization[side]);
  }
  const columnBindings = [
    binding('similarity', similarities),
    binding('firstNorm', normalization[0]),
    binding('secondNorm', normalization[1]),
    binding('firstMatch', logMatch[0]),
    binding('secondMatch', logMatch[1])
  ];
  const logScore = `
fn logAssignment(row: u32, column: u32) -> f32 {
  let value = similarity[similarityOffset + row * ${capacity}u + column];
  let first = firstNormOffset + row * 2u;
  let second = secondNormOffset + column * 2u;
  // Pin the float32 differences before adding the small log-denominators. Inlining alone lets
  // Metal regroup the subtractions and round away log(2) for a constant matrix of large logits.
  let roundingZero = state[stateOffset + ${STATE.roundingZero}u];
  let rowShift = bitcast<f32>(bitcast<u32>(value - firstNorm[first]) ^ roundingZero);
  let columnShift = bitcast<f32>(bitcast<u32>(value - secondNorm[second]) ^ roundingZero);
  return (rowShift - firstNorm[first + 1u]) +
    (columnShift - secondNorm[second + 1u]) +
    firstMatch[firstMatchOffset + row] + secondMatch[secondMatchOffset + column];
}`;
  const best = SIDES.map(side => words(`assignment-best-${side}`, capacity));
  for (const side of SIDES) {
    const other: Side = side === 0 ? 1 : 0;
    const tileBest = words(`assignment-best-tiles-${side}`, capacity * attentionTiles);
    const scoreAt = `logAssignment(${side === 0 ? 'row, column' : 'column, row'})`;
    // Stable active row maps make compact indices and original row IDs share the same ordering.
    final('argmax-tiles', side, tileInvocations, {
      guardIndex: false,
      bindings: [
        binding('state', state),
        ...columnBindings,
        binding('result', tileBest, 'read_write')
      ],
      declarations: logScore + LIGHTGLUE_ARGMAX_WGSL,
      body: `
  let group = index / ${LANES}u;
  let lane = index % ${LANES}u;
  let row = group / ${attentionTiles}u;
  let firstColumn = (group % ${attentionTiles}u) * ${LANES}u;
  let column = firstColumn + lane;
  var value = -3.402823e38;
  var candidate = MISSING_ROW;
  if (row < ${active(side)} && column < ${active(other)}) {
    let score = ${scoreAt};
    if (better(score, column, value, candidate)) { value = score; candidate = column; }
  }
  let winner = groupArgmax(value, candidate, candidate, lane);
  if (lane == 0u && row < ${active(side)} && firstColumn < ${active(other)}) {
    result[resultOffset + group] = winner;
  }`
    });
    final('argmax', side, LANES, {
      guardIndex: false,
      bindings: [
        binding('state', state),
        ...columnBindings,
        binding('tileBest', tileBest),
        binding('result', best[side], 'read_write')
      ],
      declarations: logScore + LIGHTGLUE_ARGMAX_WGSL,
      body: `
  let row = index / ${LANES}u;
  let lane = index % ${LANES}u;
  let tilesUsed = (${active(other)} + ${LANES - 1}u) / ${LANES}u;
  let present = row < ${active(side)};
  var value = -3.402823e38;
  var candidate = MISSING_ROW;
  if (present) {
    for (var tile = lane; tile < tilesUsed; tile += ${LANES}u) {
      let column = tileBest[tileBestOffset + row * ${attentionTiles}u + tile];
      if (column < ${active(other)}) {
        let score = ${scoreAt};
        if (better(score, column, value, candidate)) { value = score; candidate = column; }
      }
    }
  }
  let winner = groupArgmax(value, candidate, candidate, lane);
  if (present && lane == 0u) { result[resultOffset + row] = winner; }`
    });
  }

  const flags = words('mutual-flags', capacity);
  const partners = words('mutual-partners', capacity);
  const pairScores = floats('mutual-scores', capacity);
  kernel('clear-mutual-flags', {
    invocationCount: capacity,
    bindings: [binding('flags', flags, 'read_write')],
    body: 'flags[flagsOffset + index] = 0u;'
  });
  // This kernel uses nine logical inputs if it recomputes assignment. Produce the two scores
  // in the argmax space first, then test mutuality and scatter by original left row.
  const bestScores = floats('assignment-best-log-scores', capacity);
  final('score-best', 0, 1, {
    bindings: [
      binding('state', state),
      ...columnBindings,
      binding('best', best[0]),
      binding('result', bestScores, 'read_write')
    ],
    declarations: logScore,
    body: `
  if (index >= ${active(0)}) { return; }
  let column = best[bestOffset + index];
  if (column < ${active(1)}) {
    result[resultOffset + index] = logAssignment(index, column);
  }`
  });
  final('mutual', 0, 1, {
    bindings: [
      binding('state', state),
      binding('firstBest', best[0]),
      binding('secondBest', best[1]),
      binding('scores', bestScores),
      binding('firstRows', activeRows[0]),
      binding('parameters', parameters),
      binding('flags', flags, 'read_write')
    ],
    declarations: LIGHTGLUE_SMALL_LOG_ONE_PLUS_WGSL,
    body: `
  if (index >= ${active(0)}) { return; }
  let column = firstBest[firstBestOffset + index];
  if (column >= ${active(1)} || secondBest[secondBestOffset + column] != index) { return; }
  let score = scores[scoresOffset + index];
  let threshold = parameters[parametersOffset + 1u];
  // Compare before exp rounds the confidence near one. Near-one cutoffs also need
  // the small-argument polynomial so the log preserves individual float32 steps.
  if (threshold >= 0.9375) {
    if (!(score > smallLogOnePlus(threshold - 1.0))) { return; }
  } else if (!(exp(score) > threshold)) { return; }
  let original = firstRows[firstRowsOffset + index];
  flags[flagsOffset + original] = 1u;
`
  });
  final('scatter-pairs', 0, 1, {
    bindings: [
      binding('state', state),
      binding('best', best[0]),
      binding('scores', bestScores),
      binding('firstRows', activeRows[0]),
      binding('secondRows', activeRows[1]),
      binding('flags', flags),
      binding('partners', partners, 'read_write'),
      binding('result', pairScores, 'read_write')
    ],
    declarations: SMALL_EXPM1_WGSL,
    body: `
  if (index >= ${active(0)}) { return; }
  let original = firstRows[firstRowsOffset + index];
  if (flags[flagsOffset + original] == 0u) { return; }
  let column = best[bestOffset + index];
  let score = scores[scoresOffset + index];
  partners[partnersOffset + original] = secondRows[secondRowsOffset + column];
  if (score >= -0.0625) {
    result[resultOffset + original] = 1.0 + smallExpm1(score);
  } else {
    result[resultOffset + original] = exp(score);
  }`
  });
  const ranks = words('pair-ranks', capacity);
  nodes.push(
    ...new GPUScan({id: `${plan.id}-pair-scan`, input: flags, output: ranks}).getCommandNodes(graph)
  );
  const required = words('required-pairs', 1);
  kernel('total-matches', {
    invocationCount: 1,
    bindings: [
      binding('ranks', ranks),
      binding('flags', flags),
      binding('result', required, 'read_write')
    ],
    body: `result[resultOffset] = ranks[ranksOffset + ${capacity - 1}u] + flags[flagsOffset + ${capacity - 1}u];`
  });
  const output = plan.output.matches;
  for (const [label, source, target] of [
    ['leftRows', undefined, output.leftRows],
    ['rightRows', partners, output.rightRows],
    ['scores', pairScores, output.scores]
  ] as const) {
    kernel(`output-${label}`, {
      invocationCount: capacity,
      bindings: [
        binding('flags', flags),
        binding('ranks', ranks),
        ...(source ? [binding('source', source)] : []),
        binding('destination', target, 'read_write')
      ],
      body: `
  let rank = ranks[ranksOffset + index];
  if (flags[flagsOffset + index] != 0u && rank < ${output.capacity}u) {
    destination[destinationOffset + rank] = ${source ? 'source[sourceOffset + index]' : 'index'};
  }`
    });
  }
  copy('output-required-matches', required, output.status.requiredCount);
  for (const label of ['iterationCount', 'converged', 'iterationLimitReached'] as const) {
    copy(`output-${label}`, state, output.status[label], STATE[label]);
  }
  for (const label of ['count', 'overflow', 'complete'] as const) {
    const target = output.status[label];
    if (!target) continue;
    const complete = label === 'complete';
    const total = 'required[requiredOffset]';
    const outputValue =
      label === 'count'
        ? `min(${total}, ${output.capacity}u)`
        : label === 'overflow'
          ? `select(0u, 1u, ${total} > ${output.capacity}u)`
          : `select(0u, 1u, ${total} <= ${output.capacity}u &&
      state[stateOffset + ${STATE.converged}u] != 0u &&
      firstInvalid[firstInvalidOffset] == 0u && secondInvalid[secondInvalidOffset] == 0u)`;
    kernel(`output-match-${label}`, {
      invocationCount: 1,
      bindings: [
        binding('required', required),
        ...(complete
          ? [
              binding('state', state),
              binding('firstInvalid', features[0].invalidCount),
              binding('secondInvalid', features[1].invalidCount)
            ]
          : []),
        binding('destination', target, 'read_write')
      ],
      body: `destination[destinationOffset] = ${outputValue};`
    });
  }
}
