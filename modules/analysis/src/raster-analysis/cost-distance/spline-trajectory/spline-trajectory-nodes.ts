// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import type {SplineTrajectoryPlan} from './gpu-spline-trajectory-fit';
import {
  getSplineClearanceWGSL,
  SPLINE_BASIS_WGSL,
  SPLINE_CONTROL_WGSL,
  SPLINE_INTERVAL_WGSL,
  SPLINE_SETTINGS_WGSL,
  SPLINE_STATE_WGSL,
  SPLINE_STATE_WORDS,
  SPLINE_STORE_SAMPLE_WGSL
} from './spline-trajectory-kernels';

const OPERATION = 'GPUSplineTrajectoryFit';

export function createSplineTrajectoryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplineTrajectoryPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    sampleCount,
    samplesPerSpan,
    maximumIterations,
    initialControlPoints,
    clearanceValues,
    clearanceValidity,
    clearanceComplete,
    parameters,
    output
  } = plan;
  const controlCount = initialControlPoints.length;
  const intervalCount = sampleCount - 1;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const bind = getWGSLKernelBinding;
  const kernel = (suffix: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(
      createWGSLKernelNode(graph, {...props, id: `${id}-${suffix}`, operation: OPERATION})
    );
  };
  const controls = createTransientView(graph, `${id}-controls`, 'float32x2', controlCount);
  const state = createTransientView(graph, `${id}-state`, 'uint32', SPLINE_STATE_WORDS);
  const results = createTransientView(graph, `${id}-sample-results`, 'float32x4', sampleCount * 2);
  const intervalFlags = createTransientView(graph, `${id}-interval-flags`, 'uint32', intervalCount);
  const unresolved = createTransientView(graph, `${id}-unresolved`, 'uint32', 1);
  const settingsBinding = bind('settings', parameters);
  const readControls = bind('controls', controls);
  const writeControls = bind('controls', controls, 'read_write');
  const readState = bind('state', state);
  const writeState = bind('state', state, 'read_write');
  const clearanceBindings = [
    bind('clearance', clearanceValues),
    ...(clearanceValidity ? [bind('clearanceValidity', clearanceValidity)] : [])
  ];
  const gate =
    maximumIterations > 0 &&
    createWGSLDispatchGate<Parameters>(graph, {
      id: `${id}-iteration-dispatch`,
      operation: OPERATION,
      shapes: [[sampleCount], [controlCount]]
    });
  const rasterShape = 'override WIDTH: u32; override HEIGHT: u32;';
  const controlShape = 'override CONTROL_COUNT: u32; const POSITION_WORDS: u32 = 2u;';
  const samplingShape = 'override SAMPLES_PER_SPAN: u32;';
  const termsLayout = 'const TERMS_WORDS: u32 = 12u;';
  const resultLayout = 'const RESULT_WORDS: u32 = 8u;';
  const rasterConstants = {WIDTH: width, HEIGHT: height, CONTROL_COUNT: controlCount};
  const sampleConstants = {...rasterConstants, SAMPLES_PER_SPAN: samplesPerSpan};
  const sampling =
    rasterShape +
    controlShape +
    samplingShape +
    SPLINE_SETTINGS_WGSL +
    SPLINE_CONTROL_WGSL +
    SPLINE_BASIS_WGSL +
    getSplineClearanceWGSL(Boolean(clearanceValidity));

  // contract-allow: single-invocation validates a control polygon of at most 32 points.
  kernel('initialize', {
    invocationCount: 1,
    bindings: [
      settingsBinding,
      bind('initial', initialControlPoints),
      writeControls,
      writeState,
      ...(clearanceComplete ? [bind('clearanceComplete', clearanceComplete)] : []),
      ...(gate ? [gate.binding] : [])
    ],
    declarations: rasterShape + controlShape + SPLINE_SETTINGS_WGSL + SPLINE_STATE_WGSL,
    constants: rasterConstants,
    body: /* wgsl */ `
      state[stateOffset + USABLE] = 0u;
      state[stateOffset + ITERATION_COUNT] = 0u;
      state[stateOffset + MOVED] = 0u;
      state[stateOffset + CONVERGED] = 0u;
      ${gate ? gate.armWGSL + gate.disarmWGSL : ''}
      if (!usableSettings() ${clearanceComplete ? '|| clearanceComplete[clearanceCompleteOffset] != 1u' : ''}) {
        return;
      }
      // The control polygon has at most 32 entries. The state is committed only after
      // validating the complete polygon and preserving both endpoint coordinates.
      for (var controlIndex = 0u; controlIndex < CONTROL_COUNT; controlIndex++) {
        let word = POSITION_WORDS * controlIndex;
        let point = vec2<f32>(initial[initialOffset + word], initial[initialOffset + word + 1u]);
        if (!isFiniteValue(point.x) || !isFiniteValue(point.y)) { return; }
        let projected = projectControl(point);
        let endpoint = controlIndex == 0u || controlIndex + 1u == CONTROL_COUNT;
        if (endpoint && any(point != projected)) { return; }
        let stored = select(projected, point, endpoint);
        controls[controlsOffset + word] = stored.x;
        controls[controlsOffset + word + 1u] = stored.y;
      }
      state[stateOffset + USABLE] = 1u;
      ${gate ? gate.armWGSL : ''}
    `
  });

  if (gate) {
    const terms = createTransientView(graph, `${id}-sample-terms`, 'float32x4', sampleCount * 3);
    const readTerms = bind('terms', terms);
    const writeTerms = bind('terms', terms, 'read_write');
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      kernel(`objective-terms-${iteration}`, {
        invocationCount: sampleCount,
        ...gate.getGate(0),
        bindings: [settingsBinding, readControls, ...clearanceBindings, writeTerms],
        declarations: sampling + termsLayout,
        constants: sampleConstants,
        body: /* wgsl */ `
          let span = getSpan(index);
          let basis = getBasis(index, span);
          var point = evaluateSpline(span, basis);
          if (index == 0u) {
            point.position = loadControl(0u);
          } else if (index + 1u == INVOCATION_COUNT) {
            point.position = loadControl(CONTROL_COUNT - 1u);
          }
          let pixel = clamp(toRaster(point.position), vec2<f32>(0.0), getGridMaximum());
          let cell = getTileIndex(pixel);
          let tile = readTile(cell);
          var penaltyGradient = vec2<f32>(0.0);
          if (tile.usable) {
            let fraction = pixel - vec2<f32>(cell);
            let residual = max(0.0, getSetting(4u) - interpolateClearance(tile.corners, fraction));
            penaltyGradient = -residual * clearanceGradient(tile.corners, fraction);
          }
          let smoothnessGradient = getSetting(5u) * point.curvature;
          let word = termsOffset + TERMS_WORDS * index;
          terms[word] = penaltyGradient.x;
          terms[word + 1u] = penaltyGradient.y;
          terms[word + 2u] = smoothnessGradient.x;
          terms[word + 3u] = smoothnessGradient.y;
          for (var lane = 0u; lane < 4u; lane++) {
            terms[word + 4u + lane] = basis.weights[lane];
            terms[word + 8u + lane] = basis.curvatures[lane];
          }
        `
      });
      kernel(`project-controls-${iteration}`, {
        invocationCount: controlCount,
        ...gate.getGate(1),
        bindings: [settingsBinding, writeControls, readTerms, bind('state', state, 'atomic')],
        declarations:
          rasterShape +
          controlShape +
          samplingShape +
          SPLINE_SETTINGS_WGSL +
          SPLINE_CONTROL_WGSL +
          SPLINE_STATE_WGSL +
          termsLayout,
        constants: sampleConstants,
        body: /* wgsl */ `
          if (index == 0u || index + 1u == CONTROL_COUNT) { return; }
          let spanCount = CONTROL_COUNT - 3u;
          let firstSpan = index - min(index, 3u);
          let lastSpan = min(index, spanCount - 1u);
          let firstSample = firstSpan * SAMPLES_PER_SPAN;
          let stopSample = (lastSpan + 1u) * SAMPLES_PER_SPAN + u32(lastSpan + 1u == spanCount);
          var gradient = vec2<f32>(0.0);
          // At most four knot spans (65 samples). Gather only this control's support.
          for (var sampleIndex = firstSample; sampleIndex < stopSample; sampleIndex++) {
            let span = min(sampleIndex / SAMPLES_PER_SPAN, spanCount - 1u);
            let lane = index - span;
            let word = termsOffset + TERMS_WORDS * sampleIndex;
            let clearanceTerm = vec2<f32>(terms[word], terms[word + 1u]);
            let curvatureTerm = vec2<f32>(terms[word + 2u], terms[word + 3u]);
            gradient += terms[word + 4u + lane] * clearanceTerm +
              terms[word + 8u + lane] * curvatureTerm;
          }
          gradient /= f32(spanCount * SAMPLES_PER_SPAN + 1u);
          let current = loadControl(index);
          let next = projectControl(current - getSetting(6u) * gradient);
          let word = controlsOffset + POSITION_WORDS * index;
          controls[word] = next.x;
          controls[word + 1u] = next.y;
          if (length(next - current) > getSetting(7u)) {
            atomicOr(&state[stateOffset + MOVED], 1u);
          }
        `
      });
      kernel(`advance-${iteration}`, {
        invocationCount: 1,
        bindings: [writeState, gate.binding],
        declarations: SPLINE_STATE_WGSL,
        body: /* wgsl */ `
          if (state[stateOffset + USABLE] == 0u || state[stateOffset + CONVERGED] != 0u) { return; }
          state[stateOffset + ITERATION_COUNT] += 1u;
          if (state[stateOffset + MOVED] == 0u) {
            state[stateOffset + CONVERGED] = 1u;
            ${gate.disarmWGSL}
          }
          state[stateOffset + MOVED] = 0u;
        `
      });
    }
  }

  kernel('assess-clearance', {
    invocationCount: sampleCount,
    bindings: [
      settingsBinding,
      readControls,
      readState,
      ...clearanceBindings,
      bind('results', results, 'read_write'),
      bind('intervalFlags', intervalFlags, 'read_write')
    ],
    declarations:
      sampling + SPLINE_STATE_WGSL + resultLayout + SPLINE_INTERVAL_WGSL + SPLINE_STORE_SAMPLE_WGSL,
    constants: sampleConstants,
    body: /* wgsl */ `
      let hasInterval = index + 1u < INVOCATION_COUNT;
      if (state[stateOffset + USABLE] == 0u) {
        let missing = vec2<f32>(getNaN());
        storeSample(index, SplinePoint(missing, missing, missing), getNaN(), false);
        if (hasInterval) { intervalFlags[intervalFlagsOffset + index] = 1u; }
        return;
      }
      let point = evaluateSplineSample(index, INVOCATION_COUNT);
      let pixel = clamp(toRaster(point.position), vec2<f32>(0.0), getGridMaximum());
      let cell = getTileIndex(pixel);
      let tile = readTile(cell);
      var residual = getNaN();
      if (tile.usable) {
        residual = max(0.0, getSetting(4u) - interpolateClearance(tile.corners, pixel - vec2<f32>(cell)));
      }
      storeSample(index, point, residual, tile.usable);
      if (hasInterval) {
        let last = evaluateSplineSample(index + 1u, INVOCATION_COUNT);
        intervalFlags[intervalFlagsOffset + index] = u32(!intervalIsClear(point, last));
      }
    `
  });

  nodes.push(
    ...new GPUReduction({
      id: `${id}-count-unresolved`,
      input: intervalFlags,
      output: unresolved,
      operation: 'sum'
    }).getCommandNodes(graph)
  );

  kernel('publish-controls', {
    invocationCount: controlCount,
    bindings: [readControls, readState, bind('controlPoints', output.controlPoints, 'read_write')],
    declarations:
      SPLINE_STATE_WGSL + 'const POSITION_WORDS: u32 = 2u;' + SPLINE_CONTROL_WGSL + GET_NAN_WGSL,
    body: /* wgsl */ `
      var point = vec2<f32>(getNaN());
      if (state[stateOffset + USABLE] == 1u) { point = loadControl(index); }
      let word = controlPointsOffset + POSITION_WORDS * index;
      controlPoints[word] = point.x;
      controlPoints[word + 1u] = point.y;
    `
  });
  kernel('publish-samples', {
    invocationCount: sampleCount,
    bindings: [
      bind('results', results),
      bind('positions', output.positions, 'read_write'),
      bind('derivatives', output.derivatives, 'read_write'),
      bind('secondDerivatives', output.secondDerivatives, 'read_write'),
      bind('residuals', output.constraintResiduals, 'read_write'),
      bind('validity', output.validity, 'read_write')
    ],
    declarations: resultLayout,
    body: /* wgsl */ `
      let word = resultsOffset + RESULT_WORDS * index;
      let destination = 2u * index;
      positions[positionsOffset + destination] = results[word];
      positions[positionsOffset + destination + 1u] = results[word + 1u];
      derivatives[derivativesOffset + destination] = results[word + 2u];
      derivatives[derivativesOffset + destination + 1u] = results[word + 3u];
      secondDerivatives[secondDerivativesOffset + destination] = results[word + 4u];
      secondDerivatives[secondDerivativesOffset + destination + 1u] = results[word + 5u];
      residuals[residualsOffset + index] = results[word + 6u];
      validity[validityOffset + index] = u32(results[word + 7u]);
    `
  });
  const {status} = output;
  kernel('publish-status', {
    invocationCount: 1,
    bindings: [
      readState,
      bind('unresolved', unresolved),
      bind('iterationCountOut', status.iterationCount, 'read_write'),
      bind('convergedOut', status.converged, 'read_write'),
      bind('limitOut', status.iterationLimitReached, 'read_write'),
      bind('unresolvedOut', status.unresolvedCount, 'read_write'),
      bind('completeOut', status.complete, 'read_write'),
      bind('approximationOut', status.approximation, 'read_write')
    ],
    declarations: SPLINE_STATE_WGSL,
    body: /* wgsl */ `
      let usable = state[stateOffset + USABLE] == 1u;
      let count = state[stateOffset + ITERATION_COUNT];
      let converged = state[stateOffset + CONVERGED];
      let unfinished = unresolved[unresolvedOffset];
      iterationCountOut[iterationCountOutOffset] = count;
      convergedOut[convergedOutOffset] = converged;
      limitOut[limitOutOffset] = u32(usable && converged == 0u && count == ${maximumIterations}u);
      unresolvedOut[unresolvedOutOffset] = unfinished;
      completeOut[completeOutOffset] = u32(usable && unfinished == 0u);
      approximationOut[approximationOutOffset] = 1u;
    `
  });
  return nodes;
}
