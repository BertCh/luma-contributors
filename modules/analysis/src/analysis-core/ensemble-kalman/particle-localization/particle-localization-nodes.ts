// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {fp64arithmetic} from '@luma.gl/shaders';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../kernels/gpu-contributor-utils';
import {SEGMENT_WORKGROUP_SIZE} from '../../kernels/sorted-segment-sums';
import {createSpatialStatisticsParameterNodes} from '../../kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../kernels/wgsl-kernel-nodes';
import type {ParticleLocalizationState} from './gpu-particle-filter-localization';
import {
  COMBINE_DECLARATIONS_WGSL,
  getCombineParticleWeightsWGSL,
  getParticleScoreDeclarations,
  getScoreParticlesWGSL,
  MASS_DECLARATIONS_WGSL,
  MOMENT_DECLARATIONS_WGSL,
  PARTICLE_DIAGNOSTICS_WGSL,
  PARTICLE_LOCALIZATION_MOMENT_COUNT,
  POSTERIOR_DECLARATIONS_WGSL,
  PREPARE_MASSES_WGSL,
  PROPAGATE_PARTICLES_WGSL,
  PROPAGATION_DECLARATIONS_WGSL,
  PUBLISH_POSTERIOR_WGSL,
  PUBLISH_STATE_WGSL,
  PUBLISH_STATUS_WGSL,
  PUBLISH_SUMMARY_WGSL,
  RANGE_REFERENCE_DECLARATIONS_WGSL,
  RANGE_VALIDATION_DECLARATIONS_WGSL,
  REDUCE_MOMENT_PARTIALS_WGSL,
  REDUCE_PARTICLE_MOMENTS_WGSL,
  SELECT_RANGE_REFERENCE_WGSL,
  STATE_DECLARATIONS_WGSL,
  SUMMARY_DECLARATIONS_WGSL,
  VALIDATE_RANGE_OBSERVATION_WGSL
} from './particle-localization-kernels';
import {PARTICLE_LOCALIZATION_AFFINE_COUNT} from './particle-localization-parameters';

// Log posterior peak, invalid count, occupancy peak or range reference high limb, range
// reference low limb, range validity, and a runtime-zero word for rounded difference.
const PARTICLE_DIAGNOSTIC_WORD_COUNT = 6;
const PARTICLE_STATE_SUMMARY_WORD_COUNT = 2;

/** @internal Declare one complete, replayable filter step. */
export function getParticleLocalizationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  state: ParticleLocalizationState
): GPUCommandNode<Parameters>[] {
  const {particleCount, poses, weights, observation, parameters, randomKey, output} = state;
  const operation = 'GPUParticleFilterLocalization';
  const momentTileCount = Math.ceil(particleCount / SEGMENT_WORKGROUP_SIZE);
  const momentPartialCount = momentTileCount * PARTICLE_LOCALIZATION_MOMENT_COUNT;
  const occupancy = observation.kind === 'occupancy';
  const scratchWords = {
    candidates: particleCount * 4,
    diagnostics: PARTICLE_DIAGNOSTIC_WORD_COUNT,
    scores: particleCount * (occupancy ? 1 : 2),
    'resample masses': particleCount,
    prefixes: particleCount,
    'moment partials': momentPartialCount,
    moments: PARTICLE_LOCALIZATION_MOMENT_COUNT,
    'state summary': PARTICLE_STATE_SUMMARY_WORD_COUNT,
    ...(occupancy ? {'raster affine': PARTICLE_LOCALIZATION_AFFINE_COUNT} : {})
  };
  for (const [name, words] of Object.entries(scratchWords)) {
    const byteLength = words * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, 'reduce particleCount');
    validateMaximumCount(id, `${name} byteLength`, byteLength, graph.device.limits.maxBufferSize);
  }
  const limits = graph.device.limits;
  validateMaximumCount(
    id,
    'state publication storage bindings',
    8,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'moment workgroup size',
    SEGMENT_WORKGROUP_SIZE,
    limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'moment workgroup invocations',
    SEGMENT_WORKGROUP_SIZE,
    limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'moment workgroup storage bytes',
    SEGMENT_WORKGROUP_SIZE * Float32Array.BYTES_PER_ELEMENT,
    limits.maxComputeWorkgroupStorageSize
  );

  // Largest power of two that leaves total mass <= 2^31. At most 24 bits are useful for float32
  // relative weights. At least one finite log score attains the peak and receives MASS_SCALE.
  const massScale = 2 ** Math.min(24, Math.floor(Math.log2(2 ** 31 / particleCount)));
  const constants = /* wgsl */ `
const PARTICLE_COUNT = ${particleCount}u;
const MASS_SCALE = ${massScale}u;
const MOMENT_TILE_COUNT = ${momentTileCount}u;
${PARTICLE_DIAGNOSTICS_WGSL}
`;
  const createNode = (
    suffix: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) =>
    createWGSLKernelNode(graph, {
      ...options,
      id: `${id}-${suffix}`,
      operation,
      variant: suffix,
      declarations: constants + (options.declarations ?? '')
    });

  const candidates = createTransientView(graph, `${id}-candidates`, 'float32x4', particleCount);
  const diagnostics = createTransientView(
    graph,
    `${id}-diagnostics`,
    'uint32',
    PARTICLE_DIAGNOSTIC_WORD_COUNT
  );
  const scores = createTransientView(
    graph,
    `${id}-scores`,
    occupancy ? 'float32' : 'float32x2',
    particleCount
  );
  const resampleMasses = createTransientView(
    graph,
    `${id}-resample-masses`,
    'uint32',
    particleCount
  );
  const prefixes = createTransientView(graph, `${id}-prefixes`, 'uint32', particleCount);
  const momentPartials = createTransientView(
    graph,
    `${id}-moment-partials`,
    'float32',
    momentPartialCount
  );
  const moments = createTransientView(
    graph,
    `${id}-moments`,
    'float32',
    PARTICLE_LOCALIZATION_MOMENT_COUNT
  );
  const stateSummary = createTransientView(
    graph,
    `${id}-state-summary`,
    'float32',
    PARTICLE_STATE_SUMMARY_WORD_COUNT
  );
  const diagnosticBinding = getWGSLKernelBinding('diagnostics', diagnostics, 'atomic');
  const candidateInput = getWGSLKernelBinding('candidates', candidates);
  const candidateOutput = getWGSLKernelBinding('candidates', candidates, 'read_write');
  const parameterBinding = getWGSLKernelBinding('parameters', parameters);
  const randomBinding = getWGSLKernelBinding('randomKey', randomKey);
  const prefixesBinding = getWGSLKernelBinding('prefixes', prefixes);
  const stateSummaryInput = getWGSLKernelBinding('stateSummary', stateSummary);

  const affine =
    observation.kind === 'occupancy'
      ? createSpatialStatisticsParameterNodes(
          graph,
          `${id}-raster-affine`,
          observation.affineParameters
        )
      : undefined;
  const observationInput = getWGSLKernelBinding('observationValues', observation.values);
  const observationBindings = [observationInput];
  if (observation.kind === 'occupancy' && observation.validity) {
    observationBindings.push(getWGSLKernelBinding('observationValidity', observation.validity));
  }
  if (affine) {
    observationBindings.push(getWGSLKernelBinding('affineParameters', affine.parameters));
  }

  return [
    ...(affine?.nodes ?? []),
    createFillNode(graph, {
      id: `${id}-reset`,
      operation,
      view: diagnostics,
      type: 'u32',
      value: '0u'
    }),
    ...(observation.kind === 'range'
      ? [
          createNode('validate-observation', {
            bindings: [observationInput, diagnosticBinding],
            invocationCount: 1,
            declarations: RANGE_VALIDATION_DECLARATIONS_WGSL,
            body: VALIDATE_RANGE_OBSERVATION_WGSL
          })
        ]
      : []),
    createNode('propagate', {
      bindings: [
        getWGSLKernelBinding('priorPoses', poses),
        getWGSLKernelBinding('priorWeights', weights),
        parameterBinding,
        randomBinding,
        candidateOutput,
        diagnosticBinding
      ],
      invocationCount: particleCount,
      declarations: PROPAGATION_DECLARATIONS_WGSL,
      body: PROPAGATE_PARTICLES_WGSL
    }),
    createNode('score', {
      bindings: [
        candidateInput,
        diagnosticBinding,
        getWGSLKernelBinding('scores', scores, 'read_write'),
        ...observationBindings
      ],
      invocationCount: particleCount,
      modules: occupancy ? undefined : [fp64arithmetic],
      declarations: getParticleScoreDeclarations(observation),
      body: getScoreParticlesWGSL(observation.kind)
    }),
    ...(occupancy
      ? []
      : [
          createNode('select-range-reference', {
            bindings: [getWGSLKernelBinding('scores', scores), diagnosticBinding],
            invocationCount: particleCount,
            declarations: RANGE_REFERENCE_DECLARATIONS_WGSL,
            body: SELECT_RANGE_REFERENCE_WGSL
          })
        ]),
    createNode('combine-weights', {
      bindings: [
        candidateOutput,
        diagnosticBinding,
        getWGSLKernelBinding('scores', scores),
        ...(observation.kind === 'range' ? [observationInput] : [])
      ],
      invocationCount: particleCount,
      modules: occupancy ? undefined : [fp64arithmetic],
      declarations: COMBINE_DECLARATIONS_WGSL,
      body: getCombineParticleWeightsWGSL(observation.kind)
    }),
    createNode('prepare-masses', {
      bindings: [
        candidateOutput,
        diagnosticBinding,
        getWGSLKernelBinding('resampleMasses', resampleMasses, 'read_write')
      ],
      invocationCount: particleCount,
      declarations: MASS_DECLARATIONS_WGSL,
      body: PREPARE_MASSES_WGSL
    }),
    ...new GPUScan({
      id: `${id}-prefix-scan`,
      input: resampleMasses,
      output: prefixes,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    createNode('moment-partials', {
      bindings: [
        candidateInput,
        getWGSLKernelBinding('momentPartials', momentPartials, 'read_write')
      ],
      invocationCount: momentPartialCount * SEGMENT_WORKGROUP_SIZE,
      workgroupSize: SEGMENT_WORKGROUP_SIZE,
      guardIndex: false,
      declarations: MOMENT_DECLARATIONS_WGSL,
      body: REDUCE_PARTICLE_MOMENTS_WGSL
    }),
    createNode('moments', {
      bindings: [
        getWGSLKernelBinding('momentPartials', momentPartials),
        getWGSLKernelBinding('moments', moments, 'read_write')
      ],
      invocationCount: PARTICLE_LOCALIZATION_MOMENT_COUNT * SEGMENT_WORKGROUP_SIZE,
      workgroupSize: SEGMENT_WORKGROUP_SIZE,
      guardIndex: false,
      declarations: MOMENT_DECLARATIONS_WGSL,
      body: REDUCE_MOMENT_PARTIALS_WGSL
    }),
    createNode('summarize', {
      bindings: [
        parameterBinding,
        getWGSLKernelBinding('moments', moments),
        getWGSLKernelBinding('estimate', output.estimate, 'read_write'),
        getWGSLKernelBinding('effectiveSampleSize', output.effectiveSampleSize, 'read_write'),
        getWGSLKernelBinding('resampled', output.resampled, 'read_write'),
        getWGSLKernelBinding('stateSummary', stateSummary, 'read_write')
      ],
      invocationCount: 1,
      declarations: SUMMARY_DECLARATIONS_WGSL,
      body: PUBLISH_SUMMARY_WGSL
    }),
    createNode('publish-status', {
      bindings: [
        stateSummaryInput,
        diagnosticBinding,
        getWGSLKernelBinding('statusApproximation', output.status.approximation, 'read_write'),
        getWGSLKernelBinding('statusComplete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('statusInvalidCount', output.status.invalidCount, 'read_write'),
        getWGSLKernelBinding('statusUnresolvedCount', output.status.unresolvedCount, 'read_write')
      ],
      invocationCount: 1,
      body: PUBLISH_STATUS_WGSL
    }),
    createNode('publish-posterior', {
      bindings: [
        candidateInput,
        stateSummaryInput,
        getWGSLKernelBinding('posteriorWeights', output.posteriorWeights, 'read_write')
      ],
      invocationCount: particleCount,
      declarations: POSTERIOR_DECLARATIONS_WGSL,
      body: PUBLISH_POSTERIOR_WGSL
    }),
    createNode('publish-state', {
      bindings: [
        prefixesBinding,
        candidateInput,
        stateSummaryInput,
        randomBinding,
        getWGSLKernelBinding('nextPoses', output.poses, 'read_write'),
        getWGSLKernelBinding('nextWeights', output.weights, 'read_write'),
        getWGSLKernelBinding('ancestorIds', output.ancestorIds, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      invocationCount: particleCount,
      declarations: STATE_DECLARATIONS_WGSL,
      body: PUBLISH_STATE_WGSL
    })
  ];
}
