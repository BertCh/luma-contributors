// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {planAnalysisDispatch} from '../../analysis-core/kernels/analysis-dispatch';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import type {GPUSplatRayGridPort} from './splat-ray-grid-port';
import {
  getSplatRayWalkNodes,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  prepareSplatRayWalk
} from './splat-ray-walk-nodes';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA} from './splat-limits';
import type {GPUSplatScene} from './splat-scene';

/** Maximum directions in the fixed-order serial reduction after the parallel ray walk. @internal */
export const MAXIMUM_SPLAT_DIRECTION_COUNT = 8192;

/** Common settings occupy words 0 through 2 of a product's parameter view. @internal */
export type SplatDirectionTransmittanceSettings = {
  /** Distance from the target to the shifted ray origin. Defaults to zero. */
  startOffset?: number;
  /** Distance from the shifted origin to the ray endpoint. Defaults to 1000 scene units. */
  maximumDistance?: number;
  /** Minimum Gaussian response applied to the ray. Defaults to 1/255. */
  minimumAlpha?: number;
};

/** Packs the common prefix and requires a finite endpoint strictly after the encoded start. @internal */
export function packSplatDirectionTransmittanceSettings(
  id: string,
  {
    startOffset = 0,
    maximumDistance = 1000,
    minimumAlpha = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA
  }: SplatDirectionTransmittanceSettings
): Float32Array {
  validateRequirement(
    id,
    Number.isFinite(Math.fround(startOffset)) && startOffset >= 0,
    'startOffset must be finite float32 in [0, maximum finite float32]'
  );
  validateRequirement(
    id,
    Number.isFinite(Math.fround(maximumDistance)) && Math.fround(maximumDistance) >= 2 ** -126,
    'maximumDistance must be finite float32 in [2^-126, maximum finite float32]'
  );
  validateRequirement(id, minimumAlpha >= 0 && minimumAlpha <= 1, 'minimumAlpha must be in [0, 1]');
  const values = new Float32Array([startOffset, maximumDistance, minimumAlpha]);
  const endpoint = Math.fround(values[0] + values[1]);
  validateRequirement(
    id,
    Number.isFinite(endpoint) && endpoint > values[0],
    'startOffset + maximumDistance must be finite and greater than startOffset in float32'
  );
  return values;
}

/** Reads the shared ray settings, assigns tMin and tMax, and declares invalidDirectionSegment. @internal */
export const SPLAT_DIRECTION_SEGMENT_WGSL = /* wgsl */ `
let startOffset = readParameters(0u);
let maximumDistance = readParameters(1u);
let responseThreshold = readParameters(2u);
// Preserve small offsets by clipping in ray-parameter space.
tMin = startOffset;
tMax = startOffset + maximumDistance;
let invalidDirectionSegment: bool = !isSplatFinite(tMin) || tMin < 0.0 ||
  !isSplatFinite(maximumDistance) || maximumDistance < 0x1p-126f ||
  !isSplatFinite(tMax) || tMax <= tMin ||
  !isSplatFinite(responseThreshold) || responseThreshold < 0.0 || responseThreshold > 1.0;
`;

/** Per-target status bit values shared by sky and solar. @internal */
export const SPLAT_DIRECTION_STATUS = Object.freeze({
  invalidTarget: 1,
  outsideGrid: 2,
  truncatedWalk: 4
});

const PAIR_WORDS = 4;
const MAXIMUM_REDUCTION_NODES = 4;
const INVALID_TARGET_BITS =
  SPLAT_DIRECTION_STATUS.invalidTarget | SPLAT_DIRECTION_STATUS.outsideGrid;
const DIRECTION_STATUS_MASK = INVALID_TARGET_BITS | SPLAT_DIRECTION_STATUS.truncatedWalk;

type ProductView = {
  view: GraphDataView<'float32'>;
  /** Scalar words per target. Defaults to one. */
  stride?: number;
};

/**
 * Product hooks for a walk and its fixed-order reduction.
 * The generated ray hook sees directionIndex and sets direction, sampleWeight, and optionally
 * sampleSector (a small unsigned index). A zero sampleWeight skips the walk. The builder
 * normalizes the direction and computes incidence against the supplied normal or +z.
 * The reducer runs initialize once, accumulate for each sample of a valid target, then finish
 * once. Accumulate sees directionIndex, transmission, sampleWeight, incidence and sampleSector.
 * Finish sees index (target index), targetValid, unitTargetNormal, normalUp (its z component)
 * and missingValue (a quiet NaN). Product view
 * names and their corresponding NameOffset suffix bindings are visible in both hooks.
 * Parameter expressions in either shader use readParameters(word) for supplied and staged views.
 * @internal
 */
export type SplatDirectionTransmittanceProps = {
  id: string;
  operation: string;
  scene: GPUSplatScene;
  rayGrid: GPUSplatRayGridPort;
  targets: GraphDataView<'float32x3'>;
  normals?: GraphDataView<'float32x3'>;
  directionCount: number;
  parameters?: GraphDataView<'float32'>;
  /** Common prefix and any additional product words, used only without parameters. */
  parameterValues?: Float32Array;
  maximumRayCells?: number;
  maximumCellSplats?: number;
  /** At most one extra packed ray input. readName(row) follows the ray walk's accessor protocol. */
  directionInputs?: Readonly<Record<string, GraphDataView<'float32x4'>>>;
  /** Optional module-scope functions/constants for generation. */
  directionDeclarations?: string;
  generateDirection: string;
  /** Optional module-scope functions/constants for reduction. */
  reductionDeclarations?: string;
  initialize?: string;
  accumulate: string;
  finish: string;
  /** Up to four product outputs. WGSL addresses flat words as nameOffset + index * stride. */
  outputs: Readonly<Record<string, ProductView>>;
  validity: GraphDataView<'uint32'>;
  targetStatus: GraphDataView<'uint32'>;
  candidateOverflow: GraphDataView<'uint32'>;
  invalidCount: GraphDataView<'uint32'>;
  /** Optional one-row approximation flag. When supplied this product uses quadrature. */
  approximation?: GraphDataView<'uint32'>;
  /** Publish invalid unmasked scene rows in invalidCount, even when there are no targets. */
  countInvalidSceneRows?: boolean;
};

/** Returns the uniform parameter read for either shader. Defaults are staged in the same layout. @internal */
export function getSplatDirectionParameterExpression(
  _values: Float32Array | undefined,
  word: number
): string {
  return `readParameters(${word}u)`;
}

/** Snapshots product bindings, checks construction limits, and prepares shared unordered traversal. @internal */
export function prepareSplatDirectionTransmittance(props: SplatDirectionTransmittanceProps) {
  const captured = captureConstructionFields(props, [
    'id',
    'operation',
    'scene',
    'rayGrid',
    'targets',
    'normals',
    'directionCount',
    'parameters',
    'parameterValues',
    'maximumRayCells',
    'maximumCellSplats',
    'directionInputs',
    'directionDeclarations',
    'generateDirection',
    'reductionDeclarations',
    'initialize',
    'accumulate',
    'finish',
    'outputs',
    'validity',
    'targetStatus',
    'candidateOverflow',
    'invalidCount',
    'approximation',
    'countInvalidSceneRows'
  ]);
  const {
    id,
    targets,
    normals,
    directionCount,
    parameters,
    validity,
    targetStatus,
    candidateOverflow,
    invalidCount,
    approximation
  } = captured;
  validateCapacity(
    id,
    'directionCount',
    directionCount,
    1,
    MAXIMUM_SPLAT_DIRECTION_COUNT,
    'MAXIMUM_SPLAT_DIRECTION_COUNT'
  );
  validateRequirement(id, targets != null, 'targets must be given');
  validateSinglePackedView(targets, ['float32x3'], `${id} targets`);
  const targetCount = targets.length;
  const pairCount = targetCount * directionCount;
  validateCapacity(
    id,
    'targets.length * directionCount',
    pairCount,
    0,
    GPU_SPLAT_MAXIMUM_RAY_COUNT,
    'GPU_SPLAT_MAXIMUM_RAY_COUNT'
  );
  if (normals) {
    validateSinglePackedView(normals, ['float32x3'], `${id} normals`);
    validateViewLength(id, 'normals', normals, targetCount);
  }
  if (parameters) {
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
  }
  const parameterSource =
    parameters ??
    captured.parameterValues?.slice() ??
    packSplatDirectionTransmittanceSettings(id, {});
  validateRequirement(id, parameterSource.length >= 3, 'parameters must supply at least 3 words');
  const directionInputs = {...captured.directionInputs};
  validateRequirement(
    id,
    Object.keys(directionInputs).length <= 1,
    'directionInputs supports at most one storage binding'
  );
  const outputs = Object.fromEntries(
    Object.entries(captured.outputs).map(([name, output]) => [
      name,
      captureConstructionFields(output, ['view', 'stride'])
    ])
  );
  validateRequirement(
    id,
    Object.keys(outputs).length <= 4,
    'outputs supports at most four product views'
  );
  for (const [name, {view, stride = 1}] of Object.entries(outputs)) {
    validateRequirement(id, view != null, `output.${name} must be given`);
    validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
    validateViewLength(id, `output.${name}`, view, targetCount * stride);
  }
  for (const [name, view, length] of [
    ['validity', validity, targetCount],
    ['targetStatus', targetStatus, targetCount],
    ['candidateOverflow', candidateOverflow, 1],
    ['invalidCount', invalidCount, 1]
  ] as const) {
    validateRequirement(id, view != null, `output.${name} must be given`);
    validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
    validateViewLength(id, `output.${name}`, view, length);
  }
  if (approximation !== undefined) {
    validateRequirement(
      id,
      approximation != null,
      'output.status.approximation must be a uint32 view'
    );
    validateSinglePackedView(approximation, ['uint32'], `${id} output.status.approximation`);
    validateViewLength(id, 'output.status.approximation', approximation, 1);
  }

  const ray = prepareSplatRayWalk({
    id,
    operation: captured.operation,
    scene: captured.scene,
    rayGrid: captured.rayGrid,
    dispatch: {
      kind: 'generated',
      rayCount: pairCount,
      generate: /* wgsl */ `
let targetIndex = index / ${directionCount}u;
let directionIndex = index % ${directionCount}u;
${
  normals
    ? `
let targetPosition = readPackedTargets(targetIndex * 2u);
let normal = readPackedTargets(targetIndex * 2u + 1u);`
    : `
let targetPosition = readDirectionTargets(targetIndex);
let normal = vec3f(0.0, 0.0, 1.0);`
}
var sampleWeight = 1.0;
var sampleSector = 0u;
${captured.generateDirection}
${SPLAT_DIRECTION_SEGMENT_WGSL}
zeroLength = !isRayVectorFinite(direction) || isRayDirectionZero(direction) ||
  !isSplatFinite(sampleWeight) || sampleWeight <= 0.0;
origin = targetPosition;
if (zeroLength) {
  sampleWeight = 0.0;
  direction = vec3f(0.0, 0.0, 1.0);
}
invalidRay = invalidDirectionSegment || !isRayVectorFinite(targetPosition) ||
  !isRayVectorFinite(normal) || isRayDirectionZero(normal);
let unitNormal = getSplatUnitVector(normal);
`
    },
    walk: 'unordered',
    parameters,
    minimumAlpha: parameters ? {parameterIndex: 2} : undefined,
    maximumRayCells: captured.maximumRayCells,
    maximumCellSplats: captured.maximumCellSplats,
    inputs: {directionTargets: targets, ...directionInputs},
    candidateOverflow: pairCount === 0 ? candidateOverflow : undefined,
    declarations: captured.directionDeclarations,
    initialize: /* wgsl */ `
let targetInGrid = targetPosition - gridOrigin;
let localError = vec3f(
  getAdditionRoundingError(targetPosition.x, -gridOrigin.x, targetInGrid.x),
  getAdditionRoundingError(targetPosition.y, -gridOrigin.y, targetInGrid.y),
  getAdditionRoundingError(targetPosition.z, -gridOrigin.z, targetInGrid.z)
);
let excess = fma(vec3f(-cellSize), vec3f(shape), targetInGrid);
let outsideGrid = !invalidRay && gridValid && (any(targetPosition < gridOrigin) || any(excess >= -localError));
zeroLength = zeroLength || outsideGrid;
let incidence = max(0.0, dot(unitNormal, direction));
`,
    finish: /* wgsl */ `
let code = select(0u, ${SPLAT_DIRECTION_STATUS.invalidTarget}u, invalidRay) |
  select(0u, ${SPLAT_DIRECTION_STATUS.outsideGrid}u, outsideGrid) |
  select(0u, ${SPLAT_DIRECTION_STATUS.truncatedWalk}u, truncated);
writeDirectionSamples(index, vec4f(segmentTransmittance, sampleWeight, incidence, f32(code | (sampleSector << 3u))));
`
  });

  const destinations = {
    ...Object.fromEntries(Object.entries(outputs).map(([name, {view}]) => [name, view])),
    validity,
    targetStatus,
    candidateOverflow,
    invalidCount,
    approximation
  };
  const upstream = {
    targets,
    normals,
    parameters,
    ...directionInputs,
    ...ray.scene,
    gridParameters: ray.rayGrid.parameters,
    gridOffsets: ray.rayGrid.cellOffsets,
    sceneRows: ray.rayGrid.sceneRows,
    ...Object.fromEntries(
      Object.entries(ray.rayGrid.status).map(([name, view]) => [`rayGrid.status.${name}`, view])
    )
  };
  validateGraphOutputsDisjointFromInputs(id, destinations, upstream);
  const buffers = new Map<unknown, string>();
  for (const [name, view] of Object.entries(destinations)) {
    if (!view) continue;
    const buffer = getGraphViewPhysicalBufferIdentity(view);
    validateRequirement(
      id,
      !buffers.has(buffer),
      `output.${name} must not share a buffer with output.${buffers.get(buffer)}`
    );
    buffers.set(buffer, name);
  }
  // At most four reduction nodes per diagnostic for at most 2,097,152 targets or scene rows.
  const sceneInvalidCount = captured.countInvalidSceneRows
    ? ray.rayGrid.status.invalidCount
    : undefined;
  const classifyScene = Boolean(
    captured.countInvalidSceneRows && !sceneInvalidCount && ray.rowCount
  );
  const targetNodeCount = pairCount
    ? ray.estimatedCommandNodeCount + 2 + Number(Boolean(normals)) + MAXIMUM_REDUCTION_NODES
    : ray.estimatedCommandNodeCount;
  const estimatedCommandNodeCount =
    targetNodeCount +
    Number(pairCount !== 0 && !parameters) +
    Number(Boolean(approximation)) +
    (classifyScene ? 1 + MAXIMUM_REDUCTION_NODES : 1);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    ...captured,
    outputs,
    destinations,
    upstream,
    ray,
    pairCount,
    targetCount,
    sceneInvalidCount,
    classifyScene,
    directionInputs,
    parameterSource,
    estimatedCommandNodeCount
  };
}

/** Validated and snapshotted shared direction plan. @internal */
export type SplatDirectionTransmittancePlan = ReturnType<typeof prepareSplatDirectionTransmittance>;

/** Declares a ray per pair, one fixed-order reduction per target, and parallel integer diagnostics. @internal */
export function getSplatDirectionTransmittanceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatDirectionTransmittancePlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    operation,
    pairCount,
    targetCount,
    directionCount,
    ray,
    targets,
    normals,
    directionInputs,
    parameters,
    outputs,
    validity,
    targetStatus,
    candidateOverflow,
    approximation,
    parameterSource
  } = plan;
  const limit = graph.device.limits.maxComputeWorkgroupsPerDimension;
  const gridStatus = ray.rayGrid.status;
  const readScene = (pairCount !== 0 && ray.hasCandidates) || plan.classifyScene;
  validateGraphViewsBelongToGraph(id, graph, [
    ...Object.values(plan.upstream),
    ...Object.values(plan.destinations)
  ]);
  validateGraphChunkBindingRanges(graph, id, {
    'output.status.candidateOverflow': candidateOverflow,
    'output.status.invalidCount': plan.invalidCount,
    'output.status.approximation': approximation,
    ...(pairCount
      ? {
          ...Object.fromEntries(Object.entries(outputs).map(([name, {view}]) => [name, view])),
          validity,
          targetStatus,
          targets,
          normals,
          parameters,
          ...directionInputs,
          'rayGrid.parameters': ray.rayGrid.parameters
        }
      : {}),
    ...(readScene
      ? {
          'scene.positions': ray.scene.positions,
          'scene.scales': ray.scene.scales,
          'scene.rotations': ray.scene.rotations,
          'scene.opacities': ray.scene.opacities,
          'scene.mask': ray.scene.mask
        }
      : {}),
    ...(pairCount && ray.hasCandidates
      ? {
          'rayGrid.cellOffsets': ray.rayGrid.cellOffsets,
          'rayGrid.sceneRows': ray.rayGrid.sceneRows,
          'rayGrid.status.count': gridStatus.count
        }
      : {}),
    'rayGrid.status.overflow': gridStatus.overflow,
    'rayGrid.status.candidateOverflow': gridStatus.candidateOverflow,
    'rayGrid.status.complete': gridStatus.complete,
    'rayGrid.status.unresolvedCount': gridStatus.unresolvedCount,
    'rayGrid.status.invalidCount': plan.sceneInvalidCount
  });
  const extraGridStatusCount = [
    gridStatus.candidateOverflow,
    gridStatus.complete,
    gridStatus.unresolvedCount
  ].filter(Boolean).length;
  const validateScratch = (name: string, bytes: number) => {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      bytes,
      'reduce the ray, target or scene count'
    );
    validateCapacity(
      id,
      `${name} byteLength`,
      bytes,
      0,
      graph.device.limits.maxBufferSize,
      'maxBufferSize'
    );
  };
  const classificationBindings = plan.classifyScene ? 5 + Number(Boolean(ray.scene.mask)) : 0;
  const getApproximationNodes = () =>
    approximation
      ? [
          createWGSLKernelNode(graph, {
            id: `${id}-approximation`,
            operation,
            invocationCount: 1,
            bindings: [getWGSLKernelBinding('approximation', approximation, 'read_write')],
            body: 'approximation[approximationOffset] = 1u;'
          })
        ]
      : [];
  if (plan.classifyScene) {
    validateScratch('scene invalid flags', ray.rowCount * 4);
    planAnalysisDispatch(
      id,
      ray.rowCount,
      getAutomaticWGSLKernelWorkgroupSize(ray.rowCount),
      limit
    );
    planAnalysisDispatch(id, ray.rowCount, 256, limit);
  }
  if (!pairCount) {
    validateCapacity(
      id,
      'storage bindings per dispatch',
      Math.max(2 + extraGridStatusCount, classificationBindings),
      0,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    return [
      ...getSplatRayWalkNodes(graph, ray),
      ...getSceneInvalidCountNodes(graph, plan),
      ...getApproximationNodes()
    ];
  }
  const directionBindings = Object.keys(directionInputs).length;
  const packGridBindings = 3 + Number(ray.hasCandidates) + extraGridStatusCount;
  const maximumBindings = Math.max(
    classificationBindings,
    packGridBindings,
    ray.hasCandidates ? 5 + Number(Boolean(ray.scene.mask)) : 0,
    4 + Number(Boolean(normals)) + Object.keys(outputs).length,
    4 + 3 * Number(ray.hasCandidates) + directionBindings
  );
  validateCapacity(
    id,
    'storage bindings per dispatch',
    maximumBindings,
    0,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  planAnalysisDispatch(`${id} target-direction pairs`, pairCount, 32, limit);
  for (const count of [pairCount, targetCount, ray.hasCandidates ? ray.rowCount : 1]) {
    planAnalysisDispatch(id, count, getAutomaticWGSLKernelWorkgroupSize(count), limit);
  }
  // GPUReduction's first level produces a partial per group and later levels only shrink.
  planAnalysisDispatch(`${id} diagnostic rows`, targetCount, 256, limit);
  validateScratch('target-direction sample scratch', pairCount * PAIR_WORDS * 4);
  validateScratch('target diagnostic scratch', targetCount * 4);
  validateScratch('ray grid metadata scratch', 32);
  if (parameterSource instanceof Float32Array)
    validateScratch('parameter scratch', parameterSource.byteLength);
  if (normals) validateScratch('packed target and normal scratch', targetCount * 24);
  if (ray.hasCandidates) validateScratch('packed ray scene scratch', ray.rowCount * 48);

  const {parameters: parameterView, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-direction-parameters`,
    parameterSource
  );
  let walkInputs: typeof ray.inputs = ray.inputs;
  if (normals) {
    const packedTargets = createTransientView(
      graph,
      `${id}-targets-and-normals`,
      'float32x3',
      targetCount * 2
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-pack-targets`,
        operation,
        invocationCount: targetCount,
        bindings: [
          getWGSLKernelBinding('directionTargets', targets),
          getWGSLKernelBinding('normals', normals),
          getWGSLKernelBinding('packedTargets', packedTargets, 'read_write')
        ],
        body: Array.from({length: 6}, (_, component) => {
          const input = component < 3 ? 'directionTargets' : 'normals';
          return `packedTargets[packedTargetsOffset + index * 6u + ${component}u] =
           ${input}[${input}Offset + index * 3u + ${component % 3}u];`;
        }).join('\n')
      })
    );
    walkInputs = {packedTargets, ...directionInputs};
  }

  const samples = createTransientView(graph, `${id}-direction-samples`, 'float32x4', pairCount);
  // The ray plan validated all external walk views at construction. Only graph-owned, disjoint
  // packed inputs and the one result view are attached here, after their device preflight.
  nodes.push(
    ...getSplatRayWalkNodes(graph, {
      ...ray,
      // The walk already includes this helper. A product can share a declarations block
      // with its separate reduction shader, where the helper still needs to be declared.
      declarations: ray.declarations?.replaceAll(ADDITION_ROUNDING_ERROR_WGSL, ''),
      parameters: parameterView,
      minimumAlpha: {parameterIndex: 2},
      inputs: walkInputs,
      outputs: {directionSamples: samples}
    })
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-reduce-directions`,
      operation,
      bindings: [
        getWGSLKernelBinding('samples', samples),
        getWGSLKernelBinding('targetValidity', validity, 'read_write'),
        getWGSLKernelBinding('targetStatus', targetStatus, 'read_write'),
        getWGSLKernelBinding('parameters', parameterView),
        ...(normals ? [getWGSLKernelBinding('normals', normals)] : []),
        ...Object.entries(outputs).map(([name, {view}]) =>
          getWGSLKernelBinding(name, view, 'read_write')
        )
      ],
      // contract-allow: single-invocation. The per-target ordered direction fold is bounded by
      // MAXIMUM_SPLAT_DIRECTION_COUNT = 8192, validated by prepareSplatDirectionTransmittance.
      invocationCount: targetCount,
      declarations: `
${normals ? SPLAT_COVARIANCE_WGSL : ''}
fn readParameters(word: u32) -> f32 { return parameters[parametersOffset + word]; }
${plan.reductionDeclarations ?? ''}`,
      body: /* wgsl */ `
let sampleStart = samplesOffset + index * ${directionCount * PAIR_WORDS}u;
var statusCode = 0u;
var missingWord = 0x7fc00000u;
let missingValue = bitcast<f32>(missingWord);
${plan.initialize ?? ''}
for (var directionIndex = 0u; directionIndex < ${directionCount}u; directionIndex++) {
  let address = sampleStart + directionIndex * ${PAIR_WORDS}u;
  let sampleCode = u32(samples[address + 3u]);
  statusCode |= sampleCode & ${DIRECTION_STATUS_MASK}u;
  if ((sampleCode & ${INVALID_TARGET_BITS}u) != 0u) { continue; }
  let transmission = samples[address];
  let sampleWeight = samples[address + 1u];
  let incidence = samples[address + 2u];
  let sampleSector = sampleCode >> 3u;
  ${plan.accumulate}
}
let targetValid = statusCode == 0u;
${
  normals
    ? `
let normalAddress = normalsOffset + index * 3u;
let targetNormal = vec3f(normals[normalAddress], normals[normalAddress + 1u], normals[normalAddress + 2u]);
let unitTargetNormal = getSplatUnitVector(targetNormal);`
    : 'let unitTargetNormal = vec3f(0.0, 0.0, 1.0);'
}
let normalUp = unitTargetNormal.z;
targetStatus[targetStatusOffset + index] = statusCode;
targetValidity[targetValidityOffset + index] = u32(targetValid);
${plan.finish}
`
    })
  );
  const lossRows = createTransientView(graph, `${id}-truncated-targets`, 'uint32', targetCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-diagnostics`,
      operation,
      invocationCount: targetCount,
      bindings: [
        getWGSLKernelBinding('targetStatus', targetStatus),
        getWGSLKernelBinding('lossRows', lossRows, 'read_write')
      ],
      body: /* wgsl */ `
let code = targetStatus[targetStatusOffset + index];
lossRows[lossRowsOffset + index] = u32((code & ${SPLAT_DIRECTION_STATUS.truncatedWalk}u) != 0u);`
    })
  );
  nodes.push(
    ...new GPUReduction({
      id: `${id}-candidate-overflow`,
      operation: 'max',
      input: lossRows,
      output: candidateOverflow
    }).getCommandNodes(graph)
  );
  nodes.push(...getSceneInvalidCountNodes(graph, plan), ...getApproximationNodes());
  return nodes;
}

function getSceneInvalidCountNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatDirectionTransmittancePlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    operation,
    invalidCount,
    classifyScene,
    ray: {scene, rowCount}
  } = plan;
  const {sceneInvalidCount} = plan;
  if (!classifyScene) {
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-publish-invalid-count`,
        operation,
        invocationCount: 1,
        bindings: [
          ...(sceneInvalidCount ? [getWGSLKernelBinding('sceneInvalid', sceneInvalidCount)] : []),
          getWGSLKernelBinding('invalidCount', invalidCount, 'read_write')
        ],
        body: `invalidCount[invalidCountOffset] = ${sceneInvalidCount ? 'sceneInvalid[sceneInvalidOffset]' : '0u'};`
      })
    ];
  }
  const invalidSceneRows = createTransientView(
    graph,
    `${id}-invalid-scene-rows`,
    'uint32',
    rowCount
  );
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-classify-scene`,
      operation,
      invocationCount: rowCount,
      bindings: [
        getWGSLKernelBinding('positions', scene.positions),
        getWGSLKernelBinding('scales', scene.scales),
        getWGSLKernelBinding('rotations', scene.rotations),
        getWGSLKernelBinding('opacities', scene.opacities),
        ...(scene.mask ? [getWGSLKernelBinding('sceneMask', scene.mask)] : []),
        getWGSLKernelBinding('invalidSceneRows', invalidSceneRows, 'read_write')
      ],
      declarations: SPLAT_COVARIANCE_WGSL,
      body: /* wgsl */ `
${
  scene.mask
    ? `if (sceneMask[sceneMaskOffset + index] == 0u) {
  invalidSceneRows[invalidSceneRowsOffset + index] = 0u;
  return;
}`
    : ''
}
let positionWord = positionsOffset + 3u * index;
let scaleWord = scalesOffset + 3u * index;
let rotationWord = rotationsOffset + 4u * index;
let position = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
let scale = vec3f(scales[scaleWord], scales[scaleWord + 1u], scales[scaleWord + 2u]);
let rotation = vec4f(rotations[rotationWord], rotations[rotationWord + 1u], rotations[rotationWord + 2u], rotations[rotationWord + 3u]);
invalidSceneRows[invalidSceneRowsOffset + index] = u32(
  !isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index]));`
    }),
    ...new GPUReduction({
      id: `${id}-scene-invalid-total`,
      operation: 'sum',
      input: invalidSceneRows,
      output: invalidCount
    }).getCommandNodes(graph)
  ];
}
