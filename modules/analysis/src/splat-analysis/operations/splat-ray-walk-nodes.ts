// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Shared ray walk. Call `prepareSplatRayWalk` at construction and
 * `getSplatRayWalkNodes` when declaring graph nodes. View identities are captured once.
 *
 * `declarations` is module scope. A generated ray's `generate` statements run first,
 * with `index: u32` and writable `origin: vec3f`, `direction: vec3f`, `tMin: f32`,
 * `tMax: f32`, `invalidRay: bool`, and `zeroLength: bool`. Supply a finite, nonzero
 * direction (the builder normalizes it), or flag invalid/zero-length explicitly. Set the
 * segment bounds in scene units. Variables declared by generate are visible to all hooks.
 * `initialize` declares product state after ray validation. `visit` receives `row: u32`,
 * `t: f32`, `responsePeak: vec2f` (distance and residual), `m2: f32`, `alpha: f32`,
 * `weight: f32`, `transmittance: f32` before the
 * response, `opacityAfterResponse: f32`, `transparencyAfterResponse: vec2f` (high and residual),
 * and writable `stop: bool`. Unordered hooks see
 * alpha as weight and one as
 * pre-response transmittance. Setting stop includes this response and stops further hook
 * visits. Ordered visits also stop when transmittance falls strictly below 1e-4. The walk
 * continues diagnosing capacity loss and, when requested, computing segment transmittance
 * and density. Hooks must reach `finish` so every requested output is rewritten.
 *
 * Finish sees the normalized ray, `invalidRay`, `zeroLength`, `missedGrid`, `truncated`,
 * `contributionCount`, `transmittance` and `opacity` of the visited responses,
 * `segmentTransmittance` (full product in unordered mode or with its option enabled), and
 * `segmentTransparency` (the same product with its rounding residual),
 * `segmentOpacity` and `densityIntegral` (zero unless enabled). Per-ray truncation includes
 * any upstream grid loss.
 * Extra packed typed bindings expose `readName(row)` and outputs `writeName(row, value)`.
 * Outputs have one row per invocation. `parameters` exposes `readParameters(word)`.
 * With scene rows available, `readRaySceneScales(row)`, `readRaySceneRotations(row)` and
 * `readRayScenePositions(row)` access the corresponding scene columns. Use these only
 * with a visited/selected row. The functions also exist on the empty-scene route.
 *
 * A ray on an internal parallel grid plane uses the higher cell. The upper slab face is excluded.
 * At a crossing, the floor-owned cell owns the point if it is inside the half-open grid.
 * If the floor-owned cell is off the ordinary before/after path at a mixed-sign corner,
 * it is visited at that single parameter. Open interval interiors are assigned exactly once.
 * Ordered overflow keeps the nearest `maximumCellResponses` in each interval, ties by
 * row; a truncated list keeps the prefix of its ascending row order.
 *
 * Density walks the infinite line within the grid under a separate maximumRayCells budget.
 * It integrates the original segment for every discoverable row whose infinite line meets
 * the support ellipsoid, with no minimum-alpha or transmittance cutoff. A row's complete
 * support-box CSR range is a Cartesian block. The crossed cells are monotone on each axis,
 * so a row belongs to consecutive visited cells and is integrated only when absent from the
 * preceding cell's sorted list. This uses the producer's exact cell membership. The grid
 * must cover the relevant support; truncated results can omit or repeat density terms.
 *
 * @example
 * ```ts
 * const plan = prepareSplatRayWalk({
 *   id: 'upward-transparency', scene, rayGrid, walk: 'unordered',
 *   dispatch: {kind: 'generated', rayCount: starts.length,
 *     generate: 'origin = readStarts(index); direction = vec3f(0, 0, 1); tMin = 0.0; tMax = 50.0;'},
 *   inputs: {starts}, outputs: {transmission, loss},
 *   finish: 'writeTransmission(index, segmentTransmittance); writeLoss(index, u32(truncated));'
 * });
 * const nodes = getSplatRayWalkNodes(graph, plan);
 * ```
 *
 * @internal
 */

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {validateWGSLIdentifier} from '../../analysis-core/kernels/wgsl-identifiers';
import {ERFC_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA, GPU_SPLAT_MAXIMUM_ALPHA} from './splat-limits';
import {snapshotSplatRayGridStatus} from './splat-ray-grid-nodes';
import {validateSplatRayGridPort, type GPUSplatRayGridPort} from './splat-ray-grid-port';
import {SPLAT_RAY_PRECISION_WGSL} from './splat-ray-walk-nodes-precision-wgsl';
import {snapshotSplatScene, validateSplatScene, type GPUSplatScene} from './splat-scene';

/** Maximum visited grid cells per ray, including boundary-only cells. */
export const GPU_SPLAT_MAXIMUM_RAY_CELLS = 24576;
/** Maximum list prefix inspected in a cell. */
export const GPU_SPLAT_MAXIMUM_CELL_SPLATS = 4096;
/** Maximum sorted responses retained for a single cell. */
export const GPU_SPLAT_MAXIMUM_CELL_RESPONSES = 128;
/** Maximum rays in one dispatch; bounds the interleaved scratch storage. */
export const GPU_SPLAT_MAXIMUM_RAY_COUNT = 2097152;
/** Maximum scene rows; bounds the packed scene scratch storage. */
export const GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS = 2097152;
/** Default maximum grid cells visited per ray. */
export const GPU_SPLAT_DEFAULT_MAXIMUM_RAY_CELLS = 1024;
/** Default list prefix inspected per cell. */
export const GPU_SPLAT_DEFAULT_MAXIMUM_CELL_SPLATS = 256;
/** Default sorted responses retained per cell. */
export const GPU_SPLAT_DEFAULT_MAXIMUM_CELL_RESPONSES = 32;
/** Largest finite float32, used for an open-ended ray represented by a finite segment. @internal */
export const SPLAT_RAY_MAXIMUM_DISTANCE = 3.4028234663852886e38;

// Each membership probe halves a uint32-indexed CSR range.
const MAXIMUM_DENSITY_CSR_SEARCH_STEPS = 32;
const PACKED_SCENE_WORDS = 12;
const PACKED_RAY_WORDS = 8;
const FORMATS = ['float32', 'float32x2', 'float32x3', 'float32x4', 'uint32'] as const;

type RayView = GraphDataView<(typeof FORMATS)[number]>;
type RayBindings = Readonly<Record<string, RayView>>;

type SegmentValue = {value: number} | {parameterIndex: number};

type RayViewDispatch = {
  kind: 'views';
  origins: GraphDataView<'float32x3'>;
} & (
  | {
      directions: GraphDataView<'float32x3'>;
      targets?: never;
      segments?: GraphDataView<'float32x2'>;
      tMin?: SegmentValue;
      tMax?: SegmentValue;
    }
  | {targets: GraphDataView<'float32x3'>; directions?: never}
);

/** Views or generated rays for one walk. @internal */
export type SplatRayWalkDispatch =
  | RayViewDispatch
  | {kind: 'generated'; rayCount: number; generate: string};

/** Constructor-time bindings, bounded walk settings and product hooks. @internal */
export type SplatRayWalkProps = {
  /** Contributor and node ID prefix. */
  id: string;
  /** Workload label. */
  operation?: string;
  /** Local Gaussian columns, matching the row indices used by the grid. */
  scene: GPUSplatScene;
  /** Grid lists and GPU status of their producer. */
  rayGrid: GPUSplatRayGridPort;
  /** A packed batch of rays or WGSL generating one ray per index. */
  dispatch: SplatRayWalkDispatch;
  /** Ordered composites by distance. Unordered visits in cell-list order. */
  walk: 'ordered' | 'unordered';
  /** Continue multiplying every kept response after ordered visitation stops. */
  includeSegmentTransmittance?: boolean;
  /** Sum full-segment blending weights to publish opacity without subtractive cancellation. */
  includeSegmentOpacity?: boolean;
  /** Integrate density, independently of clip-to-maximum responses. */
  integrateDensity?: boolean;
  /** Set false for a density-only product without response hooks or opacity. */
  responses?: boolean;
  /** Optional per-frame packed parameters exposed to hooks. */
  parameters?: GraphDataView<'float32'>;
  /** Owned settings uploaded through the same binding as an external parameters view. */
  parameterValues?: Float32Array;
  /** Parameter word or literal for minimum alpha. Defaults to 1/255. */
  minimumAlpha?: SegmentValue;
  /** Visit zero-alpha responses when minimumAlpha is zero, for products that observe zero weights. */
  includeZeroAlphaResponses?: boolean;
  /** Maximum cells visited by each of the response and density walks. */
  maximumRayCells?: number;
  /** Maximum list entries inspected in one cell. */
  maximumCellSplats?: number;
  /** Maximum ordered responses kept per cell. */
  maximumCellResponses?: number;
  /** Additional packed read bindings. */
  inputs?: RayBindings;
  /** Typed outputs, with exactly one entry per ray. */
  outputs?: RayBindings;
  /** Optional one-row flag OR-ing grid loss and all rays' truncation. */
  candidateOverflow?: GraphDataView<'uint32'>;
  /** Module-scope WGSL. */
  declarations?: string;
  /** Product state declared before the walk. */
  initialize?: string;
  /** Per-response hook. */
  visit?: string;
  /** Final publication hook, reached by every ray. */
  finish: string;
};

/** Validated walk plan and number of GPU nodes for the chosen shape. @internal */
export type SplatRayWalkPlan = ReturnType<typeof prepareSplatRayWalk>;

const RESERVED_NAMES = new Set([
  'parameters',
  'rayDefaults',
  'rayScene',
  'rayDetails',
  'rayOffsets',
  'sceneRows',
  'rayRecords',
  'rayResults',
  'rayOverflow',
  'rayValidity',
  'index',
  'origin',
  'direction',
  'tMin',
  'tMax',
  'invalidRay',
  'zeroLength',
  'missedGrid',
  'truncated',
  'transmittance',
  'opacity',
  'densityIntegral',
  'segmentTransmittance',
  'segmentOpacity',
  'opacityAfterResponse',
  'segmentTransparency',
  'segmentHasResponse',
  'remainingTransparency',
  'transparencyAfterResponse',
  'responsePeak',
  'contributionCount'
]);

function getBindingTitle(name: string): string {
  return name[0].toUpperCase() + name.slice(1);
}

function getReadAccessor(name: string, view: RayView): string {
  const stride = view.rowByteLength / 4;
  const scalar = view.format === 'uint32' ? 'u32' : 'f32';
  const type = stride === 1 ? scalar : `vec${stride}f`;
  const words = Array.from({length: stride}, (_, word) => `${name}[address + ${word}u]`);
  return `fn read${getBindingTitle(name)}(row: u32) -> ${type} {
    let address = ${name}Offset + row * ${stride}u;
    return ${stride === 1 ? words[0] : `${type}(${words.join(', ')})`};
  }`;
}

const DEFAULT_RAY_T_MIN = {value: 0};
const DEFAULT_RAY_T_MAX = {value: SPLAT_RAY_MAXIMUM_DISTANCE};
const RAY_LITERAL_PARAMETER_WORD = {minimumAlpha: 0, tMin: 1, tMax: 2} as const;

function getParameterExpression(setting: SegmentValue, word: number): string {
  return 'parameterIndex' in setting
    ? `readParameters(${setting.parameterIndex}u)`
    : `readRayDefaults(${word}u)`;
}

function getRayLiteralParameters(
  dispatch: SplatRayWalkDispatch,
  minimumAlpha: SegmentValue | undefined,
  walksResponses: boolean
): Float32Array | undefined {
  const explicitBounds = dispatch.kind === 'views' && !dispatch.targets && !dispatch.segments;
  const settings = [
    walksResponses ? minimumAlpha : undefined,
    explicitBounds ? (dispatch.tMin ?? DEFAULT_RAY_T_MIN) : undefined,
    explicitBounds ? (dispatch.tMax ?? DEFAULT_RAY_T_MAX) : undefined
  ];
  if (!settings.some(setting => setting && 'value' in setting)) return undefined;
  return Float32Array.from(settings, setting =>
    setting && 'value' in setting ? setting.value : 0
  );
}

function snapshotRayDispatch(dispatch: SplatRayWalkDispatch): SplatRayWalkDispatch {
  if (dispatch.kind === 'generated') {
    return captureConstructionFields(dispatch, ['kind', 'generate', 'rayCount']);
  }
  if (dispatch.targets !== undefined) {
    return captureConstructionFields(dispatch, ['kind', 'origins', 'targets']);
  }
  const views = captureConstructionFields(dispatch, [
    'kind',
    'origins',
    'directions',
    'segments',
    'tMin',
    'tMax'
  ]);
  return {...views, tMin: views.tMin && {...views.tMin}, tMax: views.tMax && {...views.tMax}};
}

function validateRayParameter(
  id: string,
  name: string,
  setting: SegmentValue | undefined,
  parameters?: {readonly length: number}
): void {
  if (!setting) return;
  if ('parameterIndex' in setting) {
    validateRequirement(id, parameters != null, `${name} needs parameters`);
    validateCapacity(
      id,
      `${name}.parameterIndex`,
      setting.parameterIndex,
      0,
      parameters.length - 1
    );
  } else {
    validateRequirement(
      id,
      Number.isFinite(Math.fround(setting.value)),
      `${name} must be finite float32`
    );
  }
}

/** Validates the views and snapshots the builder inputs and hook choices. @internal */
export function prepareSplatRayWalk(props: SplatRayWalkProps) {
  const captured = captureConstructionFields(props, [
    'id',
    'operation',
    'scene',
    'rayGrid',
    'dispatch',
    'walk',
    'includeSegmentTransmittance',
    'includeSegmentOpacity',
    'integrateDensity',
    'responses',
    'parameters',
    'parameterValues',
    'minimumAlpha',
    'includeZeroAlphaResponses',
    'maximumRayCells',
    'maximumCellSplats',
    'maximumCellResponses',
    'inputs',
    'outputs',
    'candidateOverflow',
    'declarations',
    'initialize',
    'visit',
    'finish'
  ]);
  const {id, parameters, candidateOverflow} = captured;
  const parameterValues = captured.parameterValues?.slice();
  validateRequirement(
    id,
    !parameters || !parameterValues,
    'supply parameters or parameterValues, not both'
  );
  const parameterShape = parameters ?? parameterValues;
  validateRequirement(id, captured.scene != null, 'scene must be given');
  validateRequirement(id, captured.rayGrid != null, 'rayGrid must be given');
  validateRequirement(id, captured.dispatch != null, 'dispatch must be given');
  const scene = snapshotSplatScene(captured.scene);
  const grid = captureConstructionFields(captured.rayGrid, [
    'dimensions',
    'rowCount',
    'parameters',
    'cellOffsets',
    'sceneRows',
    'status'
  ]);
  const gridWithStatus = {...grid, status: snapshotSplatRayGridStatus(id, grid.status)};
  validateSplatRayGridPort(id, gridWithStatus);
  const rayGrid: GPUSplatRayGridPort = {
    ...gridWithStatus,
    dimensions: [...gridWithStatus.dimensions]
  };
  validateCapacity(id, 'rayGrid.sceneRows length', rayGrid.sceneRows.length, 0);
  const rowCount = validateSplatScene(id, scene);
  validateCapacity(
    id,
    'scene row count',
    rowCount,
    0,
    GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
    'GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS'
  );
  validateRequirement(
    id,
    rayGrid.rowCount === rowCount,
    'rayGrid.rowCount must match scene row count'
  );
  validateRequirement(
    id,
    captured.walk === 'ordered' || captured.walk === 'unordered',
    "walk must be 'ordered' or 'unordered'"
  );
  validateRequirement(
    id,
    captured.dispatch.kind === 'views' || captured.dispatch.kind === 'generated',
    "dispatch.kind must be 'views' or 'generated'"
  );
  const dispatch = snapshotRayDispatch(captured.dispatch);
  const rayInputs: Partial<Record<'origins' | 'directions' | 'targets' | 'segments', RayView>> = {};
  let rayCount: number;
  if (dispatch.kind === 'views') {
    validateRequirement(id, dispatch.origins != null, 'origins must be given');
    validateSinglePackedView(dispatch.origins, ['float32x3'], `${id} origins`);
    rayCount = dispatch.origins.length;
    rayInputs.origins = dispatch.origins;
    const other = dispatch.targets ?? dispatch.directions;
    const name = dispatch.targets ? 'targets' : 'directions';
    validateRequirement(id, other != null, `${name} must be given`);
    validateSinglePackedView(other, ['float32x3'], `${id} ${name}`);
    validateViewLength(id, name, other, rayCount);
    rayInputs[name] = other;
    if (!dispatch.targets) {
      if (dispatch.segments) {
        validateSinglePackedView(dispatch.segments, ['float32x2'], `${id} segments`);
        validateViewLength(id, 'segments', dispatch.segments, rayCount);
        rayInputs.segments = dispatch.segments;
      }
      validateRayParameter(id, 'tMin', dispatch.tMin, parameterShape);
      validateRayParameter(id, 'tMax', dispatch.tMax, parameterShape);
    }
  } else {
    rayCount = dispatch.rayCount;
  }
  validateCapacity(
    id,
    'ray count',
    rayCount,
    0,
    GPU_SPLAT_MAXIMUM_RAY_COUNT,
    'GPU_SPLAT_MAXIMUM_RAY_COUNT'
  );
  if (parameters) validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
  const minimumAlpha = captured.minimumAlpha
    ? {...captured.minimumAlpha}
    : {value: GPU_SPLAT_DEFAULT_MINIMUM_ALPHA};
  validateRayParameter(id, 'minimumAlpha', minimumAlpha, parameterShape);
  if ('value' in minimumAlpha) {
    validateRequirement(
      id,
      minimumAlpha.value >= 0 && minimumAlpha.value <= 1,
      'minimumAlpha must be in [0, 1]'
    );
  }
  const maximumRayCells = captured.maximumRayCells ?? GPU_SPLAT_DEFAULT_MAXIMUM_RAY_CELLS;
  const maximumCellSplats = captured.maximumCellSplats ?? GPU_SPLAT_DEFAULT_MAXIMUM_CELL_SPLATS;
  const maximumCellResponses =
    captured.maximumCellResponses ?? GPU_SPLAT_DEFAULT_MAXIMUM_CELL_RESPONSES;
  validateCapacity(
    id,
    'maximumRayCells',
    maximumRayCells,
    1,
    GPU_SPLAT_MAXIMUM_RAY_CELLS,
    'GPU_SPLAT_MAXIMUM_RAY_CELLS'
  );
  validateCapacity(
    id,
    'maximumCellSplats',
    maximumCellSplats,
    1,
    GPU_SPLAT_MAXIMUM_CELL_SPLATS,
    'GPU_SPLAT_MAXIMUM_CELL_SPLATS'
  );
  validateCapacity(
    id,
    'maximumCellResponses',
    maximumCellResponses,
    1,
    GPU_SPLAT_MAXIMUM_CELL_RESPONSES,
    'GPU_SPLAT_MAXIMUM_CELL_RESPONSES'
  );
  const inputs = {...captured.inputs};
  const outputs = {...captured.outputs};
  const names = new Set(RESERVED_NAMES);
  for (const [name, view] of [...Object.entries(inputs), ...Object.entries(outputs)]) {
    validateWGSLIdentifier(id, 'ray binding', name);
    validateRequirement(
      id,
      /^[a-z]/.test(name) && !names.has(name),
      `ray binding ${name} must start with a lowercase letter and be unique and unreserved`
    );
    names.add(name);
    validateSinglePackedView(view, FORMATS, `${id} ${name}`);
  }
  for (const [name, view] of Object.entries(outputs)) {
    validateViewLength(id, `output.${name}`, view, rayCount);
  }
  if (candidateOverflow) {
    validateSinglePackedView(candidateOverflow, ['uint32'], `${id} candidateOverflow`);
    validateViewLength(id, 'candidateOverflow', candidateOverflow, 1);
  }
  const writeViews = {...outputs, 'aggregate candidateOverflow': candidateOverflow};
  const readViews = {
    ...Object.fromEntries(Object.entries(scene).map(([name, view]) => [`scene.${name}`, view])),
    'rayGrid.parameters': rayGrid.parameters,
    'rayGrid.cellOffsets': rayGrid.cellOffsets,
    'rayGrid.sceneRows': rayGrid.sceneRows,
    ...Object.fromEntries(
      Object.entries(rayGrid.status).map(([name, view]) => [`rayGrid.status.${name}`, view])
    ),
    ...Object.fromEntries(Object.entries(rayInputs).map(([name, view]) => [`ray.${name}`, view])),
    ...inputs,
    parameters
  };
  validateGraphOutputsDisjointFromInputs(id, writeViews, readViews);
  const outputBuffers = new Map<unknown, string>();
  for (const [name, view] of Object.entries(writeViews)) {
    if (!view) continue;
    const buffer = getGraphViewPhysicalBufferIdentity(view);
    validateRequirement(
      id,
      !outputBuffers.has(buffer),
      `output.${name} must not share a buffer with output.${outputBuffers.get(buffer)}`
    );
    outputBuffers.set(buffer, name);
  }
  const outputCount = Object.keys(outputs).length;
  const hasCandidates = rowCount > 0 && rayGrid.sceneRows.length > 0;
  const literalParameters = getRayLiteralParameters(
    dispatch,
    minimumAlpha,
    hasCandidates && captured.responses !== false
  );
  return {
    ...captured,
    scene,
    rayGrid,
    dispatch,
    rayCount,
    rowCount,
    hasCandidates,
    rayInputs,
    inputs,
    outputs,
    minimumAlpha,
    parameterValues,
    maximumRayCells,
    maximumCellSplats,
    maximumCellResponses,
    estimatedCommandNodeCount:
      rayCount === 0
        ? Number(Boolean(candidateOverflow))
        : 2 +
          Number(hasCandidates) +
          Number(dispatch.kind === 'views') +
          Number(Boolean(parameterValues)) +
          Number(Boolean(literalParameters)) +
          (outputCount > 1 ? Math.ceil(outputCount / 7) : 0)
  };
}

/** Declares GPU packing, the shared walk and output publication. @internal */
export function getSplatRayWalkNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatRayWalkPlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    candidateOverflow,
    rayCount,
    rowCount,
    scene,
    rayGrid,
    rayInputs,
    hasCandidates,
    dispatch,
    parameters: externalParameters,
    parameterValues,
    inputs,
    outputs
  } = plan;
  validateGraphViewsBelongToGraph(id, graph, [
    ...Object.values(scene),
    rayGrid.parameters,
    rayGrid.cellOffsets,
    rayGrid.sceneRows,
    ...Object.values(rayGrid.status),
    ...Object.values(rayInputs),
    ...Object.values(inputs),
    ...Object.values(outputs),
    externalParameters,
    candidateOverflow
  ]);
  const operation = plan.operation ?? id;
  const nodes: GPUCommandNode<Parameters>[] = [];
  function add(suffix: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>): void {
    // contract-allow: single-invocation. The per-ray DDA and cell insertion sort are bounded by
    // GPU_SPLAT_MAXIMUM_RAY_CELLS = 24576, GPU_SPLAT_MAXIMUM_CELL_SPLATS = 4096 and
    // GPU_SPLAT_MAXIMUM_CELL_RESPONSES = 128, validated by prepareSplatRayWalk. Density probes
    // halve the uint32-validated CSR range within MAXIMUM_DENSITY_CSR_SEARCH_STEPS = 32.
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${suffix}`, operation, ...props}));
  }
  const lossViews = {
    gridOverflowIn: rayGrid.status.overflow,
    gridCandidateLossIn: rayGrid.status.candidateOverflow,
    gridCompleteIn: rayGrid.status.complete,
    gridUnresolvedIn: rayGrid.status.unresolvedCount
  };
  const lossEntries = Object.entries(lossViews).filter(
    (entry): entry is [string, GraphDataView<'uint32'>] => entry[1] !== undefined
  );
  const lossBindings = lossEntries.map(([name, view]) => getWGSLKernelBinding(name, view));
  const lossExpression = lossEntries
    .map(([name]) => `${name}[${name}Offset] ${name === 'gridCompleteIn' ? '==' : '!='} 0u`)
    .join(' || ');
  if (rayCount === 0) {
    if (candidateOverflow) {
      validateGraphChunkBindingRanges(graph, id, {
        candidateOverflow,
        ...lossViews
      });
      add('grid-loss', {
        bindings: [
          ...lossBindings,
          getWGSLKernelBinding('rayOverflow', candidateOverflow, 'read_write')
        ],
        invocationCount: 1,
        body: `rayOverflow[rayOverflowOffset] = u32(${lossExpression});`
      });
    }
    return nodes;
  }
  validateGraphChunkBindingRanges(graph, id, {
    ...inputs,
    ...outputs,
    ...rayInputs,
    parameters: externalParameters,
    candidateOverflow,
    gridParameters: rayGrid.parameters,
    ...lossViews,
    ...(hasCandidates
      ? {
          positions: scene.positions,
          scales: scene.scales,
          rotations: scene.rotations,
          sceneOpacity: scene.opacities,
          sceneMask: scene.mask,
          gridCount: rayGrid.status.count,
          offsets: rayGrid.cellOffsets,
          sceneRows: rayGrid.sceneRows
        }
      : {})
  });
  const parameterUpload = parameterValues
    ? createSpatialStatisticsParameterNodes(graph, `${id}-parameters-storage`, parameterValues)
    : undefined;
  const parameters = parameterUpload?.parameters ?? externalParameters;
  if (parameterUpload) nodes.push(...parameterUpload.nodes);
  const literalParameters = getRayLiteralParameters(
    dispatch,
    plan.minimumAlpha,
    hasCandidates && plan.responses !== false
  );
  const literalUpload = literalParameters
    ? createSpatialStatisticsParameterNodes(graph, `${id}-ray-defaults-storage`, literalParameters)
    : undefined;
  if (literalUpload) nodes.push(...literalUpload.nodes);
  const outputEntries = Object.entries(outputs);
  const resultStride = outputEntries.reduce((words, [, view]) => words + view.rowByteLength / 4, 0);
  const scratch = (name: string, format: 'float32' | 'uint32', length: number) => {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      length * 4,
      'use a smaller ray batch or scene'
    );
    return createTransientView(graph, `${id}-${name}-storage`, format, length);
  };
  const rayScene = hasCandidates
    ? scratch('ray-scene', 'uint32', rowCount * PACKED_SCENE_WORDS)
    : undefined;
  const rayDetails = scratch('ray-details', 'uint32', 8);
  const rayRecords =
    dispatch.kind === 'views'
      ? scratch('ray-records', 'float32', rayCount * PACKED_RAY_WORDS)
      : undefined;
  // A single destination already fits the walk's one result binding. Write it directly,
  // including vector rows and padded subviews, without a second full-size buffer and copy.
  const directResult = outputEntries.length === 1 ? outputEntries[0][1] : undefined;
  const rayResults =
    directResult ??
    (resultStride ? scratch('ray-results', 'uint32', rayCount * resultStride) : undefined);
  if (rayScene) {
    add('pack-scene', {
      bindings: [
        getWGSLKernelBinding('centresIn', scene.positions),
        getWGSLKernelBinding('scalesIn', scene.scales),
        getWGSLKernelBinding('rotationsIn', scene.rotations),
        getWGSLKernelBinding('amplitudesIn', scene.opacities),
        ...(scene.mask ? [getWGSLKernelBinding('maskIn', scene.mask)] : []),
        getWGSLKernelBinding('rayScene', rayScene, 'read_write')
      ],
      invocationCount: rowCount,
      body: `
let address = raySceneOffset + index * ${PACKED_SCENE_WORDS}u;
let centre = centresInOffset + index * 3u;
let scale = scalesInOffset + index * 3u;
let rotation = rotationsInOffset + index * 4u;
rayScene[address] = bitcast<u32>(centresIn[centre]);
rayScene[address + 1u] = bitcast<u32>(centresIn[centre + 1u]);
rayScene[address + 2u] = bitcast<u32>(centresIn[centre + 2u]);
rayScene[address + 3u] = bitcast<u32>(scalesIn[scale]);
rayScene[address + 4u] = bitcast<u32>(scalesIn[scale + 1u]);
rayScene[address + 5u] = bitcast<u32>(scalesIn[scale + 2u]);
rayScene[address + 6u] = bitcast<u32>(rotationsIn[rotation]);
rayScene[address + 7u] = bitcast<u32>(rotationsIn[rotation + 1u]);
rayScene[address + 8u] = bitcast<u32>(rotationsIn[rotation + 2u]);
rayScene[address + 9u] = bitcast<u32>(rotationsIn[rotation + 3u]);
rayScene[address + 10u] = bitcast<u32>(amplitudesIn[amplitudesInOffset + index]);
rayScene[address + 11u] = ${scene.mask ? 'maskIn[maskInOffset + index]' : '1u'};`
    });
  }
  add('pack-grid', {
    bindings: [
      getWGSLKernelBinding('gridParametersIn', rayGrid.parameters),
      ...lossBindings,
      ...(hasCandidates ? [getWGSLKernelBinding('gridCountIn', rayGrid.status.count)] : []),
      getWGSLKernelBinding('rayDetails', rayDetails, 'read_write'),
      ...(candidateOverflow
        ? [getWGSLKernelBinding('rayOverflow', candidateOverflow, 'read_write')]
        : [])
    ],
    invocationCount: 1,
    body: `
rayDetails[rayDetailsOffset] = bitcast<u32>(gridParametersIn[gridParametersInOffset]);
rayDetails[rayDetailsOffset + 1u] = bitcast<u32>(gridParametersIn[gridParametersInOffset + 1u]);
rayDetails[rayDetailsOffset + 2u] = bitcast<u32>(gridParametersIn[gridParametersInOffset + 2u]);
rayDetails[rayDetailsOffset + 3u] = bitcast<u32>(gridParametersIn[gridParametersInOffset + 3u]);
rayDetails[rayDetailsOffset + 4u] = bitcast<u32>(gridParametersIn[gridParametersInOffset + 4u]);
let gridLoss = u32(${lossExpression});
rayDetails[rayDetailsOffset + 5u] = gridLoss;
rayDetails[rayDetailsOffset + 6u] = ${hasCandidates ? 'gridCountIn[gridCountInOffset]' : '0u'};
rayDetails[rayDetailsOffset + 7u] = 0u;
${candidateOverflow ? 'rayOverflow[rayOverflowOffset] = gridLoss;' : ''}`
  });
  if (rayRecords) {
    const second = rayInputs.targets ? 'targets' : 'directions';
    add('pack-rays', {
      bindings: [
        ...Object.entries(rayInputs).map(([name, view]) => getWGSLKernelBinding(name, view)),
        getWGSLKernelBinding('rayRecords', rayRecords, 'read_write')
      ],
      declarations: Object.entries(rayInputs)
        .map(([name, view]) => getReadAccessor(name, view))
        .join('\n'),
      invocationCount: rayCount,
      body: `
let first = readOrigins(index);
let second = read${getBindingTitle(second)}(index);
let address = rayRecordsOffset + index * ${PACKED_RAY_WORDS}u;
rayRecords[address] = first.x;
rayRecords[address + 1u] = first.y;
rayRecords[address + 2u] = first.z;
rayRecords[address + 3u] = second.x;
rayRecords[address + 4u] = second.y;
rayRecords[address + 5u] = second.z;
${rayInputs.segments ? 'let segment = readSegments(index); rayRecords[address + 6u] = segment.x; rayRecords[address + 7u] = segment.y;' : ''}`
    });
  }
  let nextWord = 0;
  const destinations = outputEntries.map(([name, view]) => {
    const stride = view.rowByteLength / 4;
    const word = nextWord;
    nextWord += stride;
    return {name, view, stride, word};
  });
  const writeAccessors = destinations.map(({name, view, stride, word}) => {
    const type = view.format === 'uint32' ? 'u32' : stride === 1 ? 'f32' : `vec${stride}f`;
    return `fn write${getBindingTitle(name)}(row: u32, value: ${type}) {
    let address = rayResultsOffset + row * ${resultStride}u + ${word}u;
    ${Array.from({length: stride}, (_, component) => {
      const value = stride === 1 ? 'value' : `value[${component}u]`;
      return `rayResults[address + ${component}u] = ${directResult || type === 'u32' ? value : `bitcast<u32>(${value})`};`;
    }).join('\n    ')}
  }`;
  });
  const declarations = [
    SPLAT_COVARIANCE_WGSL,
    SPLAT_RAY_PRECISION_WGSL,
    RAY_GEOMETRY_WGSL,
    rayScene ? getRaySceneWGSL() : EMPTY_SCENE_WGSL,
    hasCandidates ? getResponseWGSL(Boolean(plan.integrateDensity)) : '',
    ...(parameters ? [getReadAccessor('parameters', parameters)] : []),
    ...(literalUpload ? [getReadAccessor('rayDefaults', literalUpload.parameters)] : []),
    ...Object.entries(inputs).map(([name, view]) => getReadAccessor(name, view)),
    ...writeAccessors,
    plan.declarations
  ].join('\n');
  add('ray-walk', {
    bindings: [
      getWGSLKernelBinding('rayDetails', rayDetails),
      ...(rayScene
        ? [
            getWGSLKernelBinding('rayScene', rayScene),
            getWGSLKernelBinding('rayOffsets', rayGrid.cellOffsets),
            getWGSLKernelBinding('sceneRows', rayGrid.sceneRows)
          ]
        : []),
      ...(rayRecords ? [getWGSLKernelBinding('rayRecords', rayRecords)] : []),
      ...(parameters ? [getWGSLKernelBinding('parameters', parameters)] : []),
      ...(literalUpload ? [getWGSLKernelBinding('rayDefaults', literalUpload.parameters)] : []),
      ...Object.entries(inputs).map(([name, view]) => getWGSLKernelBinding(name, view)),
      ...(rayResults ? [getWGSLKernelBinding('rayResults', rayResults, 'read_write')] : []),
      ...(candidateOverflow
        ? [getWGSLKernelBinding('rayOverflow', candidateOverflow, 'atomic')]
        : [])
    ],
    workgroupSize: 32,
    invocationCount: rayCount,
    declarations,
    body: getWalkBody(plan)
  });
  if (rayResults && !directResult) {
    for (let first = 0; first < destinations.length; first += 7) {
      const batch = destinations.slice(first, first + 7);
      add(`publish-${first / 7}`, {
        bindings: [
          getWGSLKernelBinding('rayResults', rayResults),
          ...batch.map(({name, view}) =>
            getWGSLKernelBinding(`output${getBindingTitle(name)}`, view, 'read_write')
          )
        ],
        invocationCount: rayCount,
        body: batch
          .flatMap(({name, view, word, stride}) => {
            const target = `output${getBindingTitle(name)}`;
            return Array.from({length: stride}, (_, component) => {
              const value = `rayResults[rayResultsOffset + index * ${resultStride}u + ${word + component}u]`;
              return `${target}[${target}Offset + index * ${stride}u + ${component}u] = ${view.format === 'uint32' ? value : `bitcast<f32>(${value})`};`;
            });
          })
          .join('\n')
      });
    }
  }
  return nodes;
}

const RAY_GEOMETRY_WGSL = /* wgsl */ `
const RAY_FAR = 0x1.fffffep127f;

fn isRayVectorFinite(value: vec3f) -> bool {
  return all((bitcast<vec3u>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}

fn getRayLargestComponent(value: vec3f) -> f32 {
  return max(max(abs(value.x), abs(value.y)), abs(value.z));
}

fn isRayDirectionZero(value: vec3f) -> bool {
  return all((bitcast<vec3u>(value) & vec3u(0x7fffffffu)) == vec3u(0u));
}

struct RayDirectionRatios {
  vector: vec3f,
  slope: mat3x2f,
  magnitude: vec2f,
  magnitudeSquared: vec2f,
  dominantAxis: u32,
}

fn getRayDirectionRatios(value: vec3f, residual: vec3f) -> RayDirectionRatios {
  let words = bitcast<vec3u>(value);
  let absoluteWords = words & vec3u(0x7fffffffu);
  var dominantAxis = select(0u, 1u, absoluteWords.y > absoluteWords.x);
  dominantAxis = select(dominantAxis, 2u, absoluteWords.z > absoluteWords[dominantAxis]);
  let exponent = absoluteWords[dominantAxis] >> 23u;
  var ratios: vec3f;
  if (exponent == 0u) {
    // In an all-subnormal vector every component has the same binary exponent.
    let mantissas = vec3f(absoluteWords);
    ratios = select(mantissas, -mantissas, (words & vec3u(0x80000000u)) != vec3u(0u));
  } else {
    // Scale by a power of two so the input direction ratios survive normalization.
    ratios = ldexp(value, vec3i(127 - i32(exponent)));
  }
  var slope = rayLiftVector(ratios);
  if (exponent != 0u && any(residual != vec3f(0.0))) {
    let low = ldexp(residual, vec3i(127 - i32(exponent)));
    slope = mat3x2f(vec2f(ratios.x, low.x), vec2f(ratios.y, low.y), vec2f(ratios.z, low.z));
  }
  let squared = rayDot(slope, slope);
  return RayDirectionRatios(ratios, slope, raySqrt(squared), squared, dominantAxis);
}

// A nonrepresentable plane time lies outside the useful float32 segment extent.
fn getRayPlaneTime(position: vec2f, direction: vec2f, plane: vec2f) -> vec2f {
  let difference = rayAdd(plane, -position);
  if (difference.x == 0.0) { return vec2f(0.0); }
  let magnitude = abs(direction.x);
  if (!isSplatFinite(difference.x) || magnitude < 0x1p-126f ||
      (magnitude < 1.0 && abs(difference.x) >= RAY_FAR * magnitude)) {
    return vec2f(select(-RAY_FAR, RAY_FAR, (difference.x > 0.0) == (direction.x > 0.0)), 0.0);
  }
  return rayDivide(difference, direction);
}

fn isRayIntervalOwner(peak: vec2f, begin: vec2f, end: vec2f,
                      includeBegin: bool, includeEnd: bool) -> bool {
  return (rayLess(begin, peak) || (includeBegin && all(peak == begin))) &&
    (rayLess(peak, end) || (includeEnd && all(peak == end)));
}

fn rayGridPlane(cell: i32, cellSize: f32) -> vec2f {
  return rayMultiply(vec2f(f32(cell), 0.0), vec2f(cellSize, 0.0));
}

struct RayInterval {
  begin: vec2f,
  end: vec2f,
  beginIncluded: bool,
  endIncluded: bool,
  valid: bool,
}

fn clipRayToBox(origin: mat3x2f, direction: mat3x2f, high: mat3x2f,
                begin: vec2f, end: vec2f) -> RayInterval {
  var interval = RayInterval(begin, end, true, true, true);
  for (var axis = 0u; axis < 3u; axis++) {
    if (abs(direction[axis].x) < 0x1p-126f) {
      if (rayLess(origin[axis], vec2f(0.0)) || !rayLess(origin[axis], high[axis])) {
        return RayInterval(vec2f(0.0), vec2f(0.0), false, false, false);
      }
    } else {
      let first = getRayPlaneTime(origin[axis], direction[axis], vec2f(0.0));
      let last = getRayPlaneTime(origin[axis], direction[axis], high[axis]);
      let reversed = rayLess(last, first);
      let near = select(first, last, reversed);
      let far = select(last, first, reversed);
      let nearIncluded = direction[axis].x > 0.0;
      if (rayLess(interval.begin, near)) {
        interval.begin = near;
        interval.beginIncluded = nearIncluded;
      } else if (all(interval.begin == near)) {
        interval.beginIncluded = interval.beginIncluded && nearIncluded;
      }
      if (rayLess(far, interval.end)) {
        interval.end = far;
        interval.endIncluded = !nearIncluded;
      } else if (all(interval.end == far)) {
        interval.endIncluded = interval.endIncluded && !nearIncluded;
      }
    }
  }
  interval.valid = rayLess(interval.begin, interval.end) ||
    (all(interval.begin == interval.end) && interval.beginIncluded && interval.endIncluded);
  return interval;
}
`;

const EMPTY_SCENE_WGSL = /* wgsl */ `
fn readRayScenePositions(row: u32) -> vec3f { return vec3f(0.0); }
fn readRaySceneScales(row: u32) -> vec3f { return vec3f(0.0); }
fn readRaySceneRotations(row: u32) -> vec4f { return vec4f(1.0, 0.0, 0.0, 0.0); }
`;

function getRaySceneWGSL(): string {
  return /* wgsl */ `
fn getRaySceneAddress(row: u32) -> u32 { return raySceneOffset + row * ${PACKED_SCENE_WORDS}u; }
fn readRayScenePositions(row: u32) -> vec3f {
  let address = getRaySceneAddress(row);
  return bitcast<vec3f>(vec3u(rayScene[address], rayScene[address + 1u], rayScene[address + 2u]));
}
fn readRaySceneScales(row: u32) -> vec3f {
  let address = getRaySceneAddress(row) + 3u;
  return bitcast<vec3f>(vec3u(rayScene[address], rayScene[address + 1u], rayScene[address + 2u]));
}
fn readRaySceneRotations(row: u32) -> vec4f {
  let address = getRaySceneAddress(row) + 6u;
  return bitcast<vec4f>(vec4u(rayScene[address], rayScene[address + 1u], rayScene[address + 2u], rayScene[address + 3u]));
}
fn readRaySceneOpacity(row: u32) -> f32 {
  return bitcast<f32>(rayScene[getRaySceneAddress(row) + 10u]);
}
fn isRaySceneUnmasked(row: u32) -> bool {
  return rayScene[getRaySceneAddress(row) + 11u] != 0u;
}
`;
}

function getResponseWGSL(integrateDensity: boolean): string {
  return /* wgsl */ `
struct RayGaussian {
  peak: vec2f,
  m2: f32,
  metricLength: f32,
  eligible: bool,
  unresolved: bool,
  peakAtCentre: bool,
}

fn getRayGaussian(origin: vec3f, ratios: RayDirectionRatios, centre: vec3f, scale: vec3f,
                  rotation: vec4f, supportSigma: f32) -> RayGaussian {
  let outside = RayGaussian(vec2f(0.0), 0.0, 0.0, false, false, false);
  let unresolved = RayGaussian(vec2f(0.0), 0.0, 0.0, false, true, false);
  if (any(bitcast<vec3u>(scale) < vec3u(0x00800000u))) { return unresolved; }
  let delta = mat3x2f(
    raySplitSum(centre.x, -origin.x), raySplitSum(centre.y, -origin.y), raySplitSum(centre.z, -origin.z)
  );
  let dominantComponent = ratios.vector[ratios.dominantAxis];
  let anchor = rayRound(delta[ratios.dominantAxis].x / dominantComponent);
  if (!isSplatFinite(anchor)) { return unresolved; }
  // Remove the large along-ray component in the original direction ratios. The low
  // parts retain the actual local displacement even after a distant subtraction.
  let slope = ratios.slope;
  let anchorPair = vec2f(anchor, 0.0);
  let nearby = mat3x2f(
    rayAdd(delta[0], -rayMultiply(anchorPair, slope[0])),
    rayAdd(delta[1], -rayMultiply(anchorPair, slope[1])),
    rayAdd(delta[2], -rayMultiply(anchorPair, slope[2]))
  );
  var metricDirection = slope;
  var metricOffset = nearby;
  var metricSquared = ratios.magnitudeSquared;
  var exponent = 0;
  let spherical = all(scale == vec3f(scale.x));
  if (!spherical) {
    let axes = getSplatRotationMatrix(rotation);
    metricDirection = rayDivideVector(rayRotateVector(slope, axes), scale);
    metricOffset = rayDivideVector(rayRotateVector(nearby, axes), scale);
    let largest = getRayLargestComponent(vec3f(metricDirection[0].x, metricDirection[1].x, metricDirection[2].x));
    if (!isSplatFinite(largest) || largest < 0x1p-126f) { return unresolved; }
    // Keep the squared metric direction in a representable range.
    exponent = frexp(largest).exp - 1;
    metricDirection = mat3x2f(
      ldexp(metricDirection[0], vec2i(-exponent)), ldexp(metricDirection[1], vec2i(-exponent)),
      ldexp(metricDirection[2], vec2i(-exponent))
    );
    metricSquared = rayDot(metricDirection, metricDirection);
  }

  // Metric projection for t*. The spherical route is independent of scale.
  let projected = rayDivide(rayDot(metricDirection, metricOffset), metricSquared);
  let correction = ldexp(projected, vec2i(-exponent));
  let peak = rayMultiply(rayAdd(anchorPair, correction), ratios.magnitude);
  if (!isSplatFinite(peak.x)) { return unresolved; }
  // Use ||v x offset||² <= ||v||² sigma², with no rounded quotient in the predicate.
  let metricCross = rayCross(metricDirection, metricOffset);
  var perpendicular = metricCross;
  if (spherical) { perpendicular = rayDivideVector(metricCross, scale); }
  let residualSquared = rayDot(perpendicular, perpendicular);
  if (!isSplatFinite(residualSquared.x)) { return unresolved; }
  let support = vec2f(supportSigma, 0.0);
  let limit = rayMultiply(metricSquared, rayMultiply(support, support));
  var comparisonOutside = rayLess(limit, residualSquared);
  if (spherical && isSplatFinite(limit.x) && compareRayGeometry(residualSquared, limit) == 0) {
    // Close to the support surface, avoid division roundoff before a sphere's comparison.
    let radius = rayMultiply(vec2f(scale.x, 0.0), support);
    let sphereLimit = rayMultiply(metricSquared, rayMultiply(radius, radius));
    let unscaledSquared = rayDot(metricCross, metricCross);
    if (sphereLimit.x >= 0x1p-126f && isSplatFinite(sphereLimit.x) && isSplatFinite(unscaledSquared.x)) {
      comparisonOutside = rayLess(sphereLimit, unscaledSquared);
    }
  }
  if (isSplatFinite(limit.x) && comparisonOutside) { return outside; }
  if (limit.x == 0.0 && residualSquared.x == 0.0 &&
      (any(metricCross[0] != vec2f(0.0)) || any(metricCross[1] != vec2f(0.0)) ||
        any(metricCross[2] != vec2f(0.0)))) { return unresolved; }
  let m2 = max(0.0, rayDivide(residualSquared, metricSquared).x);
  var metricLength = 1.0 / scale.x;
  if (!spherical) {
    metricLength = ldexp(sqrt(metricSquared.x) / ratios.magnitude.x, exponent);
  }
  if (!isSplatFinite(m2)) { return unresolved; }
  // No projection is needed if the centre is exactly at the original-slope anchor.
  let peakAtCentre = all(nearby[0] == vec2f(0.0)) && all(nearby[1] == vec2f(0.0)) &&
    all(nearby[2] == vec2f(0.0));
  return RayGaussian(peak, m2, metricLength, true, false, peakAtCentre);
}

fn getRayComplement(alpha: f32) -> f32 {
  return rayComplement(alpha).x;
}

// The distance order of two spheres on an axial ray is the order of their centers
// along the ray. Resolve it without a projection when the general comparison ties.
fn compareRayResponsePeaks(peak: vec2f, otherPeak: vec2f, row: u32, otherRow: u32,
                           exactAxis: u32, axialDirection: f32) -> i32 {
  let order = compareRayGeometry(peak, otherPeak);
  if (order != 0 || exactAxis == 3u) { return order; }
  let scale = readRaySceneScales(row);
  let otherScale = readRaySceneScales(otherRow);
  if (any(scale != vec3f(scale.x)) || any(otherScale != vec3f(otherScale.x))) { return order; }
  let centre = readRayScenePositions(row)[exactAxis];
  let otherCentre = readRayScenePositions(otherRow)[exactAxis];
  if (centre == otherCentre) { return 0; }
  return select(-1, 1, (centre > otherCentre) == (axialDirection > 0.0));
}

${integrateDensity ? RAY_DENSITY_WGSL : ''}
`;
}

const RAY_DENSITY_WGSL = /* wgsl */ `
${ERFC_VALUE_WGSL}

fn getRayDensityArgument(delta: f32, multiplier: f32) -> f32 {
  if (delta == 0.0) { return 0.0; }
  if (!isSplatFinite(delta)) { return select(-12.0, 12.0, delta > 0.0); }
  if (multiplier > 1.0 && abs(delta) > 12.0 / multiplier) {
    return select(-12.0, 12.0, delta > 0.0);
  }
  return clamp(delta * multiplier, -12.0, 12.0);
}

fn getRayDensity(tMin: f32, upperBound: vec2f, gaussian: RayGaussian, amplitude: f32) -> f32 {
  if (amplitude == 0.0) { return 0.0; }
  // Keep the erf multiplier normal for a very wide Gaussian. Rescale its coordinate
  // differences inversely. The original width still measures the integral in scene units.
  let shift: i32 = select(0, 16, gaussian.metricLength < 0x1p-125f);
  let multiplier: f32 = ldexp(gaussian.metricLength, shift) * 0.7071067811865476;
  let lower = getRayDensityArgument(ldexp(rayAdd(vec2f(tMin, 0.0), -gaussian.peak).x, -shift), multiplier);
  let upper = getRayDensityArgument(ldexp(rayAdd(upperBound, -gaussian.peak).x, -shift), multiplier);
  let width = rayAdd(upperBound, vec2f(-tMin, 0.0)).x;
  let middle = (lower + upper) * 0.5;
  // A midpoint expansion avoids subtracting nearly equal erfc values. The omitted term
  // is fourth order in the scaled width.
  if (isSplatFinite(width) && abs(middle) < 10.0) {
    let scaledWidth: f32 = ldexp(width, -shift) * multiplier;
    if (scaledWidth * (1.0 + abs(middle)) < 0.025) {
      let correction = (2.0 * middle * middle - 1.0) * scaledWidth * scaledWidth / 12.0;
      return (amplitude * exp(-middle * middle) * (1.0 + correction)) * width;
    }
  }
  var difference: f32;
  if (upper <= 0.0) {
    difference = erfcValue(-upper) - erfcValue(-lower);
  } else {
    difference = erfcValue(lower) - erfcValue(upper);
  }
  return ((amplitude * max(0.0, difference)) * 1.2533141373155003) / gaussian.metricLength;
}

fn cellContainsDensityRow(row: u32, firstPair: u32, lastPair: u32) -> bool {
  var low = firstPair;
  var high = lastPair;
  for (var search = 0u; search < ${MAXIMUM_DENSITY_CSR_SEARCH_STEPS}u; search++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let candidate = sceneRows[sceneRowsOffset + middle];
    if (candidate == row) { return true; }
    if (candidate < row) { low = middle + 1u; }
    else { high = middle; }
  }
  return false;
}
`;

function getRayInitialization(dispatch: SplatRayWalkDispatch): string {
  if (dispatch.kind === 'generated') return dispatch.generate;
  const load = /* wgsl */ `
let rayAddress = rayRecordsOffset + index * ${PACKED_RAY_WORDS}u;
origin = vec3f(rayRecords[rayAddress], rayRecords[rayAddress + 1u], rayRecords[rayAddress + 2u]);
let secondPoint = vec3f(rayRecords[rayAddress + 3u], rayRecords[rayAddress + 4u], rayRecords[rayAddress + 5u]);
`;
  if (dispatch.targets) {
    return /* wgsl */ `${load}
let endpointDelta = mat3x2f(raySplitSum(secondPoint.x, -origin.x),
  raySplitSum(secondPoint.y, -origin.y), raySplitSum(secondPoint.z, -origin.z));
direction = vec3f(endpointDelta[0].x, endpointDelta[1].x, endpointDelta[2].x);
directionResidual = vec3f(endpointDelta[0].y, endpointDelta[1].y, endpointDelta[2].y);
invalidRay = !isRayVectorFinite(secondPoint) || !isRayVectorFinite(direction);
zeroLength = !invalidRay && isRayDirectionZero(direction);
let directionScale = getRayLargestComponent(direction);
invalidRay = invalidRay || (!zeroLength && directionScale < 0x1p-126f);
`;
  }
  return /* wgsl */ `${load}
direction = secondPoint;
tMin = ${dispatch.segments ? 'rayRecords[rayAddress + 6u]' : getParameterExpression(dispatch.tMin ?? DEFAULT_RAY_T_MIN, RAY_LITERAL_PARAMETER_WORD.tMin)};
tMax = ${dispatch.segments ? 'rayRecords[rayAddress + 7u]' : getParameterExpression(dispatch.tMax ?? DEFAULT_RAY_T_MAX, RAY_LITERAL_PARAMETER_WORD.tMax)};
`;
}

function getWalkBody(plan: SplatRayWalkPlan): string {
  const {rayGrid, dispatch, candidateOverflow, hasCandidates} = plan;
  const dimensions = rayGrid.dimensions.join(', ');
  const responseWalk =
    hasCandidates && plan.responses !== false
      ? /* wgsl */ `
    if (clipped.valid && gridPairCount > 0u) {
      let minimumAlpha = ${getParameterExpression(plan.minimumAlpha, RAY_LITERAL_PARAMETER_WORD.minimumAlpha)};
      ${getGridTraversal(plan, 'clipped', getWalkCell(plan, false))}
    }`
      : '';
  const densityWalk =
    hasCandidates && plan.integrateDensity
      ? /* wgsl */ `
    if (rayLess(vec2f(tMin, 0.0), rayUpper) && gridPairCount > 0u) {
      let densityClip = clipRayToBox(originInGrid, preciseDirection, gridSpanPrecise, vec2f(-RAY_FAR, 0.0), vec2f(RAY_FAR, 0.0));
      if (densityClip.valid) {
        var previousFirstPair = 0u;
        var previousLastPair = 0u;
        ${getGridTraversal(plan, 'densityClip', getWalkCell(plan, true))}
      }
    }`
      : '';
  return /* wgsl */ `
rayRoundingMask = rayDetails[rayDetailsOffset + 7u];
var origin = vec3f(0.0);
var direction = vec3f(0.0);
var directionResidual = vec3f(0.0);
var tMin = 0.0;
var tMax = 0.0;
var invalidRay = false;
var zeroLength = false;
${getRayInitialization(dispatch)}
invalidRay = invalidRay || !isRayVectorFinite(origin) || !isRayVectorFinite(direction) ||
  !isSplatFinite(tMin) || !isSplatFinite(tMax) || tMin > tMax ||
  (!zeroLength && isRayDirectionZero(direction));
var rayUpper = vec2f(tMax, 0.0);
var directionRatios = RayDirectionRatios(vec3f(0.0), rayLiftVector(vec3f(0.0)),
  vec2f(1.0, 0.0), vec2f(1.0, 0.0), 0u);
var preciseDirection = rayLiftVector(vec3f(0.0));
if (!invalidRay && !zeroLength) {
  directionRatios = getRayDirectionRatios(direction, directionResidual);
  ${
    dispatch.kind === 'views' && dispatch.targets
      ? `
  let axis = directionRatios.dominantAxis;
  let endpointParameter = rayDivide(endpointDelta[axis], directionRatios.slope[axis]);
  rayUpper = rayMultiply(endpointParameter, directionRatios.magnitude);
  tMax = rayUpper.x;
  invalidRay = !isSplatFinite(tMax);`
      : ''
  }
  let slope = directionRatios.slope;
  preciseDirection = mat3x2f(rayDivide(slope[0], directionRatios.magnitude),
    rayDivide(slope[1], directionRatios.magnitude), rayDivide(slope[2], directionRatios.magnitude));
  direction = directionRatios.vector / directionRatios.magnitude.x;
}

let gridOrigin = bitcast<vec3f>(vec3u(rayDetails[rayDetailsOffset], rayDetails[rayDetailsOffset + 1u], rayDetails[rayDetailsOffset + 2u]));
let cellSize = bitcast<f32>(rayDetails[rayDetailsOffset + 3u]);
let supportSigma = bitcast<f32>(rayDetails[rayDetailsOffset + 4u]);
let shape = vec3i(${dimensions});
let gridSpan = vec3f(shape) * cellSize;
let gridHigh = fma(vec3f(shape), vec3f(cellSize), gridOrigin);
let gridValid: bool = isRayVectorFinite(gridOrigin) && isRayVectorFinite(gridHigh) &&
  isRayVectorFinite(gridSpan) && all(gridSpan > vec3f(0.0)) &&
  isSplatFinite(cellSize) && cellSize >= 0x1p-126f &&
  isSplatFinite(supportSigma) && supportSigma > 0.0;
var truncated: bool = rayDetails[rayDetailsOffset + 5u] != 0u || !gridValid;
var missedGrid = false;
var remainingTransparency = vec2f(1.0, 0.0);
var segmentTransparency = vec2f(1.0, 0.0);
var segmentHasResponse = false;
${
  hasCandidates && plan.responses !== false && plan.walk === 'ordered'
    ? 'let transparencyFloor = rayMultiply(RAY_FLOOR_FACTOR, RAY_FLOOR_FACTOR);'
    : ''
}
var densityIntegral = 0.0;
var contributionCount = 0u;
var stop = false;
var ceasedVisits = false;
${plan.initialize ?? ''}
let rayAxis = directionRatios.dominantAxis;
let axialDirection = direction[rayAxis];
let axialComponents = vec3u(0u, 1u, 2u) == vec3u(rayAxis);
let exactAxis = select(3u, rayAxis, abs(axialDirection) == 1.0 &&
  all(select(direction == vec3f(0.0), vec3<bool>(true), axialComponents)));
if (!invalidRay && !zeroLength && gridValid) {
  let originInGrid = mat3x2f(raySplitSum(origin.x, -gridOrigin.x),
    raySplitSum(origin.y, -gridOrigin.y), raySplitSum(origin.z, -gridOrigin.z));
  let gridSpanPrecise = mat3x2f(rayGridPlane(shape.x, cellSize), rayGridPlane(shape.y, cellSize),
    rayGridPlane(shape.z, cellSize));
  let clipped = clipRayToBox(originInGrid, preciseDirection, gridSpanPrecise, vec2f(tMin, 0.0), rayUpper);
  missedGrid = !clipped.valid;
  ${hasCandidates ? `let gridPairCount = min(rayDetails[rayDetailsOffset + 6u], ${rayGrid.sceneRows.length}u);` : ''}
  ${responseWalk}
  ${densityWalk}
}
${candidateOverflow ? 'if (truncated && atomicLoad(&rayOverflow[rayOverflowOffset]) == 0u) { atomicOr(&rayOverflow[rayOverflowOffset], 1u); }' : ''}
let transmittance = remainingTransparency.x;
let opacity = rayOpacity(remainingTransparency);
let segmentTransmittance = segmentTransparency.x;
let segmentOpacity = ${plan.includeSegmentOpacity ? 'rayOpacity(segmentTransparency)' : '0.0'};
${plan.finish}
`;
}

function getGridTraversal(plan: SplatRayWalkPlan, interval: string, processCell: string): string {
  const {rayGrid, maximumRayCells} = plan;
  const gridStepBound = rayGrid.dimensions[0] + rayGrid.dimensions[1] + rayGrid.dimensions[2];
  return /* wgsl */ `
// Use both words of the entry time before flooring. Its rounded word alone can
// place the initial point several cells away when a distant ray meets a fine grid.
let startPoint = vec3f(
  rayAdd(originInGrid[0], rayMultiply(${interval}.begin, preciseDirection[0])).x,
  rayAdd(originInGrid[1], rayMultiply(${interval}.begin, preciseDirection[1])).x,
  rayAdd(originInGrid[2], rayMultiply(${interval}.begin, preciseDirection[2])).x
);
let gridCoordinate = clamp(startPoint / cellSize, vec3f(0.0), vec3f(shape));
var cell = clamp(vec3i(floor(gridCoordinate)), vec3i(0), shape - vec3i(1));
let step: vec3i = vec3i(select(vec3f(0.0), sign(direction), abs(direction) >= vec3f(0x1p-126f)));
// Correct a rounded initial floor by comparing against both neighbouring planes.
for (var axis = 0u; axis < 3u; axis++) {
  let lower = rayGridPlane(cell[axis], cellSize);
  let upper = rayGridPlane(cell[axis] + 1, cellSize);
  if (abs(direction[axis]) < 0x1p-126f) {
    if (cell[axis] > 0 && rayLess(originInGrid[axis], lower)) { cell[axis]--; }
    else if (cell[axis] + 1 < shape[axis] && !rayLess(originInGrid[axis], upper)) { cell[axis]++; }
  } else {
    let lowerTime = getRayPlaneTime(originInGrid[axis], preciseDirection[axis], lower);
    let upperTime = getRayPlaneTime(originInGrid[axis], preciseDirection[axis], upper);
    if (cell[axis] > 0 && !all(lowerTime == ${interval}.begin) &&
        rayLess(${interval}.begin, lowerTime) == (step[axis] > 0)) { cell[axis]--; }
    else if (cell[axis] + 1 < shape[axis] && (all(upperTime == ${interval}.begin) ||
        rayLess(upperTime, ${interval}.begin) == (step[axis] > 0))) { cell[axis]++; }
  }
}
var cellBegin = ${interval}.begin;
var ownsBegin = ${interval}.beginIncluded;
var visitedCells = 0u;
for (var gridStep = 0u; gridStep < ${gridStepBound}u; gridStep++) {
  let farTime = vec2f(RAY_FAR, 0.0);
  var planeTimes = mat3x2f(farTime, farTime, farTime);
  for (var axis = 0u; axis < 3u; axis++) {
    if (abs(direction[axis]) >= 0x1p-126f) {
      let planeIndex = cell[axis] + select(0, 1, step[axis] > 0);
      let plane = rayGridPlane(planeIndex, cellSize);
      planeTimes[axis] = getRayPlaneTime(originInGrid[axis], preciseDirection[axis], plane);
    }
  }
  var crossing = planeTimes[0];
  if (rayLess(planeTimes[1], crossing)) { crossing = planeTimes[1]; }
  if (rayLess(planeTimes[2], crossing)) { crossing = planeTimes[2]; }
  let crosses = !rayLess(${interval}.end, crossing);
  let cellEnd = select(${interval}.end, select(crossing, cellBegin, rayLess(crossing, cellBegin)), crosses);
  let crossesAxis = vec3<bool>(all(planeTimes[0] == crossing),
    all(planeTimes[1] == crossing), all(planeTimes[2] == crossing));
  let nextCell: vec3i = cell + select(vec3i(0), step, select(vec3<bool>(false), crossesAxis, crosses));
  let boundaryOwner = max(cell, nextCell);
  let boundaryInGrid = all(boundaryOwner < shape);
  let ownerIsCurrent = all(boundaryOwner == cell);
  let ownerIsNext = all(boundaryOwner == nextCell);
  let done = !rayLess(crossing, ${interval}.end) || any(nextCell < vec3i(0)) || any(nextCell >= shape);
  let endIncluded = ${interval}.endIncluded || !all(cellEnd == ${interval}.end);
  let visitBoundary = crosses && boundaryInGrid && endIncluded && !ownerIsCurrent && (done || !ownerIsNext);
  for (var intervalIndex = 0u; intervalIndex < 2u; intervalIndex++) {
    let pointOnly = intervalIndex == 1u;
    if (pointOnly && !visitBoundary) { break; }
    let intervalCell = select(cell, boundaryOwner, pointOnly);
    let intervalBegin = select(cellBegin, cellEnd, pointOnly);
    let intervalEnd = cellEnd;
    let includeBegin = ownsBegin || pointOnly;
    let includeEnd = endIncluded && (!crosses || ownerIsCurrent || pointOnly);
    if (all(intervalBegin == intervalEnd) && !(includeBegin && includeEnd)) { continue; }
    if (visitedCells >= ${maximumRayCells}u) { truncated = true; break; }
    visitedCells++;
    ${processCell}
  }
  if (done) { break; }
  if (visitedCells >= ${maximumRayCells}u || gridStep + 1u == ${gridStepBound}u) {
    truncated = true;
    break;
  }
  cell = nextCell;
  cellBegin = cellEnd;
  ownsBegin = ownerIsNext;
}
`;
}

function getWalkCell(plan: SplatRayWalkPlan, density: boolean): string {
  const {rayGrid, maximumCellSplats, maximumCellResponses, rowCount, dispatch} = plan;
  const axialSegmentCheck =
    dispatch.kind === 'views' && dispatch.targets
      ? /* wgsl */ `
    let originCoordinate = origin[rayAxis];
    let targetCoordinate = secondPoint[rayAxis];
    if (centre[rayAxis] < min(originCoordinate, targetCoordinate) ||
        centre[rayAxis] > max(originCoordinate, targetCoordinate)) { continue; }`
      : /* wgsl */ `
    let exactPeak = raySplitSum(centre[rayAxis], -origin[rayAxis]) * axialDirection;
    if (rayLess(exactPeak, rayLower) || rayLess(rayUpper, exactPeak)) { continue; }`;
  const ordered = !density && plan.walk === 'ordered';
  const fullTransmittance =
    !ordered || plan.includeSegmentTransmittance || plan.includeSegmentOpacity;
  const visit = plan.visit ?? '';
  return /* wgsl */ `
let cellIndex = u32(intervalCell.x) + ${rayGrid.dimensions[0]}u *
  (u32(intervalCell.y) + ${rayGrid.dimensions[1]}u * u32(intervalCell.z));
let firstPair = rayOffsets[rayOffsetsOffset + cellIndex];
let lastPair = rayOffsets[rayOffsetsOffset + cellIndex + 1u];
if (lastPair < firstPair || lastPair > gridPairCount) {
  truncated = true;
  ${density ? 'previousFirstPair = 0u; previousLastPair = 0u;' : ''}
  continue;
}
let listed = lastPair - firstPair;
truncated = truncated || listed > ${maximumCellSplats}u;
${
  ordered
    ? `
var sortedRows: array<u32, ${maximumCellResponses}>;
var sortedData: array<vec4f, ${maximumCellResponses}>;
var keptResponses = 0u;
var responseCount = 0u;`
    : ''
}
var previousRow = 0u;
var hasPreviousRow = false;
${density ? 'var sortedCell = true;' : ''}
for (var candidate = 0u; candidate < ${maximumCellSplats}u; candidate++) {
  if (candidate >= listed) { break; }
  let row = sceneRows[sceneRowsOffset + firstPair + candidate];
  if (row >= ${rowCount}u || (hasPreviousRow && row <= previousRow)) {
    truncated = true;
    ${density ? 'sortedCell = false;' : ''}
    continue;
  }
  previousRow = row;
  hasPreviousRow = true;
  ${density ? 'if (cellContainsDensityRow(row, previousFirstPair, previousLastPair)) { continue; }' : ''}
  if (!isRaySceneUnmasked(row)) { continue; }
  let centre = readRayScenePositions(row);
  let scale = readRaySceneScales(row);
  let rotation = readRaySceneRotations(row);
  let rowOpacity = readRaySceneOpacity(row);
  if (!isSplatRowValid(centre, scale, rotation, rowOpacity)) { continue; }
  let gaussian = getRayGaussian(origin, directionRatios, centre, scale, rotation, supportSigma);
  truncated = truncated || gaussian.unresolved;
  if (!gaussian.eligible) { continue; }
  let amplitude = select(rowOpacity * exp(-0.5 * gaussian.m2), rowOpacity, gaussian.m2 == 0.0);
  ${
    density
      ? `if (amplitude > 0.0) {
    if (!isSplatFinite(gaussian.metricLength) || gaussian.metricLength < 0x1p-126f) {
      truncated = true;
    } else {
      let integral = getRayDensity(tMin, rayUpper, gaussian, amplitude);
      let total = densityIntegral + integral;
      if (isSplatFinite(total)) { densityIntegral = total; } else { truncated = true; }
    }
  }`
      : /* wgsl */ `
  let peak = gaussian.peak;
  let t = peak.x;
  let rayLower = vec2f(tMin, 0.0);
  let lowerOrder = compareRayGeometry(peak, rayLower);
  let upperOrder = compareRayGeometry(peak, rayUpper);
  if (lowerOrder < 0 || upperOrder > 0) { continue; }
  let sphereOnAxis = exactAxis < 3u && all(scale == vec3f(scale.x));
  if (sphereOnAxis && (lowerOrder == 0 || upperOrder == 0)) {
    ${axialSegmentCheck}
  }
  if (gaussian.peakAtCentre &&
      ((!clipped.beginIncluded && compareRayGeometry(peak, clipped.begin) == 0) ||
       (!clipped.endIncluded && compareRayGeometry(peak, clipped.end) == 0))) {
    // The original centre is the response coordinate. Comparing it directly avoids
    // rounding a collinear peak and its open slab crossing through different paths.
    if (!rayLess(raySplitSum(centre.x, -gridOrigin.x), gridSpanPrecise[0]) ||
        !rayLess(raySplitSum(centre.y, -gridOrigin.y), gridSpanPrecise[1]) ||
        !rayLess(raySplitSum(centre.z, -gridOrigin.z), gridSpanPrecise[2])) { continue; }
  }
  // Clipping to user endpoints still allows for projection roundoff on general rays.
  var ownershipPeak = peak;
  if (rayLess(peak, rayLower)) { ownershipPeak = rayLower; }
  if (rayLess(rayUpper, peak)) { ownershipPeak = rayUpper; }
  if (!isRayIntervalOwner(ownershipPeak, intervalBegin, intervalEnd, includeBegin, includeEnd)) { continue; }
  let m2 = gaussian.m2;
  let alpha = min(${GPU_SPLAT_MAXIMUM_ALPHA}, amplitude);
  if (!(alpha >= minimumAlpha)${plan.includeZeroAlphaResponses ? '' : ' || alpha <= 0.0'}) { continue; }
  // For an axial ray and a sphere, positive metric distance proves strict falloff.
  // A rounded alpha can conceal that falloff when the cutoff equals the row opacity.
  if (sphereOnAxis && m2 > 0.0 && minimumAlpha > 0.0 &&
      minimumAlpha < f32(${GPU_SPLAT_MAXIMUM_ALPHA}) && rowOpacity == minimumAlpha &&
      alpha == minimumAlpha) { continue; }
  ${
    fullTransmittance
      ? `segmentTransparency = rayMultiply(segmentTransparency, rayComplement(alpha));
  segmentHasResponse = segmentHasResponse || alpha > 0.0;`
      : ''
  }
  ${
    ordered
      ? getOrderedInsertion(maximumCellResponses)
      : /* wgsl */ `
  if (!ceasedVisits) {
    let responsePeak = peak;
    let transmittance = 1.0;
    let weight = alpha;
    let preciseWeight = select(vec2f(weight, 0.0), RAY_CAPPED_ALPHA, alpha == f32(${GPU_SPLAT_MAXIMUM_ALPHA}));
    let transparencyAfterResponse = rayMultiply(remainingTransparency, rayComplement(alpha));
    let opacityAfterResponse = rayOpacity(transparencyAfterResponse);
    ${visit}
    remainingTransparency = transparencyAfterResponse;
    contributionCount++;
    ceasedVisits = stop;
  }`
  }`
  }
}
${
  density
    ? `previousFirstPair = firstPair;
previousLastPair = select(firstPair, lastPair, sortedCell);`
    : ''
}
${
  ordered
    ? /* wgsl */ `
truncated = truncated || responseCount > ${maximumCellResponses}u;
for (var response = 0u; response < ${maximumCellResponses}u; response++) {
  if (response >= keptResponses || ceasedVisits) { break; }
  let row = sortedRows[response];
  let sample = sortedData[response];
  let responsePeak = sample.xy;
  let t = responsePeak.x;
  let alpha = sample.z;
  let m2 = sample.w;
  let transmittance = remainingTransparency.x;
  let complement = rayComplement(alpha);
  let alphaWords = select(rayAdd(vec2f(1.0, 0.0), -complement), RAY_CAPPED_ALPHA,
    alpha == f32(${GPU_SPLAT_MAXIMUM_ALPHA}));
  let preciseWeight = rayMultiply(remainingTransparency, alphaWords);
  let weight = preciseWeight.x;
  let transparencyAfterResponse = rayMultiply(remainingTransparency, complement);
  let opacityAfterResponse = rayOpacity(transparencyAfterResponse);
  ${visit}
  remainingTransparency = transparencyAfterResponse;
  contributionCount++;
  ceasedVisits = stop || rayLess(remainingTransparency, transparencyFloor);
}`
    : ''
}
`;
}

function getOrderedInsertion(maximumCellResponses: number): string {
  return /* wgsl */ `
  responseCount++;
  if (ceasedVisits) { continue; }
  var insertion = keptResponses;
  if (insertion == ${maximumCellResponses}u) {
    let last = insertion - 1u;
    let ordering = compareRayResponsePeaks(peak, sortedData[last].xy, row, sortedRows[last], exactAxis, axialDirection);
    if (ordering > 0 || (ordering == 0 && row >= sortedRows[last])) { continue; }
    insertion = last;
  }
  for (var shift = 0u; shift < ${maximumCellResponses}u; shift++) {
    if (insertion == 0u) { break; }
    let previous = insertion - 1u;
    let ordering = compareRayResponsePeaks(peak, sortedData[previous].xy, row, sortedRows[previous], exactAxis, axialDirection);
    if (ordering > 0 || (ordering == 0 && row >= sortedRows[previous])) { break; }
    sortedData[insertion] = sortedData[previous];
    sortedRows[insertion] = sortedRows[previous];
    insertion = previous;
  }
  sortedData[insertion] = vec4f(peak, alpha, m2);
  sortedRows[insertion] = row;
  keptResponses = min(keptResponses + 1u, ${maximumCellResponses}u);
`;
}
