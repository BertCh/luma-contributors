// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  doGraphDataViewsOverlap,
  GPUScan,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateGPUStorageBindingByteLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSamplingReplayParameters, validateSamplingSeed} from './sampling-seed';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {validatePointProcessView} from './point-process-utils';
import {
  SURVEY_ROLE_PHASE_COUNTER_BASE,
  validateSurveyReplacementCounts
} from './survey-sample/survey-replacement-design';
import {
  createSurveyReplacementNode,
  MAXIMUM_SURVEY_REPLACEMENT_POOL_COUNT
} from './survey-sample/survey-replacement-nodes';

/** Most rows: row validity and selection scan every row in one invocation per stratum. */
const MAXIMUM_ROW_COUNT = 4096;
/** Most strata: each stratum adds one serial selection node to the graph. */
const MAXIMUM_STRATUM_COUNT = 256;
/** Stratum IDs are packed beside the 4-bit quadtree level in 32-bit Philox counters. */
const MAXIMUM_STRATUM_ID_EXCLUSIVE = 16777216;
/** Published auto sort uses local bitonic through 256 rows, then 16-bucket radix histograms. */
const BALANCED_SAMPLE_SORT_WORKGROUP_SIZE = 256;
const BALANCED_SAMPLE_SORT_BUCKET_COUNT = 16;
/** Upper bounds for a published auto sort pass and segmented scan at the frame row cap. */
const BALANCED_SAMPLE_SORT_NODE_ALLOWANCE = 128;
const BALANCED_SAMPLE_SCAN_NODE_ALLOWANCE = 32;

/** One stratum of the finite-point equal-probability design. */
export type GPUSpatialSampleAllocation = {stratumId: number; sampleCount: number};

/** Opt-in replacement for the finite sampling frame. */
export type GPUSpatialSampleReplacement = {
  /** One reservation count per allocation, in allocation order. */
  oversampleCounts: readonly number[];
  /** One word per frame row. Nonzero means the site can be used. Omit to plan the draw. */
  mask?: GraphDataView<'uint32'>;
};

/** Randomized hierarchical order followed by circular systematic selection. */
export type GPUSpatialBalancedSampleProps = {
  id?: string;
  /** Planar only; longitude-latitude is rejected. Default planar. */
  spatialContext?: GPUSpatialContext;
  positions: GraphDataView<'float32x2'>;
  /** Stable user frame IDs; caller guarantees uniqueness. Returned verbatim. */
  frameIds: GraphDataView<'uint32'>;
  /** Optional per-row strata. Omission means stratum 0. Every row must match an allocation. */
  strata?: GraphDataView<'uint32'>;
  allocations: readonly GPUSpatialSampleAllocation[];
  /** Optional positive integer inclusion masses. Per-stratum sum must be divisible by the
   * combined draw count (sampleCount + oversample count), at most 2^24, and each mass
   * <= sum/drawCount. Gives exact unequal pool inclusion mass/step. */
  inclusionTickets?: GraphDataView<'uint32'>;
  /** [minX, minY, maxX, maxY], finite positive extent enclosing the complete frame. */
  bounds: readonly [number, number, number, number];
  /** Scalar seed, required only without parameters. Resident words override this hint. */
  seed?: number;
  /** Optional resident [seed, replicate] overrides, mutable between encodings without recompilation. */
  parameters?: GraphDataView<'uint32'>;
  /** Independent survey replicate, default 0; reproducible regardless of dispatch partitioning. */
  replicate?: number;
  replacement?: GPUSpatialSampleReplacement;
  output: {
    frameIds: GraphDataView<'uint32'>;
    /** Optional frame row for each selected site, with 0xffffffff for an unfilled slot. */
    sourceRows?: GraphDataView<'uint32'>;
    /** Nominal base inclusion probabilities. A response loss withholds these for the stratum. */
    inclusionProbabilities: GraphDataView<'float32'>;
    /** Reciprocals of the nominal base probabilities. */
    designWeights: GraphDataView<'float32'>;
    /** Optional combined-draw quantities for each live selected row. */
    poolInclusionProbabilities?: GraphDataView<'float32'>;
    poolDesignWeights?: GraphDataView<'float32'>;
    /** Full ordered reserve list by allocation, including used or unavailable sites. Required
     * when any oversample count is positive. Failed draws fill their segment with 0xffffffff. */
    oversampleFrameIds?: GraphDataView<'uint32'>;
    /** Per stratum [selectedCount, status]. Status codes are 0 full sample, 1 invalid frame or
     * allocation, 2 random-draw exhaustion, and 3 too few available sites. Each stratum's live
     * rows form a prefix of its sampleCount slots. Missing IDs are 0xffffffff, weights are NaN. */
    status: GraphDataView<'uint32'>;
  };
};

const CONSTRUCTION_FIELDS = [
  'id',
  'spatialContext',
  'positions',
  'frameIds',
  'strata',
  'allocations',
  'inclusionTickets',
  'bounds',
  'seed',
  'parameters',
  'replicate',
  'replacement',
  'output'
] as const satisfies readonly (keyof GPUSpatialBalancedSampleProps)[];

/**
 * Finite-point stratified spatially ordered probability sampling. Sixteen randomly rotated
 * quadtree levels produce an ordering; a uniform integer circular shift selects n distinct
 * approximately equally spaced ranks. Each stratum member has exact design inclusion n/N,
 * independently of coordinates, Morton collisions or random ordering. Rejection sampling
 * avoids modulo bias; 128 failed draws explicitly invalidate the stratum rather than bias it.
 *
 * This design uses the library's hierarchical circular-systematic draw. Optional integer
 * inclusion masses give exact unequal probabilities within each stratum. With
 * oversampling, reverse hierarchy orders one combined draw before the response mask is applied.
 * A uniform role phase gives each pool member the same conditional chance to be in the base.
 * Response loss withholds base weights for the stratum. Analyze realized sites with separately
 * justified probabilities when response affects selection.
 * Invalid/out-of-bounds rows invalidate every stratum; they are never silently omitted. Ranks
 * come from a stable GPU sort by (stratum, code) plus a segmented prefix sum of tickets, so ties
 * break by row index; the per-stratum selection pass is serial, which bounds this implementation
 * to 4096 rows and 256 strata (reference tier, not a scaling tier). Inputs stay caller-owned.
 * Compile-time: bounds, allocations, oversample counts, scalar seed/replicate and view topology.
 * Per-frame: view contents, including resident seed/replicate and the response mask.
 */
export class GPUSpatialBalancedSample implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly oversampleCount: number;
  readonly props: Readonly<
    Pick<GPUSpatialBalancedSampleProps, (typeof CONSTRUCTION_FIELDS)[number]>
  >;
  /** Resolved spatial context (planar). */
  readonly spatialContext: GPUSpatialContext;
  /** Replayable random stream and design provenance. */
  readonly provenance: Readonly<{
    generator: 'Philox4x32-10';
    purpose: number;
    /** Constructor hint only; inactive when parameterSource is resident-view. */
    seed: number;
    replicate: number;
    levels: 16;
    design: 'hierarchical-circular-systematic';
    parameterSource: 'constructor' | 'resident-view';
    effectiveSeedSource: 'scalar' | 'resident-parameters';
  }>;
  constructor(inputProps: GPUSpatialBalancedSampleProps) {
    const captured = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    const id = captured.id ?? 'spatial-balanced-sample';
    const replacement = captured.replacement
      ? captureConstructionFields(captured.replacement, ['oversampleCounts', 'mask'])
      : undefined;
    if (replacement) {
      validateRequirement(
        id,
        Array.isArray(replacement.oversampleCounts),
        'replacement.oversampleCounts must be an array with one entry per allocation'
      );
    }
    const props = Object.freeze({
      ...captured,
      ...(replacement
        ? {
            replacement: Object.freeze({
              ...replacement,
              oversampleCounts: Object.freeze([...replacement.oversampleCounts])
            })
          }
        : {}),
      allocations: Object.freeze(
        captured.allocations.map(allocation =>
          captureConstructionFields(allocation, ['stratumId', 'sampleCount'])
        )
      ),
      bounds: Object.freeze([...captured.bounds]) as typeof captured.bounds,
      output: captureConstructionFields(captured.output, [
        'frameIds',
        'sourceRows',
        'inclusionProbabilities',
        'designWeights',
        'poolInclusionProbabilities',
        'poolDesignWeights',
        'oversampleFrameIds',
        'status'
      ])
    });
    this.id = id;
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext);
    const rows = props.positions.length;
    validateCapacity(id, 'positions rows', rows, 1, MAXIMUM_ROW_COUNT);
    validateCapacity(id, 'allocations', props.allocations.length, 1, MAXIMUM_STRATUM_COUNT);
    const ids = new Set<number>();
    let sampleCount = 0;
    for (const allocation of props.allocations) {
      validateRequirement(
        id,
        Number.isInteger(allocation.stratumId) &&
          allocation.stratumId >= 0 &&
          allocation.stratumId < MAXIMUM_STRATUM_ID_EXCLUSIVE &&
          !ids.has(allocation.stratumId),
        `allocation stratumId must be a unique integer in [0, ${MAXIMUM_STRATUM_ID_EXCLUSIVE - 1}]`
      );
      validateCapacity(id, 'allocation sampleCount', allocation.sampleCount, 1, rows);
      ids.add(allocation.stratumId);
      sampleCount += allocation.sampleCount;
    }
    validateRequirement(id, sampleCount <= rows, 'allocations must not sample more than rows');
    let oversampleCount = 0;
    if (props.replacement) {
      const {oversampleCounts, mask} = props.replacement;
      oversampleCount = validateSurveyReplacementCounts(
        id,
        oversampleCounts,
        props.allocations,
        rows,
        MAXIMUM_SURVEY_REPLACEMENT_POOL_COUNT
      );
      if (mask) validatePointProcessView(id, 'replacement.mask', mask, ['uint32'], rows);
    }
    this.oversampleCount = oversampleCount;
    const hasReplacementPass = oversampleCount > 0 || props.replacement?.mask !== undefined;
    this.estimatedCommandNodeCount =
      3 +
      (props.strata
        ? 2 * BALANCED_SAMPLE_SORT_NODE_ALLOWANCE + 1
        : BALANCED_SAMPLE_SORT_NODE_ALLOWANCE) +
      (props.strata || props.inclusionTickets ? BALANCED_SAMPLE_SCAN_NODE_ALLOWANCE + 2 : 0) +
      props.allocations.length * (hasReplacementPass ? 2 : 1) +
      (props.replacement?.oversampleCounts.filter(count => count > 0).length ?? 0) +
      (oversampleCount > 0 ? 1 : 0) +
      (props.output.poolInclusionProbabilities || props.output.poolDesignWeights ? 1 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    if (!props.strata) {
      validateRequirement(
        id,
        props.allocations.length === 1 && props.allocations[0].stratumId === 0,
        'without strata, allocations must be the single stratum 0'
      );
    }
    validateRequirement(
      id,
      props.bounds.every(value => Number.isFinite(Math.fround(value))),
      'bounds must be finite in float32'
    );
    validateRequirement(
      id,
      Math.fround(props.bounds[2]) > Math.fround(props.bounds[0]) &&
        Math.fround(props.bounds[3]) > Math.fround(props.bounds[1]),
      'bounds must have a positive extent on both axes'
    );
    validateSamplingSeed(id, props.seed, props.parameters !== undefined);
    validateCapacity(id, 'replicate', props.replicate ?? 0, 0, 0xffffffff);
    if (props.parameters) {
      validatePointProcessView(id, 'parameters', props.parameters, ['uint32'], 2);
    }
    validatePointProcessView(id, 'positions', props.positions, ['float32x2'], rows);
    validatePointProcessView(id, 'frameIds', props.frameIds, ['uint32'], rows);
    if (props.strata) {
      validatePointProcessView(id, 'strata', props.strata, ['uint32'], rows);
    }
    if (props.inclusionTickets) {
      validatePointProcessView(id, 'inclusionTickets', props.inclusionTickets, ['uint32'], rows);
    }
    validatePointProcessView(id, 'output.frameIds', props.output.frameIds, ['uint32'], sampleCount);
    if (props.output.sourceRows) {
      validatePointProcessView(
        id,
        'output.sourceRows',
        props.output.sourceRows,
        ['uint32'],
        sampleCount
      );
    }
    validateRequirement(
      id,
      (props.output.oversampleFrameIds !== undefined) === oversampleCount > 0,
      'output.oversampleFrameIds must be supplied exactly when the total oversample count is positive'
    );
    if (props.output.oversampleFrameIds) {
      validatePointProcessView(
        id,
        'output.oversampleFrameIds',
        props.output.oversampleFrameIds,
        ['uint32'],
        oversampleCount
      );
    }
    validatePointProcessView(
      id,
      'output.inclusionProbabilities',
      props.output.inclusionProbabilities,
      ['float32'],
      sampleCount
    );
    for (const [name, view] of [
      ['poolInclusionProbabilities', props.output.poolInclusionProbabilities],
      ['poolDesignWeights', props.output.poolDesignWeights]
    ] as const) {
      if (view) validatePointProcessView(id, `output.${name}`, view, ['float32'], sampleCount);
    }
    validatePointProcessView(
      id,
      'output.designWeights',
      props.output.designWeights,
      ['float32'],
      sampleCount
    );
    validatePointProcessView(
      id,
      'output.status',
      props.output.status,
      ['uint32'],
      props.allocations.length * 2
    );
    validateGraphOutputsDisjointFromInputs(id, props.output, {
      positions: props.positions,
      frameIds: props.frameIds,
      strata: props.strata,
      inclusionTickets: props.inclusionTickets,
      parameters: props.parameters,
      'replacement.mask': props.replacement?.mask
    });
    // Status is written before publication, so graph hazards cannot reject cross-pass aliases.
    const outputs = Object.values(props.output).filter(view => view !== undefined);
    validateSpatialOutputViews(id, props.output, [
      [
        props.output.frameIds,
        props.output.inclusionProbabilities,
        props.output.designWeights,
        props.output.sourceRows
      ],
      [props.output.poolInclusionProbabilities, props.output.poolDesignWeights]
    ]);
    for (const [index, output] of outputs.entries()) {
      validateRequirement(
        id,
        !outputs.slice(0, index).some(previous => doGraphDataViewsOverlap(previous, output)),
        'output views must not overlap'
      );
    }
    this.provenance = Object.freeze({
      generator: 'Philox4x32-10',
      purpose: PHILOX_PURPOSES.spatialBalancedSampling.id,
      seed: props.seed ?? 0,
      replicate: props.replicate ?? 0,
      levels: 16,
      design: 'hierarchical-circular-systematic',
      parameterSource: props.parameters ? 'resident-view' : 'constructor',
      effectiveSeedSource: props.parameters ? 'resident-parameters' : 'scalar'
    });
  }
  /** Record the uploaded resident words from this encoding, or the active scalar defaults. */
  getReplayParameters(words?: Uint32Array): Uint32Array {
    return getSamplingReplayParameters(
      this.id,
      this.props.seed,
      this.props.replicate,
      this.props.parameters !== undefined,
      words
    );
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const rows = props.positions.length;
    const directSelection = !props.strata && !props.inclusionTickets;
    const hasReplacementPass = this.oversampleCount > 0 || props.replacement?.mask !== undefined;
    const publishesPool = Boolean(
      props.output.poolInclusionProbabilities || props.output.poolDesignWeights
    );
    const poolProbabilityOffset =
      hasReplacementPass && publishesPool ? props.output.frameIds.length : 0;
    const poolCount = props.output.frameIds.length + this.oversampleCount;
    validateGraphViewsBelongToGraph(id, graph, [
      props.positions,
      props.frameIds,
      props.strata,
      props.inclusionTickets,
      props.parameters,
      props.replacement?.mask,
      ...Object.values(props.output)
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      positions: props.positions,
      frameIds: props.frameIds,
      strata: props.strata,
      inclusionTickets: props.inclusionTickets,
      parameters: props.parameters,
      'replacement.mask': props.replacement?.mask,
      ...Object.fromEntries(
        Object.entries(props.output).map(([name, view]) => [`output.${name}`, view])
      )
    });
    // Every key, gather, segmented-scan plane and selected-row plane has at most rows words.
    // GPUScan's recursive carry arrays are no larger than that plane.
    for (const [name, byteLength] of [
      ['row and selection scratch', rows * 4],
      [
        'replacement probability scratch',
        hasReplacementPass
          ? Math.max(
              props.output.frameIds.length + poolProbabilityOffset,
              poolCount + props.allocations.length
            ) * 4
          : 0
      ],
      [
        'sort histogram',
        rows > BALANCED_SAMPLE_SORT_WORKGROUP_SIZE
          ? Math.ceil(rows / BALANCED_SAMPLE_SORT_WORKGROUP_SIZE) *
            BALANCED_SAMPLE_SORT_BUCKET_COUNT *
            4
          : 0
      ]
    ] as const)
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce positions rows'
      );
    const codes = createTransientView(graph, `${id}-codes`, 'uint32', rows);
    const ranks = directSelection
      ? undefined
      : createTransientView(graph, `${id}-ranks`, 'uint32', rows);
    const selectedRows = createTransientView(
      graph,
      `${id}-selected-rows`,
      'uint32',
      props.output.frameIds.length
    );
    const selectedProbabilities = createTransientView(
      graph,
      `${id}-selected-probabilities`,
      'float32',
      props.output.frameIds.length + poolProbabilityOffset
    );
    const poolRows = hasReplacementPass
      ? createTransientView(graph, `${id}-pool-rows`, 'uint32', poolCount)
      : selectedRows;
    const poolProbabilities = hasReplacementPass
      ? createTransientView(
          graph,
          `${id}-pool-probabilities`,
          'float32',
          poolCount + props.allocations.length
        )
      : selectedProbabilities;
    const oversampleRows =
      this.oversampleCount > 0
        ? createTransientView(graph, `${id}-oversample-rows`, 'uint32', this.oversampleCount)
        : undefined;
    const ticketBindings = props.inclusionTickets
      ? [
          {
            name: 'tickets',
            view: props.inclusionTickets,
            type: 'u32' as const,
            access: 'read' as const
          }
        ]
      : [];
    const ticketDeclaration = `fn ticket(row: u32) -> u32 { return ${props.inclusionTickets ? 'tickets[ticketsOffset + row]' : '1u'}; }`;
    const validity = createTransientView(graph, `${id}-validity`, 'uint32', rows);
    const stratumBindings = props.strata
      ? [{name: 'strata', view: props.strata, type: 'u32' as const, access: 'read' as const}]
      : [];
    const stratumDeclaration = `fn stratum(row: u32) -> u32 { return ${props.strata ? 'strata[strataOffset + row]' : '0u'}; }`;
    const parameterBindings = props.parameters
      ? [
          {
            name: 'parameters',
            view: props.parameters,
            type: 'u32' as const,
            access: 'read' as const
          }
        ]
      : [];
    const replicateExpression = props.parameters
      ? 'parameters[parametersOffset + 1u]'
      : `${props.replicate ?? 0}u`;
    const randomDeclaration = `${PHILOX_WGSL}
fn random(counter: vec4<u32>) -> u32 { return philox4x32(counter, vec2<u32>(${props.parameters ? 'parameters[parametersOffset]' : `${props.seed}u`}, ${this.provenance.purpose}u)).x; }`;
    const minimum = props.bounds
      .slice(0, 2)
      .map(value => `${Math.fround(value)}f`)
      .join(', ');
    const maximum = props.bounds
      .slice(2)
      .map(value => `${Math.fround(value)}f`)
      .join(', ');
    // Scale large axes by an exact normal power of two before subtracting or dividing.
    // Besides overflowing extents, this avoids a flushed subnormal reciprocal in GPU division.
    const normalizationScale = [0, 1]
      .map(axis => {
        const magnitude = Math.max(Math.abs(props.bounds[axis]), Math.abs(props.bounds[axis + 2]));
        const exponent = magnitude >= 2 ** 64 ? Math.min(126, Math.floor(Math.log2(magnitude))) : 0;
        return `${2 ** -exponent}f`;
      })
      .join(', ');
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode(graph, {
        id: `${id}-hierarchy`,
        operation: 'GPUSpatialBalancedSample',
        variant: 'randomized-quadtree',
        invocationCount: rows,
        bindings: [
          {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
          ...parameterBindings,
          ...stratumBindings,
          {name: 'codes', view: codes, type: 'u32', access: 'read_write'},
          {name: 'validity', view: validity, type: 'u32', access: 'read_write'}
        ],
        declarations: `${IS_FINITE_FLOAT_WGSL}\n${stratumDeclaration}\n${randomDeclaration}`,
        body: `let point = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let minimum = vec2<f32>(${minimum});
  let maximum = vec2<f32>(${maximum});
  let valid = isFiniteFloat(point.x) && isFiniteFloat(point.y) && all(point >= minimum) && all(point <= maximum) && (${props.allocations.map(allocation => `stratum(index) == ${allocation.stratumId}u`).join(' || ')});
  validity[validityOffset + index] = select(0u, 1u, valid);
  var code = 0u;
  if (valid) {
    let normalizationScale = vec2<f32>(${normalizationScale});
    let coordinate = vec2<u32>(clamp((point * normalizationScale - minimum * normalizationScale) / (maximum * normalizationScale - minimum * normalizationScale), vec2<f32>(0.0), vec2<f32>(1.0)) * 65535.0);
    var prefix = 0u;
    for (var level = 0u; level < 16u; level++) {
      let shift = 15u - level;
      let child = ((coordinate.x >> shift) & 1u) | (((coordinate.y >> shift) & 1u) << 1u);
      let rotation = random(vec4<u32>(prefix, (stratum(index) << 4u) | level, ${replicateExpression}, 0u)) & 3u;
      code = (code << 2u) | ((child + rotation) & 3u);
      prefix = (prefix << 2u) | child;
    }
  }
  codes[codesOffset + index] = code;`
      })
    ];
    const rowIndices = createTransientView(graph, `${id}-identity-rows`, 'uint32', rows);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-row-indices`,
        operation: 'GPUSpatialBalancedSample',
        variant: 'row-indices',
        invocationCount: rows,
        bindings: [{name: 'rowIndices', view: rowIndices, type: 'u32', access: 'read_write'}],
        body: 'rowIndices[rowIndicesOffset + index] = index;'
      })
    );
    // Stable sort by (stratum, code) with identity order as the tie break: ties break by row index.
    const sorted = createStableLexicographicIndexSortNodes(graph, {
      id: `${id}-order`,
      operation: 'GPUSpatialBalancedSample',
      indices: rowIndices,
      indicesAreIdentity: true,
      keys: [...(props.strata ? [{view: props.strata}] : []), {view: codes}]
    });
    nodes.push(...sorted.nodes);
    if (ranks) {
      const sortedTickets = createTransientView(graph, `${id}-ticket-values`, 'uint32', rows);
      const segmentFlags = createTransientView(graph, `${id}-segment-flags`, 'uint32', rows);
      const sortedRanks = createTransientView(graph, `${id}-sorted-ranks`, 'uint32', rows);
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-sorted-tickets`,
          operation: 'GPUSpatialBalancedSample',
          variant: 'sorted-tickets',
          invocationCount: rows,
          bindings: [
            {name: 'sortedIndices', view: sorted.sortedIndices, type: 'u32', access: 'read'},
            ...stratumBindings,
            ...ticketBindings,
            {name: 'sortedTickets', view: sortedTickets, type: 'u32', access: 'read_write'},
            {name: 'segmentFlags', view: segmentFlags, type: 'u32', access: 'read_write'}
          ],
          declarations: `${stratumDeclaration}\n${ticketDeclaration}`,
          body: `let row = sortedIndices[sortedIndicesOffset + index];
  sortedTickets[sortedTicketsOffset + index] = ticket(row);
  var flag = 1u;
  if (index > 0u) { flag = select(0u, 1u, stratum(row) != stratum(sortedIndices[sortedIndicesOffset + index - 1u])); }
  segmentFlags[segmentFlagsOffset + index] = flag;`
        }),
        // Ranks are exclusive ticket prefix sums within a stratum. Sums wrap modulo 2^32, which is
        // exact for a valid stratum (total at most 2^24); invalid strata never read their ranks.
        ...new GPUScan({
          id: `${id}-rank-scan`,
          input: sortedTickets,
          output: sortedRanks,
          segmentFlags
        }).getCommandNodes(graph),
        createWGSLKernelNode(graph, {
          id: `${id}-rank`,
          operation: 'GPUSpatialBalancedSample',
          variant: 'spatial-ranks',
          invocationCount: rows,
          bindings: [
            {name: 'sortedIndices', view: sorted.sortedIndices, type: 'u32', access: 'read'},
            {name: 'sortedRanks', view: sortedRanks, type: 'u32', access: 'read'},
            {name: 'ranks', view: ranks, type: 'u32', access: 'read_write'}
          ],
          body: 'ranks[ranksOffset + sortedIndices[sortedIndicesOffset + index]] = sortedRanks[sortedRanksOffset + index];'
        })
      );
    }
    let firstOutput = 0;
    let firstSelected = 0;
    let firstOversample = 0;
    for (const [allocationIndex, baseAllocation] of props.allocations.entries()) {
      const oversampleCount = props.replacement?.oversampleCounts[allocationIndex] ?? 0;
      const allocation = {
        stratumId: baseAllocation.stratumId,
        sampleCount: baseAllocation.sampleCount + oversampleCount
      };
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-select-${allocationIndex}`,
          operation: 'GPUSpatialBalancedSample',
          variant: 'circular-systematic',
          invocationCount: 1,
          bindings: [
            {
              name: ranks ? 'ranks' : 'sortedIndices',
              view: ranks ?? sorted.sortedIndices,
              type: 'u32',
              access: 'read'
            },
            {name: 'validity', view: validity, type: 'u32', access: 'read'},
            ...stratumBindings,
            ...ticketBindings,
            ...parameterBindings,
            {name: 'selected', view: poolRows, type: 'u32', access: 'read_write'},
            {name: 'probabilities', view: poolProbabilities, type: 'f32', access: 'read_write'},
            {name: 'status', view: props.output.status, type: 'u32', access: 'read_write'}
          ],
          declarations: `${stratumDeclaration}\n${ticketDeclaration}\n${randomDeclaration}`,
          body: `var frameCount = 0u;
  var ticketTotal = 0u;
  var maximumTicket = 0u;
  var valid = true;
  for (var row = 0u; row < ${rows}u; row++) {
    valid = valid && validity[validityOffset + row] == 1u;
    if (stratum(row) == ${allocation.stratumId}u) {
      frameCount++;
      let value = ticket(row);
      valid = valid && value > 0u && value <= 16777216u - min(ticketTotal, 16777216u);
      ticketTotal = min(16777217u, ticketTotal + min(value, 16777217u));
      maximumTicket = max(maximumTicket, value);
    }
  }
  valid = valid && frameCount >= ${allocation.sampleCount}u;
  ${
    props.inclusionTickets
      ? `let step = ticketTotal / ${allocation.sampleCount}u;
  valid = valid && ticketTotal % ${allocation.sampleCount}u == 0u && maximumTicket <= step && step > 0u;
  let drawLimit = step;`
      : 'let drawLimit = frameCount;'
  }
  var shift = 0u;
  var found = false;
  if (valid) {
    let threshold = (0u - drawLimit) % drawLimit;
    for (var attempt = 0u; attempt < 128u; attempt++) {
      let draw = random(vec4<u32>(${allocation.stratumId}u, 0x80000000u | attempt, ${replicateExpression}, 0u));
      if (draw >= threshold) { shift = draw % drawLimit; found = true; break; }
    }
  }
  for (var sample = 0u; sample < ${allocation.sampleCount}u; sample++) {
    let slot = ${firstOutput}u + sample;
    selected[selectedOffset + slot] = 0xffffffffu;
    probabilities[probabilitiesOffset + slot] = bitcast<f32>(0x7fc00000u | (index & 0u));
    if (!valid || !found) { continue; }
    let targetRank = ${props.inclusionTickets ? 'shift + sample * step' : `(shift + sample * frameCount / ${allocation.sampleCount}u) % frameCount`};
    ${
      directSelection
        ? `selected[selectedOffset + slot] = sortedIndices[sortedIndicesOffset + targetRank];
    probabilities[probabilitiesOffset + slot] = ${allocation.sampleCount}.0 / f32(frameCount);`
        : `for (var row = 0u; row < ${rows}u; row++) {
      let first = ranks[ranksOffset + row];
      if (stratum(row) == ${allocation.stratumId}u && first <= targetRank && targetRank < first + ticket(row)) {
        selected[selectedOffset + slot] = row;
        probabilities[probabilitiesOffset + slot] = ${props.inclusionTickets ? 'f32(ticket(row)) / f32(step)' : `${allocation.sampleCount}.0 / f32(frameCount)`};
      }
    }`
    }
  }
  status[statusOffset + ${2 * allocationIndex}u] = select(0u, ${allocation.sampleCount}u, valid && found);
  status[statusOffset + ${2 * allocationIndex + 1}u] = select(1u, select(2u, 0u, found), valid);`
        })
      );
      if (oversampleCount > 0) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-role-phase-${allocationIndex}`,
            operation: 'GPUSpatialBalancedSample',
            variant: 'uniform-pool-role-phase',
            // 128 rejection draws from a separate counter range.
            // contract-allow: single-invocation
            invocationCount: 1,
            bindings: [
              ...parameterBindings,
              {
                name: 'poolProbabilities',
                view: poolProbabilities,
                type: 'f32',
                access: 'read_write'
              },
              {name: 'status', view: props.output.status, type: 'u32', access: 'read_write'}
            ],
            declarations: randomDeclaration,
            body: `if (status[statusOffset + ${2 * allocationIndex + 1}u] != 0u) { return; }
  let roleCount = ${allocation.sampleCount}u;
  let threshold = (0u - roleCount) % roleCount;
  for (var attempt = 0u; attempt < 128u; attempt++) {
    let draw = random(vec4u(${allocation.stratumId}u, ${SURVEY_ROLE_PHASE_COUNTER_BASE}u | attempt, ${replicateExpression}, 0u));
    if (draw >= threshold) {
      poolProbabilities[poolProbabilitiesOffset + ${poolCount + allocationIndex}u] = f32(draw % roleCount);
      return;
    }
  }
  status[statusOffset + ${2 * allocationIndex}u] = 0u;
  status[statusOffset + ${2 * allocationIndex + 1}u] = 2u;`
          })
        );
      }
      if (hasReplacementPass) {
        nodes.push(
          createSurveyReplacementNode(graph, {
            id: `${id}-replacement-${allocationIndex}`,
            firstPool: firstOutput,
            firstSelected,
            firstOversample,
            sampleCount: baseAllocation.sampleCount,
            oversampleCount,
            statusIndex: 2 * allocationIndex,
            poolRows,
            poolProbabilities,
            rolePhaseIndex: poolCount + allocationIndex,
            poolProbabilityOffset,
            codes: oversampleCount > 0 && !props.inclusionTickets ? codes : undefined,
            mask: props.replacement?.mask,
            selectedRows,
            selectedProbabilities,
            oversampleRows: oversampleCount > 0 ? oversampleRows : undefined,
            status: props.output.status
          })
        );
      }
      firstOutput += allocation.sampleCount;
      firstSelected += baseAllocation.sampleCount;
      firstOversample += oversampleCount;
    }
    if (oversampleRows && props.output.oversampleFrameIds) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-oversample`,
          operation: 'GPUSpatialBalancedSample',
          variant: 'oversample-frame-ids',
          invocationCount: this.oversampleCount,
          bindings: [
            {name: 'oversampleRows', view: oversampleRows, type: 'u32', access: 'read'},
            {name: 'frameIds', view: props.frameIds, type: 'u32', access: 'read'},
            {name: 'ids', view: props.output.oversampleFrameIds, type: 'u32', access: 'read_write'}
          ],
          body: `let row = oversampleRows[oversampleRowsOffset + index];
  var frameId = 0xffffffffu;
  if (row != 0xffffffffu) { frameId = frameIds[frameIdsOffset + row]; }
  ids[idsOffset + index] = frameId;`
        })
      );
    }
    const sourceRows = props.output.sourceRows;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: 'GPUSpatialBalancedSample',
        variant: 'design-records',
        invocationCount: props.output.frameIds.length,
        bindings: [
          {name: 'selected', view: selectedRows, type: 'u32', access: 'read'},
          {name: 'probabilities', view: selectedProbabilities, type: 'f32', access: 'read'},
          {name: 'frameIds', view: props.frameIds, type: 'u32', access: 'read'},
          ...(sourceRows
            ? [
                {
                  name: 'sourceRows',
                  view: sourceRows,
                  type: 'u32' as const,
                  access: 'read_write' as const
                }
              ]
            : []),
          {name: 'ids', view: props.output.frameIds, type: 'u32', access: 'read_write'},
          {
            name: 'inclusion',
            view: props.output.inclusionProbabilities,
            type: 'f32',
            access: 'read_write'
          },
          {name: 'weights', view: props.output.designWeights, type: 'f32', access: 'read_write'}
        ],
        body: `let row = selected[selectedOffset + index];${sourceRows ? '\n  sourceRows[sourceRowsOffset + index] = row;' : ''}
  let missing = bitcast<f32>(0x7fc00000u | (index & 0u));
  if (row == 0xffffffffu) {
    ids[idsOffset + index] = 0xffffffffu;
    inclusion[inclusionOffset + index] = missing;
    weights[weightsOffset + index] = missing;
    return;
  }
  let probability = probabilities[probabilitiesOffset + index];
  ids[idsOffset + index] = frameIds[frameIdsOffset + row];
  inclusion[inclusionOffset + index] = probability;
  weights[weightsOffset + index] = missing;
  if ((bitcast<u32>(probability) & 0x7f800000u) != 0x7f800000u) {
    weights[weightsOffset + index] = 1.0 / probability;
  }`
      })
    );
    if (publishesPool) {
      const {poolInclusionProbabilities, poolDesignWeights} = props.output;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-pool`,
          operation: 'GPUSpatialBalancedSample',
          variant: 'selected-pool-quantities',
          invocationCount: props.output.frameIds.length,
          bindings: [
            {name: 'selected', view: selectedRows, type: 'u32', access: 'read'},
            {name: 'probabilities', view: selectedProbabilities, type: 'f32', access: 'read'},
            ...(poolInclusionProbabilities
              ? [
                  {
                    name: 'poolInclusion',
                    view: poolInclusionProbabilities,
                    type: 'f32' as const,
                    access: 'read_write' as const
                  }
                ]
              : []),
            ...(poolDesignWeights
              ? [
                  {
                    name: 'poolWeights',
                    view: poolDesignWeights,
                    type: 'f32' as const,
                    access: 'read_write' as const
                  }
                ]
              : [])
          ],
          body: `var probability = bitcast<f32>(0x7fc00000u | (index & 0u));
  ${poolDesignWeights ? 'var weight = probability;' : ''}
  if (selected[selectedOffset + index] != 0xffffffffu) {
    probability = probabilities[probabilitiesOffset + ${poolProbabilityOffset}u + index];
    ${poolDesignWeights ? 'weight = 1.0 / probability;' : ''}
  }
  ${poolInclusionProbabilities ? 'poolInclusion[poolInclusionOffset + index] = probability;' : ''}
  ${poolDesignWeights ? 'poolWeights[poolWeightsOffset + index] = weight;' : ''}`
        })
      );
    }
    return nodes;
  }
}

/** Caller-owned output map for {@link GPUSpatialBalancedSample}. */
export type GPUSpatialBalancedSampleOutput = GPUSpatialBalancedSampleProps['output'];
