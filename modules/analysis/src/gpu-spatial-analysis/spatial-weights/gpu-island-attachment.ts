// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_ISLAND_ATTACHMENT_ROUTES,
  GPU_ISLAND_ATTACHMENT_AUTO_SCAN_MAXIMUM_ROWS,
  GPU_ISLAND_ATTACHMENT_SCAN_MAXIMUM_ROWS
} from './island-attachment-routes';
export {
  GPU_ISLAND_ATTACHMENT_ROUTES,
  GPU_ISLAND_ATTACHMENT_AUTO_SCAN_MAXIMUM_ROWS,
  GPU_ISLAND_ATTACHMENT_SCAN_MAXIMUM_ROWS
} from './island-attachment-routes';

import type {
  GPUAnalysisRoute,
  GPUAnalysisExecutionPlanner
} from '../ontology/spatial-analysis-ontology';
import {
  evaluateStatisticsRoute,
  getStatisticsRequirementCheck,
  getStatisticsViewBindingByteLength,
  getStatisticsExecutionPlan,
  validateStatisticsExecutionPlan,
  type GPUStatisticsPlanDeviceLimits
} from '../geographic-distribution/statistics-execution-plan';
import {
  createTransientView,
  getViewBindingRange,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {analysisViewsOverlap} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateMaximumCount,
  validateGPUStorageBindingByteLength,
  validateCommandNodeBudget,
  getGPUGridIndexMaximumCellCount,
  validateRequirement,
  validateSinglePackedView,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUUncertaintyStatusPort} from '../../analysis-core/contracts/status';
import {
  GPUNeighborSearch,
  GPU_NEIGHBOR_SEARCH_GREAT_CIRCLE_SUPPORT
} from '../neighbor-search/gpu-neighbor-search';
import {createNeighborSearchDerivedParameterNodes} from '../neighbor-search/neighbor-search-derived-parameters';
import {
  getGPUSphereRadius,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  ISLAND_ATTACHMENT_NEAREST_DECLARATIONS,
  PLANAR_ISLAND_ATTACHMENT_DISTANCE_WGSL,
  createIslandAttachmentFallbackNodes,
  getIslandAttachmentFallbackBatchCount
} from './island-attachment-fallback';
import {
  createGeographicIslandAttachmentNodes,
  GEOGRAPHIC_ISLAND_ATTACHMENT_GRID_TILE_SIZE,
  GEOGRAPHIC_ISLAND_ATTACHMENT_QUERY_BATCH_SIZE,
  GEOGRAPHIC_ISLAND_ATTACHMENT_REPRESENTATIVE_BATCH_SIZE
} from './island-attachment-geographic';
import {getSlotGroupingNodes} from './slot-grouping';
import {createCSRStages} from './spatial-weights-algebra-wgsl';
import {
  type GPUSpatialWeights,
  type GPUSpatialWeightsOutput,
  describeGPUSpatialWeights,
  validateGPUSpatialWeights,
  validateGPUSpatialWeightsOutput,
  validateGPUSpatialWeightsStoppingStatus,
  getGPUSpatialWeightsViews,
  getGPUSpatialWeightsStatusViews
} from './spatial-weights';

import {validateSpatialStatisticsBindings} from './spatial-statistics-bindings';
import {validateWeightsLogicalAliases} from './spatial-weights-aliases';
import {
  createWeightsCompleteNodes,
  createWeightsInputIncompleteNodes,
  createWeightsLossNodes,
  getWeightsInputIncompleteDestination,
  getWeightsLossSources,
  validateWeightsLossSources,
  type GPUWeightsInputStatus
} from './spatial-weights-loss';
import {getCoreDefaultBuffer} from '../../analysis-core/contracts/network-topology';
import {
  snapshotWeightsDescription,
  snapshotWeightsFields,
  snapshotWeightsPort
} from './weights-construction-snapshot';

/**
 * Largest row count for which {@link GPUIslandAttachmentProps.nearestSearch} `'auto'` scans every
 * representative per island. Above it the candidates come from a `GPUNeighborSearch` grid. The value
 * follows the cut-over of local kriging (`GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT`) and
 * of the segment-BVH contributors.
 */

/** Forced nearestSearch scan supports at most 65,535 rows over the whole domain. */

/** How {@link GPUIslandAttachment} finds the nearest representative of each island. */
export type GPUIslandAttachmentNearestSearch = 'auto' | 'scan' | 'grid';

/**
 * Nearest candidates (the island itself included) the grid returns per island. The attachment is
 * decided among them with the scan's own comparison; an island whose list cannot prove the answer
 * (see {@link GPUIslandAttachment}) uses a bounded cooperative reduction over representatives.
 */
const ISLAND_ATTACHMENT_CANDIDATE_COUNT = 16;

/** uint32 CSR offsets and the missing-row sentinel reserve the final row-count word. */
const ISLAND_ATTACHMENT_MAXIMUM_ROW_COUNT = 0xfffffffe;
/** CSR counts and candidate slot addressing must fit uint32 without wrapping their scans. */
const ISLAND_ATTACHMENT_MAXIMUM_SLOT_COUNT = 0xffffffff;
/**
 * Conservative allowance for published grid builds, compaction, scans and radix sort: at most
 * 32 radix bits and logarithmic scan levels in the uint32 row space. Node specs check the bound.
 */
const ISLAND_ATTACHMENT_PRIMITIVE_NODE_ALLOWANCE = 4096;

/**
 * Relative margin by which the farthest listed candidate must exceed the chosen one before the
 * list proves the answer. It covers the float32 rounding differences between the grid's
 * `dx^2 + dy^2` ranking and the scan's scaled comparison.
 */
const ISLAND_ATTACHMENT_PROOF_MARGIN = 1.00001;

/** Normal float32 radii survive devices that flush subnormal operands. */
const ISLAND_ATTACHMENT_MINIMUM_RADIUS = 2 ** -126;
const ISLAND_ATTACHMENT_RADIUS_REQUIREMENT =
  'output.addedDistances requires spatialContext.sphereRadius to round to a positive normal float32 whose product with pi fits float32';
const ISLAND_ATTACHMENT_DISTANCE_OUTPUT_REQUIREMENT =
  'output.distances is unsupported; use output.addedDistances for added-link provenance';

function canPublishIslandArcLengths(spatialContext: GPUSpatialContext): boolean {
  const radius = Math.fround(getGPUSphereRadius(spatialContext));
  return (
    radius >= ISLAND_ATTACHMENT_MINIMUM_RADIUS &&
    Number.isFinite(Math.fround(radius * Math.fround(Math.PI)))
  );
}

export type GPUIslandAttachmentProps = {
  id?: string;
  weights: GPUSpatialWeights;
  /** One caller-chosen point representative per polygon/CSR row, in spatialContext coordinates. */
  positions: GraphDataView<'float32x2'>;
  /**
   * Compile-time. Omit for native planar distance. Longitude/latitude requires metric
   * 'great-circle' and positions in degrees within [-180, 180] × [-90, 90].
   */
  spatialContext?: GPUSpatialContext;
  /** Add reciprocal edges by default. False adds only island -> nearest. */
  reciprocal?: boolean;
  /**
   * How the nearest representative of each island is found. Compile-time, default `'auto'`. Every
   * choice selects the same attachment (the nearest usable representative by the scan's comparison,
   * ties to the lowest row), so results do not depend on it, only speed. `'scan'` tests every
   * representative per island; `'grid'` tests candidates from a coordinate-specific grid;
   * `'auto'` scans up to {@link GPU_ISLAND_ATTACHMENT_AUTO_SCAN_MAXIMUM_ROWS} rows and uses
   * the grid above. The explicit scan retains its reference limit of 65,535 rows.
   */
  nearestSearch?: GPUIslandAttachmentNearestSearch;
  output: Omit<GPUSpatialWeightsOutput, 'distances'> & {
    /**
     * `uncertainCount` is the number of grid queries resolved by the bounded cooperative fallback.
     * Both scan routes write zero. `inputIncomplete` is one when a supplied input certificate is zero.
     */
    status: GPUSpatialWeightsOutput['status'] & GPUUncertaintyStatusPort & GPUWeightsInputStatus;
    /** Per row: selected nearest row, or 0xffffffff when no attachment was needed/possible. */
    attachment: GraphDataView<'uint32'>;
    /** Per written edge: 1 added by this operation, 0 copied. */
    added: GraphDataView<'uint32'>;
    /**
     * Optional float32 evidence aligned with the written CSR slots. The enclosing CSR row
     * is the source ID and `neighbors[slot]` is the destination ID. Added edges carry native
     * Euclidean lengths or spherical arc lengths (central angle times the spatial context
     * radius, in its units, default meters). Copied edges and unrepresentable planar lengths
     * carry NaN. Planar lengths can lose components whose half-displacement is subnormal,
     * including rounding a nonzero distance to zero. Unused capacity is unspecified.
     * This provenance column is separate from the generic `outputWeights` port.
     */
    addedDistances?: GraphDataView<'float32'>;
  };
};

/**
 * Attach original empty CSR rows to their nearest usable representative (ties: lowest row),
 * retaining original weights and adding binary edges. Existing CSR must satisfy sorted-unique,
 * finite non-negative off-diagonal input invariants; zero-weight-only rows are not treated as empty.
 * Selection is simultaneous against the ORIGINAL graph, so two islands can attach to each other.
 * Output is sorted, unique and deterministic under truncation. Never silently row-standardizes.
 * Unusable representatives cannot acquire an attachment or serve as a candidate. Their existing
 * edges are preserved. Use a NaN coordinate to exclude a polygon without a usable representative.
 *
 * Geographic distances rank the float32 central angle of the shorter great-circle arc on a
 * sphere, using the same distance kernel as GPU geodesic pairs. A constant positive radius does
 * not enter the rank, so units and radius do not affect selection. Equal computed angles go to
 * the lowest row. Nearly equal distances can be ordered differently in float64. Separations
 * below roughly 1e-19 radians can round to zero if the shared angle kernel's squared
 * components underflow or flush to zero. Geographic grid queries examine up to nine periodic
 * cells and at most 32 representatives per cell. Crowded cells and unproven results use the
 * cooperative scan. Geographic scan uses it for every usable island. Each dispatch handles
 * at most 128 queries and 8,192 representatives, with at most 32 candidate comparisons
 * per lane. The planner reserves three nodes per query × representative batch, plus
 * one node per 2,048-row grid seed tile and the shared primitive allowance.
 *
 * On planar inputs, `nearestSearch: 'scan'` (at most 65,535 rows) scans every representative. With
 * `'grid'` (and `'auto'` above {@link GPU_ISLAND_ATTACHMENT_AUTO_SCAN_MAXIMUM_ROWS} rows) a
 * `GPUNeighborSearch` k-nearest cross join over a grid lists the 16 nearest representatives of each
 * island by float32 `dx^2 + dy^2`, ties to the lowest row; the island's own row is skipped, and the
 * kernel then chooses among them with the scan's comparison, so ties still go to the lowest row.
 * The list proves the choice when it holds every finite representative, or when its farthest entry
 * is farther than the chosen one by more than a relative 1e-5 (the two rankings can differ only by
 * float32 rounding). Otherwise, for example when 16 or more representatives are tied or
 * coincident at the nearest distance, or when coordinates are so large that the bounds or squared
 * distances overflow, a dedicated pass compacts the unresolved islands and gives each one a
 * 256-lane workgroup. Representatives are processed in batches of at most 65,536; each lane
 * tests at most 256 per dispatch and a tree reduction retains the best across batches. Query
 * dispatches are bounded by the device's 3D dispatch layout and uint32 invocation space. GPU
 * cursors supply batch bases, so shaders and pipelines do not grow with the number of batches.
 * The indexed route requires rows * 16 <= 4294967295 and the whole-job schedule
 * 4096 + 3 * ceil(rows / 65536) * ceil(rows / 16777215) <= 32768. This schedule permits
 * at most 100663290 rows (31744 commands); 100663291 rows require 36352 commands and fail
 * before device limits. Uint32 CSR indexing, the reciprocal edge upper bound and device
 * bindings/allocations also apply. `output.status.uncertainCount`, when given, counts islands sent
 * to this pass (0 with `'scan'`). Degenerate inputs can require exhaustive work across batches.
 * `spatialContext`, `nearestSearch` and `reciprocal` are compile-time props; view contents are
 * per-frame. There are no per-frame scalar props.
 * The output rows then merge the original row, its attachment and the islands attached to it
 * (grouped by a stable sort), so rows that are not islands cost their own degree rather than a
 * scan of all rows.
 * Providing `output.addedDistances` adds one float32 winner value per input row and one CSR emit
 * pass. Reciprocal links use the attaching island's winning value in both directions. With
 * reciprocal insertion and mutual attachments, both directions use the lower row's value.
 * Input overflow and candidateOverflow become output candidateOverflow, as does an input
 * requiredCount above the terminal CSR offset. When a certificate is supplied,
 * outputWeights.status.complete qualifies the full CSR against input and output loss.
 * Inputs carrying unresolvedCount, iterationLimitReached or converged are unsupported.
 */
export class GPUIslandAttachment implements GPUCommandNodeProducer {
  /** Numeric route metadata; hard limits and automatic crossovers are distinct. */
  static get routes(): readonly GPUAnalysisRoute[] {
    return GPU_ISLAND_ATTACHMENT_ROUTES;
  }
  /** Preflight topology and, when supplied, actual device binding/allocation limits. */
  static getExecutionPlan(
    props: GPUIslandAttachmentProps,
    deviceLimits?: GPUStatisticsPlanDeviceLimits
  ) {
    return getGPUIslandAttachmentExecutionPlan(props, deviceLimits);
  }

  readonly id: string;
  readonly outputWeights: GPUSpatialWeights;
  readonly estimatedCommandNodeCount: number;
  readonly props: GPUIslandAttachmentProps;
  private readonly inputLossSources: ReturnType<typeof getWeightsLossSources>;
  constructor(props: GPUIslandAttachmentProps) {
    props = snapshotWeightsFields(props, [
      'id',
      'weights',
      'positions',
      'spatialContext',
      'reciprocal',
      'nearestSearch',
      'output'
    ]);
    this.id = props.id ?? 'island-attachment';
    const spatialContext = resolveGPUSpatialContext(
      `${this.id} spatialContext`,
      props.spatialContext,
      GPU_NEIGHBOR_SEARCH_GREAT_CIRCLE_SUPPORT
    );
    const geographic = spatialContext.coordinateSpace === 'longitude-latitude';
    props = Object.freeze({
      ...props,
      spatialContext,
      weights: snapshotWeightsPort(props.weights),
      output: snapshotWeightsDescription(props.output)
    });
    this.props = props;
    const nearestSearch = props.nearestSearch ?? 'auto';
    validateRequirement(
      this.id,
      ['auto', 'scan', 'grid'].includes(nearestSearch),
      "nearestSearch must be 'auto', 'scan' or 'grid'"
    );
    const rows = validateGPUSpatialWeights(this.id, props.weights);
    validateGPUSpatialWeightsStoppingStatus(this.id, props.weights.status);
    validateRequirement(
      this.id,
      props.weights.status?.unresolvedCount === undefined,
      'weights.status.unresolvedCount cannot be qualified; verify the CSR is complete before omitting this view'
    );
    const inputRequiredCount = props.weights.status?.requiredCount;
    if (inputRequiredCount)
      validateSinglePackedView(
        inputRequiredCount,
        ['uint32'],
        `${this.id} weights.status.requiredCount`
      );
    for (const [name, view] of Object.entries(props.output.status)) {
      validateRequirement(
        this.id,
        !view ||
          [
            'count',
            'overflow',
            'requiredCount',
            'candidateOverflow',
            'uncertainCount',
            'inputIncomplete'
          ].includes(name),
        `output.status.${name} is unsupported because attachment does not compute it; omit it and run the matching diagnostic contributor afterward`
      );
    }
    this.inputLossSources = getWeightsLossSources([props.weights], this.id, true);
    const inputLossViews = validateWeightsLossSources(this.id, [props.weights], true);
    validateCapacity(this.id, 'rows', rows, 1, ISLAND_ATTACHMENT_MAXIMUM_ROW_COUNT);
    const {addedDistances} = props.output;
    validateRequirement(
      this.id,
      !('distances' in props.output) || props.output.distances === undefined,
      ISLAND_ATTACHMENT_DISTANCE_OUTPUT_REQUIREMENT
    );
    if (addedDistances !== undefined) {
      validateSinglePackedView(addedDistances, ['float32'], `${this.id} output.addedDistances`);
      validateRequirement(
        this.id,
        addedDistances.length === props.output.neighbors.length,
        'output.addedDistances length must equal output.neighbors length'
      );
      if (geographic)
        validateRequirement(
          this.id,
          canPublishIslandArcLengths(spatialContext),
          ISLAND_ATTACHMENT_RADIUS_REQUIREMENT
        );
    }
    if (nearestSearch === 'scan' && rows > GPU_ISLAND_ATTACHMENT_SCAN_MAXIMUM_ROWS) {
      const alternative = planIslandAttachment({...props, nearestSearch: 'grid'}, spatialContext);
      validateRequirement(
        this.id,
        false,
        `rows for nearestSearch scan must be at most ${GPU_ISLAND_ATTACHMENT_SCAN_MAXIMUM_ROWS}; received ${rows}${alternative.feasible ? "; use nearestSearch: 'grid' subject to device bindings" : '; grid candidate product or command schedule also exceeds its limit'}`
      );
    }
    const routePlan = planIslandAttachment(props, spatialContext);
    if (!geographic && routePlan.route === 'grid') {
      validateMaximumCount(
        this.id,
        'candidate slots (rows * 16)',
        rows * ISLAND_ATTACHMENT_CANDIDATE_COUNT,
        ISLAND_ATTACHMENT_MAXIMUM_SLOT_COUNT
      );
    }
    // Every island adds at most one outward edge and one reciprocal edge. This upper bound
    // keeps all CSR prefix sums exact and monotone even when caller output capacity is smaller.
    const maximumEdgeCount =
      props.weights.neighbors.length + rows * (props.reciprocal !== false ? 2 : 1);
    validateMaximumCount(
      this.id,
      'maximum output edge count',
      maximumEdgeCount,
      ISLAND_ATTACHMENT_MAXIMUM_SLOT_COUNT
    );
    this.estimatedCommandNodeCount = routePlan.estimatedCommandNodeCount;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
    validateStatisticsExecutionPlan(this.id, routePlan);
    if (
      validateGPUSpatialWeightsOutput(this.id, props.output) !== rows ||
      props.positions.length !== rows ||
      props.output.attachment.length !== rows ||
      props.output.added.length !== props.output.neighbors.length
    )
      throw new Error(`${this.id}: shape mismatch`);
    validateSinglePackedView(props.positions, ['float32x2'], `${this.id} positions`);
    validateSinglePackedView(props.output.attachment, ['uint32'], `${this.id} output.attachment`);
    validateSinglePackedView(props.output.added, ['uint32'], `${this.id} output.added`);
    const {inputIncomplete, ...outputStatus} = props.output.status;
    getWeightsInputIncompleteDestination(this.id, {inputIncomplete}, [
      ...getGPUSpatialWeightsViews(props.weights),
      ...Object.values(props.weights.status ?? {}),
      props.positions,
      ...getGPUSpatialWeightsViews(props.output),
      ...Object.values(outputStatus),
      props.output.attachment,
      props.output.added
    ]);
    validateGraphOutputsDisjointFromInputs(
      this.id,
      [
        ...getGPUSpatialWeightsViews(props.output),
        ...getGPUSpatialWeightsStatusViews(props.output),
        props.output.attachment,
        props.output.added,
        props.output.status.uncertainCount,
        props.output.status.count
      ],
      [
        ...getGPUSpatialWeightsViews(props.weights),
        ...inputLossViews,
        inputRequiredCount,
        props.positions
      ]
    );
    if (addedDistances) {
      // Only the CSR topology and selected attachments share the distance dispatch.
      validateWritableBuffersDisjointFromReadOnly(
        this.id,
        {'output.addedDistances': addedDistances},
        {
          'weights.offsets': props.weights.offsets,
          'weights.neighbors': props.weights.neighbors,
          'output.offsets': props.output.offsets,
          'output.attachment': props.output.attachment
        }
      );
      if (addedDistances.length > 0) {
        validateWeightsLogicalAliases(
          this.id,
          {'output.addedDistances': addedDistances},
          {
            positions: props.positions,
            'weights.weights': props.weights.weights,
            'weights.distances': props.weights.distances,
            'output.neighbors': props.output.neighbors,
            'output.weights': props.output.weights,
            'output.added': props.output.added,
            ...Object.fromEntries(
              Object.entries(props.weights.status ?? {}).map(
                ([name, view]) => [`weights.status.${name}`, view] as const
              )
            ),
            ...Object.fromEntries(
              Object.entries(props.output.status).map(
                ([name, view]) => [`output.status.${name}`, view] as const
              )
            )
          }
        );
      }
    }
    const outputs = [
      ...getGPUSpatialWeightsViews(props.output),
      ...getGPUSpatialWeightsStatusViews(props.output),
      props.output.attachment,
      props.output.added,
      props.output.status.uncertainCount,
      props.output.status.count
    ].filter((view): view is GraphDataView<'uint32'> | GraphDataView<'float32'> => Boolean(view));
    if (props.output.status.count) {
      validateSinglePackedView(
        props.output.status.count,
        ['uint32'],
        `${this.id} output.status.count`
      );
      validateCapacity(
        this.id,
        'output.status.count length',
        props.output.status.count.length,
        1,
        1
      );
      validateGraphOutputsDisjointFromInputs(
        this.id,
        [props.output.status.count],
        [props.output.offsets]
      );
    }
    if (props.output.status.uncertainCount) {
      validateSinglePackedView(
        props.output.status.uncertainCount,
        ['uint32'],
        `${this.id} output.status.uncertainCount`
      );
      validateCapacity(
        this.id,
        'output.status.uncertainCount length',
        props.output.status.uncertainCount.length,
        1,
        1
      );
    }
    for (let first = 0; first < outputs.length; first++) {
      for (let second = first + 1; second < outputs.length; second++) {
        validateRequirement(
          this.id,
          !analysisViewsOverlap(outputs[first], outputs[second]),
          'output writable byte ranges must not overlap'
        );
      }
    }
    // CSR offsets/status share one write pass. Emit passes read offsets and attachments while
    // writing one attribute. WebGPU forbids mixed storage access to one physical buffer even
    // for disjoint binding ranges; co-bound writable ranges only need aligned separation.
    const passBindings: readonly (readonly (readonly [GraphDataView | undefined, boolean])[])[] = [
      [
        [props.output.offsets, true],
        [props.output.status.overflow, true],
        [props.output.status.requiredCount, true]
      ],
      [
        [this.inputLossSources.complete[0], false],
        [inputIncomplete, true]
      ],
      ...[props.output.neighbors, props.output.weights, props.output.added].map(
        view =>
          [
            [props.output.offsets, false],
            [props.output.attachment, false],
            [view, true]
          ] as const
      )
    ];
    for (const bindings of passBindings) {
      for (let first = 0; first < bindings.length; first++) {
        for (let second = first + 1; second < bindings.length; second++) {
          const [firstView, firstWritable] = bindings[first];
          const [secondView, secondWritable] = bindings[second];
          if (!firstView || !secondView || !(firstWritable || secondWritable)) continue;
          const firstBuffer = firstView.buffer.defaultBuffer
            ? getCoreDefaultBuffer(firstView.buffer.defaultBuffer)
            : firstView.buffer;
          const secondBuffer = secondView.buffer.defaultBuffer
            ? getCoreDefaultBuffer(secondView.buffer.defaultBuffer)
            : secondView.buffer;
          if (firstBuffer !== secondBuffer) continue;
          validateRequirement(
            this.id,
            firstWritable === secondWritable,
            'output read-only and writable bindings must use separate physical buffers'
          );
          validateRequirement(
            this.id,
            firstView.buffer === secondView.buffer,
            'output views share a physical buffer: import it once and use offset views'
          );
          const firstRange = getViewBindingRange(firstView);
          const secondRange = getViewBindingRange(secondView);
          validateRequirement(
            this.id,
            firstRange.offset + firstRange.size <= secondRange.offset ||
              secondRange.offset + secondRange.size <= firstRange.offset,
            'output aligned binding ranges used together must not overlap'
          );
        }
      }
    }
    const statusGraph = props.output.offsets.buffer.graph as GPUCommandGraph;
    const statusId = `${this.id}-${props.output.offsets.buffer.id}-${props.output.offsets.byteOffset}`;
    const hasInheritedLoss =
      Boolean(inputRequiredCount) ||
      this.inputLossSources.overflow.length > 0 ||
      this.inputLossSources.candidateOverflow.length > 0;
    // Copied slots carry no distance provenance. Consumers of this port require a full column.
    const {addedDistances: _distanceEvidence, ...outputWeights} = props.output;
    this.outputWeights = describeGPUSpatialWeights(
      {...outputWeights, status: outputStatus},
      {
        spatialContext,
        information: {
          rowCount: rows,
          transform: 'raw',
          symmetric:
            props.reciprocal !== false &&
            props.weights.information?.symmetric === true &&
            props.output.neighbors.length >= maximumEdgeCount
              ? true
              : 'unknown',
          hasSelfWeights: false,
          provenance: {source: 'GPUIslandAttachment', criterion: 'nearest-original-island'}
        },
        status: {
          ...outputStatus,
          ...(hasInheritedLoss && !outputStatus.candidateOverflow
            ? {
                candidateOverflow: createTransientView(
                  statusGraph,
                  `${statusId}-candidate-overflow`,
                  'uint32',
                  1
                )
              }
            : {}),
          ...(this.inputLossSources.complete.length
            ? {complete: createTransientView(statusGraph, `${statusId}-complete`, 'uint32', 1)}
            : {})
        }
      }
    );
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id} = this;
    const {spatialContext} = props;
    const geographic = spatialContext?.coordinateSpace === 'longitude-latitude';
    const plan = planIslandAttachment(props, spatialContext, graph.device.limits);
    validateStatisticsExecutionPlan(id, plan);
    validateSpatialStatisticsBindings(graph, id, props);
    const inherited = this.inputLossSources;
    const inputRequiredCount = props.weights.status?.requiredCount;
    const rows = props.positions.length;
    const capacity = props.output.neighbors.length;
    // Check every aligned caller binding and all derived scratch before declaring graph resources.
    const views: readonly (readonly [string, GraphDataView | undefined])[] = [
      ['weights.offsets', props.weights.offsets],
      ['weights.neighbors', props.weights.neighbors],
      ['weights.weights', props.weights.weights],
      ['weights.distances', props.weights.distances],
      ['weights.status.requiredCount', inputRequiredCount],
      ...inherited.overflow.map(view => ['weights.status.overflow', view] as const),
      ...inherited.candidateOverflow.map(
        view => ['weights.status.candidateOverflow', view] as const
      ),
      ...inherited.complete.map(view => ['weights.status.complete', view] as const),
      ['positions', props.positions],
      ['output.offsets', props.output.offsets],
      ['output.neighbors', props.output.neighbors],
      ['output.weights', props.output.weights],
      ['output.addedDistances', props.output.addedDistances],
      ['output.attachment', props.output.attachment],
      ['output.added', props.output.added],
      ['output.status.overflow', props.output.status.overflow],
      ['output.status.requiredCount', props.output.status.requiredCount],
      ['output.status.candidateOverflow', props.output.status.candidateOverflow],
      ['output.status.inputIncomplete', props.output.status.inputIncomplete],
      ['output.status.uncertainCount', props.output.status.uncertainCount],
      ['output.status.count', props.output.status.count]
    ];
    for (const [name, view] of views) {
      if (view)
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          name,
          getViewBindingRange(view).size,
          'reduce rows or output capacity'
        );
    }
    const useGrid = plan.route === 'grid';
    const columns = useGrid ? Math.max(1, Math.ceil(Math.sqrt(rows / 2))) : 1;
    const scratch = [
      ['CSR counts and starts', rows * 4],
      ['CSR scan total', 4]
    ] as [string, number][];
    if (props.output.addedDistances) scratch.push(['winning distances', rows * 4]);
    if (props.reciprocal !== false) {
      scratch.push(['inverse offsets', (rows + 1) * 4], ['inverse sort rows', rows * 4]);
      if (rows > 256) scratch.push(['inverse radix histograms', Math.ceil(rows / 256) * 16 * 4]);
    }
    if (useGrid) {
      validateMaximumCount(
        id,
        'gridSize cells',
        columns * columns,
        getGPUGridIndexMaximumCellCount(graph.device)
      );
    }
    if (useGrid && !geographic) {
      scratch.push(
        ['candidate lists and outputs', rows * ISLAND_ATTACHMENT_CANDIDATE_COUNT * 4],
        ['neighbor records', rows * 3 * 4],
        ['neighbor grid positions', rows * 2 * 4],
        ['neighbor grid offsets', (columns * columns + 1) * 4],
        ['neighbor bounds partials', Math.min(256, Math.ceil(rows / 4096)) * 16],
        ['fallback cursor', 20],
        ['fallback dispatch', 12],
        ['neighbor parameters', 12 * 4]
      );
    }
    for (const [name, byteLength] of scratch) {
      validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, 'reduce rows');
    }
    const binding = (
      name: string,
      view: GraphDataView,
      access: 'read' | 'read_write' = 'read',
      type: 'f32' | 'u32' | 'atomic<u32>' = 'u32'
    ): WGSLKernelBinding => ({name, view, access, type});
    const node = (
      name: string,
      invocationCount: number,
      bindings: WGSLKernelBinding[],
      body: string,
      declarations = ''
    ) =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-${name}`,
        operation: 'GPUIslandAttachment',
        variant: name,
        invocationCount,
        bindings,
        declarations,
        body
      });
    validateGraphViewsBelongToGraph(id, graph, [
      ...getGPUSpatialWeightsViews(props.weights),
      ...inherited.overflow,
      ...inherited.candidateOverflow,
      ...inherited.complete,
      inputRequiredCount,
      props.positions,
      ...getGPUSpatialWeightsViews(props.output),
      ...getGPUSpatialWeightsStatusViews(props.output),
      props.output.attachment,
      props.output.added,
      props.output.addedDistances,
      props.output.status.inputIncomplete,
      props.output.status.uncertainCount,
      props.output.status.count
    ]);
    const reciprocal = props.reciprocal !== false;
    const winningDistances = props.output.addedDistances
      ? createTransientView(graph, `${id}-internal-winning-distances`, 'float32', rows)
      : undefined;
    const planarDistanceBindings = winningDistances
      ? [binding('winningDistances', winningDistances, 'read_write', 'f32')]
      : [];
    const writePlanarDistance = winningDistances
      ? `
if (nearest != NO_ATTACHMENT) {
  winningDistances[winningDistancesOffset + index] = getPlanarIslandDistance(bestDifference);
}`
      : '';
    // Halving before subtraction prevents overflow for opposite finite coordinates. Compare both
    // distances at their shared scale so squared norms neither overflow nor collapse to zero.
    // Keep the scale multiplier normal even on devices that flush subnormal factors.
    const nearestDeclarations = ISLAND_ATTACHMENT_NEAREST_DECLARATIONS;
    const planarNearestDeclarations = winningDistances
      ? `${nearestDeclarations}\n${PLANAR_ISLAND_ATTACHMENT_DISTANCE_WGSL}`
      : nearestDeclarations;
    const scanWGSL = `for (var other = 0u; other < ${rows}u; other++) { let candidate = vec2<f32>(positions[positionsOffset + 2u * other], positions[positionsOffset + 2u * other + 1u]);
 if (other != index && isFiniteBits(candidate.x) && isFiniteBits(candidate.y)) {
 let difference = position * 0.5 - candidate * 0.5;
 if (isCloserDifference(difference, bestDifference, nearest == NO_ATTACHMENT)) { bestDifference = difference; nearest = other; }
 }
}`;
    const nodes: GPUCommandNode<Parameters>[] = [];
    const uncertainCount = props.output.status.uncertainCount;
    const clearUncertainCount = () =>
      uncertainCount
        ? [
            createFillNode<Parameters>(graph, {
              id: `${id}-uncertain-count-clear`,
              operation: 'GPUIslandAttachment',
              view: uncertainCount,
              type: 'u32',
              value: '0u',
              componentCount: 1
            })
          ]
        : [];
    if (geographic) {
      nodes.push(
        ...(!useGrid ? clearUncertainCount() : []),
        ...createGeographicIslandAttachmentNodes(graph, {
          id,
          positions: props.positions,
          offsets: props.weights.offsets,
          attachment: props.output.attachment,
          winningDistances,
          uncertainCount,
          gridColumns: useGrid ? columns : undefined
        })
      );
    } else if (!useGrid) {
      nodes.push(
        ...clearUncertainCount(),
        node(
          'nearest',
          rows,
          [
            binding('positions', props.positions, 'read', 'f32'),
            binding('offsets', props.weights.offsets),
            binding('attachment', props.output.attachment, 'read_write'),
            ...planarDistanceBindings
          ],
          `var nearest = NO_ATTACHMENT; var bestDifference = vec2<f32>(0.0);
let position = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
if (offsets[offsetsOffset + index] == offsets[offsetsOffset + index + 1u] && isFiniteBits(position.x) && isFiniteBits(position.y)) {
${scanWGSL}
}
attachment[attachmentOffset + index] = nearest;${writePlanarDistance}`,
          planarNearestDeclarations
        )
      );
    } else {
      // Islands are the query rows of a k-nearest cross join over every representative; the grid
      // bounds are the extent of the finite representatives, so every one of them is a target.
      const islandFlags = createTransientView(graph, `${id}-island-flags`, 'uint32', rows);
      const unresolved = createTransientView(graph, `${id}-unresolved`, 'uint32', rows);
      const search = createNeighborSearchDerivedParameterNodes<Parameters>(graph, {
        id: `${id}-index-parameters`,
        operation: 'GPUIslandAttachment',
        positions: props.positions,
        radius: Infinity
      });
      const candidateOffsets = createTransientView(
        graph,
        `${id}-index-offsets`,
        'uint32',
        rows + 1
      );
      const candidateNeighbors = createTransientView(
        graph,
        `${id}-index-neighbors`,
        'uint32',
        rows * ISLAND_ATTACHMENT_CANDIDATE_COUNT
      );
      const candidateDistances = createTransientView(
        graph,
        `${id}-index-distances`,
        'float32',
        rows * ISLAND_ATTACHMENT_CANDIDATE_COUNT
      );
      nodes.push(
        node(
          'island-flags',
          rows,
          [
            binding('offsets', props.weights.offsets),
            binding('islandFlags', islandFlags, 'read_write')
          ],
          `islandFlags[islandFlagsOffset + index] = select(0u, 1u, offsets[offsetsOffset + index] == offsets[offsetsOffset + index + 1u]);`
        ),
        ...search.nodes,
        ...new GPUNeighborSearch({
          id: `${id}-index`,
          mode: 'knn',
          neighborCount: ISLAND_ATTACHMENT_CANDIDATE_COUNT,
          positions: props.positions,
          queryPositions: props.positions,
          queryMask: islandFlags,
          parameters: search.parameters,
          gridSize: search.gridSize,
          output: {
            offsets: candidateOffsets,
            neighbors: candidateNeighbors,
            weights: createTransientView(
              graph,
              `${id}-index-weights`,
              'float32',
              rows * ISLAND_ATTACHMENT_CANDIDATE_COUNT
            ),
            distances: candidateDistances,
            status: {overflow: createTransientView(graph, `${id}-index-overflow`, 'uint32', 1)}
          }
        }).getCommandNodes(graph),
        node(
          'nearest',
          rows,
          [
            binding('positions', props.positions, 'read', 'f32'),
            binding('offsets', props.weights.offsets),
            binding('candidateOffsets', candidateOffsets),
            binding('candidateNeighbors', candidateNeighbors),
            binding('candidateDistances', candidateDistances, 'read', 'f32'),
            binding('unresolved', unresolved, 'read_write'),
            binding('attachment', props.output.attachment, 'read_write'),
            ...planarDistanceBindings
          ],
          `unresolved[unresolvedOffset + index] = 0u;
var nearest = NO_ATTACHMENT; var bestDifference = vec2<f32>(0.0);
let position = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
if (offsets[offsetsOffset + index] == offsets[offsetsOffset + index + 1u] && isFiniteBits(position.x) && isFiniteBits(position.y)) {
 let begin = candidateOffsets[candidateOffsetsOffset + index];
 let found = candidateOffsets[candidateOffsetsOffset + index + 1u] - begin;
 var farthest = 0.0;
 for (var slot = 0u; slot < found; slot++) {
  let other = candidateNeighbors[candidateNeighborsOffset + begin + slot];
  farthest = max(farthest, candidateDistances[candidateDistancesOffset + begin + slot]);
  let candidate = vec2<f32>(positions[positionsOffset + 2u * other], positions[positionsOffset + 2u * other + 1u]);
  if (other != index && isFiniteBits(candidate.x) && isFiniteBits(candidate.y)) {
   let difference = position * 0.5 - candidate * 0.5;
   if (isCloserDifference(difference, bestDifference, nearest == NO_ATTACHMENT)) { bestDifference = difference; nearest = other; }
  }
 }
 // The list is complete when it holds fewer than the candidate count (an empty list means the grid
 // was unusable, for example overflowing bounds). Otherwise the answer is proven when the
 // farthest entry is clearly farther than the chosen one; otherwise use the cooperative pass.
 var proven = found > 0u && found < ${ISLAND_ATTACHMENT_CANDIDATE_COUNT}u;
 if (found == ${ISLAND_ATTACHMENT_CANDIDATE_COUNT}u && nearest != NO_ATTACHMENT) {
  let chosenDistance = 2.0 * length(bestDifference);
  proven = isFiniteBits(chosenDistance) && isFiniteBits(farthest) && farthest > chosenDistance * ${ISLAND_ATTACHMENT_PROOF_MARGIN};
 }
 if (!proven) {
  unresolved[unresolvedOffset + index] = 1u;
  nearest = NO_ATTACHMENT;
 }
}
attachment[attachmentOffset + index] = nearest;${writePlanarDistance}`,
          planarNearestDeclarations
        ),
        ...createIslandAttachmentFallbackNodes(graph, {
          id,
          positions: props.positions,
          unresolved,
          attachment: props.output.attachment,
          winningDistances,
          uncertainCount,
          nearestDeclarations
        })
      );
    }
    // Islands grouped by the row they attach to: a stable sort by target keeps ascending island
    // order inside each group, so every row merges three ascending lists without scanning all rows.
    let inverse: {offsets: GraphDataView<'uint32'>; islands: GraphDataView<'uint32'>} | undefined;
    if (reciprocal) {
      const inverseOffsets = createTransientView(
        graph,
        `${id}-inverse-offsets`,
        'uint32',
        rows + 1
      );
      const slotKeys = createTransientView(graph, `${id}-inverse-keys`, 'uint32', rows);
      const slotIndices = createTransientView(graph, `${id}-inverse-indices`, 'uint32', rows);
      nodes.push(
        node(
          'inverse-keys',
          rows,
          [
            binding('attachment', props.output.attachment),
            binding('slotKeys', slotKeys, 'read_write'),
            binding('slotIndices', slotIndices, 'read_write')
          ],
          `let attachedRow = attachment[attachmentOffset + index];
slotKeys[slotKeysOffset + index] = select(${rows}u, attachedRow, attachedRow < ${rows}u);
slotIndices[slotIndicesOffset + index] = index;`
        )
      );
      const grouping = getSlotGroupingNodes<Parameters>(graph, {
        id: `${id}-inverse`,
        operation: 'GPUIslandAttachment',
        slotKeys,
        slotIndices,
        columns: rows,
        columnOffsets: inverseOffsets
      });
      nodes.push(...grouping.nodes);
      inverse = {offsets: inverseOffsets, islands: grouping.sortedSlots};
    }
    // Ascending merge of the original row, its own attachment and the islands attached to it.
    // Original edges keep their slot (and weight); the others are added edges to other rows.
    const visit = (onItem: string) => `var originalNext = offsets[offsetsOffset + index];
let originalEnd = offsets[offsetsOffset + index + 1u];
var attached = attachment[attachmentOffset + index];
${
  reciprocal
    ? `var inverseNext = inverseOffsets[inverseOffsetsOffset + index];
let inverseEnd = inverseOffsets[inverseOffsetsOffset + index + 1u];`
    : ''
}
loop {
 var originalId = NO_SLOT; if (originalNext < originalEnd) { originalId = neighbors[neighborsOffset + originalNext]; }
 var inverseId = NO_SLOT;${reciprocal ? ' if (inverseNext < inverseEnd) { inverseId = inverseIslands[inverseIslandsOffset + inverseNext]; }' : ''}
 let other = min(min(originalId, attached), inverseId);
 if (other == NO_SLOT) { break; }
 var originalSlot = NO_SLOT;
 if (originalId == other) { originalSlot = originalNext; while (originalNext < originalEnd && neighbors[neighborsOffset + originalNext] == other) { originalNext++; } }
 if (attached == other) { attached = NO_SLOT; }
${reciprocal ? ' if (inverseId == other) { inverseNext++; }\n' : ''} if (other < ROWS && (originalSlot != NO_SLOT || other != index)) { ${onItem} }
}`;
    nodes.push(
      ...createCSRStages<Parameters>(graph, {
        id: `${id}-edges`,
        operation: 'GPUIslandAttachment',
        rows,
        targetOffsets: props.output.offsets,
        capacity,
        overflow: props.output.status.overflow,
        initializesOverflow: true,
        totalNeighbors: props.output.status.requiredCount,
        bindings: [
          binding('offsets', props.weights.offsets),
          binding('neighbors', props.weights.neighbors),
          binding('attachment', props.output.attachment),
          ...(inverse
            ? [
                binding('inverseOffsets', inverse.offsets),
                binding('inverseIslands', inverse.islands)
              ]
            : [])
        ],
        visit,
        attributes: [
          {name: 'neighbors', output: props.output.neighbors, type: 'u32', value: 'other'},
          {
            name: 'weights',
            output: props.output.weights,
            type: 'f32',
            value: 'getOriginalWeight(originalSlot)',
            bindings: [binding('originalWeights', props.weights.weights, 'read', 'f32')],
            declarations: `fn getOriginalWeight(slot: u32) -> f32 {
 if (slot == NO_SLOT) { return 1.0; }
 return originalWeights[originalWeightsOffset + slot];
}`
          },
          {
            name: 'added',
            output: props.output.added,
            type: 'u32',
            value: 'select(0u, 1u, originalSlot == NO_SLOT)'
          },
          ...(props.output.addedDistances && winningDistances
            ? [
                {
                  name: 'added-distances',
                  output: props.output.addedDistances,
                  type: 'f32' as const,
                  value: 'getIslandEdgeDistance(index, other, originalSlot)',
                  bindings: [binding('winningDistances', winningDistances, 'read', 'f32')],
                  declarations: getIslandEdgeDistanceWGSL(reciprocal, spatialContext)
                }
              ]
            : [])
        ]
      })
    );
    if (props.output.status.count) {
      nodes.push(
        node(
          'count',
          1,
          [
            binding('offsets', props.output.offsets),
            binding('count', props.output.status.count, 'read_write')
          ],
          `count[countOffset] = offsets[offsetsOffset + ${rows}u];`
        )
      );
    }
    const candidateOverflow = this.outputWeights.status?.candidateOverflow;
    const requiredCountLoss = inputRequiredCount
      ? createTransientView(graph, `${id}-input-required-count-loss`, 'uint32', 1)
      : undefined;
    return [
      ...nodes,
      ...(inputRequiredCount && requiredCountLoss
        ? [
            node(
              'qualify-input-required-count',
              1,
              [
                binding('inputOffsets', props.weights.offsets),
                binding('inputRequiredCount', inputRequiredCount),
                binding('requiredCountLoss', requiredCountLoss, 'read_write')
              ],
              `requiredCountLoss[requiredCountLossOffset] = u32(
  inputRequiredCount[inputRequiredCountOffset] > inputOffsets[inputOffsetsOffset + ${rows}u]
);`
            )
          ]
        : []),
      ...(candidateOverflow
        ? createWeightsLossNodes(
            graph,
            `${id}-inherited-candidate`,
            [
              ...inherited.overflow,
              ...inherited.candidateOverflow,
              ...(requiredCountLoss ? [requiredCountLoss] : [])
            ],
            candidateOverflow
          )
        : []),
      ...createWeightsCompleteNodes(
        graph,
        `${id}-complete`,
        inherited.complete,
        this.outputWeights.status!
      ),
      ...createWeightsInputIncompleteNodes(
        graph,
        id,
        inherited.complete,
        props.output.status.inputIncomplete
      )
    ];
  }
}

function getIslandEdgeDistanceWGSL(
  reciprocal: boolean,
  spatialContext: GPUSpatialContext | undefined
): string {
  const distanceExpression =
    spatialContext?.coordinateSpace === 'longitude-latitude'
      ? `min(winningDistance, ${Math.fround(Math.PI).toPrecision(17)}) * ${Math.fround(
          getGPUSphereRadius(spatialContext)
        ).toPrecision(17)}`
      : 'winningDistance';
  return `${GET_NAN_WGSL}
fn getIslandEdgeDistance(sourceRow: u32, neighborRow: u32, originalSlot: u32) -> f32 {
  if (originalSlot != NO_SLOT) { return getNaN(); }
  var island = sourceRow;${
    reciprocal
      ? `
  // Inverse-only edges use the originating island. A mutual pair uses its lower row both ways.
  if (attachment[attachmentOffset + sourceRow] != neighborRow ||
      (neighborRow < sourceRow && attachment[attachmentOffset + neighborRow] == sourceRow)) {
    island = neighborRow;
  }`
      : ''
  }
  let winningDistance = winningDistances[winningDistancesOffset + island];
  return ${distanceExpression};
}`;
}

/** Numeric island route constraints; products and command limits apply over the whole domain. */

/** No resources are created. Device binding limits are certified only when supplied. */
export function getGPUIslandAttachmentExecutionPlan(
  props: GPUIslandAttachmentProps,
  deviceLimits?: GPUStatisticsPlanDeviceLimits
) {
  const context = resolveGPUSpatialContext(
    `${props.id ?? 'island-attachment'} spatialContext`,
    props.spatialContext,
    GPU_NEIGHBOR_SEARCH_GREAT_CIRCLE_SUPPORT
  );
  return planIslandAttachment(props, context, deviceLimits);
}

function planIslandAttachment(
  props: GPUIslandAttachmentProps,
  spatialContext: GPUSpatialContext | undefined,
  deviceLimits?: GPUStatisticsPlanDeviceLimits
) {
  const geographic = spatialContext?.coordinateSpace === 'longitude-latitude';
  const rows = props.weights.offsets.length - 1;
  const requested = props.nearestSearch ?? 'auto';
  validateRequirement(
    props.id ?? 'island-attachment',
    ['auto', 'scan', 'grid'].includes(requested),
    `nearestSearch must be auto, scan or grid; received ${requested}`
  );
  const route =
    requested === 'grid' ||
    (requested === 'auto' && rows > GPU_ISLAND_ATTACHMENT_AUTO_SCAN_MAXIMUM_ROWS)
      ? 'grid'
      : 'scan';
  const descriptor = GPU_ISLAND_ATTACHMENT_ROUTES[0];
  const checks = [
    evaluateStatisticsRoute(descriptor, rows),
    evaluateStatisticsRoute(
      {
        ...descriptor,
        kind: 'hard-limit',
        name: 'domain-rows',
        appliesWhen: 'all routes',
        maximum: ISLAND_ATTACHMENT_MAXIMUM_ROW_COUNT,
        minimum: 1
      },
      rows
    ),
    evaluateStatisticsRoute(
      {
        ...descriptor,
        kind: 'hard-limit',
        name: 'output-edge-upper-bound',
        quantity: 'input edge capacity + rows * reciprocal factor',
        unit: 'elements',
        maximum: ISLAND_ATTACHMENT_MAXIMUM_SLOT_COUNT,
        appliesWhen: 'all routes'
      },
      props.weights.neighbors.length + rows * (props.reciprocal !== false ? 2 : 1)
    )
  ];
  for (const [name, satisfied] of [
    [
      ISLAND_ATTACHMENT_DISTANCE_OUTPUT_REQUIREMENT,
      !('distances' in props.output) || props.output.distances === undefined
    ],
    [
      'output.addedDistances length must equal output edge capacity',
      props.output.addedDistances === undefined ||
        props.output.addedDistances?.length === props.output.neighbors.length
    ],
    [
      ISLAND_ATTACHMENT_RADIUS_REQUIREMENT,
      !props.output.addedDistances || !geographic || canPublishIslandArcLengths(spatialContext)
    ],
    ['positions row count must equal input CSR rows', props.positions.length === rows],
    ['output CSR row count must equal input CSR rows', props.output.offsets.length === rows + 1],
    [
      'input edge weights must match neighbors capacity',
      props.weights.weights.length === props.weights.neighbors.length
    ],
    [
      'output edge weights must match neighbors capacity',
      props.output.weights.length === props.output.neighbors.length
    ],
    ['attachment row count must equal input CSR rows', props.output.attachment.length === rows],
    [
      'added length must equal output edge capacity',
      props.output.added.length === props.output.neighbors.length
    ]
  ] as const)
    checks.push(getStatisticsRequirementCheck(descriptor, name, satisfied));
  if (route === 'scan') checks.push(evaluateStatisticsRoute(GPU_ISLAND_ATTACHMENT_ROUTES[1], rows));
  else if (!geographic)
    checks.push(
      evaluateStatisticsRoute(
        {
          ...descriptor,
          kind: 'hard-limit',
          name: 'grid-candidate-product',
          quantity: 'rows * 16',
          unit: 'elements',
          maximum: ISLAND_ATTACHMENT_MAXIMUM_SLOT_COUNT,
          appliesWhen: 'nearestSearch grid',
          conditionExpression: 'rows * 16 <= 4294967295',
          alternative: 'reduce row count'
        },
        rows * ISLAND_ATTACHMENT_CANDIDATE_COUNT
      )
    );
  // Each reserved batch has a dispatch update, a cooperative reduction and a cursor advance.
  // The geographic grid also declares one candidate dispatch per row tile.
  const batchCount = geographic
    ? getIslandAttachmentFallbackBatchCount(
        rows,
        GEOGRAPHIC_ISLAND_ATTACHMENT_QUERY_BATCH_SIZE,
        GEOGRAPHIC_ISLAND_ATTACHMENT_REPRESENTATIVE_BATCH_SIZE
      )
    : route === 'grid'
      ? getIslandAttachmentFallbackBatchCount(rows)
      : 0;
  const gridTiles =
    geographic && route === 'grid'
      ? Math.ceil(rows / GEOGRAPHIC_ISLAND_ATTACHMENT_GRID_TILE_SIZE)
      : 0;
  const extraNodes = 3 * batchCount + gridTiles;
  const hasInputRequiredCount = Boolean(props.weights.status?.requiredCount);
  const estimated =
    ISLAND_ATTACHMENT_PRIMITIVE_NODE_ALLOWANCE +
    extraNodes +
    Number(hasInputRequiredCount) +
    Number(Boolean(props.output.addedDistances));
  const namedViews = {
    'input.offsets': props.weights.offsets,
    'input.neighbors': props.weights.neighbors,
    'input.weights': props.weights.weights,
    'input.distances': props.weights.distances,
    'output.offsets': props.output.offsets,
    'output.neighbors': props.output.neighbors,
    'output.weights': props.output.weights,
    'output.addedDistances': props.output.addedDistances,
    positions: props.positions,
    'output.attachment': props.output.attachment,
    'output.added': props.output.added,
    ...Object.fromEntries(
      Object.entries(props.weights.status ?? {}).map(([name, view]) => [
        `input.status.${name}`,
        view
      ])
    ),
    ...Object.fromEntries(
      Object.entries(props.output.status).map(([name, view]) => [`output.status.${name}`, view])
    )
  };
  const actualBindings = Object.fromEntries(
    Object.entries(namedViews).flatMap(([name, view]) =>
      view ? [[name, getStatisticsViewBindingByteLength(view)]] : []
    )
  );
  const columns = route === 'grid' ? Math.max(1, Math.ceil(Math.sqrt(rows / 2))) : 1;
  const indexBindings: Record<string, number> = geographic
    ? {
        'geographic search rows': rows * 4,
        'geographic fallback cursor': 20,
        'geographic fallback dispatch': 12,
        ...(route === 'grid' ? {'geographic grid offsets': (columns * columns + 1) * 4} : {})
      }
    : route === 'grid'
      ? {'candidate lists and outputs': rows * 16 * 4}
      : {};
  return getStatisticsExecutionPlan(
    route,
    checks,
    estimated,
    {
      ...actualBindings,
      'positions: rows * 8': rows * 8,
      'CSR offsets: (rows + 1) * 4': (rows + 1) * 4,
      'input edges': props.weights.neighbors.length * 4,
      'output edges': props.output.neighbors.length * 4,
      ...(props.output.addedDistances ? {'winning distances': rows * 4} : {}),
      ...(hasInputRequiredCount ? {'input required count loss': 4} : {}),
      ...indexBindings
    },
    deviceLimits,
    geographic
      ? {
          ...descriptor,
          accuracyImplications:
            'Both geographic routes rank float32 great-circle angles with ties to the lowest row.'
        }
      : descriptor
  );
}
export const GPU_ISLAND_ATTACHMENT_PLANNER = {
  getExecutionPlan: getGPUIslandAttachmentExecutionPlan
} satisfies GPUAnalysisExecutionPlanner<
  GPUIslandAttachmentProps,
  GPUStatisticsPlanDeviceLimits | undefined
>;
