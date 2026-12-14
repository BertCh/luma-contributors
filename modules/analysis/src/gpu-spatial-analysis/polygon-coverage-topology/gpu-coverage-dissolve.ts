// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRingOutputDispatches} from '../../analysis-core/ring-assembly/ring-output-validation';
import {getRingShellScratchPlan} from '../../analysis-core/ring-assembly/ring-assembly-planning';
import {resolveCoverageSnapGridSize} from '../polygon-coverage-topology/coverage-snap-settings';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateGPUStorageBindingByteLength,
  getGraphOutputViews
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGeographicDistributionViews} from '../geographic-distribution/geographic-distribution-validation';
import type {GPUPolygonGeometryFields} from '../../analysis-core/contracts/index';
import {
  getKeyGroupNodes,
  getKeyPairSortNodes,
  KEY_PAIR_INVALID
} from '../../analysis-core/kernels/key-pair-grouping';
import {getBoundedKeyPairSortNodes} from '../areal-interpolation/bounded-key-pair-sort';
import {
  GPUSegmentRingAssembly,
  type GPUSegmentRingAssemblyOutput
} from '../../analysis-core/ring-assembly/index';
import {
  createCoverageSnapRangeNodes,
  createRingOrientationNode,
  getCoverageSnapKeyWGSL
} from './coverage-topology-kernels';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';

import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';

const OPERATION = 'GPUCoverageDissolve';
const INVALID = `${KEY_PAIR_INVALID}u`;
/** Bit of a vertex's `next` entry that marks a ring whose interior is on the right. */
const FLIP_BIT = '0x80000000u';
/** Default vertex matching distance of the ring assembly after snapping. */
const DEFAULT_SNAPPED_VERTEX_TOLERANCE = 1e-6;

/**
 * Caller-owned outputs of {@link GPUCoverageDissolve}: the outputs of `GPUSegmentRingAssembly`
 * (rings, holes, shells, the GeoArrow `polygons` layout, `status.count`, `status.overflow`, ...) plus the number
 * of boundary segments. Request `polygons` with `shellGroups` to receive one polygon per
 * connected region together with its label, or `ringGroups` for the label of every ring.
 */
export type GPUCoverageDissolveOutput = Omit<GPUSegmentRingAssemblyOutput, 'status'> & {
  /** Assembly scalars plus snap completeness, boundary counts and separate solver provenance. */
  status: GPUSegmentRingAssemblyOutput['status'] & {
    /** 1 only when snap keys, assembly and final capacity are complete; independent of labelsComplete. */
    complete?: GraphDataView<'uint32'>;
    /**
     * Optional one-row count of directed boundary segments kept by the dissolve (ring edges whose
     * neighbor across the edge has a different label, or no neighbor). Useful to size the ring
     * and vertex capacity.
     */
    boundarySegmentCount?: GraphDataView<'uint32'>;
    /**
     * Optional one-row count of vertices whose snap cell could not be certified: finite vertices
     * `2^24 * snapGridSize` or farther from the first vertex on either axis (see `snapGridSize`).
     * Their point identity comes from an inexact key, so such a vertex may be merged with a vertex
     * of a neighbouring cell and the dissolved boundary is not reliable. Always 0 without a snap
     * tolerance. It is not an `overflow`: no capacity changes it.
     */
    uncertainCount?: GraphDataView<'uint32'>;
    /** Solver provenance, 1 for complete labels; the incumbent dissolve remains available. */
    labelsComplete?: GraphDataView<'uint32'>;
  };
};

/** Separates the dissolve's own status scalars from the ring-assembly output. */
function splitDissolveOutput(output: GPUCoverageDissolveOutput): {
  boundarySegmentCount: GraphDataView<'uint32'> | undefined;
  uncertainCount: GraphDataView<'uint32'> | undefined;
  ringOutput: GPUSegmentRingAssemblyOutput;
} {
  const {
    boundarySegmentCount,
    uncertainCount,
    labelsComplete: _labelsComplete,
    ...status
  } = output.status;
  return {boundarySegmentCount, uncertainCount, ringOutput: {...output, status}};
}

/** Properties for {@link GPUCoverageDissolve}. */
export type GPUCoverageDissolveProps = GPUPolygonGeometryFields & {
  /** Prefix for generated node and transient IDs. Defaults to `'coverage-dissolve'`. */
  id?: string;
  /**
   * Coordinate space and metric of the vertices. Omitted means native planar coordinates.
   * `longitude-latitude` throws at construction: coverage topology is evaluated in the plane of the
   * coordinates (edges are straight lines, gaps are measured in coordinate units). Project to a
   * planar frame first.
   */
  spatialContext?: GPUSpatialContext;
  /**
   * Layout notes. `positions` are flattened ring vertices, planar and finite (use tile- or
   * view-local units because the output keeps f32 coordinates). Rows are features; rings close
   * implicitly. The first ring of each polygon is its shell, the others are holes. Ring winding is
   * free: orientation is read from the exact turn at an extreme vertex. `ringOffsets`,
   * `polygonOffsets` and `featureOffsets` each carry a terminal entry.
   */
  /**
   * Group label of every feature, `featureOffsets.length - 1` rows. Features with equal labels
   * dissolve into one region (GeoPandas `dissolve(by=...)`). Labels are plain `uint32` values; map
   * strings to dense IDs on the CPU.
   */
  labels: GraphDataView<'uint32'>;
  /** Optional one-word solver provenance. Requires output.status.labelsComplete; zero denotes provisional labels without suppressing incumbent geometry. */
  labelsComplete?: GraphDataView<'uint32'>;
  /**
   * Vertex snap tolerance with the meaning of `GPUCoverageSimplification.snapGridSize`: two
   * vertices that snap to the same point are one point of the coverage, and the output uses the
   * coordinates of the lowest vertex index of that point. Defaults to `0` (exact f32 equality).
   *
   * A vertex snaps to cell `floor((coordinate - origin) / snapGridSize + 0.5)` per axis, with the
   * first ring-owned vertex (`ringOffsets[0]`) as `origin`, so the limit is on the extent of the
   * data and not on its distance from zero: every vertex must be within `2^24 * snapGridSize` of the first vertex
   * on both axes (float32 cannot tell cells apart beyond that). Vertices outside that range are
   * counted in the optional `output.status.uncertainCount`; when it is not zero, use a larger
   * tolerance or split the data.
   */
  /** Grid spacing in position units; 0 disables quantization. Ties round toward positive infinity. */
  snapGridSize?: number;
  /**
   * Compile-time vertex matching distance of the ring assembly. Because every output vertex is a
   * canonical point, this only has to be positive and smaller than the distance between distinct
   * snapped points. Defaults to `snapGridSize / 4` when snapping, else `1e-6`.
   */
  vertexTolerance?: number;
  /** Compile-time. Split rings that touch themselves at a vertex into separate rings. Defaults to true. */
  splitTouchingRings?: boolean;
  /** Caller-owned outputs, bounded by their capacities with a GPU overflow flag. */
  output: GPUCoverageDissolveOutput;
};

/**
 * Dissolves a polygon coverage by label: GeoPandas `dissolve(by=..., method='coverage')` and
 * Shapely `coverage_union_all` per label.
 *
 * **Definition.**
 * - Vertices are snapped as in `GPUCoverageSimplification` (relative to the first vertex, see
 *   `snapGridSize`) and get dense point IDs; every ring edge
 *   gets the key `(min, max)` of its endpoint IDs. An edge is *internal* when another polygon with
 *   the same label holds an edge with the same key, and a *boundary edge* otherwise, which includes
 *   outer boundary and edges shared with a polygon of another label.
 * - Boundary edges are oriented with the interior on the left (a ring's orientation is read from
 *   the exact turn at its lexicographically smallest vertex, shells counter-clockwise and holes
 *   clockwise) and written, with the label as group, as the directed segments of
 *   `GPUSegmentRingAssembly`. Rings never mix labels.
 *   Assembly gives holes and shells (`ringIsHole`, `ringShells`, `polygons`).
 * - Vertices are kept at every node, as GEOS does: a boundary chain that two input polygons used
 *   to share keeps its collinear vertices.
 *
 * **Why this is bounded and not vector overlay.** A union of arbitrary polygons needs noding of
 * crossing edges and output of unpredictable size. A coverage has no crossings by definition: the
 * dissolved boundary is a subset of the input edges, so the output has at most as many vertices as
 * the input, and the exact-key edge match plus one ring assembly replace any geometry computation.
 * Input that is not a valid coverage (overlaps, edges that differ along a shared boundary) has no
 * defined result; check it with `GPUCoverageValidity` first. Like GEOS `CoverageUnion`, overlapping input
 * is not repaired.
 *
 * **Output.** Rings and polygons are in `GPUSegmentRingAssembly` order (deterministic: by lowest
 * boundary-segment index, which follows input vertex order). The label of a polygon is in
 * `output.polygons.shellGroups`. Ring and vertex capacity of the output are caller-set; the
 * input vertex count always suffices for vertices (plus one closing vertex per ring).
 *
 * **Cost.** Two sorts of `O(vertices)` keys, scans, a per-ring serial area walk and the assembly.
 */
export class GPUCoverageDissolve implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props;
  /** Resolved spatial context: native planar coordinates. */
  readonly spatialContext: GPUSpatialContext;

  constructor(inputProps: GPUCoverageDissolveProps) {
    const capturedProps = Object.freeze({
      ...captureConstructionFields(inputProps, [
        'id',
        'positions',
        'ringOffsets',
        'polygonOffsets',
        'featureOffsets',
        'labels',
        'labelsComplete',
        'snapGridSize',
        'vertexTolerance',
        'splitTouchingRings',
        'output'
      ]),
      spatialContext:
        inputProps.spatialContext && snapshotConstructionSpatialContext(inputProps.spatialContext),
      output: Object.freeze({
        ...captureConstructionFields(inputProps.output, [
          'positions',
          'ringOffsets',
          'ringAreas',
          'ringIsHole',
          'ringShells',
          'ringGroups',
          'segmentRings',
          'segmentVertices',
          'segmentFlags',
          'polygons',
          'status'
        ]),
        status: captureConstructionFields(inputProps.output.status, [
          'count',
          'overflow',
          'requiredCount',
          'candidateOverflow',
          'complete',
          'polygonCount',
          'openSegmentCount',
          'touchingSegmentCount',
          'boundarySegmentCount',
          'uncertainCount',
          'labelsComplete'
        ]),
        polygons:
          inputProps.output.polygons &&
          captureConstructionFields(inputProps.output.polygons, [
            'kind',
            'positions',
            'ringOffsets',
            'polygonOffsets',
            'featureOffsets',
            'shellGroups'
          ])
      })
    });
    const id = capturedProps.id ?? 'coverage-dissolve';
    this.id = id;
    const props = Object.freeze({
      ...capturedProps,
      snapGridSize: resolveCoverageSnapGridSize(id, capturedProps)
    });
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext);
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    if (props.positions.length < 1 || props.positions.length >= 2 ** 30) {
      throw new Error(`${id} positions must hold between 1 and 2^30 - 1 vertices`);
    }
    validateAnalysisIndexView(props.ringOffsets, `${id} ringOffsets`);
    validateAnalysisIndexView(props.polygonOffsets, `${id} polygonOffsets`);
    validateAnalysisIndexView(props.featureOffsets, `${id} featureOffsets`);
    for (const [name, view] of [
      ['ringOffsets', props.ringOffsets],
      ['polygonOffsets', props.polygonOffsets],
      ['featureOffsets', props.featureOffsets]
    ] as const) {
      if (view.length < 2) {
        throw new Error(`${id} ${name} must hold at least two entries`);
      }
    }
    validateAnalysisIndexView(props.labels, `${id} labels`);
    if (props.labels.length !== props.featureOffsets.length - 1) {
      throw new Error(`${id} labels length must equal the feature count`);
    }
    if (props.vertexTolerance !== undefined && !(props.vertexTolerance > 0)) {
      throw new Error(`${id} vertexTolerance must be positive`);
    }
    if (props.vertexTolerance !== undefined) {
      validateFiniteNumber(id, 'vertexTolerance', props.vertexTolerance, 0);
      validateRequirement(
        id,
        Math.fround(props.vertexTolerance) > 0,
        'vertexTolerance must remain positive after float32 conversion'
      );
    }
    for (const [name, scalar] of [
      ['labelsComplete', props.labelsComplete],
      ['output.status.labelsComplete', props.output.status.labelsComplete]
    ] as const) {
      if (scalar) {
        validateAnalysisIndexView(scalar, `${id} ${name}`);
        validateRequirement(
          id,
          scalar.length >= 1,
          `${name} must hold one uint32 row; received ${scalar.length}`
        );
      }
    }
    validateRequirement(
      id,
      !props.labelsComplete || Boolean(props.output.status.labelsComplete),
      'labelsComplete requires output.status.labelsComplete so solver provenance remains readable'
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      [props.output.status.complete],
      [props.output.status.uncertainCount]
    );
    const {boundarySegmentCount, uncertainCount, ringOutput} = splitDissolveOutput(props.output);
    validateRingOutputDispatches(id, ringOutput, false);
    for (const [name, scalar] of [
      ['boundarySegmentCount', boundarySegmentCount],
      ['uncertainCount', uncertainCount]
    ] as const) {
      if (scalar) {
        validateAnalysisIndexView(scalar, `${id} output.status.${name}`);
        if (scalar.length < 1) {
          throw new Error(`${id} output.status.${name} must hold one uint32`);
        }
      }
    }
    validateSinglePackedView(ringOutput.positions, ['float32x2'], `${id} output.positions`);
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        ringOutput.ringOffsets,
        ringOutput.positions,
        ringOutput.ringAreas,
        ringOutput.ringIsHole,
        ringOutput.ringShells,
        ringOutput.ringGroups,
        ringOutput.polygons?.positions,
        ringOutput.polygons?.ringOffsets,
        ringOutput.polygons?.polygonOffsets,
        ringOutput.polygons?.featureOffsets,
        ringOutput.polygons?.shellGroups,
        ringOutput.status.count,
        ringOutput.status.overflow,
        ringOutput.status.requiredCount,
        ringOutput.status.candidateOverflow,
        ringOutput.status.complete,
        ringOutput.status.polygonCount,
        ringOutput.status.openSegmentCount,
        ringOutput.status.touchingSegmentCount,
        boundarySegmentCount,
        uncertainCount,
        props.output.status.labelsComplete
      ],
      [
        props.positions,
        props.ringOffsets,
        props.polygonOffsets,
        props.featureOffsets,
        props.labels,
        props.labelsComplete
      ]
    );
    validateGeographicDistributionViews(
      id,
      {},
      Object.fromEntries(
        [
          ...getGraphOutputViews(props.output),
          ...(ringOutput.polygons ? getGraphOutputViews(ringOutput.polygons) : [])
        ].map((view, index) => [`output.${index}`, view])
      ),
      []
    );
  }

  /** Returns the dissolve nodes in dependency order, ending with the ring assembly. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {positions, ringOffsets, polygonOffsets, featureOffsets, labels: featureLabels} = props;
    const outputComplete = props.output.status.complete;
    const {boundarySegmentCount, uncertainCount, ringOutput} = splitDissolveOutput(props.output);
    validateGraphViewsBelongToGraph(id, graph, [
      positions,
      ringOffsets,
      polygonOffsets,
      featureOffsets,
      featureLabels,
      props.labelsComplete,
      boundarySegmentCount,
      uncertainCount
    ]);
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(
        [
          positions,
          ringOffsets,
          polygonOffsets,
          featureOffsets,
          featureLabels,
          props.labelsComplete,
          ...getGraphOutputViews(props.output),
          ...(ringOutput.polygons ? getGraphOutputViews(ringOutput.polygons) : [])
        ].map((view, index) => [`binding.${index}`, view])
      )
    );
    // Endpoint planes dominate vertex sort, scans and the nested assembly's scalar planes.
    for (const [name, bytes] of [
      ['dissolve endpoint scratch', positions.length * 16],
      ['dissolve polygon labels scratch', (polygonOffsets.length - 1) * 4],
      ['dissolve ring orientation scratch', (ringOffsets.length - 1) * 4],
      ['assembly ring counters scratch', 24],
      [
        'assembly frame partials scratch',
        Math.min(256, Math.max(1, Math.ceil(positions.length / 4096))) * 16
      ]
    ] as [string, number][])
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        Math.max(bytes, 4),
        'reduce vertex or ring capacity'
      );
    if (ringOutput.ringShells || ringOutput.polygons) {
      getRingShellScratchPlan(
        graph.device,
        id,
        positions.length,
        ringOutput.ringOffsets.length - 1,
        ringOutput.positions.length,
        {
          records: 'assembly shell records scratch',
          bounds: 'assembly shell bounds scratch',
          hierarchy: 'assembly shell hierarchy scratch'
        }
      );
    }
    const vertexCount = positions.length;
    const ringCount = ringOffsets.length - 1;
    const polygonCount = polygonOffsets.length - 1;
    const featureCount = featureOffsets.length - 1;
    const snapTolerance = props.snapGridSize ?? 0;
    const view = (name: string, length: number) =>
      createTransientView(graph, `${id}-${name}`, 'uint32', length);

    // Label of every polygon (part) from its feature: adjacency is decided per polygon, so parts of
    // one feature that share an edge still dissolve.
    const labels = view('polygon-labels', polygonCount);
    const ringFlip = view('ring-flip', ringCount);
    const vertexHigh = view('vertex-high', vertexCount);
    const vertexLow = view('vertex-low', vertexCount);
    const vertexPolygon = view('vertex-polygon', vertexCount);
    const vertexNext = view('vertex-next', vertexCount);

    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-polygon-labels`,
        operation: OPERATION,
        variant: 'polygon-labels',
        bindings: [
          {name: 'featureOffsets', view: featureOffsets, type: 'u32', access: 'read'},
          {name: 'featureLabels', view: featureLabels, type: 'u32', access: 'read'},
          {name: 'polygonLabels', view: labels, type: 'u32', access: 'read_write'}
        ],
        invocationCount: polygonCount,
        declarations: `const FEATURE_COUNT: u32 = ${featureCount}u;`,
        body: `var feature = 0u;
  var high = FEATURE_COUNT;
  while (feature + 1u < high) {
    let middle = (feature + high) / 2u;
    if (featureOffsets[featureOffsetsOffset + middle] <= index) {
      feature = middle;
    } else {
      high = middle;
    }
  }
  polygonLabels[polygonLabelsOffset + index] = featureLabels[featureLabelsOffset + feature];`
      }),
      createRingOrientationNode<Parameters>(graph, {
        id: `${id}-ring-orientation`,
        operation: OPERATION,
        positions,
        ringOffsets,
        polygonOffsets,
        ringFlip
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-vertex-topology`,
        operation: OPERATION,
        variant: 'vertex-topology',
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'ringOffsets', view: ringOffsets, type: 'u32', access: 'read'},
          {name: 'polygonOffsets', view: polygonOffsets, type: 'u32', access: 'read'},
          {name: 'ringFlip', view: ringFlip, type: 'u32', access: 'read'},
          {name: 'vertexHigh', view: vertexHigh, type: 'u32', access: 'read_write'},
          {name: 'vertexLow', view: vertexLow, type: 'u32', access: 'read_write'},
          {name: 'vertexPolygon', view: vertexPolygon, type: 'u32', access: 'read_write'},
          {name: 'vertexNext', view: vertexNext, type: 'u32', access: 'read_write'}
        ],
        invocationCount: vertexCount,
        declarations: `const RING_COUNT: u32 = ${ringCount}u;
const POLYGON_COUNT: u32 = ${polygonCount}u;

${IS_FINITE_FLOAT_WGSL}
${getCoverageSnapKeyWGSL(snapTolerance, ringCount)}`,
        body: `var ring = 0u;
  var high = RING_COUNT;
  while (ring + 1u < high) {
    let middle = (ring + high) / 2u;
    if (ringOffsets[ringOffsetsOffset + middle] <= index) {
      ring = middle;
    } else {
      high = middle;
    }
  }
  var polygon = 0u;
  high = POLYGON_COUNT;
  while (polygon + 1u < high) {
    let middle = (polygon + high) / 2u;
    if (polygonOffsets[polygonOffsetsOffset + middle] <= ring) {
      polygon = middle;
    } else {
      high = middle;
    }
  }
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let ringBegin = ringOffsets[ringOffsetsOffset + ring];
  let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
  let inRing = index >= ringBegin && index < ringEnd &&
    ring >= polygonOffsets[polygonOffsetsOffset] && ring < polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT] &&
    ring < polygonOffsets[polygonOffsetsOffset + polygon + 1u];
  let valid = inRing && isFiniteFloat(x) && isFiniteFloat(y);
  let snapOrigin = getSnapOrigin();
  vertexHigh[vertexHighOffset + index] = select(${INVALID}, quantise(x, snapOrigin.x), valid);
  vertexLow[vertexLowOffset + index] = select(${INVALID}, quantise(y, snapOrigin.y), valid);
  vertexPolygon[vertexPolygonOffset + index] = select(${INVALID}, polygon, valid);
  let next = select(index + 1u, ringBegin, index + 1u == ringEnd);
  vertexNext[vertexNextOffset + index] = next | select(0u, ${FLIP_BIT}, ringFlip[ringFlipOffset + ring] != 0u);`
      })
    ];

    // Dense point IDs, and the canonical (lowest-index) coordinates of every point.
    const vertexSort = getKeyPairSortNodes(
      graph,
      `${id}-vertex`,
      OPERATION,
      vertexCount,
      vertexHigh,
      vertexLow
    );
    const vertexGroups = getKeyGroupNodes(
      graph,
      `${id}-vertex`,
      OPERATION,
      vertexCount,
      vertexHigh,
      vertexLow,
      vertexSort.sortedItems
    );
    const pointIds = view('point-ids', vertexCount);
    const canonicalPositions = createTransientView(
      graph,
      `${id}-canonical-positions`,
      'float32x2',
      vertexCount
    );
    const edgeHigh = view('edge-high', vertexCount);
    const edgeLow = view('edge-low', vertexCount);
    nodes.push(
      ...vertexSort.nodes,
      ...vertexGroups.nodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-point-ids`,
        operation: OPERATION,
        variant: 'point-ids',
        bindings: [
          {name: 'sortedItems', view: vertexSort.sortedItems, type: 'u32', access: 'read'},
          {name: 'groupIndex', view: vertexGroups.groupIndex, type: 'u32', access: 'read'},
          {name: 'groupStarts', view: vertexGroups.groupStarts, type: 'u32', access: 'read'},
          {name: 'vertexPolygon', view: vertexPolygon, type: 'u32', access: 'read'},
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'pointIds', view: pointIds, type: 'u32', access: 'read_write'},
          {name: 'canonicalPositions', view: canonicalPositions, type: 'f32', access: 'read_write'}
        ],
        invocationCount: vertexCount,
        body: `let vertex = sortedItems[sortedItemsOffset + index];
  let groupId = groupIndex[groupIndexOffset + index] - 1u;
  let valid = vertexPolygon[vertexPolygonOffset + vertex] != ${INVALID};
  let canonical = sortedItems[sortedItemsOffset + groupStarts[groupStartsOffset + groupId]];
  pointIds[pointIdsOffset + vertex] = select(${INVALID}, groupId, valid);
  let source = select(vertex, canonical, valid);
  canonicalPositions[canonicalPositionsOffset + vertex * 2u] = positions[positionsOffset + source * 2u];
  canonicalPositions[canonicalPositionsOffset + vertex * 2u + 1u] = positions[positionsOffset + source * 2u + 1u];`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-edge-keys`,
        operation: OPERATION,
        variant: 'edge-keys',
        bindings: [
          {name: 'vertexPolygon', view: vertexPolygon, type: 'u32', access: 'read'},
          {name: 'vertexNext', view: vertexNext, type: 'u32', access: 'read'},
          {name: 'pointIds', view: pointIds, type: 'u32', access: 'read'},
          {name: 'edgeHigh', view: edgeHigh, type: 'u32', access: 'read_write'},
          {name: 'edgeLow', view: edgeLow, type: 'u32', access: 'read_write'}
        ],
        invocationCount: vertexCount,
        body: `let first = pointIds[pointIdsOffset + index];
  let second = pointIds[pointIdsOffset + (vertexNext[vertexNextOffset + index] & 0x7fffffffu)];
  let valid = first != ${INVALID} && second != ${INVALID} && first != second &&
    vertexPolygon[vertexPolygonOffset + index] != ${INVALID};
  edgeHigh[edgeHighOffset + index] = select(${INVALID}, min(first, second), valid);
  edgeLow[edgeLowOffset + index] = select(${INVALID}, max(first, second), valid);`
      })
    );
    // Edge keys are dense point ids below `vertexCount`, so the radix passes need only
    // log2(vertexCount) bits per half instead of 32.
    const edgeSort = getBoundedKeyPairSortNodes(
      graph,
      `${id}-edge`,
      OPERATION,
      vertexCount,
      edgeHigh,
      edgeLow,
      {lowKeyLimit: vertexCount, highKeyLimit: vertexCount}
    );
    const edgeGroups = getKeyGroupNodes(
      graph,
      `${id}-edge`,
      OPERATION,
      vertexCount,
      edgeHigh,
      edgeLow,
      edgeSort.sortedItems
    );
    nodes.push(...edgeSort.nodes, ...edgeGroups.nodes);

    // Keep an edge unless another polygon with the same label holds the same edge.
    const keepFlag = view('keep-flag', vertexCount);
    const keepRank = view('keep-rank', vertexCount);
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-edge-keep`,
        operation: OPERATION,
        variant: 'edge-keep',
        bindings: [
          {name: 'sortedItems', view: edgeSort.sortedItems, type: 'u32', access: 'read'},
          {name: 'edgeHigh', view: edgeHigh, type: 'u32', access: 'read'},
          {name: 'vertexPolygon', view: vertexPolygon, type: 'u32', access: 'read'},
          {name: 'groupIndex', view: edgeGroups.groupIndex, type: 'u32', access: 'read'},
          {name: 'groupStarts', view: edgeGroups.groupStarts, type: 'u32', access: 'read'},
          {name: 'labels', view: labels, type: 'u32', access: 'read'},
          {name: 'keepFlag', view: keepFlag, type: 'u32', access: 'read_write'}
        ],
        invocationCount: vertexCount,
        body: `let item = sortedItems[sortedItemsOffset + index];
  let polygon = vertexPolygon[vertexPolygonOffset + item];
  var keep = polygon != ${INVALID} && edgeHigh[edgeHighOffset + item] != ${INVALID};
  if (keep) {
    let label = labels[labelsOffset + polygon];
    let groupId = groupIndex[groupIndexOffset + index] - 1u;
    let end = groupStarts[groupStartsOffset + groupId + 1u];
    for (var other = groupStarts[groupStartsOffset + groupId]; other < end; other++) {
      let otherPolygon = vertexPolygon[vertexPolygonOffset + sortedItems[sortedItemsOffset + other]];
      if (otherPolygon != ${INVALID} && otherPolygon != polygon && labels[labelsOffset + otherPolygon] == label) {
        keep = false;
      }
    }
  }
  keepFlag[keepFlagOffset + item] = select(0u, 1u, keep);`
      }),
      ...new GPUScan({
        id: `${id}-keep-scan`,
        input: keepFlag,
        output: keepRank,
        mode: 'exclusive'
      }).getCommandNodes(graph)
    );

    // Directed, canonical, interior-left segments with their label, then compaction.
    const segmentsFull = createTransientView(
      graph,
      `${id}-segments-full`,
      'float32x4',
      vertexCount
    );
    const groupsFull = view('groups-full', vertexCount);
    const segments = createTransientView(graph, `${id}-segments`, 'float32x4', vertexCount);
    const segmentGroups = view('segment-groups', vertexCount);
    // Ring assembly reads this count while writing caller outputs. Keep the reader private so
    // a packed boundarySegmentCount cannot mix read-only and writable uses of one physical buffer.
    const segmentCount = view('segment-count', 1);
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-segment-endpoints`,
        operation: OPERATION,
        variant: 'segment-endpoints',
        bindings: [
          {name: 'canonicalPositions', view: canonicalPositions, type: 'f32', access: 'read'},
          {name: 'vertexNext', view: vertexNext, type: 'u32', access: 'read'},
          {name: 'vertexPolygon', view: vertexPolygon, type: 'u32', access: 'read'},
          {name: 'labels', view: labels, type: 'u32', access: 'read'},
          {name: 'segmentsFull', view: segmentsFull, type: 'f32', access: 'read_write'},
          {name: 'groupsFull', view: groupsFull, type: 'u32', access: 'read_write'}
        ],
        invocationCount: vertexCount,
        body: `let entry = vertexNext[vertexNextOffset + index];
  let next = entry & 0x7fffffffu;
  let flip = (entry & ${FLIP_BIT}) != 0u;
  let startVertex = select(index, next, flip);
  let endVertex = select(next, index, flip);
  segmentsFull[segmentsFullOffset + index * 4u] = canonicalPositions[canonicalPositionsOffset + startVertex * 2u];
  segmentsFull[segmentsFullOffset + index * 4u + 1u] = canonicalPositions[canonicalPositionsOffset + startVertex * 2u + 1u];
  segmentsFull[segmentsFullOffset + index * 4u + 2u] = canonicalPositions[canonicalPositionsOffset + endVertex * 2u];
  segmentsFull[segmentsFullOffset + index * 4u + 3u] = canonicalPositions[canonicalPositionsOffset + endVertex * 2u + 1u];
  let polygon = vertexPolygon[vertexPolygonOffset + index];
  groupsFull[groupsFullOffset + index] = select(0u, labels[labelsOffset + polygon], polygon != ${INVALID});`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-compact`,
        operation: OPERATION,
        variant: 'compact',
        bindings: [
          {name: 'segmentsFull', view: segmentsFull, type: 'f32', access: 'read'},
          {name: 'groupsFull', view: groupsFull, type: 'u32', access: 'read'},
          {name: 'keepFlag', view: keepFlag, type: 'u32', access: 'read'},
          {name: 'keepRank', view: keepRank, type: 'u32', access: 'read'},
          {name: 'segments', view: segments, type: 'f32', access: 'read_write'},
          {name: 'segmentGroups', view: segmentGroups, type: 'u32', access: 'read_write'},
          {name: 'segmentCount', view: segmentCount, type: 'u32', access: 'read_write'}
        ],
        invocationCount: vertexCount,
        declarations: `const VERTEX_COUNT: u32 = ${vertexCount}u;`,
        body: `let flag = keepFlag[keepFlagOffset + index];
  let rank = keepRank[keepRankOffset + index];
  if (flag != 0u) {
    for (var component = 0u; component < 4u; component++) {
      segments[segmentsOffset + rank * 4u + component] = segmentsFull[segmentsFullOffset + index * 4u + component];
    }
    segmentGroups[segmentGroupsOffset + rank] = groupsFull[groupsFullOffset + index];
  }
  if (index == VERTEX_COUNT - 1u) {
    segmentCount[segmentCountOffset] = rank + flag;
  }`
      })
    );

    if (boundarySegmentCount)
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-boundary-count`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [
            {name: 'countIn', view: segmentCount, type: 'u32', access: 'read'},
            {name: 'countOut', view: boundarySegmentCount, type: 'u32', access: 'read_write'}
          ],
          body: 'countOut[countOutOffset] = countIn[countInOffset];'
        })
      );
    const vertexTolerance =
      props.vertexTolerance ??
      (snapTolerance > 0 ? snapTolerance / 4 : DEFAULT_SNAPPED_VERTEX_TOLERANCE);
    nodes.push(
      ...new GPUSegmentRingAssembly({
        id: `${id}-assembly`,
        endpoints: segments,
        count: segmentCount,
        groups: segmentGroups,
        vertexTolerance,
        interiorSide: 'left',
        spatialContext: this.spatialContext,
        splitTouchingRings: props.splitTouchingRings,
        output: ringOutput
      }).getCommandNodes(graph)
    );
    const snapUncertainCount =
      uncertainCount ?? (outputComplete ? view('snap-uncertain-count', 1) : undefined);
    // A snap key that left its exact range may have merged distinct vertices. That is a vertex
    // identity that could not be certified, not a dropped row: it has its own count.
    if (snapUncertainCount) {
      nodes.push(
        ...createCoverageSnapRangeNodes<Parameters>(graph, {
          id: `${id}-snap-range`,
          operation: OPERATION,
          positions,
          ringOffsets,
          snapTolerance,
          uncertainCount: snapUncertainCount
        })
      );
    }
    if (outputComplete && snapUncertainCount) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-snap-completeness`,
          operation: OPERATION,
          variant: 'snap-completeness',
          invocationCount: 1,
          bindings: [
            {name: 'complete', view: outputComplete, type: 'u32', access: 'read_write'},
            {name: 'uncertain', view: snapUncertainCount, type: 'u32', access: 'read'}
          ],
          body: 'if (uncertain[uncertainOffset] != 0u) { complete[completeOffset] = 0u; }'
        })
      );
    }
    if (props.output.status.labelsComplete) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-labels-complete`,
          operation: OPERATION,
          variant: props.labelsComplete ? 'labels-complete-copy' : 'labels-complete-default',
          invocationCount: 1,
          bindings: [
            ...(props.labelsComplete
              ? [
                  {
                    name: 'inputComplete',
                    view: props.labelsComplete,
                    type: 'u32' as const,
                    access: 'read' as const
                  }
                ]
              : []),
            {
              name: 'outputComplete',
              view: props.output.status.labelsComplete,
              type: 'u32',
              access: 'read_write'
            }
          ],
          body: `outputComplete[outputCompleteOffset] = ${props.labelsComplete ? 'select(0u, 1u, inputComplete[inputCompleteOffset] != 0u)' : '1u'};`
        })
      );
    }
    return nodes;
  }
}
