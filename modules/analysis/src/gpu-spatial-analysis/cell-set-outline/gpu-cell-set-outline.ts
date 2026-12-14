// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveCountedCellSource,
  getCountedCellSourceLossNodes,
  validateCountedCellSourceLossBindings,
  type GPUCellSourceInput
} from '../cell-aggregation/counted-cell-source';
import {snapshotCellConstruction} from '../cell-indexing/cell-construction-snapshot';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {dggs} from '@luma.gl/shaders';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {getUint64LowerBoundShaderModule} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  createPublishNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateCellDispatchBindings,
  validateCellDispatchOutputs,
  validateCellReadWriteDispatch,
  getCellPackedFields
} from '../../analysis-core/graph-support/cell-dispatch-validation';
import type {GPUCellTopologyFamily} from '../cell-indexing/cell-index-families';
import {S2_GEOMETRY_WGSL} from '../cell-indexing/gpu-cell-geometry';
import {S2_NEIGHBORS_WGSL} from '../cell-topology/s2-neighbor-wgsl';
import {CELL_KEY_WGSL} from '../cell-aggregation/cell-keys';
import {H3_BOUNDARY_WGSL} from '../cell-indexing/h3-boundary-wgsl';
import {H3_NEIGHBOR_WGSL} from '../cell-topology/h3-neighbor-wgsl';
import {QUADBIN_TOPOLOGY_WGSL} from '../cell-topology/cell-topology-wgsl';
import {
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  type GPUSpatialContext,
  type GPUSpatialEdgeModel
} from '../../analysis-core/contracts/spatial-context';
import {GPUSegmentRingAssembly} from '../../analysis-core/ring-assembly/index';
import {getRingShellScratchPlan} from '../../analysis-core/ring-assembly/ring-assembly-planning';
import type {
  GPUSegmentRingAssemblyInteriorSide,
  GPUSegmentRingAssemblyOutput
} from '../../analysis-core/ring-assembly/index';

const OPERATION = 'GPUCellSetOutline';
const CELL_OUTLINE_SEARCH_MODULE = getUint64LowerBoundShaderModule('cells', 'OutlineCells');
/** Candidate endpoint and output scalar indices use uint32 arithmetic. */
const MAXIMUM_OUTLINE_COMPONENT_COUNT = 0xffffffff;

/** Cell families {@link GPUCellSetOutline} supports. */
export type GPUCellSetOutlineFamily = GPUCellTopologyFamily;

/**
 * Most boundary edges one cell contributes: 10 for H3 (a hexagon has 6, a cell that crosses an
 * icosahedron edge up to 10 with distortion vertices) and 4 for Quadbin.
 */
export const GPU_CELL_SET_OUTLINE_MAXIMUM_EDGES: Readonly<Record<GPUCellSetOutlineFamily, number>> =
  {h3: 10, quadbin: 4, s2: 4};

/**
 * Caller-owned, capacity-bounded boundary segments of {@link GPUCellSetOutline}.
 *
 * All columns share one capacity (`rows.length`). Segments are ordered by input row, then by edge
 * index, so the order is deterministic and follows the cell order of the input.
 */
export type GPUCellSetOutlineOutput = {
  /** Input row of the cell that owns each segment. Doubles as the compact ID column. */
  rows: GraphDataView<'uint32'>;
  /** Owning cell key per segment as little-endian `(low, high)` words. */
  cells: GraphDataView<'uint32x2'>;
  /**
   * Edge index within the owning cell's boundary: the segment runs from boundary vertex `e` to
   * vertex `e + 1`. Quadbin: 0 north, 1 east, 2 south, 3 west. H3: the `e`-th edge of
   * `cellToBoundary`, so distortion vertices split an edge in two segments. S2 uses the clockwise
   * (00, 01, 11, 10) face-corner order of GPUCellGeometry.
   */
  edgeIndices: GraphDataView<'uint32'>;
  /** Segment endpoints `(lng0, lat0, lng1, lat1)` in degrees. */
  endpoints: GraphDataView<'float32x4'>;
  /** Optional group label of the owning cell (when `groups` is an input). */
  groups?: GraphDataView<'uint32'>;
  /** Status scalars. */
  status: {
    /** One-row scalar receiving `min(requiredCount, capacity)`. */
    count: GraphDataView<'uint32'>;
    /** One-row scalar receiving 1 when more segments existed than the capacity. */
    overflow: GraphDataView<'uint32'>;
    /** Source cells were lost before this operation; requiredCount sizes only the retained input. */
    candidateOverflow?: GraphDataView<'uint32'>;
    /** Optional one-row scalar receiving the unclamped segment count for the retained input.
     * This can exceed or fall below the requirement for the complete source cell set. */
    requiredCount?: GraphDataView<'uint32'>;
  };
};

/**
 * Bare-cell properties for {@link GPUCellSetOutline}; this legacy type retains required cells.
 * Use {@link GPUCellSetOutlineInput} to annotate either constructor form.
 *
 * Per-frame (no recompile): the contents of `cells`, `count` and `groups`. Compile-time: `family`,
 * view lengths, and which optional views exist. Pass `source: {cells, status}` for a bounded
 * producer: `status` contains count, overflow and optional candidateOverflow. Either source flag
 * sets output.status.candidateOverflow; without that optional output the segment count is
 * suppressed to zero. Local overflow/requiredCount still describe the retained input prefix.
 * Nested rings are suppressed on either source loss or local segment overflow, and recover on
 * the next complete submission.
 */
export type GPUCellSetOutlineProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'cell-set-outline'`. */
  id?: string;
  /** Cell family. S2 rows must be at one level; neighbors use exact integer face transitions. */
  family: GPUCellSetOutlineFamily;
  /**
   * Cell keys as little-endian `(low, high)` words, sorted ascending by the 64-bit key with
   * distinct entries, for example the `cells` column of a `GPUCellAggregation` table. Membership
   * is a binary search, so unsorted input gives wrong results. Invalid keys never emit and never
   * match as neighbors.
   */
  cells: GraphDataView<'uint32x2'>;
  /** Optional one-row count of valid rows in `cells`. Defaults to every row. */
  count?: GraphDataView<'uint32'>;
  /** Counted source alternative to cells/count; the constructor accepts source alone. */
  source?: GPUCellSourceInput['source'];
  /**
   * Optional group label per row. An edge is then emitted when the neighbor is absent or has a
   * different label, which yields the region borders between groups (an edge between two groups
   * is emitted once from each side, tagged with that side's group in `output.groups`).
   */
  groups?: GraphDataView<'uint32'>;
  /** Caller-owned output. */
  output: GPUCellSetOutlineOutput;
  /**
   * Optional ring assembly of the emitted segments (`GPUSegmentRingAssembly` composed after the
   * outline): closed rings in GeoArrow-style offsets plus positions, with shell and hole
   * classification. `output.status.count` and `output.endpoints` (and `output.groups` when present) are the
   * assembly's inputs when the outline fits. Any outline overflow suppresses nested rings until
   * a complete outline is available again. The interior side is set from the family; `normalizeWinding` makes shells
   * counter-clockwise for every family.
   */
  rings?: GPUCellSetOutlineRings;
};

/** Constructor declaration accepting either bare cells/count or a counted source. */
export type GPUCellSetOutlineInput = Omit<GPUCellSetOutlineProps, 'cells' | 'count' | 'source'> &
  GPUCellSourceInput;

/**
 * Default ring vertex tolerance of {@link GPUCellSetOutline}, in degrees: a named preset (the ring
 * assembly itself defaults to f32 ulps of the extent) sized between the f32 round-off of decoded
 * cell vertices and the shortest cell edge at H3 resolution 12 / Quadbin zoom 22.
 */
export const GPU_CELL_SET_OUTLINE_VERTEX_TOLERANCE = 5e-5;

/** Ring assembly options of {@link GPUCellSetOutlineProps.rings}. */
export type GPUCellSetOutlineRings = {
  /**
   * Vertex matching distance in degrees. Defaults to
   * {@link GPU_CELL_SET_OUTLINE_VERTEX_TOLERANCE} (5e-5), which is below
   * the shortest cell edge up to H3 resolution 12 (about 8e-5 degrees) and Quadbin zoom 22, and
   * above the f32 round-off of the shared boundary vertices (a few ulps of 180, about 1.5e-5 each).
   * Finer cells have edges shorter than the default, so neighbouring vertices would merge: pass a
   * tolerance of about a quarter of the shortest edge. From H3 resolution 14 or Quadbin zoom 25 on,
   * the edges are as short as the f32 spacing of longitudes near 180 degrees, so the f32 vertices
   * themselves are not distinct and outlines of such cells are not supported.
   */
  vertexTolerance?: number;
  /** Orient rings of every family: shells counter-clockwise, holes clockwise. Default false. */
  normalizeWinding?: boolean;
  /** Caller-owned ring output. */
  output: GPUSegmentRingAssemblyOutput;
};

/**
 * Boundary edges of a set of H3, S2 or Quadbin cells, the `cellsToMultiPolygon` outline without ring
 * assembly.
 *
 * One thread per cell decodes the cell boundary, finds the neighbor across each edge, looks it up
 * in the sorted cell set with a binary search and keeps the edges whose neighbor is absent (or
 * belongs to another group). Each cell records its kept edges as a bitmask, an inclusive scan over
 * the per-cell kept counts gives every cell its output offset, and the cell's thread writes its own
 * edges, so the output has no atomics and is ordered by (row, edge index). The scan covers one entry
 * per cell, not one per candidate edge slot.
 *
 * The neighbor across an H3 edge is the neighbor (H3 neighbor stepping, exact across faces and
 * pentagons) whose center is nearest the edge midpoint on the sphere (squared chord length between
 * unit vectors, so the rule holds near the poles and on coarse cells). Quadbin edges map to tiles directly: columns wrap across the antimeridian,
 * rows beyond the poles are absent, so the map edge is an outline edge. Boundary vertices come from
 * the same f32 decoders as `GPUCellGeometry`, so segment endpoints are f32 accurate and shared
 * endpoints of neighboring cells agree to within f32 round-off. H3 cells that straddle the
 * antimeridian keep `cellToBoundary` longitudes, so segments may span more than 180 degrees of
 * longitude there. Nothing is submitted or read back.
 *
 * Draw `output.endpoints` as line segments (`output.status.count` rows), or set `rings` to chain them into closed
 * rings (`GPUSegmentRingAssembly`).
 *
 * Consumes H3, S2 or Quadbin cell keys, so it takes no `spatialContext`. Its output segments are
 * longitude/latitude degrees, with great-circle edges for H3/S2 and linear edges for Quadbin,
 * declared by `edgeModel` and `outputSpatialContext`. Prepare global or antimeridian-crossing
 * rings with `GPULonLatPolygonPreparation` before linear consumers. The cells are not positions,
 * so there is nothing to validate or project.
 */
export class GPUCellSetOutline implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUCellSetOutlineProps;
  /** Candidate edge slots per cell: {@link GPU_CELL_SET_OUTLINE_MAXIMUM_EDGES} for the family. */
  readonly edgeSlots: number;
  /** Boundary edges: great-circle arcs for H3/S2; linear in degrees for Quadbin. */
  readonly edgeModel: GPUSpatialEdgeModel;
  /** Longitude/latitude context of output segments and rings, including the family's edge model. */
  readonly outputSpatialContext: GPUSpatialContext;
  /**
   * Side of each emitted segment that is inside the cell set: H3 boundaries run counter-clockwise
   * (`'left'`), Quadbin edges run clockwise (`'right'`).
   */
  readonly interiorSide: GPUSegmentRingAssemblyInteriorSide;

  private readonly ringAssembly?: GPUSegmentRingAssembly;

  constructor(inputProps: GPUCellSetOutlineInput) {
    const captured = snapshotCellConstruction(inputProps, [
      'id',
      'family',
      'cells',
      'count',
      'source',
      'groups',
      [
        'output',
        [
          'rows',
          'cells',
          'edgeIndices',
          'endpoints',
          'groups',
          ['status', ['count', 'requiredCount', 'overflow', 'candidateOverflow']]
        ]
      ],
      [
        'rings',
        [
          'vertexTolerance',
          'normalizeWinding',
          [
            'output',
            [
              'positions',
              'ringOffsets',
              'ringAreas',
              'ringIsHole',
              'ringShells',
              'ringGroups',
              'segmentRings',
              'segmentVertices',
              'segmentFlags',
              [
                'polygons',
                [
                  'kind',
                  'positions',
                  'ringOffsets',
                  'polygonOffsets',
                  'featureOffsets',
                  'shellGroups'
                ]
              ],
              [
                'status',
                [
                  'count',
                  'requiredCount',
                  'overflow',
                  'openSegmentCount',
                  'touchingSegmentCount',
                  'candidateOverflow',
                  'complete',
                  'polygonCount'
                ]
              ]
            ]
          ]
        ]
      ]
    ]);
    const props = resolveCountedCellSource(captured.id ?? 'cell-set-outline', captured);
    this.id = props.id ?? 'cell-set-outline';
    const id = this.id;
    if (!['h3', 'quadbin', 's2'].includes(props.family)) {
      throw new Error(`${id} family must be 'h3', 'quadbin' or 's2'`);
    }
    this.edgeSlots = GPU_CELL_SET_OUTLINE_MAXIMUM_EDGES[props.family];
    this.edgeModel = props.family === 'quadbin' ? 'linear' : 'great-circle';
    this.outputSpatialContext = {
      ...GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
      edgeModel: this.edgeModel
    };
    this.interiorSide = props.family === 'h3' ? 'left' : 'right';
    const {output} = props;
    validateSinglePackedView(props.cells, ['uint32x2'], `${id} cells`);
    const rows = props.cells.length;
    if (rows < 1) {
      throw new Error(`${id} needs at least one cell row`);
    }
    validateCapacity(
      id,
      'cells.length times edgeSlots times endpoint components',
      rows * this.edgeSlots * 4,
      1,
      MAXIMUM_OUTLINE_COMPONENT_COUNT
    );
    for (const [name, view] of [
      ['count', props.count],
      ['source.status.overflow', props.source?.status.overflow],
      ['source.status.candidateOverflow', props.source?.status.candidateOverflow],
      ['source.status.complete', props.source?.status.complete],
      ['output.status.candidateOverflow', output.status.candidateOverflow],
      ['output.status.count', output.status.count],
      ['output.status.overflow', output.status.overflow],
      ['output.status.requiredCount', output.status.requiredCount]
    ] as const) {
      if (view) {
        validateAnalysisIndexView(view, `${id} ${name}`);
        if (view.length < 1) {
          throw new Error(`${id} ${name} must contain one uint32 row`);
        }
      }
    }
    if (props.groups) {
      validateAnalysisIndexView(props.groups, `${id} groups`);
      if (props.groups.length !== rows) {
        throw new Error(`${id} groups length must equal the cell row count`);
      }
    }
    validateAnalysisIndexView(output.rows, `${id} output.rows`);
    const capacity = output.rows.length;
    if (capacity < 1) {
      throw new Error(`${id} output capacity must be at least 1`);
    }
    validateSinglePackedView(output.cells, ['uint32x2'], `${id} output.cells`);
    validateAnalysisIndexView(output.edgeIndices, `${id} output.edgeIndices`);
    validateSinglePackedView(output.endpoints, ['float32x4'], `${id} output.endpoints`);
    validateCapacity(
      id,
      'output capacity times endpoint components',
      capacity * 4,
      1,
      MAXIMUM_OUTLINE_COMPONENT_COUNT
    );
    for (const [name, length] of [
      ['cells', output.cells.length],
      ['edgeIndices', output.edgeIndices.length],
      ['endpoints', output.endpoints.length]
    ] as const) {
      if (length !== capacity) {
        throw new Error(`${id} output.${name} must have the same length as output.rows`);
      }
    }
    if (output.groups) {
      if (!props.groups) {
        throw new Error(`${id} output.groups needs the groups input`);
      }
      validateAnalysisIndexView(output.groups, `${id} output.groups`);
      if (output.groups.length !== capacity) {
        throw new Error(`${id} output.groups must have the same length as output.rows`);
      }
    }
    validateCellDispatchOutputs(
      id,
      {...getCellPackedFields(output), ...getCellPackedFields(props.rings?.output ?? {}, 'rings')},
      [
        {
          rows: output.rows,
          cells: output.cells,
          edgeIndices: output.edgeIndices,
          endpoints: output.endpoints
        },
        {
          count: output.status.count,
          overflow: output.status.overflow,
          requiredCount: output.status.requiredCount
        },
        {candidateOverflow: output.status.candidateOverflow}
      ]
    );
    // The optional group gather reads emitted row indices while writing the group column.
    validateCellReadWriteDispatch(id, {rows: output.rows}, {groups: output.groups});
    validateCountedCellSourceLossBindings(id, props.source, output.status);
    validateGraphOutputsDisjointFromInputs(id, getOutputViews(output), [
      props.cells,
      props.count,
      props.source?.status.overflow,
      props.source?.status.candidateOverflow,
      props.source?.status.complete,
      props.groups
    ]);
    this.ringAssembly = props.rings
      ? new GPUSegmentRingAssembly({
          id: `${id}-rings`,
          endpoints: output.endpoints,
          count: output.status.count,
          groups: output.groups,
          vertexTolerance: props.rings.vertexTolerance ?? GPU_CELL_SET_OUTLINE_VERTEX_TOLERANCE,
          normalizeWinding: props.rings.normalizeWinding,
          interiorSide: this.interiorSide,
          // Outline segments are longitude/latitude degrees: compare turns with cos(latitude).
          spatialContext: this.outputSpatialContext,
          output: props.rings.output
        })
      : undefined;
    // Ring assembly snapshots all nested output records, including polygon
    // layout and status views. Reuse that snapshot for every outline stage.
    this.props = Object.freeze({
      ...props,
      rings:
        props.rings &&
        Object.freeze({
          ...props.rings,
          output: this.ringAssembly!.props.output
        })
    });
  }

  /** Returns the edge classification, accept scan, write, total and publish nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, edgeSlots} = this;
    const {output, family} = props;
    const scratch: [string, number][] = [
      ['candidate endpoint scratch', props.cells.length * edgeSlots * 16],
      ['outline scan scratch', props.cells.length * 4],
      ['outline total scratch', 4]
    ];
    const rings = props.rings?.output;
    if (rings) {
      const ringCapacity = rings.ringOffsets.length - 1;
      scratch.push(
        ['ring input count', 4],
        ['ring input completeness', 4],
        ['ring segment sort scratch', 2 ** Math.ceil(Math.log2(output.rows.length)) * 4],
        ['ring counter scratch', 24],
        ['ring statistics scratch', ringCapacity * 4]
      );
    }
    validateCellDispatchBindings(
      graph,
      id,
      {
        cells: props.cells,
        count: props.count,
        sourceOverflow: props.source?.status.overflow,
        sourceCandidateOverflow: props.source?.status.candidateOverflow,
        sourceComplete: props.source?.status.complete,
        groups: props.groups,
        ...getCellPackedFields(output, 'output'),
        ...getCellPackedFields(props.rings?.output ?? {}, 'rings')
      },
      scratch
    );
    if (rings?.ringShells || rings?.polygons) {
      getRingShellScratchPlan(
        graph.device,
        id,
        output.endpoints.length,
        rings.ringOffsets.length - 1,
        rings.positions.length,
        {records: 'ring shell records', bounds: 'ring bounds', hierarchy: 'ring shell BVH'}
      );
    }
    validateGraphViewsBelongToGraph(id, graph, [
      props.cells,
      props.count,
      props.source?.status.overflow,
      props.source?.status.candidateOverflow,
      props.source?.status.complete,
      props.groups,
      ...getOutputViews(output)
    ]);
    const rows = props.cells.length;
    const slotCount = rows * edgeSlots;
    const capacity = output.rows.length;
    // One bitmask (bit `e` = edge `e` kept) and one kept-edge count per row, so the compaction scan
    // runs over `rows` entries instead of `rows * edgeSlots` (10x fewer for H3, 4x for Quadbin).
    const masks = createTransientView(graph, `${id}-masks`, 'uint32', rows);
    const flags = createTransientView(graph, `${id}-flags`, 'uint32', rows);
    const accepted = createTransientView(graph, `${id}-accepted`, 'uint32', rows);
    const candidateEndpoints = createTransientView(
      graph,
      `${id}-candidate-endpoints`,
      'float32x4',
      slotCount
    );
    const total = createTransientView(graph, `${id}-total`, 'uint32', 1);

    const classifyBindings: WGSLKernelBinding[] = [
      {name: 'cells', view: props.cells, type: 'u32', access: 'read'}
    ];
    if (props.count) {
      classifyBindings.push({name: 'rowCount', view: props.count, type: 'u32', access: 'read'});
    }
    if (props.groups) {
      classifyBindings.push({name: 'groups', view: props.groups, type: 'u32', access: 'read'});
    }
    classifyBindings.push(
      {name: 'masks', view: masks, type: 'u32', access: 'read_write'},
      {name: 'flags', view: flags, type: 'u32', access: 'read_write'},
      {name: 'candidateEndpoints', view: candidateEndpoints, type: 'f32', access: 'read_write'}
    );
    const isH3 = family === 'h3';
    const classify = createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-classify`,
      operation: OPERATION,
      variant: family,
      bindings: classifyBindings,
      invocationCount: rows,
      modules: [CELL_OUTLINE_SEARCH_MODULE],
      declarations: `const ROWS: u32 = ${rows}u;
const EDGE_SLOTS: u32 = ${edgeSlots}u;
const CELL_TOPOLOGY_K: u32 = 0u;
const CELL_TOPOLOGY_CAPACITY: u32 = 1u;
${dggs.source}
${CELL_KEY_WGSL}
${isH3 ? H3_NEIGHBOR_WGSL : ''}
${isH3 ? H3_BOUNDARY_WGSL : ''}
${QUADBIN_TOPOLOGY_WGSL}
${CLASSIFY_COMMON_WGSL.replace(
  'GROUP_TEST',
  props.groups
    ? 'return groups[groupsOffset + neighborRow] == groups[groupsOffset + row];'
    : 'return true;'
)}
${isH3 ? H3_CLASSIFY_WGSL : family === 's2' ? `${S2_GEOMETRY_WGSL}\n${S2_NEIGHBORS_WGSL}\n${S2_CLASSIFY_WGSL}` : QUADBIN_CLASSIFY_WGSL}`,
      body: `let validRows = ${props.count ? 'min(rowCount[rowCountOffset], ROWS)' : 'ROWS'};
  masks[masksOffset + index] = 0u;
  if (index < validRows) {
    outlineClassifyRow(index, validRows);
  }
  flags[flagsOffset + index] = countOneBits(masks[masksOffset + index]);`
    });

    const writeBindings: WGSLKernelBinding[] = [
      {name: 'accepted', view: accepted, type: 'u32', access: 'read'},
      {name: 'masks', view: masks, type: 'u32', access: 'read'},
      {name: 'candidateEndpoints', view: candidateEndpoints, type: 'f32', access: 'read'},
      {name: 'cells', view: props.cells, type: 'u32', access: 'read'},
      {name: 'outRows', view: output.rows, type: 'u32', access: 'read_write'},
      {name: 'outCells', view: output.cells, type: 'u32', access: 'read_write'},
      {name: 'outEdges', view: output.edgeIndices, type: 'u32', access: 'read_write'},
      {name: 'outEndpoints', view: output.endpoints, type: 'f32', access: 'read_write'}
    ];
    const write = createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-write`,
      operation: OPERATION,
      variant: 'write',
      bindings: writeBindings,
      invocationCount: rows,
      declarations: `const EDGE_SLOTS: u32 = ${edgeSlots}u;
const OUTPUT_CAPACITY: u32 = ${capacity}u;`,
      // One thread per row writes its kept edges at consecutive slots, in edge order.
      body: `let mask = masks[masksOffset + index];
  if (mask == 0u) { return; }
  var outputSlot = 0u;
  if (index > 0u) { outputSlot = accepted[acceptedOffset + index - 1u]; }
  for (var edge = 0u; edge < EDGE_SLOTS; edge++) {
    if ((mask & (1u << edge)) == 0u) { continue; }
    if (outputSlot < OUTPUT_CAPACITY) {
      let candidate = index * EDGE_SLOTS + edge;
      outRows[outRowsOffset + outputSlot] = index;
      outEdges[outEdgesOffset + outputSlot] = edge;
      outCells[outCellsOffset + 2u * outputSlot] = cells[cellsOffset + 2u * index];
      outCells[outCellsOffset + 2u * outputSlot + 1u] = cells[cellsOffset + 2u * index + 1u];
      for (var component = 0u; component < 4u; component++) {
        outEndpoints[outEndpointsOffset + 4u * outputSlot + component] =
          candidateEndpoints[candidateEndpointsOffset + 4u * candidate + component];
      }
    }
    outputSlot++;
  }`
    });
    // The group column is written by its own pass: with it the write kernel would bind nine
    // storage buffers, above the default WebGPU limit of eight.
    const writeGroups =
      output.groups && props.groups
        ? createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-write-groups`,
            operation: OPERATION,
            variant: 'write-groups',
            bindings: [
              {name: 'accepted', view: accepted, type: 'u32', access: 'read'},
              {name: 'masks', view: masks, type: 'u32', access: 'read'},
              {name: 'groups', view: props.groups, type: 'u32', access: 'read'},
              {name: 'outGroups', view: output.groups, type: 'u32', access: 'read_write'}
            ],
            invocationCount: rows,
            declarations: `const OUTPUT_CAPACITY: u32 = ${capacity}u;`,
            body: `let keptCount = countOneBits(masks[masksOffset + index]);
  if (keptCount == 0u) { return; }
  var outputSlot = 0u;
  if (index > 0u) { outputSlot = accepted[acceptedOffset + index - 1u]; }
  let group = groups[groupsOffset + index];
  for (var kept = 0u; kept < keptCount; kept++) {
    if (outputSlot + kept < OUTPUT_CAPACITY) {
      outGroups[outGroupsOffset + outputSlot + kept] = group;
    }
  }`
          })
        : null;

    const totalNode = createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-total`,
      operation: OPERATION,
      variant: 'total',
      bindings: [
        {name: 'accepted', view: accepted, type: 'u32', access: 'read'},
        {name: 'total', view: total, type: 'u32', access: 'read_write'}
      ],
      invocationCount: 1,
      declarations: `const ROW_COUNT: u32 = ${rows}u;`,
      body: 'total[totalOffset] = accepted[acceptedOffset + ROW_COUNT - 1u];'
    });

    let ringNodes: readonly GPUCommandNode<Parameters>[] = [];
    if (this.ringAssembly) {
      // A truncated prefix can itself be closed while omitting whole components.
      // Feed no segments to assembly until the entire outline fits again.
      const ringInputCount = createTransientView(graph, `${id}-rings-input-count`, 'uint32', 1);
      const ringInputLoss = createTransientView(graph, `${id}-rings-input-loss`, 'uint32', 1);
      ringNodes = [
        // The assembly's inputs must not alias any ring output buffer. Caller
        // outline/ring status words may be disjoint slices of one allocation.
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-rings-capture-loss`,
          operation: OPERATION,
          variant: 'rings-capture-loss',
          bindings: [
            {name: 'overflow', view: output.status.overflow, type: 'u32', access: 'read'},
            ...(props.source?.status.complete
              ? [
                  {
                    name: 'sourceComplete',
                    view: props.source.status.complete,
                    type: 'u32' as const,
                    access: 'read' as const
                  }
                ]
              : []),
            ...(props.source
              ? [
                  {
                    name: 'sourceOverflow',
                    view: props.source.status.overflow,
                    type: 'u32' as const,
                    access: 'read' as const
                  },
                  ...(props.source.status.candidateOverflow
                    ? [
                        {
                          name: 'sourceCandidate',
                          view: props.source.status.candidateOverflow,
                          type: 'u32' as const,
                          access: 'read' as const
                        }
                      ]
                    : [])
                ]
              : []),
            {name: 'ringInputLoss', view: ringInputLoss, type: 'u32', access: 'read_write'}
          ],
          invocationCount: 1,
          body: `ringInputLoss[ringInputLossOffset] = select(0u, 1u, overflow[overflowOffset] != 0u${props.source ? ' || sourceOverflow[sourceOverflowOffset] != 0u' : ''}${props.source?.status.candidateOverflow ? ' || sourceCandidate[sourceCandidateOffset] != 0u' : ''}${props.source?.status.complete ? ' || sourceComplete[sourceCompleteOffset] == 0u' : ''});`
        }),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-rings-prepare-count`,
          operation: OPERATION,
          variant: 'rings-prepare-count',
          bindings: [
            {name: 'count', view: output.status.count, type: 'u32', access: 'read'},
            {name: 'overflow', view: ringInputLoss, type: 'u32', access: 'read'},
            {name: 'ringInputCount', view: ringInputCount, type: 'u32', access: 'read_write'}
          ],
          invocationCount: 1,
          body: 'ringInputCount[ringInputCountOffset] = select(count[countOffset], 0u, overflow[overflowOffset] != 0u);'
        }),
        ...new GPUSegmentRingAssembly({
          ...this.ringAssembly.props,
          count: ringInputCount,
          segmentStatus: {
            count: ringInputCount,
            overflow: ringInputLoss
          }
        }).getCommandNodes<Parameters>(graph)
      ];
    }
    return [
      classify,
      // Why not `GPUFlagOffsets`: it yields exclusive offsets, while the write kernel indexes the
      // inclusive scan as `accepted[index - 1]`, and `flags` here are counts, not 0/1.
      ...new GPUScan({
        id: `${id}-scan`,
        input: flags,
        output: accepted,
        mode: 'inclusive'
      }).getCommandNodes(graph),
      write,
      ...(writeGroups ? [writeGroups] : []),
      totalNode,
      createPublishNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        requiredCount: total,
        output: {
          ids: output.rows,
          status: {
            count: output.status.count,
            overflow: output.status.overflow,
            requiredCount: output.status.requiredCount
          }
        }
      }),
      ...getCountedCellSourceLossNodes(graph, id, OPERATION, props.source, output.status),
      ...ringNodes
    ];
  }
}

function getOutputViews(output: GPUCellSetOutlineOutput) {
  return [
    output.rows,
    output.cells,
    output.edgeIndices,
    output.endpoints,
    output.groups,
    output.status.count,
    output.status.overflow,
    output.status.requiredCount,
    output.status.candidateOverflow
  ];
}

/** Shared helpers: sorted-set lookup and edge emission. Needs `cells`, `masks`, `candidateEndpoints`. */
const CLASSIFY_COMMON_WGSL = /* wgsl */ `
const OUTLINE_NO_ROW: u32 = 0xffffffffu;

fn outlineGetKey(row: u32) -> vec2u {
  return vec2u(cells[cellsOffset + 2u * row + 1u], cells[cellsOffset + 2u * row]);
}

/** Row of \`key\` in the sorted set, or OUTLINE_NO_ROW. */
fn outlineFindRow(key: vec2u, validRows: u32) -> u32 {
  if (key.x == 0u && key.y == 0u) {
    return OUTLINE_NO_ROW;
  }
  let low = lowerBoundOutlineCells(0u, validRows, key);
  if (low < validRows && all(outlineGetKey(low) == key)) {
    return low;
  }
  return OUTLINE_NO_ROW;
}

/** Whether the neighbor key is in the set with the same group as \`row\`. */
fn outlineHasSameSideNeighbor(row: u32, neighbor: vec2u, validRows: u32) -> bool {
  let neighborRow = outlineFindRow(neighbor, validRows);
  if (neighborRow == OUTLINE_NO_ROW) {
    return false;
  }
  GROUP_TEST
}

fn outlineEmit(row: u32, edge: u32, a: vec2f, b: vec2f) {
  let slot = row * EDGE_SLOTS + edge;
  masks[masksOffset + row] = masks[masksOffset + row] | (1u << edge);
  candidateEndpoints[candidateEndpointsOffset + 4u * slot] = a.x;
  candidateEndpoints[candidateEndpointsOffset + 4u * slot + 1u] = a.y;
  candidateEndpoints[candidateEndpointsOffset + 4u * slot + 2u] = b.x;
  candidateEndpoints[candidateEndpointsOffset + 4u * slot + 3u] = b.y;
}
`;

const H3_CLASSIFY_WGSL = /* wgsl */ `
/** Unit vector of a (longitude, latitude) point in degrees. */
fn outlineGetUnitVector(point: vec2f) -> vec3f {
  let longitude = radians(point.x);
  let latitude = radians(point.y);
  let cosineLatitude = cos(latitude);
  return vec3f(cosineLatitude * cos(longitude), cosineLatitude * sin(longitude), sin(latitude));
}

fn outlineClassifyRow(row: u32, validRows: u32) {
  let key = outlineGetKey(row);
  if (!dggs_h3_is_valid_cell_id(key)) {
    return;
  }
  let boundary = cellIndexH3GetBoundary(key);
  var neighbors: array<vec2u, 6>;
  var centers: array<vec3f, 6>;
  for (var direction = 1u; direction <= 6u; direction++) {
    let neighbor = cellTopologyH3Neighbor(key, direction);
    neighbors[direction - 1u] = neighbor;
    if (neighbor.x != 0u || neighbor.y != 0u) {
      centers[direction - 1u] = outlineGetUnitVector(dggs_h3_get_center_lnglat(neighbor));
    }
  }
  for (var edge = 0u; edge < boundary.count; edge++) {
    let a = boundary.points[edge];
    let b = boundary.points[select(edge + 1u, 0u, edge + 1u == boundary.count)];
    // The neighbor across the edge is the one whose center is nearest the edge midpoint on the
    // sphere. Compare squared chord lengths between unit vectors: unlike planar longitude/latitude
    // distances they hold near the poles and on coarse cells, and unlike a dot product (1 - 1e-9
    // at resolution 8) the f32 differences keep their precision on fine cells.
    let midpoint = normalize(outlineGetUnitVector(a) + outlineGetUnitVector(b));
    var best = 1e30;
    var bestNeighbor = vec2u(0u);
    for (var slot = 0u; slot < 6u; slot++) {
      if (neighbors[slot].x == 0u && neighbors[slot].y == 0u) {
        continue;
      }
      let delta = centers[slot] - midpoint;
      let distance = dot(delta, delta);
      if (distance < best) {
        best = distance;
        bestNeighbor = neighbors[slot];
      }
    }
    if (!outlineHasSameSideNeighbor(row, bestNeighbor, validRows)) {
      outlineEmit(row, edge, a, b);
    }
  }
}
`;

const QUADBIN_CLASSIFY_WGSL = /* wgsl */ `
fn outlineTileLatitude(row: u32, tileScale: f32) -> f32 {
  return dggs_web_mercator_tile_y_to_latitude(f32(row), tileScale);
}

fn outlineClassifyRow(row: u32, validRows: u32) {
  let key = outlineGetKey(row);
  if (!cellIsValidQuadbin(key)) {
    return;
  }
  let z = (key.x >> 20u) & 0x1fu;
  let tile = cellTopologyQuadbinGetTile(key);
  let tileCount = i32(1u << z);
  let tileScale = f32(1u << z);
  let west = f32(tile.x) / tileScale * 360.0 - 180.0;
  let east = f32(tile.x + 1u) / tileScale * 360.0 - 180.0;
  let north = outlineTileLatitude(tile.y, tileScale);
  let south = outlineTileLatitude(tile.y + 1u, tileScale);
  // Vertices NW, NE, SE, SW; edge e runs vertex e to vertex e + 1. Neighbors: N, E, S, W.
  var corners = array<vec2f, 4>(
    vec2f(west, north), vec2f(east, north), vec2f(east, south), vec2f(west, south)
  );
  var offsets = array<vec2i, 4>(vec2i(0, -1), vec2i(1, 0), vec2i(0, 1), vec2i(-1, 0));
  for (var edge = 0u; edge < 4u; edge++) {
    let neighborTile = vec2i(tile) + offsets[edge];
    var neighbor = vec2u(0u);
    if (neighborTile.y >= 0 && neighborTile.y < tileCount) {
      let x = u32(((neighborTile.x % tileCount) + tileCount) % tileCount);
      neighbor = cellTopologyQuadbinGetKey(x, u32(neighborTile.y), z);
    }
    if (!outlineHasSameSideNeighbor(row, neighbor, validRows)) {
      outlineEmit(row, edge, corners[edge], corners[(edge + 1u) % 4u]);
    }
  }
}
`;

const S2_CLASSIFY_WGSL = /* wgsl */ `
fn outlineClassifyRow(row: u32, validRows: u32) {
  let key = outlineGetKey(row);
  if (!dggs_s2_is_valid_cell_id(key)) { return; }
  // Match GPUCellGeometry's clockwise (00, 01, 11, 10) corner order.
  let neighborSlots = array<u32, 4>(0u, 3u, 1u, 2u);
  for (var edge = 0u; edge < 4u; edge++) {
    let neighbor = s2Neighbor(key, neighborSlots[edge]);
    if (!outlineHasSameSideNeighbor(row, neighbor, validRows)) {
      outlineEmit(row, edge, geometryGetVertex(key, edge), geometryGetVertex(key, (edge + 1u) % 4u));
    }
  }
}
`;
