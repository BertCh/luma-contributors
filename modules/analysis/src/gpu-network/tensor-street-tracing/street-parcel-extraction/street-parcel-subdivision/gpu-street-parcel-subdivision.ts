// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUStreetParcelExtractionOutput} from '../gpu-street-parcel-extraction';
import {STREET_PARCEL_STATUS_FIELDS} from '../street-parcel-parameters';
import {
  getStreetParcelSubdivisionNodes,
  validateStreetParcelSubdivisionScratch
} from './street-parcel-subdivision-nodes';
import {
  STREET_PARCEL_SUBDIVISION_COMMAND_NODE_ALLOWANCE,
  STREET_PARCEL_SUBDIVISION_ID,
  STREET_PARCEL_SUBDIVISION_MAXIMUM_INPUT_ROWS,
  STREET_PARCEL_SUBDIVISION_OPERATION,
  STREET_PARCEL_SUBDIVISION_STATUS_FIELDS
} from './street-parcel-subdivision-parameters';

export type GPUStreetParcelSubdivisionStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    | 'count'
    | 'requiredCount'
    | 'overflow'
    | 'candidateOverflow'
    | 'invalidCount'
    | 'unresolvedCount'
    | 'complete'
  >
> & {
  /** Nonzero when the source blocks lack a valid completeness certificate. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUStreetParcelSubdivisionOutput = {
  /** One implicitly closed counterclockwise shell per output feature. Offset tails are flat. */
  geometry: GPUStreetParcelExtractionOutput['geometry'];
  /** Parent block row in blocks.geometry, repeated for both children. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** Inherited directed street half-edge IDs. The new closing segment uses 0xffffffff. */
  boundaryHalfEdges: GraphDataView<'uint32'>;
  /**
   * One STREET_PARCEL_SUBDIVISION_CODES value per stored parent row, including notProcessed in
   * the tail. A supporting line touching a vertex or coinciding with a boundary is tangent.
   */
  subdivisionCodes: GraphDataView<'uint32'>;
  /**
   * count and requiredCount count children in pairs. overflow means a whole pair was dropped.
   * candidateOverflow reflects inherited candidate loss. invalidCount counts malformed parent
   * rows or malformed line/count headers. unresolvedCount counts parents with holes, unsupported
   * shells or unusable rounded intersections. complete certifies every parent was resolved and
   * every required child was written. A disjoint or tangent parent needs no child.
   */
  status: GPUStreetParcelSubdivisionStatus;
};

export type GPUStreetParcelSubdivisionOptions = {
  /** One packed float32x4 row [firstX, firstY, secondX, secondY] defining an infinite directed line. */
  parameters: GraphDataView<'float32x4'>;
  output: GPUStreetParcelSubdivisionOutput;
};

export type GPUStreetParcelSubdivisionProps = GPUStreetParcelSubdivisionOptions & {
  id?: string;
  /** A street parcel extraction result. Input rings must be simple and implicitly closed. */
  blocks: GPUStreetParcelExtractionOutput;
  spatialContext?: GPUSpatialContext;
};

/**
 * Cuts each simple, convex counterclockwise street block at most once. Successful pairs are
 * packed by ascending parent row, with the line's left child first. A cut through an existing
 * vertex reuses it. Axis-aligned cuts keep the line's constant coordinate exactly. The
 * total area change from rounded hits is bounded by 2^-20 times the parent area. Each
 * oblique hit must also lie within 2^-20 times its edge's maximum axis extent of the
 * cut line. If the stage cannot certify these bounds, it reports the parent unresolved.
 * Disjoint, tangent and unsupported parents remain available in blocks.
 *
 * Per-frame: the line row and contents of all block views.
 * Compile-time: the planar spatial context and the shapes of all views.
 * Each parallel parent invocation makes a bounded walk over one shell, with at most 8,192
 * stored source positions overall. Two scans assign disjoint child and vertex ranges.
 */
export class GPUStreetParcelSubdivision implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly props: Readonly<GPUStreetParcelSubdivisionProps>;
  readonly estimatedCommandNodeCount = STREET_PARCEL_SUBDIVISION_COMMAND_NODE_ALLOWANCE;

  constructor(input: GPUStreetParcelSubdivisionProps) {
    const props = captureConstructionFields(input, [
      'id',
      'blocks',
      'spatialContext',
      'parameters',
      'output'
    ]);
    const id = props.id ?? STREET_PARCEL_SUBDIVISION_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext && snapshotConstructionSpatialContext(props.spatialContext),
      GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateRequirement(id, Boolean(props.blocks), 'blocks is required');
    validateRequirement(id, Boolean(props.output), 'output is required');

    const blockFields = captureConstructionFields(props.blocks, [
      'geometry',
      'sourceFeatureRows',
      'boundaryHalfEdges',
      'status'
    ]);
    const outputFields = captureConstructionFields(props.output, [
      'geometry',
      'sourceFeatureRows',
      'boundaryHalfEdges',
      'subdivisionCodes',
      'status'
    ]);
    validateRequirement(id, Boolean(blockFields.geometry), 'blocks.geometry is required');
    validateRequirement(id, Boolean(blockFields.status), 'blocks.status is required');
    validateRequirement(id, Boolean(outputFields.geometry), 'output.geometry is required');
    validateRequirement(id, Boolean(outputFields.status), 'output.status is required');

    const geometryFields = [
      'kind',
      'positions',
      'featureOffsets',
      'polygonOffsets',
      'ringOffsets'
    ] as const;
    const blocks = Object.freeze({
      ...blockFields,
      geometry: captureConstructionFields(blockFields.geometry, geometryFields),
      status: captureConstructionFields(blockFields.status, STREET_PARCEL_STATUS_FIELDS)
    });
    const output = Object.freeze({
      ...outputFields,
      geometry: captureConstructionFields(outputFields.geometry, geometryFields),
      status: captureWritableStatusFields(
        id,
        outputFields.status,
        STREET_PARCEL_SUBDIVISION_STATUS_FIELDS
      )
    });
    validateRequirement(
      id,
      blocks.geometry.kind === 'polygons',
      'blocks.geometry.kind must be polygons'
    );
    validateRequirement(
      id,
      output.geometry.kind === 'polygons',
      'output.geometry.kind must be polygons'
    );

    const reads = getStreetParcelSubdivisionInputViews({blocks, parameters: props.parameters});
    const writes = getStreetParcelSubdivisionOutputViews(output);
    const views = {...reads, ...writes};
    for (const [name, view] of Object.entries(views)) {
      const format =
        name === 'parameters' ? 'float32x4' : name.endsWith('.positions') ? 'float32x2' : 'uint32';
      validateSinglePackedView(
        view,
        [format],
        {id, contributor: STREET_PARCEL_SUBDIVISION_OPERATION},
        name
      );
      if (name === 'parameters' || name.includes('.status.')) {
        validateViewLength(id, name, view, 1);
      }
    }

    const parentCapacity = blocks.sourceFeatureRows.length;
    const positionCapacity = blocks.geometry.positions.length;
    const childCapacity = output.sourceFeatureRows.length;
    validateCapacity(
      id,
      'blocks.sourceFeatureRows length',
      parentCapacity,
      1,
      STREET_PARCEL_SUBDIVISION_MAXIMUM_INPUT_ROWS
    );
    validateCapacity(
      id,
      'blocks.geometry.positions length',
      positionCapacity,
      1,
      STREET_PARCEL_SUBDIVISION_MAXIMUM_INPUT_ROWS
    );
    validateCapacity(
      id,
      'blocks.geometry.ringOffsets length',
      blocks.geometry.ringOffsets.length,
      2,
      STREET_PARCEL_SUBDIVISION_MAXIMUM_INPUT_ROWS + 1
    );
    validateViewLength(
      id,
      'blocks.geometry.featureOffsets',
      blocks.geometry.featureOffsets,
      parentCapacity + 1
    );
    validateViewLength(
      id,
      'blocks.geometry.polygonOffsets',
      blocks.geometry.polygonOffsets,
      parentCapacity + 1
    );
    validateViewLength(id, 'blocks.boundaryHalfEdges', blocks.boundaryHalfEdges, positionCapacity);

    validateCapacity(id, 'output.sourceFeatureRows length', childCapacity, 1, 2 * parentCapacity);
    validateCapacity(
      id,
      'output.geometry.positions length',
      output.geometry.positions.length,
      1,
      positionCapacity + 4 * parentCapacity
    );
    validateViewLength(
      id,
      'output.geometry.featureOffsets',
      output.geometry.featureOffsets,
      childCapacity + 1
    );
    validateViewLength(
      id,
      'output.geometry.polygonOffsets',
      output.geometry.polygonOffsets,
      childCapacity + 1
    );
    validateViewLength(
      id,
      'output.geometry.ringOffsets',
      output.geometry.ringOffsets,
      childCapacity + 1
    );
    validateViewLength(
      id,
      'output.boundaryHalfEdges',
      output.boundaryHalfEdges,
      output.geometry.positions.length
    );
    validateViewLength(id, 'output.subdivisionCodes', output.subdivisionCodes, parentCapacity);

    validateGraphOutputsDisjointFromInputs(id, writes, reads);
    validateDisjointWritableViews(id, writes);
    this.props = Object.freeze({...props, blocks, spatialContext: this.spatialContext, output});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateStreetParcelSubdivisionGraph(graph, this.id, this.props);
    return getStreetParcelSubdivisionNodes(graph, this.id, this.props);
  }
}

/** @internal Lets extraction preflight its optional stage before declaring resources. */
export function validateStreetParcelSubdivisionGraph<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUStreetParcelSubdivisionProps>
): void {
  const views = {
    ...getStreetParcelSubdivisionInputViews(props),
    ...getStreetParcelSubdivisionOutputViews(props.output)
  };
  validateGraphViewsBelongToGraph(id, graph, Object.values(views));
  validateGraphChunkBindingRanges(graph, id, views);
  validateStreetParcelSubdivisionScratch(graph, id, props.blocks.sourceFeatureRows.length);
}

function getStreetParcelSubdivisionInputViews({
  blocks,
  parameters
}: Pick<GPUStreetParcelSubdivisionProps, 'blocks' | 'parameters'>) {
  return {
    'blocks.geometry.positions': blocks.geometry.positions,
    'blocks.geometry.featureOffsets': blocks.geometry.featureOffsets,
    'blocks.geometry.polygonOffsets': blocks.geometry.polygonOffsets,
    'blocks.geometry.ringOffsets': blocks.geometry.ringOffsets,
    'blocks.sourceFeatureRows': blocks.sourceFeatureRows,
    'blocks.boundaryHalfEdges': blocks.boundaryHalfEdges,
    ...Object.fromEntries(
      STREET_PARCEL_STATUS_FIELDS.map(name => [`blocks.status.${name}`, blocks.status[name]])
    ),
    parameters
  };
}

/** @internal Also used to protect the street network when this pass is attached to extraction. */
export function getStreetParcelSubdivisionOutputViews(output: GPUStreetParcelSubdivisionOutput) {
  return {
    'output.geometry.positions': output.geometry.positions,
    'output.geometry.featureOffsets': output.geometry.featureOffsets,
    'output.geometry.polygonOffsets': output.geometry.polygonOffsets,
    'output.geometry.ringOffsets': output.geometry.ringOffsets,
    'output.sourceFeatureRows': output.sourceFeatureRows,
    'output.boundaryHalfEdges': output.boundaryHalfEdges,
    'output.subdivisionCodes': output.subdivisionCodes,
    ...Object.fromEntries(
      STREET_PARCEL_SUBDIVISION_STATUS_FIELDS.map(name => [
        `output.status.${name}`,
        output.status[name]
      ])
    )
  };
}
