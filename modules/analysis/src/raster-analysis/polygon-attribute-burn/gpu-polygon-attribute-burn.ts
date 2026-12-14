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
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  GPU_LINEAR_EDGE_MODELS,
  resolveGPUSpatialContext,
  type GPUStatusScalar,
  type GPUPolygonGeometryFields,
  type GPUSpatialContext
} from '../../analysis-core/contracts/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validatePolygonRasterizationLocalGrid} from '../polygon-rasterization/gpu-polygon-rasterization';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  GPU_POLYGON_RASTERIZATION_NO_ZONE,
  GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH,
  type GPUPolygonRasterizationOutput
} from '../polygon-rasterization/index';
import {
  getMaximumPolygonBurnNodes,
  getPolygonBurnPublicationNodes
} from './polygon-attribute-burn-kernels';
import {
  MAXIMUM_POLYGON_BURN_SORT_LENGTH,
  MAXIMUM_POLYGON_BURN_VERTEX_COUNT
} from './polygon-attribute-burn-parameters';

const STATUS_FIELDS = ['complete', 'candidateOverflow'] as const;
/** Covers the crossing rasterizer, the priority sort and both prefix-scan hierarchies. */
const MAXIMUM_ROUTE_NODE_ALLOWANCE = 1024;

/** Caller-owned, packed row-major destinations. Every submission rewrites every word. */
export type GPUPolygonAttributeBurnOutput = {
  /** One float32 value per cell. Invalid cells store +0. */
  values: GraphDataView<'float32'>;
  /** One uint32 flag per cell. Valid cells store 1, including valid zero attributes. */
  validity: GraphDataView<'uint32'>;
  status: {
    /** One when the whole burn is available, including cells that legitimately have no value. */
    complete: GPUStatusScalar;
    /** One when the polygon rasterizer ran out of crossing capacity. */
    candidateOverflow: GPUStatusScalar;
  };
};

/** Each policy declares the coverage needed to compute it. */
export type GPUPolygonAttributeBurnSource =
  | {
      overlapPolicy: 'lowest-feature-row';
      /** Supply zones and status from the same GPUPolygonRasterization and grid. */
      rasterization: Pick<GPUPolygonRasterizationOutput, 'zones'> & {
        status: Pick<GPUPolygonRasterizationOutput['status'], 'overflow'> & {
          /** Optional upstream certificate. When supplied, 1 is required to publish the band. */
          complete?: GPUStatusScalar;
        };
      };
    }
  | {
      overlapPolicy: 'maximum';
      /** Original feature-ordered GeoArrow geometry. All offsets are packed and terminal. */
      polygons: GPUPolygonGeometryFields;
      /** Polygon rasterization parameters for the declared grid, packed by the existing helper. */
      parameters: GraphDataView<'float32'>;
      /** Largest number of scanline crossings the internal rasterizer can retain. */
      crossingCapacity: number;
      /** Same planar and prepared longitude/latitude contexts as GPUPolygonRasterization. */
      spatialContext?: GPUSpatialContext;
    };

type MaximumSource = Extract<GPUPolygonAttributeBurnSource, {overlapPolicy: 'maximum'}>;

export type GPUPolygonAttributeBurnProps = {
  id?: string;
  /** Georeference of the supplied or generated zones. No resampling or row reversal is applied. */
  grid: GPURasterMetadata;
  /** One float32 attribute per original feature row. NaN and infinities are missing. */
  attributes: GraphDataView<'float32'>;
  /** Optional per-feature uint32 keep mask. Zero excludes the corresponding attribute. */
  mask?: GraphDataView<'uint32'>;
  source: GPUPolygonAttributeBurnSource;
  output: GPUPolygonAttributeBurnOutput;
};

/**
 * Burns a feature column onto a raster grid using cell-center coverage.
 *
 * The lowest-feature-row route gathers the zone winner and marks its missing attribute invalid.
 * The maximum route considers all covering polygons, takes the largest finite unmasked attribute
 * and breaks ties by the lowest original feature row. It stably ranks polygons by attribute,
 * repacks their geometry on the GPU and uses GPUPolygonRasterization on the ranked polygons.
 * These routes inherit the rasterizer's even-odd holes and half-open boundary rule.
 *
 * Per-frame inputs are the contents of graph views. The grid, policy, geometry and attribute
 * sizes, mask presence, spatial context and crossing capacity are fixed at construction.
 * Maximum uses raster-local crossing interpolation and limits each grid axis to 2^23 cells.
 * Supply well-formed polygon geometry and parameters for the same grid on every submission.
 * Crossing overflow, an upstream completeness failure or a zone without an attribute row
 * withholds the entire band for that submission. An empty maximum tile has all cells invalid
 * and is complete when its placement and terminal offset chain are valid.
 */
export class GPUPolygonAttributeBurn implements GPUCommandNodeProducer {
  readonly id: string;
  readonly grid: GPURasterMetadata;
  readonly output: GPUPolygonAttributeBurnOutput;
  readonly band: GPURasterBufferBand<'float32'>;
  readonly estimatedCommandNodeCount: number;

  private readonly attributes: GraphDataView<'float32'>;
  private readonly mask?: GraphDataView<'uint32'>;
  private readonly source: GPUPolygonAttributeBurnSource;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUPolygonAttributeBurnProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'attributes',
      'mask',
      'source',
      'output'
    ]);
    const id = fields.id ?? 'polygon-attribute-burn';
    validateRequirement(
      id,
      fields.grid !== null && typeof fields.grid === 'object',
      'grid must specify dimensions and an affine'
    );
    const gridFields = captureConstructionFields(fields.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine),
      'grid.affine must be six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateRasterGrid(id, grid);
    const {attributes, mask} = fields;
    validateSinglePackedView(attributes, ['float32'], `${id} attributes`);
    validateMaximumCount(
      id,
      'attributes rows',
      attributes.length,
      GPU_POLYGON_RASTERIZATION_NO_ZONE
    );
    if (mask !== undefined) {
      validateSinglePackedView(mask, ['uint32'], `${id} mask`);
      validateViewLength(id, 'mask', mask, attributes.length);
    }
    const {source} = fields;
    validateRequirement(
      id,
      source !== null && typeof source === 'object',
      'source must declare an overlapPolicy'
    );
    const overlapPolicy = source.overlapPolicy;
    validateRequirement(
      id,
      overlapPolicy === 'lowest-feature-row' || overlapPolicy === 'maximum',
      'source.overlapPolicy must be lowest-feature-row or maximum'
    );

    const inputs: Record<string, GraphDataView | undefined> = {attributes, mask};
    if (overlapPolicy === 'lowest-feature-row') {
      const rasterizationSource = source.rasterization;
      validateRequirement(
        id,
        rasterizationSource !== null && typeof rasterizationSource === 'object',
        'source.rasterization must provide zones and status'
      );
      const rasterization = captureConstructionFields(rasterizationSource, ['zones', 'status']);
      validateRequirement(
        id,
        rasterization.status !== null && typeof rasterization.status === 'object',
        'source.rasterization.status must provide overflow'
      );
      const {overflow, complete} = captureConstructionFields(rasterization.status, [
        'overflow',
        'complete'
      ]);
      validateSinglePackedView(rasterization.zones, ['uint32'], `${id} source.rasterization.zones`);
      validateViewLength(id, 'source.rasterization.zones', rasterization.zones, cellCount);
      validateSinglePackedView(overflow, ['uint32'], `${id} source.rasterization.status.overflow`);
      validateViewLength(id, 'source.rasterization.status.overflow', overflow, 1);
      if (complete !== undefined) {
        validateSinglePackedView(
          complete,
          ['uint32'],
          `${id} source.rasterization.status.complete`
        );
        validateViewLength(id, 'source.rasterization.status.complete', complete, 1);
      }
      inputs['source.rasterization.zones'] = rasterization.zones;
      inputs['source.rasterization.status.overflow'] = overflow;
      inputs['source.rasterization.status.complete'] = complete;
      this.source = Object.freeze({
        overlapPolicy,
        rasterization: Object.freeze({
          zones: rasterization.zones,
          status: Object.freeze({overflow, complete})
        })
      });
    } else {
      const maximum = captureConstructionFields(source, [
        'polygons',
        'parameters',
        'crossingCapacity',
        'spatialContext'
      ]);
      validateRequirement(
        id,
        maximum.polygons !== null && typeof maximum.polygons === 'object',
        'source.polygons must provide packed positions and offsets'
      );
      const polygons = captureConstructionFields(maximum.polygons, [
        'positions',
        'featureOffsets',
        'polygonOffsets',
        'ringOffsets'
      ]);
      validateMaximumSource(id, grid, maximum, polygons, attributes.length);
      inputs['source.parameters'] = maximum.parameters;
      inputs['source.polygons.positions'] = polygons.positions;
      inputs['source.polygons.featureOffsets'] = polygons.featureOffsets;
      inputs['source.polygons.polygonOffsets'] = polygons.polygonOffsets;
      inputs['source.polygons.ringOffsets'] = polygons.ringOffsets;
      this.source = Object.freeze({
        ...maximum,
        polygons,
        overlapPolicy,
        spatialContext: resolveGPUSpatialContext(id, maximum.spatialContext, {
          coordinateSpaces: ['planar', 'longitude-latitude'],
          metrics: ['none', 'native'],
          edgeModels: GPU_LINEAR_EDGE_MODELS
        })
      });
    }

    validateRequirement(
      id,
      fields.output !== null && typeof fields.output === 'object',
      'output must provide values, validity and status'
    );
    const outputFields = captureConstructionFields(fields.output, ['values', 'validity', 'status']);
    validateRequirement(
      id,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must provide complete and candidateOverflow'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    validateSinglePackedView(output.values, ['float32'], `${id} output.values`);
    validateViewLength(id, 'output.values', output.values, cellCount);
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateViewLength(id, 'output.validity', output.validity, cellCount);
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validateSinglePackedView(status[name], ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, status[name], 1);
    }
    const outputViews = getOutputViews(output);
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputs);
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.values': output.values, 'output.validity': output.validity},
      {'output.status.complete': output.status.complete}
    );
    this.id = id;
    this.output = output;
    this.attributes = attributes;
    this.mask = mask;
    this.inputViews = Object.freeze(inputs);
    this.estimatedCommandNodeCount = overlapPolicy === 'maximum' ? MAXIMUM_ROUTE_NODE_ALLOWANCE : 5;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.band = Object.freeze({
      id,
      format: 'float32',
      storage: Object.freeze({kind: 'buffer', values: output.values}),
      validity: output.validity
    });
    // The public raster validates the complete metadata and borrowed-band contract without GPU work.
    this.grid = new GPURaster({id: `${id} grid`, metadata: grid, bands: [this.band]}).metadata;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, grid, output, source, attributes, mask} = this;
    const views = [...Object.values(this.inputViews), ...Object.values(getOutputViews(output))];
    validateGraphViewsBelongToGraph(id, graph, views);
    const scratchByteLengths: Record<string, number> = {};
    if (source.overlapPolicy === 'maximum' && source.polygons.positions.length > 0) {
      const {polygons, crossingCapacity, spatialContext} = source;
      scratchByteLengths['ranked polygon offsets'] = polygons.polygonOffsets.length * 4;
      scratchByteLengths['ranked ring offsets'] = polygons.ringOffsets.length * 4;
      scratchByteLengths['ranked positions'] = polygons.positions.length * 8;
      scratchByteLengths['crossing and sort planes'] = crossingCapacity * 4;
      scratchByteLengths['edge planes'] =
        polygons.positions.length *
        (spatialContext?.coordinateSpace === 'longitude-latitude' ? 3 : 1) *
        4;
    }
    validateRasterStorageBindings(graph, id, views, scratchByteLengths);

    const internalId = `${id}-internal`;
    const coverage =
      source.overlapPolicy === 'maximum'
        ? getMaximumPolygonBurnNodes(graph, internalId, grid, attributes, mask, source)
        : {
            nodes: [],
            rows: source.rasterization.zones,
            overflow: source.rasterization.status.overflow,
            upstreamComplete: source.rasterization.status.complete,
            checkZoneRows: true
          };
    return [
      ...coverage.nodes,
      ...getPolygonBurnPublicationNodes(
        graph,
        internalId,
        grid.height,
        attributes,
        mask,
        output,
        coverage,
        source.overlapPolicy === 'maximum' ? source.parameters : undefined
      )
    ];
  }
}

function getOutputViews(output: GPUPolygonAttributeBurnOutput) {
  return {
    'output.values': output.values,
    'output.validity': output.validity,
    'output.status.complete': output.status.complete,
    'output.status.candidateOverflow': output.status.candidateOverflow
  };
}

function validateMaximumSource(
  id: string,
  grid: GPURasterMetadata,
  source: Pick<MaximumSource, 'parameters' | 'crossingCapacity'>,
  polygons: GPUPolygonGeometryFields,
  attributeCount: number
): void {
  const [stepX, shearX, , shearY, stepY] = grid.affine;
  validateRequirement(
    id,
    shearX === 0 && shearY === 0 && stepX > 0 && stepY !== 0,
    'grid.affine must be axis-aligned with positive x step and nonzero y step for maximum'
  );
  validatePolygonRasterizationLocalGrid(id, grid);
  validateMaximumCount(id, 'grid height * (width + 1)', grid.height * (grid.width + 1), 0xffffffff);
  validateCapacity(
    id,
    'source.crossingCapacity',
    source.crossingCapacity,
    2,
    MAXIMUM_POLYGON_BURN_SORT_LENGTH
  );
  validateSinglePackedView(source.parameters, ['float32'], `${id} source.parameters`);
  validateRequirement(
    id,
    source.parameters.length >= GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH,
    `source.parameters must have at least ${GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH} rows`
  );
  validateSinglePackedView(polygons.positions, ['float32x2'], `${id} source.polygons.positions`);
  validateCapacity(
    id,
    'source.polygons.positions rows',
    polygons.positions.length,
    0,
    MAXIMUM_POLYGON_BURN_VERTEX_COUNT
  );
  validateMaximumCount(id, 'attributes rows', attributeCount, MAXIMUM_POLYGON_BURN_SORT_LENGTH);
  validateSinglePackedView(
    polygons.featureOffsets,
    ['uint32'],
    `${id} source.polygons.featureOffsets`
  );
  validateViewLength(
    id,
    'source.polygons.featureOffsets',
    polygons.featureOffsets,
    attributeCount + 1
  );
  for (const name of ['polygonOffsets', 'ringOffsets'] as const) {
    const path = `source.polygons.${name}`;
    const view = polygons[name];
    validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
    // The shared binary search adds two endpoints; keep that sum within uint32.
    validateCapacity(id, `${path} rows`, view.length, 1, MAXIMUM_POLYGON_BURN_SORT_LENGTH + 1);
  }
  validateRequirement(
    id,
    polygons.polygonOffsets.length === 1 || attributeCount > 0,
    'attributes must contain at least one row when source.polygons contains polygons'
  );
  validateRequirement(
    id,
    polygons.ringOffsets.length === 1 || polygons.polygonOffsets.length > 1,
    'source.polygons.polygonOffsets must contain at least two rows when rings exist'
  );
  validateRequirement(
    id,
    polygons.positions.length === 0 || polygons.ringOffsets.length > 1,
    'source.polygons.ringOffsets must contain at least two rows when vertices exist'
  );
}
