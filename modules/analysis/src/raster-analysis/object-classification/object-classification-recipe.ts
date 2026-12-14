// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUForestInference,
  type GPUForestInferenceProps
} from '../../dataframe-analysis/forest-inference/index';
import {
  GPURasterWatershedSegmentation,
  type GPURasterWatershedSegmentationProps,
  type GPURasterWatershedSegmentationStatus
} from '../gpu-raster-watershed-segmentation';
import {
  GPURasterMaskPolygons,
  GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  getGPURasterMaskPolygonsParameterValues,
  type GPURasterMaskPolygonsOutput
} from '../mask-polygons/index';
import {MASK_POLYGON_STATUS_FIELDS} from '../mask-polygons/mask-polygons-kernels';
import {getRasterBandViews, snapshotRasterBand, validateRasterGrid} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {GPURasterPatchMetrics} from '../raster-patches/index';
import {GPURasterZonalStatistics} from '../raster-zonal-statistics/index';
import {
  createClassRasterNodes,
  createBandMeanDiagnosticNode,
  createObjectClassificationCompleteNode,
  createPolygonPlacementNodes,
  createSegmentRowNodes,
  createShapeFeatureNode
} from './object-classification-kernels';

// At most sixteen separate band reductions and eighteen full-length feature columns.
const MAXIMUM_BAND_COUNT = 16;
// Covers band normalization, flood/forest setup and publication, and iteration status.
const WATERSHED_FIXED_NODE_ALLOWANCE = 16;
// Patch keys, fill/count, face-plane fills, face accumulation and face publication.
const PATCH_METRICS_NODE_ALLOWANCE = 8;

const WATERSHED_STATUS_FIELDS = ['converged', 'iterationLimitReached'] as const;
const SEGMENT_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
const CLASSIFICATION_STATUS_FIELDS = ['invalidCount'] as const;
const FEATURE_STATUS_FIELDS = ['invalidCount'] as const;

type RequiredStatus<Fields extends keyof GPUBoundedResultStatusPort> = Required<
  Pick<GPUBoundedResultStatusPort, Fields>
>;

/** All views are caller-owned. Raster planes are row-major in grid order. */
export type GPURasterObjectClassificationOutput = {
  /** Raw watershed labels, including its background and exhaustion codes. */
  segmentLabels: GraphDataView<'uint32'>;
  /** Ascending live segment IDs. Length sets segment capacity. Padding is 0xffffffff. */
  segmentIds: GraphDataView<'uint32'>;
  /**
   * Feature-major float32 matrix. Each column has segmentIds.length entries. Columns in order:
   * calibrated band means, cell count, and exposed four-neighbor face count. Padding is NaN.
   */
  features: GraphDataView<'float32'>;
  /** Float32 forest class indices by segment row, with NaN for invalid rows and padding. */
  segmentPredictions: GraphDataView<'float32'>;
  /** One for each retained segment with a valid prediction, zero otherwise. */
  segmentValidity: GraphDataView<'uint32'>;
  /** Raster of forest class indices. Unclassified cells hold 0xffffffff. Class zero is valid. */
  classIds: GraphDataView<'uint32'>;
  /** One for each cell with a valid class prediction, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Four-connected class regions, with holes, in the grid's affine coordinate system. */
  polygons: GPURasterMaskPolygonsOutput;
  status: {
    /** Completion and exhaustion of the marker watershed. */
    watershed: Required<GPURasterWatershedSegmentationStatus>;
    /** Retained and required segment rows. Both counts are zero when watershed is unresolved. */
    segments: RequiredStatus<(typeof SEGMENT_STATUS_FIELDS)[number]>;
    /** Number of segment-band means with valid support but a nonfinite float32 result. */
    features?: RequiredStatus<(typeof FEATURE_STATUS_FIELDS)[number]>;
    /** Number of retained segments whose forest traversal did not produce a valid class. */
    classification: RequiredStatus<(typeof CLASSIFICATION_STATUS_FIELDS)[number]>;
    /** One if watershed, segment rows, band reductions, classifications and polygons are complete. */
    complete: GraphDataView<'uint32'>;
  };
};

export type GPURasterObjectClassificationRecipeProps = {
  id?: string;
  /** Shared raster grid for elevation, markers and feature bands. */
  grid: GPURasterMetadata;
  /** Elevation band for marker watershed. */
  input: GPURasterBand;
  markers: GraphDataView<'uint32'>;
  /** Defaults to four-neighbor scikit-image watershed. Polygonization always uses four neighbors. */
  watershed?: Pick<
    GPURasterWatershedSegmentationProps,
    'method' | 'connectivity' | 'maximumSteps' | 'maximumIterations'
  >;
  /** One unweighted calibrated mean per band, in model feature order. */
  bands: readonly GPURasterBand[];
  /** Caller-owned packed classification forest buffers. */
  forest: Pick<GPUForestInferenceProps, 'model' | 'nodes' | 'trees' | 'leafValues' | 'parameters'>;
  /** Optional origin subtracted from polygon positions before rounding to float32. */
  localOrigin?: readonly [number, number];
  /**
   * Borrowed float32 polygon placement packed by getGPURasterMaskPolygonsParameterValues.
   * May change affine placement and local origin between submissions with the same grid shape
   * and pixel interpretation. Any nodata word is ignored so all forest classes remain eligible.
   * Supply either this view or localOrigin.
   */
  polygonParameters?: GraphDataView<'float32'>;
  output: GPURasterObjectClassificationOutput;
};

export type GPURasterObjectClassificationRecipeResult = GPURecipeResult<
  GPURasterObjectClassificationOutput,
  {
    /** Zero-based feature row per cell, or 0xffffffff for background, unresolved or dropped cells. */
    segmentRows: GraphDataView<'uint32'>;
  }
> & {
  readonly estimatedCommandNodeCount: number;
};

/**
 * Runs a marker watershed, measures each retained segment, applies a caller-supplied forest, and
 * polygonizes contiguous equal-class cells. Distinct sparse uint32 IDs are assigned feature rows
 * once per encoding. Segment overflow retains the lowest IDs and still returns their predictions.
 *
 * Band sums must stay finite in float32. A nonfinite mean with valid support suppresses its segment
 * and clears whole-recipe completeness. A band with no valid samples follows the forest's missing route.
 *
 * Compile-time: grid and default origin, band metadata/order, watershed options, model shape, view
 * layouts and capacities. Per-frame: elevation, markers, bands and validity, forest view contents
 * and optional polygon placement view contents.
 * Geometry uses square affine CRS units; the shape features count cells and faces in pixel units.
 */
export function addRasterObjectClassificationRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPURasterObjectClassificationRecipeProps
): GPURasterObjectClassificationRecipeResult {
  return addPreparedRecipe(graph, props, declareRasterObjectClassification);
}

function declareRasterObjectClassification<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPURasterObjectClassificationRecipeProps
): GPURasterObjectClassificationRecipeResult {
  const id = props.id ?? 'raster-object-classification';
  const internalId = `${id}-internal`;
  const gridFields = props.grid;
  validateRequirement(
    id,
    Array.isArray(gridFields?.affine) && gridFields.affine.length === 6,
    'grid.affine must be six finite values'
  );
  const grid = snapshotRasterGrid(gridFields);
  const cellCount = validateRasterGrid(id, grid);
  validateMaximumCount(
    id,
    'grid cell count',
    cellCount,
    GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT
  );
  validateRequirement(id, Array.isArray(props.bands), 'bands must be an array of raster bands');
  validateCapacity(id, 'bands.length', props.bands.length, 1, MAXIMUM_BAND_COUNT);
  const bands = props.bands.map((band, index) => captureBand(id, `bands[${index}]`, band, grid));
  const input = captureBand(id, 'input', props.input, grid);
  const watershed: NonNullable<GPURasterObjectClassificationRecipeProps['watershed']> =
    props.watershed
      ? captureConstructionFields(props.watershed, [
          'method',
          'connectivity',
          'maximumSteps',
          'maximumIterations'
        ])
      : {};
  const method = watershed.method ?? 'scikit-image';
  validateRequirement(
    id,
    Boolean(props.forest?.model),
    'forest.model must be a classification forest shape'
  );
  const forest = captureConstructionFields(props.forest, [
    'model',
    'nodes',
    'trees',
    'leafValues',
    'parameters'
  ]);
  const model = captureConstructionFields(forest.model, [
    'task',
    'transform',
    'featureCount',
    'outputCount',
    'treeCount',
    'nodeCount',
    'maximumDepth'
  ]);
  const featureCount = bands.length + 2;
  validateRequirement(
    id,
    model.task === 'classification',
    'forest.model.task must be classification'
  );
  validateRequirement(
    id,
    model.featureCount === featureCount,
    `forest.model.featureCount must equal bands.length + 2 (${featureCount})`
  );

  const output = captureObjectClassificationOutput(id, props.output);
  const {status, polygons} = output;
  validateSinglePackedView(output.segmentIds, ['uint32'], `${id} output.segmentIds`);
  const segmentCapacity = output.segmentIds.length;
  validateCapacity(id, 'output.segmentIds.length', segmentCapacity, 1, cellCount);
  for (const [name, view, length] of [
    ['segmentLabels', output.segmentLabels, cellCount],
    ['classIds', output.classIds, cellCount],
    ['validity', output.validity, cellCount],
    ['segmentValidity', output.segmentValidity, segmentCapacity],
    ['status.complete', status.complete, 1],
    ...WATERSHED_STATUS_FIELDS.map(
      name => [`status.watershed.${name}`, status.watershed[name], 1] as const
    ),
    ...SEGMENT_STATUS_FIELDS.map(
      name => [`status.segments.${name}`, status.segments[name], 1] as const
    ),
    ...(status.features
      ? [['status.features.invalidCount', status.features.invalidCount, 1] as const]
      : []),
    ['status.classification.invalidCount', status.classification.invalidCount, 1]
  ] as const) {
    validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
    validateViewLength(id, `output.${name}`, view, length);
  }
  for (const [name, view, length] of [
    ['features', output.features, segmentCapacity * featureCount],
    ['segmentPredictions', output.segmentPredictions, segmentCapacity]
  ] as const) {
    validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
    validateViewLength(id, `output.${name}`, view, length);
  }

  const watershedContributor = new GPURasterWatershedSegmentation({
    ...watershed,
    id: `${internalId}-watershed`,
    grid,
    input,
    markers: props.markers,
    method,
    output: {labels: output.segmentLabels, status: status.watershed}
  });
  const {polygonParameters, localOrigin} = props;
  validateRequirement(
    id,
    polygonParameters === undefined || localOrigin === undefined,
    'polygonParameters and localOrigin are mutually exclusive'
  );
  if (polygonParameters !== undefined) {
    validateSinglePackedView(polygonParameters, ['float32'], `${id} polygonParameters`);
    validateViewLength(
      id,
      'polygonParameters',
      polygonParameters,
      GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
    );
  }
  const inputViews = [
    props.markers,
    ...getRasterBandViews(input),
    ...bands.flatMap(getRasterBandViews),
    forest.nodes,
    forest.trees,
    forest.leafValues,
    forest.parameters,
    polygonParameters
  ];
  validateObjectClassificationAliases(id, output, inputViews);
  validateRasterStorageBindings(
    graph,
    id,
    [...inputViews, ...Object.values(getOutputViews(output))].filter(
      view => view && view.length > 0
    ),
    {'per-cell mapping planes': cellCount * 4, 'per-segment working columns': segmentCapacity * 4}
  );

  const placement = polygonParameters
    ? createPolygonPlacementNodes(graph, `${internalId}-polygon-placement`, polygonParameters)
    : createSpatialStatisticsParameterNodes(
        graph,
        `${internalId}-polygon-placement`,
        packPolygonPlacement(id, grid, localOrigin)
      );
  const builder = new RecipeBuilder(graph);
  builder.add(watershedContributor);
  const {
    nodes: mappingNodes,
    segmentRows,
    patchLabels
  } = createSegmentRowNodes(graph, `${internalId}-mapping`, output);
  builder.addGlue('segment-rows', mappingNodes);

  const segmentWordPlane = (name: string) =>
    createTransientView(graph, `${internalId}-${name}`, 'uint32', segmentCapacity);
  const validCount = segmentWordPlane('band-valid-count');
  const invalidMeanCounts = segmentWordPlane('invalid-mean-counts');
  const featureInvalidCount =
    status.features?.invalidCount ??
    createTransientView(graph, `${internalId}-feature-invalid-count`, 'uint32', 1);
  builder.addGlue(
    'clear-feature-diagnostics',
    createFillNode(graph, {
      id: `${internalId}-clear-feature-diagnostics`,
      operation: 'addRasterObjectClassificationRecipe',
      view: invalidMeanCounts,
      type: 'u32',
      value: '0u'
    })
  );
  let zonalNodeCount = 0;
  for (const [bandIndex, band] of bands.entries()) {
    const mean = graph.createDataView(output.features.buffer, {
      format: 'float32',
      byteOffset: output.features.byteOffset + bandIndex * segmentCapacity * 4,
      length: segmentCapacity
    });
    const statistics = builder.add(
      new GPURasterZonalStatistics({
        id: `${internalId}-band-${bandIndex}`,
        grid,
        zones: segmentRows,
        zoneCapacity: segmentCapacity,
        values: band,
        output: {mean, validCount}
      })
    );
    zonalNodeCount += statistics.estimatedCommandNodeCount;
    builder.addGlue(
      `band-${bandIndex}-diagnostics`,
      createBandMeanDiagnosticNode(
        graph,
        `${internalId}-band-${bandIndex}-diagnostics`,
        mean,
        validCount,
        invalidMeanCounts
      )
    );
  }

  builder.addGlue(
    'feature-diagnostics',
    new GPUReduction({
      id: `${internalId}-feature-invalid-total`,
      operation: 'sum',
      input: invalidMeanCounts,
      output: featureInvalidCount
    }).getCommandNodes(graph)
  );
  const segmentCellCount = segmentWordPlane('cell-count');
  const perimeterFaceCount = segmentWordPlane('perimeter-face-count');
  const mask = segmentWordPlane('forest-mask');
  builder.add(
    new GPURasterPatchMetrics({
      id: `${internalId}-shape`,
      grid,
      labels: patchLabels,
      output: {pixelCounts: segmentCellCount, perimeterFaceCounts: perimeterFaceCount}
    })
  );
  builder.addGlue(
    'shape-features',
    createShapeFeatureNode(
      graph,
      `${internalId}-shape-features`,
      output,
      segmentCellCount,
      perimeterFaceCount,
      invalidMeanCounts,
      mask,
      bands.length
    )
  );
  const inference = builder.add(
    new GPUForestInference({
      ...forest,
      model,
      id: `${internalId}-forest`,
      rowCount: segmentCapacity,
      features: output.features,
      featureLayout: 'feature-major',
      mask,
      output: {predictions: output.segmentPredictions, validity: output.segmentValidity}
    })
  );
  builder.addGlue(
    'class-raster',
    createClassRasterNodes(graph, `${internalId}-class-raster`, output, segmentRows, mask)
  );
  builder.addGlue('polygon-placement', placement.nodes);
  const polygonizer = builder.add(
    new GPURasterMaskPolygons({
      id: `${internalId}-polygons`,
      grid,
      input: {
        id: 'object-classes',
        format: 'uint32',
        storage: {kind: 'buffer', values: output.classIds},
        validity: output.validity
      },
      parameters: placement.parameters,
      connectivity: 4,
      output: polygons
    })
  );
  builder.addGlue(
    'complete',
    createObjectClassificationCompleteNode(
      graph,
      `${internalId}-complete`,
      output,
      featureInvalidCount
    )
  );

  const jumpCount = Math.ceil(Math.log2(cellCount));
  const watershedRoundNodes =
    method === 'minimum-spanning-forest'
      ? (watershed.maximumIterations ?? jumpCount + 1) * (5 + jumpCount)
      : 0;
  const estimatedCommandNodeCount =
    WATERSHED_FIXED_NODE_ALLOWANCE +
    watershedRoundNodes +
    zonalNodeCount +
    PATCH_METRICS_NODE_ALLOWANCE +
    inference.estimatedCommandNodeCount +
    polygonizer.estimatedCommandNodeCount +
    builder.glueStages.reduce((sum, stage) => sum + stage.nodes.length, 0);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    contributors: builder.contributors,
    outputs: output,
    intermediates: {segmentRows},
    status: {
      stages: [
        {stage: 'watershed', status: status.watershed},
        {stage: 'segment-rows', status: status.segments},
        {stage: 'features', status: {invalidCount: featureInvalidCount}},
        {stage: 'classification', status: status.classification},
        {stage: 'polygonization', status: polygons.status},
        {stage: 'object-classification', status: {complete: status.complete}}
      ]
    },
    estimatedCommandNodeCount
  };
}

function captureBand(
  id: string,
  name: string,
  band: GPURasterBand,
  grid: GPURasterMetadata
): GPURasterBand {
  validateRequirement(
    id,
    band?.storage?.kind === 'buffer' || band?.storage?.kind === 'texture',
    `${name}.storage.kind must be buffer or texture`
  );
  const captured = snapshotRasterBand(band);
  return new GPURaster({id: `${id} ${name}`, metadata: grid, bands: [captured]}).getBand(
    captured.id
  );
}

function captureObjectClassificationOutput(
  id: string,
  destinations: GPURasterObjectClassificationOutput
): GPURasterObjectClassificationOutput {
  validateRequirement(
    id,
    destinations && typeof destinations === 'object',
    'output must provide caller-owned raster, segment and polygon views'
  );
  const {status, polygons, ...planes} = captureConstructionFields(destinations, [
    'segmentLabels',
    'segmentIds',
    'features',
    'segmentPredictions',
    'segmentValidity',
    'classIds',
    'validity',
    'polygons',
    'status'
  ]);
  validateRequirement(
    id,
    status && typeof status === 'object',
    'output.status must provide watershed, segments, classification and complete views'
  );
  const capturedStatus = captureWritableStatusFields(id, status, [
    'watershed',
    'segments',
    'features',
    'classification',
    'complete'
  ]);
  for (const name of ['watershed', 'segments', 'classification'] as const) {
    validateRequirement(
      id,
      capturedStatus[name] != null && typeof capturedStatus[name] === 'object',
      `output.status.${name} must provide named uint32 scalar views`
    );
  }
  validateRequirement(
    id,
    polygons && typeof polygons === 'object',
    'output.polygons must be a caller-owned polygon port'
  );
  const {status: polygonStatus, ...polygonPlanes} = captureConstructionFields(polygons, [
    'positions',
    'ringOffsets',
    'polygonOffsets',
    'polygonClassValue',
    'polygonArea',
    'sourceFeatureRows',
    'status'
  ]);
  validateRequirement(
    id,
    polygonStatus != null && typeof polygonStatus === 'object',
    'output.polygons.status must provide named uint32 scalar views'
  );
  return {
    ...planes,
    polygons: {
      ...polygonPlanes,
      status: captureWritableStatusFields(
        id,
        polygonStatus,
        MASK_POLYGON_STATUS_FIELDS,
        'output.polygons.status'
      )
    },
    status: {
      complete: capturedStatus.complete,
      watershed: captureWritableStatusFields(
        id,
        capturedStatus.watershed,
        WATERSHED_STATUS_FIELDS,
        'output.status.watershed'
      ),
      segments: captureWritableStatusFields(
        id,
        capturedStatus.segments,
        SEGMENT_STATUS_FIELDS,
        'output.status.segments'
      ),
      features: capturedStatus.features
        ? captureWritableStatusFields(
            id,
            capturedStatus.features,
            FEATURE_STATUS_FIELDS,
            'output.status.features'
          )
        : undefined,
      classification: captureWritableStatusFields(
        id,
        capturedStatus.classification,
        CLASSIFICATION_STATUS_FIELDS,
        'output.status.classification'
      )
    }
  };
}

function getOutputViews(
  output: GPURasterObjectClassificationOutput
): Record<string, GraphDataView> {
  const {status, polygons, ...planes} = output;
  const {status: polygonStatus, ...polygonPlanes} = polygons;
  return Object.fromEntries([
    ...Object.entries(planes),
    ...Object.entries(polygonPlanes).map(([key, view]) => [`polygons.${key}`, view] as const),
    ...Object.entries(polygonStatus).map(
      ([key, view]) => [`polygons.status.${key}`, view] as const
    ),
    ...Object.entries(status.watershed).map(
      ([key, view]) => [`status.watershed.${key}`, view] as const
    ),
    ...Object.entries(status.segments).map(
      ([key, view]) => [`status.segments.${key}`, view] as const
    ),
    ...(status.features
      ? [['status.features.invalidCount', status.features.invalidCount] as const]
      : []),
    ['status.classification.invalidCount', status.classification.invalidCount],
    ['status.complete', status.complete]
  ]);
}

function validateObjectClassificationAliases(
  id: string,
  output: GPURasterObjectClassificationOutput,
  inputs: readonly (GraphDataView | undefined)[]
): void {
  const outputs = getOutputViews(output);
  const {status} = output;
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  validateDisjointWritableViews(id, {
    segmentLabels: output.segmentLabels,
    converged: status.watershed.converged
  });
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'status.watershed.iterationLimitReached': status.watershed.iterationLimitReached},
    {'status.watershed.converged': status.watershed.converged}
  );
  validateDisjointWritableViews(id, status.segments);
  const gatherWrites = {classIds: output.classIds, validity: output.validity};
  validateDisjointWritableViews(id, gatherWrites);
  validateWritableBuffersDisjointFromReadOnly(id, gatherWrites, {
    segmentPredictions: output.segmentPredictions,
    segmentValidity: output.segmentValidity
  });
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'status.complete': status.complete},
    {
      'status.watershed.converged': status.watershed.converged,
      'status.segments.overflow': status.segments.overflow,
      'status.features.invalidCount': status.features?.invalidCount,
      'status.classification.invalidCount': status.classification.invalidCount,
      'polygons.status.complete': output.polygons.status.complete
    }
  );
}

function packPolygonPlacement(
  id: string,
  grid: GPURasterMetadata,
  localOrigin: GPURasterObjectClassificationRecipeProps['localOrigin']
): Float32Array {
  try {
    return getGPURasterMaskPolygonsParameterValues({localOrigin}, grid);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`${id} ${message.replace(/^getGPURasterMaskPolygonsParameterValues /, '')}`, {
      cause: error
    });
  }
}
