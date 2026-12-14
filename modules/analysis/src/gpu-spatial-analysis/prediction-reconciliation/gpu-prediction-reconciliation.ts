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
} from '../../analysis-core/contracts/spatial-context';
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
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {EDGE_WORDS, FEATURE_HEADER_WORDS} from '../feature-conflation/feature-conflation-kernels';
import {validateSpatialJoinBindings} from '../spatial-join/spatial-join-binding-preflight';
import {validateSpatialJoinGeometry} from '../spatial-join/spatial-join-geometry';
import {
  RECONCILIATION_COUNT_WORDS,
  RECONCILIATION_FEATURE_WORDS
} from './prediction-reconciliation-kernels';
import {getPredictionReconciliationNodes} from './prediction-reconciliation-nodes';
import {
  GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH,
  GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH,
  MAXIMUM_FEATURES_PER_SIDE,
  PREDICTION_RECONCILIATION_ID
} from './prediction-reconciliation-parameters';
import {
  RECONCILIATION_INPUT_STATUS_FIELDS,
  type GPUPredictionReconciliationProps,
  type GPUPredictionReconciliationZones
} from './prediction-reconciliation-types';

// Inherited conflation limits bound feature preparation, index sizes and pair refinement.
const MAXIMUM_VERTICES_PER_FEATURE = 64;
const MAXIMUM_CANDIDATE_PAIRS = 262144;
const MAXIMUM_ITERATIONS = 256;
// Keep the dense zone count table bounded like one side of the comparison.
const MAXIMUM_ZONES = 16384;
// Pixel coordinates must have exactly representable integer bounds in float32.
const MAXIMUM_ZONE_CELLS = 2 ** 24;
// Upper bound for the conflation index, fixed stages, and label flattening, plus this contributor's kernels.
const FIXED_COMMAND_NODE_ALLOWANCE = 256;
// One page and one packed query chunk, including BVH, scans and exact containment.
const POLYGON_ZONE_COMMAND_NODE_ALLOWANCE = 6000;
// The published dense count primitive uses 256 lanes for each clear and accumulation pass.
const GROUP_AGGREGATION_WORKGROUP_SIZE = 256;

const GEOMETRY_FIELDS = [
  'kind',
  'positions',
  'featureOffsets',
  'polygonOffsets',
  'ringOffsets',
  'sourceIds'
] as const;
const FEATURE_FORMATS = {
  matchRows: 'uint32',
  changeFlags: 'uint32',
  metrics: 'float32x3',
  distances: 'float32x2',
  zoneRows: 'uint32',
  validity: 'uint32'
} as const;
const SUMMARY_FORMATS = {
  counts: 'uint32x3',
  changeCounts: 'uint32x2',
  metrics: 'float32x3',
  validity: 'uint32'
} as const;
const STATUS_FIELDS = [
  'complete',
  'candidateOverflow',
  'invalidCount',
  'unresolvedCount',
  'approximation',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'inputIncomplete'
] as const;

function captureZones(
  id: string,
  zones: GPUPredictionReconciliationZones | undefined
): GPUPredictionReconciliationZones | undefined {
  if (zones === undefined) return undefined;
  const {kind} = zones;
  validateRequirement(
    id,
    kind === 'raster' || kind === 'polygons',
    'zones.kind must be raster or polygons'
  );
  if (kind === 'polygons') {
    const source = captureConstructionFields(zones, ['geometry', 'candidateCapacity']);
    return Object.freeze({
      kind,
      ...source,
      geometry: captureConstructionFields(source.geometry, GEOMETRY_FIELDS)
    });
  }
  const source = captureConstructionFields(zones, ['grid', 'band', 'zoneCount', 'parameters']);
  const band = captureConstructionFields(source.band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  return Object.freeze({
    kind: 'raster',
    ...source,
    grid: captureConstructionFields(source.grid, ['width', 'height', 'pixelInterpretation']),
    band: Object.freeze({
      ...band,
      storage: captureConstructionFields(band.storage, ['kind', 'values'])
    })
  });
}

function getInputViews(
  props: GPUPredictionReconciliationProps
): Record<string, GraphDataView | undefined> {
  const views: Record<string, GraphDataView | undefined> = {
    parameters: props.parameters,
    predictionCount: props.predictionCount
  };
  for (const [name, geometry] of [
    ['prediction', props.prediction],
    ['reference', props.reference],
    ['zones.geometry', props.zones?.kind === 'polygons' ? props.zones.geometry : undefined]
  ] as const) {
    for (const field of [
      'positions',
      'featureOffsets',
      'polygonOffsets',
      'ringOffsets',
      'sourceIds'
    ] as const) {
      views[`${name}.${field}`] = geometry?.[field];
    }
  }
  for (const name of ['predictionStatus', 'referenceStatus'] as const) {
    for (const field of RECONCILIATION_INPUT_STATUS_FIELDS)
      views[`${name}.${field}`] = props[name]?.[field];
  }
  if (props.zones?.kind === 'raster') {
    views['zones.parameters'] = props.zones.parameters;
    views['zones.band.storage.values'] = props.zones.band.storage.values;
    views['zones.band.validity'] = props.zones.band.validity;
  }
  return views;
}

function validateColumn(
  id: string,
  name: string,
  view: GraphDataView,
  format:
    | (typeof FEATURE_FORMATS)[keyof typeof FEATURE_FORMATS]
    | (typeof SUMMARY_FORMATS)[keyof typeof SUMMARY_FORMATS]
    | 'float32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}

function validateZones(id: string, zones: GPUPredictionReconciliationZones | undefined): number {
  if (!zones) return 0;
  if (zones.kind === 'polygons') {
    validateRequirement(
      id,
      zones.geometry.kind === 'polygons',
      'zones.geometry.kind must be polygons'
    );
    validateSpatialJoinGeometry(id, 'zones.geometry', zones.geometry);
    validateCapacity(
      id,
      'zones.candidateCapacity',
      zones.candidateCapacity,
      1,
      MAXIMUM_CANDIDATE_PAIRS
    );
    const zoneCount = zones.geometry.featureOffsets.length - 1;
    validateCapacity(id, 'zones.geometry feature count', zoneCount, 1, MAXIMUM_ZONES);
    return zoneCount;
  }

  const {grid, band, parameters, zoneCount} = zones;
  validateCapacity(id, 'zones.grid.width', grid.width, 1, MAXIMUM_ZONE_CELLS);
  validateCapacity(id, 'zones.grid.height', grid.height, 1, MAXIMUM_ZONE_CELLS);
  const cellCount = grid.width * grid.height;
  validateMaximumCount(id, 'zones.grid cell count', cellCount, MAXIMUM_ZONE_CELLS);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'zones.grid.pixelInterpretation must be area or point'
  );
  validateCapacity(id, 'zones.zoneCount', zoneCount, 1, MAXIMUM_ZONES);
  validateRequirement(
    id,
    band.format === 'uint32' && band.storage.kind === 'buffer',
    'zones.band must use a uint32 storage buffer'
  );
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    'zones.band.id must be a nonempty string'
  );
  validateRequirement(
    id,
    (band.scale ?? 1) === 1 && (band.offset ?? 0) === 0,
    'zones.band scale and offset must be 1 and 0 for dense zone labels'
  );
  if (band.noDataValue !== undefined) {
    validateCapacity(id, 'zones.band.noDataValue', band.noDataValue, 0, 0xffffffff);
  }
  validateColumn(id, 'zones.band.storage.values', band.storage.values, 'uint32', cellCount);
  if (band.validity !== undefined) {
    validateColumn(id, 'zones.band.validity', band.validity, 'uint32', cellCount);
  }
  validateColumn(
    id,
    'zones.parameters',
    parameters,
    'float32',
    GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH
  );
  return zoneCount;
}

/**
 * Compares two packed polygon datasets in a common native planar frame.
 *
 * Mutual-best conflation supplies one-to-one correspondence. Area overlap scores are feature-level;
 * summary scores use object counts. A match belongs to the reference centroid's zone, and unmatched
 * features belong to their own centroid's zone. Missing zone assignments still count globally.
 *
 * Compile-time: view shapes and identities, spatial context, candidate and iteration capacities,
 * vertex bound, and zone mode, dimensions, pixel convention and band metadata.
 * Per-frame: all view contents, including the optional live prediction count and matching,
 * change and raster affine parameters.
 * Use addGPUPredictionReconciliationPolygonInput to add identity feature offsets to polygonizer output.
 * Inputs must obey conflation's simple-ring, hole and multipolygon topology preconditions.
 */
export class GPUPredictionReconciliation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUPredictionReconciliationProps>;
  readonly spatialContext: GPUSpatialContext;
  /** Prediction view capacity when props.predictionCount is supplied, otherwise the fixed count. */
  readonly predictionCount: number;
  readonly referenceCount: number;
  readonly zoneCount: number;
  readonly maximumVerticesPerFeature: number;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly inputViews: Record<string, GraphDataView | undefined>;
  private readonly outputViews: Record<string, GraphDataView>;

  constructor(props: GPUPredictionReconciliationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'prediction',
      'predictionCount',
      'reference',
      'predictionStatus',
      'referenceStatus',
      'parameters',
      'candidateCapacity',
      'maximumVerticesPerFeature',
      'maximumIterations',
      'zones',
      'output'
    ]);
    const id = snapshot.id ?? PREDICTION_RECONCILIATION_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, snapshot.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });

    const destinations = captureConstructionFields(snapshot.output, [
      'prediction',
      'reference',
      'summary',
      'zones',
      'status'
    ]);
    const captureFeature = (feature: typeof destinations.prediction) =>
      captureConstructionFields(feature, [
        'matchRows',
        'changeFlags',
        'metrics',
        'distances',
        'zoneRows',
        'validity'
      ]);
    const captureSummary = (summary: typeof destinations.summary) =>
      captureConstructionFields(summary, ['counts', 'changeCounts', 'metrics', 'validity']);
    const output = Object.freeze({
      prediction: captureFeature(destinations.prediction),
      reference: captureFeature(destinations.reference),
      summary: captureSummary(destinations.summary),
      zones: destinations.zones && captureSummary(destinations.zones),
      status: captureWritableStatusFields(id, destinations.status, STATUS_FIELDS)
    });
    const zones = captureZones(id, snapshot.zones);
    this.props = Object.freeze({
      ...snapshot,
      prediction: captureConstructionFields(snapshot.prediction, GEOMETRY_FIELDS),
      reference: captureConstructionFields(snapshot.reference, GEOMETRY_FIELDS),
      predictionStatus:
        snapshot.predictionStatus &&
        captureConstructionFields(snapshot.predictionStatus, RECONCILIATION_INPUT_STATUS_FIELDS),
      referenceStatus:
        snapshot.referenceStatus &&
        captureConstructionFields(snapshot.referenceStatus, RECONCILIATION_INPUT_STATUS_FIELDS),
      spatialContext: this.spatialContext,
      zones,
      output
    });

    for (const side of ['prediction', 'reference'] as const) {
      const geometry = this.props[side];
      validateRequirement(id, geometry.kind === 'polygons', `${side}.kind must be polygons`);
      validateSpatialJoinGeometry(id, side, geometry, {allowEmpty: true});
      validateCapacity(
        id,
        `${side} feature count`,
        geometry.featureOffsets.length - 1,
        0,
        MAXIMUM_FEATURES_PER_SIDE
      );
    }
    this.predictionCount = this.props.prediction.featureOffsets.length - 1;
    this.referenceCount = this.props.reference.featureOffsets.length - 1;
    this.zoneCount = validateZones(id, zones);
    validateRequirement(
      id,
      Boolean(zones) === Boolean(output.zones),
      'output.zones must be supplied exactly when zones is supplied'
    );
    validateCapacity(
      id,
      'candidateCapacity',
      snapshot.candidateCapacity,
      1,
      MAXIMUM_CANDIDATE_PAIRS
    );
    this.maximumVerticesPerFeature =
      snapshot.maximumVerticesPerFeature ?? MAXIMUM_VERTICES_PER_FEATURE;
    validateCapacity(
      id,
      'maximumVerticesPerFeature',
      this.maximumVerticesPerFeature,
      3,
      MAXIMUM_VERTICES_PER_FEATURE
    );
    this.maximumIterations = snapshot.maximumIterations ?? 32;
    validateCapacity(id, 'maximumIterations', this.maximumIterations, 0, MAXIMUM_ITERATIONS);
    this.estimatedCommandNodeCount =
      FIXED_COMMAND_NODE_ALLOWANCE +
      4 * this.maximumIterations +
      (zones?.kind === 'polygons' ? POLYGON_ZONE_COMMAND_NODE_ALLOWANCE : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateColumn(
      id,
      'parameters',
      snapshot.parameters,
      'float32',
      GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH
    );
    if (snapshot.predictionCount !== undefined) {
      validateColumn(id, 'predictionCount', snapshot.predictionCount, 'uint32', 1);
    }
    for (const name of ['predictionStatus', 'referenceStatus'] as const) {
      const status = this.props[name];
      for (const field of RECONCILIATION_INPUT_STATUS_FIELDS) {
        const view = status?.[field];
        if (view !== undefined) validateColumn(id, `${name}.${field}`, view, 'uint32', 1);
      }
    }

    this.outputViews = {};
    for (const [side, length] of [
      ['prediction', this.predictionCount],
      ['reference', this.referenceCount]
    ] as const) {
      for (const field of Object.keys(FEATURE_FORMATS) as (keyof typeof FEATURE_FORMATS)[]) {
        const name = `output.${side}.${field}`;
        const view = output[side][field];
        validateColumn(id, name, view, FEATURE_FORMATS[field], length);
        this.outputViews[name] = view;
      }
    }
    for (const [name, summary, length] of [
      ['summary', output.summary, 1],
      ['zones', output.zones, this.zoneCount]
    ] as const) {
      if (summary === undefined) continue;
      for (const field of Object.keys(SUMMARY_FORMATS) as (keyof typeof SUMMARY_FORMATS)[]) {
        const path = `output.${name}.${field}`;
        const view = summary[field];
        validateColumn(id, path, view, SUMMARY_FORMATS[field], length);
        this.outputViews[path] = view;
      }
    }
    for (const field of STATUS_FIELDS) {
      const name = `output.status.${field}`;
      const view = output.status[field];
      validateColumn(id, name, view, 'uint32', 1);
      this.outputViews[name] = view;
    }
    this.inputViews = getInputViews(this.props);
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    validateDisjointWritableViews(id, this.outputViews, {strictAlignedBindings: true});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, predictionCount, referenceCount, zoneCount, props} = this;
    const views = {...this.inputViews, ...this.outputViews};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateMaximumCount(
      id,
      'storage bindings per pass',
      8,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'summary count workgroup size',
      GROUP_AGGREGATION_WORKGROUP_SIZE,
      Math.min(
        graph.device.limits.maxComputeWorkgroupSizeX,
        graph.device.limits.maxComputeInvocationsPerWorkgroup
      )
    );
    const rowCount = Math.max(1, predictionCount + referenceCount);
    const featureStride = FEATURE_HEADER_WORDS + EDGE_WORDS * this.maximumVerticesPerFeature;
    validateSpatialJoinBindings(graph, id, views, {
      'feature preparation': Math.max(1, predictionCount, referenceCount) * featureStride * 4,
      'candidate pair distances': props.candidateCapacity * 16,
      'prepared centroids': rowCount * 16,
      'feature results': rowCount * RECONCILIATION_FEATURE_WORDS * 4,
      'summary keys': rowCount * (zoneCount ? 6 : 3) * 4,
      'summary counts': (zoneCount + 1) * RECONCILIATION_COUNT_WORDS * 4,
      ...(props.predictionCount
        ? {'masked prediction feature offsets': (predictionCount + 1) * 4}
        : {}),
      ...(props.zones?.kind === 'polygons'
        ? {
            'polygon zone candidate page': props.zones.candidateCapacity * 8,
            'local polygon zone positions': props.zones.geometry.positions.length * 8
          }
        : {})
    });
    return getPredictionReconciliationNodes(graph, this, featureStride);
  }
}
