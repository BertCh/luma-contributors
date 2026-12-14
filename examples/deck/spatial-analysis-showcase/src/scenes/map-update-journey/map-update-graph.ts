// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphBufferHandle as GraphBufferHandle
} from '@luma.gl/graph/api';
import {getGPUVectorFormatInfo, type GPUVectorFormat} from '@luma.gl/graph/api';
import {GPURasterThreshold, type GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  createFillNode,
  createWGSLKernelNode,
  readPackedBuffer,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {GPUClassificationAgreement} from '@luma-contributors/analysis/dataframe-analysis';
import {uploadGeoArrowGeometryPort} from '@luma-contributors/analysis/geospatial-analysis';
import {
  GPUPolygonRasterization,
  GPURasterMaskPolygons,
  GPURasterWindow,
  GPUTiledInference,
  getGPUPolygonRasterizationParameterValues,
  getGPURasterMaskPolygonsParameterValues,
  type GPURasterMaskPolygonsOutput,
  type GPUTiledInferenceModel
} from '@luma-contributors/analysis/raster-analysis';
import {
  GPUFootprintRegularization,
  GPUPointInPolygonJoin,
  GPUPredictionReconciliation,
  GPURasterMaskPolygonSimplification,
  gpuPredictionReconciliationPolygonInput,
  getGPUFootprintRegularizationParameterValues,
  getGPULineSimplificationParameterValues,
  getGPUPredictionReconciliationParameterValues,
  type GPUFootprintRegularizationInput,
  type GPUFootprintRegularizationOutput,
  type GPUPredictionReconciliationFeatureOutput,
  type GPURasterMaskPolygonSimplificationOutput
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createGraphBufferImporter} from '../../../../spatial-analysis-shared/graph-buffers';
import type {SpatialAnalysisResources} from '../../engine/resources';
import {MAP_UPDATE_ID, type prepareMapUpdateInputs} from './map-update-inputs';

type PreparedInputs = Awaited<ReturnType<typeof prepareMapUpdateInputs>>;
const POLYGON_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'ringCount',
  'requiredRingCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const;
const BACKGROUND_LABEL = 0;
const NO_ZONE = 0xffffffff;

export function createMapUpdateGraph(resources: SpatialAnalysisResources, input: PreparedInputs) {
  const graph = new GPUCommandGraph<undefined>(resources.device, {id: MAP_UPDATE_ID});
  const borrow = createGraphBufferImporter(graph);
  const buffers = new Map<GraphBufferHandle, Buffer>();

  function output<Format extends GPUVectorFormat>(name: string, format: Format, length: number) {
    const buffer = resources.createBuffer(name, length * getGPUVectorFormatInfo(format).byteLength);
    const view = borrow(buffer, format, length);
    buffers.set(view.buffer, buffer);
    return view;
  }

  function parameters(name: string, values: Float32Array) {
    return borrow(resources.createBuffer(name, values), 'float32', values.length);
  }

  function status<Field extends string>(name: string, fields: readonly Field[]) {
    return Object.fromEntries(
      fields.map(field => [field, output(`${name}-${field}`, 'uint32', 1)])
    ) as Record<Field, GraphDataView<'uint32'>>;
  }

  const {
    raster,
    windowOptions,
    cellCount,
    grid,
    localGrid,
    localOrigin,
    polygonCapacity,
    ringCapacity,
    vertexCapacity,
    candidateCapacity,
    crossingCapacity,
    cellSize
  } = input;
  const windowStatus = status('window', ['complete']);
  const window = new GPURasterWindow({
    id: `${MAP_UPDATE_ID}-window`,
    raster,
    window: windowOptions,
    output: {
      bands: [
        {
          values: output('samples', input.inputFormat, cellCount),
          validity: output('sample-validity', 'uint32', cellCount)
        }
      ],
      status: windowStatus
    }
  });
  graph.add(window);
  const band = window.raster.bands[0];
  validateRequirement(
    MAP_UPDATE_ID,
    band.storage.kind === 'buffer',
    'imagery must publish one buffer-backed band'
  );
  const floatBand =
    band.format === 'float32'
      ? (band as GPURasterBufferBand<'float32'>)
      : {
          ...band,
          format: 'float32' as const,
          storage: {kind: 'buffer' as const, values: output('float-samples', 'float32', cellCount)}
        };
  if (band.format !== 'float32') {
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${MAP_UPDATE_ID}-cast-samples`,
        operation: 'MapUpdateJourney',
        variant: 'cast-samples',
        invocationCount: cellCount,
        bindings: [
          {
            name: 'samples',
            view: band.storage.values,
            type: band.format === 'uint32' ? 'u32' : 'i32',
            access: 'read'
          },
          {name: 'floatSamples', view: floatBand.storage.values, type: 'f32', access: 'read_write'}
        ],
        body: 'floatSamples[floatSamplesOffset + index] = f32(samples[samplesOffset + index]);'
      })
    );
  }

  const labels = output('predicted-labels', 'uint32', cellCount);
  const validity = output('predicted-validity', 'uint32', cellCount);
  const inferenceStatus = status('inference', [
    'tileCount',
    'batchCount',
    'budgetLimitedBatchCount',
    'complete',
    'approximation'
  ]);
  graph.add(
    new GPUTiledInference({
      id: `${MAP_UPDATE_ID}-inference`,
      grid,
      input: [floatBand],
      tileWidth: input.tileWidth,
      tileHeight: input.tileHeight,
      halo: input.halo,
      blend: 'linear',
      maximumTileBatchByteLength: 8 * 1024 * 1024,
      model: createThresholdClassifier(
        parameters('threshold', Float32Array.of(input.threshold)),
        input.tileWidth * input.tileHeight
      ),
      output: {
        values: output('mosaic', 'float32', 2 * cellCount),
        weightSum: output('mosaic-weight', 'float32', cellCount),
        labels,
        validity,
        status: inferenceStatus
      }
    })
  );

  function polygonColumns(name: string) {
    return {
      positions: output(`${name}-positions`, 'float32x2', vertexCapacity),
      ringOffsets: output(`${name}-ring-offsets`, 'uint32', ringCapacity + 1),
      polygonOffsets: output(`${name}-polygon-offsets`, 'uint32', polygonCapacity + 1),
      polygonClassValue: output(`${name}-class`, 'uint32', polygonCapacity),
      sourceFeatureRows: output(`${name}-source-cell`, 'uint32', polygonCapacity)
    };
  }
  const mask: GPURasterMaskPolygonsOutput = {
    ...polygonColumns('mask'),
    polygonArea: output('mask-area', 'float32', polygonCapacity),
    status: status('mask', POLYGON_STATUS_FIELDS)
  };
  graph.add(
    new GPURasterMaskPolygons({
      id: `${MAP_UPDATE_ID}-mask`,
      grid,
      input: {
        id: 'prediction',
        format: 'uint32',
        storage: {kind: 'buffer', values: labels},
        validity
      },
      parameters: parameters(
        'mask-placement',
        getGPURasterMaskPolygonsParameterValues(
          {
            localOrigin,
            noDataValue: BACKGROUND_LABEL
          },
          grid
        )
      ),
      output: mask
    })
  );

  const simplified: GPURasterMaskPolygonSimplificationOutput = {
    ...polygonColumns('simplified'),
    sourcePolygonArea: output('simplified-source-area', 'float32', polygonCapacity),
    status: status('simplified', [
      ...POLYGON_STATUS_FIELDS,
      'inputIncomplete',
      'candidateOverflow',
      'approximation',
      'converged',
      'iterationLimitReached'
    ])
  };
  graph.add(
    new GPURasterMaskPolygonSimplification({
      id: `${MAP_UPDATE_ID}-simplify`,
      input: mask,
      simplifyBoundary: true,
      parameters: parameters(
        'simplification',
        getGPULineSimplificationParameterValues({
          tolerance: input.simplificationTolerance
        })
      ),
      output: simplified
    })
  );
  const regularized = output('regularized', 'uint32', polygonCapacity);
  const {polygons, prediction} = addMapUpdateRegularizedPrediction(
    graph,
    simplified,
    parameters('regularization', getMapUpdateRegularizationParameters(cellSize)),
    {
      positions: output('regularized-positions', 'float32x2', vertexCapacity),
      regularized,
      status: status('regularized', [
        'count',
        'ringCount',
        'vertexCount',
        'complete',
        'overflow',
        'inputIncomplete',
        'approximation'
      ])
    }
  );

  const {geometry: reference} = resources.track(
    uploadGeoArrowGeometryPort(graph, input.preparedReference, `${MAP_UPDATE_ID}-reference-input`)
  );
  validateRequirement(
    MAP_UPDATE_ID,
    reference.kind === 'polygons',
    'reference must upload as a packed polygon port'
  );

  // Count polygon memberships rather than lowest-row assignments so overlapping survey features
  // receive independent coverage evidence. The two queries use the same point-center convention.
  const referenceCount = input.referenceIds.length;
  const referenceCellCount = output('reference-cell-count', 'uint32', referenceCount);
  const observedCellCount = output('observed-cell-count', 'uint32', referenceCount);
  const referenceMembership = status('reference-membership', ['overflow', 'uncertainCount']);
  const observedMembership = status('observed-membership', ['overflow', 'uncertainCount']);
  if (referenceCount > 0) {
    const centers = output('image-centers', 'float32x2', cellCount);
    const observed = output('observed-image-centers', 'float32x2', cellCount);
    const cellCenter = grid.pixelInterpretation === 'area' ? 0.5 : 0;
    const step = parameters(
      'reference-membership-grid',
      Float32Array.of(localGrid.affine[0], localGrid.affine[4], cellCenter)
    );
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${MAP_UPDATE_ID}-reference-observation-centers`,
        operation: 'MapUpdateJourney',
        variant: 'reference-observation-centers',
        invocationCount: cellCount,
        constants: {WIDTH: grid.width},
        declarations: 'override WIDTH: u32;',
        bindings: [
          {name: 'validity', view: validity, type: 'u32', access: 'read'},
          {name: 'step', view: step, type: 'f32', access: 'read'},
          {name: 'centers', view: centers, type: 'f32', access: 'read_write'},
          {name: 'observed', view: observed, type: 'f32', access: 'read_write'}
        ],
        body: `
let center = step[stepOffset + 2u];
let east = (f32(index % WIDTH) + center) * step[stepOffset];
let north = (f32(index / WIDTH) + center) * step[stepOffset + 1u];
let valid = validity[validityOffset + index];
let missing = bitcast<f32>(0x7fc00000u | (valid & 0u));
centers[centersOffset + 2u * index] = east;
centers[centersOffset + 2u * index + 1u] = north;
observed[observedOffset + 2u * index] = select(missing, east, valid != 0u);
observed[observedOffset + 2u * index + 1u] = select(missing, north, valid != 0u);`
      })
    );
    for (const [name, positions, counts, diagnostics] of [
      ['all', centers, referenceCellCount, referenceMembership],
      ['observed', observed, observedCellCount, observedMembership]
    ] as const) {
      graph.add(
        new GPUPointInPolygonJoin({
          id: `${MAP_UPDATE_ID}-reference-membership-${name}`,
          points: {kind: 'points', positions},
          polygons: reference,
          candidateCapacity: input.coverageCandidateCapacity,
          boundaryRule: 'half-open',
          output: {
            pointFeatureRows: output(`reference-membership-${name}-rows`, 'uint32', cellCount),
            polygonMembershipCounts: counts,
            status: diagnostics
          }
        })
      );
    }
  } else {
    for (const [name, destinations] of [
      ['all', referenceMembership],
      ['observed', observedMembership]
    ] as const) {
      for (const [field, view] of Object.entries(destinations)) {
        graph.add(
          createFillNode(graph, {
            id: `${MAP_UPDATE_ID}-empty-membership-${name}-${field}`,
            operation: 'MapUpdateJourney',
            view,
            type: 'u32',
            value: '0u'
          })
        );
      }
    }
  }
  function featureOutput(name: string, length: number): GPUPredictionReconciliationFeatureOutput {
    return {
      matchRows: output(`${name}-match`, 'uint32', length),
      changeFlags: output(`${name}-change`, 'uint32', length),
      metrics: output(`${name}-metrics`, 'float32x3', length),
      distances: output(`${name}-distances`, 'float32x2', length),
      zoneRows: output(`${name}-zone`, 'uint32', length),
      validity: output(`${name}-validity`, 'uint32', length)
    };
  }
  const reconciliation = {
    prediction: featureOutput('prediction', polygonCapacity),
    reference: featureOutput('reference', input.referenceIds.length),
    summary: {
      counts: output('object-counts', 'uint32x3', 1),
      changeCounts: output('change-counts', 'uint32x2', 1),
      metrics: output('object-metrics', 'float32x3', 1),
      validity: output('object-validity', 'uint32', 1)
    },
    status: status('reconciliation', [
      'complete',
      'candidateOverflow',
      'invalidCount',
      'unresolvedCount',
      'approximation',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'inputIncomplete'
    ])
  };
  graph.add(
    new GPUPredictionReconciliation({
      id: `${MAP_UPDATE_ID}-reconcile`,
      ...prediction,
      reference,
      candidateCapacity,
      parameters: parameters(
        'reconciliation',
        getGPUPredictionReconciliationParameterValues({
          conflation: {
            searchDistance: Math.max(Math.abs(grid.affine[0]), Math.abs(grid.affine[4])),
            distanceScale: 3 * Math.max(Math.abs(grid.affine[0]), Math.abs(grid.affine[4]))
          },
          maximumUnshiftedDistance: cellSize / 4,
          maximumUnreshapedDistance: cellSize / 4
        })
      ),
      output: reconciliation
    })
  );

  const referenceOverflow = output('reference-overflow', 'uint32', 1);
  const referenceCrossingCount = output('reference-crossing-count', 'uint32', 1);
  const referenceLabels = output('reference-labels', 'uint32', cellCount);
  const agreementMask = output('agreement-mask', 'uint32', cellCount);
  const referenceZones = output('reference-zones', 'uint32', cellCount);
  if (input.referenceIds.length > 0) {
    graph.add(
      new GPUPolygonRasterization({
        ...reference,
        id: `${MAP_UPDATE_ID}-reference-coverage`,
        grid: localGrid,
        parameters: parameters(
          'reference-placement',
          getGPUPolygonRasterizationParameterValues(localGrid)
        ),
        crossingCapacity,
        output: {
          zones: referenceZones,
          status: {overflow: referenceOverflow, crossingCount: referenceCrossingCount}
        }
      })
    );
  } else {
    for (const [name, view, value] of [
      ['zones', referenceZones, `${NO_ZONE}u`],
      ['overflow', referenceOverflow, '0u'],
      ['crossing-count', referenceCrossingCount, '0u']
    ] as const) {
      graph.add(
        createFillNode(graph, {
          id: `${MAP_UPDATE_ID}-empty-reference-${name}`,
          operation: 'MapUpdateJourney',
          view,
          type: 'u32',
          value
        })
      );
    }
  }

  graph.add(
    createWGSLKernelNode(graph, {
      id: `${MAP_UPDATE_ID}-reference-labels`,
      operation: 'MapUpdateJourney',
      variant: 'reference-labels',
      invocationCount: cellCount,
      bindings: [
        {name: 'zones', view: referenceZones, type: 'u32', access: 'read'},
        {name: 'overflow', view: referenceOverflow, type: 'u32', access: 'read'},
        {name: 'predictionComplete', view: inferenceStatus.complete, type: 'u32', access: 'read'},
        {name: 'labels', view: referenceLabels, type: 'u32', access: 'read_write'},
        {name: 'agreementMask', view: agreementMask, type: 'u32', access: 'read_write'}
      ],
      body: `
labels[labelsOffset + index] = select(0u, 1u, zones[zonesOffset + index] != 0xffffffffu);
agreementMask[agreementMaskOffset + index] = select(0u, 1u,
  overflow[overflowOffset] == 0u && predictionComplete[predictionCompleteOffset] == 1u);`
    })
  );
  const agreement = {
    confusionMatrix: output('confusion-matrix', 'float32', 4),
    support: output('pixel-support', 'float32', 2),
    precision: output('pixel-precision', 'float32', 2),
    recall: output('pixel-recall', 'float32', 2),
    f1: output('pixel-f1', 'float32', 2),
    intersectionOverUnion: output('pixel-iou', 'float32', 2),
    validity: output('pixel-metric-validity', 'uint32', 2),
    overallAccuracy: output('pixel-accuracy', 'float32', 1),
    kappa: output('pixel-kappa', 'float32', 1),
    status: status('agreement', ['validCount', 'invalidCount', 'complete', 'code'])
  };
  graph.add(
    new GPUClassificationAgreement({
      id: `${MAP_UPDATE_ID}-agreement`,
      classOrder: [0, 1],
      mask: agreementMask,
      columns: {
        referenceLabels: {values: referenceLabels},
        predictedLabels: {values: labels, mask: validity}
      },
      output: agreement
    })
  );

  const words = (view: GraphDataView, count = (view.length * view.rowByteLength) / 4) =>
    readPackedBuffer(buffers.get(view.buffer)!, view.byteOffset, 'uint32', count);
  const floats = (view: GraphDataView, count = (view.length * view.rowByteLength) / 4) =>
    readPackedBuffer(buffers.get(view.buffer)!, view.byteOffset, 'float32', count);
  async function readStatus<Field extends string>(views: Record<Field, GraphDataView<'uint32'>>) {
    const values = await Promise.all(
      (Object.keys(views) as Field[]).map(
        async field => [field, (await words(views[field]))[0]] as const
      )
    );
    return Object.fromEntries(values) as Record<Field, number>;
  }
  return {
    graph,
    words,
    floats,
    readStatus,
    labels,
    validity,
    polygons,
    regularized,
    reconciliation,
    agreement,
    referenceCellCount,
    observedCellCount,
    stages: {
      window: windowStatus,
      inference: inferenceStatus,
      mask: mask.status,
      simplification: simplified.status,
      regularization: polygons.status,
      referenceCoverage: {overflow: referenceOverflow, crossingCount: referenceCrossingCount},
      referenceMembership,
      observedMembership,
      reconciliation: reconciliation.status,
      agreement: agreement.status
    }
  };
}

export function getMapUpdateRegularizationParameters(cellSize: number): Float32Array {
  return getGPUFootprintRegularizationParameterValues({
    angleTolerance: Math.PI / 18,
    maximumDisplacement: cellSize / 4
  });
}

export function addMapUpdateRegularizedPrediction<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  input: GPUFootprintRegularizationInput,
  parameters: GraphDataView<'float32'>,
  output: GPUFootprintRegularizationOutput
) {
  const regularizer = new GPUFootprintRegularization({
    id: `${MAP_UPDATE_ID}-square`,
    input,
    parameters,
    output
  });
  graph.add(regularizer);
  const polygons = regularizer.polygons;
  const predictionId = `${MAP_UPDATE_ID}-prediction-offsets`;
  graph.add(gpuPredictionReconciliationPolygonInput, {
    id: predictionId,
    polygonCount: polygons.status.count,
    polygons
  });
  const prediction = graph.getContribution(predictionId, gpuPredictionReconciliationPolygonInput);
  return {polygons, prediction};
}

/** Point classifier with a radius of zero. Missing texels keep the tile runner's NaN sentinel. */
function createThresholdClassifier(
  threshold: GraphDataView<'float32'>,
  maximumTileCellCount: number
): GPUTiledInferenceModel {
  return {
    predictionChannelCount: 2,
    receptiveFieldRadius: 0,
    maximumCommandNodeCount: 2,
    scratchByteLengths: [maximumTileCellCount * Uint32Array.BYTES_PER_ELEMENT],
    addTileToGraph(graph, {id, tile, input, validity, prediction, scratch}) {
      const {width, height} = tile.grid;
      const cellCount = width * height;
      const classes = graph.createDataView(scratch[0].buffer, {
        format: 'uint32',
        byteOffset: scratch[0].byteOffset,
        length: cellCount
      });
      new GPURasterThreshold({
        id: `${id}-threshold`,
        width,
        height,
        threshold,
        operation: 'above',
        inclusive: false,
        input: {
          id: 'calibrated-image',
          format: 'float32',
          storage: {kind: 'buffer', values: input},
          validity
        },
        output: classes
      }).addToGraph(graph);
      graph.add(
        createWGSLKernelNode(graph, {
          id: `${id}-pack-scores`,
          operation: 'MapUpdateJourney',
          variant: 'pack-scores',
          invocationCount: cellCount,
          constants: {TILE_CELL_COUNT: cellCount},
          declarations: 'override TILE_CELL_COUNT: u32;',
          bindings: [
            {name: 'classes', view: classes, type: 'u32', access: 'read'},
            {name: 'validity', view: validity, type: 'u32', access: 'read'},
            {name: 'prediction', view: prediction, type: 'f32', access: 'read_write'}
          ],
          body: `
if (validity[validityOffset + index] == 0u) { return; }
let building = classes[classesOffset + index] != 0u;
prediction[predictionOffset + index] = select(1.0, 0.0, building);
prediction[predictionOffset + TILE_CELL_COUNT + index] = select(0.0, 1.0, building);`
        })
      );
    }
  };
}
