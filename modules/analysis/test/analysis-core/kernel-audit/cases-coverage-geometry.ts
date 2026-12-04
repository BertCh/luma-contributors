// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';

import {
  GPUNormalizeGeometry,
  GPUCanonicalGeometryEquality,
  GPUVectorStraightSkeleton,
  GPUOffsetCurveComponents,
  GPUNormalizePolygons,
  GPUCanonicalPolygonEquality,
  GPUSubdividePolygons,
  GPUPolygonPrecisionReduction,
  GPULinePrecisionReduction,
  GPUSegmentSnap,
  GPULineLoopRemoval,
  GPURatioConcaveHull,
  GPUMaximumInscribedCircle,
  GPUConvexStraightSkeleton
} from '../../../src/gpu-spatial-analysis/geometry-refinement/index';
import {
  ABSOLUTE_POSE_PARAMETER_LENGTH,
  ABSOLUTE_POSE_TRANSFORM_LENGTH,
  DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT,
  getMeshDifferentialEntryCapacity,
  GPUMeshDifferentialOperators,
  GPUMeshHelmholtzHodge,
  GPUMeshSimplification,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT,
  GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH,
  GPUMeshSampling,
  GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT,
  GPU_MESH_SAMPLING_PARAMETER_LENGTH,
  type GPUMeshSamplingProps,
  GPUMeshMeasures,
  GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT,
  GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT,
  MESH_DIFFERENTIAL_MAXIMUM_ITERATIONS,
  MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT,
  MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT,
  MESH_DIFFERENTIAL_PARAMETER_LENGTH,
  GPUAntimeridianLineCut,
  GPUBufferSurfaceWithMembership,
  GPUPolygonOverlayWithMembership,
  GPUAbsolutePoseConsensus,
  GPUCartogramQualityReport,
  GPUFeatureConflation,
  GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH,
  GPUFeatureDisplacement,
  GPUPredictionReconciliation,
  GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH,
  GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH,
  type GPUPredictionReconciliationProps,
  GPUBinaryExtentAgreement,
  GPUObjectAgreement,
  getGPUBinaryExtentAgreementParameterValues,
  GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH,
  GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT,
  GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH,
  type GPUObjectAgreementProps,
  GPUFlowCartogram,
  GPUGeometryQuantization,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES,
  GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX,
  GPUMapBufferClosing,
  GPUMapGeneralization,
  GPULabelConflictGraph,
  GPULinearNetworkConflation,
  GPUObjectLineage,
  GPUPointLabelPlacement,
  GPUProbabilisticGeometry,
  PROBABILISTIC_GEOMETRY_PARAMETER_LENGTH,
  type GPUProbabilisticGeometryOutput,
  type GPUProbabilisticGeometryPredicate,
  GPUTemporalLabelPlacement,
  GPUWindingNumber,
  GPU_FEATURE_CONFLATION_PARAMETER_LENGTH,
  GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH,
  GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS,
  GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH,
  GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH,
  GPU_MAP_GENERALIZATION_PARAMETER_LENGTH,
  GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_ITERATIONS,
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT,
  GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH,
  GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET,
  MAXIMUM_CARTOGRAM_QUALITY_CROSSING_PAIRS,
  MAXIMUM_CARTOGRAM_QUALITY_GRADIENT_COUNT,
  MAXIMUM_CARTOGRAM_QUALITY_TOPOLOGY_GRID_SIZE,
  MAXIMUM_CARTOGRAM_QUALITY_VERTEX_COUNT,
  MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS
} from '../../../src/gpu-spatial-analysis/index';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';
import {
  MAXIMUM_EPOCH_COUNT as MAXIMUM_LINEAGE_EPOCH_COUNT,
  MAXIMUM_EVENT_CAPACITY as MAXIMUM_LINEAGE_EVENT_CAPACITY,
  MAXIMUM_EVENT_SLOT_COUNT as MAXIMUM_LINEAGE_EVENT_SLOT_COUNT,
  MAXIMUM_OBSERVATION_COUNT as MAXIMUM_LINEAGE_OBSERVATION_COUNT,
  MAXIMUM_TRANSITION_PAIR_CAPACITY as MAXIMUM_LINEAGE_TRANSITION_PAIR_CAPACITY
} from '../../../src/gpu-spatial-analysis/object-lineage/object-lineage-parameters';
import {
  createLineageOutput,
  createLineageProps,
  type LineageTestView
} from '../../gpu-spatial-analysis/object-lineage/object-lineage-fixture';
import {
  MAXIMUM_PROBABILISTIC_GEOMETRY_COPIED_ROWS,
  MAXIMUM_PROBABILISTIC_GEOMETRY_DRAW_COUNT,
  MAXIMUM_PROBABILISTIC_GEOMETRY_PAIR_COUNT,
  MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR,
  MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR,
  MAXIMUM_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT
} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters';
import {createCartogramOutputViews} from '../../gpu-spatial-analysis/cartogram-quality/cartogram-quality-test-views';
import {createCodecOutput} from '../../gpu-spatial-analysis/geometry-quantization/geometry-quantization-test-utils';
import {createTopologyOutput} from '../../gpu-spatial-analysis/geometry-refinement/topology-output';
import {createTemporalOutput} from '../../gpu-spatial-analysis/temporal-label-placement/temporal-label-placement-fixture';
import {
  makeCutOutput,
  makeOverlayOutput
} from '../../gpu-spatial-analysis/geometry-capabilities/geometry-capabilities-fixtures';
import {makeBufferMembershipOutput} from '../../gpu-spatial-analysis/geometry-capabilities/buffer-provenance-fixture';
import {makeMeshMeasuresOutput} from '../../gpu-spatial-analysis/mesh-measures/mesh-measures-fixture';
import {MESH_FRAME} from '../../gpu-spatial-analysis/mesh-measures/mesh-measures-reference';

const cases: KernelAuditCase[] = [];
function add(exportName: string, name: string, build: KernelAuditCase['build']) {
  cases.push({exportName, name, build});
}
function polygons(context: KernelAuditContext, vertices = 128) {
  return {
    positions: context.view('float32x2', vertices),
    ringOffsets: context.view('uint32', 5),
    polygonOffsets: context.view('uint32', 3),
    featureOffsets: context.view('uint32', 3)
  };
}
add(
  'GPUNormalizePolygons',
  'multi-feature polygons with holes and canonical part ordering',
  context => {
    const input = polygons(context);
    context.graph.add(
      new GPUNormalizePolygons({
        ...input,
        output: {
          positions: context.view('float32x2', 128),
          ringOffsets: context.view('uint32', 5),
          polygonOffsets: context.view('uint32', 3)
        }
      })
    );
  }
);
add(
  'GPUCanonicalPolygonEquality',
  'two independent geometries, nonzero coordinate tolerance',
  context => {
    context.graph.add(
      new GPUCanonicalPolygonEquality({
        left: polygons(context),
        right: polygons(context),
        tolerance: 1e-5,
        output: context.view('uint32', 2)
      })
    );
  }
);
add(
  'GPUSubdividePolygons',
  'maximum 128-vertex convex pieces, multi-feature holes, bounded work',
  context => {
    context.graph.add(
      new GPUSubdividePolygons({
        ...polygons(context),
        maximumVertices: 128,
        maximumWork: 4096,
        output: {
          positions: context.view('float32x2', 128 * 128),
          pieces: context.view('uint32x4', 128),
          status: context.view('uint32x4', 1)
        }
      })
    );
  }
);
add('GPUSubdividePolygons', 'rectilinear work queue and clipped bounded pieces', context => {
  context.graph.add(
    new GPUSubdividePolygons({
      ...polygons(context),
      method: 'rectilinear',
      maximumVertices: 4,
      maximumSplits: 65536,
      output: {
        positions: context.view('float32x2', 512),
        pieces: context.view('uint32x4', 128),
        status: context.view('uint32x4', 1)
      }
    })
  );
});
for (const mode of ['valid-output', 'keep-collapsed'] as const) {
  add(
    'GPUPolygonPrecisionReduction',
    `${mode}, hot-pixel topology with source IDs and uncertainty outputs`,
    context => {
      const output = createTopologyOutput(context.view);
      for (const status of [
        output.status,
        output.nodedSegments.status,
        output.directedEdges.status
      ]) {
        status.uncertainCount = context.view('uint32', 1);
      }
      context.graph.add(
        new GPUPolygonPrecisionReduction({
          polygons: {
            kind: 'polygons',
            ...polygons(context, 16),
            sourceIds: context.view('uint32', 2)
          },
          intersectionCapacity: 64,
          gridSize: 0.5,
          mode,
          lattice: context.view('float32', 4),
          output
        })
      );
    }
  );
  add('GPULinePrecisionReduction', `${mode}, multiple lines with non-binary grid`, context => {
    context.graph.add(
      new GPULinePrecisionReduction({
        positions: context.view('float32x2', 128),
        lineOffsets: context.view('uint32', 17),
        gridSize: 0.1,
        mode,
        output: {
          positions: context.view('float32x2', 128),
          lineOffsets: context.view('uint32', 17),
          status: context.view('uint32', 16)
        }
      })
    );
  });
}
add(
  'GPUSegmentSnap',
  'all outputs including validity, reference insertions and endpoint snapping',
  context => {
    context.graph.add(
      new GPUSegmentSnap({
        positions: context.view('float32x2', 128),
        lineOffsets: context.view('uint32', 17),
        referencePositions: context.view('float32x2', 128),
        tolerance: 0.5,
        maximumVerticesPerLine: 128,
        output: {
          positions: context.view('float32x2', 2048),
          sourceEdges: context.view('uint32', 2048),
          counts: context.view('uint32x4', 16),
          validity: context.view('uint32', 16),
          issueCode: context.view('uint32', 16)
        }
      })
    );
  }
);
add(
  'GPULineLoopRemoval',
  'exact noding and chronological loop erasure across multiple lines',
  context => {
    context.graph.add(
      new GPULineLoopRemoval({
        lines: {
          kind: 'lines',
          positions: context.view('float32x2', 128),
          lineOffsets: context.view('uint32', 17)
        },
        intersectionCapacity: 256,
        output: {
          positions: context.view('float32x2', 1024),
          lineOffsets: context.view('uint32', 17),
          sourceEdges: context.view('uint32', 1024),
          status: context.view('uint32x4', 1)
        }
      })
    );
  }
);
for (const allowHoles of [false, true]) {
  add('GPURatioConcaveHull', `border erosion with allowHoles=${allowHoles}`, context => {
    const capacity = 2 * 128 - 5;
    context.graph.add(
      new GPURatioConcaveHull({
        positions: context.view('float32x2', 128),
        ratio: 0.2,
        allowHoles,
        maximumIterations: capacity,
        output: {
          triangles: context.view('uint32x3', capacity),
          triangleValidity: context.view('uint32', capacity),
          boundaryEdges: context.view('uint32x2', capacity * 3),
          edgeValidity: context.view('uint32', capacity * 3),
          status: {converged: context.view('uint32', 1)}
        }
      })
    );
  });
}
add(
  'GPUMaximumInscribedCircle',
  'maximum 4096 live cells, holes and multiple features, every output',
  context => {
    context.graph.add(
      new GPUMaximumInscribedCircle({
        ...polygons(context),
        tolerance: 1e-5,
        cellCapacity: 4096,
        maximumIterations: 65536,
        output: {
          circles: context.view('float32x4', 2),
          witnesses: context.view('float32x2', 2),
          status: context.view('uint32', 2)
        }
      })
    );
  }
);
add(
  'GPUConvexStraightSkeleton',
  'maximum 64 vertices and 128 events, inward offset and full provenance',
  context => {
    context.graph.add(
      new GPUConvexStraightSkeleton({
        positions: context.view('float32x2', 128),
        ringOffsets: context.view('uint32', 3),
        maximumVertices: 64,
        maximumIterations: 128,
        segmentCapacity: 128,
        offsetDistance: 0.5,
        eventTolerance: 1e-6,
        output: {
          segments: context.view('float32x4', 256),
          sourceEdges: context.view('uint32x2', 256),
          offsetPositions: context.view('float32x2', 128),
          status: context.view('uint32x4', 2)
        }
      })
    );
  }
);

add('GPUNormalizeGeometry', 'nested mixed tree with explicit node statuses', context => {
  context.graph.add(
    new GPUNormalizeGeometry({
      positions: context.view('float32x2', 256),
      nodes: context.view('uint32x4', 128),
      children: context.view('uint32', 128),
      output: {
        positions: context.view('float32x2', 256),
        children: context.view('uint32', 128),
        status: context.view('uint32', 128)
      }
    })
  );
});
add(
  'GPUCanonicalGeometryEquality',
  'paired mixed roots, tolerance and nonfinite status',
  context => {
    const tree = () => ({
      positions: context.view('float32x2', 256),
      nodes: context.view('uint32x4', 128),
      children: context.view('uint32', 128)
    });
    context.graph.add(
      new GPUCanonicalGeometryEquality({
        left: tree(),
        right: tree(),
        pairs: context.view('uint32x2', 128),
        tolerance: 1e-6,
        output: context.view('uint32', 128)
      })
    );
  }
);
add(
  'GPUVectorStraightSkeleton',
  'maximum1024vertices4096events,holes and full offset links',
  context => {
    context.graph.add(
      new GPUVectorStraightSkeleton({
        ...polygons(context, 1024),
        maximumVertices: 1024,
        maximumEvents: 4096,
        segmentCapacity: 8192,
        offsetDistance: 0.25,
        output: {
          segments: context.view('float32x4', 16384),
          sourceEdges: context.view('uint32x2', 16384),
          offsetPositions: context.view('float32x2', 18432),
          offsetLinks: context.view('uint32x2', 18432),
          status: context.view('uint32x4', 2)
        }
      })
    );
  }
);
add('GPUOffsetCurveComponents', 'noding,side/distance selection,multipart provenance', context => {
  const original = {
    positions: context.view('float32x2', 32),
    lineOffsets: context.view('uint32', 3)
  };
  const raw = {positions: context.view('float32x2', 544), lineOffsets: context.view('uint32', 3)};
  context.graph.add(
    new GPUOffsetCurveComponents({
      original,
      raw,
      rowsPerVertex: 17,
      distance: 1,
      tolerance: 0.01,
      segmentCapacity: 1024,
      intersectionCapacity: 512,
      output: {
        positions: context.view('float32x2', 2048),
        sourceEdges: context.view('uint32', 2048),
        components: context.view('uint32x4', 1024),
        status: context.view('uint32x4', 2)
      }
    })
  );
});

for (const {
  name,
  rowCount = GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT,
  maximumPairs = GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS
} of [
  {name: 'maximum candidate and pair capacities'},
  {
    name: 'candidate count above the maximum',
    rowCount: GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT + 1,
    maximumPairs: 1
  },
  {
    name: 'pair capacity above the maximum',
    maximumPairs: GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS + 1
  }
]) {
  add('GPULabelConflictGraph', name, ({construct, graph, view}) => {
    const statusView = () => view('uint32', 1);
    graph.add(
      construct(GPULabelConflictGraph, {
        boxes: view('float32x4', rowCount),
        featureIds: view('uint32', rowCount),
        parameters: view('float32', GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH),
        maximumPairs,
        output: {
          leftRows: view('uint32', maximumPairs),
          rightRows: view('uint32', maximumPairs),
          degrees: view('uint32', rowCount),
          offsets: view('uint32', rowCount + 1),
          neighbors: view('uint32', 2 * maximumPairs),
          status: {
            count: statusView(),
            requiredCount: statusView(),
            overflow: statusView(),
            invalidCount: statusView(),
            complete: statusView()
          }
        }
      })
    );
  });
}

add(
  'GPUPointLabelPlacement',
  '257 masked labels with eight positions, obstacles and refinement',
  ({graph, view}) => {
    const labelCount = 257;
    const statusView = () => view('uint32', 1);
    graph.add(
      new GPUPointLabelPlacement({
        coordinateUnits: 'map',
        anchors: view('float32x2', labelCount),
        labelSizes: view('float32x2', labelCount),
        priorities: view('float32', labelCount),
        mask: view('uint32', labelCount),
        obstacleBoxes: view('float32x4', 3),
        parameters: view('float32', GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH),
        maximumIterations: 3,
        output: {
          chosenPositions: view('uint32', labelCount),
          boxes: view('float32x4', labelCount),
          status: {
            count: statusView(),
            unplacedCount: statusView(),
            unresolvedCount: statusView(),
            invalidCount: statusView(),
            validity: statusView(),
            candidateOverflow: statusView(),
            iterationCount: statusView(),
            converged: statusView(),
            iterationLimitReached: statusView(),
            approximation: statusView(),
            complete: statusView()
          }
        }
      })
    );
  }
);

for (const [labelCount, maximumIterations, name] of [
  [
    GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
    GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_ITERATIONS,
    'maximum label, obstacle, grid and iteration capacities with mask and visibility'
  ],
  [0, 0, 'empty frame at zero rounds']
] as const) {
  add('GPUTemporalLabelPlacement', name, ({graph, view}) => {
    const state = graph.createDataView(
      graph.importBuffer({
        id: 'temporal-state',
        byteLength: Math.max(1, labelCount) * 16,
        usage: Buffer.STORAGE
      }),
      {format: 'uint32x4', length: labelCount}
    );
    graph.add(
      new GPUTemporalLabelPlacement({
        anchors: view('float32x2', labelCount),
        labelSizes: view('float32x2', labelCount),
        priorityTiers: view('uint32', labelCount),
        mask: labelCount ? view('uint32', labelCount) : undefined,
        visibilityFractions: labelCount ? view('float32', labelCount) : undefined,
        obstacleBoxes: labelCount
          ? view('float32x4', GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT)
          : undefined,
        parameters: view('float32', GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH),
        gridSize: labelCount ? 256 : 1,
        maximumCellOccupancy: labelCount ? 256 : 1,
        maximumIterations,
        state,
        output: createTemporalOutput(labelCount, (name, format, length) =>
          view(format, length, name)
        )
      })
    );
  });
}

for (const {
  name,
  rowCount = 4096,
  gridSide = 512,
  candidateCapacity = 256,
  maximumIterations = 256
} of [
  {name: 'maximum grid, candidate and iteration capacities'},
  {
    name: 'maximum input rows with smaller candidate storage',
    rowCount: MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS,
    candidateCapacity: 1
  },
  {
    name: 'positions above the maximum',
    rowCount: MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS + 1,
    candidateCapacity: 1
  },
  {name: 'grid side above the maximum', gridSide: 513},
  {name: 'candidate capacity above the maximum', candidateCapacity: 257},
  {name: 'iteration budget above the maximum', maximumIterations: 257}
]) {
  add('GPUFeatureDisplacement', name, ({construct, graph, view}) => {
    const statusView = () => view('uint32', 1);
    const props = {
      positions: view('float32x2', rowCount),
      parameters: view('float32', GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH),
      gridSide,
      candidateCapacity,
      maximumIterations,
      output: {
        positions: view('float32x2', rowCount),
        displacementMagnitude: view('float32', rowCount),
        validity: view('uint32', rowCount),
        status: {
          candidateOverflow: statusView(),
          unresolvedCount: statusView(),
          invalidCount: statusView(),
          iterationCount: statusView(),
          converged: statusView(),
          iterationLimitReached: statusView(),
          approximation: statusView()
        }
      }
    };
    graph.add(construct(GPUFeatureDisplacement, props));
  });
}

function reconciliationProps(
  {view}: KernelAuditContext,
  featureCount: number,
  zoneKind?: 'raster' | 'polygons',
  pixelInterpretation: 'area' | 'point' = 'area'
): GPUPredictionReconciliationProps {
  const geometry = (rows: number, verticesPerRow: number) => ({
    kind: 'polygons' as const,
    positions: view('float32x2', rows * verticesPerRow),
    featureOffsets: view('uint32', rows + 1),
    polygonOffsets: view('uint32', rows + 1),
    ringOffsets: view('uint32', rows + 1)
  });
  const featureOutput = () => ({
    matchRows: view('uint32', featureCount),
    changeFlags: view('uint32', featureCount),
    metrics: view('float32x3', featureCount),
    distances: view('float32x2', featureCount),
    zoneRows: view('uint32', featureCount),
    validity: view('uint32', featureCount)
  });
  const summaryOutput = (rows: number) => ({
    counts: view('uint32x3', rows),
    changeCounts: view('uint32x2', rows),
    metrics: view('float32x3', rows),
    validity: view('uint32', rows)
  });
  const inputStatus = () => ({
    complete: view('uint32', 1),
    converged: view('uint32', 1),
    overflow: view('uint32', 1),
    candidateOverflow: view('uint32', 1),
    invalidCount: view('uint32', 1),
    unresolvedCount: view('uint32', 1),
    iterationLimitReached: view('uint32', 1)
  });
  const zoneCount = 16384;
  const rasterSide = 4096;
  const cellCount = rasterSide * rasterSide;
  const zones: GPUPredictionReconciliationProps['zones'] =
    zoneKind === 'polygons'
      ? {kind: 'polygons', geometry: geometry(zoneCount, 4), candidateCapacity: 262144}
      : zoneKind === 'raster'
        ? {
            kind: 'raster',
            grid: {width: rasterSide, height: rasterSide, pixelInterpretation},
            band: {
              id: 'zone-labels',
              format: 'uint32',
              storage: {kind: 'buffer', values: view('uint32', cellCount)},
              validity: view('uint32', cellCount),
              noDataValue: 0xffffffff
            },
            zoneCount,
            parameters: view('float32', GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH)
          }
        : undefined;
  return {
    prediction: geometry(featureCount, 64),
    reference: geometry(featureCount, 64),
    predictionStatus: inputStatus(),
    referenceStatus: inputStatus(),
    parameters: view('float32', GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH),
    candidateCapacity: 262144,
    maximumVerticesPerFeature: 64,
    maximumIterations: 256,
    zones,
    output: {
      prediction: featureOutput(),
      reference: featureOutput(),
      summary: summaryOutput(1),
      zones: zones && summaryOutput(zoneCount),
      status: {
        complete: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        approximation: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        inputIncomplete: view('uint32', 1)
      }
    }
  };
}

for (const configuration of [
  {name: 'maximum 64-vertex preparation and polygon zone capacities', zoneKind: 'polygons'},
  {name: 'maximum raster area zone grid with band validity', zoneKind: 'raster'},
  {
    name: 'maximum raster point zone grid with band validity',
    zoneKind: 'raster',
    pixelInterpretation: 'point'
  }
] as const) {
  add('GPUPredictionReconciliation', configuration.name, context => {
    const props = reconciliationProps(
      context,
      16384,
      configuration.zoneKind,
      'pixelInterpretation' in configuration ? configuration.pixelInterpretation : 'area'
    );
    context.graph.add(context.construct(GPUPredictionReconciliation, props));
  });
}
add('GPUPredictionReconciliation', 'maximum prediction capacity with a live count', context => {
  const props = reconciliationProps(context, 16384, 'polygons');
  props.predictionCount = context.view('uint32', 1);
  context.graph.add(context.construct(GPUPredictionReconciliation, props));
});
add('GPUPredictionReconciliation', 'live prediction count above one row', context => {
  const props = reconciliationProps(context, 1);
  props.predictionCount = context.view('uint32', 2);
  context.construct(GPUPredictionReconciliation, props);
});
add('GPUPredictionReconciliation', 'candidate capacity above the maximum', context => {
  const props = reconciliationProps(context, 1);
  props.candidateCapacity = 262145;
  context.graph.add(context.construct(GPUPredictionReconciliation, props));
});
add('GPUPredictionReconciliation', 'vertex bound above the maximum', context => {
  const props = reconciliationProps(context, 1);
  props.maximumVerticesPerFeature = 65;
  context.graph.add(context.construct(GPUPredictionReconciliation, props));
});
add('GPUPredictionReconciliation', 'insufficient storage bindings', context => {
  const props = reconciliationProps(context, 1);
  context.device.limits.maxStorageBuffersPerShaderStage = 7;
  context.graph.add(context.construct(GPUPredictionReconciliation, props));
});

function objectAgreementProps(
  {view}: KernelAuditContext,
  predictionCapacity: number,
  thresholdRows = GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH
): GPUObjectAgreementProps {
  return {
    reconciliation: {
      prediction: {
        matchRows: view('uint32', predictionCapacity),
        metrics: view('float32x3', predictionCapacity),
        validity: view('uint32', predictionCapacity)
      },
      summary: {counts: view('uint32x3', 1)},
      status: {complete: view('uint32', 1)}
    },
    parameters: view('float32', thresholdRows),
    output: {
      counts: view('uint32x3', 1),
      metrics: view('float32x2', 1),
      status: {complete: view('uint32', 1)}
    }
  };
}

for (const {name, predictionCapacity} of [
  {
    name: 'maximum prediction capacity with all score ports',
    predictionCapacity: GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT
  },
  {name: 'zero prediction capacity with the global summary', predictionCapacity: 0}
]) {
  add('GPUObjectAgreement', name, context => {
    const props = objectAgreementProps(context, predictionCapacity);
    context.graph.add(context.construct(GPUObjectAgreement, props));
  });
}
add('GPUObjectAgreement', 'prediction capacity above the maximum', context => {
  const props = objectAgreementProps(context, GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT + 1);
  context.construct(GPUObjectAgreement, props);
});
add('GPUObjectAgreement', 'threshold view above one row', context => {
  const props = objectAgreementProps(context, 1, GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH + 1);
  context.construct(GPUObjectAgreement, props);
});
add('GPUBinaryExtentAgreement', 'four cells with a live event class', context => {
  const {view} = context;
  const props = {
    uint32Parameters: view('uint32', GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH),
    agreement: {
      confusionMatrix: view('float32', 4),
      status: {complete: view('uint32', 1)}
    },
    output: {metrics: view('float32x2', 1), status: {complete: view('uint32', 1)}}
  };
  context.graph.add(context.construct(GPUBinaryExtentAgreement, props));
});
add('GPUBinaryExtentAgreement', 'event class index above one', context => {
  context.declare(getGPUBinaryExtentAgreementParameterValues, {positiveClassIndex: 2});
});

for (const {name, width, height, vertexCount, crossingCapacity, callerBand} of [
  {name: 'fractional coverage with a correction', width: 4, height: 4, vertexCount: 32},
  {
    name: 'maximum grid and scanline capacities',
    width: 1024,
    height: 1024,
    vertexCount: 2 ** 20,
    crossingCapacity: 2 ** 20
  },
  {
    name: 'calibrated caller band with validity',
    width: 16,
    height: 8,
    vertexCount: 48,
    callerBand: true
  }
]) {
  add('GPUFlowCartogram', name, ({graph, view}) => {
    const cellCount = width * height;
    const statusView = () => view('uint32', 1);
    graph.add(
      new GPUFlowCartogram({
        grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
        positions: view('float32x2', vertexCount),
        featureOffsets: view('uint32', 3),
        polygonOffsets: view('uint32', 3),
        ringOffsets: view('uint32', 3),
        values: view('float32', 2),
        parameters: view('float32', GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH),
        crossingCapacity,
        densityRaster: callerBand
          ? {
              id: 'density',
              format: 'float32',
              storage: {kind: 'buffer', values: view('float32', cellCount)},
              validity: view('uint32', cellCount),
              scale: 2,
              offset: 1
            }
          : undefined,
        maximumIterations: 1,
        maximumCorrections: callerBand ? 0 : 1,
        output: {
          positions: view('float32x2', vertexCount * DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT),
          ringOffsets: view('uint32', 3),
          displacement: view('float32x2', cellCount),
          sourceFeatureRows: view('uint32', 2),
          maxAreaError: view('float32', 1),
          status: {
            validity: statusView(),
            iterationCount: statusView(),
            converged: statusView(),
            iterationLimitReached: statusView(),
            candidateOverflow: statusView(),
            approximation: statusView(),
            unresolvedCount: statusView(),
            crossingDetected: statusView()
          }
        }
      })
    );
  });
}

const windingCases: readonly {
  name: string;
  kind: 'triangle-mesh' | 'polygon-rings';
  primitiveCount?: number;
  maximumIterations?: number;
}[] = [
  {name: 'maximum mesh, query and tile capacities with threshold', kind: 'triangle-mesh'},
  {name: 'maximum ring, query and tile capacities with threshold', kind: 'polygon-rings'},
  {
    name: 'triangle count above the maximum',
    kind: 'triangle-mesh',
    primitiveCount: GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT + 1
  },
  {
    name: 'ring vertex count above the maximum',
    kind: 'polygon-rings',
    primitiveCount: GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT + 1
  },
  {
    name: 'tile budget above the maximum',
    kind: 'polygon-rings',
    maximumIterations: GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET + 1
  }
];
for (const {
  name,
  kind,
  primitiveCount = GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT,
  maximumIterations = GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET
} of windingCases) {
  add('GPUWindingNumber', name, context => {
    const {graph, view} = context;
    const queryCount = GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT;
    const input =
      kind === 'triangle-mesh'
        ? {
            kind,
            positions: view('float32x3', GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT),
            triangles: view('uint32x3', primitiveCount),
            queries: view('float32x3', queryCount)
          }
        : {
            kind,
            positions: view('float32x2', primitiveCount),
            ringOffsets: view('uint32', Math.floor(primitiveCount / 3) + 1),
            queries: view('float32x2', queryCount)
          };
    graph.add(
      context.construct(GPUWindingNumber, {
        ...input,
        maximumIterations,
        parameters: view('float32', 1),
        output: {
          windingNumber: view('float32', queryCount),
          inside: view('uint32', queryCount),
          validity: view('uint32', queryCount),
          status: {
            iterationCount: view('uint32', 1),
            converged: view('uint32', 1),
            iterationLimitReached: view('uint32', 1)
          }
        }
      })
    );
  });
}

add(
  'GPUCartogramQualityReport',
  'maximum topology and Tissot with shifted shape sampling',
  context => {
    const regionCount = 2;
    const geometry = () => polygons(context, MAXIMUM_CARTOGRAM_QUALITY_VERTEX_COUNT);
    const maximumCrossingPairs = MAXIMUM_CARTOGRAM_QUALITY_CROSSING_PAIRS;
    context.graph.add(
      new GPUCartogramQualityReport({
        before: geometry(),
        after: geometry(),
        values: context.view('float32', regionCount),
        parameters: context.view('float32', GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH),
        topologyGridSize: MAXIMUM_CARTOGRAM_QUALITY_TOPOLOGY_GRID_SIZE,
        maximumCrossingPairs,
        maximumShapeShiftCells: 16,
        deformationGradients: context.view('float32x4', MAXIMUM_CARTOGRAM_QUALITY_GRADIENT_COUNT),
        output: createCartogramOutputViews(
          (_name, format, rows) => context.view(format, rows),
          regionCount,
          maximumCrossingPairs,
          true,
          true
        )
      })
    );
  }
);

add(
  'GPUFeatureConflation',
  'maximum feature and pair capacities with all overlap component rounds',
  ({graph, view}) => {
    const featureCount = 16384;
    const maximumVerticesPerFeature = 64;
    const pairCapacity = 262144;
    const geometry = () => ({
      kind: 'polygons' as const,
      positions: view('float32x2', featureCount * maximumVerticesPerFeature),
      featureOffsets: view('uint32', featureCount + 1),
      polygonOffsets: view('uint32', featureCount + 1),
      ringOffsets: view('uint32', featureCount + 1)
    });
    const features = () => ({
      matchRows: view('uint32', featureCount),
      componentRows: view('uint32', featureCount),
      changeClasses: view('uint32', featureCount),
      validity: view('uint32', featureCount)
    });
    graph.add(
      new GPUFeatureConflation({
        left: geometry(),
        right: geometry(),
        parameters: view('float32', GPU_FEATURE_CONFLATION_PARAMETER_LENGTH),
        maximumVerticesPerFeature,
        maximumIterations: 256,
        output: {
          leftRows: view('uint32', pairCapacity),
          rightRows: view('uint32', pairCapacity),
          distances: view('float32x4', pairCapacity),
          scores: view('float32x3', pairCapacity),
          left: features(),
          right: features(),
          status: {
            count: view('uint32', 1),
            requiredCount: view('uint32', 1),
            overflow: view('uint32', 1),
            invalidCount: view('uint32', 1),
            unresolvedCount: view('uint32', 1),
            complete: view('uint32', 1),
            approximation: view('uint32', 1),
            iterationCount: view('uint32', 1),
            converged: view('uint32', 1),
            iterationLimitReached: view('uint32', 1)
          }
        }
      })
    );
  }
);
for (const {name, featureCount, positionCount, candidateCapacity} of [
  {
    name: 'maximum packed networks and candidate capacity with transfer and compact pairs',
    featureCount: 65535,
    positionCount: 1048576,
    candidateCapacity: 1048576
  },
  {
    name: 'empty networks with fully wired status and compact pairs',
    featureCount: 0,
    positionCount: 0,
    candidateCapacity: 1
  }
]) {
  add('GPULinearNetworkConflation', name, ({graph, view, construct}) => {
    const geometry = () => ({
      positions: view('float32x2', positionCount),
      lineOffsets: view('uint32', featureCount + 1)
    });
    graph.add(
      construct(GPULinearNetworkConflation, {
        source: geometry(),
        target: geometry(),
        parameters: view('float32', 3),
        candidateCapacity,
        sourceAttribute: view('uint32', featureCount),
        output: {
          matchedSourceRows: view('uint32', featureCount),
          matchedLength: view('float32', featureCount),
          coveredFraction: view('float32', featureCount),
          matchedSourceInterval: view('float32x2', featureCount),
          maximumDeviation: view('float32', featureCount),
          validity: view('uint32', featureCount),
          attribute: view('uint32', featureCount),
          status: {
            complete: view('uint32', 1),
            candidateOverflow: view('uint32', 1),
            requiredCandidateCount: view('uint32', 1),
            invalidCount: view('uint32', 1),
            unresolvedCount: view('uint32', 1)
          },
          segmentPairs: {
            targetSegmentRows: view('uint32', candidateCapacity),
            sourceSegmentRows: view('uint32', candidateCapacity),
            overlapLength: view('float32', candidateCapacity),
            directionAgreement: view('float32', candidateCapacity),
            maximumDeviation: view('float32', candidateCapacity),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1)
            }
          }
        }
      })
    );
  });
}

for (const mode of ['typification', 'aggregation', 'collapse'] as const) {
  add(
    'GPUMapGeneralization',
    `${mode} with 32 features and 16 vertices per ring`,
    ({graph, view}) => {
      const featureCount = 32;
      const vertexCount = featureCount * 16;
      graph.add(
        new GPUMapGeneralization({
          mode,
          positions: view('float32x2', vertexCount),
          ringOffsets: view('uint32', featureCount + 1),
          parameters: view('float32', GPU_MAP_GENERALIZATION_PARAMETER_LENGTH),
          output: {
            positions: view('float32x2', vertexCount),
            geometryOffsets: view('uint32', featureCount + 1),
            geometryTypes: view('uint32', featureCount),
            sourceFeatureRows: view('uint32', featureCount),
            representativeRows: view('uint32', featureCount),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1),
              approximation: view('uint32', 1),
              complete: view('uint32', 1)
            }
          }
        })
      );
    }
  );
}
add('GPUMapBufferClosing', 'maximum buffer capacities and all membership ports', context => {
  const {graph, view} = context;
  const sourceFeatures = 32;
  const rings = 64;
  const vertices = 1024;
  const pairCapacity = rings * sourceFeatures;
  const overlayCapacity = {intersections: 16384, nodedSegments: 16384};
  const scalar = () => view('uint32', 1);
  const geometry = (features: number) => ({
    kind: 'polygons' as const,
    positions: view('float32x2', vertices),
    featureOffsets: view('uint32', features + 1),
    polygonOffsets: view('uint32', rings + 1),
    ringOffsets: view('uint32', rings + 1)
  });
  graph.add(
    context.construct(GPUMapBufferClosing, {
      geometry: geometry(sourceFeatures),
      parameters: view('float32', GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH),
      vertexTolerance: 2 ** -16,
      capacity: {
        expansion: {...overlayCapacity, vertices, rings},
        contraction: overlayCapacity
      },
      output: {
        geometry: geometry(rings),
        membership: {
          leftRows: view('uint32', pairCapacity),
          rightRows: view('uint32', pairCapacity),
          status: {
            count: scalar(),
            requiredCount: scalar(),
            overflow: scalar(),
            candidateOverflow: scalar(),
            unresolvedCount: scalar(),
            complete: scalar()
          }
        },
        status: {
          count: scalar(),
          ringCount: scalar(),
          requiredRingCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar(),
          unresolvedCount: scalar(),
          approximation: scalar(),
          complete: scalar()
        }
      }
    })
  );
});

const probabilisticGeometryCases = [
  {kind: 'distance', name: 'distance at maximum pair count'},
  {kind: 'half-plane', name: 'half-plane at maximum pair count'},
  {kind: 'segment-buffer', name: 'segment buffer at maximum pair count'},
  {kind: 'polygon', name: 'polygon at maximum draw and copied vertex counts'},
  {
    kind: 'polygon',
    name: 'polygon intersection at maximum draw and copied vertex counts',
    intersection: true
  },
  {kind: 'half-plane', name: 'scalar probability interval destination', malformedInterval: true}
] as const;

for (const auditCase of probabilisticGeometryCases) {
  add('GPUProbabilisticGeometry', auditCase.name, context => {
    const {graph, view} = context;
    const {kind} = auditCase;
    const malformedInterval = 'malformedInterval' in auditCase;
    const sampleCount = MAXIMUM_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT;
    const pairCount = malformedInterval
      ? 1
      : kind === 'polygon'
        ? MAXIMUM_PROBABILISTIC_GEOMETRY_DRAW_COUNT / sampleCount
        : MAXIMUM_PROBABILISTIC_GEOMETRY_PAIR_COUNT;
    let predicate: GPUProbabilisticGeometryPredicate;
    switch (kind) {
      case 'distance':
        predicate = {
          kind,
          otherPoints: view('float32x2', pairCount),
          otherStandardDeviation: view('float32', pairCount),
          radii: view('float32', pairCount)
        };
        break;
      case 'half-plane':
        predicate = {
          kind,
          lineStarts: view('float32x2', pairCount),
          lineEnds: view('float32x2', pairCount)
        };
        break;
      case 'segment-buffer':
        predicate = {
          kind,
          lineStarts: view('float32x2', pairCount),
          lineEnds: view('float32x2', pairCount),
          radii: view('float32', pairCount)
        };
        break;
      case 'polygon': {
        const polygon = () => ({
          geometryOffsets: view('uint32', pairCount + 1),
          polygonOffsets: view('uint32', MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR + 1),
          ringOffsets: view('uint32', MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR + 1),
          positions: view('float32x2', MAXIMUM_PROBABILISTIC_GEOMETRY_COPIED_ROWS / sampleCount)
        });
        predicate = {
          kind,
          polygon: polygon(),
          ...('intersection' in auditCase ? {intersection: polygon()} : {}),
          sampleCount,
          parameters: view('uint32', PROBABILISTIC_GEOMETRY_PARAMETER_LENGTH)
        };
        break;
      }
    }
    graph.add(
      context.construct(GPUProbabilisticGeometry, {
        spatialContext: {coordinateSpace: 'planar', metric: 'native'},
        points: view('float32x2', pairCount),
        standardDeviation: view('float32', pairCount),
        predicate,
        output: {
          probability: view('float32', pairCount),
          probabilityInterval: malformedInterval
            ? (view(
                'float32',
                pairCount
              ) as unknown as GPUProbabilisticGeometryOutput['probabilityInterval'])
            : view('float32x2', pairCount),
          validity: view('uint32', pairCount),
          status: {approximation: view('uint32', 1), unresolvedCount: view('uint32', 1)}
        }
      })
    );
  });
}
add(
  'GPUGeometryQuantization',
  'maximum vertex, level and bit capacities with error reports',
  ({graph, view}) => {
    const vertexCount = GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES;
    const levelBits = Array<number>(GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS).fill(
      GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS
    );
    graph.add(
      new GPUGeometryQuantization({
        positions: view('float32x2', vertexCount),
        featureOffsets: view('uint32', vertexCount + 1),
        partOffsets: view('uint32', vertexCount + 1),
        partKinds: view('uint32', vertexCount),
        parameters: view('float32', 4 + levelBits.length),
        output: createCodecOutput(
          (name, format, length) => view(format, length, name),
          vertexCount,
          vertexCount,
          vertexCount,
          levelBits
        )
      })
    );
  }
);
add(
  'GPUGeometryQuantization',
  'decode saved words at maximum live vertex and bit capacities',
  ({graph, view}) => {
    const vertexCount = GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES;
    graph.add(
      new GPUGeometryQuantization({
        mode: 'decode',
        bits: GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS,
        featureOffsets: view('uint32', vertexCount + 1),
        partOffsets: view('uint32', vertexCount + 1),
        wordOffsets: view('uint32', vertexCount + 1),
        byteCounts: view('uint32', vertexCount),
        words: view('uint32', GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX * vertexCount),
        parameters: view('float32', 4 + GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS),
        output: {
          positions: view('float32x2', vertexCount),
          validity: view('uint32', vertexCount),
          sourceFeatureRows: view('uint32', vertexCount),
          status: {invalidCount: view('uint32', 1), complete: view('uint32', 1)}
        }
      })
    );
  }
);
add('GPUObjectLineage', 'ordinary move, modification, split and merge', ({graph, view}) => {
  const fixtureView: LineageTestView = (name, format, length) => view(format, length, name);
  graph.add(new GPUObjectLineage(createLineageProps(fixtureView, fixtureView)));
});

add('GPUObjectLineage', 'maximum epochs, observations and event slots', ({graph, view}) => {
  const rowsPerEpoch = MAXIMUM_LINEAGE_OBSERVATION_COUNT / MAXIMUM_LINEAGE_EPOCH_COUNT;
  const epochs = Array.from({length: MAXIMUM_LINEAGE_EPOCH_COUNT}, () => ({
    areas: view('float32', rowsPerEpoch),
    lengths: view('float32', rowsPerEpoch)
  }));
  // Each observation except those in the last epoch contributes two feature slots.
  const remainingPairSlots =
    MAXIMUM_LINEAGE_EVENT_SLOT_COUNT - (2 * MAXIMUM_LINEAGE_OBSERVATION_COUNT - rowsPerEpoch);
  const features = () => ({
    matchRows: view('uint32', rowsPerEpoch),
    componentRows: view('uint32', rowsPerEpoch),
    changeClasses: view('uint32', rowsPerEpoch),
    validity: view('uint32', rowsPerEpoch)
  });
  const scalar = () => view('uint32', 1);
  const transitions = epochs.slice(1).map((_, transition) => {
    const pairCapacity = Math.max(
      0,
      Math.min(
        MAXIMUM_LINEAGE_TRANSITION_PAIR_CAPACITY,
        remainingPairSlots - transition * MAXIMUM_LINEAGE_TRANSITION_PAIR_CAPACITY
      )
    );
    return {
      parameters: view('float32', GPU_FEATURE_CONFLATION_PARAMETER_LENGTH),
      conflation: {
        leftRows: view('uint32', pairCapacity),
        rightRows: view('uint32', pairCapacity),
        scores: view('float32x3', pairCapacity),
        left: features(),
        right: features(),
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          complete: scalar(),
          approximation: scalar()
        }
      }
    };
  });
  const output = createLineageOutput(
    MAXIMUM_LINEAGE_OBSERVATION_COUNT,
    MAXIMUM_LINEAGE_EVENT_CAPACITY,
    (name, format, length) => view(format, length, name)
  );
  graph.add(new GPUObjectLineage({epochs, transitions, output}));
});
add(
  'GPUMeshDifferentialOperators',
  'maximum mesh capacity with gradient, divergence and both heat-method solves',
  ({graph, view}) => {
    const vertexCount = MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT;
    const triangleCount = MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT;
    const entryCapacity = getMeshDifferentialEntryCapacity(vertexCount, triangleCount);
    graph.add(
      new GPUMeshDifferentialOperators({
        positions: view('float32x3', vertexCount),
        triangles: view('uint32x3', triangleCount),
        vertexValues: view('float32', vertexCount),
        faceVectors: view('float32x3', triangleCount),
        geodesic: {
          parameters: view('float32', MESH_DIFFERENTIAL_PARAMETER_LENGTH),
          maximumIterations: MESH_DIFFERENTIAL_MAXIMUM_ITERATIONS
        },
        output: {
          laplacian: {
            rowOffsets: view('uint32', vertexCount + 1),
            columnIndices: view('uint32', entryCapacity),
            values: view('float32', entryCapacity)
          },
          mass: view('float32', vertexCount),
          gradient: view('float32x3', triangleCount),
          divergence: view('float32', vertexCount),
          status: {
            code: view('uint32', 1),
            complete: view('uint32', 1),
            invalidCount: view('uint32', 1)
          },
          geodesic: {
            distance: view('float32', vertexCount),
            validity: view('uint32', vertexCount),
            status: {
              code: view('uint32', 1),
              complete: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              approximation: view('uint32', 1)
            }
          }
        }
      })
    );
  }
);
for (const {name, vertexCount, triangleCount, maximumIterations} of [
  {name: 'default solve with padded views', vertexCount: 5, triangleCount: 4},
  {
    name: 'maximum PCG budget and multiple SpMV row blocks with padded views',
    vertexCount: 4097,
    triangleCount: 4096,
    maximumIterations: MESH_DIFFERENTIAL_MAXIMUM_ITERATIONS
  }
]) {
  add('GPUMeshHelmholtzHodge', name, ({graph, buffer, construct}) => {
    const allocate = <Format extends 'float32' | 'float32x3' | 'uint32' | 'uint32x3'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const byteOffset = 268;
      const bytesPerRow = format === 'float32x3' || format === 'uint32x3' ? 12 : 4;
      return graph.createDataView(buffer(byteOffset + bytesPerRow * length, name), {
        format,
        length,
        byteOffset
      });
    };
    graph.add(
      construct(GPUMeshHelmholtzHodge, {
        positions: allocate('positions', 'float32x3', vertexCount),
        triangles: allocate('triangles', 'uint32x3', triangleCount),
        faceVectors: allocate('face-vectors', 'float32x3', triangleCount),
        maximumIterations,
        output: {
          potential: allocate('potential', 'float32', vertexCount),
          gradient: allocate('gradient', 'float32x3', triangleCount),
          residual: allocate('residual', 'float32x3', triangleCount),
          residualSquared: allocate('residual-squared', 'float32', 1),
          status: {
            code: allocate('code', 'uint32', 1),
            complete: allocate('complete', 'uint32', 1),
            converged: allocate('converged', 'uint32', 1),
            iterationLimitReached: allocate('iteration-limit-reached', 'uint32', 1)
          }
        }
      })
    );
  });
}

for (const {
  name,
  vertexCount = GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT,
  triangleCount = GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT
} of [
  {name: 'maximum mesh capacities with all destinations and smoothing status'},
  {
    name: 'position capacity above the maximum',
    vertexCount: GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT + 1
  },
  {
    name: 'triangle capacity above the maximum',
    triangleCount: GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT + 1
  }
]) {
  add('GPUMeshMeasures', name, ({construct, graph, view}) => {
    const scalar = (name: string) => view('uint32', 1, name);
    graph.add(
      construct(GPUMeshMeasures, {
        mesh: {
          frame: MESH_FRAME,
          positions: view('float32x3', vertexCount, 'positions'),
          triangles: view('uint32x3', triangleCount, 'triangles'),
          status: {
            vertexCount: scalar('mesh-vertex-count'),
            count: scalar('mesh-face-count'),
            requiredVertexCount: scalar('mesh-required-vertex-count'),
            requiredCount: scalar('mesh-required-face-count'),
            overflow: scalar('mesh-overflow'),
            complete: scalar('mesh-complete'),
            iterationCount: scalar('mesh-smoothing-iterations'),
            converged: scalar('mesh-smoothing-converged'),
            iterationLimitReached: scalar('mesh-smoothing-limit-reached')
          }
        },
        output: makeMeshMeasuresOutput((name, format, length) => view(format, length, name))
      })
    );
  });
}
function createMeshSamplingAuditProps(
  context: KernelAuditContext,
  {
    vertexCapacity = 7,
    triangleCapacity = 259,
    outputCapacity = 12,
    sampleCount = 16,
    byteOffset = 0
  } = {}
): GPUMeshSamplingProps {
  const allocate = <Format extends 'uint32' | 'float32x3' | 'uint32x3'>(
    name: string,
    format: Format,
    length: number
  ) => {
    if (byteOffset === 0) return context.view(format, length, name);
    const bytesPerRow = format === 'uint32' ? 4 : 12;
    return context.graph.createDataView(context.buffer(byteOffset + bytesPerRow * length, name), {
      format,
      length,
      byteOffset
    });
  };
  const word = (name: string) => allocate(name, 'uint32', 1);
  return {
    mesh: {
      frame: {
        id: 'mesh-sampling-audit',
        axes: ['x', 'y', 'z'],
        units: ['meters', 'meters', 'meters']
      },
      positions: allocate('mesh-positions', 'float32x3', vertexCapacity),
      triangles: allocate('mesh-triangles', 'uint32x3', triangleCapacity),
      status: {
        count: word('mesh-count'),
        requiredCount: word('mesh-required-count'),
        vertexCount: word('mesh-vertex-count'),
        requiredVertexCount: word('mesh-required-vertex-count'),
        overflow: word('mesh-overflow'),
        complete: word('mesh-complete'),
        iterationCount: word('mesh-iteration-count'),
        converged: word('mesh-converged'),
        iterationLimitReached: word('mesh-iteration-limit-reached')
      }
    },
    sampleCount,
    parameters: allocate('parameters', 'uint32', GPU_MESH_SAMPLING_PARAMETER_LENGTH),
    output: {
      positions: allocate('sample-positions', 'float32x3', outputCapacity),
      ids: allocate('sample-ids', 'uint32', outputCapacity),
      sourceTriangleRows: allocate('sample-triangle-rows', 'uint32', outputCapacity),
      barycentricCoordinates: allocate('sample-barycentrics', 'float32x3', outputCapacity),
      validity: allocate('sample-validity', 'uint32', outputCapacity),
      status: {
        count: word('count'),
        requiredCount: word('required-count'),
        overflow: word('overflow'),
        complete: word('complete'),
        inputIncomplete: word('input-incomplete'),
        invalidCount: word('invalid-count'),
        approximation: word('approximation'),
        unresolvedCount: word('unresolved-count')
      }
    }
  };
}

add('GPUMeshSampling', 'maximum live mesh and sample capacities with all status views', context => {
  const props = createMeshSamplingAuditProps(context, {
    vertexCapacity: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT,
    triangleCapacity: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT,
    outputCapacity: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT,
    sampleCount: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT
  });
  context.graph.add(context.construct(GPUMeshSampling, props));
});

add('GPUMeshSampling', 'padded mesh and output views with a short sample capacity', context => {
  const props = createMeshSamplingAuditProps(context, {byteOffset: 268});
  context.graph.add(context.construct(GPUMeshSampling, props));
});

add('GPUMeshSampling', 'zero vertex and output capacities with live status views', context => {
  const props = createMeshSamplingAuditProps(context, {vertexCapacity: 0, outputCapacity: 0});
  context.graph.add(context.construct(GPUMeshSampling, props));
});

for (const {name, options} of [
  {
    name: 'vertex capacity above the maximum',
    options: {vertexCapacity: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT + 1}
  },
  {
    name: 'triangle capacity above the maximum',
    options: {triangleCapacity: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT + 1}
  },
  {
    name: 'output capacity above the maximum',
    options: {outputCapacity: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT + 1}
  },
  {
    name: 'sample count above the maximum',
    options: {sampleCount: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT + 1}
  }
]) {
  add('GPUMeshSampling', name, context => {
    const props = createMeshSamplingAuditProps(context, options);
    context.graph.add(context.construct(GPUMeshSampling, props));
  });
}

for (const [name, byteOffset] of [
  ['overlapping aligned count bindings', 4],
  ['disjoint aligned count bindings sharing storage', 256]
] as const) {
  add('GPUMeshSampling', name, context => {
    const props = createMeshSamplingAuditProps(context);
    const counts = context.buffer(byteOffset + 4, 'shared-counts');
    const status = {
      ...props.output.status,
      count: context.graph.createDataView(counts, {format: 'uint32', length: 1}),
      requiredCount: context.graph.createDataView(counts, {
        format: 'uint32',
        length: 1,
        byteOffset
      })
    };
    context.graph.add(
      context.construct(GPUMeshSampling, {...props, output: {...props.output, status}})
    );
  });
}

for (const {name, vertexCapacity, triangleCapacity} of [
  {
    name: 'maximum mesh capacities with smoothing status and all outputs',
    vertexCapacity: GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT,
    triangleCapacity: GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT
  },
  {name: 'zero mesh capacities with scalar publication', vertexCapacity: 0, triangleCapacity: 0},
  {
    name: 'input vertex capacity above the maximum',
    vertexCapacity: GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT + 1,
    triangleCapacity: 1
  }
]) {
  add('GPUMeshSimplification', name, ({graph, view, construct}) => {
    const statusWord = () => view('uint32', 1);
    const geometryStatus = () => ({
      vertexCount: statusWord(),
      requiredVertexCount: statusWord(),
      count: statusWord(),
      requiredCount: statusWord(),
      overflow: statusWord(),
      complete: statusWord()
    });
    graph.add(
      construct(GPUMeshSimplification, {
        input: {
          frame: {id: 'audit-mesh', axes: ['x', 'y', 'z'], units: ['native', 'native', 'native']},
          positions: view('float32x3', vertexCapacity),
          triangles: view('uint32x3', triangleCapacity),
          status: {
            ...geometryStatus(),
            iterationCount: statusWord(),
            converged: statusWord(),
            iterationLimitReached: statusWord()
          }
        },
        parameters: view('float32', GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH),
        output: {
          positions: view('float32x3', vertexCapacity),
          triangles: view('uint32x3', triangleCapacity),
          vertexSourceRows: view('uint32', vertexCapacity),
          triangleSourceRows: view('uint32', triangleCapacity),
          remap: view('uint32', vertexCapacity),
          maximumDisplacement: view('float32', 1),
          status: {
            ...geometryStatus(),
            candidateOverflow: statusWord(),
            inputIncomplete: statusWord(),
            invalidCount: statusWord(),
            approximation: statusWord(),
            collapseCount: statusWord(),
            errorLimitReached: statusWord()
          }
        }
      })
    );
  });
}
add('GPUPolygonOverlayWithMembership', 'binary overlay with two pages per operand', context => {
  const packed = () => ({...polygons(context, 8), kind: 'polygons' as const});
  const allocate = <Format extends 'uint32' | 'float32x2' | 'float32x4'>(
    name: string,
    format: Format,
    length: number
  ) => context.view(format, length, name);
  context.graph.add(
    context.construct(GPUPolygonOverlayWithMembership, {
      left: packed(),
      right: packed(),
      operation: 'intersection',
      vertexTolerance: 1 / 64,
      capacity: {intersections: 128, nodedSegments: 256},
      candidateCapacity: {left: 4097, right: 4097},
      output: makeOverlayOutput(allocate, 16)
    })
  );
});

add(
  'GPUBufferSurfaceWithMembership',
  'independent polygon buffers with dissolve and provenance',
  context => {
    const allocate = <Format extends 'uint32' | 'float32x2' | 'float32x4'>(
      name: string,
      format: Format,
      length: number
    ) => context.view(format, length, name);
    context.graph.add(
      context.construct(GPUBufferSurfaceWithMembership, {
        geometry: {
          kind: 'polygons',
          positions: context.view('float32x2', 16, 'positions'),
          featureOffsets: context.view('uint32', 5, 'feature-offsets'),
          polygonOffsets: context.view('uint32', 5, 'polygon-offsets'),
          ringOffsets: context.view('uint32', 5, 'ring-offsets'),
          sourceIds: context.view('uint32', 4, 'source-ids')
        },
        parameters: context.view('float32', 4, 'parameters'),
        distances: context.view('float32', 4, 'distances'),
        dissolve: true,
        joinStyle: 'mitre',
        vertexTolerance: 1 / 64,
        capacity: {intersections: 256, nodedSegments: 512},
        output: makeBufferMembershipOutput(allocate)
      })
    );
  }
);
add(
  'GPUBufferSurfaceWithMembership',
  'undissolved multiline buffers with square caps and small destinations',
  context => {
    const allocate = <Format extends 'uint32' | 'float32x2' | 'float32x4'>(
      name: string,
      format: Format,
      length: number
    ) => context.view(format, length, name);
    context.graph.add(
      context.construct(GPUBufferSurfaceWithMembership, {
        geometry: {
          kind: 'lines',
          positions: context.view('float32x2', 6, 'positions'),
          featureOffsets: context.view('uint32', 3, 'feature-offsets'),
          lineOffsets: context.view('uint32', 4, 'line-offsets'),
          sourceIds: context.view('uint32', 2, 'source-ids')
        },
        parameters: context.view('float32', 4, 'parameters'),
        distances: context.view('float32', 2, 'distances'),
        dissolve: false,
        joinStyle: 'mitre',
        capStyle: 'square',
        vertexTolerance: 1 / 64,
        capacity: {intersections: 256, nodedSegments: 512},
        output: makeBufferMembershipOutput(allocate, 2, 5)
      })
    );
  }
);

add(
  'GPUAntimeridianLineCut',
  'packed line cutting with hierarchical scans and bounded outputs',
  context => {
    const allocate = <Format extends 'uint32' | 'float32x2' | 'float32x4'>(
      name: string,
      format: Format,
      length: number
    ) => context.view(format, length, name);
    context.graph.add(
      context.construct(GPUAntimeridianLineCut, {
        positions: context.view('float32x2', 257, 'positions'),
        lineOffsets: context.view('uint32', 8, 'line-offsets'),
        output: makeCutOutput(allocate, 64, 128)
      })
    );
  }
);

add(
  'GPUAbsolutePoseConsensus',
  'batched P3P with tiled scores, refinement and audit views',
  context => {
    const rowCount = 257;
    const hypothesisCount = 16;
    const slotCount = hypothesisCount * 4;
    context.graph.add(
      new GPUAbsolutePoseConsensus({
        mode: 'p3p',
        source: context.view('float32x3', rowCount),
        target: context.view('float32x2', rowCount),
        mask: context.view('uint32', rowCount),
        parameters: context.view('uint32', ABSOLUTE_POSE_PARAMETER_LENGTH),
        hypothesisCount,
        hypothesisBatchSize: 8,
        maximumIterations: 4,
        output: {
          transform: context.view('float32', ABSOLUTE_POSE_TRANSFORM_LENGTH),
          inliers: context.view('uint32', rowCount),
          inlierCount: context.view('uint32', 1),
          truncatedCost: context.view('float32', 1),
          validity: context.view('uint32', 1),
          status: {
            iterationCount: context.view('uint32', 1),
            converged: context.view('uint32', 1),
            iterationLimitReached: context.view('uint32', 1)
          },
          hypotheses: {
            transforms: context.view('float32', slotCount * ABSOLUTE_POSE_TRANSFORM_LENGTH),
            inlierCount: context.view('uint32', slotCount),
            truncatedCost: context.view('float32', slotCount),
            sampleRows: context.view('uint32', hypothesisCount * 3)
          }
        }
      })
    );
  }
);

export const COVERAGE_GEOMETRY_CASES: readonly KernelAuditCase[] = cases;
