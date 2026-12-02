// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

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
  DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT,
  GPUCartogramQualityReport,
  GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH,
  GPUFeatureDisplacement,
  GPUFlowCartogram,
  GPULabelConflictGraph,
  GPUPointLabelPlacement,
  GPUWindingNumber,
  GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH,
  GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS,
  GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH,
  GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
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
import {createCartogramOutputViews} from '../../gpu-spatial-analysis/cartogram-quality/cartogram-quality-test-views';
import {createTopologyOutput} from '../../gpu-spatial-analysis/geometry-refinement/topology-output';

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

export const COVERAGE_GEOMETRY_CASES: readonly KernelAuditCase[] = cases;
