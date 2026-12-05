// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BROWN_CONRADY_RECORD_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUPoseRecordConvert,
  MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT
} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import {GPUCrossViewPointQuery} from '../../../src/raster-analysis/cross-view-point-query/index';
import {
  CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH,
  MAXIMUM_CROSS_VIEW_IMAGE_AXIS,
  MAXIMUM_CROSS_VIEW_QUERY_COUNT
} from '../../../src/raster-analysis/cross-view-point-query/cross-view-point-query-parameters';
import {GPUDepthReprojection} from '../../../src/raster-analysis/depth-reprojection/index';
import {
  DEPTH_REPROJECTION_PARAMETER_COUNT,
  MAXIMUM_DEPTH_REPROJECTION_AXIS,
  MAXIMUM_DEPTH_REPROJECTION_FILL_RADIUS
} from '../../../src/raster-analysis/depth-reprojection/depth-reprojection-parameters';
import {
  GPUDepthUnprojection,
  GPU_DEPTH_UNPROJECTION_OPTIONS_LENGTH
} from '../../../src/raster-analysis/depth-unprojection/index';
import {
  MAXIMUM_DISTORTION_ITERATIONS,
  MAXIMUM_IMAGE_AXIS
} from '../../../src/raster-analysis/depth-unprojection/depth-unprojection-parameters';
import {
  EPIPOLAR_FEATURE_SEARCH_LINE_PARAMETER_LENGTH,
  EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH,
  GPUEpipolarFeatureSearch
} from '../../../src/raster-analysis/epipolar-feature-search/index';
import {
  MAXIMUM_EPIPOLAR_EMBEDDING_WIDTH,
  MAXIMUM_EPIPOLAR_QUERY_COUNT,
  MAXIMUM_EPIPOLAR_SEARCH_STEPS
} from '../../../src/raster-analysis/epipolar-feature-search/epipolar-feature-search-parameters';
import {GPUPointAttributeSample} from '../../../src/raster-analysis/point-attribute-sample/index';
import {
  MAXIMUM_POINT_ATTRIBUTE_PAIRS,
  MAXIMUM_POINT_ATTRIBUTE_POINTS,
  MAXIMUM_POINT_ATTRIBUTE_SEARCH_RADIUS
} from '../../../src/raster-analysis/point-attribute-sample/point-attribute-sample-parameters';
import {
  GPUPoseGraphOptimization,
  POSE_GRAPH_INFORMATION_WORD_COUNT,
  POSE_GRAPH_MAXIMUM_EDGE_COUNT,
  POSE_GRAPH_MAXIMUM_ITERATIONS,
  POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS,
  POSE_GRAPH_MAXIMUM_NODE_COUNT,
  POSE_GRAPH_PARAMETER_COUNT,
  POSE_GRAPH_WORDS_PER_POSE
} from '../../../src/raster-analysis/pose-graph-optimization/index';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const auditCases: KernelAuditCase[] = [];
function add(exportName: string, name: string, build: KernelAuditCase['build']): void {
  auditCases.push({exportName, name, build});
}

function makeDepthBand({view}: KernelAuditContext, length: number, id: string) {
  return {
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', length)},
    validity: view('uint32', length)
  };
}

function makePointSampleProps({view}: KernelAuditContext, pointCount: number) {
  return {
    grid: {width: 3, height: 2},
    searchRadius: MAXIMUM_POINT_ATTRIBUTE_SEARCH_RADIUS,
    points: view('float32x2', pointCount),
    pointMap: view('float32x3', 6),
    normals: view('float32x3', 6),
    validity: view('uint32', 6),
    inputComplete: view('uint32', 1),
    output: {
      positions: view('float32x3', pointCount),
      depth: view('float32', pointCount),
      range: view('float32', pointCount),
      normals: view('float32x3', pointCount),
      validity: view('uint32', pointCount)
    },
    pairs: {
      indices: view('uint32x2', MAXIMUM_POINT_ATTRIBUTE_PAIRS),
      distance: view('float32', MAXIMUM_POINT_ATTRIBUTE_PAIRS),
      validity: view('uint32', MAXIMUM_POINT_ATTRIBUTE_PAIRS)
    }
  } satisfies ConstructorParameters<typeof GPUPointAttributeSample>[0];
}

add(
  'GPUPointAttributeSample',
  'maximum query and pair slots with range and completeness',
  context => {
    context.graph.add(
      new GPUPointAttributeSample(makePointSampleProps(context, MAXIMUM_POINT_ATTRIBUTE_POINTS))
    );
  }
);
add('GPUPointAttributeSample', 'pair-only publication with no point rows', context => {
  context.graph.add(new GPUPointAttributeSample(makePointSampleProps(context, 0)));
});
add('GPUPointAttributeSample', 'search radius above the maximum', context => {
  context.construct(GPUPointAttributeSample, {
    ...makePointSampleProps(context, 4),
    searchRadius: MAXIMUM_POINT_ATTRIBUTE_SEARCH_RADIUS + 1
  });
});

function makeCrossViewProps(
  context: KernelAuditContext,
  useDepthTest: boolean
): ConstructorParameters<typeof GPUCrossViewPointQuery>[0] {
  const {view} = context;
  const grid = {width: MAXIMUM_CROSS_VIEW_IMAGE_AXIS, height: MAXIMUM_CROSS_VIEW_IMAGE_AXIS};
  const pixelCount = grid.width * grid.height;
  const queryCount = MAXIMUM_CROSS_VIEW_QUERY_COUNT;
  return {
    firstGrid: grid,
    secondGrid: grid,
    queryPixels: view('float32x2', queryCount),
    firstDepth: makeDepthBand(context, pixelCount, 'first-depth'),
    ...(useDepthTest
      ? {
          secondDepth: makeDepthBand(context, pixelCount, 'second-depth'),
          secondDepthPropagatedFraction: view('float32', pixelCount)
        }
      : {}),
    viewAToViewB: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    viewAToViewBValidity: view('uint32', 1),
    parameters: view('float32', CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH),
    output: {
      pixels: view('float32x2', queryCount),
      rowStatus: view('uint32', queryCount),
      ...(useDepthTest ? {} : {epipolarLines: view('float32x3', queryCount)}),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  };
}
for (const useDepthTest of [true, false]) {
  add(
    'GPUCrossViewPointQuery',
    useDepthTest ? 'maximum queries with observed B depth' : 'maximum queries with epipolar lines',
    context => {
      context.graph.add(new GPUCrossViewPointQuery(makeCrossViewProps(context, useDepthTest)));
    }
  );
}
add('GPUCrossViewPointQuery', 'first grid width above the maximum', context => {
  const props = makeCrossViewProps(context, true);
  context.construct(GPUCrossViewPointQuery, {
    ...props,
    firstGrid: {...props.firstGrid, width: MAXIMUM_CROSS_VIEW_IMAGE_AXIS + 1}
  });
});
add('GPUCrossViewPointQuery', 'query count above the maximum', context => {
  context.construct(GPUCrossViewPointQuery, {
    ...makeCrossViewProps(context, false),
    queryPixels: context.view('float32x2', MAXIMUM_CROSS_VIEW_QUERY_COUNT + 1)
  });
});
add('GPUCrossViewPointQuery', 'provenance without second depth validity', context => {
  const props = makeCrossViewProps(context, true);
  context.construct(GPUCrossViewPointQuery, {
    ...props,
    secondDepth: {...props.secondDepth!, validity: undefined}
  });
});

function makeEpipolarProps(
  {view}: KernelAuditContext,
  useLines: boolean,
  queryCount = MAXIMUM_EPIPOLAR_QUERY_COUNT
): ConstructorParameters<typeof GPUEpipolarFeatureSearch>[0] {
  const embeddingWidth = MAXIMUM_EPIPOLAR_EMBEDDING_WIDTH;
  const makeGrid = () => ({
    width: 6,
    height: 6,
    patchSize: 2,
    patchValidity: view('uint32', 9),
    patchEmbeddings: view('float32', 9 * embeddingWidth)
  });
  return {
    viewA: makeGrid(),
    viewB: makeGrid(),
    embeddingWidth,
    maximumSteps: MAXIMUM_EPIPOLAR_SEARCH_STEPS,
    queryPixels: view('float32x2', queryCount),
    ...(useLines ? {epipolarLines: view('float32x3', queryCount)} : {}),
    parameters: view(
      'float32',
      useLines
        ? EPIPOLAR_FEATURE_SEARCH_LINE_PARAMETER_LENGTH
        : EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH
    ),
    output: {
      matches: view('float32x4', queryCount),
      matchStatus: view('uint32', queryCount),
      status: {approximation: view('uint32', 1)}
    }
  };
}
for (const useLines of [true, false]) {
  add(
    'GPUEpipolarFeatureSearch',
    useLines ? 'maximum search using per-query lines' : 'maximum search using a fundamental matrix',
    context => {
      context.graph.add(new GPUEpipolarFeatureSearch(makeEpipolarProps(context, useLines)));
    }
  );
}
add('GPUEpipolarFeatureSearch', 'empty query batch', context => {
  context.graph.add(new GPUEpipolarFeatureSearch(makeEpipolarProps(context, false, 0)));
});
add('GPUEpipolarFeatureSearch', 'step count above the maximum', context => {
  context.construct(GPUEpipolarFeatureSearch, {
    ...makeEpipolarProps(context, true),
    maximumSteps: MAXIMUM_EPIPOLAR_SEARCH_STEPS + 1
  });
});
add('GPUEpipolarFeatureSearch', 'short per-query line view', context => {
  context.construct(GPUEpipolarFeatureSearch, {
    ...makeEpipolarProps(context, true, 5),
    epipolarLines: context.view('float32x3', 4)
  });
});

function makeDepthReprojectionProps(context: KernelAuditContext) {
  const {view} = context;
  const grid = {width: MAXIMUM_DEPTH_REPROJECTION_AXIS, height: 2048};
  const pixelCount = grid.width * grid.height;
  return {
    grid,
    outputGrid: grid,
    input: makeDepthBand(context, pixelCount, 'previous-depth'),
    parameters: view('float32', DEPTH_REPROJECTION_PARAMETER_COUNT),
    previousToCurrent: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    previousToCurrentValidity: view('uint32', 1),
    previousAge: view('uint32', pixelCount),
    frameGap: view('uint32', 1),
    freshDepth: makeDepthBand(context, pixelCount, 'fresh-depth'),
    fillRadius: MAXIMUM_DEPTH_REPROJECTION_FILL_RADIUS,
    output: {
      depth: view('float32', pixelCount),
      validity: view('uint32', pixelCount),
      age: view('uint32', pixelCount),
      pixelStatus: view('uint32', pixelCount),
      propagatedFraction: view('float32', pixelCount),
      status: {approximation: view('uint32', 1)}
    }
  } satisfies ConstructorParameters<typeof GPUDepthReprojection>[0];
}
add('GPUDepthReprojection', 'maximum source and destination grids with provenance', context => {
  context.graph.add(new GPUDepthReprojection(makeDepthReprojectionProps(context)));
});
add('GPUDepthReprojection', 'grid axis above the maximum', context => {
  const props = makeDepthReprojectionProps(context);
  context.construct(GPUDepthReprojection, {
    ...props,
    grid: {...props.grid, width: props.grid.width + 1}
  });
});
add('GPUDepthReprojection', 'grid pixel count above the maximum', context => {
  const props = makeDepthReprojectionProps(context);
  context.construct(GPUDepthReprojection, {
    ...props,
    grid: {...props.grid, height: props.grid.height + 1}
  });
});
add('GPUDepthReprojection', 'fill radius above the maximum', context => {
  context.construct(GPUDepthReprojection, {
    ...makeDepthReprojectionProps(context),
    fillRadius: MAXIMUM_DEPTH_REPROJECTION_FILL_RADIUS + 1
  });
});

function makeUnprojectionProps(context: KernelAuditContext) {
  const {view, maximumRows} = context;
  const grid = {
    width: MAXIMUM_IMAGE_AXIS,
    height: Math.floor(maximumRows(16) / MAXIMUM_IMAGE_AXIS)
  };
  const pixelCount = grid.width * grid.height;
  const attributes = () => ({
    colors: view('float32x4', pixelCount),
    colorValidity: view('uint32', pixelCount),
    normals: view('float32x3', pixelCount),
    normalValidity: view('uint32', pixelCount)
  });
  return {
    grid,
    maximumIterations: MAXIMUM_DISTORTION_ITERATIONS,
    relativeDepth: makeDepthBand(context, pixelCount, 'relative-depth'),
    intrinsics: view('float32', GPU_PINHOLE_RECORD_LAYOUT.wordCount),
    distortion: view('float32', GPU_BROWN_CONRADY_RECORD_LAYOUT.wordCount),
    cameraToWorld: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    unprojectionParameters: view('float32', GPU_DEPTH_UNPROJECTION_OPTIONS_LENGTH),
    inputComplete: view('uint32', 1),
    ...attributes(),
    output: {
      ...attributes(),
      positions: view('float32x3', pixelCount),
      pixelRows: view('uint32', pixelCount),
      validity: view('uint32', pixelCount),
      status: {
        complete: view('uint32', 1),
        approximation: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  } satisfies ConstructorParameters<typeof GPUDepthUnprojection>[0];
}
add(
  'GPUDepthUnprojection',
  'binding-limited color and normal views with separate calibration',
  context => {
    context.graph.add(new GPUDepthUnprojection(makeUnprojectionProps(context)));
  }
);
add('GPUDepthUnprojection', 'distortion iterations above the maximum', context => {
  context.construct(GPUDepthUnprojection, {
    ...makeUnprojectionProps(context),
    maximumIterations: MAXIMUM_DISTORTION_ITERATIONS + 1
  });
});

function makePoseGraphProps({view}: KernelAuditContext) {
  const nodeCount = POSE_GRAPH_MAXIMUM_NODE_COUNT;
  const edgeCount = POSE_GRAPH_MAXIMUM_EDGE_COUNT;
  return {
    nodeCount,
    edgeCount,
    maximumIterations: POSE_GRAPH_MAXIMUM_ITERATIONS,
    maximumLinearIterations: POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS,
    initialWorldToCamera: view('float32', nodeCount * POSE_GRAPH_WORDS_PER_POSE),
    edgeNodes: view('uint32x2', edgeCount),
    sourceToDestination: view('float32', edgeCount * POSE_GRAPH_WORDS_PER_POSE),
    information: view('float32', edgeCount * POSE_GRAPH_INFORMATION_WORD_COUNT),
    rowOffsets: view('uint32', nodeCount + 1),
    incidences: view('uint32', edgeCount * 2),
    parameters: view('float32', POSE_GRAPH_PARAMETER_COUNT),
    output: {
      worldToCamera: view('float32', nodeCount * POSE_GRAPH_WORDS_PER_POSE),
      objective: view('float32', 1),
      status: {
        code: view('uint32', 1),
        validity: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  } satisfies ConstructorParameters<typeof GPUPoseGraphOptimization>[0];
}
add(
  'GPUPoseGraphOptimization',
  'maximum sparse graph with pose inversion and iteration budgets',
  context => {
    context.graph.add(new GPUPoseGraphOptimization(makePoseGraphProps(context)));
  }
);
add('GPUPoseGraphOptimization', 'edge count above the maximum', context => {
  context.construct(GPUPoseGraphOptimization, {
    ...makePoseGraphProps(context),
    edgeCount: POSE_GRAPH_MAXIMUM_EDGE_COUNT + 1
  });
});
add('GPUPoseGraphOptimization', 'linear iterations above the maximum', context => {
  context.construct(GPUPoseGraphOptimization, {
    ...makePoseGraphProps(context),
    maximumLinearIterations: POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS + 1
  });
});

add('GPUPoseRecordConvert', 'pose count above the maximum', context => {
  const {view} = context;
  context.construct(GPUPoseRecordConvert, {
    mode: 'invert',
    poseCount: MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT + 1,
    records: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    output: {
      records: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
      rowStatus: view('uint32', 1)
    }
  });
});

export const SPATIAL_PERCEPTION_GEOMETRY_AUDIT_CASES: readonly KernelAuditCase[] = auditCases;
