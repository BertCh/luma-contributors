// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatTileLayout,
  GPUSplatCodebookEncode,
  GPUSplatCodebookQuery,
  GPU_SPLAT_CODEBOOK_MAXIMUM_CODEBOOK_COUNT,
  GPUSplatFeatureLifting,
  GPUSplatSemanticComponents,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ITERATIONS,
  GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS,
  GPU_SPLAT_SEMANTIC_COMPONENTS_PARAMETER_LENGTH,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT,
  GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT,
  GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function makeCodebookAuditFixture({graph, buffer}: KernelAuditContext) {
  const byteOffset = 12;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    graph.createDataView(buffer(byteOffset + length * Uint32Array.BYTES_PER_ELEMENT), {
      format,
      byteOffset,
      length
    });
  const status = () => ({
    complete: view('uint32', 1),
    inputIncomplete: view('uint32', 1),
    approximation: view('uint32', 1)
  });
  const rowCount = 3;
  const featureCount = GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT;
  const codebookCount = GPU_SPLAT_CODEBOOK_MAXIMUM_CODEBOOK_COUNT;
  const shape = {
    rowCount,
    featureCount,
    codebookCount,
    codebook: view('float32', featureCount * codebookCount)
  };
  return {view, status, shape};
}

function buildSemanticComponents(
  context: KernelAuditContext,
  mode: 'labels' | 'scores',
  rowCount: number,
  capacity: number,
  maximumIterations: number,
  minimumSimilarity?: number
): void {
  const {graph, view} = context;
  const common = {
    maximumIterations,
    mask: view('uint32', rowCount),
    neighbors: {
      capacity,
      indices: view('uint32', rowCount * capacity),
      counts: view('uint32', rowCount),
      status: view('uint32', rowCount)
    },
    output: {
      componentIds: view('uint32', rowCount),
      componentSizes: view('uint32', rowCount),
      status: {
        candidateOverflow: view('uint32', 1),
        complete: view('uint32', 1),
        componentCount: view('uint32', 1),
        converged: view('uint32', 1),
        inputIncomplete: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
  const input = {
    validity: view('uint32', rowCount),
    status: {
      complete: view('uint32', 1),
      candidateOverflow: view('uint32', 1),
      precisionCullCount: view('uint32', 1),
      inputIncomplete: view('uint32', 1),
      approximation: view('uint32', 1)
    }
  };
  const contributor =
    mode === 'labels'
      ? context.construct(GPUSplatSemanticComponents, {
          ...common,
          mode,
          input: {...input, labels: view('uint32', rowCount)}
        })
      : context.construct(GPUSplatSemanticComponents, {
          ...common,
          mode,
          input: {...input, scores: view('float32', rowCount)},
          minimumSimilarity,
          parameters:
            minimumSimilarity === undefined
              ? view('float32', GPU_SPLAT_SEMANTIC_COMPONENTS_PARAMETER_LENGTH)
              : undefined
        });
  const nodes = contributor.getCommandNodes(graph);
  if (nodes.length > contributor.estimatedCommandNodeCount) {
    throw new Error(
      `Semantic components declared ${nodes.length} nodes, budget ${contributor.estimatedCommandNodeCount}`
    );
  }
  for (const node of nodes) graph.add(node);
}

function makeFrame(
  {view, maximumRows}: KernelAuditContext,
  width: number,
  height: number,
  rowCount: number
): GPUSplatFramePort {
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  return {
    cameraKind: 'orthographic',
    width,
    height,
    tileSize,
    rowCount,
    records: view('float32', rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
    tileOffsets: view('uint32', tileCount + 1),
    sceneRows: view('uint32', maximumRows(4)),
    cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
    status: {
      count: view('uint32', 1),
      requiredCount: view('uint32', 1),
      overflow: view('uint32', 1),
      precisionCullCount: view('uint32', 1)
    }
  };
}

function makeOutput({view}: KernelAuditContext, rowCount: number) {
  return {
    weightSum: view('float32', rowCount),
    scores: view('float32', rowCount),
    labels: view('uint32', rowCount),
    validity: view('uint32', rowCount),
    status: {
      candidateOverflow: view('uint32', 1),
      precisionCullCount: view('uint32', 1),
      inputIncomplete: view('uint32', 1),
      complete: view('uint32', 1),
      approximation: view('uint32', 1)
    }
  };
}

export const SPLAT_FEATURE_LIFTING_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatCodebookEncode',
    name: 'maximum feature width and dictionary with offset views and all ports',
    build(context) {
      const {view, status, shape} = makeCodebookAuditFixture(context);
      const {rowCount, featureCount} = shape;
      context.graph.add(
        new GPUSplatCodebookEncode({
          ...shape,
          features: view('float32', rowCount * featureCount),
          mask: view('uint32', rowCount),
          validity: view('uint32', rowCount),
          weightSum: view('float32', rowCount),
          inputStatus: {
            ...status(),
            candidateOverflow: view('uint32', 1),
            precisionCullCount: view('uint32', 1)
          },
          output: {codes: view('uint32', Math.ceil(rowCount / 2)), status: status()}
        })
      );
    }
  },
  {
    exportName: 'GPUSplatCodebookQuery',
    name: 'maximum feature width and dictionary with offset views and upstream status',
    build(context) {
      const {view, status, shape} = makeCodebookAuditFixture(context);
      const {rowCount, featureCount} = shape;
      context.graph.add(
        new GPUSplatCodebookQuery({
          ...shape,
          codes: view('uint32', Math.ceil(rowCount / 2)),
          query: view('float32', featureCount),
          sourceIds: view('uint32', rowCount),
          inputStatus: status(),
          output: {
            scores: view('float32', rowCount),
            validity: view('uint32', rowCount),
            sourceIds: view('uint32', rowCount),
            status: status()
          }
        })
      );
    }
  },
  {
    exportName: 'GPUSplatSemanticComponents',
    name: 'maximum rows, neighbor capacity and rounds in label mode',
    build: context =>
      buildSemanticComponents(
        context,
        'labels',
        GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS,
        GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
        GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ITERATIONS
      )
  },
  {
    exportName: 'GPUSplatSemanticComponents',
    name: 'maximum score route with masks, producer status and live cutoff',
    build: context =>
      buildSemanticComponents(
        context,
        'scores',
        GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS,
        GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
        GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ITERATIONS
      )
  },
  {
    exportName: 'GPUSplatSemanticComponents',
    name: 'zero rounds with the maximum literal score cutoff',
    build: context => buildSemanticComponents(context, 'scores', 2, 1, 0, 1)
  },
  {
    exportName: 'GPUSplatSemanticComponents',
    name: 'empty page with live cutoff and source certificate',
    build: context => buildSemanticComponents(context, 'scores', 0, 1, 32)
  },
  {
    exportName: 'GPUSplatSemanticComponents',
    name: 'rows above the page cap',
    build: context =>
      buildSemanticComponents(
        context,
        'labels',
        GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS + 1,
        1,
        0
      )
  },
  {
    exportName: 'GPUSplatSemanticComponents',
    name: 'neighbor stride above the cap',
    build: context =>
      buildSemanticComponents(context, 'labels', 2, GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1, 0)
  },
  {
    exportName: 'GPUSplatSemanticComponents',
    name: 'round budget above the cap',
    build: context =>
      buildSemanticComponents(
        context,
        'labels',
        2,
        1,
        GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ITERATIONS + 1
      )
  },
  {
    exportName: 'GPUSplatSemanticComponents',
    name: 'literal score cutoff above one',
    build: context => buildSemanticComponents(context, 'scores', 2, 1, 0, 2)
  },
  {
    exportName: 'GPUSplatFeatureLifting',
    name: 'maximum feature width with binding-limited images and accumulator',
    build: context => {
      const {graph, view, maximumRows} = context;
      const featureCount = GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT;
      const width = 256;
      const height = Math.floor(maximumRows(4 * featureCount) / width);
      const rowCount = Math.floor((maximumRows(4) - 1) / (3 * (featureCount + 1)));
      const frame = makeFrame(context, width, height, rowCount);
      graph.add(
        new GPUSplatFeatureLifting({
          mode: 'feature',
          featureCount,
          views: [
            {
              frame,
              values: view('float32', width * height * featureCount),
              validity: view('uint32', width * height),
              status: {complete: view('uint32', 1)}
            }
          ],
          query: view('float32', featureCount),
          parameters: view('float32', GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH),
          maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
          output: {...makeOutput(context, rowCount), mean: view('float32', rowCount * featureCount)}
        })
      );
    }
  },
  {
    exportName: 'GPUSplatFeatureLifting',
    name: 'maximum view count with binary masks and float32 logits',
    build: context => {
      const {graph, view, maximumRows} = context;
      const width = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
      const height = Math.floor(maximumRows(4) / width);
      const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
      const frame = makeFrame(context, width, height, rowCount);
      const validity = view('uint32', width * height);
      const status = {complete: view('uint32', 1)};
      const binaryMask = {frame, values: view('uint32', width * height), validity, status};
      const logitMask = {frame, values: view('float32', width * height), validity, status};
      graph.add(
        new GPUSplatFeatureLifting({
          mode: 'mask',
          views: Array.from({length: GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT}, (_, index) =>
            index % 2 === 0 ? binaryMask : logitMask
          ),
          maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
          output: makeOutput(context, rowCount)
        })
      );
    }
  }
];
