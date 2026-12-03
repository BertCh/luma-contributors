// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH,
  GPURasterEmbeddingAnomaly,
  MAXIMUM_RASTER_EMBEDDING_ANOMALY_LABEL_COUNT,
  GPURasterEmbeddingChange,
  GPURasterEmbeddingChangeClassifier,
  getGPURasterEmbeddingChangeClassifierLayout,
  GPURasterEmbeddingCovariance,
  GPURasterEmbeddingDequantize,
  GPURasterEmbeddingHead,
  getGPURasterEmbeddingHeadLayout,
  MAXIMUM_RASTER_EMBEDDING_HEAD_ITERATIONS,
  MAXIMUM_RASTER_EMBEDDING_HEAD_LABEL_COUNT,
  GPURasterEmbeddingQuantize,
  GPURasterEmbeddingKMeans,
  GPURasterEmbeddingKNearestClassifier,
  GPURasterEmbeddingLinearProbe,
  GPURasterEmbeddingNearestPixels,
  GPURasterEmbeddingProjection,
  GPURasterEmbeddingPyramidLevel,
  GPURasterEmbeddingSimilarity,
  GPURasterEmbeddingTrajectory,
  GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH,
  MAXIMUM_RASTER_EMBEDDING_TRAJECTORY_YEAR_COUNT,
  GPURasterEmbeddingZoneMean
} from '@luma-contributors/analysis/raster-analysis';
import {GPURasterFalseDiscoveryRateMask} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {GPU_ADAM_STEP_PARAMETER_LENGTH} from '@luma-contributors/analysis/analysis-core';
import {createVectorView} from '../../utils/gpu-contributor-test-utils';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const DIMENSIONS = 128;
function makeEmbeddingChangeOutputs({view}: KernelAuditContext, pixelCount: number) {
  return {
    changeProbability: view('float32', pixelCount),
    labels: view('uint32', pixelCount),
    validity: view('uint32', pixelCount),
    status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
  };
}

function addCosineEmbeddingChange(
  context: KernelAuditContext,
  pixelCount: number,
  dimensions: number
): void {
  const {graph, view, construct} = context;
  graph.add(
    construct(GPURasterEmbeddingChangeClassifier, {
      pixelCount,
      dimensions,
      before: view('float32', pixelCount * dimensions),
      after: view('float32', pixelCount * dimensions),
      beforeMask: view('uint32', pixelCount),
      afterMask: view('uint32', pixelCount),
      model: {kind: 'cosine-otsu'},
      output: {...makeEmbeddingChangeOutputs(context, pixelCount), threshold: view('float32', 1)}
    })
  );
}
/** Pixels whose 128-band float32 vectors fill one 128 MiB storage binding exactly. */
const pixelsAtBindingLimit = ({maximumRows}: KernelAuditContext) => maximumRows(DIMENSIONS * 4);

function embeddingTrajectory(
  {graph, view, construct}: KernelAuditContext,
  yearCount: number,
  dimensions: number
): void {
  const chunkLengths = [2, 1, 3];
  const pixelCount = 6;
  const rows = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    components = 1
  ) =>
    createVectorView(
      name,
      format,
      chunkLengths.map((length, index) => view(format, length * components, `${name}-${index}`))
    );
  graph.add(
    construct(GPURasterEmbeddingTrajectory, {
      pixelCount,
      yearCount,
      dimensions,
      vectors: rows('vectors', 'float32', yearCount * dimensions),
      mask: rows('mask', 'uint32', yearCount),
      parameters: view('uint32', GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH),
      output: {
        similarity: rows('similarity', 'float32', yearCount),
        similarityValidity: rows('similarity-validity', 'uint32', yearCount),
        netAngle: rows('net-angle', 'float32'),
        largestStepYearIndex: rows('largest-step-year', 'uint32'),
        largestStepAngle: rows('largest-step-angle', 'float32'),
        cumulativeAngle: rows('cumulative-angle', 'float32'),
        validity: rows('validity', 'uint32')
      }
    })
  );
}

function dequantize(context: KernelAuditContext, withOptional: boolean): void {
  const {graph, view} = context;
  const pixelCount = pixelsAtBindingLimit(context);
  graph.add(
    new GPURasterEmbeddingDequantize({
      pixelCount,
      dimensions: DIMENSIONS,
      normalize: withOptional,
      quantized: view('uint32', (pixelCount * DIMENSIONS) / 4),
      output: {
        vectors: view('float32', pixelCount * DIMENSIONS),
        validity: withOptional ? view('uint32', pixelCount) : undefined
      }
    })
  );
}

function similarity(context: KernelAuditContext, metric: 'cosine' | 'dot', queryCount = 64): void {
  const {graph, view} = context;
  const pixelCount = pixelsAtBindingLimit(context);
  graph.add(
    context.construct(GPURasterEmbeddingSimilarity, {
      pixelCount,
      dimensions: DIMENSIONS,
      queryCount,
      metric,
      vectors: view('float32', pixelCount * DIMENSIONS),
      mask: view('uint32', pixelCount),
      queries: view('float32', queryCount * DIMENSIONS),
      parameters: view('float32', 1),
      output: {
        similarity: view('float32', pixelCount * queryCount),
        maximum: view('float32', pixelCount),
        bestQuery: view('uint32', pixelCount),
        matches: view('uint32', pixelCount)
      }
    })
  );
}

function classifier(
  context: KernelAuditContext,
  trainingCount = 4096,
  metric: 'euclidean' | 'cosine' = 'euclidean',
  searchStructure?: 'tiled' | 'brute-force'
): void {
  const {graph, view} = context;
  const pixelCount = pixelsAtBindingLimit(context);
  graph.add(
    context.construct(GPURasterEmbeddingKNearestClassifier, {
      pixelCount,
      dimensions: DIMENSIONS,
      metric,
      searchStructure,
      vectors: view('float32', pixelCount * DIMENSIONS),
      mask: view('uint32', pixelCount),
      trainingVectors: view('float32', trainingCount * DIMENSIONS),
      trainingLabels: view('uint32', trainingCount),
      trainingCount,
      classCount: 32,
      neighborCount: 16,
      output: {
        labels: view('uint32', pixelCount),
        confidence: view('float32', pixelCount),
        probabilities: view('float32', pixelCount * 32)
      }
    })
  );
}

function covariance(context: KernelAuditContext, rangeCount = 256): void {
  const {graph, view} = context;
  const pixelCount = pixelsAtBindingLimit(context);
  graph.add(
    context.construct(GPURasterEmbeddingCovariance, {
      pixelCount,
      dimensions: DIMENSIONS,
      rangeCount,
      vectors: view('float32', pixelCount * DIMENSIONS),
      mask: view('uint32', pixelCount),
      output: {
        mean: view('float32', DIMENSIONS),
        covariance: view('float32', DIMENSIONS * DIMENSIONS),
        usableCount: view('uint32', 1)
      }
    })
  );
}

function projection(context: KernelAuditContext, componentCount = 16): void {
  const {graph, view} = context;
  const pixelCount = pixelsAtBindingLimit(context);
  graph.add(
    context.construct(GPURasterEmbeddingProjection, {
      pixelCount,
      dimensions: DIMENSIONS,
      componentCount,
      vectors: view('float32', pixelCount * DIMENSIONS),
      mask: view('uint32', pixelCount),
      mean: view('float32', DIMENSIONS),
      components: view('float32', componentCount * DIMENSIONS),
      parameters: view('float32', 6),
      output: {
        projected: view('float32', pixelCount * componentCount),
        rgb: view('float32', pixelCount * 3)
      }
    })
  );
}

function zoneMean(
  context: KernelAuditContext,
  source: 'tuples' | 'zone-raster',
  zoneCount = 65536
): void {
  const {graph, view} = context;
  const pixelCount = pixelsAtBindingLimit(context);
  const tupleCapacity = 1 << 20;
  graph.add(
    context.construct(GPURasterEmbeddingZoneMean, {
      pixelCount,
      dimensions: DIMENSIONS,
      zoneCount,
      vectors: view('float32', pixelCount * DIMENSIONS),
      mask: view('uint32', pixelCount),
      ...(source === 'tuples'
        ? {
            tuples: {
              zoneIds: view('uint32', tupleCapacity),
              cellIds: view('uint32', tupleCapacity),
              fractions: view('float32', tupleCapacity),
              status: {count: view('uint32', 1)}
            }
          }
        : {zoneRaster: view('uint32', pixelCount)}),
      output: {
        means: view('float32', zoneCount * DIMENSIONS),
        weights: view('float32', zoneCount),
        meanLengths: view('float32', zoneCount)
      }
    })
  );
}

function pyramid(context: KernelAuditContext, source: 'vectors' | 'quantized', scale = 16): void {
  const {graph, view} = context;
  const sourceWidth = 512;
  const sourceHeight = 512;
  const sourcePixels = sourceWidth * sourceHeight;
  const outputPixels = Math.ceil(sourceWidth / scale) * Math.ceil(sourceHeight / scale);
  graph.add(
    context.construct(GPURasterEmbeddingPyramidLevel, {
      sourceWidth,
      sourceHeight,
      dimensions: DIMENSIONS,
      scale,
      ...(source === 'vectors'
        ? {vectors: view('float32', sourcePixels * DIMENSIONS)}
        : {quantized: view('uint32', (sourcePixels * DIMENSIONS) / 4)}),
      mask: view('uint32', sourcePixels),
      output: {
        vectors: view('float32', outputPixels * DIMENSIONS),
        validity: view('uint32', outputPixels),
        validCount: view('uint32', outputPixels),
        meanLength: view('float32', outputPixels)
      }
    })
  );
}

function falseDiscoveryRate(
  {graph, view, construct}: KernelAuditContext,
  method: 'benjamini-hochberg' | 'holm',
  withOptional: boolean,
  cellCount = 1 << 20
): void {
  graph.add(
    construct(GPURasterFalseDiscoveryRateMask, {
      cellCount,
      method,
      pValues: view('float32', cellCount),
      validity: withOptional ? view('uint32', cellCount) : undefined,
      parameters: view('float32', 1),
      output: {
        significant: view('uint32', cellCount),
        adjustedPValues: withOptional ? view('float32', cellCount) : undefined,
        effectiveFamilySize: withOptional ? view('uint32', 1) : undefined,
        significantCount: withOptional ? view('uint32', 1) : undefined,
        criticalPValue: withOptional ? view('float32', 1) : undefined,
        histogram: withOptional ? view('uint32', 65536) : undefined
      }
    })
  );
}

/** Kernel-audit cases of RTS-01 (field significance) and RTS-03 (embedding rasters). */
export const RTS_01_03_EMBEDDING_FDR_AUDIT_CASES: readonly KernelAuditCase[] = [
  {
    exportName: 'GPURasterFalseDiscoveryRateMask',
    name: 'rts01-benjamini-hochberg-all-outputs',
    build: context => falseDiscoveryRate(context, 'benjamini-hochberg', true)
  },
  {
    exportName: 'GPURasterFalseDiscoveryRateMask',
    name: 'rts01-holm-mask-only',
    build: context => falseDiscoveryRate(context, 'holm', false)
  },
  {
    exportName: 'GPURasterFalseDiscoveryRateMask',
    name: 'rts01-histogram-above-maximum',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURasterFalseDiscoveryRateMask, {
          cellCount: 1024,
          pValues: view('float32', 1024),
          parameters: view('float32', 1),
          output: {significant: view('uint32', 1024), histogram: view('uint32', 65537)}
        })
      )
  },
  {
    exportName: 'GPURasterEmbeddingDequantize',
    name: 'rts03-int8-128-bands-normalized',
    build: context => dequantize(context, true)
  },
  {
    exportName: 'GPURasterEmbeddingDequantize',
    name: 'rts03-int8-128-bands-raw',
    build: context => dequantize(context, false)
  },
  ...(['tessera-int8', 'float16'] as const).map(format => ({
    exportName: 'GPURasterEmbeddingDequantize',
    name: `emb01-${format}-normalized-masked`,
    build: (context: KernelAuditContext) => {
      const {graph, view} = context;
      const pixelCount = pixelsAtBindingLimit(context);
      graph.add(
        new GPURasterEmbeddingDequantize({
          pixelCount,
          dimensions: DIMENSIONS,
          format,
          normalize: true,
          quantized: view('uint32', (pixelCount * DIMENSIONS) / (format === 'float16' ? 2 : 4)),
          ...(format === 'tessera-int8' ? {scales: view('float32', pixelCount)} : {}),
          mask: view('uint32', pixelCount),
          output: {
            vectors: view('float32', pixelCount * DIMENSIONS),
            validity: view('uint32', pixelCount)
          }
        })
      );
    }
  })),
  ...[false, true].map(withValidity => ({
    exportName: 'GPURasterEmbeddingQuantize',
    name: `emb01-int8-encode-validity-${withValidity}`,
    build: (context: KernelAuditContext) => {
      const {graph, view} = context;
      const pixelCount = pixelsAtBindingLimit(context);
      graph.add(
        new GPURasterEmbeddingQuantize({
          pixelCount,
          dimensions: DIMENSIONS,
          vectors: view('float32', pixelCount * DIMENSIONS),
          mask: view('uint32', pixelCount),
          output: {
            quantized: view('uint32', (pixelCount * DIMENSIONS) / 4),
            ...(withValidity ? {validity: view('uint32', pixelCount)} : {})
          }
        })
      );
    }
  })),
  {
    exportName: 'GPURasterEmbeddingSimilarity',
    name: 'rts03-cosine-64-queries',
    build: context => similarity(context, 'cosine')
  },
  {
    exportName: 'GPURasterEmbeddingSimilarity',
    name: 'rts03-dot-64-queries',
    build: context => similarity(context, 'dot')
  },
  {
    exportName: 'GPURasterEmbeddingSimilarity',
    name: 'rts03-queries-above-maximum',
    build: context => similarity(context, 'cosine', 65)
  },
  {
    exportName: 'GPURasterEmbeddingNearestPixels',
    name: 'rts03-top-16-for-64-queries',
    build: context => {
      const {graph, view} = context;
      const pixelCount = pixelsAtBindingLimit(context);
      graph.add(
        new GPURasterEmbeddingNearestPixels({
          pixelCount,
          dimensions: DIMENSIONS,
          vectors: view('float32', pixelCount * DIMENSIONS),
          mask: view('uint32', pixelCount),
          queryCount: 64,
          queries: view('float32', 64 * DIMENSIONS),
          resultCount: 16,
          output: {
            pixelRows: view('uint32', 64 * 16),
            scores: view('float32', 64 * 16),
            resultCounts: view('uint32', 64)
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingChange',
    name: 'rts03-all-outputs',
    build: context => {
      const {graph, view} = context;
      const pixelCount = pixelsAtBindingLimit(context);
      graph.add(
        new GPURasterEmbeddingChange({
          pixelCount,
          dimensions: DIMENSIONS,
          before: view('float32', pixelCount * DIMENSIONS),
          after: view('float32', pixelCount * DIMENSIONS),
          beforeMask: view('uint32', pixelCount),
          afterMask: view('uint32', pixelCount),
          parameters: view('float32', 1),
          output: {
            similarity: view('float32', pixelCount),
            angle: view('float32', pixelCount),
            magnitude: view('float32', pixelCount),
            changed: view('uint32', pixelCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingTrajectory',
    name: 'emb03-maximum-years-and-dimensions',
    build: context =>
      embeddingTrajectory(context, MAXIMUM_RASTER_EMBEDDING_TRAJECTORY_YEAR_COUNT, 1024)
  },
  {
    exportName: 'GPURasterEmbeddingTrajectory',
    name: 'emb03-years-above-maximum',
    build: context =>
      embeddingTrajectory(context, MAXIMUM_RASTER_EMBEDDING_TRAJECTORY_YEAR_COUNT + 1, 1024)
  },
  {
    exportName: 'GPURasterEmbeddingTrajectory',
    name: 'emb03-dimensions-above-maximum',
    build: context =>
      embeddingTrajectory(context, MAXIMUM_RASTER_EMBEDDING_TRAJECTORY_YEAR_COUNT, 1025)
  },
  {
    exportName: 'GPURasterEmbeddingChangeClassifier',
    name: 'fit maximum pixels and training rows with fitted parameters and zones',
    build: context => {
      const {graph, view, construct} = context;
      const pixelCount = 1048576;
      const dimensions = 1;
      const zoneCount = 65536;
      const classNames = ['unchanged', 'change'];
      const {parameterCount} = getGPURasterEmbeddingChangeClassifierLayout(
        dimensions,
        classNames.length
      );
      graph.add(
        construct(GPURasterEmbeddingChangeClassifier, {
          pixelCount,
          dimensions,
          before: view('float32', pixelCount),
          after: view('float32', pixelCount),
          beforeMask: view('uint32', pixelCount),
          afterMask: view('uint32', pixelCount),
          model: {
            kind: 'fit',
            classNames,
            pixelRows: view('uint32', 4096),
            labels: view('uint32', 4096)
          },
          zones: {zoneRaster: view('uint32', pixelCount), zoneCount},
          output: {
            ...makeEmbeddingChangeOutputs(context, pixelCount),
            fittedParameters: view('float32', parameterCount),
            zones: {mean: view('float32', zoneCount), validCount: view('uint32', zoneCount)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingChangeClassifier',
    name: 'weights maximum dimensions and hidden width',
    build: context => {
      const {graph, view, construct} = context;
      const pixelCount = 16384;
      const dimensions = 256;
      const hiddenWidth = 32;
      const classNames = Array.from({length: 16}, (_, index) => `class ${index}`);
      const {parameterCount} = getGPURasterEmbeddingChangeClassifierLayout(
        dimensions,
        classNames.length,
        hiddenWidth
      );
      graph.add(
        construct(GPURasterEmbeddingChangeClassifier, {
          pixelCount,
          dimensions,
          before: view('float32', pixelCount * dimensions),
          after: view('float32', pixelCount * dimensions),
          beforeMask: view('uint32', pixelCount),
          afterMask: view('uint32', pixelCount),
          model: {
            kind: 'weights',
            classNames,
            hiddenWidth,
            parameters: view('float32', parameterCount)
          },
          output: makeEmbeddingChangeOutputs(context, pixelCount)
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingChangeClassifier',
    name: 'cosine maximum pixels at packed binding limit with threshold',
    build: context => addCosineEmbeddingChange(context, 65536, 512)
  },
  {
    exportName: 'GPURasterEmbeddingChangeClassifier',
    name: 'cosine input exceeds packed binding limit',
    build: context => addCosineEmbeddingChange(context, 65536, 513)
  },
  {
    exportName: 'GPURasterEmbeddingChangeClassifier',
    name: 'learned total scratch exceeds budget',
    build: context => {
      const {graph, view, construct} = context;
      const pixelCount = 131072;
      const dimensions = 128;
      const classNames = ['unchanged', 'change'];
      const {parameterCount} = getGPURasterEmbeddingChangeClassifierLayout(
        dimensions,
        classNames.length
      );
      graph.add(
        construct(GPURasterEmbeddingChangeClassifier, {
          pixelCount,
          dimensions,
          before: view('float32', pixelCount * dimensions),
          after: view('float32', pixelCount * dimensions),
          model: {kind: 'weights', classNames, parameters: view('float32', parameterCount)},
          output: makeEmbeddingChangeOutputs(context, pixelCount)
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingKMeans',
    name: 'rts03-64-clusters-64-iterations',
    build: context => {
      const {graph, view} = context;
      const pixelCount = pixelsAtBindingLimit(context);
      graph.add(
        new GPURasterEmbeddingKMeans({
          pixelCount,
          dimensions: DIMENSIONS,
          vectors: view('float32', pixelCount * DIMENSIONS),
          mask: view('uint32', pixelCount),
          clusterCount: 64,
          maximumIterations: 64,
          output: {
            labels: view('uint32', pixelCount),
            centroids: view('float32', 64 * DIMENSIONS),
            counts: view('uint32', 64),
            status: view('uint32', 3)
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingKNearestClassifier',
    name: 'rts03-4096-training-euclidean',
    build: context => classifier(context)
  },
  {
    exportName: 'GPURasterEmbeddingKNearestClassifier',
    name: 'rts03-4096-training-cosine',
    build: context => classifier(context, 4096, 'cosine')
  },
  {
    exportName: 'GPURasterEmbeddingKNearestClassifier',
    name: 'rts03-4097-training-default-euclidean',
    build: context => classifier(context, 4097)
  },
  {
    exportName: 'GPURasterEmbeddingKNearestClassifier',
    name: 'rts03-4097-training-default-cosine',
    build: context => classifier(context, 4097, 'cosine')
  },
  ...(['euclidean', 'cosine'] as const).map(metric => ({
    exportName: 'GPURasterEmbeddingKNearestClassifier',
    name: `rts03-4096-training-reference-${metric}`,
    build: (context: KernelAuditContext) => classifier(context, 4096, metric, 'brute-force')
  })),
  {
    exportName: 'GPURasterEmbeddingKNearestClassifier',
    name: 'rts03-training-above-maximum',
    // The reference route retains its named limit; the default tiled route accepts 4097 above.
    build: context => classifier(context, 4097, 'euclidean', 'brute-force')
  },
  {
    exportName: 'GPURasterEmbeddingLinearProbe',
    name: 'rts03-64-classes',
    build: context => {
      const {graph, view} = context;
      const pixelCount = pixelsAtBindingLimit(context);
      graph.add(
        new GPURasterEmbeddingLinearProbe({
          pixelCount,
          dimensions: DIMENSIONS,
          classCount: 64,
          vectors: view('float32', pixelCount * DIMENSIONS),
          mask: view('uint32', pixelCount),
          weights: view('float32', 64 * DIMENSIONS),
          bias: view('float32', 64),
          output: {
            labels: view('uint32', pixelCount),
            confidence: view('float32', pixelCount),
            probabilities: view('float32', pixelCount * 64)
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingHead',
    name: 'linear-classification-at-input-binding-limit-with-fit-certificate',
    build: ({graph, view, maximumRows, construct}) => {
      const dimensions = 1024;
      const model = {kind: 'classification', dimensions, classCount: 64} as const;
      const pixelCount = maximumRows(dimensions * 4);
      const {parameterCount} = getGPURasterEmbeddingHeadLayout(model);
      graph.add(
        construct(GPURasterEmbeddingHead, {
          mode: 'inference',
          grid: {
            width: 256,
            height: pixelCount / 256,
            affine: [1, 0, 0, 0, -1, 0],
            pixelInterpretation: 'area'
          },
          model,
          vectors: view('float32', pixelCount * dimensions),
          validity: view('uint32', pixelCount),
          weights: view('float32', parameterCount),
          fitComplete: view('uint32', 1),
          output: {
            probabilities: Array.from({length: model.classCount}, () =>
              view('float32', pixelCount)
            ),
            labels: view('uint32', pixelCount),
            validity: view('uint32', pixelCount),
            status: {complete: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingHead',
    name: 'wide-two-hidden-layer-regression',
    build: ({graph, view, construct}) => {
      const width = 128;
      const height = 128;
      const pixelCount = width * height;
      const model = {
        kind: 'regression',
        dimensions: 1024,
        hiddenWidths: [64, 64],
        bandCount: 64
      } as const;
      const {parameterCount} = getGPURasterEmbeddingHeadLayout(model);
      graph.add(
        construct(GPURasterEmbeddingHead, {
          mode: 'inference',
          grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
          model,
          vectors: view('float32', pixelCount * model.dimensions),
          validity: view('uint32', pixelCount),
          weights: view('float32', parameterCount),
          fitComplete: view('uint32', 1),
          output: {
            values: Array.from({length: model.bandCount}, () => view('float32', pixelCount)),
            validity: view('uint32', pixelCount),
            status: {complete: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingHead',
    name: 'classification-fit-at-label-and-iteration-limits-with-all-status',
    build: ({graph, view, construct}) => {
      const width = 32;
      const height = 32;
      const pixelCount = width * height;
      const rowCount = MAXIMUM_RASTER_EMBEDDING_HEAD_LABEL_COUNT;
      const maximumIterations = MAXIMUM_RASTER_EMBEDDING_HEAD_ITERATIONS;
      const model = {
        kind: 'classification',
        dimensions: 8,
        hiddenWidths: [8, 4],
        classCount: 3
      } as const;
      const {parameterCount} = getGPURasterEmbeddingHeadLayout(model);
      graph.add(
        construct(GPURasterEmbeddingHead, {
          mode: 'fit',
          grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
          model,
          vectors: view('float32', pixelCount * model.dimensions),
          validity: view('uint32', pixelCount),
          pixelRows: view('uint32', rowCount),
          targets: view('uint32', rowCount),
          initialWeights: view('float32', parameterCount),
          adamParameters: view('float32', GPU_ADAM_STEP_PARAMETER_LENGTH),
          maximumIterations,
          output: {
            weights: view('float32', parameterCount),
            lossHistory: view('float32', maximumIterations + 1),
            status: {
              complete: view('uint32', 1),
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              invalidCount: view('uint32', 1),
              iterationLimitReached: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingCovariance',
    name: 'rts03-128-bands-256-ranges',
    build: context => covariance(context)
  },
  {
    exportName: 'GPURasterEmbeddingCovariance',
    name: 'rts03-ranges-above-maximum',
    build: context => covariance(context, 257)
  },
  {
    exportName: 'GPURasterEmbeddingAnomaly',
    name: 'emb04-128-bands-mahalanobis-all-ports',
    build: context => {
      const {graph, view} = context;
      const pixelCount = pixelsAtBindingLimit(context);
      graph.add(
        new GPURasterEmbeddingAnomaly({
          pixelCount,
          dimensions: DIMENSIONS,
          vectors: view('float32', pixelCount * DIMENSIONS),
          mask: view('uint32', pixelCount),
          model: {
            method: 'mahalanobis',
            mean: view('float32', DIMENSIONS),
            covariance: view('float32', DIMENSIONS ** 2),
            parameters: view('float32', GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH)
          },
          output: {
            distance: view('float32', pixelCount),
            validity: view('uint32', pixelCount),
            pValue: view('float32', pixelCount),
            status: {validity: view('uint32', 1), notPositiveDefinite: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingAnomaly',
    name: 'emb04-1024-bands-256-labels-cosine',
    build: context => {
      const {graph, view, maximumRows} = context;
      const dimensions = 1024;
      const labelCount = MAXIMUM_RASTER_EMBEDDING_ANOMALY_LABEL_COUNT;
      const pixelCount = maximumRows(dimensions * 4);
      graph.add(
        new GPURasterEmbeddingAnomaly({
          pixelCount,
          dimensions,
          vectors: view('float32', pixelCount * dimensions),
          mask: view('uint32', pixelCount),
          model: {
            method: 'nearest-label',
            metric: 'cosine',
            labelCount,
            labelVectors: view('float32', labelCount * dimensions)
          },
          output: {
            distance: view('float32', pixelCount),
            validity: view('uint32', pixelCount),
            nearestLabelIndex: view('uint32', pixelCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterEmbeddingProjection',
    name: 'rts03-16-components-rgb',
    build: context => projection(context)
  },
  {
    exportName: 'GPURasterEmbeddingProjection',
    name: 'rts03-components-above-maximum',
    build: context => projection(context, 17)
  },
  {
    exportName: 'GPURasterEmbeddingZoneMean',
    name: 'rts03-65536-zones-tuples',
    build: context => zoneMean(context, 'tuples')
  },
  {
    exportName: 'GPURasterEmbeddingZoneMean',
    name: 'rts03-65536-zones-raster',
    build: context => zoneMean(context, 'zone-raster')
  },
  {
    exportName: 'GPURasterEmbeddingZoneMean',
    name: 'rts03-zones-above-maximum',
    build: context => zoneMean(context, 'zone-raster', 65537)
  },
  {
    exportName: 'GPURasterEmbeddingPyramidLevel',
    name: 'rts03-unit-vector-mean-vectors',
    build: context => pyramid(context, 'vectors')
  },
  {
    exportName: 'GPURasterEmbeddingPyramidLevel',
    name: 'rts03-unit-vector-mean-int8',
    build: context => pyramid(context, 'quantized')
  },
  {
    exportName: 'GPURasterEmbeddingPyramidLevel',
    name: 'rts03-scale-above-maximum',
    build: context => pyramid(context, 'vectors', 17)
  }
];
