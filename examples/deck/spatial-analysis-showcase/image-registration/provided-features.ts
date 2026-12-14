// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {
  XFEAT_DESCRIPTOR_DIMENSIONS,
  type GPUImageFeatureMatchAffine,
  type GPUImageFeatureMatchPairs
} from '@luma-contributors/analysis/raster-analysis';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUCompaction} from '@luma.gl/graph/gpu-primitives';
import {GPUSimilaritySearch} from '@luma.gl/graph/gpu-vector-search';
import {IS_FINITE_VALUE_WGSL} from '../../../../modules/analysis/src/analysis-core/kernels/wgsl-common';
import {createXFeatAffineNodes} from '../../../../modules/analysis/src/raster-analysis/image-feature-match/image-feature-match-affine';
import {
  getXFeatMutualMatchBody,
  XFEAT_PUBLISH_MATCHES_BODY
} from '../../../../modules/analysis/src/raster-analysis/image-feature-match/image-feature-match-kernels';
import {IMAGE_REGISTRATION_ID, type RegistrationImage} from './registration-inputs';

type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;
type FeatureViews = {coordinates: FloatView; descriptors: FloatView; validity: WordView};
const binding = getWGSLKernelBinding;
// Cosine search needs at least one normal component on devices that flush subnormals to zero.
const MINIMUM_NORMAL_FLOAT32_BITS = '0x00800000u';

/** Resolve caller feature validity before either nearest-neighbour search can see the row. */
export function addRegistrationFeatureValidity(
  graph: GPUCommandGraph<void>,
  name: string,
  image: RegistrationImage,
  input: FeatureViews,
  validity: WordView
) {
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${IMAGE_REGISTRATION_ID}-${name}-feature-validity`,
      operation: 'ImageRegistrationDemo',
      invocationCount: validity.length,
      bindings: [
        binding('coordinates', input.coordinates),
        binding('descriptors', input.descriptors),
        binding('suppliedValidity', input.validity),
        binding('validity', validity, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
validity[validityOffset + index] = 0u;
if (suppliedValidity[suppliedValidityOffset + index] == 0u) { return; }
let positionStart = coordinatesOffset + 2u * index;
let column = coordinates[positionStart];
let row = coordinates[positionStart + 1u];
if (!isFiniteValue(column) || !isFiniteValue(row) || column < 0.0 || row < 0.0 ||
    column > ${image.width - 1}.0 || row > ${image.height - 1}.0) { return; }
let descriptorStart = descriptorsOffset + ${XFEAT_DESCRIPTOR_DIMENSIONS}u * index;
var hasNormalComponent = false;
for (var component = 0u; component < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; component++) {
  let value = descriptors[descriptorStart + component];
  if (!isFiniteValue(value)) { return; }
  hasNormalComponent = hasNormalComponent || (bitcast<u32>(value) & 0x7fffffffu) >= ${MINIMUM_NORMAL_FLOAT32_BITS};
}
validity[validityOffset + index] = select(0u, 1u, hasNormalComponent);`
    })
  );
}

/** Match supplied descriptors using the same search and affine implementation as XFeat. */
export function addProvidedFeatureRegistration(
  graph: GPUCommandGraph<void>,
  first: FeatureViews,
  second: FeatureViews,
  parameters: FloatView,
  maximumIterations: number,
  matches: GPUImageFeatureMatchPairs & {status: {complete: WordView}},
  affine: GPUImageFeatureMatchAffine
) {
  const firstCount = first.validity.length;
  const secondCount = second.validity.length;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${IMAGE_REGISTRATION_ID}-${name}`, 'uint32', length);

  function search(name: string, queries: FeatureViews, dataset: FeatureViews) {
    const count = queries.validity.length;
    const outputIds = words(`${name}-rows`, count);
    const outputScores = createTransientView(
      graph,
      `${IMAGE_REGISTRATION_ID}-${name}-scores`,
      'float32',
      count
    );
    new GPUSimilaritySearch({
      id: `${IMAGE_REGISTRATION_ID}-${name}`,
      queries: matrix(queries),
      dataset: matrix(dataset),
      outputIds,
      outputScores,
      resultCounts: words(`${name}-result-counts`, count),
      k: 1,
      metric: 'cosine'
    }).addToGraph(graph);
    return {outputIds, outputScores};
  }

  const forward = search('forward', first, second);
  const backward = search('backward', second, first);
  const rows = words('first-feature-rows', firstCount);
  const flags = words('mutual-flags', firstCount);
  const compacted = words('compacted-mutual-rows', firstCount);
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${IMAGE_REGISTRATION_ID}-select-mutual-matches`,
      operation: 'ImageRegistrationDemo',
      invocationCount: firstCount,
      bindings: [
        binding('forward', forward.outputIds),
        binding('backward', backward.outputIds),
        binding('scores', forward.outputScores, 'read_write'),
        binding('firstDescriptors', first.descriptors),
        binding('secondDescriptors', second.descriptors),
        binding('parameters', parameters),
        binding('rows', rows, 'read_write'),
        binding('flags', flags, 'read_write')
      ],
      body: getXFeatMutualMatchBody(secondCount)
    })
  );
  graph.add(
    new GPUCompaction({
      id: `${IMAGE_REGISTRATION_ID}-compact-mutual-matches`,
      input: rows,
      flags,
      output: compacted,
      count: matches.status.requiredCount
    })
  );
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${IMAGE_REGISTRATION_ID}-publish-mutual-matches`,
      operation: 'ImageRegistrationDemo',
      invocationCount: firstCount,
      bindings: [
        binding('matchCount', matches.status.requiredCount),
        binding('compacted', compacted),
        binding('forward', forward.outputIds),
        binding('sourceScores', forward.outputScores),
        binding('leftRows', matches.leftRows, 'read_write'),
        binding('rightRows', matches.rightRows, 'read_write'),
        binding('scores', matches.scores, 'read_write')
      ],
      body: XFEAT_PUBLISH_MATCHES_BODY
    })
  );
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${IMAGE_REGISTRATION_ID}-publish-match-status`,
      operation: 'ImageRegistrationDemo',
      invocationCount: 1,
      bindings: [
        binding('requiredCount', matches.status.requiredCount),
        binding('count', matches.status.count, 'read_write'),
        binding('overflow', matches.status.overflow, 'read_write'),
        binding('complete', matches.status.complete, 'read_write')
      ],
      body: /* wgsl */ `
count[countOffset] = requiredCount[requiredCountOffset];
overflow[overflowOffset] = 0u;
complete[completeOffset] = 1u;`
    })
  );
  for (const node of createXFeatAffineNodes(graph, {
    id: IMAGE_REGISTRATION_ID,
    maximumIterations,
    keypointCount: firstCount,
    parameters,
    compacted,
    matchCount: matches.status.requiredCount,
    forward: forward.outputIds,
    first: first.coordinates,
    second: second.coordinates,
    output: affine
  })) {
    graph.add(node);
  }
}

function matrix(features: FeatureViews) {
  const rowCount = features.validity.length;
  return {
    dimensions: XFEAT_DESCRIPTOR_DIMENSIONS,
    rowCount,
    chunks: [
      {
        values: features.descriptors,
        rowCount,
        rowStride: XFEAT_DESCRIPTOR_DIMENSIONS,
        sourceRowOffset: 0,
        byteOffset: features.descriptors.byteOffset,
        validity: features.validity
      }
    ]
  };
}
