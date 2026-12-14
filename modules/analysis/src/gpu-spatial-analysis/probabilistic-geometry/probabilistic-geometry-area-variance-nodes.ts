// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUProbabilisticGeometryAreaVarianceOutput,
  GPUProbabilisticGeometryPolygon,
  GPUProbabilisticGeometryVertexUncertainty
} from './gpu-probabilistic-geometry';
import {
  AREA_VARIANCE_WORKGROUP_SIZE,
  getPolygonAreaVarianceKernel
} from './probabilistic-geometry-area-variance-kernels';
import {PROBABILISTIC_GEOMETRY_ROW_WGSL} from './probabilistic-geometry-kernels';

const OPERATION = 'GPUProbabilisticGeometry';

export function getAreaVarianceStatusBindings(
  output: GPUProbabilisticGeometryAreaVarianceOutput
): WGSLKernelBinding[] {
  return [
    {
      name: 'areaApproximation',
      view: output.status.approximation,
      type: 'u32',
      access: 'read_write'
    },
    {
      name: 'areaUnresolvedCount',
      view: output.status.unresolvedCount,
      type: 'u32',
      access: 'read_write'
    }
  ];
}

export function addPolygonAreaVarianceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  pairCount: number,
  polygon: GPUProbabilisticGeometryPolygon,
  uncertainty: GPUProbabilisticGeometryVertexUncertainty,
  hierarchyValid: GraphDataView<'uint32'>,
  output: GPUProbabilisticGeometryAreaVarianceOutput
): void {
  const areaResults = createContributorTransientView(
    graph,
    `${id}-internal-area-results`,
    'float32',
    2 * pairCount
  );
  const topologyBindings: WGSLKernelBinding[] = [
    {name: 'hierarchyValid', view: hierarchyValid, type: 'u32', access: 'read'},
    {name: 'geometryOffsets', view: polygon.geometryOffsets, type: 'u32', access: 'read'}
  ];
  const areaResultsBinding = {name: 'areaResults', view: areaResults, type: 'f32'} as const;

  if (polygon.positions.length === 0) {
    // Zero-length position and uncertainty views need no bindings. A row with any
    // polygons lacks a complete ring, while an empty geometry has a well-defined sum.
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-area-variance-no-vertices`,
        operation: OPERATION,
        variant: 'area-variance-no-vertices',
        invocationCount: pairCount,
        bindings: [...topologyBindings, {...areaResultsBinding, access: 'read_write'}],
        declarations: PROBABILISTIC_GEOMETRY_ROW_WGSL,
        body: /* wgsl */ `let valid = hierarchyValid[hierarchyValidOffset] != 0u &&
    geometryOffsets[geometryOffsetsOffset + index] ==
      geometryOffsets[geometryOffsetsOffset + index + 1u];
  let value = select(getNaN(), 0.0, valid);
  areaResults[areaResultsOffset + 2u * index] = value;
  areaResults[areaResultsOffset + 2u * index + 1u] = value;`
      })
    );
  } else {
    const covariance = uncertainty.kind === 'covariance-factor';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-area-variance`,
        operation: OPERATION,
        variant: covariance ? 'area-variance-covariance-factor' : 'area-variance-independent',
        invocationCount: pairCount * AREA_VARIANCE_WORKGROUP_SIZE,
        workgroupSize: AREA_VARIANCE_WORKGROUP_SIZE,
        guardIndex: false,
        bindings: [
          ...topologyBindings,
          {name: 'polygonOffsets', view: polygon.polygonOffsets, type: 'u32', access: 'read'},
          {name: 'ringOffsets', view: polygon.ringOffsets, type: 'u32', access: 'read'},
          {name: 'positions', view: polygon.positions, type: 'f32', access: 'read'},
          {
            name: 'uncertaintyValues',
            view: covariance ? uncertainty.covarianceFactor : uncertainty.standardDeviation,
            type: 'f32',
            access: 'read'
          },
          {...areaResultsBinding, access: 'read_write'}
        ],
        ...getPolygonAreaVarianceKernel(covariance ? uncertainty.factorCount : 0)
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-area-variance`,
      operation: OPERATION,
      variant: 'area-variance-publication',
      invocationCount: pairCount,
      bindings: [
        {...areaResultsBinding, access: 'read'},
        {name: 'signedAreas', view: output.signedArea, type: 'f32', access: 'read_write'},
        {name: 'variances', view: output.variance, type: 'f32', access: 'read_write'},
        {name: 'areaValidity', view: output.validity, type: 'u32', access: 'read_write'}
      ],
      declarations: PROBABILISTIC_GEOMETRY_ROW_WGSL,
      body: /* wgsl */ `let signedArea = areaResults[areaResultsOffset + 2u * index];
  let variance = areaResults[areaResultsOffset + 2u * index + 1u];
  let valid = isFiniteBits(signedArea) && isFiniteBits(variance);
  signedAreas[signedAreasOffset + index] = select(getNaN(), signedArea, valid);
  variances[variancesOffset + index] = select(getNaN(), variance, valid);
  areaValidity[areaValidityOffset + index] = select(0u, 1u, valid);`
    })
  );

  const validCount = createContributorTransientView(
    graph,
    `${id}-internal-area-valid-count`,
    'uint32',
    1
  );
  const validity = graph.createDataView(output.validity.buffer, {
    format: 'uint32',
    length: pairCount,
    byteOffset: output.validity.byteOffset
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-internal-count-valid-area`,
      input: validity,
      output: validCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-area-variance-status`,
      operation: OPERATION,
      variant: 'area-variance-status',
      invocationCount: 1,
      bindings: [
        ...getAreaVarianceStatusBindings(output),
        {name: 'validCount', view: validCount, type: 'u32', access: 'read'}
      ],
      body: /* wgsl */ `areaApproximation[areaApproximationOffset] = 1u;
  areaUnresolvedCount[areaUnresolvedCountOffset] = ${pairCount}u - validCount[validCountOffset];`
    })
  );
}
