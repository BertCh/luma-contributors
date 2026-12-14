// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {GPURasterTextureToBuffer, type GPURasterTextureBand} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createPublishNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {PreparedStructureTensorProps} from './gpu-raster-structure-tensor';
import {
  getStructureTensorCornerWGSL,
  getStructureTensorSmoothingWGSL,
  STRUCTURE_TENSOR_METRICS_BODY,
  STRUCTURE_TENSOR_METRICS_DECLARATIONS
} from './raster-structure-tensor-wgsl';
import {
  getStructureTensorProductsWGSL,
  STRUCTURE_TENSOR_BASIS_DECLARATIONS
} from './structure-tensor-gradient-wgsl';

const OPERATION = 'GPURasterStructureTensor';

/** @internal Declares raw band gathering, tensor calculation and optional corner compaction. */
export function getStructureTensorNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: PreparedStructureTensorProps,
  weights: readonly number[],
  cellCount: number
): GPUCommandNode<Parameters>[] {
  const {grid, input, parameters, output, gradientOperator, boundaryMode} = props;
  const {width, height} = grid;
  const nodes: GPUCommandNode<Parameters>[] = [];
  let source: GraphDataView;
  let sourceValidity = input.validity;
  if (input.storage.kind === 'texture') {
    const values = createTransientView(graph, `${id}-raw-values`, input.format, cellCount);
    const validity = createTransientView(graph, `${id}-raw-validity`, 'uint32', cellCount);
    const gather = new GPURasterTextureToBuffer({
      id: `${id}-gather-native`,
      input: input as GPURasterTextureBand,
      output: values,
      outputValidity: validity,
      applyCalibration: false
    });
    nodes.push(...captureGraphCommandNodes(graph, () => gather.addToGraph(graph)));
    source = values;
    sourceValidity = validity;
  } else {
    source = input.storage.values;
  }
  const basisValidity = createTransientView(graph, `${id}-basis-buffer`, 'uint32', 1);
  const products = createTransientView(graph, `${id}-products-buffer`, 'float32x4', cellCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-validate-basis`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'basisWords', view: parameters, type: 'u32', access: 'read'},
        getWGSLKernelBinding('basisValidity', basisValidity, 'read_write')
      ],
      declarations: STRUCTURE_TENSOR_BASIS_DECLARATIONS,
      body: /* wgsl */ `
    let word = basisWordsOffset;
    let matrix = vec4<u32>(basisWords[word], basisWords[word + 1u],
      basisWords[word + 2u], basisWords[word + 3u]);
    basisValidity[basisValidityOffset] = u32(isTensorBasisUsable(matrix));`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-products`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('source', source),
        ...(sourceValidity ? [getWGSLKernelBinding('inputValidity', sourceValidity)] : []),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('basisValidity', basisValidity),
        getWGSLKernelBinding('products', products, 'read_write')
      ],
      ...getStructureTensorProductsWGSL(
        width,
        height,
        input.format,
        input.noDataValue,
        input.scale ?? 1,
        sourceValidity !== undefined,
        gradientOperator === 'sobel'
      )
    })
  );

  let integrated = products;
  if (weights.length > 1) {
    const horizontal = createTransientView(
      graph,
      `${id}-horizontal-buffer`,
      'float32x4',
      cellCount
    );
    integrated = createTransientView(graph, `${id}-integrated-buffer`, 'float32x4', cellCount);
    for (const [axis, sourceTerms, destinationTerms] of [
      ['horizontal', products, horizontal],
      ['vertical', horizontal, integrated]
    ] as const) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-integrate-${axis}`,
          operation: OPERATION,
          invocationCount: cellCount,
          bindings: [
            getWGSLKernelBinding('sourceTerms', sourceTerms),
            getWGSLKernelBinding('destinationTerms', destinationTerms, 'read_write'),
            ...(axis === 'vertical' ? [getWGSLKernelBinding('products', products)] : [])
          ],
          ...getStructureTensorSmoothingWGSL(width, height, weights, boundaryMode, axis)
        })
      );
    }
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-metrics`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('integrated', integrated),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('tensor', output.tensor, 'read_write'),
        getWGSLKernelBinding('eigenvalues', output.eigenvalues, 'read_write'),
        getWGSLKernelBinding('coherence', output.coherence, 'read_write'),
        getWGSLKernelBinding('orientation', output.orientation, 'read_write'),
        getWGSLKernelBinding('harrisResponse', output.harrisResponse, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      declarations: STRUCTURE_TENSOR_METRICS_DECLARATIONS,
      constants: {INTEGRATION_RADIUS: weights.length - 1},
      body: STRUCTURE_TENSOR_METRICS_BODY
    })
  );

  if (output.corners) nodes.push(...getCornerNodes(graph, id, props, cellCount, output.corners));
  return nodes;
}

function getCornerNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {grid, parameters, output, cornerSuppressionRadius, cornerResponse}: PreparedStructureTensorProps,
  cellCount: number,
  corners: NonNullable<PreparedStructureTensorProps['output']['corners']>
): GPUCommandNode<Parameters>[] {
  const flags = createTransientView(graph, `${id}-corner-flags`, 'uint32', cellCount);
  const prefix = createTransientView(graph, `${id}-corner-prefix`, 'uint32', cellCount);
  const responseView = cornerResponse === 'harris' ? output.harrisResponse : output.eigenvalues;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-mark-corners`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('validity', output.validity),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('responses', responseView),
        getWGSLKernelBinding('flags', flags, 'read_write')
      ],
      ...getStructureTensorCornerWGSL(
        grid.width,
        grid.height,
        cornerSuppressionRadius,
        cornerResponse
      )
    }),
    ...new GPUScan({
      id: `${id}-scan-corners`,
      input: flags,
      output: prefix,
      mode: 'inclusive'
    }).getCommandNodes(graph)
  ];
  if (corners.ids.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-scatter-corners`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('flags', flags),
          getWGSLKernelBinding('prefix', prefix),
          getWGSLKernelBinding('ids', corners.ids, 'read_write')
        ],
        declarations: 'override CORNER_CAPACITY: u32;',
        constants: {CORNER_CAPACITY: corners.ids.length},
        body: /* wgsl */ `
  if (flags[flagsOffset + index] != 0u) {
    let destination = prefix[prefixOffset + index] - 1u;
    if (destination < CORNER_CAPACITY) { ids[idsOffset + destination] = index; }
  }`
      })
    );
  }
  // Inclusive prefix's last row is the exact count: a 0/1 flag per addressable cell cannot wrap.
  const requiredCount: GraphDataView<'uint32'> = graph.createDataView(prefix.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: prefix.byteOffset + (cellCount - 1) * 4
  });
  nodes.push(
    createPublishNode(graph, {
      id: `${id}-publish-corners`,
      operation: OPERATION,
      requiredCount,
      output: corners
    })
  );
  return nodes;
}
