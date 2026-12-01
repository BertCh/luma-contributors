// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUQuantileLISA} from '../../../src/gpu-spatial-analysis/spatial-autocorrelation/gpu-quantile-lisa';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

it('quantile LISA keeps the ineligible count destination and generates its writer', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const view = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const ineligibleCount = view('ineligible-count', 'uint32', 1);
    const otherCount = view('other-count', 'uint32', 1);
    const complete = view('complete', 'uint32', 1);
    let certificateReads = 0;
    let reads = 0;
    const contributor = new GPUQuantileLISA({
      alternative: 'geoda-legacy',
      values: view('values', 'float32', 4),
      weights: {
        offsets: view('offsets', 'uint32', 5),
        neighbors: view('neighbors', 'uint32', 4),
        weights: view('weights', 'float32', 4),
        status: {
          get complete() {
            return ++certificateReads === 1 ? complete : otherCount;
          }
        }
      },
      quantileParameters: view('quantile-parameters', 'uint32', 2),
      parameters: view('parameters', 'uint32', 4),
      maximumPermutations: 9,
      output: {
        membership: view('membership', 'uint32', 4),
        boundaries: view('boundaries', 'float32', 2),
        validCount: view('valid-count', 'uint32', 1),
        classes: view('classes', 'uint32', 4),
        invalidQuantile: view('invalid-quantile', 'uint32', 1),
        exceedances: view('exceedances', 'uint32', 4),
        pseudoPValues: view('pseudo-p-values', 'float32', 4),
        status: {
          overflow: view('overflow', 'uint32', 1),
          get ineligibleCount() {
            return ++reads === 1 ? ineligibleCount : otherCount;
          }
        }
      }
    });

    expect(contributor.props.output.status.ineligibleCount).toBe(ineligibleCount);
    const nodes = contributor.getCommandNodes(graph);
    const writer = getGPUCommandNodeKernelSources(nodes).find(({source}) =>
      /ineligibleCount\[ineligibleCountOffset\]\s*=/.test(source)
    );
    expect(writer).toBeDefined();
    expect(
      getWGSLKernelNodeRecord(graph, writer!.id)?.bindings.find(
        binding => binding.name === 'ineligibleCount'
      )?.view
    ).toBe(ineligibleCount);
    expect(reads).toBe(1);
    expect(contributor.props.weights.status?.complete).toBe(complete);
    expect(certificateReads).toBe(1);
    expect(
      nodes.some(node =>
        getWGSLKernelNodeRecord(graph, node.id)?.bindings.some(binding => binding.view === complete)
      )
    ).toBe(true);
  } finally {
    device.destroy();
  }
});
