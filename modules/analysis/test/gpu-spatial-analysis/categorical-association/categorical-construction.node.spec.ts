// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, expectTypeOf, it} from 'vitest';
import {snapshotCategoricalAssociationProps} from '../../../src/gpu-spatial-analysis/categorical-association/categorical-association-contract';
import {GPUColocationQuotient} from '../../../src/gpu-spatial-analysis/categorical-association/gpu-colocation-quotient';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('captures categorical metadata and selected destination views before caller mutation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const weights = createTransientView(graph, 'weights', 'float32', 2);
    const globalQuotients = createTransientView(graph, 'global-quotients', 'float32', 4);
    const props = {
      weights: {
        offsets: createTransientView(graph, 'offsets', 'uint32', 3),
        neighbors: createTransientView(graph, 'neighbors', 'uint32', 2),
        weights,
        information: {rowCount: 2, transform: 'binary' as const, symmetric: true}
      },
      categories: createTransientView(graph, 'categories', 'uint32', 2),
      categoryCount: 2,
      output: {
        globalQuotients,
        localQuotients: createTransientView(graph, 'local-quotients', 'float32', 4)
      }
    };
    const selected = snapshotCategoricalAssociationProps(props, ['globalQuotients']);
    expectTypeOf<keyof typeof selected.output>().toEqualTypeOf<'globalQuotients'>();
    expect(Object.keys(selected.output)).toEqual(['globalQuotients']);
    const contributor = new GPUColocationQuotient(props);

    props.categoryCount = 1;
    props.weights.information.symmetric = false;
    props.weights.weights = globalQuotients;
    props.output.globalQuotients = props.output.localQuotients;

    expect(contributor.props.categoryCount).toBe(2);
    expect(contributor.props.weights.information?.symmetric).toBe(true);
    expect(contributor.props.weights.weights).toBe(weights);
    expect(contributor.props.output.globalQuotients).toBe(globalQuotients);
  } finally {
    device.destroy();
  }
});
