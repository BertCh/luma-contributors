// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUCatchmentAccessibility} from '../../../src/gpu-spatial-analysis/catchment-accessibility/gpu-catchment-accessibility';
import {GPUHuffTradeAreas} from '../../../src/gpu-spatial-analysis/catchment-accessibility/gpu-huff-trade-areas';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

function createWeights(graph: GPUCommandGraph) {
  return {
    rowCount: 1,
    offsets: createTransientView(graph, 'offsets', 'uint32', 2),
    neighbors: createTransientView(graph, 'neighbors', 'uint32', 1),
    weights: createTransientView(graph, 'weights', 'float32', 1)
  };
}

it('captures catchment method from a prototype getter', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let methodReads = 0;
    class CatchmentProps {
      get method() {
        methodReads++;
        return '2sfca' as const;
      }
      readonly supply = createTransientView(graph, 'supply', 'float32', 1);
      readonly demand = createTransientView(graph, 'demand', 'float32', 1);
      readonly facilityWeights = createWeights(graph);
      readonly output = {accessibility: createTransientView(graph, 'accessibility', 'float32', 1)};
    }
    const props = new CatchmentProps();
    expect(Object.hasOwn(props, 'method')).toBe(false);
    const contributor = new GPUCatchmentAccessibility(props);
    expect(contributor.props.method).toBe('2sfca');
    expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
    expect(methodReads).toBe(1);
  } finally {
    device.destroy();
  }
});

it('captures Huff attractiveness from a prototype getter', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const attractiveness = createTransientView(graph, 'attractiveness', 'float32', 1);
    let attractivenessReads = 0;
    class HuffProps {
      get attractiveness() {
        attractivenessReads++;
        return attractiveness;
      }
      readonly demandWeights = createWeights(graph);
      readonly output = {tradeArea: createTransientView(graph, 'trade-area', 'uint32', 1)};
    }
    const props = new HuffProps();
    expect(Object.hasOwn(props, 'attractiveness')).toBe(false);
    const contributor = new GPUHuffTradeAreas(props);
    expect(contributor.props.attractiveness).toBe(attractiveness);
    expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
    expect(attractivenessReads).toBe(1);
  } finally {
    device.destroy();
  }
});
