// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUTerrainDerivatives,
  type GPUTerrainDerivativesOutput,
  type GPUTerrainDerivativesProps
} from '../../../src/gpu-terrain/terrain-analysis';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {createBand} from '../terrain-test-utils';

it('TYP-11 accepts each derivative output on its own and rejects an empty selection', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      grid: makeGPURasterMetadata({width: 1, height: 1}),
      elevation: createBand(graph, 'elevation', 1),
      parameters: createTransientView(graph, 'parameters', 'float32', 8)
    };
    const hillshadeTexture = graph.createTextureView(
      graph.createTransientTexture({
        id: 'hillshade-texture',
        format: 'r32float',
        width: 1,
        height: 1,
        usage: Texture.STORAGE
      })
    );
    const outputs: GPUTerrainDerivativesOutput[] = [
      {slope: createTransientView(graph, 'slope', 'float32', 1)},
      {aspect: createTransientView(graph, 'aspect', 'float32', 1)},
      {hillshade: createTransientView(graph, 'hillshade', 'float32', 1)},
      {outputValidity: createTransientView(graph, 'validity', 'uint32', 1)},
      {hillshadeTexture}
    ];
    for (const output of outputs) {
      expect(() => new GPUTerrainDerivatives({...props, output})).not.toThrow();
    }
    expect(() => {
      // @ts-expect-error At least one output must have a writer.
      new GPUTerrainDerivatives({...props, output: {}});
    }).toThrow(/^terrain-derivatives requires at least one output$/);
  } finally {
    device.destroy();
  }
});

it('keeps the constructed halo and clamped gradient path after caller mutation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const affine: [number, number, number, number, number, number] = [1, 0, 0, 0, -1, 0];
    const elevation = createBand(graph, 'elevation', 9);
    const originalValues = elevation.storage.values;
    const slope = createTransientView(graph, 'slope', 'float32', 9);
    const props: GPUTerrainDerivativesProps = {
      grid: {...makeGPURasterMetadata({width: 3, height: 3}), affine},
      elevation,
      parameters: createTransientView(graph, 'parameters', 'float32', 8),
      output: {slope},
      borderMode: 'clamp'
    };
    const derivatives = new GPUTerrainDerivatives(props);
    props.borderMode = 'one-sided';
    affine[4] = 1;
    elevation.storage.values = createTransientView(graph, 'other-elevation', 'float32', 9);
    props.output.slope = createTransientView(graph, 'other-slope', 'float32', 9);

    const nodes = derivatives.getCommandNodes(graph);
    const shade = getGPUCommandNodeKernelSources(nodes).find(
      kernel => kernel.id === 'terrain-derivatives-shade'
    );
    expect(derivatives.requiredHalo).toBe(1);
    expect(nodes.map(node => node.id)).not.toContain('terrain-derivatives-one-sided-padding');
    expect(shade?.source).toContain('let gradientIndex = index;');
    expect(derivatives.props.grid.affine[4]).toBe(-1);
    expect(derivatives.props.elevation.storage).toMatchObject({kind: 'buffer'});
    if (derivatives.props.elevation.storage.kind === 'buffer') {
      expect(derivatives.props.elevation.storage.values).toBe(originalValues);
    }
    expect(derivatives.props.output.slope).toBe(slope);
  } finally {
    device.destroy();
  }
});
