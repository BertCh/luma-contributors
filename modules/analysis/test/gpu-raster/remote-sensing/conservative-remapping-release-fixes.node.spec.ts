// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPURasterConservativeRemapping,
  type GPURasterConservativeRemappingProps
} from '../../../src/raster-analysis/remote-sensing/gpu-raster-conservative-remapping';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

function createRowProps(
  graph: GPUCommandGraph,
  {sourceWidth = 2, translation = 0, offset = 0, sourceSpacing = 1, destinationSpacing = 1} = {}
) {
  const stride = (Math.ceil(destinationSpacing / sourceSpacing) + 1) * 2;
  return {
    source: {
      width: sourceWidth,
      height: 1,
      origin: [translation, translation] as [number, number],
      spacing: [sourceSpacing, 1] as [number, number]
    },
    destination: {
      width: 1,
      height: 1,
      origin: [translation + offset, translation] as [number, number],
      spacing: [destinationSpacing, 1] as [number, number]
    },
    values: createTransientView(graph, 'values', 'float32', sourceWidth),
    mask: createTransientView(graph, 'mask', 'uint32', sourceWidth),
    normalization: 'destination-area' as const,
    preparedWeights: {
      indices: createTransientView(graph, 'indices', 'uint32', stride),
      areas: createTransientView(graph, 'areas', 'float32', stride)
    },
    output: {
      values: createTransientView(graph, 'result', 'float32', 1),
      coveredArea: createTransientView(graph, 'covered-area', 'float32', 1),
      status: createTransientView(graph, 'status', 'uint32', 1)
    }
  };
}

it('prepares the same half-cell source indices and areas after translation by 2^50', () => {
  const device = createNullWebGPUDevice();
  try {
    const results = [0, 2 ** 50].map(translation => {
      const graph = new GPUCommandGraph(device);
      const props = createRowProps(graph, {translation, offset: 0.5});
      const contributor = new GPURasterConservativeRemapping(props);
      const memory = createCPUGraphMemory();
      memory.write(props.values, Float32Array.of(0, 10));
      memory.write(props.mask, Uint32Array.of(1, 1));
      executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
      return {
        indices: Array.from(memory.readUint32(props.preparedWeights.indices)),
        areas: Array.from(memory.readFloat32(props.preparedWeights.areas)),
        values: Array.from(memory.readFloat32(props.output.values)),
        coveredArea: Array.from(memory.readFloat32(props.output.coveredArea)),
        status: Array.from(memory.readUint32(props.output.status))
      };
    });
    expect(results[1]).toEqual(results[0]);
    expect(results[0]).toEqual({
      indices: [0, 1, 0xffffffff, 0xffffffff],
      areas: [0.5, 0.5, 0, 0],
      values: [5],
      coveredArea: [1],
      status: [0]
    });
  } finally {
    device.destroy();
  }
});

it.each([
  {sourceSpacing: 0.1, destinationSpacing: 0.3, offset: 0, numerator: 3, denominator: 1, units: 0},
  {sourceSpacing: 0.3, destinationSpacing: 0.1, offset: 0, numerator: 1, denominator: 3, units: 0},
  {
    sourceSpacing: 0.1,
    destinationSpacing: 0.25,
    offset: 0.05,
    numerator: 5,
    denominator: 2,
    units: 1
  },
  // 1/4095 falls within the relative offset tolerance, but 1/4096 is exact.
  {
    sourceSpacing: 1,
    destinationSpacing: 1,
    offset: 2 ** 16 + 2 ** -12,
    numerator: 4096,
    denominator: 4096,
    units: 2 ** 28 + 1
  }
])('places edges in rational units for spacing $sourceSpacing into $destinationSpacing and offset $offset', fixture => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPURasterConservativeRemapping(createRowProps(graph, fixture));
    const [prepare] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    expect(prepare.source).toContain(
      `let xLowerUnits = ${fixture.units} + i32(destinationColumn) * ${fixture.numerator};`
    );
    expect(prepare.source).toContain(
      `let xLowerWhole = getFloorQuotient(xLowerUnits, ${fixture.denominator});`
    );
    expect(prepare.source).toContain('let xMinimumOverlap = 0.0;');
  } finally {
    device.destroy();
  }
});

it('lowers captured grids and port maps, including inherited and non-enumerable fields', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createRowProps(graph, {sourceWidth: 1});
    const {values, mask, output, preparedWeights} = props;
    const inherited: GPURasterConservativeRemappingProps = Object.create(props);
    inherited.source = Object.create(props.source);
    inherited.preparedWeights = Object.create(preparedWeights);
    Object.defineProperty(inherited, 'output', {value: Object.create(output)});
    const contributor = new GPURasterConservativeRemapping(inherited);

    props.destination.spacing[0] = 2;
    props.destination.origin[0] = 10;
    props.destination.width = 2;
    props.source.spacing[0] = 3;
    props.source.height = 2;
    inherited.weightMode = 'reuse';
    inherited.values = createTransientView(graph, 'replacement-values', 'float32', 1);
    inherited.mask = createTransientView(graph, 'replacement-mask', 'uint32', 1);
    const {indices, areas} = preparedWeights;
    preparedWeights.indices = createTransientView(graph, 'replacement-indices', 'uint32', 1);
    preparedWeights.areas = createTransientView(graph, 'replacement-areas', 'float32', 1);
    const result = output.values;
    output.values = createTransientView(graph, 'replacement-output', 'float32', 1);

    expect(contributor.props.values).toBe(values);
    expect(contributor.props.mask).toBe(mask);
    expect(contributor.props.preparedWeights?.indices).toBe(indices);
    expect(contributor.props.preparedWeights?.areas).toBe(areas);
    expect(contributor.props.output.values).toBe(result);
    const memory = createCPUGraphMemory();
    memory.write(values, Float32Array.of(8));
    memory.write(mask, Uint32Array.of(1));
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
    expect(memory.readUint32(indices)).toEqual(
      Uint32Array.of(0, 0xffffffff, 0xffffffff, 0xffffffff)
    );
    expect(memory.readFloat32(areas)).toEqual(Float32Array.of(1, 0, 0, 0));
    expect(memory.readFloat32(result)).toEqual(Float32Array.of(8));
    expect(memory.readFloat32(output.coveredArea)).toEqual(Float32Array.of(1));
    expect(memory.readUint32(output.status)).toEqual(Uint32Array.of(0));
  } finally {
    device.destroy();
  }
});
