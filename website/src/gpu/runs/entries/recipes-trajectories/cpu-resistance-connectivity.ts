// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUResistanceConnectivityOperation} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/api';
import {type CPUAnalysisOperation} from '@luma-contributors/analysis/analysis-core';
import {CPUData, CPUVector, getGPUVectorFormatInfo, type GPUVectorFormat} from '@luma.gl/graph/api';
import {defineOperationRun} from '../../define-run';
import {createPointIndex} from '../../pick';
import {parameters} from './cpu-resistance-connectivity.parameters';

// Series and parallel branches, a self edge and a barrier from the headless resistance fixture.
export function createResistanceNetwork(world: {width: number; height: number}, bottom = 0) {
  const positions = Float32Array.from(
    [0.11, 0.36, 0.29, 0.78, 0.48, 0.36, 0.67, 0.5, 0.87, 0.73, 0.87, 0.2],
    (value, index) =>
      index % 2 === 0 ? value * world.width : (bottom + (1 - bottom) * value) * world.height
  );
  return {
    positions,
    vertexCount: positions.length / 2,
    edges: Uint32Array.of(0, 1, 2, 1, 0, 2, 2, 0, 1, 1, 2, 3, 3, 4),
    conductances: Float32Array.of(1, 1, 0.25, 0.25, 7, 0, 2),
    // Draw positive branches between distinct nodes once. The solver receives every edge row.
    visibleEdges: Uint32Array.of(0, 1, 2, 1, 0, 2, 3, 4)
  };
}

type ResistanceVector = {format: GPUVectorFormat; values: Float32Array | Uint32Array};

export async function runResistanceStage(
  device: Device,
  operation: CPUAnalysisOperation,
  vectors: Record<string, ResistanceVector>,
  outputs: readonly string[]
) {
  const graph = new GPUGraph();
  const inputs: Record<string, CPUVector> = {};
  for (const [name, {format, values}] of Object.entries(vectors)) {
    const length = values.length / getGPUVectorFormatInfo(format).components;
    graph.addInput(name, gpuGraph.vector(format, {length}));
    inputs[name] = new CPUVector({format, data: [new CPUData({buffer: values, format, length})]});
  }
  graph.add(operation);
  const compiled = graph.compile(device, {
    outputs,
    outputLocations: Object.fromEntries(outputs.map(name => [name, 'cpu' as const]))
  });
  try {
    const result = (await compiled.run({inputs})) as Record<string, unknown>;
    return Object.fromEntries(
      outputs.map(name => {
        const vector = result[name];
        if (!(vector instanceof CPUVector) || vector.data.length !== 1) {
          throw new Error(`Expected one packed resistance output chunk for ${name}`);
        }
        const [chunk] = vector.data;
        const ArrayType = vector.format.startsWith('uint32') ? Uint32Array : Float32Array;
        const length = vector.length * getGPUVectorFormatInfo(vector.format).components;
        return [name, new ArrayType(chunk.buffer, chunk.byteOffset, length).slice()] as const;
      })
    );
  } finally {
    compiled.destroy();
  }
}

export default defineOperationRun({
  parameters,
  caption: 'A CPU solve colors the grounded network by voltage. Probe a node to read its voltage.',
  createInputs({world}) {
    const network = createResistanceNetwork(world);
    return {...network, pointIndex: createPointIndex(network.positions)};
  },
  build(builder, {positions, visibleEdges}) {
    return {
      outputs: {
        nodes: builder.upload('nodes', 'float32x2', positions),
        edges: builder.upload('edges', 'uint32x2', visibleEdges)
      }
    };
  },
  async afterRun({device, inputs, values, upload}) {
    const {vertexCount, edges, conductances} = inputs;
    const operation = new CPUResistanceConnectivityOperation({
      edges: 'edges',
      conductances: 'conductances',
      edgeCount: conductances.length,
      vertexCount,
      source: values.source,
      sink: values.sink,
      output: {
        potentials: 'potentials',
        currents: 'currents',
        diagnostics: 'diagnostics',
        status: 'status'
      }
    });
    const result = await runResistanceStage(
      device,
      operation,
      {
        edges: {format: 'uint32x2', values: edges},
        conductances: {format: 'float32', values: conductances}
      },
      ['potentials', 'status']
    );
    const potentials = Float32Array.from(result['potentials']);
    return {
      potentials,
      converged: result['status'][0] === 1,
      voltages: upload('potentials', 'float32', potentials)
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'read node voltage',
    rest: [0.11, 0.64],
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra}) {
      const node = inputs.pointIndex.nearest(pointer.x, pointer.y);
      if (node < 0) return {};
      const potential = extra?.potentials[node];
      if (potential === undefined) return {readout: 'Solving…'};
      const readout = Number.isFinite(potential)
        ? `Node ${node} · ${potential.toFixed(3)} V${extra?.converged ? '' : ' candidate'}`
        : `Node ${node} · no voltage`;
      return {
        glyphs: [
          {
            shape: 'ring',
            at: [inputs.positions[2 * node], inputs.positions[2 * node + 1]],
            radius: 0.04
          }
        ],
        readout
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'segments', context: true, nodes: outputs.nodes, edges: outputs.edges},
    {layer: 'dots', context: true, positions: outputs.nodes, radius: 4},
    ...(extra
      ? [
          {
            layer: 'dots' as const,
            positions: outputs.nodes,
            values: extra.voltages,
            radius: 12,
            range: [0, 1.5] as const
          }
        ]
      : [])
  ]
});
