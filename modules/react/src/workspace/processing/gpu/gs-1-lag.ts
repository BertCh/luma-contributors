// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUElementwise} from '@luma.gl/graph/gpu-primitives';
import {GPUSpatialWeightsAlgebra} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {asNumber, getCriterion} from '../statistics-input';
import type {ToolRun} from '../types';
import {bind, checkColumnCapacity, requireColumnDevice, runColumnGraph} from './column-graph';
import {MAXIMUM_CONTIGUITY_ROWS, prepareAreaTool} from './gs-1-admission';
import {getPreservedFieldSummary} from './gv-7-precision';
import {
  addAreaLag,
  addContiguity,
  allocateAreaWeights,
  bindAreaObservations,
  checkAreaStatuses
} from './gs-1-topology';
import {readFloat32Buffer, readUint32Buffer} from './pack';

export async function run(input: ToolRun) {
  const device = requireColumnDevice(input);
  const {layer, rows, values, signal} = input;
  const {order, plan} = prepareAreaTool(input, 'Contiguity lag');
  checkColumnCapacity(
    device,
    'Contiguity lag',
    rows.length,
    MAXIMUM_CONTIGUITY_ROWS,
    plan.largestBinding,
    0
  );
  return runColumnGraph(input, 'atlas-contiguity-lag', async context => {
    const {graph, storage} = context;
    const adjacent = addContiguity(input, context, plan);
    const observations = bindAreaObservations(input, context);
    const ring =
      order > 1 ? allocateAreaWeights(context, rows.length, plan.ringCapacity, 'ring') : undefined;
    let weights = adjacent.weights;
    if (ring) {
      const algebra = new GPUSpatialWeightsAlgebra({
        operation: 'higherOrder',
        order,
        weights,
        workCapacity: plan.workCapacity,
        output: ring.output
      });
      graph.add(algebra);
      weights = algebra.outputWeights;
    }
    const lag = addAreaLag(context, weights, observations);
    const differences = storage('differences', rows.length);
    graph.add(
      new GPUElementwise({
        operation: 'subtract',
        input: observations.values,
        inputB: lag.output,
        output: bind(graph, differences, 'float32')
      })
    );
    await context.submit();
    await checkAreaStatuses(input, device, [
      ...adjacent.checks,
      ...(ring?.checks ?? []),
      ...lag.checks
    ]);

    const [offsets, [means, eligibility], deltas] = await Promise.all([
      readUint32Buffer((ring ?? adjacent).offsets, signal, rows.length + 1),
      lag.read(signal),
      readFloat32Buffer(differences, signal, rows.length)
    ]);
    if (order === 1 && !offsets[rows.length])
      throw new Error('No neighbors found. Choose polygons sharing vertices or edges.');
    if (!eligibility.some(value => value > 0)) throw new Error('No finite pairs at this order.');
    const neighbors = await readUint32Buffer(
      (ring ?? adjacent).neighbors,
      signal,
      offsets[rows.length]
    );
    const field = 'Order ' + order + ' mean · ' + values['field'];
    return {
      name: field,
      source:
        layer.name +
        ' · ' +
        getCriterion(values) +
        ' adjacency, exact order ' +
        order +
        '. WebGPU (GPUContiguityWeights' +
        (order > 1 ? ', GPUSpatialWeightsAlgebra' : '') +
        ', GPUSpatialLag, GPUElementwise).',
      spatialWeights: {offsets, neighbors},
      style: {field, palette: 'Ocean'},
      summary: getPreservedFieldSummary(layer, [field, 'Difference from neighbors']),
      features: rows.map((row, index) => {
        const feature = layer.features[row];
        return {
          ...feature,
          properties: {
            ...feature.properties,
            [field]: eligibility[index] > 0 ? asNumber(means[index]) : null,
            'Difference from neighbors': eligibility[index] > 0 ? asNumber(deltas[index]) : null,
            'Neighbors at order': offsets[index + 1] - offsets[index]
          }
        };
      })
    };
  });
}
