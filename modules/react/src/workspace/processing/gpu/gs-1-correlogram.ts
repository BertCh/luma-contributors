// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addContiguityOrderCorrelogramRecipe,
  getGPUPermutationParameterValues,
  GPUGlobalPermutationTest,
  GPUSpatialWeightsAlgebra,
  GPU_CONTIGUITY_ORDER_CORRELOGRAM_COLUMNS,
  GPU_GLOBAL_PERMUTATION_SUMMARY
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {readScalars} from '../../../statistics/commands';
import {asNumber, formatNumber, getCriterion} from '../statistics-input';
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
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const COLUMNS = GPU_CONTIGUITY_ORDER_CORRELOGRAM_COLUMNS;
const PERMUTATION = GPU_GLOBAL_PERMUTATION_SUMMARY;

export async function run(input: ToolRun) {
  const device = requireColumnDevice(input);
  const {layer, rows, values, signal} = input;
  const {order: maximumOrder, permutationCount, plan} = prepareAreaTool(input, 'Correlogram');
  checkColumnCapacity(
    device,
    'Correlogram',
    rows.length,
    MAXIMUM_CONTIGUITY_ROWS,
    plan.largestBinding,
    0
  );
  return runColumnGraph(input, 'atlas-correlogram', async context => {
    const {graph, storage} = context;
    const adjacent = addContiguity(input, context, plan);
    const observations = bindAreaObservations(input, context);
    const lag = addAreaLag(context, adjacent.weights, observations);
    const resultsBuffer = storage('correlogram', maximumOrder * COLUMNS.length);
    const incompleteBuffer = storage('incomplete-orders', maximumOrder);
    const recipe = addContiguityOrderCorrelogramRecipe(graph, {
      ...observations,
      weights: adjacent.weights,
      maximumOrder,
      slotCapacity: plan.ringCapacity,
      workCapacity: plan.workCapacity,
      output: {
        correlogram: bind(graph, resultsBuffer, 'float32'),
        incompleteOrders: bind(graph, incompleteBuffer, 'uint32')
      }
    });

    // Exact rings have unique non-self links. Mask both endpoints before counting so a
    // complete graph among the analyzed rows stays detectable with missing rows and islands.
    const activeOrders = recipe.intermediates.orderWeights.map((weights, index) => {
      const id = 'active-order-' + (index + 1);
      const {output, checks} = allocateAreaWeights(context, rows.length, plan.ringCapacity, id);
      const count = storage(id + '-count', 1);
      graph.add(
        new GPUSpatialWeightsAlgebra({
          id,
          operation: 'subgraph',
          weights,
          mask: observations.mask,
          output: {...output, status: {...output.status, count: bind(graph, count, 'uint32')}}
        })
      );
      return {count, checks};
    });

    const parameters = permutationCount
      ? bind(
          graph,
          storage(
            'permutation-parameters',
            getGPUPermutationParameterValues({seed: 1, permutationCount})
          ),
          'uint32'
        )
      : undefined;
    const permutations = parameters
      ? recipe.intermediates.orderWeights.map((weights, index) => {
          const id = 'order-' + (index + 1) + '-permutations';
          const summary = storage(id, PERMUTATION.length);
          const invalidInput = storage(id + '-invalid', 1);
          graph.add(
            new GPUGlobalPermutationTest({
              ...observations,
              id,
              weights,
              parameters,
              maximumPermutations: permutationCount,
              statistic: 'moran',
              alternative: 'two-sided',
              islands: 'exclude',
              output: {
                summary: bind(graph, summary, 'float32'),
                status: {invalidInput: bind(graph, invalidInput, 'uint32')}
              }
            })
          );
          return {summary, check: [invalidInput, id + ' invalid input'] as const};
        })
      : [];

    await context.submit();
    await checkAreaStatuses(input, device, [
      ...adjacent.checks,
      ...lag.checks,
      ...activeOrders.flatMap(order => order.checks),
      ...permutations.map(test => test.check)
    ]);
    const adjacentCount = await readScalars(device, [adjacent.offsets], rows.length);
    signal.throwIfAborted();
    if (!adjacentCount.getUint32(0, true))
      throw new Error('No neighbors found. Choose polygons sharing vertices or edges.');

    const incomplete = await readUint32Buffer(incompleteBuffer, signal, maximumOrder);
    for (const [index, status] of incomplete.entries())
      checkStatusWord(
        status,
        'Correlogram order ' +
          (index + 1) +
          ' capacity (' +
          plan.ringCapacity +
          ' ring edges, ' +
          plan.workCapacity +
          ' working edges)'
      );

    const [results, [means, eligibility], activeCounts, permutationResults] = await Promise.all([
      readFloat32Buffer(resultsBuffer, signal, maximumOrder * COLUMNS.length),
      lag.read(signal),
      readScalars(
        device,
        activeOrders.map(order => order.count),
        0
      ),
      Promise.all(
        permutations.map(test => readFloat32Buffer(test.summary, signal, PERMUTATION.length))
      )
    ]);
    signal.throwIfAborted();
    const statistics: Record<string, number | null> = {};
    const table = Array.from({length: maximumOrder}, (_, index) => {
      const start = index * COLUMNS.length;
      const count = results[start + COLUMNS.count];
      const statistic = count >= 3 ? asNumber(results[start + COLUMNS.statistic]) : null;
      // Moran's I is invariant under relabeling on a complete row-standardized graph.
      // Float32 pair sums and variance can differ by rounding even in this exact tie.
      const complete =
        statistic !== null && activeCounts.getUint32(index * 4, true) === count * (count - 1);
      const permutation = permutationResults[index];
      if (
        statistic !== null &&
        permutation &&
        (permutation[PERMUTATION.permutationCount] !== permutationCount ||
          permutation[PERMUTATION.analysisCount] !== count ||
          (!complete && asNumber(permutation[PERMUTATION.pseudoPValue]) === null))
      )
        throw new Error(
          'WebGPU permutation inference was incomplete at order ' + (index + 1) + '.'
        );
      statistics['Moran’s I · order ' + (index + 1)] = statistic;
      return {
        Order: index + 1,
        Included: count,
        'Moran’s I': statistic,
        Expected: statistic === null ? null : asNumber(results[start + COLUMNS.expected]),
        'Normal p':
          statistic === null || complete ? null : asNumber(results[start + COLUMNS.pNormality]),
        'Permutation p':
          statistic === null || !permutation
            ? null
            : complete
              ? 1
              : asNumber(permutation[PERMUTATION.pseudoPValue])
      };
    });
    if (!table.some(item => item['Moran’s I'] !== null))
      throw new Error(
        'No order has at least three connected, varying observations at float32 precision. Try the CPU engine.'
      );
    const field = 'First-order mean · ' + values['field'];
    return {
      name: 'Correlogram · ' + values['field'],
      source:
        layer.name +
        ' · ' +
        getCriterion(values) +
        ' adjacency by exact order. WebGPU (GPUContiguityWeights, addContiguityOrderCorrelogramRecipe, GPUSpatialWeightsAlgebra, GPUSpatialLag' +
        (parameters
          ? ', GPUGlobalPermutationTest; ' + permutationCount + ' draws with seed 1'
          : '') +
        ').',
      features: rows.map((row, index) => {
        const feature = layer.features[row];
        return {
          ...feature,
          properties: {
            ...feature.properties,
            ...statistics,
            [field]: eligibility[index] > 0 ? asNumber(means[index]) : null
          }
        };
      }),
      style: {field, palette: 'Ocean'},
      summary: [
        ...table.map(item => ({
          label: 'Order ' + item.Order + ' · Moran’s I',
          value: formatNumber(item['Moran’s I'])
        })),
        ...(getPreservedFieldSummary(layer, [field, ...Object.keys(statistics)]) ?? [])
      ],
      table
    };
  });
}
