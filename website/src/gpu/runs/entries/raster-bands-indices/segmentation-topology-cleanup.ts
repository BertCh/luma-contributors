// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSegmentationTopologyCleanup,
  GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH,
  getGPUSegmentationTopologyCleanupParameterValues,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './segmentation-topology-cleanup.parameters';
import {drawRaster} from './support/bands';

// Enlarged from the GPU specs' enclosed holes, detached instance and forbidden contact.
// Uppercase marks class proposals; the two lowercase patches are probability dips in class A.
const MASK = [
  '........................',
  '...............DD.......',
  '...AAAAAAAA....DD.......',
  '..AAAAAAAAAA............',
  '..AAAAAAAAAAA....BBBB...',
  '..AAAaaAAAAAABBBBBBBB...',
  '..AAAaaAAAAAABBBBBBBB...',
  '..AAAAAAAAAAABBBBBBBB...',
  '..AAAAAAAddAABBBBBBBB...',
  '...AAAAAAddAA...BBBB....',
  '....AAAAAAAA............',
  '..............CCC.......',
  '...EE.........CCC.......',
  '...EE...................'
];
const PROPOSALS: Record<
  string,
  readonly [probability: number, classId: number, instanceId: number]
> = {
  '.': [0.25, 0, 0],
  A: [0.875, 1, 1],
  a: [0.46875, 1, 1],
  d: [0.28125, 1, 1],
  B: [0.75, 2, 2],
  C: [0.625, 3, 3],
  D: [0.8125, 1, 1],
  E: [0.6875, 4, 4]
};

export default defineOperationRun({
  parameters,
  caption: 'Colors show cleaned classes over the synthetic probability raster.',
  createInputs({world}) {
    const columns = MASK[0].length;
    const rows = MASK.length;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    const cells = Array.from(MASK.join(''), symbol => PROPOSALS[symbol]);
    return {
      columns,
      rows,
      grid,
      probabilities: Float32Array.from(cells, cell => cell[0]),
      classes: Uint32Array.from(cells, cell => cell[1]),
      instanceIds: Uint32Array.from(cells, cell => cell[2])
    };
  },
  build(builder, {grid, probabilities, classes, instanceIds}) {
    const probability = builder.upload('probability', 'float32', probabilities);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH
    );
    const plane = (name: string) => builder.allocate(name, 'uint32', classes.length);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const cleanedClasses = plane('classes');
    builder.graph.add(
      new GPUSegmentationTopologyCleanup({
        grid,
        probability: makeGPURasterBand(probability.view, grid, {id: 'probability'}),
        classes: builder.upload('proposed-classes', 'uint32', classes).view,
        instanceIds: builder.upload('proposed-instances', 'uint32', instanceIds).view,
        instanceCount: 4,
        forbiddenAdjacencies: [{name: 'class 1 and class 2', firstClass: 1, secondClass: 2}],
        parameters: settings.view,
        output: {
          classes: cleanedClasses.view,
          instanceIds: plane('instances').view,
          validity: plane('validity').view,
          status: {
            iterationCount: statusWord('iteration-count'),
            converged: statusWord('converged'),
            iterationLimitReached: statusWord('iteration-limit-reached'),
            complete: statusWord('complete')
          }
        }
      })
    );
    return {
      outputs: {probability, cleanedClasses},
      update: values =>
        settings.write(
          getGPUSegmentationTopologyCleanupParameterValues(
            values.probabilityThreshold,
            values.persistenceThreshold
          )
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust both thresholds',
    x: 'probabilityThreshold',
    y: 'persistenceThreshold',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs, outputs, theme}) => [
    drawRaster(inputs, outputs.probability, {context: true, ramp: 'grey', range: [0, 1]}),
    drawRaster(inputs, outputs.cleanedClasses, {
      categories: [[0, 0, 0, 0], ...theme.categories],
      alpha: 0.85
    })
  ]
});
