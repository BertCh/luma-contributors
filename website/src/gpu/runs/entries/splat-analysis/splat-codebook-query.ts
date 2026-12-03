// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSplatCodebookQuery} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {aimAround} from '../../interaction';
import {allocateSplatStatus} from './_lib/graph';
import {
  addCodebookEncoder,
  CODEBOOK_STATUS_FIELDS,
  createCodebookDirection,
  createCodebookInputs
} from './splat-codebook-encode';
import {parameters} from './splat-codebook-query.parameters';

export default defineOperationRun({
  parameters,
  rebuildOn: ['codebookCount'],
  createInputs: createCodebookInputs,
  build(builder, inputs, {codebookCount}) {
    const {positions, shape, codes, status} = addCodebookEncoder(builder, inputs, codebookCount, 0);
    const query = builder.allocate('query', 'float32', shape.featureCount);
    const sourceIds = builder.upload('source-ids', 'uint32', inputs.sourceIds);
    const scores = builder.allocate('scores', 'float32', shape.rowCount);
    const validity = builder.allocate('score-validity', 'uint32', shape.rowCount);
    const outputIds = builder.allocate('output-ids', 'uint32', shape.rowCount);
    const queryStatus = allocateSplatStatus(builder, 'query', CODEBOOK_STATUS_FIELDS).views;
    builder.graph.add(
      new GPUSplatCodebookQuery({
        ...shape,
        codes: codes.view,
        query: query.view,
        sourceIds: sourceIds.view,
        inputStatus: status,
        output: {
          scores: scores.view,
          validity: validity.view,
          sourceIds: outputIds.view,
          status: queryStatus
        }
      })
    );
    return {
      outputs: {positions, scores},
      update: values => query.write(createCodebookDirection(values.query))
    };
  },
  interaction: aimAround(parameters, {hint: 'aim the query', angle: 'query', convention: 'math'}),
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.positions, radius: 2},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.scores,
      radius: 4,
      ramp: 'diverging',
      range: [-1, 1]
    }
  ]
});
