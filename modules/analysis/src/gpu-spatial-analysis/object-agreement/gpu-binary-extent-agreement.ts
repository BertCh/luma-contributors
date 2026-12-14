// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateAgreementView} from './agreement-view-validation';
import {createBinaryExtentAgreementNode} from './binary-extent-agreement-kernels';
import {
  BINARY_EXTENT_AGREEMENT_ID,
  GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH
} from './binary-extent-agreement-parameters';

export type GPUBinaryExtentAgreementOutput = {
  /** One row in order (critical success index, frequency bias). Undefined ratios are NaN. */
  metrics: GraphDataView<'float32x2'>;
  /** Zero means a withheld result. A certified table can have undefined ratios. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUBinaryExtentAgreementProps = {
  id?: string;
  /** One packed uint32 word from getGPUBinaryExtentAgreementParameterValues. */
  uint32Parameters: GraphDataView<'uint32'>;
  agreement: {
    /** Four packed float32 cells in [0, 2^56], with reference rows and prediction columns. */
    confusionMatrix: GraphDataView<'float32'>;
    status: {complete: GPUStatusScalar};
  };
  output: GPUBinaryExtentAgreementOutput;
};

/**
 * Scores a certified two-class confusion table. Cells can be counts or nonnegative sample mass.
 * Compile-time: the view layouts. Per-frame: the event class index, four cells and certificate.
 * An index outside [0, 1], a cell outside [0, 2^56], or a failed certificate withholds both scores.
 * A zero union makes CSI undefined. Frequency bias is undefined when observed event mass is zero
 * or the ratio exceeds float32 range.
 */
export class GPUBinaryExtentAgreement implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUBinaryExtentAgreementOutput;
  private readonly uint32Parameters: GraphDataView<'uint32'>;
  private readonly confusionMatrix: GraphDataView<'float32'>;
  private readonly sourceComplete: GPUStatusScalar;

  constructor(props: GPUBinaryExtentAgreementProps) {
    const {
      id = BINARY_EXTENT_AGREEMENT_ID,
      uint32Parameters,
      agreement,
      output
    } = captureConstructionFields(props, ['id', 'uint32Parameters', 'agreement', 'output']);
    this.id = id;
    validateAgreementView(
      id,
      'uint32Parameters',
      uint32Parameters,
      'uint32',
      GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH
    );
    this.uint32Parameters = uint32Parameters;
    validateRequirement(id, Boolean(agreement), 'agreement must supply the binary confusion table');
    const {confusionMatrix, status} = captureConstructionFields(agreement, [
      'confusionMatrix',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(status),
      'agreement.status must supply the completeness certificate'
    );
    const {complete: sourceComplete} = captureConstructionFields(status, ['complete']);
    validateAgreementView(id, 'agreement.confusionMatrix', confusionMatrix, 'float32', 4);
    validateAgreementView(id, 'agreement.status.complete', sourceComplete, 'uint32', 1);
    this.confusionMatrix = confusionMatrix;
    this.sourceComplete = sourceComplete;

    validateRequirement(id, Boolean(output), 'output must supply the caller-owned result views');
    const {metrics, status: outputStatus} = captureConstructionFields(output, [
      'metrics',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(outputStatus),
      'output.status must supply the caller-owned status view'
    );
    const capturedStatus = captureWritableStatusFields(id, outputStatus, ['complete']);
    validateAgreementView(id, 'output.metrics', metrics, 'float32x2', 1);
    validateAgreementView(id, 'output.status.complete', capturedStatus.complete, 'uint32', 1);
    this.output = Object.freeze({metrics, status: capturedStatus});

    const destinations = {
      'output.metrics': metrics,
      'output.status.complete': capturedStatus.complete
    };
    validateDisjointWritableViews(id, destinations, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, destinations, {
      confusionMatrix,
      sourceComplete,
      uint32Parameters
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, uint32Parameters, confusionMatrix, sourceComplete, output} = this;
    validateGraphChunkBindingRanges(graph, id, {
      uint32Parameters,
      'agreement.confusionMatrix': confusionMatrix,
      'agreement.status.complete': sourceComplete,
      'output.metrics': output.metrics,
      'output.status.complete': output.status.complete
    });
    return [
      createBinaryExtentAgreementNode(
        graph,
        id,
        uint32Parameters,
        confusionMatrix,
        sourceComplete,
        output
      )
    ];
  }
}
