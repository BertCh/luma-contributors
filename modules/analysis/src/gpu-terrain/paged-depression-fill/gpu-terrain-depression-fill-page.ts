// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {checkTerrainGraph, checkTerrainViews} from '../terrain-processing/terrain-processing-utils';

type GPUTerrainDepressionFillPageOutput = GPURasterBufferBand<'float32'> & {
  validity: GraphDataView<'uint32'>;
};

type GPUTerrainDepressionFillPageProps = {
  id: string;
  keys: GraphDataView<'uint32'>;
  labels: GraphDataView<'uint32'>;
  /** The first word is the page token, followed by levels indexed by watershed label. */
  spillLevels: GraphDataView<'uint32'>;
  /** A private one-word handshake stamped by the same command that publishes the page. */
  completion: GraphDataView<'uint32'>;
  output: GPUTerrainDepressionFillPageOutput;
};

/** Applies coarse spill levels to a packed page on a caller-owned graph. @internal */
export class GPUTerrainDepressionFillPage implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: GPUTerrainDepressionFillPageProps;

  constructor(inputProps: GPUTerrainDepressionFillPageProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'keys',
      'labels',
      'spillLevels',
      'completion',
      'output'
    ]);
    this.id = props.id;
    const output = captureConstructionFields(props.output, ['id', 'format', 'storage', 'validity']);
    this.props = {
      ...props,
      output: {...output, storage: captureConstructionFields(output.storage, ['kind', 'values'])}
    };
    const values = this.props.output.storage.values;
    const identity = {id: this.id, contributor: 'GPUTerrainDepressionFillPage'};
    for (const [name, view] of [
      ['keys', props.keys],
      ['labels', props.labels],
      ['spillLevels', props.spillLevels],
      ['completion', props.completion],
      ['output.validity', output.validity]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], identity, name);
    }
    validateSinglePackedView(values, ['float32'], identity, 'output.storage.values');
    validateCapacity(this.id, 'keys.length', props.keys.length);
    validateCapacity(
      this.id,
      'spillLevels.length',
      props.spillLevels.length,
      2,
      props.keys.length + 2
    );
    validateViewLength(this.id, 'completion', props.completion, 1);
    validateViewLength(this.id, 'labels', props.labels, props.keys.length);
    validateViewLength(this.id, 'output.storage.values', values, props.keys.length);
    validateViewLength(this.id, 'output.validity', output.validity, props.keys.length);
    checkTerrainViews(
      this.id,
      [props.keys, props.labels, props.spillLevels],
      [values, output.validity, props.completion]
    );
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {keys, labels, spillLevels, completion, output} = this.props;
    checkTerrainGraph(this.id, graph, [
      keys,
      labels,
      spillLevels,
      output.storage.values,
      output.validity,
      completion
    ]);
    return [
      createWGSLKernelNode(graph, {
        id: `${this.id}-publish`,
        operation: 'GPUTerrainDepressionFillPage',
        invocationCount: keys.length,
        bindings: [
          {name: 'localKeys', view: keys, type: 'u32', access: 'read'},
          {name: 'labels', view: labels, type: 'u32', access: 'read'},
          {name: 'spillLevels', view: spillLevels, type: 'u32', access: 'read'},
          {name: 'filled', view: output.storage.values, type: 'u32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
          {name: 'completion', view: completion, type: 'u32', access: 'read_write'}
        ],
        body: `let label = labels[labelsOffset + index];
  var key = 0xffffffffu;
  if (label < ${spillLevels.length - 1}u) {
    key = max(localKeys[localKeysOffset + index], spillLevels[spillLevelsOffset + 1u + label]);
  }
  let valid = key != 0xffffffffu;
  let word = select(~key, key & 0x7fffffffu, key >= 0x80000000u);
  filled[filledOffset + index] = select(0x7fc00000u, word, valid);
  validity[validityOffset + index] = u32(valid);
  if (index == 0u) {
    completion[completionOffset] = spillLevels[spillLevelsOffset];
  }`
      })
    ];
  }
}
