// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort, GPUCompletenessStatusPort} from '../contracts/status';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validatePowerOfTwo,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {createWGSLKernelNode, type WGSLKernelBinding} from '../kernels/wgsl-kernel-nodes';
import {COUNTER_RANDOM_STREAM_WGSL} from './counter-random-stream-kernels';
import {
  COUNTER_RANDOM_STREAM_ID,
  MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT,
  MAXIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE,
  MINIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE
} from './counter-random-stream-parameters';
import {validateWritableImportHandles} from './validate-writable-import-handles';

const DEFAULT_WORKGROUP_SIZE = 64;
const SUPPORTED_STATUS_FIELDS = ['complete', 'approximation'] as const;

export type GPUCounterRandomStreamOutput = {
  uint32: GraphDataView<'uint32'>;
  uniform: GraphDataView<'float32'>;
  normal: GraphDataView<'float32'>;
  exponential: GraphDataView<'float32'>;
  status: Required<
    Pick<GPUCompletenessStatusPort, 'complete'> & Pick<GPUBoundedResultStatusPort, 'approximation'>
  >;
};

export type GPUCounterRandomStreamProps = {
  id?: string;
  /** Packed uint32x4 rows in (scenario, cell, step, draw) order. */
  keys: GraphDataView<'uint32x4'>;
  /** Exactly one uint32 seed, typically imported from a GPUParameterBuffer. */
  parameters: GraphDataView<'uint32'>;
  /** One-dimensional workgroup size, a power of two from 2 to 256. Defaults to 64. */
  workgroupSize?: number;
  output: GPUCounterRandomStreamOutput;
};

type CounterRandomStreamSnapshot = Readonly<
  Omit<GPUCounterRandomStreamProps, 'output'> & {
    output: Readonly<
      Omit<GPUCounterRandomStreamOutput, 'status'> & {
        status: Readonly<GPUCounterRandomStreamOutput['status']>;
      }
    >;
  }
>;

/**
 * Samples Philox 4x32-10 once per input key and writes four caller-owned results.
 * Compile-time: id, binding layouts (including keys.length), and workgroupSize.
 * Per-frame: the seed and key view contents. Outputs are written on [0, keys.length).
 * status.complete certifies the entire result, including an empty batch. status.approximation
 * flags the fixed-point distribution transforms for nonempty batches.
 */
export class GPUCounterRandomStream implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: CounterRandomStreamSnapshot;

  constructor(inputProps: GPUCounterRandomStreamProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'keys',
      'parameters',
      'workgroupSize',
      'output'
    ]);
    const id = fields.id ?? COUNTER_RANDOM_STREAM_ID;
    const identity = {id, contributor: 'GPUCounterRandomStream'};
    validateRequirement(
      identity,
      Boolean(fields.output),
      'output must provide four views and status'
    );
    const outputFields = captureConstructionFields(fields.output, [
      'uint32',
      'uniform',
      'normal',
      'exponential',
      'status'
    ]);
    const inputStatus = outputFields.status;
    validateRequirement(
      identity,
      inputStatus !== null && typeof inputStatus === 'object',
      'output.status must provide complete and approximation views'
    );
    validateStatusFields(
      id,
      inputStatus,
      SUPPORTED_STATUS_FIELDS,
      name =>
        `output.status.${String(name)} has no writer; supported fields are complete and approximation`
    );
    const status = captureConstructionFields(inputStatus, SUPPORTED_STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    const props = Object.freeze({...fields, output});

    validateSinglePackedView(props.keys, ['uint32x4'], identity, 'keys');
    validateCapacity(
      identity,
      'keys.length',
      props.keys.length,
      0,
      MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT
    );
    validateSinglePackedView(props.parameters, ['uint32'], identity, 'parameters');
    validateViewLength(identity, 'parameters', props.parameters, 1);
    validatePowerOfTwo(
      identity,
      'workgroupSize',
      props.workgroupSize ?? DEFAULT_WORKGROUP_SIZE,
      MINIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE,
      MAXIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE
    );

    for (const [name, view, format] of [
      ['output.uint32', output.uint32, 'uint32'],
      ['output.uniform', output.uniform, 'float32'],
      ['output.normal', output.normal, 'float32'],
      ['output.exponential', output.exponential, 'float32']
    ] as const) {
      validateSinglePackedView(view, [format], identity, name);
      validateRequirement(
        identity,
        view.length >= props.keys.length,
        `${name} must have at least ${props.keys.length} rows`
      );
    }
    for (const [name, view] of [
      ['output.status.complete', status.complete],
      ['output.status.approximation', status.approximation]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(identity, name, view, 1);
    }
    const writableViews = this.getWritableViews(output);
    validateGraphOutputsDisjointFromInputs(id, writableViews, {
      keys: props.keys,
      parameters: props.parameters
    });
    validateDisjointWritableViews(id, writableViews, {strictAlignedBindings: true});
    const {inputs, outputs} = this.getBoundViews(props);
    validateWritableImportHandles(id, outputs, inputs);
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      validateRequirement(
        identity,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
    }
    this.id = id;
    this.props = props;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      props.keys,
      props.parameters,
      ...Object.values(this.getWritableViews(output))
    ]);
    const {inputs, outputs} = this.getBoundViews(props);
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    const statusBindings: WGSLKernelBinding[] = [
      {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
      {name: 'approximation', view: output.status.approximation, type: 'u32', access: 'read_write'}
    ];
    if (props.keys.length === 0) {
      return [
        createWGSLKernelNode(graph, {
          id,
          operation: 'GPUCounterRandomStream',
          variant: 'empty-stream',
          invocationCount: 1,
          workgroupSize: MINIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE,
          bindings: statusBindings,
          body: `complete[completeOffset] = 1u;
  approximation[approximationOffset] = 0u;`
        })
      ];
    }

    return [
      createWGSLKernelNode(graph, {
        id,
        operation: 'GPUCounterRandomStream',
        variant: 'philox-4x32-10',
        invocationCount: props.keys.length,
        workgroupSize: props.workgroupSize ?? DEFAULT_WORKGROUP_SIZE,
        bindings: [
          {name: 'keys', view: props.keys, type: 'u32', access: 'read'},
          {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
          {name: 'uint32Output', view: output.uint32, type: 'u32', access: 'read_write'},
          {name: 'uniformOutput', view: output.uniform, type: 'f32', access: 'read_write'},
          {name: 'normalOutput', view: output.normal, type: 'f32', access: 'read_write'},
          {name: 'exponentialOutput', view: output.exponential, type: 'f32', access: 'read_write'},
          ...statusBindings
        ],
        declarations: COUNTER_RANDOM_STREAM_WGSL,
        body: `let row = keysOffset + 4u * index;
  let key = CounterRandomKey(
    parameters[parametersOffset], keys[row], keys[row + 1u], keys[row + 2u], keys[row + 3u]
  );
  let words = counterRandomWords(key);
  uint32Output[uint32OutputOffset + index] = words.x;
  uniformOutput[uniformOutputOffset + index] = philoxUnitFloat(words.x);
  normalOutput[normalOutputOffset + index] = counterRandomNormalFromWords(words.z, words.w);
  exponentialOutput[exponentialOutputOffset + index] = counterRandomExponentialFromWord(words.y);
  if (index == 0u) {
    complete[completeOffset] = 1u;
    approximation[approximationOffset] = 1u;
  }`
      })
    ];
  }

  private getBoundViews({keys, parameters, output}: CounterRandomStreamSnapshot): {
    inputs: Record<string, GraphDataView>;
    outputs: Record<string, GraphDataView>;
  } {
    if (keys.length === 0) {
      return {
        inputs: {},
        outputs: {
          'output.status.complete': output.status.complete,
          'output.status.approximation': output.status.approximation
        }
      };
    }
    return {inputs: {keys, parameters}, outputs: this.getWritableViews(output)};
  }

  private getWritableViews(output: GPUCounterRandomStreamOutput) {
    return {
      'output.uint32': output.uint32,
      'output.uniform': output.uniform,
      'output.normal': output.normal,
      'output.exponential': output.exponential,
      'output.status.complete': output.status.complete,
      'output.status.approximation': output.status.approximation
    };
  }
}
