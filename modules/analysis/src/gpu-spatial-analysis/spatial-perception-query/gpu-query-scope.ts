// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  importGraphBuffer,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {readPackedBuffer} from '../../analysis-core/kernels/packed-readback';
import {
  createWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUQueryStatusViews, GPUQueryUintView} from './gpu-query-scene-ports';
import type {SpatialQueryStatus} from './spatial-query-stages';

const STATUS_FIELDS = [
  'complete',
  'overflow',
  'candidateOverflow',
  'inputIncomplete',
  'approximation',
  'requiredCount',
  'invalidCount',
  'unresolvedCount'
] as const;

export {GPU_BACKGROUND_LABEL as MISSING_ID} from '../../analysis-core/contracts/camera-geometry';

export function readWords(name: string, view: GraphDataView) {
  return {name, view, type: 'u32', access: 'read'} as const;
}

export function writeWords(name: string, view: GPUQueryUintView) {
  return {name, view, type: 'u32', access: 'read_write'} as const;
}

export function asFloatWords(words: Uint32Array): Float32Array {
  return new Float32Array(words.buffer, words.byteOffset, words.length);
}

export class GPUQueryScope {
  readonly graph: GPUCommandGraph;
  private readonly buffers: Buffer[] = [];
  private compiled?: CompiledGPUCommandGraph;
  private nextId = 0;

  constructor(
    readonly device: Device,
    readonly id: string
  ) {
    this.graph = new GPUCommandGraph(device);
  }

  check(name: string, view: GraphDataView, format: GraphDataView['format'], length: number): void {
    validateSinglePackedView(
      view,
      [format],
      {id: this.id, contributor: 'SpatialPerceptionQuery'},
      name
    );
    validateViewLength(this.id, name, view, length);
  }

  pixels(x: number, y: number): GraphDataView<'float32x2'> {
    return this.floatInput('query-pixel', [x, y], 'float32x2');
  }

  floatInput<Format extends 'float32x2' | 'float32x4'>(
    name: string,
    values: readonly number[],
    format: Format
  ): GraphDataView<Format> {
    const buffer = this.device.createBuffer({
      data: Float32Array.from(values),
      usage: Buffer.STORAGE | Buffer.COPY_DST
    });
    this.buffers.push(buffer);
    return importGraphBuffer(this.graph, this.name(name), buffer, format);
  }

  output(name: string, words: number) {
    const buffer = this.device.createBuffer({
      byteLength: 4 * Math.max(1, words),
      usage: Buffer.STORAGE | Buffer.COPY_SRC
    });
    this.buffers.push(buffer);
    const view = importGraphBuffer(this.graph, this.name(name), buffer, 'uint32', words);
    return {view, read: (count = words) => readPackedBuffer(buffer, 0, 'uint32', count)};
  }

  kernel(name: string, props: Omit<WGSLKernelProps<void>, 'id' | 'operation'>): void {
    this.graph.add(
      createWGSLKernelNode(this.graph, {
        ...props,
        id: this.name(name),
        operation: 'SpatialPerceptionQuery'
      })
    );
  }

  name(base: string): string {
    return `${this.id}-internal-${base}-${this.nextId++}`;
  }

  /** Copy a GPU result into a query-owned readback buffer. The binding need not support COPY_SRC. */
  copyWords(source: GraphDataView, count: number) {
    const output = this.output('publication', count);
    if (count > 0) {
      this.kernel('publish-words', {
        invocationCount: count,
        bindings: [readWords('sourceWords', source), writeWords('answerWords', output.view)],
        body: 'answerWords[answerWordsOffset + index] = sourceWords[sourceWordsOffset + index];'
      });
    }
    return output.read;
  }

  status(views?: GPUQueryStatusViews): () => Promise<SpatialQueryStatus> {
    const fields = STATUS_FIELDS.flatMap(field => {
      const view = views?.[field];
      if (!view) return [];
      this.check(`status.${field}`, view, 'uint32', 1);
      return [{field, read: this.copyWords(view, 1)}];
    });
    return async () => {
      const values: {-readonly [Field in keyof SpatialQueryStatus]: SpatialQueryStatus[Field]} = {};
      for (const {field, read} of fields) {
        const [value] = await read();
        // A supplied certificate must be exactly one. Loss flags use a nonzero test.
        if (field === 'requiredCount' || field === 'unresolvedCount' || field === 'invalidCount') {
          values[field] = value;
        } else {
          values[field] = (field === 'complete' ? value === 1 : value !== 0) ? 1 : 0;
        }
      }
      return values;
    };
  }

  submit(): void {
    this.compiled = this.graph.compile();
    const encoder = this.device.createCommandEncoder({id: this.name('submission')});
    try {
      this.compiled.encode(encoder, {parameters: undefined});
      this.device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  }

  close(): void {
    this.compiled?.destroy();
    for (const buffer of this.buffers) buffer.destroy();
  }
}
