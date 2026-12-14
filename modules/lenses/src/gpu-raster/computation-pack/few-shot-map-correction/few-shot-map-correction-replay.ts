// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type GPUGraphBufferHandle as GraphBufferHandle,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {readPackedBuffer, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {submitGPUCommandGraphWithTimings} from '@luma-contributors/analysis/computation-record';
import {
  GPUEmbeddingFewShotClassifier,
  type GPUEmbeddingFewShotClassifierProps
} from '@luma-contributors/analysis/raster-analysis';

type ScalarFormat = 'float32' | 'uint32';

/** Imports a packed range of caller-owned storage into this lens's private classifier graph. */
export type FewShotMapCorrectionImport = <Format extends ScalarFormat>(
  name: string,
  buffer: Buffer,
  format: Format,
  length: number,
  byteOffset?: number
) => GraphDataView<Format>;

/** Classifier readbacks, preserving native row ordering and float32 words. */
export type FewShotMapCorrectionResult = {
  labels: Uint32Array;
  /** Pixel-major and class-minor. */
  probabilities: Float32Array;
  /** Largest class probability minus the second largest, as published by the classifier. */
  margin: Float32Array;
  validity: Uint32Array;
  classCounts: Uint32Array;
  suggestions: Readonly<{
    /** The first count IDs are live and in ascending margin order, then pixel ID. */
    ids: Uint32Array;
    count: number;
    requiredCount: number;
    overflow: number;
  }>;
  status: Readonly<{invalidCount: number; candidateOverflow: number; complete: number}>;
};

// Keep readonly tuple types when checking metadata supplied by callers at runtime.
function isReadonlyArray(value: unknown): value is readonly unknown[] {
  return Array.isArray(value);
}

function snapshotGrid(grid: GPURasterMetadata): GPURasterMetadata {
  const {
    width,
    height,
    affine,
    pixelInterpretation,
    coordinateReferenceSystem,
    level,
    levelZeroOrigin
  } = grid;
  return {
    width,
    height,
    affine: isReadonlyArray(affine) ? [...affine] : affine,
    pixelInterpretation,
    coordinateReferenceSystem,
    level,
    levelZeroOrigin: isReadonlyArray(levelZeroOrigin) ? [...levelZeroOrigin] : levelZeroOrigin
  };
}

function snapshotStatus<Status extends object>(
  status: Status,
  fields: readonly (keyof Status & string)[]
): Status {
  // Retain the descriptors for unsupported fields so the classifier can reject them.
  const descriptors: PropertyDescriptorMap = Object.getOwnPropertyDescriptors(status);
  for (const field of fields) {
    descriptors[field] = {value: status[field], enumerable: true};
  }
  return Object.create(Object.getPrototypeOf(status), descriptors) as Status;
}

function snapshotOutput(
  id: string,
  output: GPUEmbeddingFewShotClassifierProps['output']
): GPUEmbeddingFewShotClassifierProps['output'] {
  validateRequirement(
    id,
    output != null,
    'output must supply classification, prototypes, suggestions and status'
  );
  const {labels, probabilities, margin, validity, prototypes, classCounts, suggestions, status} =
    output;
  validateRequirement(
    id,
    status != null,
    'output.status must supply invalidCount, candidateOverflow and complete'
  );
  validateRequirement(id, suggestions != null, 'output.suggestions must supply ids and status');
  const {ids, status: suggestionStatus} = suggestions;
  validateRequirement(
    id,
    suggestionStatus != null,
    'output.suggestions.status must supply count, requiredCount and overflow'
  );
  return {
    labels,
    probabilities,
    margin,
    validity,
    prototypes,
    classCounts,
    suggestions: {
      ids,
      status: snapshotStatus(suggestionStatus, ['count', 'requiredCount', 'overflow'])
    },
    status: snapshotStatus(status, ['invalidCount', 'candidateOverflow', 'complete'])
  };
}

/** Binds the existing classifier alone and compiles once for all revisions. */
export function createFewShotMapCorrectionReplay(
  device: Device,
  id: string,
  bind: (importBuffer: FewShotMapCorrectionImport) => GPUEmbeddingFewShotClassifierProps,
  classCount: number
) {
  const graph = new GPUCommandGraph<undefined>(device, {id});
  const handles = new Map<Buffer, GraphBufferHandle>();
  const buffers = new Map<GraphBufferHandle, Buffer>();

  const importBuffer: FewShotMapCorrectionImport = (name, buffer, format, length, byteOffset) => {
    validateRequirement(
      id,
      buffer?.device === device,
      `${name} must be a buffer on the lens device`
    );
    validateRequirement(
      id,
      (buffer.usage & Buffer.STORAGE) !== 0,
      `${name} requires STORAGE usage`
    );
    let handle = handles.get(buffer);
    if (!handle) {
      handle = graph.importBuffer(
        {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      handles.set(buffer, handle);
      buffers.set(handle, buffer);
    }
    return graph.createDataView(handle, {format, length, byteOffset});
  };

  // Match the classifier's named property reads, including inherited and non-enumerable ports.
  const {
    grid: suppliedGrid,
    spatialContext,
    dimensions,
    classCount: classifierClassCount,
    labelCapacity,
    editCapacity,
    method,
    neighborCount,
    vectors,
    mask,
    positions,
    edits,
    parameters,
    state,
    output: suppliedOutput
  } = bind(importBuffer);
  validateRequirement(id, suppliedGrid != null, 'grid must supply raster metadata');
  const grid = snapshotGrid(suppliedGrid);
  const output = snapshotOutput(id, suppliedOutput);
  const classifier = new GPUEmbeddingFewShotClassifier({
    id,
    grid,
    spatialContext,
    dimensions,
    classCount: classifierClassCount,
    labelCapacity,
    editCapacity,
    method,
    neighborCount,
    vectors,
    mask,
    positions,
    edits,
    parameters,
    state,
    output
  });
  validateRequirement(
    id,
    classCount === classifierClassCount,
    'classes.length must equal classifier classCount'
  );
  const getBuffer = (
    name: string,
    view: GraphDataView,
    usage: number,
    usageName: string
  ): Buffer => {
    const buffer = buffers.get(view.buffer);
    validateRequirement(
      id,
      buffer !== undefined && (buffer.usage & usage) !== 0,
      `${name} must be imported with ${usageName} usage`
    );
    return buffer;
  };

  const writePorts = [
    ['positions', positions],
    ['edits', edits],
    ['parameters', parameters]
  ] as const;
  const [positionBuffer, editBuffer, parameterBuffer] = writePorts.map(([name, view]) =>
    getBuffer(name, view, Buffer.COPY_DST, 'COPY_DST')
  );

  // Classifier inputs are all packed. The importer gives one handle to each physical buffer.
  // The classifier separately requires distinct buffers for its own writable ports.
  const inputPorts = [...writePorts, ['vectors', vectors], ['mask', mask]] as const;
  writePorts.forEach(([name, view], index) => {
    const end = view.byteOffset + view.length * view.rowByteLength;
    for (const [otherName, other] of inputPorts.slice(index + 1)) {
      if (other?.buffer !== view.buffer) continue;
      const otherEnd = other.byteOffset + other.length * other.rowByteLength;
      validateRequirement(
        id,
        end <= other.byteOffset || otherEnd <= view.byteOffset,
        `${name} byte range must be disjoint from ${otherName} on a shared buffer`
      );
    }
  });

  const readPorts = [
    ['output.labels', output.labels, classifier.pixelCount],
    ['output.probabilities', output.probabilities, classifier.pixelCount * classCount],
    ['output.margin', output.margin, classifier.pixelCount],
    ['output.validity', output.validity, classifier.pixelCount],
    ['output.classCounts', output.classCounts, classCount],
    ['output.suggestions.ids', output.suggestions.ids, output.suggestions.ids.length],
    ['output.suggestions.status.count', output.suggestions.status.count, 1],
    ['output.suggestions.status.requiredCount', output.suggestions.status.requiredCount, 1],
    ['output.suggestions.status.overflow', output.suggestions.status.overflow, 1],
    ['output.status.invalidCount', output.status.invalidCount, 1],
    ['output.status.candidateOverflow', output.status.candidateOverflow, 1],
    ['output.status.complete', output.status.complete, 1]
  ] as const;
  const readers = readPorts.map(([name, view, length]) => {
    const buffer = getBuffer(name, view, Buffer.COPY_SRC, 'COPY_SRC');
    const byteOffset = view.byteOffset;
    return () => readPackedBuffer(buffer, byteOffset, 'uint32', length);
  });

  graph.add(classifier);
  const compiled = graph.compile();
  const positionOffset = positions.byteOffset;
  const editOffset = edits.byteOffset;
  const parameterOffset = parameters.byteOffset;
  return {
    grid,
    editCapacity,
    labelCapacity,
    pixelCount: classifier.pixelCount,
    async run(
      positionValues: Float32Array,
      editValues: Uint32Array,
      parameterValues: Uint32Array
    ): Promise<FewShotMapCorrectionResult> {
      if (editValues.length > 0) {
        positionBuffer.write(positionValues, positionOffset);
        editBuffer.write(editValues, editOffset);
      }
      parameterBuffer.write(parameterValues, parameterOffset);
      submitGPUCommandGraphWithTimings(
        device,
        compiled,
        {parameters: undefined},
        {timestamps: false}
      );

      const reads = readers.map(read => read());
      const [
        labels,
        probabilities,
        margin,
        validity,
        classCounts,
        ids,
        count,
        requiredCount,
        overflow,
        invalidCount,
        candidateOverflow,
        complete
      ] = await Promise.all(reads).catch(async (error: unknown) => {
        await Promise.allSettled(reads);
        throw error;
      });
      return {
        labels,
        // Reinterpret the words so even NaN payloads survive the readback.
        probabilities: new Float32Array(probabilities.buffer),
        margin: new Float32Array(margin.buffer),
        validity,
        classCounts,
        suggestions: Object.freeze({
          ids,
          count: count[0],
          requiredCount: requiredCount[0],
          overflow: overflow[0]
        }),
        status: Object.freeze({
          invalidCount: invalidCount[0],
          candidateOverflow: candidateOverflow[0],
          complete: complete[0]
        })
      };
    },
    destroy: () => compiled.destroy()
  };
}
