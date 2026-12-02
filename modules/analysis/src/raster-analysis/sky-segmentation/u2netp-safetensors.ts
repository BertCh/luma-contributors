// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {parseNeuralSafetensors} from '../../analysis-core/neural-kernels/safetensors';

export type SkyWeightTensor = {
  shape: readonly number[];
  read(index: number): number;
};

function parseSkyWeightJSON(id: string, path: string, text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    validateRequirement(id, false, `${path} must contain valid JSON`);
    return undefined;
  }
}

function fromFloat16(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? Number.NaN : sign * Infinity;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export function readSkyWeightFile(id: string, source: ArrayBuffer | Uint8Array) {
  validateRequirement(
    id,
    source instanceof ArrayBuffer || source instanceof Uint8Array,
    'weights must be an ArrayBuffer or Uint8Array containing safetensors'
  );
  let checkpoint: ReturnType<typeof parseNeuralSafetensors>;
  try {
    checkpoint = parseNeuralSafetensors(source);
  } catch (error) {
    const message =
      error instanceof Error ? error.message.replace(/^neural-safetensors /, '') : String(error);
    validateRequirement(id, false, `weights safetensors ${message}`);
  }
  const {metadata} = checkpoint;
  validateRequirement(
    id,
    metadata['layout'] === 'rigi-u2netp-1',
    'weights.__metadata__.layout must be rigi-u2netp-1'
  );
  const {input, output, program} = metadata;
  validateRequirement(
    id,
    typeof input === 'string' &&
      input.length > 0 &&
      typeof output === 'string' &&
      output.length > 0 &&
      typeof program === 'string',
    'weights.__metadata__ must supply input, output and a JSON program'
  );
  const operations = parseSkyWeightJSON(id, 'weights.__metadata__.program', program);
  validateRequirement(
    id,
    Array.isArray(operations) && operations.length > 0,
    'weights.__metadata__.program must supply at least one operation'
  );
  const tensors = new Map<string, SkyWeightTensor>();
  for (const [name, {dtype, shape, data}] of checkpoint.tensors) {
    const path = `weights tensor ${name}`;
    validateRequirement(id, dtype === 'F16' || dtype === 'F32', `${path} dtype must be F16 or F32`);
    validateRequirement(
      id,
      shape.length > 0 && shape.every(size => size > 0),
      `${path} shape must contain positive integer dimensions`
    );
    const read =
      dtype === 'F16'
        ? (index: number) => fromFloat16(data.getUint16(2 * index, true))
        : (index: number) => data.getFloat32(4 * index, true);
    tensors.set(name, {shape, read});
  }
  return {input, output, operations: operations as unknown[], tensors};
}
