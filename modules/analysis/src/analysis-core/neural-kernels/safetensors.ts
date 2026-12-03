// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {
  packNeuralQuantizedWeights,
  type NeuralQuantizedWeightLayout
} from './neural-quantized-weights';

const SAFETENSORS_ID = 'neural-safetensors';
const HEADER_LENGTH_BYTES = 8;
/** Format reader limit before allocating UTF-8 or JSON header objects. */
const MAXIMUM_HEADER_BYTES = 100_000_000;
const DTYPE_BYTES = {
  BOOL: 1,
  U8: 1,
  I8: 1,
  U16: 2,
  I16: 2,
  F16: 2,
  BF16: 2,
  U32: 4,
  I32: 4,
  F32: 4,
  U64: 8,
  I64: 8,
  F64: 8
} as const;

export type NeuralSafetensorsDtype = keyof typeof DTYPE_BYTES;

export type NeuralSafetensorsTensor = {
  readonly dtype: NeuralSafetensorsDtype;
  readonly shape: readonly number[];
  /** A zero-copy, potentially unaligned little-endian view into the caller's source bytes. */
  readonly data: DataView;
};

export type NeuralSafetensors = {
  readonly tensors: ReadonlyMap<string, NeuralSafetensorsTensor>;
  readonly metadata: Readonly<Record<string, string>>;
};

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** The JSON grammar is already validated. Scan original object keys, including escaped spellings. */
function validateUniqueJSONKeys(text: string, name: string): void {
  const objects: Set<string>[] = [];
  for (let index = 0; index < text.length; index++) {
    const character = text[index];
    if (character === '{') objects.push(new Set());
    else if (character === '}') objects.pop();
    else if (character === '"') {
      const start = index++;
      while (text[index] !== '"') {
        if (text.charCodeAt(index) === 92) index++; // Skip an escaped character.
        index++;
      }
      let after = index + 1;
      while (' \n\r\t'.includes(text[after] ?? '!')) after++;
      if (text[after] === ':') {
        const key = JSON.parse(text.slice(start, index + 1)) as string;
        const keys = objects.at(-1)!;
        validateRequirement(
          SAFETENSORS_ID,
          !keys.has(key),
          `${name} must contain unique object keys; duplicate ${JSON.stringify(key)}`
        );
        keys.add(key);
      }
    }
  }
}

function parseJSON(text: string, name: string): unknown {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    validateRequirement(SAFETENSORS_ID, false, `${name} must be valid JSON`);
  }
  validateUniqueJSONKeys(text, name);
  return value;
}

function parseShape(value: unknown, name: string) {
  const id = SAFETENSORS_ID;
  validateRequirement(
    id,
    Array.isArray(value),
    `${name}.shape must be an array of unsigned safe integers`
  );
  const shape: number[] = [];
  for (const [axis, dimension] of value.entries()) {
    validateCapacity(id, `${name}.shape[${axis}]`, dimension, 0, Number.MAX_SAFE_INTEGER);
    shape.push(dimension);
  }
  const length = shape.includes(0)
    ? 0
    : shape.reduce((product, dimension) => product * dimension, 1);
  validateCapacity(id, `${name}.shape element count`, length, 0, Number.MAX_SAFE_INTEGER);
  return {shape: Object.freeze(shape), length};
}

/** Reads an in-memory safetensors file, borrowing tensor bytes and checking the complete byte layout. */
export function parseNeuralSafetensors(source: ArrayBuffer | Uint8Array): NeuralSafetensors {
  const id = SAFETENSORS_ID;
  const bytes = source instanceof Uint8Array ? source : new Uint8Array(source);
  validateCapacity(
    id,
    'source byteLength',
    bytes.byteLength,
    HEADER_LENGTH_BYTES + 2,
    Number.MAX_SAFE_INTEGER
  );
  const sourceView = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(sourceView.getBigUint64(0, true));
  validateCapacity(
    id,
    'header byteLength',
    headerLength,
    2,
    Math.min(MAXIMUM_HEADER_BYTES, bytes.byteLength - HEADER_LENGTH_BYTES)
  );
  const dataStart = HEADER_LENGTH_BYTES + headerLength;
  const payloadLength = bytes.byteLength - dataStart;
  validateRequirement(
    id,
    bytes[HEADER_LENGTH_BYTES] === 0x7b,
    'header must start with a JSON object'
  );
  let headerText: string;
  try {
    headerText = new TextDecoder('utf-8', {fatal: true}).decode(
      bytes.subarray(HEADER_LENGTH_BYTES, dataStart)
    );
  } catch {
    validateRequirement(id, false, 'header must be valid UTF-8');
  }
  const header = parseJSON(headerText, 'header');
  validateRequirement(id, isObject(header), 'header must be a JSON object');

  const entries = new Map<string, NeuralSafetensorsTensor>();
  const spans: {name: string; begin: number; end: number}[] = [];
  const metadataEntries: [string, string][] = [];
  for (const [name, descriptor] of Object.entries(header)) {
    if (name === '__metadata__') {
      validateRequirement(
        id,
        isObject(descriptor),
        '__metadata__ must be a string-to-string object'
      );
      for (const [key, value] of Object.entries(descriptor)) {
        validateRequirement(id, typeof value === 'string', `__metadata__[${key}] must be a string`);
        metadataEntries.push([key, value]);
      }
      continue;
    }

    const label = `tensor ${JSON.stringify(name)}`;
    validateRequirement(
      id,
      isObject(descriptor),
      `${label} must supply dtype, shape and data_offsets`
    );
    const {dtype, shape: dimensions, data_offsets: offsets} = descriptor;
    validateRequirement(
      id,
      typeof dtype === 'string' && Object.hasOwn(DTYPE_BYTES, dtype),
      `${label}.dtype must be one of ${Object.keys(DTYPE_BYTES).join(', ')}`
    );
    const acceptedDtype = dtype as NeuralSafetensorsDtype;
    const {shape, length} = parseShape(dimensions, label);
    validateRequirement(
      id,
      Array.isArray(offsets) && offsets.length === 2,
      `${label}.data_offsets must contain [begin, end]`
    );
    const [begin, end] = offsets;
    validateCapacity(id, `${label}.data_offsets[0]`, begin, 0, payloadLength);
    validateCapacity(id, `${label}.data_offsets[1]`, end, begin, payloadLength);
    const expected = length * DTYPE_BYTES[acceptedDtype];
    validateCapacity(id, `${label} byteLength`, expected, 0, payloadLength);
    validateRequirement(
      id,
      end - begin === expected,
      `${label}.data_offsets must span ${expected} bytes`
    );
    spans.push({name, begin, end});
    entries.set(
      name,
      Object.freeze({
        dtype: acceptedDtype,
        shape,
        data: new DataView(bytes.buffer, bytes.byteOffset + dataStart + begin, end - begin)
      })
    );
  }
  spans.sort((first, second) => first.begin - second.begin || first.end - second.end);
  let cursor = 0;
  for (const {name, begin, end} of spans) {
    validateRequirement(
      id,
      begin === cursor,
      `tensor ${JSON.stringify(name)}.data_offsets must begin at byte ${cursor} without overlap or gaps`
    );
    cursor = end;
  }
  validateRequirement(
    id,
    cursor === payloadLength,
    `payload must be fully covered by data_offsets (${payloadLength} bytes)`
  );
  return {tensors: entries, metadata: Object.freeze(Object.fromEntries(metadataEntries))};
}

/** Copies an F16, BF16 or F32 tensor into a float32 array, decoding unaligned file bytes safely. */
export function getNeuralSafetensorsFloat32(tensor: NeuralSafetensorsTensor): Float32Array {
  const {dtype, data} = tensor;
  validateRequirement(
    SAFETENSORS_ID,
    dtype === 'F32' || dtype === 'F16' || dtype === 'BF16',
    'tensor.dtype must be F32, F16 or BF16 for a float32 upload'
  );
  if (dtype === 'F32') {
    return Float32Array.from({length: data.byteLength / 4}, (_, index) =>
      data.getFloat32(index * 4, true)
    );
  }
  if (dtype === 'BF16') {
    const words = Uint32Array.from(
      {length: data.byteLength / 2},
      (_, index) => data.getUint16(index * 2, true) << 16
    );
    return new Float32Array(words.buffer);
  }
  return Float32Array.from({length: data.byteLength / 2}, (_, index) => {
    const half = data.getUint16(index * 2, true);
    const sign = half & 0x8000 ? -1 : 1;
    const exponent = (half >>> 10) & 0x1f;
    const mantissa = half & 0x3ff;
    if (exponent === 0) return sign * mantissa * 2 ** -24;
    if (exponent === 31) return mantissa === 0 ? sign * Infinity : NaN;
    return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
  });
}

/** Loads one Rigi __metadata__.quant row and returns a packed buffer ready for a GPU uint32 view. */
export function getNeuralSafetensorsQuantizedWeight(file: NeuralSafetensors, name: string) {
  const id = SAFETENSORS_ID;
  const descriptor = file.metadata['quant'];
  validateRequirement(
    id,
    typeof descriptor === 'string',
    '__metadata__.quant must contain a JSON object'
  );
  const table = parseJSON(descriptor, '__metadata__.quant');
  validateRequirement(id, isObject(table), '__metadata__.quant must be a JSON object');
  const info = Object.hasOwn(table, name) ? table[name] : undefined;
  const label = `__metadata__.quant[${JSON.stringify(name)}]`;
  validateRequirement(id, isObject(info), `${label} must supply bits, group and shape`);
  const {bits, group, shape: dimensions} = info;
  validateRequirement(id, bits === 4 || bits === 8, `${label}.bits must be 4 or 8`);
  validateRequirement(id, typeof group === 'number', `${label}.group must be a positive integer`);
  validateCapacity(id, `${label}.group`, group, 1, Number.MAX_SAFE_INTEGER);
  const {shape, length} = parseShape(dimensions, label);
  validateRequirement(
    id,
    shape.length >= 1 && length > 0,
    `${label}.shape must have at least one dimension and a positive element count`
  );
  const rows = shape[0];
  const columns = length / rows;
  const weights = file.tensors.get(`${name}.qweight`);
  const scales = file.tensors.get(`${name}.qscale`);
  validateRequirement(
    id,
    weights?.dtype === 'U8' && weights.shape.length === 1,
    `${name}.qweight must be a one-dimensional U8 tensor`
  );
  validateRequirement(
    id,
    scales?.dtype === 'F16' &&
      scales.shape.length === 2 &&
      scales.shape[0] === rows &&
      scales.shape[1] === Math.ceil(columns / group),
    `${name}.qscale must be an F16 tensor of shape [${rows}, ${Math.ceil(columns / group)}]`
  );
  const packedValues = new Uint8Array(
    weights.data.buffer,
    weights.data.byteOffset,
    weights.data.byteLength
  );
  validateViewLength(id, `${name}.qweight`, packedValues, Math.ceil(length / (8 / bits)));
  const layout: NeuralQuantizedWeightLayout = {bits, groupSize: group};
  return {
    shape,
    ...layout,
    format: bits === 8 ? ('int8' as const) : ('int4' as const),
    words: packNeuralQuantizedWeights(packedValues, scales.data, layout, rows, columns)
  };
}
