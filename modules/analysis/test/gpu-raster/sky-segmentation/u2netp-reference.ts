// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

/** Float64 direct forward reference for Rigi's exported U²-Net-P program. */
export type ReferenceTensor = {shape: readonly number[]; read(index: number): number};
export type ReferenceModel = {
  input: string;
  output: string;
  operations: readonly unknown[];
  tensors: ReadonlyMap<string, ReferenceTensor>;
};
export type ReferenceGrid = {width: number; height: number};
type Activation = ReferenceGrid & {channels: number; values: Float64Array};

export function networkOnCPU(
  model: ReferenceModel,
  grid: ReferenceGrid,
  normalized: readonly Float64Array[]
) {
  const length = grid.width * grid.height;
  const input = new Float64Array(normalized.length * length);
  normalized.forEach((plane, channel) => input.set(plane, channel * length));
  const activations = new Map<string, Activation>([
    [model.input, {...grid, channels: normalized.length, values: input}]
  ]);
  function get(name: string) {
    const tensor = activations.get(name);
    if (!tensor) throw new Error(`Unknown reference activation ${name}`);
    return tensor;
  }
  for (const entry of model.operations) {
    const [type, destination, source, argument, dilation, padding] = entry as [
      'cat' | 'conv' | 'pool' | 'up' | 'relu' | 'add' | 'sigmoid',
      string,
      string,
      string,
      number,
      number
    ];
    if (type === 'cat') {
      const inputs = (source as unknown as string[]).map(get);
      const values = Float64Array.from(
        inputs.flatMap(inputTensor => Array.from(inputTensor.values))
      );
      activations.set(destination, {
        ...inputs[0],
        channels: inputs.reduce((total, tensor) => total + tensor.channels, 0),
        values
      });
      continue;
    }
    const first = get(source);
    const {width, height, values} = first;
    const area = width * height;
    let output: Activation;
    switch (type) {
      case 'conv': {
        const kernel = model.tensors.get(`${argument}.w`)!;
        const bias = model.tensors.get(`${argument}.b`)!;
        const [channels, inputChannels, kernelHeight, kernelWidth] = kernel.shape;
        const kernelLength = inputChannels * kernelHeight * kernelWidth;
        const taps = Float64Array.from({length: channels * kernelLength}, (_, index) =>
          kernel.read(index)
        );
        const result = new Float64Array(channels * area);
        for (let channel = 0; channel < channels; channel++) {
          for (let row = 0; row < height; row++) {
            for (let column = 0; column < width; column++) {
              let sum = 0;
              for (let inputChannel = 0; inputChannel < inputChannels; inputChannel++) {
                for (let tapRow = 0; tapRow < kernelHeight; tapRow++) {
                  const sourceRow = row + tapRow * dilation - padding;
                  if (sourceRow < 0 || sourceRow >= height) continue;
                  for (let tapColumn = 0; tapColumn < kernelWidth; tapColumn++) {
                    const sourceColumn = column + tapColumn * dilation - padding;
                    if (sourceColumn < 0 || sourceColumn >= width) continue;
                    const tap =
                      channel * kernelLength +
                      (inputChannel * kernelHeight + tapRow) * kernelWidth +
                      tapColumn;
                    sum +=
                      taps[tap] * values[inputChannel * area + sourceRow * width + sourceColumn];
                  }
                }
              }
              result[channel * area + row * width + column] = sum + bias.read(channel);
            }
          }
        }
        output = {...first, channels, values: result};
        break;
      }
      case 'pool': {
        const pooledWidth = Math.floor(width / 2);
        const pooledHeight = Math.floor(height / 2);
        const pooledArea = pooledWidth * pooledHeight;
        output = {
          ...first,
          width: pooledWidth,
          height: pooledHeight,
          values: Float64Array.from({length: first.channels * pooledArea}, (_, index) => {
            const firstCell =
              Math.floor(index / pooledArea) * area +
              2 * Math.floor((index % pooledArea) / pooledWidth) * width +
              2 * (index % pooledWidth);
            return Math.max(
              values[firstCell],
              values[firstCell + 1],
              values[firstCell + width],
              values[firstCell + width + 1]
            );
          })
        };
        break;
      }
      case 'up': {
        const target = get(argument);
        const outputArea = target.width * target.height;
        const planes = Array.from({length: first.channels}, (_, channel) =>
          values.subarray(channel * area, (channel + 1) * area)
        );
        const result = new Float64Array(outputArea * first.channels);
        planes.forEach((plane, channel) =>
          result.set(resampleOnCPU(plane, first, target, true), outputArea * channel)
        );
        output = {
          width: target.width,
          height: target.height,
          channels: first.channels,
          values: result
        };
        break;
      }
      case 'relu':
        output = {...first, values: values.map(value => Math.max(0, value))};
        break;
      case 'add': {
        const other = get(argument).values;
        output = {...first, values: values.map((value, index) => value + other[index])};
        break;
      }
      case 'sigmoid':
        output = {...first, values: values.map(value => 1 / (1 + Math.exp(-value)))};
        break;
    }
    activations.set(destination, output);
  }
  return get(model.output).values;
}

/** Rigi-style fractional area shrink and half-pixel bilinear enlargement, using float64. */
export function resampleOnCPU(
  plane: Float64Array,
  source: ReferenceGrid,
  target: ReferenceGrid,
  bilinearOnly = false
) {
  function weights(sourceSize: number, targetSize: number, index: number): [number, number][] {
    const scale = sourceSize / targetSize;
    if (!bilinearOnly && scale > 1) {
      const start = index * scale;
      const end = (index + 1) * scale;
      const taps: [number, number][] = [];
      for (
        let sample = Math.floor(start);
        sample < Math.min(sourceSize, Math.ceil(end));
        sample++
      ) {
        taps.push([sample, (Math.min(end, sample + 1) - Math.max(start, sample)) / scale]);
      }
      return taps;
    }
    const location = Math.max(0, Math.min(sourceSize - 1, (index + 0.5) * scale - 0.5));
    const lower = Math.floor(location);
    const fraction = location - lower;
    return [
      [lower, 1 - fraction],
      [Math.min(sourceSize - 1, lower + 1), fraction]
    ];
  }
  const columns = Array.from({length: target.width}, (_, index) =>
    weights(source.width, target.width, index)
  );
  const rows = Array.from({length: target.height}, (_, index) =>
    weights(source.height, target.height, index)
  );
  return Float64Array.from({length: target.width * target.height}, (_, index) => {
    let value = 0;
    for (const [row, rowWeight] of rows[Math.floor(index / target.width)]) {
      for (const [column, columnWeight] of columns[index % target.width]) {
        value += plane[row * source.width + column] * rowWeight * columnWeight;
      }
    }
    return value;
  });
}

/** Read the hashed original F16 fixture independently of the production safetensors reader. */
export function readCheckpointReference(bytes: ArrayBuffer): ReferenceModel {
  const data = new DataView(bytes);
  const payload = 8 + Number(data.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.slice(8, payload))) as {
    __metadata__: {input: string; output: string; program: string};
  } & Record<string, {dtype: string; shape: number[]; data_offsets: [number, number]}>;
  const tensors = new Map<string, ReferenceTensor>();
  for (const [name, tensor] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    if (!('dtype' in tensor) || tensor.dtype !== 'F16')
      throw new Error(`Expected F16 in checkpoint tensor ${name}`);
    const start = payload + tensor.data_offsets[0];
    tensors.set(name, {
      shape: tensor.shape,
      read(index) {
        const word = data.getUint16(start + index * 2, true);
        const power = (word & 0x7c00) >>> 10;
        const fraction = word & 1023;
        const magnitude =
          (power === 0 ? fraction : 1024 + fraction) * 2 ** (Math.max(1, power) - 25);
        return word >= 32768 ? -magnitude : magnitude;
      }
    });
  }
  const {input, output, program} = header.__metadata__;
  return {input, output, operations: JSON.parse(program) as unknown[], tensors};
}
