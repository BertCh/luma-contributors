// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUAdamStepParameterValues,
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURasterNeuralTileCodecLayout,
  getGPURasterNeuralTileCodecTimeParameterValues,
  getGPURepresentationErrorReportParameterValues,
  GPURasterNeuralTileCodec,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldModel,
  type GPURasterNeuralTileCodecLayout
} from '@luma-contributors/analysis/raster-analysis';
import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createGraphBufferImporter, submitGraph} from '../../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../../engine/resources';
import {
  createNeuralGlobeSource,
  NEURAL_GLOBE_CELL_COUNT,
  NEURAL_GLOBE_FRAME_COUNT,
  NEURAL_GLOBE_GRID,
  NEURAL_GLOBE_HALO_SIZE,
  NEURAL_GLOBE_TILE_SIZE
} from './neural-globe-field';

const STREAM_ID = 'neural-globe';
const PLAYBACK_ID = 'neural-globe-playback';
// Full batches cover a clipped tile and its halo. A fixed fit budget keeps playback preparation bounded.
const BATCH_SIZE = (NEURAL_GLOBE_TILE_SIZE + NEURAL_GLOBE_HALO_SIZE) * NEURAL_GLOBE_GRID.height;
const MAXIMUM_ITERATIONS = 16;
const MODEL: GPURasterNeuralFieldModel = {
  bandCount: 1,
  hiddenWidths: [],
  encoding: {kind: 'fourier', frequencyCount: 3}
};
const MODEL_SEED = [41, 9] as const;

// Tile-normalized x and y span two units per core. The half-cycles per unit give a
// longitudinal, latitudinal and diagonal wave. Each model fits both phases of each wave.
const FREQUENCIES = Float32Array.of(0.5, 0, 0, 0.5, 0.5, 0.5);

export type NeuralGlobeRasterSnapshot = {
  frameIndex: number;
  source: Float32Array;
  decoded: Float32Array;
  validity: Uint32Array;
  absoluteError: Float32Array;
  /** Payload plus one copy of the shared controls and basis. */
  encodedByteLength: number;
  /** Uncompressed bytes for the same slice or pair of slices. */
  sourceByteLength: number;
  /** Wall time from decode submission through readback, including preceding GPU queue delay. */
  decodeMilliseconds: number;
  rootMeanSquareError: number;
  maximumAbsoluteError: number;
};

export type NeuralGlobeFrame = NeuralGlobeRasterSnapshot & {
  /** The model and validity words, copied to the receiver as opaque bytes. */
  encoded: {models: Uint32Array; validity: Uint32Array};
  iterationCount: number;
  iterationLimitReached: boolean;
};

export type NeuralGlobeStreamOptions = {
  /** First frame to encode from the fixed source sequence. The first requested frame starts cold. */
  startFrameIndex?: number;
  /** Defaults to the rest of the five-frame sequence. */
  frameCount?: number;
  signal?: AbortSignal;
};

export type NeuralGlobeFrameStream = AsyncGenerator<NeuralGlobeFrame, void, void> & {
  /** Live encoder and decoder identities for execution statistics. The stream owns their lifetime. */
  getCompiledGraphs: () => readonly CompiledGPUCommandGraph<undefined>[];
};

export function createNeuralGlobeFrames(
  device: Device,
  options: NeuralGlobeStreamOptions = {}
): NeuralGlobeFrameStream {
  const {
    startFrameIndex = 0,
    frameCount = NEURAL_GLOBE_FRAME_COUNT - startFrameIndex,
    signal
  } = options;
  validateCapacity(STREAM_ID, 'startFrameIndex', startFrameIndex, 0, NEURAL_GLOBE_FRAME_COUNT - 1);
  validateCapacity(
    STREAM_ID,
    'frameCount',
    frameCount,
    1,
    NEURAL_GLOBE_FRAME_COUNT - startFrameIndex
  );
  const compiledGraphs = new Set<CompiledGPUCommandGraph<undefined>>();
  const frames = streamFrames(device, startFrameIndex, frameCount, compiledGraphs, signal, () => {
    // Async generator requests are serialized. A suspended yield closes immediately, while an
    // outstanding next() still owns its encode/decode and readbacks until its abort checkpoint.
    // Observe any rejection from this internally scheduled return; next() reports in-flight failures.
    void frames.return(undefined).catch(() => {});
  });
  return Object.assign(frames, {getCompiledGraphs: () => [...compiledGraphs]});
}

async function readWords(buffer: Buffer): Promise<Uint32Array> {
  const bytes = await buffer.readAsync();
  return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

async function readFloats(buffer: Buffer): Promise<Float32Array> {
  const bytes = await buffer.readAsync();
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

async function finishReadbacks<Reads extends readonly unknown[]>(reads: Reads) {
  try {
    return await Promise.all(reads);
  } catch (error) {
    // A failed read must not release resources while the other copies/readbacks are outstanding.
    await Promise.allSettled(reads);
    throw error;
  }
}

type PlaybackSlice = Pick<NeuralGlobeFrame, 'frameIndex' | 'encoded'>;

/** A scene-owned receiver. Calls are sequential and use two completed slices from the same stream. */
export function createNeuralGlobePlaybackDecoder(device: Device) {
  const layout = getGPURasterNeuralTileCodecLayout(
    NEURAL_GLOBE_GRID,
    MODEL,
    NEURAL_GLOBE_TILE_SIZE,
    NEURAL_GLOBE_HALO_SIZE
  );
  let receiver: Awaited<ReturnType<typeof compilePlaybackReceiver>> | undefined;
  let decoding = false;
  let closed = false;
  const destroy = () => {
    closed = true;
    if (!decoding) {
      receiver?.resources.destroy();
      receiver = undefined;
    }
  };
  return {
    getCompiledGraphs: () => (!closed && receiver ? [receiver.graph] : []),
    async decode(
      lower: PlaybackSlice,
      upper: PlaybackSlice,
      position: number
    ): Promise<NeuralGlobeRasterSnapshot | undefined> {
      if (closed) return undefined;
      validateRequirement(PLAYBACK_ID, !decoding, 'decode allows at most one request in flight');
      const time = getGPURasterNeuralTileCodecTimeParameterValues(
        lower.frameIndex,
        upper.frameIndex,
        position
      );
      const effectivePosition = time[2];
      const packets = [
        ['lower', {...lower.encoded}],
        ['upper', {...upper.encoded}]
      ] as const;
      for (const [name, packet] of packets) {
        validateViewLength(
          PLAYBACK_ID,
          `${name}.encoded.models`,
          packet.models,
          layout.modelWordCount
        );
        validateViewLength(
          PLAYBACK_ID,
          `${name}.encoded.validity`,
          packet.validity,
          layout.validityWordCount
        );
      }
      decoding = true;
      try {
        receiver ??= await compilePlaybackReceiver(device, layout, time);
        if (closed) return undefined;
        const {
          graph,
          timeParameters,
          slices,
          values,
          validity: validityBuffer,
          complete
        } = receiver;
        for (const [name, packet] of packets) {
          const buffers = slices[name];
          buffers.models.write(packet.models);
          buffers.validity.write(packet.validity);
        }
        timeParameters.write(time);
        const decodeStart = performance.now();
        submitGraph(device, graph);
        const [decoded, validity, status] = await finishReadbacks([
          readFloats(values),
          readWords(validityBuffer),
          readWords(complete)
        ] as const);
        const decodeMilliseconds = performance.now() - decodeStart;
        if (closed) return undefined;
        if (status[0] !== 1) throw new Error(`${PLAYBACK_ID} decode incomplete`);

        const source = createNeuralGlobeSource(effectivePosition);
        let validCount = 0;
        let squaredError = 0;
        let maximumAbsoluteError = 0;
        const absoluteError = decoded.map((value, cell) => {
          if (!validity[cell]) return NaN;
          const error = Math.abs(value - source[cell]);
          validCount++;
          squaredError += error * error;
          maximumAbsoluteError = Math.max(maximumAbsoluteError, error);
          return error;
        });
        return {
          frameIndex: effectivePosition,
          source,
          decoded,
          validity,
          absoluteError,
          encodedByteLength:
            layout.encodedByteLength + 4 * (layout.modelWordCount + layout.validityWordCount),
          sourceByteLength: 2 * layout.sourceByteLength,
          decodeMilliseconds,
          rootMeanSquareError: validCount ? Math.sqrt(squaredError / validCount) : NaN,
          maximumAbsoluteError: validCount ? maximumAbsoluteError : NaN
        };
      } finally {
        decoding = false;
        if (closed) destroy();
      }
    },
    destroy
  };
}

async function compilePlaybackReceiver(
  device: Device,
  layout: GPURasterNeuralTileCodecLayout,
  time: Float32Array
) {
  const resources = new SpatialAnalysisResources(device, PLAYBACK_ID);
  try {
    const initialized = initializeGPURasterNeuralField(MODEL, {seed: MODEL_SEED});
    const commandGraph = new GPUCommandGraph<undefined>(device, {id: `${PLAYBACK_ID}-decode`});
    const view = createGraphBufferImporter(commandGraph);
    const createSlice = (name: string) => ({
      models: resources.createBuffer(`${name}-models`, 4 * layout.modelWordCount),
      validity: resources.createBuffer(`${name}-validity`, 4 * layout.validityWordCount)
    });
    const slices = {lower: createSlice('lower'), upper: createSlice('upper')};
    const bindSlice = (buffers: typeof slices.lower) => ({
      models: view(buffers.models, 'uint32'),
      validity: view(buffers.validity, 'uint32')
    });
    const timeParameters = resources.createBuffer('time', time);
    const values = resources.createBuffer('values', layout.sourceByteLength);
    const validity = resources.createBuffer('validity', 4 * NEURAL_GLOBE_CELL_COUNT);
    const complete = resources.createBuffer('complete', 4);
    commandGraph.add(
      new GPURasterNeuralTileCodec({
        id: PLAYBACK_ID,
        mode: 'decode',
        grid: NEURAL_GLOBE_GRID,
        model: MODEL,
        tileSize: NEURAL_GLOBE_TILE_SIZE,
        haloSize: NEURAL_GLOBE_HALO_SIZE,
        denseControls: view(
          resources.createBuffer('dense-controls', initialized.denseControls),
          'float32'
        ),
        frequencies: view(resources.createBuffer('frequencies', FREQUENCIES), 'float32'),
        encoded: bindSlice(slices.lower),
        temporal: {
          upper: bindSlice(slices.upper),
          parameters: view(timeParameters, 'float32'),
          // The synthetic clock advances one relative second per source frame.
          temporalContext: {
            encoding: 'float32-relative',
            epoch: 0n,
            unit: 'second',
            axis: {kind: 'irregular'}
          }
        },
        output: {
          values: view(values, 'float32'),
          validity: view(validity, 'uint32'),
          status: {
            complete: view(complete, 'uint32'),
            approximation: view(resources.createBuffer('approximation', 4), 'uint32')
          }
        }
      })
    );
    const graph = resources.track(await commandGraph.compileAsync());
    return {graph, resources, timeParameters, slices, values, validity, complete};
  } catch (error) {
    resources.destroy();
    throw error;
  }
}

async function* streamFrames(
  device: Device,
  startFrameIndex: number,
  frameCount: number,
  compiledGraphs: Set<CompiledGPUCommandGraph<undefined>>,
  signal: AbortSignal | undefined,
  closeOnAbort: () => void
): AsyncGenerator<NeuralGlobeFrame, void, void> {
  signal?.throwIfAborted();
  const resources = new SpatialAnalysisResources(device, STREAM_ID);
  signal?.addEventListener('abort', closeOnAbort, {once: true});
  try {
    const layout = getGPURasterNeuralTileCodecLayout(
      NEURAL_GLOBE_GRID,
      MODEL,
      NEURAL_GLOBE_TILE_SIZE,
      NEURAL_GLOBE_HALO_SIZE
    );
    const initialized = initializeGPURasterNeuralField(MODEL, {seed: MODEL_SEED});
    const sourceBuffer = resources.createBuffer('source', layout.sourceByteLength);
    const sourceValidity = resources.createBuffer(
      'source-validity',
      new Uint32Array(NEURAL_GLOBE_CELL_COUNT).fill(1)
    );
    const denseControls = resources.createBuffer('dense-controls', initialized.denseControls);
    const frequencies = resources.createBuffer('frequencies', FREQUENCIES);
    const initialWeights = resources.createBuffer('initial-weights', initialized.initialWeights);
    const minibatchParameters = resources.createBuffer(
      'minibatch',
      initialized.minibatchParameters
    );
    const adamParameters = resources.createBuffer(
      'adam',
      getGPUAdamStepParameterValues({learningRate: 0.055})
    );
    const errorParameters = resources.createBuffer(
      'error-parameters',
      getGPURepresentationErrorReportParameterValues({dataRange: 2, tolerance: 0.05})
    );
    const createSlice = (name: string) => ({
      models: resources.createBuffer(`${name}-models`, 4 * layout.modelWordCount),
      validity: resources.createBuffer(`${name}-validity`, 4 * layout.validityWordCount)
    });
    const createRaster = (name: string) => ({
      values: resources.createBuffer(`${name}-values`, layout.sourceByteLength),
      validity: resources.createBuffer(`${name}-validity`, layout.sourceByteLength)
    });
    const encoded = createSlice('encoded');
    // The receiver also holds the preceding quantized models while the next frame trains.
    const received = createSlice('received');
    const reconstruction = createRaster('reconstruction');
    const decoded = createRaster('decoded');
    const encodeComplete = resources.createBuffer('encode-complete', 4);
    const decodeComplete = resources.createBuffer('decode-complete', 4);
    const iterationCount = resources.createBuffer('iteration-count', 4);
    const iterationLimitReached = resources.createBuffer('iteration-limit-reached', 4);
    const globalMetrics = resources.createBuffer('global-metrics', 16);

    const createGraph = (name: string) =>
      new GPUCommandGraph<undefined>(device, {id: `${STREAM_ID}-${name}`});
    const compileGraph = async (graph: GPUCommandGraph<undefined>) => {
      const compiled = resources.track(await graph.compileAsync());
      compiledGraphs.add(compiled);
      return compiled;
    };
    const codecBindings = (commandGraph: GPUCommandGraph<undefined>) => {
      const view = createGraphBufferImporter(commandGraph);
      return {
        view,
        common: {
          grid: NEURAL_GLOBE_GRID,
          model: MODEL,
          tileSize: NEURAL_GLOBE_TILE_SIZE,
          haloSize: NEURAL_GLOBE_HALO_SIZE,
          denseControls: view(denseControls, 'float32'),
          frequencies: view(frequencies, 'float32')
        },
        slice: (buffers: typeof received) => ({
          models: view(buffers.models, 'uint32'),
          validity: view(buffers.validity, 'uint32')
        }),
        raster: (buffers: typeof decoded) => ({
          values: view(buffers.values, 'float32'),
          validity: view(buffers.validity, 'uint32')
        })
      };
    };

    // The two encoders share output bindings but never run together. Only their predecessor differs.
    const declareEncoder = (name: string, warm: boolean) => {
      const encoder = createGraph(name);
      const {view, common, slice, raster} = codecBindings(encoder);
      const word = (label: string) => view(resources.createBuffer(`${name}-${label}`, 4), 'uint32');
      const table = (label: string, rowCount: number, metrics?: Buffer) => ({
        metrics: view(
          metrics ?? resources.createBuffer(`${name}-${label}-metrics`, 16 * rowCount),
          'float32x4'
        ),
        counts: view(resources.createBuffer(`${name}-${label}-counts`, 16 * rowCount), 'uint32x4'),
        diagnostics: view(
          resources.createBuffer(`${name}-${label}-diagnostics`, 16 * rowCount),
          'uint32x4'
        )
      });
      encoder.add(
        new GPURasterNeuralTileCodec({
          ...common,
          mode: 'encode',
          band: {
            id: 'synthetic-field',
            format: 'float32',
            storage: {kind: 'buffer', values: view(sourceBuffer, 'float32')},
            validity: view(sourceValidity, 'uint32')
          },
          initialWeights: view(initialWeights, 'float32'),
          minibatchParameters: view(minibatchParameters, 'uint32'),
          adamParameters: view(adamParameters, 'float32'),
          errorParameters: view(errorParameters, 'float32'),
          batchSize: BATCH_SIZE,
          maximumIterations: MAXIMUM_ITERATIONS,
          warmStart: warm ? {kind: 'previous', models: view(received.models, 'uint32')} : undefined,
          output: {
            encoded: slice(encoded),
            reconstruction: raster(reconstruction),
            error: {
              tiles: table('tiles', layout.tileCount),
              global: table('global', 1, globalMetrics),
              status: {
                complete: word('report-complete'),
                validity: word('report-validity'),
                invalidCount: word('report-invalid-count')
              }
            },
            status: {
              complete: view(encodeComplete, 'uint32'),
              approximation: word('approximation'),
              iterationCount: view(iterationCount, 'uint32'),
              iterationLimitReached: view(iterationLimitReached, 'uint32'),
              converged: word('converged'),
              invalidCount: word('invalid-count')
            }
          }
        })
      );
      return encoder;
    };
    const decoder = createGraph('decode');
    const {view, common, slice, raster} = codecBindings(decoder);
    decoder.add(
      new GPURasterNeuralTileCodec({
        ...common,
        mode: 'decode',
        encoded: slice(received),
        output: {
          ...raster(decoded),
          status: {
            complete: view(decodeComplete, 'uint32'),
            approximation: view(resources.createBuffer('decode-approximation', 4), 'uint32')
          }
        }
      })
    );
    const compiledDecoder = await compileGraph(decoder);
    signal?.throwIfAborted();
    let encoder = await compileGraph(declareEncoder('cold', false));

    for (let offset = 0; offset < frameCount; offset++) {
      signal?.throwIfAborted();
      const frameIndex = startFrameIndex + offset;
      if (offset === 1) {
        compiledGraphs.delete(encoder);
        resources.release(encoder);
        encoder = await compileGraph(declareEncoder('warm', true));
        signal?.throwIfAborted();
      }
      const source = createNeuralGlobeSource(frameIndex);
      sourceBuffer.write(source);
      submitGraph(device, encoder);
      const [models, packedValidity, metrics, encodeStatus, iterations, limited] =
        await finishReadbacks([
          readWords(encoded.models),
          readWords(encoded.validity),
          readFloats(globalMetrics),
          readWords(encodeComplete),
          readWords(iterationCount),
          readWords(iterationLimitReached)
        ] as const);
      signal?.throwIfAborted();
      if (encodeStatus[0] !== 1) {
        throw new Error(`${STREAM_ID} frame ${frameIndex + 1} encode incomplete`);
      }

      // The receiver sees the codec wire representation. Copy words without decoding or repacking them.
      received.models.write(models);
      received.validity.write(packedValidity);
      const decodeStart = performance.now();
      submitGraph(device, compiledDecoder);
      const [values, validity, decodeStatus] = await finishReadbacks([
        readFloats(decoded.values),
        readWords(decoded.validity),
        readWords(decodeComplete)
      ] as const);
      const decodeMilliseconds = performance.now() - decodeStart;
      signal?.throwIfAborted();
      if (decodeStatus[0] !== 1) {
        throw new Error(`${STREAM_ID} frame ${frameIndex + 1} decode incomplete`);
      }

      yield {
        frameIndex,
        source,
        decoded: values,
        validity,
        absoluteError: values.map((value, cell) => Math.abs(value - source[cell])),
        encoded: {models, validity: packedValidity},
        encodedByteLength: layout.encodedByteLength,
        sourceByteLength: layout.sourceByteLength,
        decodeMilliseconds,
        rootMeanSquareError: metrics[1],
        maximumAbsoluteError: metrics[0],
        iterationCount: iterations[0],
        iterationLimitReached: limited[0] !== 0
      };
    }
  } finally {
    signal?.removeEventListener('abort', closeOnAbort);
    compiledGraphs.clear();
    resources.destroy();
  }
}
