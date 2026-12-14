// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Uniformly partitioned overlap-save convolution. Output c sums the convolution of each input e
 * with response [e][c]. A frequency-domain delay line per input feeds one inverse transform per
 * output. CPU and GPU results are checked against direct convolution to within 1e-5 of peak output.
 */
export interface MimoConvolverSpec {
  /** Number of input channels. */
  inputCount: number;
  /** Number of output channels. */
  outputCount: number;
  /** Impulse responses in samples, indexed by [input][output]. Missing and empty responses are silent. */
  responses: readonly (readonly (Float32Array | undefined)[])[];
}

/** Streaming MIMO convolution with a frequency-domain delay line for each input. */
export interface MimoConvolver {
  /** Channel counts and impulse responses used to create this instance. */
  readonly spec: MimoConvolverSpec;
  /** Consumes 512 frames from each input channel and overwrites all 512 frames of each output channel. */
  process(inputs: readonly Float32Array[], outputs: Float32Array[]): void | Promise<void>;
  /** Clears input history while retaining the configured responses. */
  reset(): void;
  /** Releases the instance's resources. */
  destroy(): void;
}

/** Creates a convolver for a set of channel counts and impulse responses. */
export type MimoConvolverFactory = (spec: MimoConvolverSpec) => Promise<MimoConvolver>;

/** Packed spectrum and sparse routing geometry for a graph convolver. */
export interface MimoConvolverLayout {
  /** Power-of-two frames per block. The transform length is twice this value. */
  readonly blockFrames: number;
  /** Number of input channels. */
  readonly inputCount: number;
  /** Number of output channels. */
  readonly outputCount: number;
  /** Number of delay slots per input, at least one. */
  readonly partitionCount: number;
  /** Total number of stored response partitions across all routed pairs. */
  readonly spectrumPartitionCount: number;
  /** Number of groups of consecutive partitions used for partial sums. */
  readonly tileCount: number;
}

/** Caller-uploadable response data prepared from one MIMO specification. */
export interface PreparedMimoConvolver {
  /** Geometry of the packed input, output, response and history views. */
  readonly layout: MimoConvolverLayout;
  /**
   * Output-indexed tile offsets (including one final sentinel), followed by four uint32 words per
   * tile: input channel, first delay in blocks, first response partition, partition count.
   */
  readonly routing: Uint32Array;
  /**
   * Interleaved real and imaginary float32 values, partition-major, DC through Nyquist.
   * Contains one zero complex value when there are no response partitions.
   */
  readonly spectra: Float32Array;
}
