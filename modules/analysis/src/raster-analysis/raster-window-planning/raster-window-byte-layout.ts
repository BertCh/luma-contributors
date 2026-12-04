// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export type RasterWindowBandLayout = {
  /** Packed bytes for one cell of each band, in caller-selected band order. */
  readonly bandByteWidths: readonly number[];
  /** Distinct uint32 validity planes, or a count from zero through the number of bands. */
  readonly validity?: 'none' | 'shared' | 'per-band' | number;
};

export type RasterWindowInputBandLayout = RasterWindowBandLayout & {
  /** Selected source band IDs, in the same order as bandByteWidths. Enables halo requests. */
  readonly bandIds?: readonly string[];
};

export type RasterWindowScratchLayout = {
  readonly fixedByteLength?: number;
  /** Per cell of the materialized input, including padding when requested. */
  readonly bytesPerInputCell?: number;
  /** Per in-bounds input cell, for example for a coexisting decoded source copy. */
  readonly bytesPerClippedInputCell?: number;
  readonly bytesPerCoreCell?: number;
};

export type RasterWindowByteLengths = {
  readonly inputByteLength: number;
  readonly outputByteLength: number;
  /** Validity for input and output bands. */
  readonly validityByteLength: number;
  readonly scratchByteLength: number;
  /** Readback staging for core cells, including its declared validity planes. */
  readonly readbackByteLength: number;
  readonly totalByteLength: number;
};

type RasterWindowMemoryLayout = {
  readonly input: RasterWindowInputBandLayout;
  readonly output?: RasterWindowBandLayout;
  readonly readback?: RasterWindowBandLayout;
  readonly scratch?: RasterWindowScratchLayout;
};

/** Capture byte rates once. Use exact integers even for rejected search candidates. */
export function captureRasterWindowByteModel(id: string, layout: RasterWindowMemoryLayout) {
  const input = getBandByteRates(id, 'input', layout.input);
  const bandIds = captureInputBandIds(id, layout.input.bandIds, input.bandCount);
  const output =
    layout.output === undefined
      ? {values: 0n, validity: 0n}
      : getBandByteRates(id, 'output', layout.output);
  const readback =
    layout.readback === undefined
      ? {values: 0n, validity: 0n}
      : getBandByteRates(id, 'readback', layout.readback);
  const scratch = layout.scratch;
  validateRequirement(
    id,
    scratch === undefined ||
      (scratch !== null && typeof scratch === 'object' && !Array.isArray(scratch)),
    'scratch must be an object of nonnegative safe-integer byte lengths'
  );
  const {
    fixedByteLength = 0,
    bytesPerInputCell = 0,
    bytesPerClippedInputCell = 0,
    bytesPerCoreCell = 0
  } = scratch ?? {};
  for (const [name, byteLength] of [
    ['fixedByteLength', fixedByteLength],
    ['bytesPerInputCell', bytesPerInputCell],
    ['bytesPerClippedInputCell', bytesPerClippedInputCell],
    ['bytesPerCoreCell', bytesPerCoreCell]
  ] as const) {
    validateCapacity(id, `scratch.${name}`, byteLength, 0, Number.MAX_SAFE_INTEGER);
  }
  const fixedScratch = BigInt(fixedByteLength);
  const inputScratch = BigInt(bytesPerInputCell);
  const clippedInputScratch = BigInt(bytesPerClippedInputCell);
  const coreScratch = BigInt(bytesPerCoreCell);
  const readbackRate = readback.values + readback.validity;

  function getByteLengths(
    inputCellCount: number,
    clippedInputCellCount: number,
    coreCellCount: number
  ) {
    const inputCells = BigInt(inputCellCount);
    const coreCells = BigInt(coreCellCount);
    const inputByteLength = inputCells * input.values;
    const outputByteLength = coreCells * output.values;
    const validityByteLength = inputCells * input.validity + coreCells * output.validity;
    const scratchByteLength =
      fixedScratch +
      inputCells * inputScratch +
      BigInt(clippedInputCellCount) * clippedInputScratch +
      coreCells * coreScratch;
    const readbackByteLength = coreCells * readbackRate;
    return {
      inputByteLength,
      outputByteLength,
      validityByteLength,
      scratchByteLength,
      readbackByteLength,
      totalByteLength:
        inputByteLength +
        outputByteLength +
        validityByteLength +
        scratchByteLength +
        readbackByteLength
    };
  }

  return {bandIds, getByteLengths};
}

export function publishRasterWindowByteLengths(
  lengths: ReturnType<ReturnType<typeof captureRasterWindowByteModel>['getByteLengths']>
): RasterWindowByteLengths {
  // Every nonnegative component is bounded by the already-admitted safe-integer budget.
  return Object.freeze({
    inputByteLength: Number(lengths.inputByteLength),
    outputByteLength: Number(lengths.outputByteLength),
    validityByteLength: Number(lengths.validityByteLength),
    scratchByteLength: Number(lengths.scratchByteLength),
    readbackByteLength: Number(lengths.readbackByteLength),
    totalByteLength: Number(lengths.totalByteLength)
  });
}

function getBandByteRates(id: string, name: string, layout: RasterWindowBandLayout) {
  validateRequirement(id, layout != null, `${name}.bandByteWidths must contain at least one width`);
  const {bandByteWidths, validity = 'none'} = layout;
  validateRequirement(
    id,
    Array.isArray(bandByteWidths) && bandByteWidths.length > 0,
    `${name}.bandByteWidths must contain at least one width`
  );
  let validityPlaneCount = 0;
  if (typeof validity === 'number') {
    validateCapacity(id, `${name}.validity`, validity, 0, bandByteWidths.length);
    validityPlaneCount = validity;
  } else if (validity === 'shared') {
    validityPlaneCount = 1;
  } else if (validity === 'per-band') {
    validityPlaneCount = bandByteWidths.length;
  } else {
    validateRequirement(
      id,
      validity === 'none',
      `${name}.validity must be 'none', 'shared', 'per-band' or a plane count`
    );
  }
  let values = 0n;
  for (const [index, width] of bandByteWidths.entries()) {
    validateCapacity(id, `${name}.bandByteWidths[${index}]`, width, 1, Number.MAX_SAFE_INTEGER);
    values += BigInt(width);
  }
  return {
    values,
    validity: BigInt(validityPlaneCount) * BigInt(Uint32Array.BYTES_PER_ELEMENT),
    bandCount: bandByteWidths.length
  };
}

function captureInputBandIds(
  id: string,
  bandIds: readonly string[] | undefined,
  bandCount: number
) {
  if (bandIds === undefined) return undefined;
  validateRequirement(
    id,
    Array.isArray(bandIds) && bandIds.length === bandCount,
    `input.bandIds must contain exactly ${bandCount} IDs in bandByteWidths order`
  );
  const captured = Object.freeze([...bandIds]);
  validateRequirement(
    id,
    captured.every(bandId => typeof bandId === 'string' && bandId.trim().length > 0) &&
      new Set(captured).size === captured.length,
    'input.bandIds must contain unique nonempty strings'
  );
  return captured;
}
