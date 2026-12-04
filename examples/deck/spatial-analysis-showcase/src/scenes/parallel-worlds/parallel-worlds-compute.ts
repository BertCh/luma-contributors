// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterFireSpreadEnsemble,
  makeGPURasterMetadata,
  type GPURasterFireSpreadEnsembleProps
} from '@luma-contributors/analysis/raster-analysis';
import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph, GPUReadbackRing} from '@luma.gl/graph/gpu-core';
import {
  PARALLEL_WORLDS,
  PARALLEL_WORLDS_BARRIER_CELL,
  PARALLEL_WORLDS_CELL_COUNT,
  PARALLEL_WORLDS_DEFAULT_DEADLINE,
  PARALLEL_WORLDS_ID,
  PARALLEL_WORLDS_MAXIMUM_DEADLINE,
  PARALLEL_WORLDS_ORDER,
  type ParallelWorldId
} from './parallel-worlds-data';
import {
  createParallelWorldsEnsembleProps,
  ParallelWorldsResources
} from './parallel-worlds-ensemble';

const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;

export function getParallelWorldsDeadlineValues(arrivalDeadline: number): Float32Array {
  validateFiniteNumber(
    PARALLEL_WORLDS_ID,
    'arrivalDeadline',
    arrivalDeadline,
    0,
    PARALLEL_WORLDS_MAXIMUM_DEADLINE
  );
  return Float32Array.of(arrivalDeadline);
}

/** Compile the three fixed worlds once. The caller owns the returned example and its buffers. */
export async function createParallelWorldsExample(
  device: Device,
  options: {worldOrder?: readonly ParallelWorldId[]; signal?: AbortSignal} = {}
) {
  const {worldOrder = PARALLEL_WORLDS_ORDER, signal} = options;
  validateRequirement(
    PARALLEL_WORLDS_ID,
    Array.isArray(worldOrder) &&
      worldOrder.length === PARALLEL_WORLDS_ORDER.length &&
      new Set(worldOrder).size === PARALLEL_WORLDS_ORDER.length &&
      PARALLEL_WORLDS_ORDER.every(world => worldOrder.includes(world)),
    'worldOrder must contain west, dual and east exactly once'
  );
  const order: ParallelWorldId[] = [...worldOrder];
  signal?.throwIfAborted();
  const resources = new ParallelWorldsResources(device);
  try {
    const cellCount = PARALLEL_WORLDS_CELL_COUNT;
    const barrierMask = new Uint32Array(cellCount);
    barrierMask[PARALLEL_WORLDS_BARRIER_CELL] = 1;
    const props: GPURasterFireSpreadEnsembleProps = createParallelWorldsEnsembleProps(resources, {
      grid: makeGPURasterMetadata({width: cellCount, height: 1, cellSize: [1, 1]}),
      headRate: new Float32Array(cellCount).fill(1),
      barrierMask,
      arrivalDeadline: PARALLEL_WORLDS_DEFAULT_DEADLINE,
      frontierCapacity: 1,
      worlds: order.map(worldId => {
        const {ignitionCells, lengthToBreadth} = PARALLEL_WORLDS[worldId];
        const ignitionMask = new Uint32Array(cellCount);
        for (const cell of ignitionCells) ignitionMask[cell] = 1;
        return {ignitionMask, settings: {lengthToBreadth}};
      })
    });
    const deadlineBuffer = props.shared.arrivalDeadline;
    const ensemble = resources.track(new GPURasterFireSpreadEnsemble(props));
    const graph = new GPUCommandGraph<undefined>(device, {id: PARALLEL_WORLDS_ID});
    graph.add(ensemble);
    const compiled = resources.track(await graph.compileAsync());
    signal?.throwIfAborted();
    const readback = createReadback(props, order);
    const ring = resources.track(
      new GPUReadbackRing(device, {
        id: `${PARALLEL_WORLDS_ID}-readback`,
        byteLength: readback.byteLength,
        slotCount: 1
      })
    );
    let running = false;
    let destroyed = false;

    return {
      props,
      compiled,
      async run(arrivalDeadline = PARALLEL_WORLDS_DEFAULT_DEADLINE) {
        const deadline = getParallelWorldsDeadlineValues(arrivalDeadline);
        validateRequirement(
          PARALLEL_WORLDS_ID,
          !destroyed && !running,
          'example must be live and idle'
        );
        signal?.throwIfAborted();
        const ticket = ring.tryAcquire();
        validateRequirement(PARALLEL_WORLDS_ID, ticket !== null, 'readback slot must be available');
        running = true;
        try {
          deadlineBuffer.write(deadline);
          const encoder = device.createCommandEncoder({id: `${PARALLEL_WORLDS_ID}-encoder`});
          try {
            compiled.encode(encoder, {parameters: undefined});
            for (const {buffer, destinationOffset} of readback.sources) {
              encoder.copyBufferToBuffer({
                sourceBuffer: buffer,
                destinationBuffer: ticket.buffer,
                destinationOffset,
                size: buffer.byteLength
              });
            }
            device.submit(encoder.finish());
          } catch (error) {
            encoder.destroy();
            throw error;
          }
          ticket.markEncoded();
          const bytes = await ticket.read();
          signal?.throwIfAborted();
          return readback.decode(bytes, deadline[0]);
        } finally {
          ticket.cancel();
          running = false;
          if (destroyed) resources.destroy();
        }
      },
      destroy() {
        destroyed = true;
        if (!running) resources.destroy();
      }
    };
  } catch (error) {
    resources.destroy();
    throw error;
  }
}

function createReadback(
  {worlds, summary}: GPURasterFireSpreadEnsembleProps,
  order: readonly ParallelWorldId[]
) {
  const sources: {buffer: Buffer; destinationOffset: number}[] = [];
  let byteLength = 0;
  function add(buffer: Buffer) {
    const destinationOffset = byteLength;
    byteLength += buffer.byteLength;
    sources.push({buffer, destinationOffset});
    const wordCount = buffer.byteLength / WORD_BYTES;
    return (bytes: Uint8Array) =>
      new Uint32Array(bytes.buffer, bytes.byteOffset + destinationOffset, wordCount);
  }
  const readWorlds = worlds.map(({output}, worldIndex) => {
    const arrivalTime = add(output.arrivalTime);
    const spreadDirection = add(output.spreadDirection);
    const values = add(output.values);
    const validity = add(output.validity);
    const iterationCount = add(output.status.iterationCount);
    const converged = add(output.status.converged);
    const iterationLimitReached = add(output.status.iterationLimitReached);
    const candidateOverflow = add(output.status.candidateOverflow);
    return (bytes: Uint8Array) => ({
      id: order[worldIndex],
      arrivalTimeWords: arrivalTime(bytes),
      spreadDirectionWords: spreadDirection(bytes),
      valueWords: values(bytes),
      validity: validity(bytes),
      status: {
        iterationCount: iterationCount(bytes)[0],
        converged: converged(bytes)[0],
        iterationLimitReached: iterationLimitReached(bytes)[0],
        candidateOverflow: candidateOverflow(bytes)[0]
      }
    });
  });
  // Unit-scale moments preserve each binary event. The mean divides by the valid cell count.
  // The general threshold probability divides by all folded scenarios.
  const eligibleMean = add(summary.mean);
  const validCount = add(summary.validCount);
  const validity = add(summary.validity);
  const iterationCount = add(summary.status.iterationCount);
  const iterationLimitReached = add(summary.status.iterationLimitReached);
  const complete = add(summary.status.complete);
  const approximation = add(summary.status.approximation);
  return {
    sources,
    byteLength,
    decode(bytes: Uint8Array, arrivalDeadline: number) {
      const meanWords = eligibleMean(bytes);
      return {
        arrivalDeadline,
        worlds: readWorlds.map(read => read(bytes)),
        summary: {
          probability: new Float32Array(meanWords.buffer, meanWords.byteOffset, meanWords.length),
          validCount: validCount(bytes),
          validity: validity(bytes),
          status: {
            iterationCount: iterationCount(bytes)[0],
            iterationLimitReached: iterationLimitReached(bytes)[0],
            complete: complete(bytes)[0],
            approximation: approximation(bytes)[0]
          }
        }
      };
    }
  };
}

export type ParallelWorldsResult = ReturnType<ReturnType<typeof createReadback>['decode']>;
