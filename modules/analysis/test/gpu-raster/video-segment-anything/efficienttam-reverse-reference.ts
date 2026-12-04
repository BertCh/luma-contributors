// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const REVERSE_FIXTURE_SPATIAL_EMBEDDINGS = [0.75, -0.25, 0.5, -0.75, 0.25, 1] as const;

/** Absolute frame indices determine history; queues model physical storage independently. */
export function createReverseHistoryReference<Memory>() {
  let anchor: number | undefined;
  let last: number | undefined;
  const frames = new Map<number, Memory>();
  const spatialSlots = Array<Memory | undefined>(7).fill(undefined);
  const pointerSlots = Array<Memory | undefined>(16).fill(undefined);
  const order = (length: number) => Array.from({length}, (_, index) => index + 1);
  let spatialOrder = order(6);
  let pointerOrder = order(15);

  function clearHistory() {
    frames.clear();
    anchor = undefined;
    last = undefined;
    spatialOrder = order(6);
    pointerOrder = order(15);
  }

  function historyFor(frame: number) {
    if (anchor === undefined || last === undefined || frame < 0 || frame !== last - 1) {
      return undefined;
    }
    // The neural oracle accepts anchor first, then tracked frames oldest to newest in
    // propagation order. Clip that history by absolute distance without reading ring slots.
    const history = [frames.get(anchor)!];
    for (let index = Math.min(anchor - 1, frame + 15); index > frame; index--) {
      history.push(frames.get(index)!);
    }
    return history;
  }

  return {
    historyFor,
    spatialSlots,
    pointerSlots,
    get state() {
      if (anchor === undefined || last === undefined) return [0, 0, 0, 0];
      const distance = anchor - last;
      return [2, Math.min(distance, 15), distance % 30, last];
    },
    apply(stage: 'initialize' | 'track' | 'reset', frame: number, memory?: Memory) {
      if (stage === 'reset') {
        clearHistory();
        return true;
      }
      if (memory === undefined || frame < 0 || frame > 0xffffffff || !Number.isInteger(frame)) {
        return false;
      }
      if (stage === 'track' && historyFor(frame) === undefined) return false;
      if (stage === 'initialize') {
        clearHistory();
        anchor = frame;
        spatialSlots[0] = memory;
        pointerSlots[0] = memory;
      } else {
        const spatialSlot = spatialOrder.shift()!;
        const pointerSlot = pointerOrder.shift()!;
        spatialSlots[spatialSlot] = memory;
        pointerSlots[pointerSlot] = memory;
        spatialOrder.push(spatialSlot);
        pointerOrder.push(pointerSlot);
      }
      frames.set(frame, memory);
      last = frame;
      return true;
    }
  };
}
