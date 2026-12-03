// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {FixtureMemory} from './efficienttam-reference';

/** History oracle for the 32×32 synthetic checkpoint. Each 16-word spatial slot stores
 * four four-component pixels. The 112 spatial words precede sixteen eight-word pointers. */
export function createEfficientTAMHistoryReference() {
  const bank = Array<number>(240).fill(77);
  let history: FixtureMemory[] = [];
  return {
    get history(): readonly FixtureMemory[] {
      return history.slice();
    },
    get bank(): readonly number[] {
      return bank.slice();
    },
    get state(): readonly number[] {
      if (history.length === 0) return [0, 0, 0];
      const trackingCount = history.length - 1;
      return [1, Math.min(trackingCount, 15), trackingCount % 30];
    },
    apply(stage: 'initialize' | 'track' | 'reset', memory?: FixtureMemory): boolean {
      if (stage === 'reset') {
        history = [];
        return true;
      }
      if (!memory || (stage === 'track' && history.length === 0)) return false;
      const spatialSlot = stage === 'initialize' ? 0 : ((history.length - 1) % 6) + 1;
      const pointerSlot = stage === 'initialize' ? 0 : ((history.length - 1) % 15) + 1;
      const spatialWords = memory.spatial.flatMap(value => [value, 0, 0, 0]);
      bank.splice(spatialSlot * 16, 16, ...spatialWords);
      bank.splice(112 + pointerSlot * 8, 8, ...memory.pointer);
      if (stage === 'initialize') history = [memory];
      else history.push(memory);
      return true;
    }
  };
}
