// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SynthesisPercentiles} from './synthesis-engine-types';

class TimingWindow {
  private readonly values: Float64Array;
  private count = 0;
  private cursor = 0;

  constructor(capacity: number) {
    this.values = new Float64Array(capacity);
  }

  record(milliseconds: number): void {
    this.values[this.cursor] = milliseconds;
    this.cursor = (this.cursor + 1) % this.values.length;
    this.count = Math.min(this.count + 1, this.values.length);
  }

  getPercentiles(): SynthesisPercentiles {
    const sorted = this.values.slice(0, this.count).sort();
    const rank = (fraction: number) => sorted[Math.ceil(this.count * fraction) - 1] ?? 0;
    return {p50: rank(0.5), p95: rank(0.95), p99: rank(0.99)};
  }
}

/** Maintains sliding wall/GPU timing windows and a hysteretic GPU budget signal. @internal */
export class SynthesisBudget {
  /** Count of completed blocks. */
  blocksRendered = 0;
  /** Count of GPU timings exceeding the budget in milliseconds. */
  overBudgetBlocks = 0;
  /** Current state after entering or leaving the over-budget region. */
  budgetState: 'ok' | 'over' = 'ok';
  private readonly gpu: TimingWindow;
  private readonly wall: TimingWindow;
  private consecutive = 0;

  /** Configures the GPU budget in milliseconds and the window and hysteresis in blocks. */
  constructor(
    private readonly milliseconds: number,
    private readonly hysteresis: number,
    window: number
  ) {
    this.gpu = new TimingWindow(window);
    this.wall = new TimingWindow(window);
  }

  /** Records one finished block, in render order. */
  recordBlock(wallMilliseconds: number, gpuMilliseconds?: number): void {
    this.blocksRendered++;
    this.wall.record(wallMilliseconds);
    if (gpuMilliseconds === undefined) return;
    this.gpu.record(gpuMilliseconds);
    const over = gpuMilliseconds > this.milliseconds;
    this.overBudgetBlocks += Number(over);
    const nextState = over ? 'over' : 'ok';
    if (this.budgetState === nextState) {
      this.consecutive = 0;
    } else if (++this.consecutive >= this.hysteresis) {
      this.budgetState = nextState;
      this.consecutive = 0;
    }
  }

  /** Clears the hysteresis streak after a seek or backend handoff. */
  resetSignal(): void {
    this.budgetState = 'ok';
    this.consecutive = 0;
  }

  /** Returns GPU block durations in milliseconds. */
  getGPUPercentiles(): SynthesisPercentiles {
    return this.gpu.getPercentiles();
  }

  /** Returns wall block durations in milliseconds. */
  getWallPercentiles(): SynthesisPercentiles {
    return this.wall.getPercentiles();
  }
}
