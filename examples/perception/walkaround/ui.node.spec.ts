// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';

const mocks = vi.hoisted(() => ({
  onSubmittedWorkDone: vi.fn<() => Promise<void>>().mockResolvedValue(undefined),
  WebGPUDevice: class {
    handle = Object.assign(new EventTarget(), {
      queue: {onSubmittedWorkDone: mocks.onSubmittedWorkDone}
    });
  },
  destroy: vi.fn(),
  goal: 528
}));
vi.mock('@luma.gl/core/api', async importOriginal => ({
  ...(await importOriginal<typeof import('@luma.gl/core/api')>()),
  luma: {createDevice: async () => new mocks.WebGPUDevice()}
}));
vi.mock('@luma.gl/core/webgpu', () => ({WebGPUDevice: mocks.WebGPUDevice, webgpuAdapter: {}}));
vi.mock('./src/display', () => ({
  WalkaroundDisplay: class {
    setColumns() {}
    draw() {}
  }
}));
vi.mock('./src/pipeline', () => ({
  WalkaroundPipeline: class {
    readonly columns = {};
    readonly stageReadings = [{name: 'ingest', submissions: 0, sourceFrameId: 0}];
    frameIndex = -1;
    get sourceFrameIndex() {
      return this.frameIndex;
    }
    constructor() {
      mocks.goal = 528;
    }
    get goalIndex() {
      return mocks.goal;
    }
    setGoal(goal: number) {
      mocks.goal = goal;
    }
    step(frame: number) {
      this.frameIndex = frame;
      this.stageReadings[0].submissions++;
    }
    route() {}
    destroy = mocks.destroy;
  }
}));

class Element extends EventTarget {
  value = '';
  textContent = '';
  readonly cells: Element[] = [];
  get valueAsNumber() {
    return Number(this.value);
  }
  append() {}
  insertRow() {
    const row = new Element();
    this.cells.push(row);
    return row;
  }
  insertCell() {
    const cell = new Element();
    this.cells.push(cell);
    return cell;
  }
}

it('synchronizes goal fields on restart and freezes throughput once paused', async () => {
  const elements = new Map<string, Element>();
  const element = (id: string) => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id)!;
  };
  let animation!: FrameRequestCallback;
  let time = 0;
  vi.stubGlobal('document', {getElementById: element, createElement: () => new Element()});
  vi.stubGlobal('window', new EventTarget());
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    animation = callback;
    return 1;
  });
  const performance = vi.spyOn(globalThis.performance, 'now').mockImplementation(() => time);
  const tick = async (start: number, completion = start) => {
    time = start;
    animation(start);
    time = completion;
    for (let turn = 0; turn < 8; turn++) await Promise.resolve();
  };
  try {
    await import('./src/main');
    for (let turn = 0; turn < 12; turn++) await Promise.resolve();
    const column = element('goal-column');
    const row = element('goal-row');
    column.value = '2';
    row.value = '3';
    element('goal-form').dispatchEvent(new Event('submit'));
    expect(mocks.goal).toBe(98);
    element('restart').dispatchEvent(new Event('click'));
    await tick(0, 10);
    expect(mocks.destroy).toHaveBeenCalledTimes(1);
    expect.soft(row.valueAsNumber * 32 + column.valueAsNumber).toBe(mocks.goal);
    const rate = element('timings').cells[0].cells[0];
    let finishFrame!: () => void;
    const pendingFrame = new Promise<void>(resolve => {
      finishFrame = resolve;
    });
    mocks.onSubmittedWorkDone.mockReturnValueOnce(pendingFrame);
    await tick(270);
    expect.soft(rate.textContent).toBe('7.4'); // Two submissions in 0.270 s, one still in flight.
    element('toggle').dispatchEvent(new Event('click'));
    time = 280;
    finishFrame();
    await Promise.resolve();
    await tick(500);
    expect(rate.textContent).toBe('7.1'); // Two completed submissions in 0.280 s.
    await tick(1500);
    expect(rate.textContent).toBe('7.1');
  } finally {
    performance.mockRestore();
    vi.unstubAllGlobals();
  }
});
