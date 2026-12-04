// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {cdp, page, userEvent} from 'vitest/browser';
import type {CDPSession as PlaywrightSession} from '@vitest/browser-playwright';
import {bindCanvasPointer} from '../../../../website/src/gpu/canvas-pointer';
import {getDemoTheme} from '../../../../website/src/gpu/demos/kit';
import {createGpuDevice} from '../../../../website/src/gpu/device';
import {GpuCanvas} from '../../../../website/src/gpu/gpu-canvas';
import {defineOperationRun} from '../../../../website/src/gpu/runs/define-run';
import {getDraggedShell} from '../../../../website/src/gpu/runs/entries/geometry-processing/shared/polygon-set';
import {
  carryNearestVertex,
  getHeroRest
} from '../../../../website/src/gpu/runs/entries/geometry-processing/shared/pointer-support';
import {chooseSticky, createPointIndex} from '../../../../website/src/gpu/runs/pick';
import {
  createPointerDriver,
  type PointerDriver
} from '../../../../website/src/gpu/runs/pointer-driver';
import type {
  GpuSceneContext,
  GpuSceneInstance,
  GpuSceneParameter,
  GpuScenePointerSnapshot
} from '../../../../website/src/gpu/types';
import {
  createVertexDragFixture,
  HERO_REFERENCE,
  VERTEX_DRAG_REFERENCE
} from './website-hero-gesture-reference';

const PARAMETERS: GpuSceneParameter[] = [
  {id: 'horizontal', label: 'Horizontal', min: 0, max: 100, step: 1, default: 25},
  {id: 'vertical', label: 'Vertical', min: 0, max: 100, step: 1, default: 45},
  {id: 'offset', label: 'Offset', min: 0, max: 20, step: 1, default: 5},
  {id: 'regions', label: 'Regions', min: 2, max: 6, step: 4, default: 6}
];

async function hasRenderedHandle(canvas: HTMLCanvasElement, position: readonly [number, number]) {
  const image = new Image();
  image.src = `data:image/png;base64,${await page.screenshot({element: canvas, save: false})}`;
  await image.decode();
  const pixels = document.createElement('canvas');
  pixels.width = image.naturalWidth;
  pixels.height = image.naturalHeight;
  const context = pixels.getContext('2d')!;
  context.drawImage(image, 0, 0);
  const background = context.getImageData(5, 5, 1, 1).data;
  const centerX = Math.round(position[0] * pixels.width);
  const centerY = Math.round(position[1] * pixels.height);
  const neighborhood = context.getImageData(centerX - 2, centerY - 2, 5, 5).data;
  let contrastingPixels = 0;
  for (let offset = 0; offset < neighborhood.length; offset += 4) {
    if (
      Math.abs(background[0] - neighborhood[offset]) +
        Math.abs(background[1] - neighborhood[offset + 1]) +
        Math.abs(background[2] - neighborhood[offset + 2]) >
      90
    ) {
      contrastingPixels++;
    }
  }
  return contrastingPixels >= 3;
}

function dispatchPointer(
  surface: HTMLElement,
  type: string,
  pointerType: string,
  position: readonly [number, number]
) {
  const bounds = surface.getBoundingClientRect();
  const event = new PointerEvent(type, {
    bubbles: true,
    cancelable: true,
    isPrimary: true,
    pointerId: 1,
    pointerType,
    clientX: bounds.left + position[0] * bounds.width,
    clientY: bounds.top + position[1] * bounds.height
  });
  surface.dispatchEvent(event);
  expect(event.defaultPrevented).toBe(false);
}

test('a live hero steers a GPU run by mouse, touch or keyboard and restores it after theme change', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'position:fixed;top:24px;left:16px;width:200px';
  const tabStart = document.createElement('button');
  tabStart.textContent = 'Before the hero';
  const mount = document.createElement('div');
  host.append(tabStart, mount);
  document.body.append(host);
  const root = createRoot(mount);
  const documentRoot = document.documentElement;
  const originalTheme = documentRoot.getAttribute('data-theme');
  documentRoot.dataset['theme'] = 'light';

  let gpuValue: number | undefined;
  const startupControlEdits: (boolean | undefined)[] = [];
  const run = defineOperationRun({
    parameters: PARAMETERS,
    createInputs: () => null,
    build(builder, _, values) {
      requireTestDevice(builder.device);
      const parameters = builder.allocate('hero-parameters', 'uint32', 3);
      const result = builder.allocate('hero-result', 'uint32', 1);
      builder.graph.add({
        getCommandNodes: graph => [
          createWGSLKernelNode(graph, {
            id: 'hero-position-result',
            operation: 'hero-position-result',
            invocationCount: 1,
            bindings: [
              {name: 'settings', view: parameters.view, type: 'u32', access: 'read'},
              {name: 'result', view: result.view, type: 'u32', access: 'read_write'}
            ],
            body: `result[resultOffset + index] = 3u * settings[settingsOffset]
              + 2u * settings[settingsOffset + 1u] + settings[settingsOffset + 2u]
              + ${values['regions']}u;`
          })
        ]
      });
      return {
        outputs: result,
        update({horizontal, vertical, offset}) {
          parameters.write(Uint32Array.of(horizontal, vertical, offset));
        }
      };
    },
    rebuildOn: ['regions'],
    async afterRun({outputs}) {
      const bytes = await outputs.buffer.readAsync();
      gpuValue = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
      return undefined;
    },
    draw: [],
    interaction: {
      kind: 'place',
      hint: 'move the point',
      rest: ({values}) => [values['horizontal'] / 100, values['vertical'] / 100],
      resolve(pointer) {
        const horizontal = Math.round(100 * pointer.unitX);
        const vertical = Math.round(100 * pointer.unitY);
        const regions = horizontal >= 75 ? 2 : 6;
        return {
          values: {horizontal, vertical},
          settle: {regions},
          glyphs: [{shape: 'dot', at: [pointer.x, pointer.y]}],
          readout: `position ${horizontal},${vertical}${regions === 2 ? ' · 2 regions' : ''}`
        };
      }
    }
  });

  const settings = {timeout: 12000};
  try {
    root.render(
      createElement(GpuCanvas, {
        scene: async () => ({
          default: (context: GpuSceneContext) => {
            startupControlEdits.push(context.controlsEdited);
            return run(context);
          },
          parameters: PARAMETERS
        }),
        fallback: 'Poster',
        aspectRatio: 2,
        label: 'Gesture fixture',
        parameters: PARAMETERS,
        interactive: true,
        controls: true
      })
    );
    await expect
      .poll(() => mount.querySelector('.gpu-canvas')?.getAttribute('data-ready'), settings)
      .toBe('true');
    const surface = mount.querySelector<HTMLElement>('.gpu-canvas')!;
    const getCanvas = () => surface.querySelector('canvas')!;
    const chip = surface.querySelector('.gpu-canvas-hint')!;
    const sliders = mount.querySelectorAll<HTMLInputElement>('input[type=range]');
    const restart = async (theme: string) => {
      const previousCanvas = getCanvas();
      gpuValue = undefined;
      documentRoot.dataset['theme'] = theme;
      await expect
        .poll(() => surface.dataset['ready'] === 'true' && getCanvas() !== previousCanvas, settings)
        .toBe(true);
    };
    const checkPosition = async (
      expected: typeof HERO_REFERENCE.rest | typeof HERO_REFERENCE.steered,
      expectedValue: number = expected.value
    ) => {
      await expect.poll(() => gpuValue, settings).toBe(expectedValue);
      await expect
        .poll(() => surface.getAttribute('aria-label'), settings)
        .toContain(expected.readout);
      expect(sliders[0].valueAsNumber).toBe(expected.horizontal);
      expect(sliders[1].valueAsNumber).toBe(expected.vertical);
    };

    expect(surface.tabIndex).toBe(0);
    expect(getComputedStyle(surface).touchAction.split(' ')).toContain('pan-y');
    await checkPosition(HERO_REFERENCE.rest);
    tabStart.focus();
    await userEvent.tab();
    expect(document.activeElement).toBe(surface);
    expect(chip.textContent).toBe('move the point');
    await checkPosition(HERO_REFERENCE.rest);

    await userEvent.keyboard('{ArrowRight}{ArrowUp}');
    await checkPosition(HERO_REFERENCE.steered);
    await userEvent.keyboard('{Home}');
    await checkPosition(HERO_REFERENCE.rest);

    dispatchPointer(surface, 'pointermove', 'mouse', HERO_REFERENCE.steered.position);
    await checkPosition(HERO_REFERENCE.steered);
    await userEvent.keyboard('{Home}');
    await checkPosition(HERO_REFERENCE.rest);

    // Synthetic PointerEvents do not create a browser pointer ID. Track capture for this sequence.
    let capturedPointer: number | null = null;
    vi.spyOn(surface, 'setPointerCapture').mockImplementation(id => {
      capturedPointer = id;
    });
    vi.spyOn(surface, 'hasPointerCapture').mockImplementation(id => capturedPointer === id);
    vi.spyOn(surface, 'releasePointerCapture').mockImplementation(() => {
      capturedPointer = null;
    });
    dispatchPointer(surface, 'pointerdown', 'touch', HERO_REFERENCE.rest.position);
    expect(capturedPointer).toBe(1);
    dispatchPointer(surface, 'pointermove', 'touch', HERO_REFERENCE.steered.position);
    dispatchPointer(surface, 'pointerup', 'touch', HERO_REFERENCE.steered.position);
    expect(capturedPointer).toBeNull();
    await checkPosition(HERO_REFERENCE.steered);
    expect(chip.textContent).toBe(HERO_REFERENCE.steered.readout);
    await restart('dark');
    await checkPosition(HERO_REFERENCE.steered);
    await expect
      .poll(() => hasRenderedHandle(getCanvas(), HERO_REFERENCE.steered.position), settings)
      .toBe(true);
    expect(await hasRenderedHandle(getCanvas(), HERO_REFERENCE.rest.position)).toBe(false);
    expect(startupControlEdits).toEqual([false, false]);

    surface.focus();
    await userEvent.keyboard('{Home}');
    await checkPosition(HERO_REFERENCE.rest);
    await userEvent.keyboard('{ArrowRight}{ArrowUp}');
    await checkPosition(HERO_REFERENCE.steered);

    // A slider still owns its value across restart. This one changes the graph result only.
    const setRangeValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
    setRangeValue?.call(sliders[2], '12');
    sliders[2].dispatchEvent(new Event('input', {bubbles: true}));
    await checkPosition(HERO_REFERENCE.steered, HERO_REFERENCE.steered.valueWithOffsetTwelve);
    await restart('light');
    await checkPosition(HERO_REFERENCE.steered, HERO_REFERENCE.steered.valueWithOffsetTwelve);
    expect(surface.querySelector('.gpu-canvas-hint')?.textContent).toBe(
      HERO_REFERENCE.steered.readout
    );
    expect(sliders[2].valueAsNumber).toBe(12);
    expect(startupControlEdits).toEqual([false, false, true]);

    surface.focus();
    await userEvent.keyboard('{ArrowLeft}{ArrowDown}');
    await expect
      .poll(() => surface.getAttribute('aria-label'), settings)
      .toContain(HERO_REFERENCE.rest.readout);
    expect(sliders[2].valueAsNumber).toBe(12);
    await userEvent.click(mount.querySelector<HTMLButtonElement>('.gpu-reset')!);
    await checkPosition(HERO_REFERENCE.rest);

    // Defer only the old scene's gesture debounce so the restart happens before it can commit.
    const schedule = window.setTimeout.bind(window);
    const unsettledCanvas = getCanvas();
    const settlementTimer = vi
      .spyOn<Window, 'setTimeout'>(window, 'setTimeout')
      .mockImplementation((handler, delay, ...args) =>
        schedule(handler, getCanvas() === unsettledCanvas && delay === 140 ? 30000 : delay, ...args)
      );
    dispatchPointer(surface, 'pointermove', 'mouse', HERO_REFERENCE.endStop.position);
    await expect
      .poll(() => sliders[0].valueAsNumber, settings)
      .toBe(HERO_REFERENCE.endStop.horizontal);
    expect(settlementTimer).toHaveBeenCalledWith(expect.any(Function), 140);
    expect(sliders[3].valueAsNumber).toBe(6);
    expect(surface.getAttribute('aria-label')).toContain(HERO_REFERENCE.endStop.readout);
    await restart('dark');
    await expect.poll(() => gpuValue, settings).toBe(HERO_REFERENCE.endStop.settledValue);
    expect(sliders[3].valueAsNumber).toBe(2);
    expect(surface.getAttribute('aria-label')).toContain(HERO_REFERENCE.endStop.readout);
    expect(startupControlEdits).toEqual([false, false, true, true]);
  } finally {
    root.unmount();
    host.remove();
    vi.restoreAllMocks();
    if (originalTheme === null) documentRoot.removeAttribute('data-theme');
    else documentRoot.setAttribute('data-theme', originalTheme);
  }
}, 60000);

test('a replacement run submits the dragged polygon with the same vertex carried', async () => {
  const canvas = document.createElement('canvas');
  const device = await createGpuDevice(canvas);
  requireTestDevice(device);
  const canvasContext = device.getDefaultCanvasContext();
  let live: GpuSceneInstance | undefined;
  let snapshot: GpuScenePointerSnapshot | undefined;
  let submitted: number[] | undefined;
  let readout: string | null = null;
  const run = defineOperationRun({
    createInputs: createVertexDragFixture,
    build(builder, inputs) {
      const vertices = builder.upload('dragged-vertices', 'float32', inputs.set.basePositions);
      const horizontalPositions = builder.allocate('horizontal-positions', 'float32', 2);
      builder.graph.add({
        getCommandNodes: graph => [
          createWGSLKernelNode(graph, {
            id: 'hero-vertex-positions',
            operation: 'hero-vertex-positions',
            bindings: [
              {name: 'vertices', view: vertices.view, access: 'read', type: 'f32'},
              {name: 'positions', view: horizontalPositions.view, access: 'read_write', type: 'f32'}
            ],
            invocationCount: 2,
            body: 'positions[positionsOffset + index] = vertices[verticesOffset + 2u * index];'
          })
        ]
      });
      return {
        outputs: horizontalPositions,
        update() {
          vertices.write(
            inputs.drag ? getDraggedShell(inputs.set, inputs.drag) : inputs.set.basePositions
          );
        }
      };
    },
    async afterRun({outputs}) {
      const bytes = await outputs.buffer.readAsync();
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      submitted = [view.getFloat32(0, true), view.getFloat32(4, true)];
      return undefined;
    },
    draw: [],
    interaction: {
      kind: 'drag',
      hint: 'carry a vertex',
      rest: ({inputs, toUnit}) => toUnit(getHeroRest(inputs)),
      resolve(pointer, {inputs}) {
        const carried = carryNearestVertex(inputs, pointer, 0, 0.45);
        return {
          glyphs: carried.glyphs,
          readout: `carrying vertex ${inputs.drag?.vertex}`,
          rerun: true
        };
      }
    }
  });
  const start = (theme: GpuSceneContext['theme']) =>
    run({
      device,
      canvas,
      width: 100,
      height: 100,
      theme,
      reducedMotion: true,
      seed: 1,
      parameters: {},
      pointerState: {
        initial: snapshot,
        save: current => {
          snapshot = current;
        }
      },
      reportReadout: text => {
        readout = text;
      }
    });
  const pixels = ([horizontal, vertical]: readonly [number, number]): [number, number] => [
    horizontal * 100,
    (1 - vertical) * 100
  ];
  try {
    await canvasContext.initialized;
    canvasContext.setDrawingBufferSize(100, 100);
    live = await start('light');
    expect(readout).toBe('carrying vertex 3');
    live.setPointer?.(pixels(VERTEX_DRAG_REFERENCE.base));
    live.setPointer?.(pixels(VERTEX_DRAG_REFERENCE.target));
    live.render(0);
    await expect.poll(() => submitted).toEqual(VERTEX_DRAG_REFERENCE.firstTwoHorizontalPositions);
    expect(readout).toBe('carrying vertex 0');
    live.destroy();
    live = undefined;
    submitted = undefined;

    live = await start('dark');
    expect(readout).toBe('carrying vertex 0');
    expect(submitted).toEqual(VERTEX_DRAG_REFERENCE.firstTwoHorizontalPositions);
  } finally {
    live?.destroy();
    device.destroy();
  }
}, 30000);

test('the demo driver restores a sticky selection and keeps its coordinates after slider release', async () => {
  const canvas = document.createElement('canvas');
  const device = await createGpuDevice(canvas);
  requireTestDevice(device);
  expect(device.type).toBe('webgpu');
  let snapshot: GpuScenePointerSnapshot | undefined;
  const readouts = vi.fn();
  const resolutions = vi.fn();
  const createDriver = () => {
    const index = createPointIndex([0, 0.5, 1, 0.5]);
    let selected = -1;
    return createPointerDriver({
      device,
      view: {worldWidth: 2, worldHeight: 1, width: 200, height: 100},
      theme: getDemoTheme('dark'),
      reducedMotion: true,
      kind: 'probe',
      hint: 'choose a point',
      rest: [0.1, 0.5],
      pointerState: {
        initial: snapshot,
        save: current => {
          snapshot = current;
        }
      },
      reportReadout: readouts,
      requestDraw() {},
      resolve(pointer) {
        resolutions(pointer.unitX, pointer.unitY);
        selected = chooseSticky(index, pointer.x, pointer.y, selected);
        return {readout: `feature ${selected}`};
      }
    });
  };

  let driver: PointerDriver | undefined;
  try {
    driver = createDriver();
    driver.setPointer([51, 50]);
    expect(readouts).toHaveBeenLastCalledWith('feature 0');
    driver.destroy();
    readouts.mockClear();
    driver = createDriver();
    expect(readouts).toHaveBeenCalledExactlyOnceWith('feature 0');

    driver.setPointer([160, 40]);
    expect(readouts).toHaveBeenLastCalledWith('feature 1');
    driver.release();
    expect(readouts).toHaveBeenLastCalledWith(null);
    expect(snapshot).toMatchObject({position: [0.8, 0.4], isReleased: true});
    driver.destroy();
    resolutions.mockClear();
    readouts.mockClear();
    driver = createDriver();
    driver.refresh();
    expect(resolutions).not.toHaveBeenCalled();
    expect(readouts).not.toHaveBeenCalled();
    driver.setPointer([170, 40]);
    expect(resolutions).toHaveBeenCalledExactlyOnceWith(0.85, 0.4);
  } finally {
    driver?.destroy();
    device.destroy();
  }
});

test('a native touch tap follows the card link and a vertical pan scrolls over the hero', async () => {
  const session: PlaywrightSession = cdp();
  const viewport = document.createElement('div');
  viewport.style.cssText =
    'position:fixed;top:16px;left:16px;width:220px;height:160px;overflow:auto';
  const hero = document.createElement('div');
  hero.className = 'gpu-canvas';
  hero.dataset['interactive'] = 'true';
  hero.style.height = '90px';
  const card = document.createElement('div');
  card.className = 'card';
  card.style.cssText = 'position:relative;height:40px';
  const preview = document.createElement('div');
  preview.style.height = '100%';
  const link = document.createElement('a');
  link.href = '#hero-touch-navigation';
  link.textContent = 'Open function';
  link.style.cssText = 'position:absolute;inset:0';
  const destination = document.createElement('div');
  destination.id = 'hero-touch-navigation';
  destination.style.height = '500px';
  card.append(preview, link);
  viewport.append(hero, card, destination);
  document.body.append(viewport);
  const originalUrl = location.href;
  const clicks = vi.fn();
  const cardTouches = vi.fn();
  const touchTargets = vi.fn();
  link.addEventListener('click', clicks);
  link.addEventListener('pointerdown', cardTouches);
  hero.addEventListener('pointerdown', touchTargets);
  const heroPointer = bindCanvasPointer(
    hero,
    false,
    () => {},
    () => {}
  );
  const cardPointer = bindCanvasPointer(
    preview,
    true,
    () => {},
    () => {}
  );
  const makeScene = () => ({
    gesture: {kind: 'place', hint: 'move the point'},
    setPointer: vi.fn(),
    render() {},
    destroy() {}
  });
  const heroScene = makeScene();
  const cardScene = makeScene();
  heroPointer.attach(heroScene, []);
  cardPointer.attach(cardScene, []);

  // The protocol uses top-level CSS pixels. Vitest can scale the test iframe to fit the page.
  const inputPoint = (element: HTMLElement, offsetY: number) => {
    const bounds = element.getBoundingClientRect();
    let x = bounds.left + bounds.width / 2;
    let y = bounds.top + offsetY;
    let frameWindow: Window = window;
    while (frameWindow.frameElement) {
      const element = frameWindow.frameElement as HTMLIFrameElement;
      const frame = element.getBoundingClientRect();
      x = frame.left + (x + element.clientLeft) * (frame.width / element.offsetWidth);
      y = frame.top + (y + element.clientTop) * (frame.height / element.offsetHeight);
      frameWindow = frameWindow.parent;
    }
    return {x, y};
  };

  try {
    await session.send('Emulation.setTouchEmulationEnabled', {enabled: true, maxTouchPoints: 1});
    await session.send('Input.synthesizeTapGesture', {
      ...inputPoint(link, 15),
      gestureSourceType: 'touch'
    });
    expect(cardTouches.mock.lastCall?.[0]).toMatchObject({pointerType: 'touch', isTrusted: true});
    await expect.poll(() => location.hash).toBe('#hero-touch-navigation');
    expect(clicks).toHaveBeenCalledOnce();
    expect(clicks.mock.lastCall?.[0].isTrusted).toBe(true);
    expect(cardScene.setPointer).not.toHaveBeenCalledWith(expect.any(Array));

    viewport.scrollTop = 0;
    await session.send('Input.synthesizeScrollGesture', {
      ...inputPoint(hero, 72),
      yDistance: -85,
      gestureSourceType: 'touch',
      preventFling: true
    });
    await expect.poll(() => viewport.scrollTop).toBeGreaterThan(0);
    expect(touchTargets.mock.lastCall?.[0].pointerType).toBe('touch');
    expect(heroScene.setPointer).not.toHaveBeenCalled();
  } finally {
    heroPointer.destroy();
    cardPointer.destroy();
    viewport.remove();
    history.replaceState(history.state, '', originalUrl);
    await session.send('Emulation.setTouchEmulationEnabled', {enabled: false});
  }
});
