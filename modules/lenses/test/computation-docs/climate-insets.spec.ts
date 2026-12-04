// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture, type CommandEncoder, type Device, type RenderPass} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test, vi} from 'vitest';
import {getDemoTheme} from '../../../../website/src/gpu/demos/kit';
import type {OperationRunSpec, RunScene} from '../../../../website/src/gpu/runs/define-run';
import eofProjection from '../../../../website/src/gpu/runs/entries/raster-composites-climate/eof-projection';
import medoidComposite from '../../../../website/src/gpu/runs/entries/raster-composites-climate/medoid-composite';
import {
  createPanelData,
  getPanelLayers,
  uploadPanel,
  type PanelBuffers
} from '../../../../website/src/gpu/runs/entries/raster-composites-climate/support/panel';
import type {GpuSceneContext, GpuSceneInstance} from '../../../../website/src/gpu/types';
import {
  CASES,
  GRID,
  projectLegacyClimatePoint,
  RASTER_PROBES,
  WORLD
} from './climate-insets-reference';

type ClimateCase = (typeof CASES)[number];
type LegacyLayout = {scene: ClimateCase['scene']; fillOnly: boolean};

const cellCount = GRID.columns * GRID.rows;
const legacyLayouts = new WeakMap<GpuSceneContext, LegacyLayout>();

vi.mock(
  '../../../../website/src/gpu/runs/entries/raster-composites-climate/support/snapshots',
  async importOriginal => {
    const original =
      await importOriginal<
        typeof import('../../../../website/src/gpu/runs/entries/raster-composites-climate/support/snapshots')
      >();
    const snapshotCount = original.SNAPSHOT_COUNT;
    return {
      ...original,
      // Rank one: four zeros followed by a cancelling pair. EOF 1 carries the whole date-5 field.
      createSnapshotField: async () => ({
        ...GRID,
        cellCount,
        observations: Float32Array.from({length: cellCount * snapshotCount}, (_, index) => {
          const date = index % snapshotCount;
          const amplitude = (1 + Math.floor(index / snapshotCount)) / 16;
          return date === 4 ? -amplitude : date === 5 ? amplitude : 0;
        })
      })
    };
  }
);

vi.mock(
  '../../../../website/src/gpu/runs/entries/raster-composites-climate/support/hazy-scenes',
  async importOriginal => {
    const original =
      await importOriginal<
        typeof import('../../../../website/src/gpu/runs/entries/raster-composites-climate/support/hazy-scenes')
      >();
    const {BAND_COUNT, SCENE_COUNT} = original;
    return {
      ...original,
      // Two clear acquisitions, a hazy acquisition and a rejected cloud. The clear spectrum wins.
      createHazyScenes: async () => ({
        ...GRID,
        cellCount,
        ground: Float32Array.from(
          {length: cellCount * BAND_COUNT},
          (_, index) => (1 + Math.floor(index / BAND_COUNT) + 2 * (index % BAND_COUNT)) / 64
        ),
        fields: Float32Array.from(
          {length: cellCount * SCENE_COUNT},
          (_, index) => [0, 0, 0.7, 1][index % SCENE_COUNT] ?? 0
        ),
        noise: new Float32Array(cellCount * SCENE_COUNT * BAND_COUNT)
      })
    };
  }
);

vi.mock('../../../../website/src/gpu/runs/define-run', async importOriginal => {
  const original =
    await importOriginal<typeof import('../../../../website/src/gpu/runs/define-run')>();
  return {
    ...original,
    defineOperationRun<Inputs, Outputs, Extra>(
      spec: OperationRunSpec<Inputs, Outputs, Extra>
    ): RunScene {
      const candidate = original.defineOperationRun(spec);
      return Object.assign((context: GpuSceneContext) => {
        const legacy = legacyLayouts.get(context);
        if (!legacy) return candidate(context);
        return original.defineOperationRun(withLegacyLayout(spec, legacy))(context);
      }, candidate);
    }
  };
});

/** Keeps the same analysis and chart data while independently reinstating the old layer list. */
function withLegacyLayout<Inputs, Outputs, Extra>(
  spec: OperationRunSpec<Inputs, Outputs, Extra>,
  {scene, fillOnly}: LegacyLayout
): OperationRunSpec<Inputs, Outputs, Extra> {
  let backing: PanelBuffers;
  return {
    ...spec,
    build(builder, inputs, values) {
      const result = spec.build(builder, inputs, values);
      backing = uploadPanel(
        {
          ...builder,
          upload: (id, format, data) => builder.upload(`legacy-${id}`, format, data)
        },
        createPanelData(WORLD, scene.legacyFills)
      );
      return result;
    },
    draw(state) {
      const layers = typeof spec.draw === 'function' ? spec.draw(state) : spec.draw;
      const raster = layers.find(layer => layer.layer === 'raster' && !layer.panel);
      if (!raster) throw new Error('Missing full-view map for the legacy comparison');
      const [fill, frame] = getPanelLayers(backing, state.theme);
      if (fillOnly) return [raster, fill];
      const charts = layers.flatMap(layer => {
        if (layer.layer !== 'chart') return [];
        // EOF chart type pins its old side independently of the supplied panel and draw position.
        const rectangle =
          scene.name === 'EOF' && layer.kind === 'bars'
            ? scene.legacyPlots[1]
            : scene.legacyPlots[0];
        return [{...layer, panel: undefined, rectangle}];
      });
      return [raster, fill, frame, ...charts];
    }
  };
}

async function captureScene(
  device: Device,
  {view, scene}: ClimateCase,
  legacy?: LegacyLayout,
  drawFailure?: Error
) {
  const {width, height} = view;
  const owned: {destroy(): void}[] = [];
  const own = <Resource extends {destroy(): void}>(resource: Resource): Resource => {
    owned.push(resource);
    return resource;
  };
  try {
    const texture = own(
      device.createTexture({
        width,
        height,
        format: 'rgba8unorm',
        usage: Texture.RENDER_ATTACHMENT | Texture.COPY_SRC
      })
    );
    const framebuffer = own(
      device.createFramebuffer({
        width,
        height,
        colorAttachments: [texture],
        depthStencilAttachment: null
      })
    );
    const layout = texture.computeMemoryLayout({});
    const readback = own(
      device.createBuffer({
        byteLength: layout.byteLength,
        usage: Buffer.COPY_DST | Buffer.MAP_READ
      })
    );

    const canvasContext = device.getDefaultCanvasContext();
    const framebufferSize = vi
      .spyOn(canvasContext, 'getDrawingBufferSize')
      .mockReturnValue([width, height]);
    const submit = device.submit.bind(device);
    const capture: {encoder?: CommandEncoder; pass?: RenderPass} = {};
    const renderTarget = vi.spyOn(device, 'beginRenderPass').mockImplementation(props => {
      const encoder = device.createCommandEncoder({id: 'climate-inset-capture'});
      capture.encoder = encoder;
      const pass = encoder.beginRenderPass({...props, framebuffer});
      capture.pass = pass;
      if (drawFailure) {
        vi.spyOn(pass, 'setParameters').mockImplementationOnce(() => {
          throw drawFailure;
        });
      }
      return pass;
    });
    const frameSubmit = vi.spyOn(device, 'submit').mockImplementation(commandBuffer => {
      if (!commandBuffer && capture.encoder) {
        const {encoder} = capture;
        capture.encoder = undefined;
        submit(encoder.finish());
      } else {
        submit(commandBuffer);
      }
    });
    let instance: GpuSceneInstance | undefined;
    try {
      const context: GpuSceneContext = {
        device,
        canvas: document.createElement('canvas'),
        // The scene derives its world size from the starting aspect. Resize below exercises
        // horizontal or vertical letterboxing against the same original 2 × 1 world.
        width: 2 * height,
        height,
        theme: view.theme,
        reducedMotion: true,
        seed: 1,
        parameters:
          scene.name === 'EOF' ? {sliceCount: 6, mode: 0, date: 5} : {sliceCount: 4, haze: 1},
        pointerState: {
          initial: {position: [0.375, 0.5], isProbing: false},
          save() {}
        }
      };
      if (legacy) legacyLayouts.set(context, legacy);
      const loadScene = scene.name === 'EOF' ? eofProjection : medoidComposite;
      instance = await loadScene(context);
      instance.resize?.(width, height);
      instance.render(performance.now());
      texture.readBuffer({}, readback);
      const bytes = await readback.readAsync();
      return (pixelX: number, pixelY: number) => {
        const offset = Math.floor(pixelY) * layout.bytesPerRow + Math.floor(pixelX) * 4;
        return Array.from(bytes.subarray(offset, offset + 4));
      };
    } finally {
      // End a failed pass before destroying the offscreen attachments. Drop its partial commands
      // from the capture's encoder, which is separate from the shared device's default encoder.
      try {
        if (capture.pass && !capture.pass.destroyed) capture.pass.end();
      } finally {
        capture.encoder?.destroy();
        frameSubmit.mockRestore();
        renderTarget.mockRestore();
        framebufferSize.mockRestore();
        instance?.destroy();
      }
      if (drawFailure) expect(capture.pass?.destroyed).toBe(true);
    }
  } finally {
    for (const resource of owned.reverse()) resource.destroy();
  }
}

function pixelDifference(first: number[], second: number[]): number {
  if (first.length !== 4 || second.length !== 4) return Infinity;
  return Math.max(...first.map((channel, index) => Math.abs(channel - second[index])));
}

test.each(CASES)('$scene.name scene preserves inset pixels in the $view.name view', async entry => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {view, scene} = entry;
  const theme = getDemoTheme(view.theme);
  const candidate = await captureScene(device, entry);
  const legacy = await captureScene(device, entry, {scene, fillOnly: false});
  const fillOnly = await captureScene(device, entry, {scene, fillOnly: true});

  const project = (fractionX: number, fractionY: number) =>
    projectLegacyClimatePoint(view, fractionX * WORLD.width, fractionY * WORLD.height);

  for (const {
    position: [fractionX, fractionY],
    index,
    eofFill,
    medoidFill
  } of RASTER_PROBES) {
    const pixel = project(fractionX, fractionY);
    const covered = scene.name === 'EOF' ? eofFill : medoidFill;
    const ramp = scene.name === 'EOF' ? theme.diverging : theme.ramp;
    const rampFraction =
      scene.name === 'EOF' ? (1 + (index + 1) / cellCount) / 2 : (index + 7) / (64 * 0.3);
    const stop = Math.min(Math.floor(rampFraction * 5), 4);
    const fraction = rampFraction * 5 - stop;
    const expected = ramp[stop].map((channel, component) => {
      const base = Math.round(255 * (channel + fraction * (ramp[stop + 1][component] - channel)));
      return covered ? Math.round(0.88 * 255 * theme.background[component] + 0.12 * base) : base;
    });
    // The fill-only reference has no charts that could obscure a hand-indexed raster sample.
    expect(pixelDifference(fillOnly(...pixel), [...expected, 255])).toBeLessThanOrEqual(2);
    expect(pixelDifference(candidate(...pixel), legacy(...pixel))).toBeLessThanOrEqual(1);
  }

  for (const [left, , right, top] of scene.legacyFills) {
    const pixel = project((left + right) / 2, top);
    const framed = candidate(...pixel);
    expect(pixelDifference(framed, legacy(...pixel))).toBeLessThanOrEqual(1);
    expect(pixelDifference(framed, fillOnly(...pixel))).toBeGreaterThan(10);
  }

  if (scene.name === 'EOF') {
    // The horizontal zero portion of the temporal line and the tall first scree bar use
    // different colors. A panel swap or a lingering backing viewport removes these marks.
    const marks = [
      {plot: scene.legacyPlots[0], fractionX: 0.25, color: theme.ink},
      {plot: scene.legacyPlots[1], fractionX: 0.125, color: theme.categories[0]}
    ];
    for (const {
      plot: [left, bottom, right, top],
      fractionX,
      color
    } of marks) {
      const pixel = project(left + fractionX * (right - left), (bottom + top) / 2);
      const backing = fillOnly(...pixel);
      const expected = color.map((channel, component) =>
        Math.round(0.95 * 255 * channel + 0.05 * backing[component])
      );
      expect(pixelDifference(candidate(...pixel), [...expected, 255])).toBeLessThanOrEqual(2);
      expect(pixelDifference(candidate(...pixel), legacy(...pixel))).toBeLessThanOrEqual(1);
    }
  } else {
    // Compare the area occupied by the scatter and both lines, away from the plot outline.
    const [left, bottom, right, top] = scene.legacyPlots[0];
    const [pixelLeft, pixelTop] = project(left, top);
    const [pixelRight, pixelBottom] = project(right, bottom);
    let markedPixels = 0;
    let maximumDifference = 0;
    for (let row = Math.ceil(pixelTop) + 1; row < Math.floor(pixelBottom) - 1; row++) {
      for (let column = Math.ceil(pixelLeft) + 1; column < Math.floor(pixelRight) - 1; column++) {
        const pixel = candidate(column, row);
        maximumDifference = Math.max(
          maximumDifference,
          pixelDifference(pixel, legacy(column, row))
        );
        if (pixelDifference(pixel, fillOnly(column, row)) > 10) markedPixels++;
      }
    }
    expect(maximumDifference).toBeLessThanOrEqual(1);
    expect(markedPixels).toBeGreaterThan(10);
  }

  expect(candidate(0, 0)).toEqual(theme.background.map(channel => Math.round(255 * channel)));
});

test('a failed climate draw closes its offscreen pass before cleanup', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const error = new Error('injected climate draw failure');
  await expect(captureScene(device, CASES[0], undefined, error)).rejects.toBe(error);
});
