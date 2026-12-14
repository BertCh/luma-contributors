// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import KDBush from 'kdbush';
import * as React from 'react';
import {acquireSharedDevice} from '../workspace/processing/gpu/device';
import type {getRelationship} from './relationship';

type Points = ReturnType<typeof getRelationship>['points'];
export type RelationshipView = {
  points: Points;
  colors: readonly string[];
  opacity: number;
  padding: number;
};

const PADDING = 7;
const HIT_RADIUS = 6.5;

/** Match SVG paint order and the 3.5px radius plus half the transparent 6px stroke.
 * The input pairs are already on the host, so a pointer move needs no GPU readback. */
export function createRelationshipPicker(points: Points) {
  const index = new KDBush(points.length);
  for (const point of points) index.add(point.horizontal, 1 - point.vertical);
  index.finish();
  return (bounds: DOMRect, clientX: number, clientY: number) => {
    const {width, height} = bounds;
    if (!(width > 0 && height > 0)) return undefined;
    const horizontal = clientX - bounds.left;
    const vertical = clientY - bounds.top;
    const candidates = index.range(
      (horizontal - HIT_RADIUS) / width,
      (vertical - HIT_RADIUS) / height,
      (horizontal + HIT_RADIUS) / width,
      (vertical + HIT_RADIUS) / height
    );
    let picked: number | undefined;
    for (const offset of candidates) {
      if (picked !== undefined && offset <= picked) continue;
      const point = points[offset];
      const distanceX = point.horizontal * width - horizontal;
      const distanceY = (1 - point.vertical) * height - vertical;
      if (distanceX ** 2 + distanceY ** 2 <= HIT_RADIUS ** 2) picked = offset;
    }
    return picked;
  };
}

function drawFallback(canvas: HTMLCanvasElement, view: RelationshipView) {
  const context = canvas.getContext('2d');
  if (!context) return;
  const {width, height} = canvas.getBoundingClientRect();
  if (width <= 2 * PADDING || height <= 2 * PADDING) return;
  canvas.width = Math.round(width * window.devicePixelRatio);
  canvas.height = Math.round(height * window.devicePixelRatio);
  context.scale(canvas.width / width, canvas.height / height);
  context.globalAlpha = view.opacity;
  for (const point of view.points) {
    context.fillStyle = view.colors[point.index] || 'black';
    context.beginPath();
    context.arc(
      PADDING + point.horizontal * (width - 2 * PADDING),
      PADDING + (1 - point.vertical) * (height - 2 * PADDING),
      3.5,
      0,
      2 * Math.PI
    );
    context.fill();
  }
}

// A long-lived shared device must not retain an unmounted chart through its loss promise.
function watchLoss(lost: Promise<unknown>, callback: (() => void) | undefined) {
  void lost.then(() => callback?.());
  return () => {
    callback = undefined;
  };
}

export const RelationshipCanvas = React.memo(function RelationshipCanvas({
  points,
  colors,
  opacity,
  height
}: Omit<RelationshipView, 'padding'> & {height: number}) {
  const canvas = React.useRef<HTMLCanvasElement>(null);
  const [fallback, setFallback] = React.useState(false);
  const renderer = React.useRef<{
    draw: (view: RelationshipView) => void;
    destroy: () => void;
  } | null>(null);
  const redraw = React.useEffectEvent(() => {
    const view = {points, colors, opacity, padding: PADDING};
    if (fallback) {
      if (canvas.current) drawFallback(canvas.current, view);
      return;
    }
    try {
      renderer.current?.draw(view);
    } catch {
      setFallback(true);
    }
  });

  React.useLayoutEffect(() => {
    const target = canvas.current!;
    const controller = new AbortController();
    let lease: Awaited<ReturnType<typeof acquireSharedDevice>> | undefined;
    let unsubscribeLoss: (() => void) | undefined;
    let activeRenderer: typeof renderer.current = null;
    let frame = 0;
    function schedule() {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => redraw());
    }
    function withdraw() {
      renderer.current = null;
      setFallback(true);
    }
    const observer = new ResizeObserver(schedule);
    let resolution = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    function updateResolution() {
      resolution.removeEventListener('change', updateResolution);
      resolution = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
      resolution.addEventListener('change', updateResolution);
      schedule();
    }
    resolution.addEventListener('change', updateResolution);
    async function start() {
      const acquired = await acquireSharedDevice(controller.signal);
      if (controller.signal.aborted) {
        acquired.release();
        return;
      }
      lease = acquired;
      acquired.signal?.throwIfAborted();
      acquired.signal?.addEventListener('abort', withdraw, {once: true, signal: controller.signal});
      const {createRelationshipRenderer} = await import('./relationship-renderer');
      if (controller.signal.aborted) return;
      acquired.signal?.throwIfAborted();
      activeRenderer = createRelationshipRenderer(acquired.device, target);
      renderer.current = activeRenderer;
      unsubscribeLoss = watchLoss(acquired.device.lost, withdraw);
      // Register after the GPU surface, so its first size notification precedes our draw.
      observer.observe(target);
    }
    if (fallback) observer.observe(target);
    else {
      void start().catch(() => {
        if (!controller.signal.aborted) setFallback(true);
      });
    }
    return () => {
      controller.abort();
      observer.disconnect();
      cancelAnimationFrame(frame);
      resolution.removeEventListener('change', updateResolution);
      unsubscribeLoss?.();
      renderer.current = null;
      try {
        activeRenderer?.destroy();
      } finally {
        lease?.release();
      }
    };
  }, [fallback]);
  React.useLayoutEffect(() => redraw(), [points, colors, opacity, fallback]);

  return (
    <foreignObject
      x={-PADDING}
      y={-PADDING}
      width="100%"
      height={height + 2 * PADDING}
      style={{overflow: 'visible'}}
      aria-hidden="true"
      pointerEvents="none"
    >
      <canvas
        key={fallback ? 'canvas' : 'webgpu'}
        ref={canvas}
        data-relationship-renderer={fallback ? 'canvas' : 'webgpu'}
        style={{
          display: 'block',
          width: `calc(100% + ${2 * PADDING}px)`,
          height: height + 2 * PADDING
        }}
      />
    </foreignObject>
  );
});
