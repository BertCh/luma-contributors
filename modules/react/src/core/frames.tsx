// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Effect, EffectContext, PreRenderOptions, Viewport} from '@deck.gl/core';
import {createEffectComponent} from '@deck.gl/react';
import type {CommandEncoder, Device} from '@luma.gl/core/api';
import * as React from 'react';
import {toError} from './resources';

/**
 * A single screen pass. Deck owns the encoder and can submit commands recorded before
 * a callback throws. Borrow it only for the synchronous callback.
 */
export type AnalysisFrame = Readonly<{
  device: Device;
  commandEncoder: CommandEncoder;
  viewport: Viewport;
  timeSeconds: number;
  deltaSeconds: number;
  frameIndex: number;
}>;

// Unlike a void return, undefined prevents passing async callbacks to the encoder.
export type AnalysisFrameCallback = (frame: AnalysisFrame) => undefined;

type FrameSubscriptions = Set<AnalysisFrameCallback>;
type FrameEffectProps = {subscriptions: FrameSubscriptions};

const FrameContext = React.createContext<FrameSubscriptions | null>(null);

/** @internal Deck retains this effect across React commits and calls setProps. */
export class AnalysisFrameEffect implements Effect {
  id = 'analysis-frames';
  readonly useInPicking = false;
  readonly order = 0;
  private context: EffectContext | null = null;
  private previousTime: number | null = null;
  private frameIndex = 0;

  constructor(public props: FrameEffectProps) {}

  setup(context: EffectContext) {
    this.context = context;
  }

  setProps(props: FrameEffectProps) {
    this.props = props;
  }

  preRender({pass, isPicking, viewports}: PreRenderOptions) {
    const viewport = viewports[0];
    const {subscriptions} = this.props;
    if (!this.context || pass !== 'screen' || isPicking || !viewport || !subscriptions.size) return;
    const {device, deck} = this.context;
    const timeSeconds = performance.now() / 1000;
    const frame: AnalysisFrame = {
      device,
      commandEncoder: device.commandEncoder,
      viewport,
      timeSeconds,
      deltaSeconds: Math.min(0.25, timeSeconds - (this.previousTime ?? timeSeconds)),
      frameIndex: this.frameIndex++
    };
    this.previousTime = timeSeconds;
    for (const encode of subscriptions) {
      try {
        encode(frame);
      } catch (error) {
        // A failing graph must not keep breaking the draw loop. Re-mount to retry.
        subscriptions.delete(encode);
        deck.props.onError?.(toError(error));
      }
    }
  }

  cleanup() {
    this.context = null;
    this.previousTime = null;
    this.frameIndex = 0;
  }
}

const FrameEffect = createEffectComponent(AnalysisFrameEffect);

/**
 * Mount inside DeckGL. Encodes on Deck's own screen draws, including camera changes.
 * Use AnalysisDeckGL's animate prop to request continuous draws.
 */
export function AnalysisFrames({children}: {children: React.ReactNode}) {
  const [subscriptions] = React.useState(() => new Set<AnalysisFrameCallback>());
  return (
    <FrameContext.Provider value={subscriptions}>
      <FrameEffect subscriptions={subscriptions} />
      {children}
    </FrameContext.Provider>
  );
}

/**
 * Encode synchronously before layers draw. Prepare and validate before recording commands
 * and close any pass you open, including when encoding throws. A failed callback is removed
 * and Deck may still submit commands it already recorded. Use a dedicated encoder and
 * submission when work needs isolated recording. Keep simulation state in refs or GPU
 * buffers and use one callback for stages that require a specific order.
 */
export function useAnalysisFrame(encode: AnalysisFrameCallback): void {
  const subscriptions = React.useContext(FrameContext);
  if (!subscriptions) throw new Error('useAnalysisFrame requires an AnalysisFrames parent');
  const callback = React.useRef(encode);
  React.useLayoutEffect(() => {
    callback.current = encode;
  }, [encode]);
  React.useLayoutEffect(() => {
    const dispatch: AnalysisFrameCallback = frame => callback.current(frame);
    subscriptions.add(dispatch);
    return () => {
      subscriptions.delete(dispatch);
    };
  }, [subscriptions]);
}
