// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type EffectContext, type PreRenderOptions, Viewport} from '@deck.gl/core';
import {expect, test, vi} from 'vitest';
import {AnalysisFrameEffect, type AnalysisFrame} from '../src/core/frames';

const screen: PreRenderOptions = {
  pass: 'screen',
  layers: [],
  viewports: [new Viewport({id: 'map'})]
};

function createContext() {
  const onError = vi.fn();
  const commandEncoder = {};
  const context = {deck: {props: {onError}}, device: {commandEncoder}} as unknown as EffectContext;
  return {context, onError, commandEncoder};
}

test('frame callbacks borrow the current Deck encoder once per screen pass', () => {
  const {context, commandEncoder} = createContext();
  const frames: AnalysisFrame[] = [];
  const receive = (frame: AnalysisFrame): undefined => {
    frames.push(frame);
  };
  const subscriptions = new Set([receive]);
  const effect = new AnalysisFrameEffect({subscriptions});
  effect.setup(context);
  effect.preRender({...screen, isPicking: true});
  effect.preRender({...screen, pass: 'shadow'});
  effect.preRender({...screen, viewports: []});
  effect.preRender(screen);
  expect(frames).toHaveLength(1);
  expect(frames[0].commandEncoder).toBe(commandEncoder);
  expect(frames[0].viewport).toBe(screen.viewports[0]);
  expect(frames[0].deltaSeconds).toBe(0);
  expect(frames[0].frameIndex).toBe(0);

  const next = createContext();
  effect.cleanup();
  effect.preRender(screen);
  effect.setup(next.context);
  effect.preRender(screen);
  subscriptions.delete(receive);
  effect.preRender(screen);
  expect(frames).toHaveLength(2);
  expect(frames[1].commandEncoder).toBe(next.commandEncoder);
  expect(frames[1].frameIndex).toBe(0);
});

test('a failed encoder is retired without stopping other callbacks', () => {
  const {context, onError} = createContext();
  const frames: number[] = [];
  const failure = new Error('invalid graph');
  const effect = new AnalysisFrameEffect({subscriptions: new Set()});
  effect.setup(context);
  effect.setProps({
    subscriptions: new Set([
      () => {
        throw failure;
      },
      (frame: AnalysisFrame): undefined => {
        frames.push(frame.frameIndex);
      }
    ])
  });
  effect.preRender(screen);
  effect.preRender(screen);
  expect(onError).toHaveBeenCalledExactlyOnceWith(failure);
  expect(frames).toEqual([0, 1]);
});

test('reports a non-stringifiable failure and continues after a command was recorded', () => {
  const {context, onError} = createContext();
  const commands: string[] = [];
  const thrown: unknown = Object.create(null);
  const effect = new AnalysisFrameEffect({
    subscriptions: new Set([
      () => {
        commands.push('write before failure');
        throw thrown;
      },
      ({frameIndex}: AnalysisFrame): undefined => {
        commands.push(`draw preparation ${frameIndex}`);
      }
    ])
  });
  effect.setup(context);
  effect.preRender(screen);
  effect.preRender(screen);
  expect(commands).toEqual(['write before failure', 'draw preparation 0', 'draw preparation 1']);
  expect(onError).toHaveBeenCalledOnce();
  expect(onError.mock.calls[0][0]).toBeInstanceOf(Error);
  expect(onError.mock.calls[0][0].cause).toBe(thrown);
});
