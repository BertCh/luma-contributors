// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire, registerHooks} from 'node:module';
import {fileURLToPath} from 'node:url';
import {DirectionalLight, LightingEffect, PostProcessEffect} from '@deck.gl/core';
import type {EffectDefinition} from '@luma.gl/engine';
import {
  hueSaturation,
  hueSaturationEffect,
  triangleBlur,
  triangleBlurEffect
} from '@luma.gl/engine/effects';
import {expect, onTestFinished, test} from 'vitest';
import {
  createKeplerWebGPUEffectsPipeline,
  installKeplerEffectMetadata
} from '../../../examples/deck/kepler-compute/src/effects-webgpu-policy';
import {keplerDistanceFogEffect} from '../../../examples/deck/kepler-compute/src/effects-wgsl-fog-passes';
import {WgslFogEffect} from '../../../examples/deck/kepler-compute/src/effects-wgsl-effects';

test('the host preserves definition-backed fog and replaces Kepler legacy fog in place', () => {
  const messages: string[] = [];
  const {filter} = createKeplerWebGPUEffectsPipeline(message => messages.push(message));
  const definitionFog = new PostProcessEffect(keplerDistanceFogEffect);
  // Even the legacy ID must not route a definition-backed effect to the name-based replacer.
  definitionFog.id = 'distance-fog-effect';
  const legacyFog = {
    id: 'surface-fog-effect',
    module: {name: 'surfaceFog', fs: 'void main() {}'},
    props: {density: 0.7}
  };
  const [first, second] = filter([definitionFog, legacyFog]);
  expect(first).toBe(definitionFog);
  expect(second).toBeInstanceOf(WgslFogEffect);
  expect(second).toMatchObject({kind: 'surface', props: {density: 0.7}});
  expect(filter([definitionFog, legacyFog])[1]).toBe(second);
  expect(messages).toEqual([]);
});

test('the host requires WGSL on shared passes and on a fragment fallback', () => {
  const messages: string[] = [];
  const {filter} = createKeplerWebGPUEffectsPipeline(message => messages.push(message));
  const glslModule = {name: 'glsl', fs: 'void main() {}'};
  const glslEffect = new PostProcessEffect({
    name: 'unsupported-image',
    passes: [...hueSaturationEffect.passes, {kind: 'sample', module: glslModule}]
  });
  const fallbackEffect = new PostProcessEffect({
    ...hueSaturationEffect,
    name: 'unsupported-fallback',
    initialPasses: {fragment: [{kind: 'filter', module: glslModule}]}
  });
  const missingSource = new PostProcessEffect({
    name: 'missing-source',
    passes: [{kind: 'filter', module: {name: 'empty', source: ' '}}]
  });
  const validEffect = new PostProcessEffect(hueSaturationEffect);
  expect(filter([glslEffect, validEffect, fallbackEffect, missingSource])).toEqual([validEffect]);
  expect(messages).toEqual([
    expect.stringMatching(/unsupported-image-pass.*GLSL-only/),
    expect.stringMatching(/unsupported-fallback-pass.*GLSL-only/),
    expect.stringMatching(/missing-source-pass.*no WGSL source/)
  ]);
});

test('the host keeps the shadow-map replacement and its screen-space fallback', () => {
  const messages: string[] = [];
  const {filter} = createKeplerWebGPUEffectsPipeline(message => messages.push(message));
  class CustomDeckLightingEffect {
    id = 'light-and-shadow';
    directionalLights = [new DirectionalLight({_shadow: true})];
  }
  const legacyLighting = new CustomDeckLightingEffect();
  const [lighting, fallback] = filter([legacyLighting]);
  expect(lighting).toBeInstanceOf(LightingEffect);
  expect(fallback).toBeInstanceOf(WgslFogEffect);
  expect(fallback).toMatchObject({kind: 'shadow', shadowMapEffect: lighting});
  expect(filter([legacyLighting])).toEqual([lighting, fallback]);
  expect(messages).toEqual([]);
});

test('the host rejects unknown legacy shader passes in both Deck shapes', () => {
  const messages: string[] = [];
  const {filter} = createKeplerWebGPUEffectsPipeline(message => messages.push(message));
  const shader = {name: 'custom-image', source: 'fn sample() {}', passes: [{sampler: true}]};
  const legacyDeckEffect = {id: 'legacy-module', module: shader};
  const alphaDeckEffect = new PostProcessEffect(shader as unknown as EffectDefinition);
  expect(filter([legacyDeckEffect, alphaDeckEffect])).toEqual([]);
  expect(messages).toEqual([
    expect.stringMatching(/legacy-module.*legacy shader pass/),
    expect.stringMatching(/custom-image-pass.*legacy shader pass/)
  ]);
});

test('the installed Kepler factory keeps defaults and live edits through the WebGPU adapter', () => {
  // The Node project does not run the example's Vite aliases and dependency deduplication.
  // Apply those resolutions to Kepler's installed CommonJS factory for this test.
  const aliases = new Map([
    ['@deck.gl/core', fileURLToPath(import.meta.resolve('@deck.gl/core'))],
    ['@luma.gl/effects', fileURLToPath(import.meta.resolve('@luma.gl/engine/effects'))],
    ['@luma.gl/shadertools', fileURLToPath(import.meta.resolve('@luma.gl/shaders'))],
    ['@math.gl/core', fileURLToPath(import.meta.resolve('@math.gl/core/matrix'))]
  ]);
  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      return nextResolve(aliases.get(specifier) ?? specifier, context);
    }
  });
  let createEffect: typeof import('@kepler.gl/effects').createEffect;
  try {
    ({createEffect} = createRequire(import.meta.url)('@kepler.gl/effects'));
  } finally {
    hooks.deregister();
  }

  const prototype = PostProcessEffect.prototype;
  if (!Object.hasOwn(prototype, 'module')) {
    onTestFinished(() => {
      Reflect.deleteProperty(prototype, 'module');
    });
  }
  installKeplerEffectMetadata();
  const hueEffect = createEffect({type: 'hueSaturation', parameters: {hue: 0.3}});
  const blurEffect = createEffect({type: 'triangleBlur', parameters: {radius: 12}});
  expect(hueEffect.deckEffect.definition).toBe(hueSaturation);
  expect(hueEffect.deckEffect.module).toBe(hueSaturation);
  expect(blurEffect.deckEffect.module).toBe(triangleBlur);
  expect(hueEffect.parameters).toEqual({hue: 0.3, saturation: 0.25});
  expect(blurEffect.parameters).toEqual({radius: 12, delta: [1, 0]});

  const messages: string[] = [];
  const {filter} = createKeplerWebGPUEffectsPipeline(message => messages.push(message));
  const [hue, blur] = filter<PostProcessEffect>([hueEffect.deckEffect, blurEffect.deckEffect]);
  expect(hue).toBeInstanceOf(PostProcessEffect);
  expect(hue.id).toBe(hueEffect.deckEffect.id);
  expect(hue.definition).toBe(hueSaturationEffect);
  expect(Reflect.get(hue, 'module')).toBeUndefined();
  expect(hue.props.uniforms).toEqual({hueSaturation: {hue: 0.3, saturation: 0.25}});
  expect(blur.definition).toBe(triangleBlurEffect);
  expect(blur.props.uniforms).toEqual({triangleBlur: {radius: 12}});
  expect(blur.definition.passes.map(pass => pass.uniforms?.['delta'])).toEqual([
    [1, 0],
    [0, 1]
  ]);

  hueEffect.setProps({parameters: {hue: -0.4, saturation: 0}});
  expect(filter([hueEffect.deckEffect])[0]).toBe(hue);
  expect(hue.props.uniforms).toEqual({hueSaturation: {hue: -0.4, saturation: 0}});
  expect(hueEffect.deckEffect.props).toEqual({hue: -0.4, saturation: 0});
  expect(messages).toEqual([]);
});
