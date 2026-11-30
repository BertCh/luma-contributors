// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PostProcessEffect} from '@deck.gl/core';
import type {EffectDefinition} from '@luma.gl/engine';
import * as imageEffects from '@luma.gl/engine/effects';
import {makeWgslEffectReplacer, WgslFogEffect} from './effects-wgsl-effects';

export type EffectLike = {
  id?: string;
  definition?: unknown;
  module?: {name?: string; source?: unknown; fs?: unknown; vs?: unknown};
  props?: unknown;
  directionalLights?: {shadow?: boolean}[];
  constructor: {name: string};
};

export type DisabledEffect = {id: string; reason: string};

const GLSL_ONLY_REASON =
  'GLSL-only shader pass; no WGSL implementation exists, so it is disabled on the WebGPU host.';
const NO_WGSL_REASON = 'An effect pass has no WGSL source for WebGPU.';
const LEGACY_PASS_REASON = 'This legacy shader pass has no WebGPU effect definition adapter.';
const INVALID_DEFINITION_REASON = 'Invalid effect definition for the WebGPU renderer.';
const SHADOW_REASON =
  "Kepler's GLSL shadow module cannot compile on WebGPU; it is replaced by the WGSL shadow map effect, so only an unreplaced instance is disabled.";

type ImageShader = {
  name: string;
  propTypes?: Record<string, unknown>;
};

type ImageEffect = {shader: ImageShader; definition: EffectDefinition};

// The Vite alias resolves Kepler's legacy constructor inputs to these exact shader objects.
const IMAGE_EFFECT_PAIRS: [ImageShader, EffectDefinition][] = [
  [imageEffects.brightnessContrast, imageEffects.brightnessContrastEffect],
  [imageEffects.colorHalftone, imageEffects.colorHalftoneEffect],
  [imageEffects.dotScreen, imageEffects.dotScreenEffect],
  [imageEffects.edgeWork, imageEffects.edgeWorkEffect],
  [imageEffects.hexagonalPixelate, imageEffects.hexagonalPixelateEffect],
  [imageEffects.hueSaturation, imageEffects.hueSaturationEffect],
  [imageEffects.ink, imageEffects.inkEffect],
  [imageEffects.magnify, imageEffects.magnifyEffect],
  [imageEffects.noise, imageEffects.noiseEffect],
  [imageEffects.sepia, imageEffects.sepiaEffect],
  [imageEffects.tiltShift, imageEffects.tiltShiftEffect],
  [imageEffects.triangleBlur, imageEffects.triangleBlurEffect],
  [imageEffects.vibrance, imageEffects.vibranceEffect],
  [imageEffects.vignette, imageEffects.vignetteEffect],
  [imageEffects.zoomBlur, imageEffects.zoomBlurEffect]
];
const IMAGE_EFFECTS = new Map<unknown, ImageEffect>(
  IMAGE_EFFECT_PAIRS.map(([shader, definition]) => [shader, {shader, definition}])
);

/** Exposes metadata used by Kepler to initialize and configure its known legacy image effects. */
export function installKeplerEffectMetadata(): void {
  const prototype = PostProcessEffect.prototype;
  if (Object.hasOwn(prototype, 'module')) return;
  Object.defineProperty(prototype, 'module', {
    configurable: true,
    get(this: PostProcessEffect) {
      return IMAGE_EFFECTS.get(this.definition)?.shader;
    }
  });
}

function getDefinitionDisabledReason(definition: unknown): string | null {
  const {passes, initialPasses} = (definition ?? {}) as Partial<EffectDefinition>;
  if (!Array.isArray(passes) || (initialPasses && !Array.isArray(initialPasses.fragment))) {
    return INVALID_DEFINITION_REASON;
  }
  // A device that cannot use the optional compute stage still needs the fragment fallback.
  for (const pass of [...(initialPasses?.fragment ?? []), ...passes]) {
    if (pass?.kind !== 'fullscreen' && pass?.kind !== 'filter' && pass?.kind !== 'sample') {
      return pass && typeof pass === 'object' && !('kind' in pass)
        ? LEGACY_PASS_REASON
        : INVALID_DEFINITION_REASON;
    }
    const module = pass.kind === 'fullscreen' ? pass.shaderPass : pass.module;
    if (!module || typeof module.name !== 'string') return INVALID_DEFINITION_REASON;
    if (typeof module.source !== 'string' || !module.source.trim()) {
      return module.fs || module.vs ? GLSL_ONLY_REASON : NO_WGSL_REASON;
    }
  }
  return null;
}

/** Returns a reason when the effect cannot run on WebGPU, otherwise null. */
export function getEffectDisabledReason(effect: EffectLike): string | null {
  const name = effect.constructor?.name ?? '';
  if (
    name === 'CustomDeckLightingEffect' ||
    effect.directionalLights?.some(light => light?.shadow)
  ) {
    return SHADOW_REASON;
  }
  if (effect.definition !== undefined) {
    return getDefinitionDisabledReason(effect.definition);
  }
  if (effect instanceof WgslFogEffect) return null;
  const module = effect.module;
  if (module && typeof module.source !== 'string' && (module.fs || module.vs)) {
    return GLSL_ONLY_REASON;
  }
  if (module) return LEGACY_PASS_REASON;
  if (/DistanceFog|SurfaceFog/.test(name) || /fog/i.test(effect.id ?? '')) {
    return GLSL_ONLY_REASON;
  }
  return null;
}

/** Splits effects into those safe to render and those disabled with a reason. */
export function selectWebGPUEffects<EffectT extends EffectLike>(
  effects: readonly EffectT[]
): {effects: EffectT[]; disabled: DisabledEffect[]} {
  const enabled: EffectT[] = [];
  const disabled: DisabledEffect[] = [];
  for (const effect of effects) {
    const reason = effect ? getEffectDisabledReason(effect) : null;
    if (reason) disabled.push({id: effect.id ?? effect.constructor.name, reason});
    else if (effect) enabled.push(effect);
  }
  return {effects: enabled, disabled};
}

/**
 * Filters Kepler effects for the WebGPU host and reports each newly disabled effect once.
 * Report callbacks receive the user-visible message; repeats for the same id and reason are
 * suppressed until the effect is re-enabled or removed.
 */
export function createEffectsFilter(
  report: (message: string) => void
): <EffectT extends EffectLike>(effects: unknown) => EffectT[] {
  const reported = new Map<string, string>();
  return <EffectT extends EffectLike>(effects: unknown): EffectT[] => {
    const input = Array.isArray(effects) ? (effects as EffectT[]) : [];
    const result = selectWebGPUEffects(input);
    const present = new Set<string>();
    for (const {id, reason} of result.disabled) {
      present.add(id);
      if (reported.get(id) !== reason) {
        reported.set(id, reason);
        report(`Effect "${id}" is disabled: ${reason}`);
      }
    }
    for (const id of [...reported.keys()]) if (!present.has(id)) reported.delete(id);
    return result.effects;
  };
}

/** Adapts Kepler's image effects and applies the host's fog, lighting and WebGPU policy. */
export function createKeplerWebGPUEffectsPipeline(report: (message: string) => void): {
  filter: <EffectT>(effects: unknown) => EffectT[];
  replacer: ReturnType<typeof makeWgslEffectReplacer>;
} {
  const replacer = makeWgslEffectReplacer(report);
  const filterRemaining = createEffectsFilter(report);
  const imageReplacements = new WeakMap<EffectLike, PostProcessEffect>();

  const filter = <EffectT>(effects: unknown): EffectT[] => {
    const input: (EffectLike | null)[] = Array.isArray(effects) ? effects : [];
    const candidates = input.flatMap((effect): EffectLike[] => {
      if (!effect) return [];

      const imageEffect = IMAGE_EFFECTS.get(effect.definition ?? effect.module);
      if (imageEffect) {
        const {shader, definition} = imageEffect;
        let replacement = imageReplacements.get(effect);
        if (!replacement) {
          replacement = new PostProcessEffect(definition);
          replacement.id = effect.id ?? replacement.id;
          imageReplacements.set(effect, replacement);
        }
        // Kepler also stores defaults for private uniforms. The effect definition owns those
        // values per pass (for example, triangleBlur.delta differs for the two draws).
        const uniforms = Object.fromEntries(
          Object.entries(effect.props ?? {}).filter(([name]) => {
            const property = shader.propTypes?.[name];
            const isPrivate =
              typeof property === 'object' && property && 'private' in property && property.private;
            return property !== undefined && !isPrivate;
          })
        );
        replacement.setProps({uniforms: {[shader.name]: uniforms}});
        return [replacement];
      }

      // The name-based replacer is for Kepler's legacy fog and lighting, where no definition exists.
      const replacement = effect.definition === undefined ? replacer.replace(effect) : null;
      if (!replacement) return [effect];
      const shadow = replacer.replaceShadow(effect);
      return shadow ? [replacement, shadow] : [replacement];
    });
    return filterRemaining(candidates) as EffectT[];
  };
  return {filter, replacer};
}
