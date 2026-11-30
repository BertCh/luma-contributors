// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getShaderAssembler} from '@deck.gl/core';
import {PathLayer} from '@deck.gl/layers';
import {PathStyleExtension} from '@deck.gl/extensions';
import {
  mergeShaderPluginModules,
  resolveShaderPlugins,
  type WGSLShaderAssembler
} from '@luma.gl/shaders';
import {Call, WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {expect, test} from 'vitest';
import {ResidentEditorPickingExtension} from '../../../examples/deck/kepler-compute/src/resident-editor-picking-extension';

function assembleEditorStroke(adapted: boolean) {
  const assembler = getShaderAssembler('wgsl') as WGSLShaderAssembler;
  const layer = {
    id: 'kepler_editor_layer-geojson-polygons-stroke',
    props: {
      extensions: [
        new PathStyleExtension({dash: true}),
        ...(adapted ? [new ResidentEditorPickingExtension()] : [])
      ]
    },
    state: {pathTesselator: {}},
    context: {
      device: {type: 'webgpu'},
      viewport: {projectionMode: 1},
      defaultShaderModules: [],
      defaultShaderPlugins: [],
      shaderAssembler: assembler
    }
  };
  const shaders = PathLayer.prototype.getShaders.call(layer as unknown as PathLayer);
  const plugins = resolveShaderPlugins(shaders.plugins, 'wgsl');
  return assembler.assembleWGSLShader({
    ...shaders,
    modules: mergeShaderPluginModules(shaders.modules, plugins.modules),
    defines: {...shaders.defines, ...plugins.defines},
    pluginInjectionTargets: plugins.injectionTargets,
    pluginInjections: plugins.injections,
    pluginVertexInputs: plugins.vertexInputs,
    pluginInterStageVariables: plugins.interStageVariables,
    vertexEntryPoint: 'vertexMain',
    fragmentEntryPoint: 'fragmentMain',
    platformInfo: {
      type: 'webgpu',
      shaderLanguage: 'wgsl',
      shaderLanguageVersion: 300,
      gpu: 'apple',
      features: new Set()
    }
  });
}

test('editor stroke retains native feature ID transport and shader bindings', () => {
  const native = assembleEditorStroke(false);
  const editor = assembleEditorStroke(true);
  const reflection = new WgslReflect(editor.source);
  expect(reflection.entry.vertex.map(entry => entry.name)).toContain('vertexMain');
  expect(reflection.entry.fragment.map(entry => entry.name)).toContain('fragmentMain');
  expect(native.source).toContain('return vec4<f32>(varyings.pathPickingColor, 1.0)');
  expect(editor.source).toContain('@interpolate(flat) pathPickingColor');
  expect(editor.source).toContain('varyings.pathPickingColor = geometry.pickingColor');
  expect(editor.source).toContain('geometry.pickingColor = picking_getPickingColorFromIndex');
  expect(editor.bindingAssignments).toEqual(native.bindingAssignments);
});

test('editor picking extension leaves WebGL and unrelated primitive layers on their published path', () => {
  const extension = new ResidentEditorPickingExtension();
  for (const layer of [
    {
      id: 'kepler_editor_layer-geojson-polygons-stroke',
      state: {pathTesselator: {}},
      context: {device: {type: 'webgl'}}
    },
    {id: 'ordinary-path', state: {pathTesselator: {}}, context: {device: {type: 'webgpu'}}},
    {
      id: 'kepler_editor_layer-geojson-polygons-fill',
      state: {},
      context: {device: {type: 'webgpu'}}
    }
  ]) {
    expect(extension.getShaders.call(layer as never)).toBeNull();
  }
});

function runStrokeFragment({
  color = [0.2, 0.4, 0.6, 0.25],
  highlightColor = [1, 1, 0, 0.5],
  highlightedObjectColor = [8, 0, 0],
  pickingColor = [8 / 255, 0, 0],
  useByteColors = 1,
  isHighlightActive = 1,
  isActive = 0,
  isAttribute = 0
} = {}): number[] {
  const {source} = assembleEditorStroke(true);
  // Execute the assembled fragment's color and picking path with rasterizer inputs supplied
  // by the probe. The dash stage has already evaluated its derivatives at this point.
  const fragmentStart = source.indexOf('fn fragmentMain(');
  const fragment = source.slice(fragmentStart);
  const colorStart = fragment.indexOf('var color = varyings.vColor;');
  const colorOutput = fragment
    .slice(colorStart)
    .replaceAll('discard;', 'return vec4<f32>(-1.0);')
    // The interpreter requires the vector overload even when every channel uses the same factor.
    .replace('picking.highlightColor.rgb, ratio)', 'picking.highlightColor.rgb, vec3<f32>(ratio))');
  const shader = source
    .slice(0, source.lastIndexOf('@fragment', fragmentStart))
    .replaceAll(/@group\(\d+\)\s*@binding\(\d+\)\s*var<uniform>/g, 'var<private>');
  const probe = `${shader}
fn evaluateStroke(varyings: Varyings) -> vec4<f32> {
  ${colorOutput}
var<private> probeResult: vec4<f32>;
fn probe() {
  picking.isActive = ${isActive}.0;
  picking.isAttribute = ${isAttribute}.0;
  picking.isHighlightActive = ${isHighlightActive}.0;
  picking.useByteColors = ${useByteColors}.0;
  picking.highlightedObjectColor = vec3<f32>(${highlightedObjectColor.join(', ')});
  picking.highlightColor = vec4<f32>(${highlightColor.join(', ')});
  pathStyle_dashCoverage = 1.0;
  var varyings: Varyings;
  varyings.pathPickingColor = vec3<f32>(${pickingColor.join(', ')});
  varyings.position = vec4<f32>(0.0, 0.0, 0.25, 0.2);
  varyings.vPathPosition = vec2<f32>(0.0);
  varyings.vColor = vec4<f32>(${color.join(', ')});
  probeResult = evaluateStroke(varyings);
}`;
  const interpreter = new WgslExec(new WgslParser().parse(probe));
  interpreter.execute();
  interpreter.execStatement(new Call('probe', []), interpreter.context);
  return interpreter.getVariableValue('probeResult') as number[];
}

for (const useByteColors of [0, 1]) {
  test(`editor hover blends the matching stroke once (byte colors=${useByteColors})`, () => {
    const result = runStrokeFragment({
      useByteColors,
      highlightedObjectColor: [useByteColors ? 8 : 8 / 255, 0, 0]
    });
    // Half-opaque yellow over a quarter-opaque stroke, then native premultiplication.
    for (const [index, expected] of [0.525, 0.55, 0.075, 0.625].entries()) {
      expect(result[index]).toBeCloseTo(expected, 6);
    }
  });
}

test('editor hover leaves unmatched strokes and inactive highlights unchanged', () => {
  for (const options of [{highlightedObjectColor: [9, 0, 0]}, {isHighlightActive: 0}]) {
    const result = runStrokeFragment(options);
    for (const [index, expected] of [0.05, 0.1, 0.15, 0.25].entries()) {
      expect(result[index]).toBeCloseTo(expected, 6);
    }
  }
});

test('editor hover keeps zero-alpha highlight blending finite', () => {
  expect(runStrokeFragment({color: [0, 0, 0, 0], highlightColor: [1, 1, 0, 0]})).toEqual([
    0, 0, 0, 0
  ]);
});

test('editor picking preserves IDs and returns Deck unprojection depth in the attribute pass', () => {
  const identity = runStrokeFragment({isActive: 1});
  expect(identity[0]).toBeCloseTo(8 / 255, 6);
  expect(identity.slice(1)).toEqual([0, 0, 1]);
  expect(runStrokeFragment({isActive: 1, isAttribute: 1})).toEqual([-0.5, 0, 0, 1]);
});

test.each([0, 1])('editor pass %i discards invalid IDs', isAttribute => {
  expect(runStrokeFragment({isActive: 1, isAttribute, pickingColor: [0, 0, 0]})).toEqual([
    -1, -1, -1, -1
  ]);
});

test('native dash gap discard runs before either editor picking payload is returned', () => {
  const {source} = assembleEditorStroke(true);
  expect(source).toMatch(/if \(pathStyle_discardDash \|\| coverage <= 0.0\) \{ discard; \}/);
  const fragment = source.slice(source.indexOf('fn fragmentMain('));
  expect(fragment).toMatch(
    /DECKGL_PATH_STYLE_COLOR\([^;]+;\s*if \(picking.isActive > 0.5\) \{\s*if \(!picking_isColorValid/
  );
});
