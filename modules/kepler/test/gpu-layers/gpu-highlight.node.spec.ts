// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {picking as deckPicking} from '@deck.gl/core';
import {ShaderInputs} from '@luma.gl/engine';
import {picking as lumaPicking} from '@luma.gl/shaders';
import {describe, expect, it} from 'vitest';
import {Call, WgslExec, WgslParser} from 'wgsl_reflect';
import {applyGPUBrushingToShader} from '../../../../examples/deck/kepler-compute/gpu-layers/layers/gpu-brushing';
import {GPU_ARROW_HEAD_SHADER} from '../../../../examples/deck/kepler-compute/gpu-layers/layers/gpu-arrow-head-layer';
import {
  GPU_HIGHLIGHT_RANGE_WGSL,
  GPU_HIGHLIGHT_WGSL,
  gpuHighlightRange,
  setGPUHighlightRangeProps
} from '../../../../examples/deck/kepler-compute/gpu-layers/layers/gpu-highlight';
import {getAggregationHighlightProps} from '../../../../examples/deck/kepler-compute/src/aggregation-hover';

const HIGHLIGHTED_LAYER_FILES = [
  'gpu-line-layer',
  'gpu-arc-layer',
  'gpu-path-layer',
  'gpu-solid-polygon-layer',
  'gpu-scatterplot-layer',
  'gpu-mesh-column-layer',
  'gpu-arrow-head-layer'
];

const RANGE_LAYER_FILES = ['gpu-path-layer', 'gpu-solid-polygon-layer', 'gpu-scatterplot-layer'];

const HIGHLIGHT_COLOR_BYTES = [255, 128, 0, 128];
const PICKED_OBJECT_COLOR_BYTES = [255, 128, 0];
const HIGHLIGHT_COLOR = [1, 0.5019607843137255, 0, 0.5019607843137255];
const PICKED_ROW = 33022; // [255, 128, 0] encodes row + 1.
const BASE_COLOR = [0.2, 0.4, 0.6, 0.25];
// Straight-alpha orange over the translucent base, using the original byte alpha of 128.
const BLENDED_COLOR = [0.841001565, 0.481696278, 0.119248826, 0.626470588];

function getPickingUniforms(
  pickingModule: typeof deckPicking,
  highlightColor = HIGHLIGHT_COLOR_BYTES,
  normalizedHighlightColor = false
) {
  const shaderInputs = new ShaderInputs({picking: pickingModule});
  shaderInputs.setProps({
    picking: {
      highlightColor,
      highlightedObjectColor: PICKED_OBJECT_COLOR_BYTES,
      normalizedHighlightColor
    }
  });
  return shaderInputs.moduleUniforms['picking'];
}

function runHighlight(row: number, range: readonly [number, number] | null = null): number[] {
  const uniforms = getPickingUniforms(deckPicking);
  // Supply the real uniform values through private variables for the CPU WGSL interpreter.
  const source = `
${deckPicking.source}
${gpuHighlightRange.source}
${GPU_HIGHLIGHT_RANGE_WGSL}
var<private> result: vec4<f32>;
fn probe() {
  picking.useByteColors = ${Number(uniforms['useByteColors'])}.0;
  picking.isHighlightActive = ${Number(uniforms['isHighlightActive'])}.0;
  picking.highlightedObjectColor = vec3<f32>(${uniforms['highlightedObjectColor']});
  picking.highlightColor = vec4<f32>(${uniforms['highlightColor']});
  highlightRange.enabled = ${range ? 1 : 0}.0;
  highlightRange.firstRow = ${range?.[0] ?? 0}.0;
  highlightRange.lastRow = ${range?.[1] ?? 0}.0;
  result = gpuHighlightRows(vec4<f32>(${BASE_COLOR}), picking_getPickingColorFromIndex(${row}u));
}
`.replaceAll('@group(0) @binding(auto) var<uniform>', 'var<private>');
  const interpreter = new WgslExec(new WgslParser().parse(source));
  interpreter.execute();
  interpreter.execStatement(new Call('probe', []), interpreter.context);
  return interpreter.getVariableValue('result') as number[];
}

describe('GPU hover highlight', () => {
  it('compares picking ids in the fragment stage using Deck picking uniforms', () => {
    expect(GPU_HIGHLIGHT_WGSL).toContain('picking.isHighlightActive');
    expect(GPU_HIGHLIGHT_WGSL).toContain('picking.highlightedObjectColor');
    expect(GPU_HIGHLIGHT_WGSL).toContain('picking.highlightColor');
  });

  it('sends normalized semantic RGBA and byte-encoded IDs to the shader', () => {
    const expectedUniforms = {
      useByteColors: true,
      highlightedObjectColor: PICKED_OBJECT_COLOR_BYTES,
      highlightColor: HIGHLIGHT_COLOR
    };
    expect(getPickingUniforms(lumaPicking)).toMatchObject(expectedUniforms);
    expect(getPickingUniforms(deckPicking)).toMatchObject(expectedUniforms);
    expect(getPickingUniforms(deckPicking, HIGHLIGHT_COLOR, true)).toMatchObject(expectedUniforms);
  });

  it('sends translucent white to the shader for extruded aggregation hover', () => {
    const {highlightColor} = getAggregationHighlightProps(true);
    expect(getPickingUniforms(deckPicking, highlightColor)).toHaveProperty(
      'highlightColor',
      [1, 1, 1, 0.23529411764705882]
    );
  });

  it('blends the picked ID with the normalized RGBA', () => {
    expect(runHighlight(PICKED_ROW)).toEqual(
      BLENDED_COLOR.map(component => expect.closeTo(component, 6))
    );
    expect(runHighlight(PICKED_ROW + 1)).toEqual(
      BASE_COLOR.map(component => expect.closeTo(component, 6))
    );
  });

  it('blends the same RGBA at both ends of an inclusive feature range', () => {
    const range = [PICKED_ROW + 1, PICKED_ROW + 2] as const;
    for (const row of range) {
      expect(runHighlight(row, range)).toEqual(
        BLENDED_COLOR.map(component => expect.closeTo(component, 6))
      );
    }
    expect(runHighlight(PICKED_ROW, range)).toEqual(
      BASE_COLOR.map(component => expect.closeTo(component, 6))
    );
  });

  it('is composed into every highlighted layer shader after the picking pass exit', () => {
    for (const name of HIGHLIGHTED_LAYER_FILES) {
      const source = readFileSync(
        new URL(
          `../../../../examples/deck/kepler-compute/gpu-layers/layers/${name}.ts`,
          import.meta.url
        ),
        'utf8'
      );
      const ranged = RANGE_LAYER_FILES.includes(name);
      expect(source, name).toContain(
        ranged ? '${GPU_HIGHLIGHT_RANGE_WGSL}' : '${GPU_HIGHLIGHT_WGSL}'
      );
      expect(source, name).toContain(ranged ? 'gpuHighlightRows(' : 'gpuHighlight(');
      if (ranged) expect(source, name).toContain('gpuHighlightRange');
    }
  });

  it('keeps arrowhead brushing on target endpoint semantics', () => {
    expect(GPU_ARROW_HEAD_SHADER).toContain('gpuHighlight(input.color, input.pickingColor)');
    const brushed = applyGPUBrushingToShader(
      GPU_ARROW_HEAD_SHADER,
      true,
      'brushing_arePointsInRange(sourcePositions, targetPositions)'
    );
    expect(brushed).toContain(
      'output.selected = select(0u, selectionMask, brushing_arePointsInRange(sourcePositions, targetPositions));'
    );
    expect(applyGPUBrushingToShader(GPU_ARROW_HEAD_SHADER, false, 'true')).toBe(
      GPU_ARROW_HEAD_SHADER
    );
  });

  it('defines every mesh shape with six vertices so one draw covers all shapes', () => {
    for (const shape of ['chevron', 'triangle', 'stealth'])
      expect(GPU_ARROW_HEAD_SHADER).toContain(`var ${shape} = array<vec2<f32>, 6>`);
  });

  it('highlights a whole feature by primitive row range and falls back to the picked id', () => {
    expect(GPU_HIGHLIGHT_RANGE_WGSL).toContain('row < highlightRange.firstRow');
    expect(GPU_HIGHLIGHT_RANGE_WGSL).toContain('return gpuHighlight(color, pickingColor)');
    const updates: unknown[] = [];
    const model = {
      userData: {} as Record<string, unknown>,
      shaderInputs: {setProps: (value: unknown) => updates.push(value)}
    };
    setGPUHighlightRangeProps([model as never], {highlightedPrimitiveRange: [4, 7]});
    setGPUHighlightRangeProps([model as never], {});
    expect(updates).toEqual([
      {highlightRange: {enabled: 1, firstRow: 4, lastRow: 7}},
      {highlightRange: {enabled: 0, firstRow: 0, lastRow: 0}}
    ]);
  });
});
