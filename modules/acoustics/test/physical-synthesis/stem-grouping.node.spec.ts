// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {ElementStemChunk} from '../../src/physical-synthesis/element-stem-renderer';
import {
  type StemGroupingElement,
  computeStemGroupPosition,
  groupElementStems,
  mixStemGroups
} from '../../src/physical-synthesis/stem-grouping';

function createChunk(stems: Record<string, number[]>): ElementStemChunk {
  return {
    startTime: 0,
    sampleRate: 48000,
    framePeriodFrames: 128,
    frameCount: 0,
    stems: Object.entries(stems).map(([elementId, samples]) => ({
      elementId,
      audio: Float32Array.from(samples),
      interaction: null,
      modalFrames: null,
      peakAmplitude: Math.max(0, ...samples.map(Math.abs))
    }))
  };
}

test('keeps focus sources separate and merges the two neighboring pairs within the budget', () => {
  const elements: StemGroupingElement[] = [
    {elementId: 'left-outer', position: [-8, 0, 0]},
    {elementId: 'focus', position: [-8, 0, 0], frequency: 300},
    {elementId: 'right-inner', position: [6, 2, 0]},
    {elementId: 'left-inner', position: [-6, 0, 0]},
    {elementId: 'right-outer', position: [8, 2, 0]}
  ];
  const options = {maximumGroupCount: 3, focusElementIds: ['focus']};
  const grouped = groupElementStems(elements, options);
  expect(grouped.map(group => [group.elementIds, group.position])).toEqual([
    [['focus'], [-8, 0, 0]],
    [
      ['left-inner', 'left-outer'],
      [-7, 0, 0]
    ],
    [
      ['right-inner', 'right-outer'],
      [7, 2, 0]
    ]
  ]);
  expect(groupElementStems(elements.slice().reverse(), options)).toEqual(grouped);
  expect(groupElementStems(elements, options)).toEqual(grouped);
  expect(groupElementStems(elements, {...options, maximumGroupCount: 5})).toHaveLength(5);
  expect(() =>
    groupElementStems(elements, {maximumGroupCount: 1, focusElementIds: ['focus', 'left-inner']})
  ).toThrow(/focus/i);
  expect(() => groupElementStems(elements, {...options, maximumGroupCount: 1})).toThrow(/budget/i);
});

test('measures register in octaves and preserves opposite registers at the same point', () => {
  const elements: StemGroupingElement[] = [
    {elementId: 'bass', position: [0, 0, 0], frequency: 100},
    {elementId: 'near-bass', position: [1, 0, 0], frequency: 200},
    {elementId: 'treble', position: [0, 0, 0], frequency: 1600}
  ];
  const spatial = groupElementStems(elements, {maximumGroupCount: 2, registerDistance: 0});
  const register = groupElementStems(elements, {maximumGroupCount: 2, registerDistance: 1});
  expect(spatial[0].elementIds).toEqual(['bass', 'treble']);
  expect(register[0].elementIds).toEqual(['bass', 'near-bass']);
  expect(register[0].frequency).toBeCloseTo(Math.sqrt(100 * 200), 10);
  expect(register[1].frequency).toBe(1600);
  expect(register[0].position).toEqual([0.5, 0, 0]);
});

test('recomputes centroid linkage from member counts and averages only known registers', () => {
  const elements: StemGroupingElement[] = [
    {elementId: 'anchor', position: [0, 0, 0], frequency: 128},
    {elementId: 'near', position: [1, 0, 0]},
    {elementId: 'third', position: [3, 0, 0], frequency: 512},
    {elementId: 'far', position: [6, 0, 0]}
  ];
  const [cluster, far] = groupElementStems(elements, {maximumGroupCount: 2});
  // After merging x=0 and x=1, the new centroid x=0.5 is closer to x=3 than x=6 is.
  expect(cluster.elementIds).toEqual(['anchor', 'near', 'third']);
  expect(cluster.position).toEqual([4 / 3, 0, 0]);
  expect(cluster.frequency).toBe(256);
  expect(far.elementIds).toEqual(['far']);
  expect(far.frequency).toBeUndefined();
  const single = groupElementStems(elements, {maximumGroupCount: 1});
  expect(single[0].position).toEqual([2.5, 0, 0]);
});

test('chooses the nearest centroids even when a different pair has closer individual members', () => {
  const elements: StemGroupingElement[] = [
    {elementId: 'first', position: [0, 0, 0]},
    {elementId: 'second', position: [2, 0, 0]},
    {elementId: 'third', position: [4.25, 0, 0]},
    {elementId: 'fourth', position: [7.25, 0, 0]}
  ];
  // The first merge leaves x=1. The next distances are 3.25 m from x=1 to x=4.25
  // and 3 m from x=4.25 to x=7.25. A nearest-member search would use 2.25 m instead.
  const groups = groupElementStems(elements, {maximumGroupCount: 2});
  expect(groups.map(group => [group.elementIds, group.position[0]])).toEqual([
    [['first', 'second'], 1],
    [['fourth', 'third'], 5.75]
  ]);
});

test('breaks equal-distance ties by element ID and derives unambiguous group IDs', () => {
  const elements: StemGroupingElement[] = [
    {elementId: 'b,c', position: [0, 0, 0]},
    {elementId: 'a,b', position: [1, 0, 0]},
    {elementId: 'c', position: [1, 1, 0]},
    {elementId: 'a', position: [0, 1, 0]}
  ];
  const options = {maximumGroupCount: 2};
  const grouped = groupElementStems(elements, options);
  expect(grouped.map(group => group.elementIds)).toEqual([
    ['a', 'b,c'],
    ['a,b', 'c']
  ]);
  expect(new Set(grouped.map(group => group.groupId)).size).toBe(2);
  expect(groupElementStems(elements.slice().reverse(), options)).toEqual(grouped);
  expect(() => groupElementStems(elements, {maximumGroupCount: 0, focusElementIds: ['a']})).toThrow(
    /focus/i
  );
});

test('mixes linear stem sums and computes the squared-amplitude weighted position', () => {
  const elements: StemGroupingElement[] = [
    {elementId: 'first', position: [0, 1, 2]},
    {elementId: 'second', position: [10, 6, -3]},
    {elementId: 'silent', position: [100, 100, 100]}
  ];
  const [group] = groupElementStems(elements, {maximumGroupCount: 1});
  const positions = new Map(elements.map(element => [element.elementId, element.position]));
  const chunk = createChunk({first: [1, -1, 0], second: [-2, 2, 0], silent: [0, 0, 0]});
  const [audio] = mixStemGroups(chunk, [group]);
  expect(audio).toEqual(Float32Array.of(-1, 1, 0));
  expect(audio.buffer).not.toBe(chunk.stems[0].audio.buffer);
  // Squared sample sums 2 and 8 give weights 1/5 and 4/5 on all three axes.
  expect(computeStemGroupPosition(chunk, group, positions)).toEqual([8, 5, -2]);
  expect(computeStemGroupPosition(createChunk({silent: [0, 0]}), group, positions)).toEqual(
    group.position
  );
  const individualGroups = groupElementStems(elements, {maximumGroupCount: 3});
  expect(mixStemGroups(createChunk({second: [1, 2]}), individualGroups)).toEqual([
    Float32Array.of(0, 0),
    Float32Array.of(1, 2),
    Float32Array.of(0, 0)
  ]);
  const cancellation = createChunk({first: [2 ** 24], second: [1], silent: [-(2 ** 24)]});
  expect(mixStemGroups(cancellation, [group])).toEqual([Float32Array.of(1)]);
});

test('validates grouping inputs and allows an empty scene with zero emitters', () => {
  const element: StemGroupingElement = {elementId: 'source', position: [0, 0, 0]};
  expect(groupElementStems([], {maximumGroupCount: 0})).toEqual([]);
  expect(() => groupElementStems([element], {maximumGroupCount: 0})).toThrow(/budget/i);
  expect(() => groupElementStems([element], {maximumGroupCount: 1.5})).toThrow(/maximumGroupCount/);
  expect(() => groupElementStems([element, element], {maximumGroupCount: 2})).toThrow(/elementId/);
  expect(() =>
    groupElementStems([element], {maximumGroupCount: 1, focusElementIds: ['missing']})
  ).toThrow(/missing/);
  expect(() => groupElementStems([{...element, frequency: 0}], {maximumGroupCount: 1})).toThrow(
    /frequency/
  );
  expect(() =>
    groupElementStems([{...element, position: [0, NaN, 0]}], {maximumGroupCount: 1})
  ).toThrow(/position/);
});
