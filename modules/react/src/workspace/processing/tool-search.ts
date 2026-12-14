// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getToolInput} from './history';
import {getToolIssue} from './parameters';
import type {ProcessingTool, ToolEngine, ToolInput} from './types';

// Common GIS names that differ from the labels in the Toolbox.
const JOIN_TERMS = ['spatial join', 'point in polygon', 'count points in polygons'];
const ALIASES: Record<string, string[]> = {
  join: JOIN_TERMS,
  'join-areas': JOIN_TERMS,
  'density-surface': ['heatmap', 'kernel density estimation', 'KDE'],
  nearest: ['nearest neighbor', 'nearest neighbour', 'closest feature'],
  dbscan: ['find clusters', 'cluster points'],
  'local-moran': ['find clusters', 'spatial outliers', 'LISA'],
  'getis-ord': ['hotspots', 'cold spots'],
  'hot-spot-map': ['hotspots', 'cold spots'],
  'network-disruption': ['bridge closure', 'road closure'],
  'network-bands': ['isochrones'],
  'terrain-derivatives': ['slope', 'aspect'],
  'fleet-dwell': ['harbor visits'],
  'cloud-surfaces': ['canopy height']
};

const ENGINE_ORDER: readonly ToolEngine[] = ['WebGPU', 'CPU'];

export function getToolEngines({engines, engine}: ProcessingTool): readonly ToolEngine[] {
  return engines ? ENGINE_ORDER.filter(name => engines[name]) : [engine];
}

function normalize(text: string) {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[^a-z0-9]/g, '');
}

/** Share the same matches and relevance order between Toolbox search and WebMCP. */
export function searchTools(tools: readonly ProcessingTool[], query: string) {
  const words = query.trim().split(/\s+/).map(normalize).filter(Boolean);
  if (!words.length) return tools;
  const keywords = words.filter(
    word => !/^(how|do|can|i|a|an|the|make|create|find|show|me|to|in|for|where|are|is)$/.test(word)
  );
  const terms = keywords.length ? keywords : words;
  const phrase = terms.join('');
  return tools
    .flatMap(tool => {
      const names = [tool.id, tool.name, ...(ALIASES[tool.id] ?? [])].map(normalize);
      if (names.includes(phrase)) return [{tool, score: 3}];
      if (names.some(name => terms.every(term => name.includes(term)))) return [{tool, score: 2}];
      // An export such as GPUSpatialPredicateJoin does not implement a point-in-polygon join.
      if (tool.contributors?.some(name => normalize(name).includes(phrase)))
        return [{tool, score: 1}];
      const text = [...names, ...[tool.group, tool.question, tool.description].map(normalize)].join(
        ' '
      );
      return terms.every(term => text.includes(term)) ? [{tool, score: 1}] : [];
    })
    .sort((first, second) => second.score - first.score)
    .map(match => match.tool);
}

// Offer a switch only for a geometry mismatch. Never relax a filter to satisfy a tool.
export function findCompatibleInput(tool: ProcessingTool, input: ToolInput, active?: ToolInput) {
  if (!tool.kinds || tool.kinds.includes(input.kind)) return undefined;
  for (const layer of input.layers) {
    const kind = layer === active?.layer ? active.kind : layer.kind;
    if (layer === input.layer || !tool.kinds.includes(kind)) continue;
    const candidate = getToolInput(layer, input.layers, active);
    if (!getToolIssue(tool, candidate)) return candidate;
  }
  return undefined;
}
