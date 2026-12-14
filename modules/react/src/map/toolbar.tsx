// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
const ICONS = {
  chat: 'M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-6 4V6a2 2 0 0 1 2-2M8 9h8M8 13h5',
  more: 'M4 12h.5m7.25 0h.5M19.5 12h.5M4 11a1 1 0 1 0 0 2 1 1 0 1 0 0-2M12 11a1 1 0 1 0 0 2 1 1 0 1 0 0-2M20 11a1 1 0 1 0 0 2 1 1 0 1 0 0-2',
  pan: 'M4 5l6 15 2-7 7-2z',
  box: 'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5M9 12h6m-3-3v6',
  lasso: 'M8 17c-8-5-4-13 5-13 10 0 11 12 1 14l-3 .2M9 15c-4 0-4 5 0 5s4-5 0-5m1 5 2 2',
  point:
    'M19 10c0 5-7 11-7 11S5 15 5 10a7 7 0 0 1 14 0 M14.5 10a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
  line: 'M3 16h4v4H3zM17 4h4v4h-4zM7 17l4-9 4 7 3-7',
  polygon: 'M5 7l10-4 6 11-10 7-8-6zM5 7l6 14M15 3l-4 18',
  distance: 'M3 15 15 3l6 6L9 21zM7 11l2 2m1-5 3 3m0-6 2 2',
  area: 'M3 7l14-4 4 14-14 4zM5 12l6-6m-5 11L17 6M9 20l10-10m-4 8 5-4',
  compare: 'M12 2v20M9 5H3v14h6M15 5h6v14h-6M8 10l-2 2 2 2m8-4 2 2-2 2',
  plus: 'M12 5v14M5 12h14',
  bookmark: 'M5 4a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v17l-7-4.5L5 21z',
  back: 'M20 12H4m7-7-7 7 7 7',
  forward: 'M4 12h16m-7-7 7 7-7 7',
  minus: 'M5 12h14',
  fit: 'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  layers: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  globe: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M2 12h20M12 2C6 7 6 17 12 22C18 17 18 7 12 2Z',
  grid: 'M3 3h18v18H3zM9 3v18m6-18v18M3 9h18M3 15h18',
  export: 'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
  undo: 'M4 4v7h7m-7 0c5-10 16-7 16 2a8 8 0 0 1-8 8',
  redo: 'M20 4v7h-7m7 0C15 1 4 4 4 13a8 8 0 0 0 8 8',
  close: 'M6 6l12 12M18 6 6 18',
  chart: 'M4 4v16h17M8 16v-4m5 4V5m5 11V9',
  time: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 6v6l4 2',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0m-2 5 6 6',
  filter: 'M3 4h18l-7 9v6l-4 2v-8z',
  tools: 'M5 3v9m0 4v5M12 3v3m0 4v11m7-18v11m0 4v3M3 12h4v4H3zM10 6h4v4h-4zM17 14h4v4h-4z',
  expand: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  style: 'M12 3a9 9 0 1 0 0 18c3 0 1-4 4-5s5 0 5-4a9 9 0 0 0-9-9M7 11h1m3-4h1m4 3h1M9 16h1',
  inspect: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v.5M11 11h1v6h1'
};
export function MapIcon({
  name,
  size = 17
}: {
  name: keyof typeof ICONS;
  size?: number;
}): React.ReactElement {
  return (
    <svg
      width={size}
      height={size}
      fill="none"
      viewBox="0 0 24 24"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinejoin="round"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <path d={ICONS[name]} />
    </svg>
  );
}
export const MAP_TOOLS = {
  pan: 'Pan and inspect',
  box: 'Box select',
  lasso: 'Lasso select',
  point: 'Draw point',
  line: 'Draw line',
  polygon: 'Draw polygon',
  distance: 'Measure distance',
  area: 'Measure area'
};
export type MapTool = keyof typeof MAP_TOOLS;
export function MapToolbar({tool, onChange}: {tool: MapTool; onChange: (tool: MapTool) => void}) {
  return (
    <div className="gis-float gis-toolbar" role="group" aria-label="Map tools">
      {(Object.keys(MAP_TOOLS) as MapTool[]).map(key => (
        <button
          key={key}
          type="button"
          title={MAP_TOOLS[key]}
          aria-label={MAP_TOOLS[key]}
          aria-pressed={key === tool}
          onClick={() => onChange(key)}
        >
          <MapIcon name={key} />
        </button>
      ))}
    </div>
  );
}
