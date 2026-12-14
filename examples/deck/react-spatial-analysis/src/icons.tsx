// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';

const paths = {
  gis: 'm2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',
  planner: 'M3 3h6v6H3zM15 15h6v6h-6zM6 9v9h9M9 6h9v9',
  explorer: 'M3 5l6-2 6 2 6-2v16l-6 2-6-2-6 2zM9 3v16m6-14v16',
  clusters: 'M3 3v18h18',
  joins: 'M15 12a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0M22 12a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0',
  surfaces: 'M2 19 9 5l5 9 3-5 5 10zM6 11l3 2 3-2',
  routes:
    'M8 6a3 3 0 1 1-6 0 3 3 0 1 1 6 0M22 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0M8 6h9a3 3 0 1 1 0 6H7a3 3 0 1 0 0 6h9',
  catalog: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  layers: 'm2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',
  table: 'M3 4h18v16H3zM3 9h18M3 14h18M10 9v11',
  distribution: 'M3 20V10h6v10m0 0V4h6v16m0 0V8h6v12M2 20h20',
  close: 'm6 6 12 12M6 18 18 6',
  plus: 'M5 12h14M12 5v14',
  minus: 'M5 12h14',
  fit: 'M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5M15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0',
  reverse: 'M3 8h17l-4-4M21 16H4l4 4',
  down: 'm6 9 6 6 6-6',
  info: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5M12 7.5v.3',
  export: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  arrow: 'M5 12h14m-6-6 6 6-6 6'
};

export function Icon({
  name,
  size = 17
}: {
  name: keyof typeof paths;
  size?: number;
}): React.ReactElement {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name]} />
      {name === 'clusters' && (
        <path d="M7 15h.1M11 9h.1M14 13h.1M18 6h.1M19 16h.1M8 6h.1" strokeWidth={3} />
      )}
    </svg>
  );
}
