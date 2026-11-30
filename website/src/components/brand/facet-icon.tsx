// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// One icon per DATA_TYPES, USE_CASES and DOMAINS id. 24x24, stroke only. A dot is a zero-length
// round-capped segment ("M8 8h.01").

export const FACET_ICON_PATHS: Record<string, string[]> = {
  // Data types
  points: ['M6 7h.01', 'M15 5h.01', 'M10 12h.01', 'M18 11h.01', 'M7 18h.01', 'M16 18h.01'],
  lines: ['M3 18 9 9l5 6 7-10'],
  polygons: ['M4 9 12 4l8 5-2 10H7z'],
  raster: ['M4 4h16v16H4z', 'M4 9.3h16M4 14.7h16M9.3 4v16M14.7 4v16', 'M9.3 9.3h5.4v5.4H9.3z'],
  terrain: ['M3 19 9 8l4 7 3-4 5 8z', 'M7 14c2-1 3-1 5 0'],
  network: [
    'M6 6h.01',
    'M18 7h.01',
    'M12 12h.01',
    'M6 18h.01',
    'M18 18h.01',
    'M6 6l6 6 6-5M12 12l-6 6M12 12l6 6'
  ],
  table: ['M4 5h16v14H4z', 'M4 10h16M10 5v14'],
  'time-series': ['M4 4v16h16', 'M7 15l4-5 3 3 5-7'],
  trajectories: ['M4 18c3-9 8 1 11-8', 'M12 5h4v4', 'M4 18h.01'],
  'point-cloud': [
    'M12 4h.01',
    'M7 8h.01',
    'M17 8h.01',
    'M12 10h.01',
    'M5 13h.01',
    'M9 14h.01',
    'M15 14h.01',
    'M19 13h.01',
    'M7 18h.01',
    'M12 18h.01',
    'M17 18h.01'
  ],
  splats: [
    'M3.5 14.5a5 2.6-28 1 0 9-4.8 5 2.6-28 1 0-9 4.8z',
    'M11 17a4.6 2.2 18 1 0 8.8 2.8A4.6 2.2 18 1 0 11 17z',
    'M14 6.5a3 1.7 0 1 0 6 0 3 1.7 0 1 0-6 0z'
  ],
  cells: [
    'M8 4l4 2.3v4.6L8 13.2 4 10.9V6.3z',
    'M16 8l4 2.3v4.6L16 17.2l-4-2.3v-4.6z',
    'M8 13l4 2.3v4.6L8 22.2l-4-2.3v-4.6z'
  ],
  'spatial-weights': [
    'M12 12h.01',
    'M12 12 5 6M12 12l8-3M12 12l-6 8M12 12l7 8',
    'M5 6h.01',
    'M20 9h.01',
    'M6 20h.01',
    'M19 20h.01'
  ],
  // Use cases
  measure: ['M3 9h18v6H3z', 'M7 9v3M11 9v2M15 9v3M19 9v2'],
  summarize: ['M5 20V12M12 20V5M19 20v-5', 'M3 20h18'],
  'find-patterns': ['M12 12h.01', 'M12 8a4 4 0 1 0 .01 0', 'M12 3a9 9 0 1 0 .01 0'],
  relate: ['M9 7a5 5 0 1 0 .01 0', 'M15 7a5 5 0 1 0 .01 0'],
  interpolate: ['M3 16c4-10 7 4 10-4s5-2 8-5', 'M3 16h.01', 'M13 12h.01', 'M21 7h.01'],
  model: ['M4 4v16h16', 'M7 15h.01M10 13h.01M12 14h.01M15 10h.01M18 9h.01', 'M6 17 19 7'],
  route: ['M6 19h.01', 'M18 5h.01', 'M6 19c0-6 12 0 12-14'],
  transform: ['M8 8h8v8H8z', 'M4 4h16v16H4z'],
  classify: ['M4 17h4v3H4zM10 12h4v8h-4zM16 6h4v14h-4z'],
  simulate: ['M12 3s6 6.5 6 11a6 6 0 0 1-12 0c0-4.500 6-11 6-11z'],
  'detect-change': ['M4 4h10v10H4z', 'M10 10h10v10H10z'],
  index: [
    'M4 4h11v11H4z',
    'M9.500 4v11M4 9.500h11',
    'M20 20l-3.500-3.500',
    'M15 15a3.500 3.500 0 1 0 .01 0'
  ],
  // Domains
  'spatial-statistics': ['M3 19c3 0 4-14 9-14s6 14 9 14', 'M3 19h18'],
  urban: [
    'M4 20V9h6v11M14 20V4h6v16',
    'M7 12h.01M7 16h.01M17 8h.01M17 12h.01M17 16h.01',
    'M3 20h18'
  ],
  ecology: ['M5 19c0-9 5-14 15-14 0 10-5 15-14 14', 'M5 19c3-5 6-8 10-10'],
  hydrology: [
    'M3 8c3-3 4 3 7 0s4 3 7 0 3 0 4 0',
    'M3 14c3-3 4 3 7 0s4 3 7 0 3 0 4 0',
    'M3 20c3-3 4 3 7 0s4 3 7 0 3 0 4 0'
  ],
  'remote-sensing': [
    'M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z',
    'M12 9.500a2.500 2.500 0 1 0 .01 0'
  ],
  transport: ['M8 3 5 21M16 3l3 18', 'M12 5v3M12 11v3M12 17v3'],
  demographics: [
    'M9 8a3 3 0 1 0 .01 0',
    'M3 20c0-4 3-6 6-6s6 2 6 6',
    'M17 9a2.500 2.500 0 1 0 .01 0',
    'M17 14c2.500 0 4 2 4 5'
  ],
  cartography: ['M3 6l6-2 6 2 6-2v14l-6 2-6-2-6 2z', 'M9 4v14M15 6v14'],
  'data-engineering': [
    'M5 6c0-1.500 3-3 7-3s7 1.500 7 3-3 3-7 3-7-1.500-7-3z',
    'M5 6v12c0 1.500 3 3 7 3s7-1.500 7-3V6',
    'M5 12c0 1.500 3 3 7 3s7-1.500 7-3'
  ],
  'three-d': ['M12 3 4 7.500v9L12 21l8-4.500v-9z', 'M4 7.500 12 12l8-4.500M12 12v9']
};

export type FacetIconProps = {
  id: string;
  size?: number;
  title?: string;
};

export function FacetIcon({id, size = 20, title}: FacetIconProps) {
  const paths = FACET_ICON_PATHS[id] ?? FACET_ICON_PATHS.points;
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      role={title ? 'img' : undefined}
      aria-label={title}
      aria-hidden={title ? undefined : true}
    >
      {paths.map(pathData => (
        <path key={pathData} d={pathData} />
      ))}
    </svg>
  );
}
