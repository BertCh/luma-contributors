// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Finiteness masks of the 1,199 node cells in the retained 2026-11-07 archive.
// Source: fd19008ce:docs/lens-records/gpu-network.network-reachability.json.
// Bit n (least-significant bit first within each byte) is 1 when node n had a finite value.
// The end readback at archive label 270 references the same bytes as round 37.
export const ARCHIVED_READBACK_MASKS = [
  [
    0,
    'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA'
  ],
  [
    1,
    'AAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAIAAAAAAAAAAAAAAA'
  ],
  [
    2,
    'AAAAAAAAAAAAYAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAIAAAAAAAAAAAAAAA'
  ],
  [
    4,
    'AAAAAAAAAAAAeJCAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAgAAAAAAAcAcAMAAAAAAAAAAAAA'
  ],
  [
    8,
    'gAcOgAAAAABw+/37N/wDAAAAAAAAAAAAAICA5AcAAAAAAAAABwAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAeAAAAAAAAICwBwAAAAAAAAAAAAgAAAAAAMARAAAAAAAAAAAAAQAAAAAAAAAAAMAAAAAAAAAAAAAAAAAAACECJAAAAgAAAAgAAAAAAA8D+AcAIAAAAAYAAAAA'
  ],
  [
    16,
    '/P///wMAAPj////////3Pu+HAMPIk/AT/+73///z3nevEwbiH7/GCxwAwgAACAYAASCAEAAAkADYgTdC+B8PAByARM3+//80PPxxwIAH4P8BAkD8zfH/QT5y+UNM6AH8P9BdPQHAFAAE2/8AimMQAFwCAPCHDAe6X63DbyoBvsBJAAjtM0EPyP9j/x+I9wMNwOYDr/kM'
  ],
  [
    32,
    '///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////9//////////////////////////////////////////////////////////////////////////9/'
  ],
  [
    37,
    '//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////9/'
  ],
  [
    270,
    '//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////9/'
  ]
] as const;

export const ARCHIVED_REPLAY_MASK =
  '/v///wMAAPj//////////++HG8Pdt/xb//7//////3/vP8bnv7/uCzwAzgFACAYDDSCAMAABkBj+4fdz+B8PAB+AR/3+//8///3/6IcH/v8dDkb8z/v/UT7y/8Pc/gH8P/bff//CdYRv//8li+OYxnwygvifPYf7X63Db+ol/+JpAMj//0MPzP9j/x+I90NP4PcDr/0M';
