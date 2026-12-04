// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Hand-checked against the page inputs, independent of the thumbnail loader and diagram code.
export const FIRST_FRAMES = {
  'data-on-the-gpu': {
    // The first feature uses vertices 0–3. The next feature has a four-vertex shell and hole.
    description: 'Feature 1 is selected: 1 polygon, 2 rings, 8 vertices.',
    svg: 'svg.dotg-map'
  },
  'building-blocks': {
    // The retained sample rows are 525 through 1050 in increments of 75 (eight rows).
    description: '20 sampled rows. 8 kept rows packed into consecutive output slots.',
    svg: 'svg.building-blocks-svg--compaction-thumbnail',
    fullSvg: 'svg.building-blocks-svg--compaction',
    flags: [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    packedIds: [525, 600, 675, 750, 825, 900, 975, 1050]
  },
  iteration: {
    // The recorded frontier reaches its maximum of 194 at zero-based index 18 before draining.
    description: 'rising to 194 at round 18 and falling to 0 at round 37. Round 18 has 194.',
    svg: 'svg.iteration-bars'
  },
  contract: {
    description:
      "getCommandNodes then returns the kernels, which write the caller's outputs and status.",
    svg: 'svg.contract-anatomy__diagram'
  },
  workflows: {
    description: 'contiguity weights, the row transform and local Moran pass views',
    svg: 'svg.workflows-graph'
  }
} as const;

export const FIGURE_TOPICS = Object.keys(FIRST_FRAMES) as (keyof typeof FIRST_FRAMES)[];
