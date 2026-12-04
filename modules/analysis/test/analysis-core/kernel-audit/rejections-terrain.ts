// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the terrain cases. */
export const TERRAIN_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUMeanRadiantTemperature',
    name: 'approximation status above one row',
    kind: 'binding',
    limit: 1,
    rejects: /^Error: mean-radiant-temperature output\.status\.approximation must have 1 rows$/
  },
  {
    exportName: 'GPUForcingSchedule',
    name: 'timestamps above the maximum knot count',
    kind: 'binding',
    limit: 65536,
    rejects: /^Error: forcing-schedule timestamps rows must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUForcingSchedule',
    name: 'gridded stack above the maximum value count',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: forcing-schedule values rows must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPUForcingSchedule',
    name: 'grid above the maximum output cell count',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: forcing-schedule grid cell count must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPURasterTracerTransport',
    name: 'grid above the maximum cell count',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: GPURasterTracerTransport grid cell count must be at most 4194304$/
  },
  {
    exportName: 'GPURasterTracerTransport',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: GPURasterTracerTransport maximumIterations must be an integer in \[0, 256\]$/
  },
  {
    exportName: 'GPUTerrainSedimentTransport',
    name: 'grid above the maximum cell count',
    kind: 'binding',
    limit: 2097152,
    rejects: /^Error: GPUTerrainSedimentTransport grid cell count must be at most 2097152$/
  },
  {
    exportName: 'GPUTerrainSedimentTransport',
    name: 'step count above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects:
      /^Error: GPUTerrainSedimentTransport flowSteps\.length must be an integer in \[0, 128\]$/
  },
  {
    exportName: 'GPUTerrainDEMDifference',
    name: 'grid above the maximum cell count',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: terrain-dem-difference grid cell count must be at most 8388608$/
  },
  {
    exportName: 'GPUTerrainRunoffMultilevelMonteCarlo',
    name: 'runoff observations above the maximum',
    kind: 'dispatch',
    limit: 4,
    rejects:
      /^Error: terrain-runoff-multilevel-monte-carlo coarse observations\.length must be an integer in \[1, 4\]$/
  },
  {
    exportName: 'GPUTerrainRunoffMultilevelMonteCarlo',
    name: 'runoff production capacity above the maximum',
    kind: 'dispatch',
    limit: 8,
    rejects:
      /^Error: terrain-runoff-multilevel-monte-carlo maximumSampleCount must be an integer in \[2, 8\]$/
  },
  {
    exportName: 'GPUTerrainRunoffMultilevelMonteCarlo',
    name: 'runoff paths above the shared command limit',
    kind: 'dispatch',
    limit: 32_768,
    rejects:
      /^Error: terrain-runoff-multilevel-monte-carlo estimated command node count must be at most 32768$/
  },
  {
    exportName: 'GPUTerrainRunoffEnsemble',
    name: 'runoff worlds above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: terrain-runoff-ensemble worlds\.length must be an integer in \[1, 128\]$/
  },
  {
    exportName: 'GPUTerrainShallowWaterRunoff',
    name: 'predicted cell edges above the device binding limit',
    kind: 'binding',
    limit: 32768,
    rejects:
      /^Error: terrain-shallow-water-runoff predicted cell edges needs 32896 bytes in one binding \(limit 32768\); use smaller terrain tiles$/
  },
  {
    exportName: 'GPUVegetationStandModel',
    name: 'grid above the maximum cell count',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: vegetation-stand-model grid cell count must be at most 1048576$/
  },
  {
    exportName: 'GPUVegetationStandModel',
    name: 'species count above the maximum',
    kind: 'binding',
    limit: 8,
    rejects:
      /^Error: vegetation-stand-model output\.species\.length must be an integer in \[1, 8\]$/
  },
  {
    exportName: 'GPUVegetationStandModel',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: vegetation-stand-model maximumIterations must be an integer in \[0, 128\]$/
  },
  {
    exportName: 'GPUTerrainAdaptiveMesh',
    name: 'grid side above the maximum',
    kind: 'binding',
    limit: 1025,
    rejects: /^Error: terrain-adaptive-mesh grid\.width must be an integer in \[2, 1025\]$/
  },
  {
    exportName: 'GPUTerrainSpikeRepair',
    name: 'grid above the maximum cell count',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: terrain-spike-repair grid cells must be at most 4194304$/
  },
  {
    exportName: 'GPUTerrainPeakProminence',
    name: 'grid above the maximum cell count',
    kind: 'binding',
    limit: 3355443,
    rejects: /^Error: terrain-peak-prominence grid cells must be at most 3355443$/
  },
  {
    exportName: 'GPUTerrainPeakSnap',
    name: 'candidates above the maximum',
    kind: 'binding',
    limit: 6710886,
    rejects: /^Error: terrain-peak-snap candidates rows must be at most 6710886$/
  },
  {
    exportName: 'GPUTerrainPourPointSnap',
    name: 'search window above the maximum pixel radius',
    kind: 'dispatch',
    limit: 32,
    rejects:
      /^Error: terrain-pour-point-snap searchDistance column radius in pixels must be at most 32$/
  },
  {
    exportName: 'GPUTerrainTopographicPosition',
    name: 'grid above the maximum cell count',
    kind: 'binding',
    limit: 11184810,
    rejects: /^Error: terrain-topographic-position grid cells must be at most 11184810$/
  },
  {
    exportName: 'GPUTerrainTopographicPosition',
    name: 'grid x scales above the maximum plane count',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: terrain-topographic-position grid cells x scales must be at most 33554432$/
  },
  {
    exportName: 'GPUTerrainWeissLandforms',
    name: 'global, grid above the maximum cell count',
    kind: 'binding',
    limit: 11184810,
    rejects: /^Error: terrain-weiss-landforms grid cells must be at most 11184810$/
  },
  {
    exportName: 'GPUTerrainWeissLandforms',
    name: 'local, grid above the maximum cell count',
    kind: 'binding',
    limit: 11184810,
    rejects: /^Error: terrain-weiss-landforms grid cells must be at most 11184810$/
  }
];
