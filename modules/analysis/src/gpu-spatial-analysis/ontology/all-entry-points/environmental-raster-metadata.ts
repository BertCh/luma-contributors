// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** The shared grid contract adds one validity mask to these float32 output bands. */
export const HYDROCLIMATE_OPERATORS = {
  GPURasterDailyVaporPressure: {
    group: 'weather',
    summary:
      'Estimates actual vapor pressure and vapor pressure deficit from daily temperature and humidity extremes.',
    outputs: ['actualVaporPressure', 'vaporPressureDeficit']
  },
  GPURasterDailyExtraterrestrialRadiation: {
    group: 'weather',
    summary:
      'Computes daily extraterrestrial radiation and daylight hours from latitude and day of year.',
    outputs: ['extraterrestrialRadiation', 'daylightHours']
  },
  GPURasterDailySolarRadiation: {
    group: 'weather',
    summary:
      'Estimates daily solar and clear-sky radiation from sunshine duration, day length, elevation and extraterrestrial radiation.',
    outputs: ['solarRadiation', 'clearSkyRadiation']
  },
  GPURasterDailyNetRadiation: {
    group: 'weather',
    summary:
      'Balances shortwave and longwave radiation over reference grass using the FAO-56 equations.',
    outputs: ['netRadiation', 'netLongwaveRadiation']
  },
  GPURasterPenmanMonteith: {
    group: 'weather',
    summary:
      'Estimates daily reference grass evapotranspiration with the FAO-56 Penman–Monteith equation.',
    outputs: ['referenceEvapotranspiration']
  },
  GPURasterHargreaves: {
    group: 'weather',
    summary:
      'Estimates daily reference evapotranspiration from temperature extremes and extraterrestrial radiation using Hargreaves.',
    outputs: ['referenceEvapotranspiration']
  },
  GPURasterPrecipitationPhase: {
    group: 'water',
    summary: 'Splits precipitation into rain and snow across a temperature interval.',
    outputs: ['snowfall', 'rainfall']
  },
  GPURasterSnowBalance: {
    group: 'water',
    summary: 'Updates snow water equivalent after snowfall and temperature-index melt.',
    outputs: ['snowWaterEquivalent', 'melt']
  },
  GPURasterRootZoneCapacity: {
    group: 'water',
    summary:
      'Estimates total and readily available water from soil properties, rooting depth and depletion fraction.',
    outputs: ['totalAvailableWater', 'readilyAvailableWater']
  },
  GPURasterCropWaterStress: {
    group: 'water',
    summary:
      'Adjusts crop evapotranspiration for water stress using FAO-56 root-zone depletion thresholds.',
    outputs: ['stressCoefficient', 'cropEvapotranspiration']
  },
  GPURasterRootZoneBalance: {
    group: 'water',
    summary:
      'Balances daily root-zone wetting and water demand to estimate depletion, deep percolation and actual evapotranspiration.',
    outputs: ['depletion', 'deepPercolation', 'actualEvapotranspiration']
  },
  GPURasterIrrigationDemand: {
    group: 'water',
    summary:
      'Estimates net and gross irrigation depth for full refill when depletion reaches readily available water.',
    outputs: ['netIrrigation', 'grossIrrigation']
  },
  GPURasterSurfaceBlackbodyRadiance: {
    group: 'satellite',
    summary:
      'Recovers surface blackbody radiance by correcting for atmospheric absorption, emission and reflected sky radiance.',
    outputs: ['blackbodyRadiance']
  },
  GPURasterBrightnessTemperature: {
    group: 'satellite',
    summary:
      'Converts spectral radiance to temperature in kelvin using Landsat band calibration constants.',
    outputs: ['temperatureKelvin']
  },
  GPURasterVegetationCondition: {
    group: 'satellite',
    summary: 'Measures vegetation condition by comparing NDVI with its local historical range.',
    outputs: ['vegetationCondition']
  },
  GPURasterTemperatureCondition: {
    group: 'satellite',
    summary:
      'Scores cooler observations higher within the local historical brightness temperature range.',
    outputs: ['temperatureCondition']
  },
  GPURasterVegetationHealth: {
    group: 'satellite',
    summary:
      'Combines vegetation and temperature condition scores into a weighted vegetation health index.',
    outputs: ['vegetationHealth']
  },
  GPURasterThermalEvapotranspiration: {
    group: 'satellite',
    summary:
      'Estimates the SSEBop evapotranspiration fraction and actual evapotranspiration from supplied hot and cold limits.',
    outputs: ['fraction', 'actualEvapotranspiration']
  }
} as const;

export const RIVER_HYDRAULICS_OPERATORS = {
  GPURasterOpenChannelFlow: {
    group: 'river-hydraulics',
    summary:
      'Computes unit discharge, Froude number and specific energy in a wet rectangular channel.',
    outputs: ['unitDischarge', 'froudeNumber', 'specificEnergy']
  },
  GPURasterManningBedShear: {
    group: 'river-hydraulics',
    summary:
      'Estimates friction slope, shear velocity and bed shear stress with the wide-channel Manning equation.',
    outputs: ['frictionSlope', 'shearVelocity', 'bedShearStress']
  },
  GPURasterGrainSettling: {
    group: 'river-hydraulics',
    summary:
      'Estimates dimensionless grain diameter and clear-water settling velocity using the Soulsby relation.',
    outputs: ['dimensionlessDiameter', 'settlingVelocity']
  },
  GPURasterGrainMobility: {
    group: 'river-hydraulics',
    summary:
      'Compares the Shields parameter with the Soulsby–Whitehouse threshold for incipient grain motion.',
    outputs: ['shieldsParameter', 'criticalShieldsParameter']
  },
  GPURasterPlaneBedLoad: {
    group: 'river-hydraulics',
    summary:
      'Estimates gravel bed load transport capacity with the Wong–Parker plane-bed relation.',
    outputs: ['dimensionlessBedLoad', 'unitBedLoad']
  },
  GPURasterRouseProfile: {
    group: 'river-hydraulics',
    summary:
      'Computes the Rouse number and suspended sediment concentration relative to a reference height.',
    outputs: ['rouseNumber', 'concentrationRatio']
  }
} as const;

export const WATER_OPTICS_OPERATORS = {
  GPURasterOpticalBathymetry: {
    group: 'water-optics',
    summary: 'Estimates shallow-water depth from the calibrated Stumpf blue–green log ratio.',
    outputs: ['logRatio', 'depth']
  },
  GPURasterSunGlintCorrection: {
    group: 'water-optics',
    summary: 'Corrects visible reflectance using the Hedley near-infrared sun glint regression.',
    outputs: ['correctedReflectance']
  },
  GPURasterDepthInvariantIndex: {
    group: 'water-optics',
    summary:
      'Reduces water-column effects on benthic reflectance using the Lyzenga depth-invariant index.',
    outputs: ['depthInvariantIndex']
  },
  GPURasterWaterTurbidity: {
    group: 'water-optics',
    summary:
      'Blends red and near-infrared Dogliotti turbidity estimates in formazin nephelometric units.',
    outputs: ['turbidity']
  },
  GPURasterOceanChlorophyll: {
    group: 'water-optics',
    summary:
      'Estimates chlorophyll-a concentration from blue and green remote-sensing reflectance with MODIS OC3M-547.',
    outputs: ['chlorophyll']
  },
  GPURasterDiffuseAttenuation: {
    group: 'water-optics',
    summary:
      'Estimates diffuse attenuation at 490 nm and the monochromatic one-percent light depth from SeaWiFS reflectance.',
    outputs: ['attenuation490', 'onePercentDepth']
  }
} as const;

export const LANDSCAPE_WINDOW_OPERATORS = {
  GPURasterForestFragmentation: {
    group: 'landscape-windows',
    summary:
      'Classifies forest centers by local density and cardinal-pair connectivity using the Riitters method.',
    outputs: ['forestDensity', 'forestConnectivity'],
    integerOutput: 'fragmentationClass'
  },
  GPURasterLocalLacunarity: {
    group: 'landscape-windows',
    summary:
      'Measures gap heterogeneity from the distribution of foreground mass in gliding two-by-two boxes.',
    outputs: ['lacunarity', 'meanMass'],
    integerOutput: 'boxCount'
  },
  GPURasterLandscapeDiversity: {
    group: 'landscape-windows',
    summary:
      'Summarizes local land-cover richness, Shannon entropy and Simpson diversity across up to 16 classes.',
    outputs: ['shannon', 'simpson'],
    integerOutput: 'richness'
  },
  GPURasterMapDisagreement: {
    group: 'landscape-windows',
    summary:
      'Decomposes local disagreement between binary maps into quantity and allocation components using the Pontius–Millones method.',
    outputs: ['quantity', 'allocation'],
    integerOutput: 'sampleCount'
  }
} as const;

export const RADAR_DEFORMATION_OPERATORS = {
  GPURasterPhaseClosure: {
    group: 'radar-deformation',
    summary:
      'Checks InSAR phase closure around a triplet and reports whole-cycle offsets for unwrapped inputs.',
    outputs: ['wrappedClosure', 'closureCycles']
  },
  GPURasterInterferometricPrecision: {
    group: 'radar-deformation',
    summary:
      'Estimates Cramér–Rao precision for phase and line-of-sight displacement from coherence, independent looks and wavelength.',
    outputs: ['phaseStandardDeviation', 'displacementStandardDeviation']
  },
  GPURasterPhaseDisplacement: {
    group: 'radar-deformation',
    summary:
      'Converts corrected unwrapped phase to line-of-sight displacement, positive toward the sensor.',
    outputs: ['lineOfSightDisplacement']
  },
  GPURasterLineOfSightProjection: {
    group: 'radar-deformation',
    summary: 'Projects east, north and up displacement onto the radar line of sight.',
    outputs: ['lineOfSightDisplacement']
  },
  GPURasterEastUpObservation: {
    group: 'radar-deformation',
    summary:
      'Removes the supplied north displacement contribution and normalizes the observation by its vertical sensitivity.',
    outputs: ['eastCoefficient', 'adjustedDisplacement']
  },
  GPURasterEastUpDecomposition: {
    group: 'radar-deformation',
    summary:
      'Recovers east and vertical displacement from two adjusted observations and reports their geometry separation.',
    outputs: ['eastDisplacement', 'upDisplacement', 'geometrySeparation']
  }
} as const;

/** Shared output planning for grid-sized bands and a per-cell validity mask. */
export const ENVIRONMENTAL_RASTER_OPERATORS = {
  ...HYDROCLIMATE_OPERATORS,
  ...RIVER_HYDRAULICS_OPERATORS,
  ...WATER_OPTICS_OPERATORS,
  ...LANDSCAPE_WINDOW_OPERATORS,
  ...RADAR_DEFORMATION_OPERATORS
} as const;
