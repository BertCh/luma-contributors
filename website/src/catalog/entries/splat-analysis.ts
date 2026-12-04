// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Catalog group: Gaussian splat analysis. A camera frame and its image products, geometry
// extraction, geospatial products, scene preparation, Gaussian statistics and ray queries over
// decoded 3D Gaussian splats. Every example assumes `graph` is a GPUCommandGraph, `scene` a
// GPUSplatScene of views on that graph, and the other named views were created on the graph.

import type {CatalogEntry} from '../schema';

export const entries: CatalogEntry[] = [
  {
    id: 'splat-frame',
    symbol: 'GPUSplatFrame',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Camera Frame',
    summary:
      'Projects Gaussian splats through a camera and lists them front to back in each image tile.',
    explanation:
      'Start here for any image product: one frame serves depth, coverage, normals, orthomosaic, DSM and viewshed of the same camera. Each splat gets a projected centre, depth, conic and support radius, and every tile gets its candidates in depth order. `status.overflow` reports pair capacity loss and `frame.port.status.precisionCullCount` counts projection precision culls.',
    dataTypes: {input: ['splats'], output: ['splats']},
    useCases: ['index', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed positions, scales, [w,x,y,z] rotations, opacities, optional mask.'
      },
      {
        name: 'cameraKind',
        type: "'perspective' | 'orthographic' | 'slice'",
        required: true,
        description: 'Projection kind; compile-time.'
      },
      {
        name: 'cameraParameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: '24 words from getGPUSplatCameraParameterValues; per-frame.'
      },
      {name: 'width', type: 'number', required: true, description: 'Image width in pixels.'},
      {name: 'height', type: 'number', required: true, description: 'Image height in pixels.'},
      {name: 'tileSize', type: 'number', default: '16', description: 'Square tile edge in pixels.'},
      {
        name: 'supportSigma',
        type: 'number',
        default: '3',
        description: 'Support radius in standard deviations of the major axis.'
      },
      {
        name: 'lowPassVariance',
        type: 'number',
        default: '0.3',
        description: 'Variance in square pixels added to every projected splat.'
      }
    ],
    outputs: [
      {
        name: 'records',
        type: "GraphDataView<'float32'>",
        description: 'Eight words per splat: mean, depth, conic, amplitude, support radius.'
      },
      {
        name: 'tileOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'One offset per row-major tile plus a terminator.'
      },
      {
        name: 'sceneRows',
        type: "GraphDataView<'uint32'>",
        description: 'One scene row per candidate slot. Each tile sorts by depth then row.'
      },
      {
        name: 'status',
        type: 'GPUSplatFrameStatus',
        description: 'Pair counts, pair capacity flag, precision culls and optional invalid count.'
      }
    ],
    example: `import {
  GPUSplatFrame, getGPUSplatCameraParameterValues, getSplatLookAtCamera, getSplatTileLayout
} from '@luma-contributors/analysis/splat-analysis';

const camera = getSplatLookAtCamera({
  eye: [600, -1200, 700], target: [0, 0, 150],
  verticalFieldOfViewDegrees: 42, width: 640, height: 360, near: 1, far: 6000
});
cameraBuffer.write(getGPUSplatCameraParameterValues(camera)); // 24 float32 words, per frame
const {tileCount} = getSplatTileLayout(640, 360, 16);          // tileOffsets has tileCount + 1 rows

// cameraParameters, records, tileOffsets, sceneRows and the status scalars: views on graph
const frame = new GPUSplatFrame({
  scene, cameraKind: camera.kind, cameraParameters, width: 640, height: 360,
  output: {records, tileOffsets, sceneRows, status: {count, requiredCount, overflow}}
});
graph.add(frame); // then pass frame.port to GPUSplatDepth, GPUSplatCoverage, ...`,
    preview: {
      kind: 'point-cloud',
      seed: 9301,
      caption: 'Candidates per image tile and every projected splat centre.'
    },
    related: ['splat-depth'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'gpu-splat-training-step',
    symbol: 'GPUSplatTrainingStep',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Training Step',
    summary: 'Fits projected 2D Gaussian splats to a reference image with one Adam update.',
    explanation:
      'Depth-ordered compositing produces the image, and the backward pass differentiates mean RGB L1. ' +
      'The fixed support and depth order bound this reference path to 256 splats in one 256 × 256 image. ' +
      'Densification, camera fitting and projection gradients are outside its scope.',
    dataTypes: {input: ['table', 'raster'], output: ['raster', 'table']},
    useCases: ['model'],
    domains: ['three-d'],
    params: [
      {
        name: 'search',
        type: "'exhaustive'",
        required: true,
        description: 'Explicitly enables a bounded scan of the projected rows for each tile.'
      },
      {name: 'width', type: 'number', required: true, description: 'Image width in [1, 256].'},
      {name: 'height', type: 'number', required: true, description: 'Image height in [1, 256].'},
      {
        name: 'depths',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One finite depth per Gaussian. Nearer rows have smaller depths.'
      },
      {
        name: 'targetColors',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Reference linear RGB in [0, 1], with x varying fastest.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Persistent Adam update budget across submissions, from 1 to 10000.'
      },
      {
        name: 'optimizerParameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Live packed Adam settings, including learningRate and epsilon.'
      },
      {
        name: 'output',
        type: 'GPUSplatTrainingStepOutput',
        required: true,
        description: 'Image, loss, gradients, status and in-place optimizer state.'
      }
    ],
    outputs: [
      {
        name: 'renderedColors',
        type: "GraphDataView<'float32x3'>",
        description: 'Pre-update linear RGB. Provisional if status.complete is zero.'
      },
      {
        name: 'loss',
        type: "GraphDataView<'float32'>",
        description: 'Pre-update mean RGB L1 loss. NaN if incomplete.'
      },
      {
        name: 'gradients',
        type: "GraphDataView<'float32'>",
        description: 'Nine physical gradients per splat in source order. NaN if incomplete.'
      },
      {
        name: 'optimizerGradients',
        type: "GraphDataView<'float32'>",
        description: 'Nine gradients per splat in the optimizer weights format.'
      },
      {
        name: 'status',
        type: 'GPUSplatTrainingStepStatus',
        description: 'Completeness, invalid count, candidate overflow and approximation.'
      },
      {
        name: 'optimizer',
        type: "GPUSplatTrainingStepOutput['optimizer']",
        description: 'In-place weights, moments, loss history and Adam status.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatTrainingStep, type GPUSplatTrainingStepProps
} from '@luma-contributors/analysis/splat-analysis';

// Supply packed views on graph. Start with weights, zero moments and zero Adam status.
export function addTrainingStep<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Omit<GPUSplatTrainingStepProps, 'search'>
) {
  const step = new GPUSplatTrainingStep({...props, search: 'exhaustive'});
  graph.add(step);
  return step;
}`,
    preview: {
      kind: 'raster',
      caption: 'Tune one Adam update from deterministic illustrative weights.'
    },
    related: ['splat-frame', 'splat-contribution'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'gpu-splat-training-projection',
    symbol: 'GPUSplatTrainingProjection',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Training Projection',
    summary: 'Projects 3D Gaussian means and covariances into the projected splat training layout.',
    explanation:
      'A perspective camera projects at most 256 local Cartesian Gaussians. The pinhole Jacobian maps each positive-definite covariance into a screen-space ellipse with no added blur. Each rejected row publishes zero validity and NaN weights and depth.',
    interpretation: {
      summary: 'The outlines show where two standard deviations of each projected Gaussian land.',
      cautions: [
        {
          text: 'Position and translation magnitudes are capped at 65536, and covariance words at 1048576.'
        },
        {
          text: 'Focal lengths must be positive and at most 4096 pixels, and principal point components must be within ±16384 pixels. Depth must be above 1/256 scene units and strictly inside the clip interval.'
        },
        {
          text: 'The projected trainer caps magnitudes at 16384 for centers, 3 for Cholesky log diagonals, 16 for skew and RGB, and 32 for the opacity logit.'
        },
        {text: 'The covariance checks can reject rows near the arithmetic limits.'}
      ]
    },
    dataTypes: {input: ['splats', 'table'], output: ['table']},
    useCases: ['transform', 'model'],
    domains: ['three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed scene centers, one per splat, with 1–256 source rows.'
      },
      {
        name: 'covariances',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Six covariance words per splat: xx, xy, xz, yy, yz, zz.'
      },
      {
        name: 'camera',
        type: "GraphDataView<'float32'>",
        required: true,
        description: '24 words from getGPUSplatCameraParameterValues for a perspective camera.'
      },
      {
        name: 'appearance',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'Linear RGB and opacity logit per splat.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Optional native Cartesian scene context.'
      },
      {
        name: 'output',
        type: 'GPUSplatTrainingProjectionOutput',
        required: true,
        description: 'Caller-owned views for projected rows and status.'
      }
    ],
    outputs: [
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Nine projected training weight words per splat.'
      },
      {name: 'depths', type: "GraphDataView<'float32'>", description: 'Camera z per source splat.'},
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for each accepted row and zero for each rejected row.'
      },
      {
        name: 'status',
        type: 'GPUSplatTrainingProjectionStatus',
        description: 'Complete, invalid count and first-order approximation flag.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatTrainingProjection, type GPUSplatTrainingProjectionProps
} from '@luma-contributors/analysis/splat-analysis';

export function addProjection<Parameters>(
  graph: GPUCommandGraph<Parameters>, props: GPUSplatTrainingProjectionProps
) {
  const projection = new GPUSplatTrainingProjection(props);
  graph.add(projection);
  return projection.output;
}`,
    preview: {kind: 'lines', caption: 'Two projected covariance outlines and the principal point.'},
    related: ['gpu-splat-training-step', 'gpu-splat-training-projection-adjoint', 'splat-frame'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'gpu-splat-training-projection-adjoint',
    symbol: 'GPUSplatTrainingProjectionAdjoint',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Training Projection Adjoint',
    summary: 'Pulls projected Gaussian gradients back to world means, covariances and the camera.',
    explanation:
      'Reuse the scene, packed perspective camera and validity from the matching forward projection. Supply physical screen mean and covariance gradients, with optional camera-z adjoints. The camera sums round once after exact integer accumulation of the row contributions.',
    interpretation: {
      summary: 'The plot shows ten camera derivative components for an illustrative loss.',
      cautions: [
        {
          text: 'The forward bounds apply, including 256 splats and strict depth clipping. The derivative holds support, order, clipping and validity decisions fixed.'
        },
        {
          text: 'The estimated pullback intermediate must be at most 2^126 and each camera term within ±2^118.'
        },
        {
          text: 'A rejected row publishes NaN scene gradients and withholds the entire camera result. Other accepted scene gradients are still written.'
        },
        {
          text: 'The caller manages 3D parameter updates. Densification and production indexing remain open.'
        }
      ]
    },
    dataTypes: {input: ['splats', 'table'], output: ['table']},
    useCases: ['model'],
    domains: ['three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'The original packed scene centers.'
      },
      {
        name: 'covariances',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'The original packed symmetric scene covariances.'
      },
      {
        name: 'camera',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'The same packed perspective camera as the forward pass.'
      },
      {
        name: 'projectionValidity',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Per-row validity from the forward pass of this submission.'
      },
      {
        name: 'projectedGradients',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'The physical gradient layout of GPUSplatTrainingStep.output.gradients.'
      },
      {
        name: 'depthAdjoints',
        type: "GraphDataView<'float32'>",
        default: 'zero when omitted',
        description: 'Optional camera-z loss derivative per splat.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Optional native Cartesian context matching the forward pass.'
      },
      {
        name: 'output',
        type: 'GPUSplatTrainingProjectionAdjointOutput',
        required: true,
        description: 'Caller-owned scene gradients, camera gradients and status.'
      }
    ],
    outputs: [
      {
        name: 'gradients',
        type: "GraphDataView<'float32'>",
        description: 'World mean xyz and six covariance derivatives per source splat.'
      },
      {
        name: 'cameraGradients',
        type: "GraphDataView<'float32'>",
        description: 'Ten summed rotation, translation and intrinsic derivatives.'
      },
      {
        name: 'status',
        type: 'GPUSplatTrainingProjectionStatus',
        description: 'Complete, invalid count and first-order approximation flag.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatTrainingProjectionAdjoint, type GPUSplatTrainingProjectionAdjointProps
} from '@luma-contributors/analysis/splat-analysis';

// Bind the matching forward validity and physical gradients from the loss producer.
export function addProjectionAdjoint<Parameters>(
  graph: GPUCommandGraph<Parameters>, props: GPUSplatTrainingProjectionAdjointProps
) {
  const adjoint = new GPUSplatTrainingProjectionAdjoint(props);
  graph.add(adjoint);
  return adjoint.output;
}`,
    preview: {
      kind: 'regression',
      caption: 'Camera gradient components from fixed illustrative adjoints.'
    },
    related: ['gpu-splat-training-projection', 'gpu-splat-training-step'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-view-color',
    symbol: 'GPUSplatViewColor',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat View Color',
    summary:
      'Evaluates spherical-harmonic color for each Gaussian in the coefficients’ training color space.',
    explanation:
      'Move the camera to see how the color of a fixed scene changes with its viewing direction. Each Gaussian uses its own camera-to-center direction and keeps its scene opacity in a separate column. The preview uses synthetic coefficients over a mountain surface.',
    dataTypes: {input: ['splats', 'table'], output: ['table']},
    useCases: ['classify'],
    domains: ['three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed XYZ Gaussian centers in the same local frame as the camera.'
      },
      {
        name: 'degree',
        type: 'GPUSplatSHDegree',
        required: true,
        description: 'Highest stored degree, from 0 to 3. Fixed at construction.'
      },
      {
        name: 'coefficients',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed RGB triplets, ordered by degree and order, with raw DC first.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Three cameraPosition words from getGPUSplatViewColorParameterValues.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'A nonzero row keeps its Gaussian for evaluation.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Native planar context for the local Cartesian positions.'
      },
      {
        name: 'output',
        type: 'GPUSplatViewColorOutput',
        required: true,
        description: 'Separate writable views for colors, validity and the invalid count.'
      }
    ],
    outputs: [
      {
        name: 'colors',
        type: "GraphDataView<'float32x4'>",
        description: 'RGB in the coefficients’ training color space, alpha one on valid rows.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable color. Zero for a masked or invalid row.'
      },
      {
        name: 'status',
        type: "GPUSplatViewColorOutput['status']",
        description: 'One uint32 invalidCount word for unmasked invalid rows.'
      }
    ],
    example: `import {
  GPUSplatViewColor, getGPUSplatViewColorParameterValues
} from '@luma-contributors/analysis/splat-analysis';

// cameraBuffer backs the three-word parameters view. All views belong to graph.
cameraBuffer.write(getGPUSplatViewColorParameterValues({cameraPosition: [0, -450, 740]}));
graph.add(new GPUSplatViewColor({
  positions, degree: 1, coefficients, parameters,
  output: {colors, validity, status: {invalidCount}}
}));`,
    preview: {
      kind: 'terrain',
      caption: 'Move the camera over a fixed mountain to see the directional colors.'
    },
    related: ['splat-frame', 'splat-orthomosaic', 'splat-transform'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-relight',
    symbol: 'GPUSplatRelight',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Relighting',
    summary: 'Relights each Gaussian under a directional sun and diffuse sky.',
    explanation:
      'Aim the sun over synthetic terrain and adjust the direct beam or sky brightness. ' +
      'Material shading uses Lambert and GGX with optional sun and sky visibility. ' +
      'The captured-color ratio assumes the original light and can retain baked radiance.',
    dataTypes: {input: ['splats', 'table'], output: ['table']},
    useCases: ['model'],
    domains: ['three-d'],
    params: [
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Oriented local normals in Gaussian row order, with +z up.'
      },
      {
        name: 'albedo',
        type: "GraphDataView<'float32x4'>",
        description: 'Linear base RGBA in material mode, supplied with positions.'
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Gaussian centers for perspective view directions in material mode.'
      },
      {
        name: 'colors',
        type: "GraphDataView<'float32x4'>",
        description: 'Captured linear RGBA for the ratio route, with assumed capture lighting.'
      },
      {
        name: 'solarExposure',
        type: 'GPUSplatRelightSolarInput',
        description: 'Transmittance and status for one sun direction with incidence none.'
      },
      {
        name: 'skyView',
        type: 'GPUSplatRelightSkyInput',
        description: 'Cosine-weighted sky visibility and status for the same normals.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Live sunDirection, sunIrradiance, skyRadiance, eye and original light.'
      },
      {
        name: 'output',
        type: 'GPUSplatRelightOutput',
        required: true,
        description: 'Caller-owned linear RGBA, validity and four scalar status words.'
      }
    ],
    outputs: [
      {
        name: 'colors',
        type: "GraphDataView<'float32x4'>",
        description: 'Relit linear RGBA with source alpha. RGB can exceed one.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable row. Zero for a masked or invalid row.'
      },
      {
        name: 'status',
        type: "GPUSplatRelightOutput['status']",
        description: 'approximation, candidateOverflow, inputIncomplete and invalidCount.'
      }
    ],
    example: `import {
  GPUSplatRelight, getGPUSplatRelightParameterValues, getSplatSunDirection
} from '@luma-contributors/analysis/splat-analysis';

// The scene uses east, north, up. lightBuffer backs the 13-word parameters view.
const {direction} = getSplatSunDirection({
  longitudeDegrees: -122.4, latitudeDegrees: 37.8, date: Date.UTC(2026, 5, 21, 19)
});
lightBuffer.write(getGPUSplatRelightParameterValues({
  sunDirection: direction, sunIrradiance: 3.2, skyRadiance: 0.19,
  cameraPosition: [0, 0, 2400]
}));
graph.add(new GPUSplatRelight({
  normals, positions, albedo, parameters,
  output: {colors, validity, status: {approximation, candidateOverflow, inputIncomplete, invalidCount}}
}));`,
    preview: {
      kind: 'terrain',
      caption: 'Aim the sun to relight the synthetic ridge and sweep its shadows.'
    },
    related: ['splat-solar-exposure', 'splat-sky-view-factor', 'splat-shape-statistics'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-coverage',
    symbol: 'GPUSplatCoverage',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Coverage',
    summary: 'Measures accumulated opacity and remaining transmittance at each pixel.',
    explanation:
      'Use opacity or validity to spot gaps in other rasters from the same camera. ' +
      'The walk multiplies the remaining transparency of each accepted splat. ' +
      'The bounded result reports capacity loss in `candidateOverflow` and projection precision culls in `precisionCullCount`.',
    dataTypes: {input: ['splats'], output: ['raster']},
    useCases: ['measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'GPUSplatFrame.port of a perspective, orthographic or slice frame.'
      },
      {
        name: 'output',
        type: 'GPUSplatCoverageOutput',
        required: true,
        description: 'Requires opacity and status.candidateOverflow in separate buffers.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest alpha a splat needs to contribute to the blend.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest accumulated opacity that can mark a pixel valid.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Two per-frame thresholds from getGPUSplatCoverageParameterValues.'
      },
      {
        name: 'maximumTileSplats',
        type: 'number',
        default: '4096',
        description: 'Compile-time cap on tile candidates inspected per pixel.'
      }
    ],
    outputs: [
      {
        name: 'opacity',
        type: "GraphDataView<'float32'>",
        description: 'One minus transmittance, or zero if no splat contributes.'
      },
      {
        name: 'transmittance',
        type: "GraphDataView<'float32'>",
        description: 'Product of one minus alpha over contributing splats.'
      },
      {
        name: 'alphaSum',
        type: "GraphDataView<'float32'>",
        description: 'Sum of capped alphas without transmittance weighting. Can exceed one.'
      },
      {
        name: 'count',
        type: "GraphDataView<'uint32'>",
        description: 'Number of contributing rows visited before the walk stops.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One if positive weight contributed and opacity meets minimumOpacity.'
      },
      {
        name: 'status',
        type: "GPUSplatCoverageOutput['status']",
        description: 'Pair and tile capacity flags and the frame’s precision cull count.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatCoverage, type GPUSplatCoverageOutput, type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';

// Pass the port of a frame already on graph. Buffer allocation guide
// /docs/api#shared-first-run-lifecycle
// Each raster and status scalar needs its own backing buffer, separate from the inputs.
// Allocate width * height rows per raster and one uint32 row for candidateOverflow.
export function addCoverage<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  frame: GPUSplatFramePort,
  output: GPUSplatCoverageOutput
) {
  const coverage = new GPUSplatCoverage({frame, minimumOpacity: 0.2, output});
  graph.add(coverage);
  return coverage;
}`,
    preview: {
      kind: 'raster',
      seed: 93101,
      caption: 'Synthetic lake-bed opacity is 0.18 per splat. Ground opacity is 0.55.'
    },
    related: ['splat-frame', 'splat-depth', 'splat-orthomosaic'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-depth',
    symbol: 'GPUSplatDepth',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Depth',
    summary:
      'Depth of the visible surface through every pixel of a splat frame, by four definitions.',
    explanation:
      'Use it to measure a splat scene from a camera: request the weighted mean, the median, the first surface or the heaviest contributor of the front-to-back blend. First surface suits thin or translucent cover; the mean is smooth but can float between layers. Pixels under `minimumOpacity` are invalid.',
    dataTypes: {input: ['splats'], output: ['raster']},
    useCases: ['measure', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'GPUSplatFrame.port of a perspective or orthographic frame.'
      },
      {
        name: 'firstSurfaceOpacity',
        type: 'number',
        default: '0.5',
        description: 'Accumulated opacity that marks the first surface, in [0, 1].'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest final accumulated opacity of a valid pixel.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest alpha a splat needs to take part in the blend.'
      },
      {
        name: 'splatDepth',
        type: "'center' | 'ray-maximum'",
        default: "'center'",
        description: 'Centre depth, or the density peak along the pixel ray (needs scene).'
      },
      {
        name: 'depthKind',
        type: "'z' | 'range'",
        default: "'z'",
        description: 'Camera z, or distance along the pixel ray (perspective only).'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Per-frame thresholds from getGPUSplatDepthParameterValues.'
      },
      {
        name: 'maximumTileSplats',
        type: 'number',
        default: '4096',
        description: 'Cap on the candidates walked per pixel; compile-time.'
      }
    ],
    outputs: [
      {
        name: 'expected',
        type: 'GPUSplatDepthRaster',
        description: 'Weight-normalized mean depth with a validity raster.'
      },
      {
        name: 'median',
        type: 'GPUSplatDepthRaster',
        description: 'Depth where the remaining transmittance first reaches 0.5.'
      },
      {
        name: 'firstSurface',
        type: 'GPUSplatDepthRaster',
        description: 'Depth where accumulated opacity first reaches firstSurfaceOpacity.'
      },
      {
        name: 'maximumWeight',
        type: 'GPUSplatDepthRaster',
        description: 'Depth of the largest blending weight.'
      },
      {
        name: 'status',
        type: "GPUSplatDepthOutput['status']",
        description: 'Pair and tile capacity flags, precision culls and optional invalid count.'
      }
    ],
    example: `import {
  GPUSplatDepth, getGPUSplatDepthParameterValues
} from '@luma-contributors/analysis/splat-analysis';

// frame: a GPUSplatFrame already added to graph. Depth and validity views have
// width * height rows; candidateOverflow is a one-row uint32 view.
settingsBuffer.write(getGPUSplatDepthParameterValues({firstSurfaceOpacity: 0.5}));
const depth = new GPUSplatDepth({
  frame: frame.port,
  parameters, // per-frame thresholds: no recompile when they change
  output: {
    expected: {depth: expectedDepth, validity: expectedValidity},
    firstSurface: {depth: surfaceDepth, validity: surfaceValidity},
    status: {candidateOverflow}
  }
});
graph.add(depth);
// depth.port.firstSurface carries depthKind and statistic for the next contributor`,
    preview: {
      kind: 'terrain',
      seed: 9302,
      caption: 'First-surface depth of a mountain scene from a perspective camera.'
    },
    related: ['splat-frame'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-normals',
    symbol: 'GPUSplatNormals',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Surface Normals',
    summary: 'Estimates the direction of the visible surface at each pixel of a splat scene.',
    explanation:
      'Use covariance when the splats’ shortest axes describe the surface, or depth when you ' +
      'want orientation from the local shape of a camera-z raster. ' +
      'Both methods face normals toward the camera and mark pixels where a normal is undefined.',
    dataTypes: {input: ['splats', 'raster'], output: ['raster']},
    useCases: ['measure', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'method',
        type: "'covariance' | 'depth'",
        required: true,
        description: 'Blend splat shortest axes or use differences of unprojected depth.'
      },
      {
        name: 'space',
        type: "'camera' | 'scene'",
        required: true,
        description: 'Use camera axes (right, down, forward) or the original scene axes.'
      },
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        description: 'Required for covariance. Use a perspective or orthographic frame.'
      },
      {
        name: 'scene',
        type: 'GPUSplatScene',
        description: 'Required for covariance. Use the same scene as the frame.'
      },
      {
        name: 'depthRaster',
        type: 'GPUSplatDepthRasterPort',
        description: 'Typed camera-z depth input with validity, camera and loss views.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '1 / 255',
        description: 'Covariance normal cutoff. Depth demo applies this in GPUSplatDepth.'
      },
      {
        name: 'maximumSphericity',
        type: 'number',
        default: '1',
        description: 'Largest shortest-to-longest scale ratio for covariance normal weights.'
      },
      {
        name: 'discontinuityThreshold',
        type: 'number',
        default: 'disabled',
        description: 'Rejects neighbours whose relative change in camera z exceeds this value.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        description: 'Unit XYZ vector per pixel in the chosen space. Zero when invalid.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One where a normal is usable, zero elsewhere.'
      },
      {
        name: 'status',
        type: "{candidateOverflow: GraphDataView<'uint32'>}",
        description: 'candidateOverflow flags frame or tile loss, or loss from depth input.'
      }
    ],
    example: `import {GPUSplatDepth, GPUSplatNormals}
  from '@luma-contributors/analysis/splat-analysis';
// frame was added to graph using scene. Give each producer separate output views.
graph.add(new GPUSplatNormals({
  method: 'covariance',
  space: 'scene',
  frame: frame.port,
  scene,
  output: {normals, validity, status: {candidateOverflow}}
}));

const depth = new GPUSplatDepth({
  frame: frame.port,
  output: {
    expected: {depth: expectedDepth, validity: depthValidity},
    status: {candidateOverflow: depthOverflow}
  }
});
graph.add(depth);
graph.add(new GPUSplatNormals({
  id: 'depth-normals', method: 'depth',
  space: 'scene',
  depthRaster: depth.port.expected,
  output: depthNormalOutput // distinct normals, validity and status buffers
}));`,
    preview: {
      kind: 'terrain',
      seed: 9472,
      caption: 'Surface direction in a north-up view of the synthetic mountain survey.'
    },
    related: ['splat-frame', 'splat-depth', 'splat-depth-to-point-cloud', 'splat-principal-axes'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-depth-variance',
    symbol: 'GPUSplatDepthVariance',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Depth Variance',
    summary: 'Measures blend-weighted depth spread and flags ambiguity at each pixel.',
    explanation:
      'Pair it with a depth raster to find pixels that blend separated depths. ' +
      'Supply validity, both status scalars and at least one of the five optional rasters. ' +
      'An over-cap tile list or frame loss sets `candidateOverflow` even when pixels remain valid.',
    dataTypes: {input: ['splats'], output: ['raster']},
    useCases: ['measure', 'find-patterns'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'GPUSplatFrame.port of a perspective or orthographic frame.'
      },
      {
        name: 'splatDepth',
        type: "'center' | 'ray-maximum'",
        default: "'center'",
        description: 'Samples centre depth or the Gaussian peak along the pixel ray.'
      },
      {
        name: 'scene',
        type: 'GPUSplatScene',
        description: 'Original scene in frame row order, required for ray-maximum only.'
      },
      {
        name: 'depthKind',
        type: "'z' | 'range'",
        default: "'z'",
        description: 'Camera z, or signed ray range for perspective frames.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest alpha a splat needs to contribute to the blend.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest final accumulated opacity for a valid pixel.'
      },
      {
        name: 'layerGap',
        type: 'number',
        default: '0.25',
        description: 'A gap strictly above this size in scene units starts a layer.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Eight per-frame settings from getGPUSplatDepthVarianceParameterValues.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'variance',
        type: "GraphDataView<'float32'>",
        description: 'Blend-weighted population variance in squared scene units.'
      },
      {
        name: 'standardDeviation',
        type: "GraphDataView<'float32'>",
        description: 'Square root of the variance, in scene units.'
      },
      {
        name: 'interval',
        type: "GraphDataView<'float32'>",
        description: 'Depth at 84% minus depth at 16% of the opacity reached by the walk.'
      },
      {
        name: 'layerCount',
        type: "GraphDataView<'uint32'>",
        description: 'Layers separated by depth gaps between consecutive eligible visits.'
      },
      {
        name: 'ambiguity',
        type: "GraphDataView<'uint32'>",
        description: 'Bits flag low opacity, layering, high dispersion, truncation or failure.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One when contributing weight, opacity and statistics are usable.'
      },
      {
        name: 'status',
        type: "GPUSplatDepthVarianceOutput['status']",
        description: 'ambiguousCount omits low-opacity-only pixels. candidateOverflow flags loss.'
      }
    ],
    example: `import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatDepthVariance, type GPUSplatDepthVarianceOutput, type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';

// Pass the port of a frame already on graph. Buffer allocation guide
// /docs/api#shared-first-run-lifecycle
// Each raster and status scalar needs its own backing buffer, separate from the inputs.
// Allocate width * height rows per raster and one uint32 row per status scalar.
export function addDepthVariance<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  frame: GPUSplatFramePort,
  output: GPUSplatDepthVarianceOutput & {variance: GraphDataView<'float32'>}
) {
  const dispersion = new GPUSplatDepthVariance({frame, layerGap: 0.5, output});
  graph.add(dispersion);
  return dispersion.port; // Carries variance and its sampling definition for surface pairing.
}`,
    preview: {
      kind: 'terrain',
      seed: 93102,
      caption: 'Synthetic mountain depth spread and layers split at gaps above 0.25 m.'
    },
    related: ['splat-depth', 'splat-frame', 'splat-change-detection'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-attribute-raster',
    symbol: 'GPUSplatAttributeRaster',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Attribute Raster',
    summary: 'Rasterizes per-splat attributes or the strongest contributor at each pixel.',
    explanation:
      'Request at least one of `values`, `dominantRows` or `dominantSemanticIds`. ' +
      'Use a weighted mean for numeric attributes or a premultiplied sum for color. ' +
      'Nonfinite tuples still affect visibility, so use `valueValidity` to check the blend.',
    dataTypes: {input: ['splats'], output: ['raster']},
    useCases: ['summarize', 'classify'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'Perspective, orthographic or slice frame.'
      },
      {
        name: 'attribute',
        type: "GraphDataView<'float32' | 'float32x2' | 'float32x3' | 'float32x4'>",
        description: 'One tuple per scene row, paired with output.values.'
      },
      {
        name: 'components',
        type: '1 | 2 | 3 | 4',
        default: '1',
        description: 'Number of components per attribute tuple.'
      },
      {
        name: 'normalization',
        type: "'opacity' | 'none'",
        default: "'opacity'",
        description: 'Weighted mean with opacity normalization, or premultiplied sum.'
      },
      {
        name: 'scene',
        type: "Pick<GPUSplatScene, 'semanticIds'>",
        description: 'Provide semanticIds in scene row order to request dominantSemanticIds.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest alpha a splat needs to qualify.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest accumulated opacity of a valid pixel.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Two per-frame thresholds from getGPUSplatAttributeRasterParameterValues.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'values',
        type: "GraphDataView<'float32' | 'float32x2' | 'float32x3' | 'float32x4'>",
        description: 'Blended values in the same format as attribute, zero when unusable.'
      },
      {
        name: 'valueValidity',
        type: "GraphDataView<'uint32'>",
        description: 'One where values contains a usable numeric blend.'
      },
      {
        name: 'dominantRows',
        type: "GraphDataView<'uint32'>",
        description: 'Row with the largest blending weight, or 0xffffffff if missing.'
      },
      {
        name: 'dominantSemanticIds',
        type: "GraphDataView<'uint32'>",
        description: 'Class of the dominant row, or 0xffffffff if missing.'
      },
      {
        name: 'semanticWeight',
        type: "GraphDataView<'float32'>",
        description: 'Dominant class’s share of total weight. Requires dominantSemanticIds.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'Bit 0 marks valid opacity. Bits 1 to 3 diagnose numeric blend issues.'
      },
      {
        name: 'status',
        type: "{candidateOverflow: GraphDataView<'uint32'>}",
        description: 'candidateOverflow flags frame loss or a tile that exceeds the walk cap.'
      }
    ],
    example: `import {GPUSplatAttributeRaster} from '@luma-contributors/analysis/splat-analysis';

// frame was added to graph. colors is float32x4 in scene row order with alpha 1.
// semanticIds is one uint32 class per splat. Output views have width * height rows,
// except candidateOverflow, a one-row uint32 view.
graph.add(new GPUSplatAttributeRaster({
  frame: frame.port,
  scene: {semanticIds},
  attribute: colors,
  components: 4,
  normalization: 'none',
  output: {
    values: blendedColors,
    dominantSemanticIds: classes,
    validity,
    status: {candidateOverflow}
  }
}));`,
    preview: {
      kind: 'raster',
      seed: 9471,
      caption: 'Blended color and dominant land-cover classes in a synthetic mountain survey.'
    },
    related: ['splat-frame', 'splat-coverage', 'splat-contribution', 'splat-orthomosaic'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-contribution',
    symbol: 'GPUSplatContribution',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Contribution',
    summary: 'Scores each Gaussian splat by its contribution to one or more camera views.',
    explanation:
      'Use it before pruning a scene for a chosen set of views. The keep mask tests both the summed and strongest per-pixel blending weights. If candidates are lost, the scores are partial and the mask keeps every eligible splat.',
    dataTypes: {input: ['splats'], output: ['splats', 'table']},
    useCases: ['measure', 'summarize'],
    domains: ['three-d'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'Per-tile scene row IDs in depth order, with ties by scene row.'
      },
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed scene used to build the frame, in the same row order.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest alpha that takes part in pixel blending, in [0, 1].'
      },
      {
        name: 'minimumWeight',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest summed blending weight to keep, in pixel units.'
      },
      {
        name: 'minimumMaximumWeight',
        type: 'number',
        default: '0',
        description: 'Smallest peak blending weight to keep, in [0, 1].'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Three packed threshold values that override the literal settings.'
      },
      {
        name: 'maximumTileSplats',
        type: 'number',
        default: '4096',
        description: 'Cap on listed candidates inspected per pixel.'
      },
      {
        name: 'output',
        type: 'GPUSplatContributionOutput',
        required: true,
        description: 'Caller-owned per-row columns and status scalars in separate buffers.'
      }
    ],
    outputs: [
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Sum of blending weights per splat, in pixel units.'
      },
      {
        name: 'pixelCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Number of qualifying pixel visits per splat.'
      },
      {
        name: 'maximumWeights',
        type: "GraphDataView<'float32'>",
        description: 'Greatest blending weight at any visited pixel per splat.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: '1 for eligible rows passing both cutoffs, or all eligible rows on loss.'
      },
      {
        name: 'status',
        type: "GPUSplatContributionOutput['status']",
        description: 'keptCount tallies the mask. candidateOverflow flags partial scores.'
      }
    ],
    example: `import {GPUSplatContribution} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// graph already contains frame, a GPUSplatFrame built from scene.
const rowCount = scene.positions.length;
const mask = createTransientView(graph, 'keep-splat', 'uint32', rowCount);
graph.add(new GPUSplatContribution({
  frame: frame.port,
  scene,
  minimumWeight: 0.25,
  output: {
    weights: createTransientView(graph, 'splat-weight', 'float32', rowCount),
    pixelCounts: createTransientView(graph, 'splat-visits', 'uint32', rowCount),
    maximumWeights: createTransientView(graph, 'splat-peak', 'float32', rowCount),
    mask,
    status: {
      keptCount: createTransientView(graph, 'splat-kept', 'uint32', 1),
      candidateOverflow: createTransientView(graph, 'splat-loss', 'uint32', 1)
    }
  }
}));
// Use mask as scene.mask in a downstream frame or selection.`,
    preview: {
      kind: 'point-cloud',
      seed: 9307,
      caption: 'Synthetic survey with kept splats colored by summed weight in pixel units.'
    },
    related: ['splat-frame', 'splat-coverage', 'splat-selection'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-feature-lifting',
    symbol: 'GPUSplatFeatureLifting',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Feature Lifting',
    summary: 'Labels Gaussian splats from features or foreground masks in calibrated camera views.',
    explanation:
      'Use calibrated camera images to attach scores to Gaussian scene rows. Blending weights combine mask votes or average pixel features for a cosine query. Check completeness for candidate loss, projection culls, excluded views or numerical loss.',
    dataTypes: {input: ['splats', 'raster', 'table'], output: ['table']},
    useCases: ['classify', 'summarize'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'mode',
        type: "'feature' | 'mask'",
        required: true,
        description: 'Compare averaged features to a query or combine weighted foreground votes.'
      },
      {
        name: 'views',
        type: 'readonly GPUSplatFeatureLiftingView[]',
        required: true,
        description: 'Up to 64 frame ports with pixel values on their original grids.'
      },
      {
        name: 'featureCount',
        type: 'number',
        description: 'Feature mode requires the common channel count, between 1 and 1024.'
      },
      {
        name: 'query',
        type: "GraphDataView<'float32'>",
        description: 'Feature mode requires a packed query in the same embedding basis.'
      },
      {
        name: 'minimumSimilarity',
        type: 'number',
        default: '0.5',
        description: 'Inclusive cosine cutoff for foreground in feature mode.'
      },
      {
        name: 'minimumMaskVote',
        type: 'number',
        default: '0.5',
        description: 'Inclusive foreground weight fraction cutoff in mask mode.'
      },
      {
        name: 'maskLogitThreshold',
        type: 'number',
        default: '0',
        description: 'Mask logits strictly above this cutoff vote foreground.'
      },
      {
        name: 'output',
        type: 'GPUSplatFeatureLiftingOutput',
        required: true,
        description: 'Separate packed destinations in Gaussian row order and scalar status views.'
      }
    ],
    outputs: [
      {
        name: 'weightSum',
        type: "GraphDataView<'float32'>",
        description: 'Total usable blending weight for each Gaussian.'
      },
      {
        name: 'scores',
        type: "GraphDataView<'float32'>",
        description: 'Cosine similarity or foreground vote fraction. NaN when undefined.'
      },
      {
        name: 'labels',
        type: "GraphDataView<'uint32'>",
        description: '0 for background, 1 for foreground, or 0xffffffff for a missing score.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: '1 where a score and label are available. 0 where they are undefined.'
      },
      {
        name: 'mean',
        type: "GraphDataView<'float32'>",
        description: 'Feature-mode mean vectors with contiguous channels per Gaussian.'
      },
      {
        name: 'status',
        type: "GPUSplatFeatureLiftingOutput['status']",
        description: 'Capacity loss, precision culls, input failure and completeness.'
      }
    ],
    example: `import {GPUSplatFeatureLifting} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// frame is a GPUSplatFrame already added to graph.
// maskLogits is one packed float32 logit per pixel of frame.port.
const rowCount = frame.port.rowCount;
graph.add(new GPUSplatFeatureLifting({
  mode: 'mask',
  views: [{frame: frame.port, values: maskLogits}],
  minimumMaskVote: 0.6,
  output: {
    weightSum: createTransientView(graph, 'lifting-weight', 'float32', rowCount),
    scores: createTransientView(graph, 'lifting-score', 'float32', rowCount),
    labels: createTransientView(graph, 'lifting-label', 'uint32', rowCount),
    validity: createTransientView(graph, 'lifting-valid', 'uint32', rowCount),
    status: {
      candidateOverflow: createTransientView(graph, 'lifting-loss', 'uint32', 1),
      precisionCullCount: createTransientView(graph, 'lifting-culls', 'uint32', 1),
      inputIncomplete: createTransientView(graph, 'lifting-input-loss', 'uint32', 1),
      complete: createTransientView(graph, 'lifting-complete', 'uint32', 1),
      approximation: createTransientView(graph, 'lifting-approximation', 'uint32', 1)
    }
  }
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 20261127,
      caption: 'Synthetic survey with foreground splats from two illustrative camera masks.'
    },
    related: [
      'splat-frame',
      'splat-contribution',
      'image-segment-anything',
      'image-dense-features'
    ],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-semantic-components',
    symbol: 'GPUSplatSemanticComponents',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Semantic Components',
    summary: 'Groups neighboring Gaussians by equal labels or a lifted score cutoff.',
    explanation:
      'Group one packed Gaussian page using scene-order links and equal labels or an inclusive score cutoff. ' +
      'At convergence each component is identified by its smallest row index. ' +
      'Check completeness before using the partition.',
    interpretation: {
      summary: 'Matching IDs identify groups within the supplied page.',
      cautions: [
        {
          text: 'Caps are 524,288 rows, 64 neighbor slots per row and 64 rounds. Filtered adjacency uses up to 128 MiB, subject to device storage limits. Nonempty inputs require support for 256 invocations and an X workgroup size of at least 256.'
        },
        {
          text: 'Score mode supports normal float32 values in [-1, 1] and signed zeros. Subnormal scores are missing. Invalid runtime cutoffs exclude all rows and clear completeness.'
        },
        {text: 'A round-budget exit publishes provisional IDs. Cross-page merging remains open.'}
      ]
    },
    dataTypes: {input: ['splats', 'network', 'table'], output: ['table']},
    useCases: ['find-patterns', 'classify'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'mode',
        type: "'labels' | 'scores'",
        required: true,
        description: 'Link equal labels or admit rows using an inclusive lifted score cutoff.'
      },
      {
        name: 'input',
        type: "GPUSplatSemanticComponentsProps['input']",
        required: true,
        description: 'Lifted labels or scores, with optional validity and producer certificate.'
      },
      {
        name: 'neighbors',
        type: 'GPUSplatNeighborsPort',
        required: true,
        description: 'Fixed-stride lists in scene row order with 1–64 slots per row.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero rows are eligible.'
      },
      {
        name: 'minimumSimilarity',
        type: 'number',
        default: '0.5',
        description: 'Inclusive score cutoff, a normal float32 in [-1, 1] or signed zero.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Score mode only. One live float32 cutoff takes precedence over the literal.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '32',
        description: 'Construction-time relaxation budget in [0, 64].'
      },
      {
        name: 'output',
        type: 'GPUSplatSemanticComponentsOutput',
        required: true,
        description: 'Separate packed buffers for IDs, counts per row and status.'
      }
    ],
    outputs: [
      {
        name: 'componentIds',
        type: "GraphDataView<'uint32'>",
        description: 'Minimum scene row at convergence. Excluded rows use 0xffffffff.'
      },
      {
        name: 'componentSizes',
        type: "GraphDataView<'uint32'>",
        description: 'Member count repeated at each admitted row. Excluded rows have size zero.'
      },
      {
        name: 'status',
        type: "GPUSplatSemanticComponentsOutput['status']",
        description: 'Component count, convergence, round budget, input loss and completeness.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatSemanticComponents,
  type GPUSplatFeatureLiftingOutput,
  type GPUSplatNeighborsPort,
  type GPUSplatSemanticComponentsOutput
} from '@luma-contributors/analysis/splat-analysis';

declare const graph: GPUCommandGraph;
declare const lifted: GPUSplatFeatureLiftingOutput;
declare const neighbors: GPUSplatNeighborsPort;
declare const output: GPUSplatSemanticComponentsOutput;

graph.add(new GPUSplatSemanticComponents({
  mode: 'scores',
  input: lifted,
  neighbors,
  minimumSimilarity: 0.5,
  output
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9307,
      caption: 'Synthetic neighbor graph with a below-cutoff bridge and a masked row.'
    },
    related: ['splat-feature-lifting', 'splat-clustering'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-codebook-encode',
    symbol: 'GPUSplatCodebookEncode',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Encode Splat Features',
    summary: 'Assigns each usable Gaussian feature to a codeword and packs two indices per word.',
    explanation:
      'Supply scene-ordered features and a dictionary in the same basis. The encoder chooses the greatest float32 cosine, with ties resolved by dictionary order. Use lifted validity and visibility weights to retain the coverage of the feature stage.',
    interpretation: {
      summary: 'Each color represents the codebook index assigned to that scene row.',
      cautions: [
        {
          text: 'Each view uses one packed binding. Limits are 4,194,304 rows, 1,024 components and 256 codewords, subject to the device binding limit.'
        },
        {
          text: 'A vector must be finite with at least one normal float32 component.'
        },
        {
          text: 'Quantization can change recall against the original features. Check completeness for local and inherited loss.'
        }
      ]
    },
    dataTypes: {input: ['splats', 'table'], output: ['table']},
    useCases: ['index'],
    domains: ['three-d'],
    params: [
      {
        name: 'rowCount',
        type: 'number',
        required: true,
        description: 'Number of scene rows.'
      },
      {
        name: 'featureCount',
        type: 'number',
        required: true,
        description: 'Components per vector.'
      },
      {
        name: 'codebookCount',
        type: 'number',
        required: true,
        description: 'Codewords in the dictionary.'
      },
      {
        name: 'features',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed scene features in original row order.'
      },
      {
        name: 'codebook',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed codewords in index order.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'Nonzero feature validity admits the row.'
      },
      {
        name: 'weightSum',
        type: "GraphDataView<'float32'>",
        description: 'Positive finite visibility weight admits the row.'
      },
      {
        name: 'output',
        type: 'GPUSplatCodebookEncodeOutput',
        required: true,
        description: 'Caller-owned code and status views.'
      }
    ],
    outputs: [
      {
        name: 'codes',
        type: "GraphDataView<'uint32'>",
        description: 'Two uint16 indices per word, with 0xffff for no data or odd padding.'
      },
      {
        name: 'status',
        type: 'GPUSplatCodebookStatus',
        description: 'Complete, inputIncomplete and approximation evidence.'
      }
    ],
    example: `import {GPUSplatCodebookEncode} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// features and codebook are packed float32 views on graph.
const codes = createTransientView(graph, 'codes', 'uint32', Math.ceil(rowCount / 2));
const encodeStatus = {
  complete: createTransientView(graph, 'encode-complete', 'uint32', 1),
  inputIncomplete: createTransientView(graph, 'encode-input-incomplete', 'uint32', 1),
  approximation: createTransientView(graph, 'encode-approximation', 'uint32', 1)
};
graph.add(new GPUSplatCodebookEncode({
  rowCount, featureCount, codebookCount, codebook, features,
  output: {codes, status: encodeStatus}
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 1808,
      caption: 'Illustrative feature directions colored by assigned codeword.'
    },
    related: ['splat-feature-lifting', 'splat-codebook-query'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-codebook-query',
    symbol: 'GPUSplatCodebookQuery',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Query Splat Codes',
    summary: 'Scores a query against resident splat codes and preserves the original Gaussian IDs.',
    explanation:
      'Use the same dictionary order and basis as the encoder. Each scene row receives the float32 cosine of its decoded codeword and the query. Rank valid scores in scene order for ties.',
    interpretation: {
      summary:
        'Colors show float32 cosine on the decoded codeword, with larger values closer to the query.',
      cautions: [
        {
          text: 'Each view uses one packed binding. Limits are 4,194,304 rows, 1,024 components and 256 codewords, subject to the device binding limit.'
        },
        {
          text: 'A valid query is finite and includes a normal float32 component. Missing or unusable codes yield NaN and zero validity.'
        },
        {
          text: 'Recall against the original features depends on the supplied dictionary. Language calibration and ray-query composition remain open.'
        }
      ]
    },
    dataTypes: {input: ['splats', 'table'], output: ['table']},
    useCases: ['index'],
    domains: ['three-d'],
    params: [
      {
        name: 'rowCount',
        type: 'number',
        required: true,
        description: 'Number of scene rows.'
      },
      {
        name: 'featureCount',
        type: 'number',
        required: true,
        description: 'Components per vector.'
      },
      {
        name: 'codebookCount',
        type: 'number',
        required: true,
        description: 'Codewords in the dictionary.'
      },
      {
        name: 'codebook',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed codewords in the original dictionary order.'
      },
      {
        name: 'codes',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed scene indices in the encoder layout.'
      },
      {
        name: 'query',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One packed query in the codebook basis.'
      },
      {
        name: 'sourceIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Opaque source ID per Gaussian scene row.'
      },
      {
        name: 'output',
        type: 'GPUSplatCodebookQueryOutput',
        required: true,
        description: 'Caller-owned score, validity, ID and status views.'
      }
    ],
    outputs: [
      {
        name: 'scores',
        type: "GraphDataView<'float32'>",
        description: 'Cosines in [-1, 1] or NaN, in scene order.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One per scored row and zero for no data.'
      },
      {
        name: 'sourceIds',
        type: "GraphDataView<'uint32'>",
        description: 'Copied input IDs, including rows without a score.'
      },
      {
        name: 'status',
        type: 'GPUSplatCodebookStatus',
        description: 'Complete, inputIncomplete and approximation evidence.'
      }
    ],
    example: `import {GPUSplatCodebookQuery} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// Import the matching dictionary, packed codes, IDs and query as views on graph.
graph.add(new GPUSplatCodebookQuery({
  rowCount, featureCount, codebookCount, codebook, codes, query, sourceIds,
  output: {
    scores: createTransientView(graph, 'query-scores', 'float32', rowCount),
    validity: createTransientView(graph, 'query-validity', 'uint32', rowCount),
    sourceIds: createTransientView(graph, 'query-ids', 'uint32', rowCount),
    status: {
      complete: createTransientView(graph, 'query-complete', 'uint32', 1),
      inputIncomplete: createTransientView(graph, 'query-input-incomplete', 'uint32', 1),
      approximation: createTransientView(graph, 'query-approximation', 'uint32', 1)
    }
  }
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 1808,
      caption: 'Cosine scores on the decoded directions of illustrative Gaussian features.'
    },
    related: ['splat-codebook-encode', 'splat-feature-lifting'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-depth-to-point-cloud',
    symbol: 'GPUSplatDepthToPointCloud',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Depth to Point Cloud',
    summary: 'Unprojects valid camera-z pixels into scene-space 3D points.',
    explanation:
      'Pass `depthRaster` from `GPUSplatDepth` or provide raw camera and raster views. ' +
      'The live run uses first-surface depth, while expected depth can fall between surfaces. ' +
      'Use `stride` to thin the pixel grid and check `candidateOverflow` for upstream loss.',
    dataTypes: {input: ['raster'], output: ['point-cloud']},
    useCases: ['transform', 'measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'depthRaster',
        type: 'GPUSplatDepthRasterPort & {readonly status: GPUSplatDepthToPointCloudRasterStatus}',
        description: 'Typed camera-z product, as an alternative to raw camera and raster views.'
      },
      {
        name: 'stride',
        type: 'number',
        default: '1',
        description: 'Step in pixels along both axes, starting at pixel zero.'
      },
      {
        name: 'compact',
        type: 'boolean',
        default: 'false',
        description: 'Pack usable points in raster order up to the supplied capacity.'
      },
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        description: 'Normal raster to gather into output.normals.'
      },
      {
        name: 'normalSpace',
        type: "'camera' | 'scene'",
        default: "'scene'",
        description: 'Coordinate space of input normals. Camera normals rotate into scene space.'
      },
      {
        name: 'colors',
        type: "GraphDataView<'float32x4'>",
        description: 'RGBA raster to gather into output.colors.'
      },
      {
        name: 'output',
        type: 'GPUSplatDepthToPointCloudOutput',
        required: true,
        description: 'Caller-owned point columns and diagnostics for the chosen layout.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Scene-space XYZ, with NaN in fixed holes and unused compact rows.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'Fixed layout only. One for a usable point and zero for a hole.'
      },
      {
        name: 'ids',
        type: "GraphDataView<'uint32'>",
        description: 'Compact layout only. Original row-major pixel indices in the live prefix.'
      },
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional scene-space normals, zero where absent.'
      },
      {
        name: 'normalValidity',
        type: "GraphDataView<'uint32'>",
        description: 'Optional normal availability per point.'
      },
      {
        name: 'colors',
        type: "GraphDataView<'float32x4'>",
        description: 'Optional gathered RGBA, zero where absent.'
      },
      {
        name: 'colorValidity',
        type: "GraphDataView<'uint32'>",
        description: 'Optional colour availability per point.'
      },
      {
        name: 'status',
        type: "GPUSplatDepthToPointCloudOutput['status']",
        description: 'Invalid depth count, upstream loss, and compact counts and overflow.'
      }
    ],
    example: `import {
  GPUSplatDepthToPointCloud, type GPUSplatDepth, type GPUSplatDepthToPointCloudProps
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

type FixedOutput = Extract<GPUSplatDepthToPointCloudProps, {compact?: false}>['output'];

// Add depth to graph first. Output uses width * height points and separate status scalars.
export function addDepthPoints(
  graph: GPUCommandGraph, depth: GPUSplatDepth,
  output: FixedOutput & {status: Required<FixedOutput['status']>}
) {
  const depthRaster = depth.port.firstSurface;
  if (!depthRaster || depthRaster.depthKind !== 'z') {
    throw new Error('Request firstSurface with camera-z depth');
  }
  graph.add(new GPUSplatDepthToPointCloud({depthRaster, output}));
}`,
    preview: {
      kind: 'point-cloud',
      seed: 9541,
      caption: 'Camera observations as elevation-coloured points on a north-up map.'
    },
    related: ['splat-depth', 'splat-to-point-cloud', 'splat-to-dsm'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'depth-terrain-anchor',
    symbol: 'GPUDepthTerrainAnchor',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Depth Terrain Anchor',
    summary:
      'Calibrates monocular depth to terrain range and lifts foreground pixels into Gaussian splats.',
    explanation:
      'Use co-registered camera z-depth and DEM ray lengths to fit a metric calibration. ' +
      'The output includes corrected ranges, pixel classes and masked splats in local east, north and up coordinates. ' +
      'Supply sky and foreground masks to keep those pixels out of the fit.',
    dataTypes: {input: ['raster'], output: ['raster', 'splats']},
    useCases: ['transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {name: 'width', type: 'number', required: true, description: 'Camera image width.'},
      {name: 'height', type: 'number', required: true, description: 'Camera image height.'},
      {
        name: 'predictedDepth',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Monocular z-depth in camera coordinates, top row first.'
      },
      {
        name: 'modelValidity',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Nonzero for available model samples.'
      },
      {
        name: 'terrainRange',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Same-camera DEM ray length in meters. Nonfinite or negative for a miss.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: '34 packed camera and fit values, including nearRadius and objectMargin.'
      },
      {
        name: 'stride',
        type: 'number',
        default: '1',
        description: 'Sample at the center of each full stride block.'
      },
      {
        name: 'output',
        type: 'GPUDepthTerrainAnchorOutput',
        required: true,
        description: 'Caller-owned fit, raster, scene and status views.'
      }
    ],
    moreRequired: ['device'],
    outputs: [
      {
        name: 'curve',
        type: 'GraphDataView<"float32x2">',
        description: 'One log-ray and log-DEM knot per bin.'
      },
      {
        name: 'range',
        type: 'GraphDataView<"float32">',
        description: 'Corrected range in meters. Missing values are NaN.'
      },
      {
        name: 'correction',
        type: 'GraphDataView<"float32">',
        description: 'Local multiplicative range correction.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One for a valid output range.'
      },
      {
        name: 'pixelClasses',
        type: 'GraphDataView<"uint32">',
        description: 'Sky, Terrain, Object, Far or Unknown.'
      },
      {
        name: 'splats',
        type: "GPUDepthTerrainAnchorOutput['splats']",
        description: 'Packed Gaussian columns with a mask for retained foreground rows.'
      },
      {
        name: 'status',
        type: "GPUDepthTerrainAnchorOutput['status']",
        description: 'Usable fit and histogram approximation flags.'
      }
    ],
    example: `import {
  GPUDepthTerrainAnchor, getGPUDepthTerrainAnchorParameterValues,
  type GPUDepthTerrainAnchorProps, type GPUDepthTerrainAnchorSettings
} from '@luma-contributors/analysis/splat-analysis';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

export function addDepthTerrainAnchor(
  graph: GPUCommandGraph,
  props: Omit<GPUDepthTerrainAnchorProps, 'device' | 'parameters'>,
  settings: GPUDepthTerrainAnchorSettings
) {
  const values = getGPUDepthTerrainAnchorParameterValues(settings);
  const buffer = new GPUParameterBuffer(graph.device, {
    id: 'depth-terrain-anchor-settings', format: 'float32', length: values.length
  });
  buffer.write(values);
  const parameters = buffer.importToGraph(graph);
  graph.add(new GPUDepthTerrainAnchor({...props, device: graph.device, parameters}));
  return buffer;
}`,
    preview: {
      kind: 'terrain',
      seed: 9542,
      caption: 'Corrected camera range and pixel classes for a synthetic ridge.'
    },
    related: [
      'terrain-camera-range-image',
      'image-geometry-estimate',
      'splat-depth-to-point-cloud'
    ],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-to-point-cloud',
    symbol: 'GPUSplatToPointCloud',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat to Point Cloud',
    summary: 'Draws repeatable 3D points from the volume of each Gaussian splat.',
    explanation:
      'Use it to sample decoded Gaussians for point-cloud analysis or registration. ' +
      'Draws follow the source scale and rotation within `maximumSigma` standard deviations. ' +
      'Check `status.approximation` for draws that fell back to the centre.',
    dataTypes: {input: ['splats'], output: ['point-cloud']},
    useCases: ['transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Decoded Gaussian columns, with optional mask and colours.'
      },
      {
        name: 'samplesPerSplat',
        type: 'number',
        required: true,
        description: 'Samples per eligible splat, an integer from 1 to 4096.'
      },
      {
        name: 'includeCenters',
        type: 'boolean',
        default: 'false',
        description: 'Use the original centre as the first sample of each splat.'
      },
      {
        name: 'compact',
        type: 'boolean',
        default: 'false',
        description: 'Pack usable samples by source row and sample index.'
      },
      {
        name: 'seed',
        type: 'number',
        default: '0',
        description: 'Unsigned 32-bit seed for repeatable draws on a graph and device.'
      },
      {
        name: 'maximumSigma',
        type: 'number',
        default: '3',
        description: 'Maximum Mahalanobis radius in [0, 8]. Zero samples only centres.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '0',
        description: 'Inclusive source opacity threshold in [0, 1].'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        description: 'Three words from getGPUSplatToPointCloudParameterValues, per frame.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Scene-space XYZ samples. Inactive slots hold NaN.'
      },
      {
        name: 'sourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'Original splat index, or 0xffffffff in an inactive slot.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable sample and zero for an inactive slot.'
      },
      {
        name: 'colors',
        type: "GPUSplatScene['colors']",
        description: 'Optional RGBA copied from the source splat in the source format.'
      },
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Optional source opacity divided by samplesPerSplat.'
      },
      {
        name: 'status',
        type: 'GPUSplatToPointCloudStatus',
        description: 'Counts of samples and invalid rows, with overflow and fallback flags.'
      }
    ],
    example: `import type {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatToPointCloud, getGPUSplatToPointCloudParameterValues,
  type GPUSplatScene, type GPUSplatToPointCloudOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// Use a three-word settings buffer and scene.positions.length * 3 output rows.
export function addSplatSamples(
  graph: GPUCommandGraph, scene: GPUSplatScene, output: GPUSplatToPointCloudOutput,
  settings: GPUParameterBuffer<'uint32'>
) {
  settings.write(getGPUSplatToPointCloudParameterValues({seed: 17}));
  graph.add(new GPUSplatToPointCloud({
    scene, samplesPerSplat: 3, parameters: settings.importToGraph(graph), output
  }));
}`,
    preview: {
      kind: 'point-cloud',
      seed: 9542,
      caption: 'Synthetic mountain centres and samples coloured by source class.'
    },
    related: ['splat-depth-to-point-cloud', 'splat-selection', 'splat-to-voxel-grid'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-to-voxel-grid',
    symbol: 'GPUSplatToVoxelGrid',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Voxel Grid',
    summary: 'Samples Gaussian density, occupancy or contributing splat count at voxel centres.',
    explanation:
      'Use a voxel grid to measure Gaussian overlap at different heights or supply a field ' +
      'for mesh extraction. Density adds Gaussian terms, occupancy combines their ' +
      'transmittances, and count uses an alpha cutoff. A reach limit can drop candidates ' +
      'from broad footprints, which sets `status.candidateOverflow`.',
    dataTypes: {input: ['splats'], output: ['cells']},
    useCases: ['measure', 'summarize'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian centres, scales, rotations, opacities and optional mask.'
      },
      {
        name: 'grid',
        type: 'GPUSplatVoxelGrid',
        required: true,
        description: 'Origin and cubic cell size in scene units. Dimensions are cell counts.'
      },
      {
        name: 'supportSigma',
        type: 'number',
        default: '3',
        description: 'Support radius in Mahalanobis standard deviations.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Inclusive threshold for a Gaussian term to be counted.'
      },
      {
        name: 'maximumReachCells',
        type: 'number',
        default: '8',
        description: 'Maximum walk from each splat centre along a grid axis, 1 to 8 cells.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Six per-frame words from getGPUSplatToVoxelGridParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUSplatToVoxelGridOutput',
        required: true,
        description: 'Caller-owned status and at least one voxel field.'
      }
    ],
    outputs: [
      {
        name: 'density',
        type: "GraphDataView<'float32'>",
        description: 'Optional sum of uncapped terms at each voxel centre.'
      },
      {
        name: 'occupancy',
        type: "GraphDataView<'float32'>",
        description: 'Optional one minus the product of transmittances, with alpha capped at 0.99.'
      },
      {
        name: 'count',
        type: "GraphDataView<'uint32'>",
        description: 'Optional number of terms at or above minimumAlpha.'
      },
      {
        name: 'status',
        type: 'GPUSplatToVoxelGridStatus',
        description: 'Invalid and unresolved row counts, loss flags and optional completeness.'
      }
    ],
    example: `import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatToVoxelGrid, type GPUSplatScene, type GPUSplatToVoxelGridStatus
} from '@luma-contributors/analysis/splat-analysis';

export function addOccupancyGrid(
  graph: GPUCommandGraph, scene: GPUSplatScene,
  occupancy: GraphDataView<'float32'>, status: GPUSplatToVoxelGridStatus
): void {
  // Allocate 64 * 64 * 32 rows for occupancy, and a separate one-row
  // uint32 view per status field, all on graph.
  graph.add(new GPUSplatToVoxelGrid({
    scene, grid: {origin: [-16, -16, 0], cellSize: 0.5, dimensions: [64, 64, 32]},
    output: {occupancy, status}
  }));
}`,
    preview: {
      kind: 'raster',
      seed: 9310,
      caption: 'Synthetic mountain in vertical section, facing north. Move up to slice north.'
    },
    related: ['splat-to-mesh', 'splat-cross-section', 'splat-density'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-walkable-surface',
    symbol: 'GPUSplatWalkableSurface',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Walkable Surface',
    summary: 'Finds connected walkable floors and raster travel costs in a Gaussian splat scene.',
    explanation:
      'Use a metrically scaled, filtered scene to map one floor per raster column. Slope, step height and headroom constrain connectivity, and narrow obstacles between samples can be missed. Optional upright capsule queries test bounded exhaustive contacts.',
    interpretation: {
      summary: 'Each color identifies a connected walkable region in the sampled floor raster.',
      cautions: [
        {text: 'Keep the scene in local meters and mask floaters before analysis.'},
        {text: 'Check convergence before using the labels and validity before using slowness.'},
        {text: 'A positive opacity threshold must pack to a normal float32.'}
      ]
    },
    dataTypes: {input: ['splats', 'point-cloud', 'table'], output: ['raster', 'terrain', 'table']},
    useCases: ['route', 'classify'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Gaussian scene in local Cartesian meters with +Z up.'
      },
      {
        name: 'grid',
        type: 'GPURasterMetadata',
        required: true,
        description: 'Dimensions and signed axis-aligned affine for the floor raster.'
      },
      {
        name: 'sigmaLevel',
        type: 'number',
        default: '3',
        description: 'Mahalanobis radius of the occupied Gaussian ellipsoids.'
      },
      {
        name: 'maximumStepHeight',
        type: 'number',
        default: '0.25',
        description: 'Maximum adjacent floor-height difference in meters.'
      },
      {
        name: 'minimumHeadroom',
        type: 'number',
        default: '1.8',
        description: 'Minimum vertical air gap above a floor in meters.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Optional eight-word settings view for replay.'
      },
      {
        name: 'capsules',
        type: 'GPUSplatWalkableSurfaceCapsules',
        description: 'Optional upright poses with an explicit exhaustive search mode.'
      },
      {
        name: 'output',
        type: 'GPUSplatWalkableSurfaceOutput',
        required: true,
        description: 'Caller-owned raster, diagnostics and optional capsule views.'
      }
    ],
    moreRequired: ['minimumElevation', 'layerHeight', 'layerCount'],
    outputs: [
      {
        name: 'occupancy',
        type: "GraphDataView<'uint32'>",
        description: 'Binary occupancy with one row-major raster per height layer.'
      },
      {
        name: 'elevation',
        type: "GraphDataView<'float32'>",
        description: 'Selected floor height in meters, with NaN on barriers.'
      },
      {
        name: 'slowness',
        type: "GraphDataView<'float32'>",
        description: 'Slope-scaled travel cost in seconds per meter, with NaN on barriers.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a walkable cell. Pass as the slowness band validity.'
      },
      {
        name: 'regionLabels',
        type: "GraphDataView<'uint32'>",
        description: 'Four-connected region IDs, with 0xffffffff for barriers.'
      },
      {
        name: 'collisions',
        type: 'GPUSplatWalkableSurfaceCollisionOutput',
        description: 'Optional capsule contact flags, validity and query status.'
      },
      {
        name: 'status',
        type: 'GPUSplatWalkableSurfaceStatus',
        description: 'Scene loss, approximation, region convergence and completeness.'
      }
    ],
    example: `import {GPUSplatWalkableSurface} from '@luma-contributors/analysis/splat-analysis';

graph.add(new GPUSplatWalkableSurface({
  scene, grid, minimumElevation: 0, layerHeight: 0.5, layerCount: 16,
  maximumStepHeight: 0.25, minimumHeadroom: 1.8, output
}));`,
    preview: {kind: 'raster', caption: 'Probe connected floor regions around two crossings.'},
    related: ['splat-to-voxel-grid', 'splat-collision-query', 'raster-travel-time'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-clearance-corridor',
    symbol: 'GPUSplatClearanceCorridor',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Clearance Corridor',
    summary:
      'Certifies a connected sequence of free spheres along a supplied path through Gaussian splats.',
    explanation:
      'Use a calibrated scene to bound clearance along a supplied polyline. The search tests five enclosing spheres per section against the scene and publishes the connected prefix that meets minimum clearance. Subdivide long sections for tighter envelopes.',
    interpretation: {
      summary:
        'Each blue outline projects a certified section sphere. The result stops at the first failed section.',
      cautions: [
        {text: 'Use 2 to 4,097 waypoints within ±65,536 m per axis in the shared local frame.'},
        {
          text: 'The 262,144-pair limit counts all scene rows at all five levels, including masked rows.'
        },
        {text: 'The mask excludes rows. Valid opacity, including zero, does not affect contacts.'},
        {
          text: 'Unmasked malformed rows can prevent certification. Read row codes with obstacle witnesses.'
        },
        {
          text: 'Effective radius ratios below 2^-16, float32 score overflow and near contact can remain unresolved.'
        }
      ]
    },
    dataTypes: {input: ['splats', 'point-cloud', 'table'], output: ['point-cloud', 'table']},
    useCases: ['route', 'measure'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian centers, scales, WXYZ rotations, opacities and optional mask.'
      },
      {
        name: 'path',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Ordered XYZ waypoints in local Cartesian meters with +Z up.'
      },
      {
        name: 'search',
        type: "'exhaustive'",
        required: true,
        description: 'Test each enclosing sphere against each eligible scene row.'
      },
      {
        name: 'sigmaLevel',
        type: 'number',
        default: '3',
        description: 'Gaussian semi-axis multiplier in [1/256, 16].'
      },
      {
        name: 'minimumClearance',
        type: 'number',
        default: '0.25',
        description: 'Smallest tested clearance, from 2^-14 to 65,536 m.'
      },
      {
        name: 'maximumClearance',
        type: 'number',
        default: 'max(1, minimumClearance)',
        description: 'Largest tested clearance, from minimumClearance to 65,536 m.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Three float32 words replace sigma and both clearance settings on replay.'
      },
      {
        name: 'output',
        type: 'GPUSplatClearanceCorridorOutput',
        required: true,
        description: 'Caller-owned section columns and one-row diagnostic views.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'One sphere center per section, with NaN outside the certified prefix.'
      },
      {
        name: 'radii',
        type: "GraphDataView<'float32'>",
        description: 'Tested sphere radii in meters, including section extent and rounding guard.'
      },
      {
        name: 'clearance',
        type: "GraphDataView<'float32'>",
        description: 'Certified minimum Euclidean clearance in meters within the prefix.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for each section in the connected certified prefix.'
      },
      {
        name: 'obstacleIds',
        type: "GraphDataView<'uint32'>",
        description: 'Source-row witness for the first rejected level or 0xffffffff.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Clearance and rejection codes for every section, including after a gap.'
      },
      {
        name: 'firstBlockedOrUnresolvedSection',
        type: "GraphDataView<'uint32'>",
        description: 'First failed section index or 0xffffffff when the entire path qualifies.'
      },
      {
        name: 'status',
        type: 'GPUSplatClearanceCorridorStatus',
        description: 'Prefix length, completeness, invalid rows and unresolved sections.'
      }
    ],
    example: `import {GPUSplatClearanceCorridor} from '@luma-contributors/analysis/splat-analysis';

graph.add(new GPUSplatClearanceCorridor({
  search: 'exhaustive', scene, path,
  sigmaLevel: 3, minimumClearance: 0.25, maximumClearance: 1,
  output: {positions, radii, clearance, validity, obstacleIds, rowStatus,
    firstBlockedOrUnresolvedSection, status}
}));`,
    preview: {
      kind: 'buffers',
      caption: 'Certified spheres along a synthetic turn. Adjust sigma and minimum clearance.'
    },
    related: ['splat-walkable-surface', 'splat-collision-query'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'volume-splat-fit',
    symbol: 'GPUVolumeSplatFit',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Volume Splat Fit',
    summary:
      'Fits a fixed number of Gaussian splats to scalar voxel density and reports reconstruction error.',
    explanation:
      'Use a compact model for one 3D density frame. A seeded density-weighted sample initializes ' +
      'axis-aligned Gaussians, and minibatch Adam minimizes squared reconstruction error. ' +
      'The error report covers the source grid, with NaN metrics for empty or precision-limited tiles.',
    dataTypes: {input: ['cells'], output: ['splats', 'table']},
    useCases: ['transform', 'measure'],
    domains: ['three-d'],
    params: [
      {
        name: 'search',
        type: "'exhaustive'",
        required: true,
        description: 'Evaluates every Gaussian at each sampled voxel.'
      },
      {
        name: 'dimensions',
        type: "GPUSplatVoxelGrid['dimensions']",
        required: true,
        description: 'X, y, z voxel counts, at most 8,192 per axis and 1,048,576 in total.'
      },
      {
        name: 'volume',
        type: "GPUVolumeSplatFitProps['volume']",
        required: true,
        description: 'X-fastest float32 density and optional uint32 validity.'
      },
      {
        name: 'splatCount',
        type: 'number',
        required: true,
        description: 'Number of fitted Gaussian rows, from 1 to 64.'
      },
      {
        name: 'batchSize',
        type: 'number',
        required: true,
        description: 'Maximum usable voxel samples per update, from 1 to 256.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Adam updates, from 0 to 128. Zero publishes initialization.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Nine packed settings words, including initialSigma and learningRate.'
      },
      {
        name: 'output',
        type: 'GPUVolumeSplatFitOutput',
        required: true,
        description: 'Caller-owned splat, peak density, tile error and status views.'
      }
    ],
    outputs: [
      {
        name: 'splats',
        type: "GPUVolumeSplatFitOutput['splats']",
        description: 'Centres, linear sigma, identity quaternions and normalized amplitudes.'
      },
      {
        name: 'densityScale',
        type: "GraphDataView<'float32'>",
        description: 'Peak usable density. Multiply each opacity by this to restore its units.'
      },
      {
        name: 'error',
        type: "GPUVolumeSplatFitOutput['error']",
        description: 'Maximum absolute error, RMSE, PSNR, valid count and precision flag per tile.'
      },
      {
        name: 'status',
        type: 'GPUVolumeSplatFitStatus',
        description: 'Validity, rejected density count, approximation and iteration status.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUVolumeSplatFit, type GPUVolumeSplatFitProps
} from '@luma-contributors/analysis/splat-analysis';

export function addVolumeFit(
  graph: GPUCommandGraph, volume: GPUVolumeSplatFitProps['volume'],
  parameters: GPUVolumeSplatFitProps['parameters'], output: GPUVolumeSplatFitProps['output']
): void {
  // Allocate 2,048 voxel values, 8 splats, and 32 rows per error column.
  graph.add(new GPUVolumeSplatFit({
    search: 'exhaustive', dimensions: [16, 16, 8], volume, parameters, output,
    splatCount: 8, batchSize: 128, maximumIterations: 24
  }));
}`,
    preview: {
      kind: 'raster',
      seed: 12,
      caption: 'Swipe between synthetic voxel density and a four-splat fit of the same slice.'
    },
    related: ['splat-to-voxel-grid', 'splat-to-mesh'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'volume-splat-fit-sequence',
    symbol: 'GPUVolumeSplatFitSequence',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Volume Splat Fit Sequence',
    summary:
      'Warm-starts Gaussian splat fits across ordered density volumes and reports reconstruction error for each frame.',
    explanation:
      'Fit up to 32 frames on one local Cartesian grid with axis-aligned Gaussians, subject to a shared 32,768-command-node budget. ' +
      'Each usable fit seeds the same slots for the next frame, and a fully masked frame leaves the last usable fit available. ' +
      'Density and live settings follow the single-frame limits, and empty or precision-limited diagnostics carry NaN metrics.',
    dataTypes: {input: ['cells'], output: ['splats', 'table']},
    useCases: ['transform', 'measure'],
    domains: ['three-d'],
    params: [
      {
        name: 'search',
        type: "'exhaustive'",
        required: true,
        description: 'Evaluates every Gaussian at each sampled voxel.'
      },
      {
        name: 'dimensions',
        type: "GPUVolumeSplatFitSequenceProps['dimensions']",
        required: true,
        description: 'Shared grid with up to 8,192 cells per axis and 1,048,576 voxels total.'
      },
      {
        name: 'frames',
        type: "GPUVolumeSplatFitSequenceProps['frames']",
        required: true,
        description: '1 to 32 ordered density views with optional validity and separate outputs.'
      },
      {
        name: 'splatCount',
        type: 'number',
        required: true,
        description: 'Number of Gaussian slots per frame, from 1 to 64.'
      },
      {
        name: 'batchSize',
        type: 'number',
        required: true,
        description: 'Maximum usable voxel samples per update, from 1 to 256.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Adam update budget per frame, from 0 to 128.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Nine packed settings words, including initialSigma and learningRate.'
      }
    ],
    outputs: [
      {
        name: 'splats',
        type: "GPUVolumeSplatFitSequenceOutput['splats']",
        description: 'Centres, linear sigma, identity quaternions and amplitudes per slot.'
      },
      {
        name: 'densityScale',
        type: "GraphDataView<'float32'>",
        description: 'Usable frame peak. Multiply each opacity by it to restore density units.'
      },
      {
        name: 'error',
        type: "GPUVolumeSplatFitSequenceOutput['error']",
        description: 'Maximum error, RMSE, PSNR, valid voxel count and precision flag per tile.'
      },
      {
        name: 'frameError',
        type: "GPUVolumeSplatFitSequenceOutput['frameError']",
        description: 'Whole-frame error over usable voxels, with NaN below float32 precision.'
      },
      {
        name: 'status',
        type: 'GPUVolumeSplatFitStatus',
        description: 'Validity, rejected density count, approximation and iteration status.'
      }
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUVolumeSplatFitSequence, type GPUVolumeSplatFitSequenceProps
} from '@luma-contributors/analysis/splat-analysis';

export function addVolumeFitSequence(
  graph: GPUCommandGraph, frames: GPUVolumeSplatFitSequenceProps['frames'],
  parameters: GPUVolumeSplatFitSequenceProps['parameters']
): void {
  // Each frame has its own splat, peak, tile error, frame error and status views.
  graph.add(new GPUVolumeSplatFitSequence({
    search: 'exhaustive', dimensions: [16, 16, 8], frames, parameters,
    splatCount: 8, batchSize: 128, maximumIterations: 24
  }));
}`,
    preview: {
      kind: 'raster',
      caption: 'Scrub a translated Gaussian across four frames and read each fit’s RMSE.'
    },
    related: ['volume-splat-fit', 'splat-to-voxel-grid'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-tsdf-fusion',
    symbol: 'GPUSplatTSDFFusion',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Depth Fusion',
    summary: 'Fuses camera depth views into a shared voxel field of truncated signed distances.',
    explanation:
      'Mesh the zero crossing to reconstruct a surface from aligned camera-z rasters. ' +
      'Each view updates projective distances with optional pixel weights, and zero weight marks unobserved voxels. ' +
      'Fusion skips incomplete views and reports capacity loss in `status.candidateOverflow`, precision culls in ' +
      '`status.precisionCullCount`, and submission completeness in `status.complete`.',
    dataTypes: {input: ['raster', 'cells'], output: ['cells']},
    useCases: ['summarize', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'depthRaster',
        type: 'GPUSplatDepthRasterPort',
        description: 'A camera-z depth product with validity, camera and producer status.'
      },
      {
        name: 'grid',
        type: 'GPUSplatVoxelGrid',
        required: true,
        description: 'Cubic cells in a shared local grid with a minimum-corner origin.'
      },
      {
        name: 'truncation',
        type: 'number',
        required: true,
        description: 'Band width in scene units. Samples farther behind the surface are skipped.'
      },
      {
        name: 'maximumWeight',
        type: 'number',
        required: true,
        description: 'Cap on the stored accumulated weight, applied after averaging.'
      },
      {
        name: 'reset',
        type: 'boolean',
        default: 'false',
        description: 'Set distances to 1 and weights to 0 before fusion if live settings are valid.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Six live words from getGPUSplatTSDFFusionParameterValues.'
      },
      {
        name: 'pixelWeights',
        type: "GraphDataView<'float32'>",
        description: 'Per-pixel positive confidence weights. Omit for unit weights.'
      },
      {
        name: 'weightStatus',
        type: 'GPUSplatTSDFFusionObservationStatus',
        description: 'Readable status of the pixel-weight producer, such as a Coverage instance.'
      }
    ],
    outputs: [
      {
        name: 'distances',
        type: "GraphDataView<'float32'>",
        description: 'Normalized projective distances in [-1, 1], packed x, then y, then z.'
      },
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Accumulated weights in the same layout. Zero means unobserved.'
      },
      {
        name: 'status',
        type: 'GPUSplatTSDFFusionStatus',
        description: 'Voxel updates, raster capacity, precision culls and submission completeness.'
      }
    ],
    example: `import {
  GPUSplatTSDFFusion, type GPUSplatDepthRasterPort, type GPUSplatTSDFFusionOutput,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// Pass camera-z ports already on graph, each with its own writable status scalars.
function addFusionViews(
  graph: GPUCommandGraph,
  grid: GPUSplatVoxelGrid,
  fields: Pick<GPUSplatTSDFFusionOutput, 'distances' | 'weights'>,
  observations: ReadonlyArray<{
    depthRaster: GPUSplatDepthRasterPort;
    status: GPUSplatTSDFFusionOutput['status'];
  }>
) {
  for (const [index, {depthRaster, status}] of observations.entries()) {
    graph.add(new GPUSplatTSDFFusion({
      id: 'fusion-' + index, depthRaster, grid, truncation: 0.15, maximumWeight: 32,
      reset: index === 0, output: {...fields, status}
    }));
  }
}`,
    preview: {
      kind: 'raster',
      seed: 9463,
      caption: 'Signed distances in a vertical slice of a synthetic mountain.'
    },
    related: ['splat-depth', 'splat-to-mesh', 'splat-to-voxel-grid'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-to-mesh',
    symbol: 'GPUSplatToMesh',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Isosurface Mesh',
    summary: 'Extracts triangles where a voxel field crosses a chosen isovalue.',
    explanation:
      'Marching cubes interpolates crossings between neighbouring voxel centres in an occupancy, density or signed-distance field. ' +
      'Ambiguous faces, grid boundaries and missing samples can leave the surface open. ' +
      'The catalog has no data-type filters for voxel grids or triangle meshes.',
    dataTypes: {input: [], output: []},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'field',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Voxel-centre samples, packed with x varying fastest.'
      },
      {
        name: 'grid',
        type: 'GPUSplatVoxelGrid',
        required: true,
        description: 'Origin and cubic cell size in scene units. Dimensions are cell counts.'
      },
      {
        name: 'isovalue',
        type: 'number',
        default: '0',
        description: 'The field value that identifies the surface.'
      },
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Optional weights at the same voxel centres as field.'
      },
      {
        name: 'minimumWeight',
        type: 'number',
        default: '0',
        description: 'With weights, all eight corner weights must be strictly above this.'
      },
      {
        name: 'fieldStatus',
        type: 'GPUSplatToMeshFieldStatus',
        description: 'Allocate one output scalar per upstream field diagnostic or certificate.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Six per-frame words from getGPUSplatToMeshParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUSplatToMeshOutput',
        required: true,
        description: 'Caller-owned triangle vertices, optional geometry columns and status.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Packed vertices in local units. Three consecutive rows per triangle.'
      },
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional unit normals, with one row per vertex.'
      },
      {
        name: 'extractionCellIndices',
        type: "GraphDataView<'uint32'>",
        description: 'Optional extraction-cell index per triangle, in x-fastest order.'
      },
      {
        name: 'status',
        type: 'GPUSplatToMeshStatus',
        description: 'Written and required triangle counts and triangle capacity loss.'
      },
      {
        name: 'status.candidateOverflow, status.approximation, status.unresolvedCount, status.precisionCullCount, status.complete',
        type: "GraphDataView<'uint32'>",
        description: 'Field capacity, approximation, unresolved work, precision and completeness.'
      }
    ],
    example: `import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatToMesh, GPUSplatToVoxelGrid, type GPUSplatScene, type GPUSplatVoxelGrid,
  type GPUSplatToMeshStatus, type GPUSplatToVoxelGridStatus
} from '@luma-contributors/analysis/splat-analysis';

export function addOccupancyMesh(
  graph: GPUCommandGraph, scene: GPUSplatScene, grid: GPUSplatVoxelGrid,
  occupancy: GraphDataView<'float32'>, voxelStatus: GPUSplatToVoxelGridStatus,
  positions: GraphDataView<'float32x3'>,
  meshStatus: GPUSplatToMeshStatus &
    Required<Pick<GPUSplatToMeshStatus, 'candidateOverflow' | 'approximation' | 'unresolvedCount' | 'complete'>>
): void {
  // Allocate one occupancy row per voxel and three vertex rows per triangle.
  // Each status field needs its own one-row uint32 buffer on graph.
  // Voxel and mesh status buffers must also be separate.
  graph.add(new GPUSplatToVoxelGrid({
    scene, grid, output: {occupancy, status: voxelStatus}
  }));
  graph.add(new GPUSplatToMesh({
    grid, field: occupancy, fieldStatus: voxelStatus, isovalue: 0.15,
    output: {positions, status: meshStatus}
  }));
  // After submission, read meshStatus.count before reading the vertex prefix.
}`,
    preview: {
      kind: 'tessellation',
      seed: 9312,
      caption: 'Synthetic occupancy mesh with terrain splat normal sigma raised to 8 m.'
    },
    related: ['splat-to-voxel-grid', 'splat-tsdf-fusion', 'splat-to-point-cloud'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'mesh-weld',
    symbol: 'GPUMeshWeld',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Triangle Soup Weld',
    summary:
      'Indexes live triangle soup by quantized position and retains source corner and face rows.',
    explanation:
      'Weld the live triangles from splat isosurface extraction on a grid anchored at stored zero. ' +
      'Rounding uses the nearest key with ties to even, and the first eligible corner supplies each vertex. ' +
      'Face order, winding, duplicates and degenerates are preserved for retained faces.',
    interpretation: {
      summary:
        'Vertex IDs follow signed XYZ key order. Use the live counts to read the indexed mesh.',
      cautions: [
        {
          text: 'Use positive normal float32 spacing in a local Cartesian frame with one linear scale.'
        },
        {
          text: 'Only faces with finite coordinates and rounded keys in ±8,388,607 survive. Invalid runtime spacing excludes all live faces.'
        },
        {
          text: 'Packed capacities are limited to 3,728,270 triangles and 11,184,810 position rows, subject to device storage and dispatch limits.'
        },
        {
          text: 'Vertex capacity retains the first keys, then face capacity retains the first eligible faces. Complete accounts for local and reported upstream loss.'
        }
      ]
    },
    dataTypes: {input: [], output: []},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'input',
        type: "Pick<GPUSplatToMeshOutput, 'positions' | 'status'>",
        required: true,
        description: 'Packed triangle corners with live counts and upstream loss status.'
      },
      {
        name: 'frame',
        type: 'GPURepresentationFrame',
        required: true,
        description: 'Local Cartesian frame of the stored XYZ positions.'
      },
      {
        name: 'weldTolerance',
        type: 'number',
        description: 'Positive normal float32 spacing, required when parameters is absent.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'One per-frame spacing word from getGPUMeshWeldParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUMeshWeldOutput',
        required: true,
        description: 'Caller-owned indexed positions, indices, provenance and status.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Original XYZ words of the representative source corners.'
      },
      {
        name: 'triangles',
        type: "GraphDataView<'uint32x3'>",
        description: 'Three zero-based vertex IDs per retained face.'
      },
      {
        name: 'vertexSourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'Immediate source corner row for each representative.'
      },
      {
        name: 'triangleSourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'Immediate source row for each retained face.'
      },
      {
        name: 'status',
        type: 'GPUMeshWeldStatus',
        description:
          'Live and required counts, overflow, completeness, invalidity and approximation.'
      }
    ],
    example: `import {GPUMeshWeld, type GPUMeshWeldProps} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

function weldTriangles(graph: GPUCommandGraph, props: Pick<GPUMeshWeldProps, 'input' | 'frame' | 'output'>) {
  const weld = new GPUMeshWeld({...props, weldTolerance: 0.2});
  graph.add(weld);
  return weld.mesh;
}`,
    preview: {
      kind: 'tessellation',
      seed: 9312,
      caption: 'Nearby synthetic soup corners share indexed vertices as grid spacing grows.'
    },
    related: ['splat-to-mesh', 'mesh-expansion', 'volume-voxelization'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'mesh-expansion',
    symbol: 'GPUMeshExpansion',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Indexed Mesh Expansion',
    summary: 'Gathers live indexed faces into consecutive triangle corners.',
    explanation:
      'Use a shared indexed mesh with its live counts and original frame. ' +
      'The gather copies XYZ words in face order and preserves winding and repeated corners. ' +
      'An index outside the live vertex prefix excludes the whole face.',
    interpretation: {
      summary: 'Read three consecutive position rows per output face, up to the reported count.',
      cautions: [
        {
          text: 'Packed capacities are limited to 3,728,270 triangles and 11,184,810 position rows, subject to device storage and dispatch limits.'
        },
        {
          text: 'Malformed live counts are clamped. Invalid indices, capacity loss, reported upstream loss or smoothing budget exhaustion clear completeness.'
        }
      ]
    },
    dataTypes: {input: [], output: []},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'input',
        type: 'GPUIndexedMeshPort',
        required: true,
        description: 'Indexed triangle mesh with its frame and live face and vertex counts.'
      },
      {
        name: 'output',
        type: 'GPUMeshExpansionOutput',
        required: true,
        description: 'Caller-owned packed corners, source face rows and scalar status.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Three consecutive copied XYZ positions per retained face.'
      },
      {
        name: 'triangleSourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'Immediate indexed face row for each retained triangle.'
      },
      {
        name: 'status',
        type: 'GPUMeshExpansionStatus',
        description: 'Live and required face counts, overflow, completeness and invalid face count.'
      }
    ],
    example: `import {GPUMeshExpansion, type GPUMeshExpansionProps} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

function expandTriangles(graph: GPUCommandGraph, props: GPUMeshExpansionProps) {
  graph.add(new GPUMeshExpansion(props));
  return props.output;
}`,
    preview: {
      kind: 'tessellation',
      seed: 9312,
      caption: 'Expanded faces are inset in the illustration to show their separate corners.'
    },
    related: ['mesh-weld', 'splat-to-mesh'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-measurement',
    symbol: 'GPUSplatMeasurement',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Measurement',
    summary:
      'Measures sampled splat surface area, geometric separation and signed voxel distances.',
    explanation:
      'Use points, closed segments or infinite planes to query the surface, or compare it with a second scene. ' +
      'A signed field distinguishes high- and low-density sides of a sampled isosurface. ' +
      'Grid exits can leave open edges, and capacity, visit budgets or float32 ambiguity can limit results.',
    dataTypes: {input: ['splats', 'points', 'lines'], output: ['table']},
    useCases: ['measure'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian columns in local Cartesian coordinates.'
      },
      {
        name: 'grid',
        type: 'GPUSplatVoxelGrid',
        required: true,
        description: 'Cubic grid with 2–8,192 samples per axis and up to 262,144 centres.'
      },
      {
        name: 'queries',
        type: 'GPUSplatMeasurementQueries',
        description: 'One packed batch of points, closed segments or infinite planes.'
      },
      {
        name: 'comparisonScene',
        type: 'GPUSplatScene',
        description: 'Optional second scene in the same local frame and on the same grid.'
      },
      {
        name: 'isovalue',
        type: 'number',
        default: '0.5',
        description: 'Density level at or above the scene-specific accumulator floor.'
      },
      {
        name: 'supportSigma',
        type: 'number',
        default: '3',
        description: 'Mahalanobis cutoff for Gaussian density terms.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Six live words for origin, cell size, support radius and isovalue.'
      },
      {
        name: 'output',
        type: 'GPUSplatMeasurementOutput',
        required: true,
        description: 'Caller-owned destinations for the requested products and status.'
      }
    ],
    outputs: [
      {
        name: 'surfaceArea',
        type: "GraphDataView<'float32'>",
        description: 'Sum of retained triangle areas in squared scene units.'
      },
      {
        name: 'queries',
        type: 'GPUSplatMeasurementDistanceOutput',
        description: 'Unsigned distance and validity in query order.'
      },
      {
        name: 'comparison',
        type: 'GPUSplatMeasurementDistanceOutput',
        description: 'One minimum inter-surface distance and its validity.'
      },
      {
        name: 'signedDistanceField',
        type: 'GPUSplatMeasurementDistanceOutput',
        description: 'Signed distance and validity per voxel centre in x-fastest order.'
      },
      {
        name: 'status',
        type: 'GPUSplatMeasurementStatus',
        description: 'Sampling, capacity, invalid input, unresolved work and completeness flags.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatMeasurement, getGPUSplatMeasurementParameterValues,
  type GPUSplatMeasurementOutput, type GPUSplatScene, type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const grid: GPUSplatVoxelGrid;
declare const positions: GraphDataView<'float32x3'>;
// One distance and validity row per query, and separate scalar status views.
declare const output: GPUSplatMeasurementOutput & Required<Pick<GPUSplatMeasurementOutput, 'queries'>>;

const values = getGPUSplatMeasurementParameterValues({isovalue: 0.4}, grid);
const settings = new GPUParameterBuffer(graph.device, {
  id: 'measurement-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatMeasurement({
  scene, grid, queries: {kind: 'point', positions},
  parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'raster',
      seed: 9707,
      caption: 'Signed distance through two overlapping synthetic Gaussians at z = 0.'
    },
    related: ['splat-to-mesh', 'splat-to-voxel-grid', 'splat-cross-section'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-cross-section',
    symbol: 'GPUSplatCrossSection',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Cross Section',
    summary: 'Samples Gaussian field density, occupancy and optional attributes on a plane.',
    explanation:
      'Use a vertical slice to see where terrain and structures intersect a transect, or an ' +
      'oblique or horizontal slice to inspect the field at any orientation. ' +
      'Field density sums uncapped Gaussian values and can exceed one. ' +
      '`status.candidateOverflow` flags results computed from incomplete candidate lists.',
    dataTypes: {input: ['splats'], output: ['raster']},
    useCases: ['measure', 'transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'Port from a frame with cameraKind set to slice.'
      },
      {
        name: 'scene',
        type: 'GPUSplatScene',
        description: 'Frame scene, required for colors or dominantFieldSemanticIds.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest capped alpha included in the field sum.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest occupancy of a valid pixel with a positive contribution.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Per-frame thresholds from getGPUSplatCrossSectionParameterValues.'
      },
      {
        name: 'maximumTileSplats',
        type: 'number',
        default: '4096',
        description: 'Maximum number of listed candidates inspected per pixel.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'fieldDensity',
        type: "GraphDataView<'float32'>",
        description: 'Sum of uncapped Gaussian values, zero at invalid pixels.'
      },
      {
        name: 'occupancy',
        type: "GraphDataView<'float32'>",
        description: 'One minus the product of complements of the capped alpha contributions.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a positive contribution and occupancy reaching minimumOpacity.'
      },
      {
        name: 'colors',
        type: "GraphDataView<'float32x4'>",
        description: 'Optional straight Gaussian-weighted RGB with occupancy in alpha.'
      },
      {
        name: 'dominantFieldRows',
        type: "GraphDataView<'uint32'>",
        description: 'Optional row of largest uncapped value, ties by lowest row index.'
      },
      {
        name: 'dominantFieldSemanticIds',
        type: "GraphDataView<'uint32'>",
        description: 'Optional semantic ID of the row selected by uncapped field value.'
      },
      {
        name: 'contributingCount',
        type: "GraphDataView<'uint32'>",
        description: 'Optional count of admitted rows, zero at invalid pixels.'
      },
      {
        name: 'status',
        type: "Required<Pick<GPUCandidateStatusPort, 'candidateOverflow'>>",
        description: 'candidateOverflow indicates frame pair, projection or tile-walk loss.'
      }
    ],
    example: `import {
  GPUSplatCrossSection, type GPUSplatFrame
} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// Build sliceFrame with getSplatVerticalSectionCamera and add it to graph.
declare const graph: GPUCommandGraph;
declare const sliceFrame: GPUSplatFrame;
const pixelCount = sliceFrame.port.width * sliceFrame.port.height;

graph.add(new GPUSplatCrossSection({
  frame: sliceFrame.port,
  output: {
    fieldDensity: createTransientView(graph, 'section-density', 'float32', pixelCount),
    occupancy: createTransientView(graph, 'section-occupancy', 'float32', pixelCount),
    validity: createTransientView(graph, 'section-validity', 'uint32', pixelCount),
    status: {candidateOverflow: createTransientView(graph, 'section-overflow', 'uint32', 1)}
  }
}));`,
    preview: {
      kind: 'raster',
      seed: 9313,
      caption: 'A moving vertical slice through a synthetic mountain scene.'
    },
    related: ['splat-frame', 'splat-coverage', 'splat-to-voxel-grid', 'splat-elevation-profile'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-orthomosaic',
    symbol: 'GPUSplatOrthomosaic',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Orthomosaic',
    summary: 'Makes a north-up color image of the splat scene as seen from straight above.',
    explanation:
      'Use it to make a base-color map or drape color over a surface model on the same grid. ' +
      'Each cell blends splats front to back and is transparent below `minimumOpacity`. ' +
      'Check `status.candidateOverflow` for an incomplete blend.',
    dataTypes: {input: ['splats'], output: ['raster']},
    useCases: ['classify', 'transform'],
    domains: ['three-d', 'remote-sensing', 'cartography'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'Orthographic frame port built with getSplatNadirCamera.'
      },
      {
        name: 'scene',
        type: "Pick<GPUSplatScene, 'colors'>",
        required: true,
        description: 'Packed base color in frame row order. The input alpha channel is ignored.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest splat alpha that contributes to the blend.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest accumulated opacity for a valid pixel.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Two live thresholds packed by getGPUSplatOrthomosaicParameterValues.'
      },
      {
        name: 'premultiplied',
        type: 'boolean',
        default: 'false',
        description: 'Keep RGB multiplied by opacity. Fixed at construction.'
      },
      {
        name: 'maximumTileSplats',
        type: 'number',
        default: '4096',
        description: 'Cap on candidate rows inspected per pixel.'
      },
      {
        name: 'output',
        type: 'GPUSplatOrthomosaicOutput',
        required: true,
        description: 'Caller-owned raster and status views in separate buffers.'
      }
    ],
    outputs: [
      {
        name: 'colors',
        type: "GraphDataView<'float32x4'>",
        description: 'Linear RGBA per pixel. Invalid pixels are transparent black.'
      },
      {
        name: 'packedColors',
        type: "GraphDataView<'uint32'>",
        description: 'Optional RGBA8 per pixel, with red in the lowest byte.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: '1 for a positive-weight blend that reaches minimumOpacity, else 0.'
      },
      {
        name: 'status',
        type: "GPUSplatOrthomosaicOutput['status']",
        description: 'candidateOverflow flags candidate loss in the frame or a capped tile walk.'
      }
    ],
    example: `import {
  GPUSplatOrthomosaic, getRasterGridAffineFromSplatGrid
} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// graph already contains frame, a GPUSplatFrame built on splatGrid.
// scene.colors is the packed base color for that frame's scene.
const cellCount = splatGrid.width * splatGrid.height;
const colors = createTransientView(graph, 'mosaic-colors', 'float32x4', cellCount);
const validity = createTransientView(graph, 'mosaic-validity', 'uint32', cellCount);
const candidateOverflow = createTransientView(graph, 'mosaic-loss', 'uint32', 1);
graph.add(new GPUSplatOrthomosaic({
  frame: frame.port, scene, premultiplied: true,
  output: {colors, validity, status: {candidateOverflow}}
}));
const rasterGrid = getRasterGridAffineFromSplatGrid(splatGrid);`,
    preview: {
      kind: 'raster',
      seed: 9314,
      caption: 'North-up color of a synthetic mountain survey.'
    },
    related: ['splat-frame', 'splat-coverage', 'splat-to-dsm', 'splat-attribute-raster'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-to-dsm',
    symbol: 'GPUSplatToDSM',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Digital Surface Model',
    summary: 'Measures visible surface elevation in each cell of a north-up grid.',
    explanation:
      'Use it when you need visible elevation in scene units for terrain analysis. ' +
      'By default, canopy and roofs can set the height at the `firstSurfaceOpacity` crossing. ' +
      'Cells without a qualified surface are invalid.',
    dataTypes: {input: ['splats'], output: ['terrain', 'raster']},
    useCases: ['measure', 'transform'],
    domains: ['three-d', 'remote-sensing', 'hydrology'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'Orthographic frame port built with getSplatNadirCamera.'
      },
      {
        name: 'scene',
        type: 'GPUSplatScene',
        description: "Frame's scene for 'ray-maximum' (default). Omit for 'center'."
      },
      {
        name: 'surface',
        type: 'GPUSplatToDSMSurface',
        default: "'first-surface'",
        description: 'Chooses the visible return or a weighted mean. Fixed at construction.'
      },
      {
        name: 'splatDepth',
        type: "'center' | 'ray-maximum'",
        default: "'ray-maximum'",
        description: 'Use splat centre depth or the density peak along each cell’s vertical ray.'
      },
      {
        name: 'firstSurfaceOpacity',
        type: 'number',
        default: '0.5',
        description: 'Accumulated opacity threshold for the first-surface selection.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest accumulated opacity for a valid cell.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Four live thresholds packed by getGPUSplatToDSMParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUSplatToDSMOutput',
        required: true,
        description: 'Caller-owned elevation, validity and status views in separate buffers.'
      }
    ],
    outputs: [
      {
        name: 'elevations',
        type: "GraphDataView<'float32'>",
        description: 'Visible elevation in scene units. Invalid cells are zero-filled.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: '1 for a selected surface with sufficient opacity, or 0 for no data.'
      },
      {
        name: 'opacity',
        type: "GraphDataView<'float32'>",
        description: 'Optional accumulated opacity in valid cells. Zero for invalid cells.'
      },
      {
        name: 'heightRange',
        type: "GraphDataView<'float32'>",
        description: 'Optional span of contributing elevations. Zero for invalid cells.'
      },
      {
        name: 'status',
        type: 'GPUSplatToDSMStatus',
        description: 'validCount tallies cells with data. candidateOverflow flags candidate loss.'
      }
    ],
    example: `import {
  GPUSplatToDSM, getRasterGridAffineFromSplatGrid
} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// graph already contains frame, a GPUSplatFrame built from scene on splatGrid.
const cellCount = splatGrid.width * splatGrid.height;
const elevations = createTransientView(graph, 'dsm-elevations', 'float32', cellCount);
const validity = createTransientView(graph, 'dsm-validity', 'uint32', cellCount);
const validCount = createTransientView(graph, 'dsm-valid-count', 'uint32', 1);
const candidateOverflow = createTransientView(graph, 'dsm-loss', 'uint32', 1);
graph.add(new GPUSplatToDSM({
  frame: frame.port, scene, firstSurfaceOpacity: 0.5,
  output: {elevations, validity, status: {validCount, candidateOverflow}}
}));
const rasterGrid = getRasterGridAffineFromSplatGrid(splatGrid);`,
    preview: {
      kind: 'terrain',
      seed: 9315,
      caption: 'North-up first-surface elevation of a synthetic mountain survey.'
    },
    related: [
      'splat-frame',
      'splat-orthomosaic',
      'splat-elevation-profile',
      'splat-change-detection'
    ],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-viewshed',
    symbol: 'GPUSplatViewshed',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Viewshed',
    summary: 'Measures how much light reaches each target from an observer or along parallel rays.',
    explanation:
      'Use one perspective frame for targets that share an observer, or an orthographic ' +
      'frame to look for shadows along a light direction. Contributing splats attenuate the ' +
      'ray at their centre depths before the biased target depth. If `status.candidateOverflow` ' +
      'is set, the reported transmittance and occluders may be incomplete.',
    dataTypes: {input: ['splats', 'points'], output: ['points', 'table']},
    useCases: ['measure', 'classify'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'Perspective observer frame or orthographic frame for parallel rays.'
      },
      {
        name: 'targets',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed XYZ positions in the same local Cartesian frame as the splats.'
      },
      {
        name: 'visibilityThreshold',
        type: 'number',
        default: '0.5',
        description: 'Smallest transmittance that counts as visible, in [0, 1].'
      },
      {
        name: 'depthBias',
        type: 'number',
        default: '0',
        description: 'Signed offset subtracted from target depth, in scene units.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest alpha that contributes to attenuation, in [0, 1].'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Three live settings from getGPUSplatViewshedParameterValues.'
      },
      {
        name: 'maximumTileSplats',
        type: 'number',
        default: '4096',
        description: 'Compile-time cap on the listed splats inspected per target.'
      },
      {
        name: 'output',
        type: 'GPUSplatViewshedOutput',
        required: true,
        description: 'Caller-owned target columns and status scalars in separate buffers.'
      }
    ],
    outputs: [
      {
        name: 'transmittance',
        type: "GraphDataView<'float32'>",
        description: 'Remaining light fraction. Zero for outside, invalid, or inactive targets.'
      },
      {
        name: 'targetStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Codes 0–5 for visible, occluded, outside, invalid, truncated and inactive.'
      },
      {
        name: 'occluderRows',
        type: "GraphDataView<'uint32'>",
        description: 'Optional scene row with the largest drop in transmittance, or 0xffffffff.'
      },
      {
        name: 'occluderDepths',
        type: "GraphDataView<'float32'>",
        description: 'Optional camera-space centre depth of that occluder, or zero if none.'
      },
      {
        name: 'status',
        type: "GPUSplatViewshedOutput['status']",
        description: 'visibleCount counts visible targets. candidateOverflow flags possible loss.'
      }
    ],
    example: `import {
  GPUSplatViewshed, type GPUSplatViewshedProps
} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// observerFrame is the port of a perspective GPUSplatFrame already on graph.
export function addViewshed(
  graph: GPUCommandGraph,
  observerFrame: GPUSplatViewshedProps['frame'],
  targets: GPUSplatViewshedProps['targets'],
  id = 'viewshed-query'
) {
  const output = {
    transmittance: createTransientView(graph, id + '-transmittance', 'float32', targets.length),
    targetStatus: createTransientView(graph, id + '-target-status', 'uint32', targets.length),
    status: {
      visibleCount: createTransientView(graph, id + '-visible-count', 'uint32', 1),
      candidateOverflow: createTransientView(graph, id + '-candidate-overflow', 'uint32', 1)
    }
  };
  graph.add(new GPUSplatViewshed({id, frame: observerFrame, targets, depthBias: 0.2, output}));
  return output;
}`,
    preview: {
      kind: 'terrain',
      seed: 93714,
      caption: 'Aim the summit camera across a synthetic mountain to see visible targets.'
    },
    related: ['splat-frame', 'splat-depth-to-point-cloud', 'splat-raycast'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-elevation-profile',
    symbol: 'GPUSplatElevationProfile',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Elevation Profile',
    summary: 'Samples surface elevation and vertical dispersion at stations along a transect.',
    explanation:
      'Use it to measure the selected splat surface along a path without first making a raster. ' +
      'First surface selects the depth where accumulated opacity reaches firstSurfaceOpacity, ' +
      'so it can include vegetation and structures. ' +
      'Check rowStatus for stations with no usable surface.',
    dataTypes: {input: ['splats', 'points'], output: ['table']},
    useCases: ['measure'],
    domains: ['three-d', 'hydrology'],
    params: [
      {
        name: 'frame',
        type: 'GPUSplatFramePort',
        required: true,
        description: 'Orthographic frame port built with a north-up nadir camera.'
      },
      {
        name: 'stations',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Scene XY station positions, writable at fixed capacity.'
      },
      {
        name: 'scene',
        type: 'GPUSplatScene',
        description: 'Default ray-maximum requires the original frame scene. Omit for center.'
      },
      {
        name: 'surface',
        type: "'first-surface' | 'expected' | 'median'",
        default: "'first-surface'",
        description: 'Depth statistic used to choose the surface elevation.'
      },
      {
        name: 'splatDepth',
        type: "'center' | 'ray-maximum'",
        default: "'ray-maximum'",
        description: 'Gaussian centre or peak response along the vertical ray.'
      },
      {
        name: 'firstSurfaceOpacity',
        type: 'number',
        default: '0.5',
        description: 'Accumulated opacity that selects the first surface.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Smallest contributing alpha at a station.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Per-frame thresholds from getGPUSplatElevationProfileParameterValues.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'elevations',
        type: "GraphDataView<'float32'>",
        description: 'Surface elevation in scene units, zero for nonzero rowStatus.'
      },
      {
        name: 'opacity',
        type: "GraphDataView<'float32'>",
        description: 'Ray opacity, computed from the available prefix when truncated.'
      },
      {
        name: 'dispersion',
        type: "GraphDataView<'float32'>",
        description: 'Weighted elevation standard deviation, zero for nonzero rowStatus.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Per-station result code. Zero means the station is valid.'
      },
      {
        name: 'status',
        type: "GPUSplatElevationProfileOutput['status']",
        description: 'validCount and candidateOverflow, with optional stationOverflow.'
      }
    ],
    example: `import {
  GPUSplatElevationProfile, type GPUSplatFrame, type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import {
  createTransientView, type GPUCommandGraph, type GraphDataView
} from '@luma.gl/graph/gpu-core';
// frame uses getSplatNadirCamera and is already on graph. stations are packed scene XY.
declare const graph: GPUCommandGraph;
declare const frame: GPUSplatFrame;
declare const scene: GPUSplatScene;
declare const stations: GraphDataView<'float32x2'>;
const count = stations.length;
graph.add(new GPUSplatElevationProfile({
  frame: frame.port, scene, stations, surface: 'first-surface',
  output: {
    elevations: createTransientView(graph, 'profile-elevation', 'float32', count),
    opacity: createTransientView(graph, 'profile-opacity', 'float32', count),
    dispersion: createTransientView(graph, 'profile-dispersion', 'float32', count),
    rowStatus: createTransientView(graph, 'profile-row-status', 'uint32', count),
    status: {
      validCount: createTransientView(graph, 'profile-count', 'uint32', 1),
      candidateOverflow: createTransientView(graph, 'profile-overflow', 'uint32', 1)
    }
  }
}));`,
    preview: {
      kind: 'terrain',
      seed: 9317,
      caption: 'First-surface elevation on a transect across a synthetic mountain.'
    },
    related: ['splat-cross-section', 'splat-to-dsm', 'splat-depth'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-change-detection',
    symbol: 'GPUSplatChangeDetection',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Survey Change Detection',
    summary: 'Flags elevation or camera depth changes beyond a detection limit in aligned surveys.',
    explanation:
      'Use it for repeat surveys rendered on the same map grid or camera. ' +
      'It subtracts before from after and tests the difference against a floor or an uncertainty ' +
      'limit from surface variance and registration error, whichever is larger. ' +
      '`status.candidateOverflow` flags incomplete inputs.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['detect-change', 'measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {name: 'width', type: 'number', required: true, description: 'Columns in both surveys.'},
      {name: 'height', type: 'number', required: true, description: 'Rows in both surveys.'},
      {
        name: 'surfaceKind',
        type: "'elevation' | 'depth'",
        required: true,
        description: 'Positive change means higher elevation or farther camera depth.'
      },
      {
        name: 'before',
        type: "GPUSplatChangeDetectionProps['before']",
        required: true,
        description: 'Earlier surface and validity, with optional variance and producer status.'
      },
      {
        name: 'after',
        type: "GPUSplatChangeDetectionProps['after']",
        required: true,
        description: 'Later surface on the same grid or camera, in the same units.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Five per-frame settings from getGPUSplatChangeDetectionParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUSplatChangeDetectionOutput',
        required: true,
        description: 'Separate caller-owned buffers for each raster and status scalar.'
      }
    ],
    outputs: [
      {
        name: 'difference',
        type: "GraphDataView<'float32'>",
        description: 'After minus before in scene units, zero without both surfaces.'
      },
      {
        name: 'levelOfDetection',
        type: "GraphDataView<'float32'>",
        description: 'Local detection limit in scene units, zero when unavailable.'
      },
      {
        name: 'significance',
        type: "GraphDataView<'float32'>",
        description: 'Signed z score clamped to ±1,000,000.'
      },
      {
        name: 'changeClass',
        type: "GraphDataView<'uint32'>",
        description: 'Within limit, gain, loss, appeared, disappeared or no data, coded 0–5.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for comparable cells (classes 0–2), zero elsewhere.'
      },
      {
        name: 'colorDifference',
        type: "GraphDataView<'float32'>",
        description: 'Optional Euclidean RGB difference for usable color and surface pairs.'
      },
      {
        name: 'colorChanged',
        type: "GraphDataView<'uint32'>",
        description: 'Optional flag where class 0 exceeds the RGB distance threshold.'
      },
      {
        name: 'status',
        type: 'GPUSplatChangeDetectionStatus',
        description: 'Class totals, nonfinite count, upstream loss flag and optional volumes.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatChangeDetection, getGPUSplatChangeDetectionParameterValues,
  GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH, type GPUSplatChangeDetectionOutput,
  type GPUSplatDepthVariancePort, type GPUSplatRasterGrid, type GPUSplatToDSMOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
type Survey = readonly [GPUSplatToDSMOutput, GPUSplatDepthVariancePort]; // Aligned on grid
type Output = GPUSplatChangeDetectionOutput & {
  status: {candidateOverflow: GraphDataView<'uint32'>}
};
export function addSurveyChange(graph: GPUCommandGraph, grid: GPUSplatRasterGrid,
  surveys: readonly [Survey, Survey], output: Output) {
  const epoch = ([dsm, varianceRaster]: Survey) => ({
    surface: dsm.elevations, validity: dsm.validity, surfaceStatus: dsm.status,
    splatDepth: 'ray-maximum' as const, varianceRaster
  });
  const settings = new GPUParameterBuffer(graph.device, {
    id: 'change-settings', format: 'float32', length: GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
    values: getGPUSplatChangeDetectionParameterValues({registrationError: 0.08})});
  graph.add(new GPUSplatChangeDetection({width: grid.width, height: grid.height,
    surfaceKind: 'elevation', before: epoch(surveys[0]), after: epoch(surveys[1]),
    parameters: settings.importToGraph(graph), output}));
  return settings;
}`,
    preview: {
      kind: 'terrain',
      seed: 9371,
      caption: 'Elevation gains and losses between two aligned synthetic surveys.'
    },
    related: ['splat-to-dsm', 'splat-depth-variance', 'splat-depth', 'splat-transform'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-transform',
    symbol: 'GPUSplatTransform',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Transform',
    summary: 'Rotates, uniformly scales and translates a Gaussian splat scene.',
    explanation:
      'Use it to move a decoded capture into a local survey frame before comparing scenes. ' +
      'The rotation and scale also update each Gaussian’s orientation and size. ' +
      'Masked and invalid rows pass through, and `invalidCount` tallies unmasked failures.',
    dataTypes: {input: ['splats'], output: ['splats']},
    useCases: ['transform'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed decoded geometry and opacity, with an optional mask.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Eight live words for the quaternion, positive scale and translation.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Local planar coordinates with a native linear unit.'
      },
      {
        name: 'output',
        type: 'GPUSplatTransformOutput',
        required: true,
        description: 'Caller-owned geometry and status in separate buffers.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Transformed centre per row in local scene units.'
      },
      {
        name: 'scales',
        type: "GraphDataView<'float32x3'>",
        description: 'Scaled one-sigma axis lengths per row.'
      },
      {
        name: 'rotations',
        type: "GraphDataView<'float32x4'>",
        description: 'Normalized [w, x, y, z] orientations, except pass-through rows.'
      },
      {
        name: 'status',
        type: "GPUSplatTransformOutput['status']",
        description: 'One uint32 invalidCount for unmasked invalid input rows.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUSplatTransform, getGPUSplatTransformParameterValues, type GPUSplatScene}
  from '@luma-contributors/analysis/splat-analysis';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';

function addSurveyTransform(graph: GPUCommandGraph, scene: GPUSplatScene): GPUSplatScene {
  const values = getGPUSplatTransformParameterValues({
    rotation: [Math.SQRT1_2, 0, 0, Math.SQRT1_2], scale: 1, translation: [25, 0, 0]
  });
  const settings = new GPUParameterBuffer(graph.device, {
    id: 'survey-similarity', format: 'float32', length: values.length, values
  });
  const rows = scene.positions.length;
  const positions = createTransientView(graph, 'local-centres', 'float32x3', rows);
  const scales = createTransientView(graph, 'local-scales', 'float32x3', rows);
  const rotations = createTransientView(graph, 'local-rotations', 'float32x4', rows);
  const invalidCount = createTransientView(graph, 'local-invalid', 'uint32', 1);
  graph.add(new GPUSplatTransform({
    scene, parameters: settings.importToGraph(graph),
    output: {positions, scales, rotations, status: {invalidCount}}
  }));
  return {...scene, positions, scales, rotations};
}`,
    preview: {
      kind: 'affine-transform',
      seed: 9481,
      caption: 'Matching centres before and after a similarity on a synthetic mountain.'
    },
    related: ['splat-selection', 'splat-change-detection', 'splat-frame'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-to-triplet',
    symbol: 'GPUSplatToTriplet',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Gaussian splat to triplet',
    summary: 'Encodes each flat Gaussian as its centre and two oriented one-sigma endpoints.',
    explanation:
      'Use the ordered points as local Cartesian input to a caller’s deformation stage. ' +
      'The shortest scale is omitted, and float32 point spacing can change retained lengths. ' +
      'Up to 3,728,270 rows fit the default binding, subject to the device’s aligned range limit.',
    dataTypes: {input: ['splats', 'table'], output: ['point-cloud', 'table']},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatTripletScene',
        required: true,
        description: 'Packed centres, linear scales, [w, x, y, z] rotations, IDs and optional mask.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Local Cartesian frame with one linear unit across axes.'
      },
      {
        name: 'output',
        type: 'GPUSplatToTripletOutput',
        required: true,
        description: 'Packed destinations on separate buffers, disjoint from the inputs.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Three rows per Gaussian, in centre, first endpoint, second endpoint order.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One when both edge maxima lie in [2⁻⁶³, 2⁶³] and angle sine exceeds 2⁻¹².'
      },
      {
        name: 'materialIds',
        type: "GraphDataView<'uint32'>",
        description: 'Original material IDs copied for every row.'
      },
      {
        name: 'sourceIds',
        type: "GraphDataView<'uint32'>",
        description: 'Original source IDs copied for every row.'
      },
      {
        name: 'status',
        type: "GPUSplatToTripletOutput['status']",
        description: 'invalidCount tallies unmasked rows with invalid geometry or unusable edges.'
      }
    ],
    example: `import {GPUSplatToTriplet, type GPUSplatTripletScene}
  from '@luma-contributors/analysis/splat-analysis';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';

function encodeTriplets(graph: GPUCommandGraph, scene: GPUSplatTripletScene) {
  const rows = scene.positions.length;
  const output = {
    positions: createTransientView(graph, 'triplet-positions', 'float32x3', 3 * rows),
    validity: createTransientView(graph, 'triplet-validity', 'uint32', rows),
    materialIds: createTransientView(graph, 'triplet-materials', 'uint32', rows),
    sourceIds: createTransientView(graph, 'triplet-sources', 'uint32', rows),
    status: {invalidCount: createTransientView(graph, 'encode-invalid', 'uint32', 1)}
  };
  graph.add(new GPUSplatToTriplet({scene, output}));
  return output;
}`,
    preview: {
      kind: 'points',
      caption: 'The encoded centre and two oriented endpoints of one synthetic Gaussian.'
    },
    related: ['splat-from-triplet', 'splat-transform', 'splat-principal-axes'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-from-triplet',
    symbol: 'GPUSplatFromTriplet',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Gaussian splat from triplet',
    summary: 'Recovers flat Gaussian covariance and an oriented normal from three deformed points.',
    explanation:
      'Keep the original point order and pass through the encoder IDs and validity mask. ' +
      'The decoder drops shear parallel to the first edge when it orthogonalizes the second. ' +
      'Batches have a 3,728,270-row cap, with nonzero edge maxima in [2⁻⁶³, 2⁶³].',
    dataTypes: {input: ['point-cloud', 'table'], output: ['point-cloud', 'table']},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'triplets',
        type: 'GPUSplatTripletInput',
        required: true,
        description: 'Three ordered float32x3 points per Gaussian, copied IDs and optional mask.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Local Cartesian frame with one linear unit across axes.'
      },
      {
        name: 'output',
        type: 'GPUSplatFromTripletOutput',
        required: true,
        description: 'Packed destinations on separate buffers, disjoint from the inputs.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'The first point of each usable or degenerate triplet.'
      },
      {
        name: 'covariance',
        type: "GraphDataView<'float32x3'>",
        description: 'Rows [xx, xy, xz] and [yy, yz, zz] per usable triplet.'
      },
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        description: 'The unit normal following the deformed winding.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for usable, certified packed covariance with two retained variances.'
      },
      {
        name: 'degenerate',
        type: "GraphDataView<'uint32'>",
        description: 'One for a zero edge or angle sine at most 2⁻¹² in the supported range.'
      },
      {
        name: 'materialIds',
        type: "GraphDataView<'uint32'>",
        description: 'Original material IDs copied for every row.'
      },
      {
        name: 'sourceIds',
        type: "GraphDataView<'uint32'>",
        description: 'Original source IDs copied for every row.'
      },
      {
        name: 'status',
        type: "GPUSplatFromTripletOutput['status']",
        description: 'invalidCount tracks numeric failures, unresolvedCount tallies degeneracy.'
      }
    ],
    example: `import {GPUSplatFromTriplet, type GPUSplatTripletInput}
  from '@luma-contributors/analysis/splat-analysis';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';

function decodeTriplets(graph: GPUCommandGraph, triplets: GPUSplatTripletInput) {
  const rows = triplets.sourceIds.length;
  const output = {
    positions: createTransientView(graph, 'recovered-centres', 'float32x3', rows),
    covariance: createTransientView(graph, 'recovered-covariance', 'float32x3', 2 * rows),
    normals: createTransientView(graph, 'recovered-normals', 'float32x3', rows),
    validity: createTransientView(graph, 'recovered-validity', 'uint32', rows),
    degenerate: createTransientView(graph, 'recovered-degenerate', 'uint32', rows),
    materialIds: createTransientView(graph, 'recovered-materials', 'uint32', rows),
    sourceIds: createTransientView(graph, 'recovered-sources', 'uint32', rows),
    status: {
      invalidCount: createTransientView(graph, 'decode-invalid', 'uint32', 1),
      unresolvedCount: createTransientView(graph, 'decode-unresolved', 'uint32', 1)
    }
  };
  graph.add(new GPUSplatFromTriplet({triplets, output}));
  return output;
}`,
    preview: {
      kind: 'affine-transform',
      caption: 'The one-sigma outline recovered from an illustrative deformed triplet.'
    },
    related: ['splat-to-triplet', 'splat-transform', 'splat-principal-axes'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-selection',
    symbol: 'GPUSplatSelection',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Selection',
    summary: 'Marks Gaussian splats that pass all enabled spatial and attribute filters.',
    explanation:
      'Use the mask to isolate a region or filter a capture before projection or sampling. ' +
      'The box, sphere, opacity, largest axis length and class tests can be combined. ' +
      'Extent mode uses bounding spheres, so it can keep ellipsoids that miss the region.',
    dataTypes: {input: ['splats'], output: ['splats', 'table']},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed decoded scene with semanticIds when class filtering is enabled.'
      },
      {
        name: 'criteria',
        type: 'GPUSplatSelectionCriteria',
        required: true,
        description: 'Fixed tests and optional class list mode and capacity.'
      },
      {
        name: 'regionMode',
        type: "'centers' | 'extent'",
        default: "'centers'",
        description: 'Test centres or conservative bounding spheres against the region.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: '52 live words packed for the same criteria used at construction.'
      },
      {
        name: 'output',
        type: 'GPUSplatSelectionOutput',
        required: true,
        description: 'Caller-owned mask and status views in separate buffers.'
      }
    ],
    outputs: [
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'One word per input row, 1 to keep and 0 to reject.'
      },
      {
        name: 'status',
        type: "GPUSplatSelectionOutput['status']",
        description: 'keptCount tallies ones in mask, invalidCount counts unmasked invalid rows.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUSplatSelection, getGPUSplatSelectionParameterValues, type GPUSplatScene}
  from '@luma-contributors/analysis/splat-analysis';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';

function addSurveySelection(graph: GPUCommandGraph, scene: GPUSplatScene): GPUSplatScene {
  const criteria = {box: true, opacityRange: true};
  const values = getGPUSplatSelectionParameterValues(criteria, {
    box: {center: [0, 0, 40], halfSizes: [50, 50, 40], rotation: [1, 0, 0, 0]},
    opacityRange: [0.25, 1]
  });
  const settings = new GPUParameterBuffer(graph.device, {
    id: 'survey-window', format: 'uint32', length: values.length, values
  });
  const mask = createTransientView(graph, 'keep-mask', 'uint32', scene.positions.length);
  const keptCount = createTransientView(graph, 'kept-count', 'uint32', 1);
  const invalidCount = createTransientView(graph, 'selection-invalid', 'uint32', 1);
  graph.add(new GPUSplatSelection({
    scene, criteria, parameters: settings.importToGraph(graph),
    output: {mask, status: {keptCount, invalidCount}}
  }));
  return {...scene, mask};
}`,
    preview: {
      kind: 'point-cloud',
      seed: 9482,
      caption: 'Land-cover classes of splats kept by a box on a synthetic mountain.'
    },
    related: ['splat-transform', 'splat-to-point-cloud', 'splat-outlier-detection'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-voxel-merge',
    symbol: 'GPUSplatVoxelMerge',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Voxel Merge',
    summary: 'Fits one Gaussian to the splats centred in each occupied cubic voxel.',
    explanation:
      'Use it to build a coarser scene by fitting the mass-weighted mean and covariance of the ' +
      'retained splats in each voxel. Use `GPUSplatSimplify` when boundaries between classes ' +
      'matter. Check `candidateOverflow` for voxels where the source-row cap dropped splats.',
    dataTypes: {input: ['splats'], output: ['splats']},
    useCases: ['transform', 'summarize'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian columns. Optional colors and class IDs need matching outputs.'
      },
      {
        name: 'grid',
        type: 'GPUSplatVoxelGrid',
        required: true,
        description: 'Cubic grid in scene units. Lower faces are included, upper faces excluded.'
      },
      {
        name: 'minimumScale',
        type: 'number',
        default: '1e-6',
        description: 'Positive normal float32 floor for each fitted scale, in scene units.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Five packed words for live grid origin, cell size and scale floor.'
      },
      {
        name: 'maximumRowsPerVoxel',
        type: 'number',
        default: '1024',
        description: 'Maximum retained rows per voxel, taken in input order.'
      },
      {
        name: 'outputCapacity',
        type: 'number',
        required: true,
        description: 'Rows allocated per compact column. Zero requests counts only.'
      },
      {
        name: 'output',
        type: 'GPUSplatVoxelMergeOutput',
        required: true,
        description: 'Separate writable views for the compact columns and status scalars.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Fitted centres in ascending voxel-key order. Unused rows hold NaN.'
      },
      {
        name: 'scales',
        type: "GraphDataView<'float32x3'>",
        description: 'Fitted one-sigma lengths in ascending order, in scene units.'
      },
      {
        name: 'rotations',
        type: "GraphDataView<'float32x4'>",
        description: 'Fitted unit quaternions [w, x, y, z] with nonnegative w.'
      },
      {
        name: 'opacities',
        type: "GraphDataView<'float32'>",
        description: 'Retained mass divided by fitted scale product, capped at one.'
      },
      {
        name: 'sourceCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Number of retained source rows per emitted voxel.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'One for compact rows inside status.count and zero for unused rows.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Fit flags for saturation, flooring, zero mass and numerical or color loss.'
      },
      {
        name: 'status',
        type: 'GPUSplatVoxelMergeStatus',
        description: 'Written and required counts, capacity loss, invalid rows and approximation.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatVoxelMerge, GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH,
  getGPUSplatVoxelMergeParameterValues, type GPUSplatScene, type GPUSplatVoxelGrid,
  type GPUSplatVoxelMergeOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// Default grid covers the synthetic 16:9 survey. Output columns are caller-owned.
export function addSurveyVoxelMerge(
  graph: GPUCommandGraph, scene: GPUSplatScene, output: GPUSplatVoxelMergeOutput,
  grid: GPUSplatVoxelGrid = {origin: [-871, -496, -16], cellSize: 32, dimensions: [109, 62, 39]}
) {
  const settings = new GPUParameterBuffer(graph.device, {
    id: 'voxel-merge-settings', format: 'float32',
    length: GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH,
    values: getGPUSplatVoxelMergeParameterValues({}, grid)
  });
  graph.add(new GPUSplatVoxelMerge({
    scene, grid, parameters: settings.importToGraph(graph),
    outputCapacity: output.positions.length, output
  }));
  return settings; // Keep alive while the graph uses it.
}`,
    preview: {
      kind: 'point-cloud',
      seed: 93202,
      caption: 'Synthetic survey voxels coloured by source count and sized by fitted scale.'
    },
    related: ['splat-simplify', 'splat-to-voxel-grid', 'splat-frame'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-simplify',
    symbol: 'GPUSplatSimplify',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Simplify',
    summary: 'Merges Gaussian splats with matching voxel, attribute or group labels.',
    explanation:
      'Use it to reduce a scene while retaining boundaries encoded in its grouping key. ' +
      'The key can combine voxels, classes, colour bins and shortest-axis bins, or you can ' +
      'provide group labels. Oversized groups pass through unchanged and set `candidateOverflow`.',
    dataTypes: {input: ['splats'], output: ['splats']},
    useCases: ['transform', 'summarize'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian columns. Optional colors and class IDs need matching outputs.'
      },
      {
        name: 'key',
        type: 'GPUSplatSimplifyKey',
        description: 'Voxel, colour bins, shortest-axis bins or class. Supply key or groupIds.'
      },
      {
        name: 'groupIds',
        type: "GraphDataView<'uint32'>",
        description: 'One label per input row. Label 0xffffffff copies the row individually.'
      },
      {
        name: 'groupStatus',
        type: 'GPUSplatSimplifyGroupStatus',
        description: 'Optional loss and convergence status from the producer of groupIds.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Six packed words for live voxel origin, size and scale bounds.'
      },
      {
        name: 'maximumMergedScale',
        type: 'number',
        default: 'largest finite float32',
        description: 'Largest allowed fitted one-sigma scale. Larger fits copy the input rows.'
      },
      {
        name: 'maximumRowsPerGroup',
        type: 'number',
        default: '1024',
        description: 'Largest group eligible to fit. Larger groups copy every source row.'
      },
      {
        name: 'outputCapacity',
        type: 'number',
        required: true,
        description: 'Rows allocated per compact column. Zero requests counts only.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Fitted or copied centres. Unused rows hold NaN.'
      },
      {
        name: 'scales',
        type: "GraphDataView<'float32x3'>",
        description: 'Ascending fitted one-sigma scales or the original scales.'
      },
      {
        name: 'rotations',
        type: "GraphDataView<'float32x4'>",
        description: 'Fitted unit quaternions [w, x, y, z], or original rotations.'
      },
      {
        name: 'opacities',
        type: "GraphDataView<'float32'>",
        description: 'Fitted mass divided by scale product and capped at one, or original opacity.'
      },
      {
        name: 'sourceCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Number of source rows represented by each output row.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'One for compact rows inside status.count and zero for unused rows.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Fit flags for saturation, flooring, zero mass and numerical or color loss.'
      },
      {
        name: 'status',
        type: 'GPUSplatSimplifyStatus',
        description: 'Counts, capacity and supplied-label loss, invalid rows and fit diagnostics.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatSimplify, GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH,
  getGPUSplatSimplifyParameterValues, type GPUSplatScene, type GPUSplatVoxelGrid,
  type GPUSplatSimplifyOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// The synthetic 16:9 survey supplies semanticIds in both scene and output.
export function addSurveySimplify(
  graph: GPUCommandGraph, scene: GPUSplatScene, output: GPUSplatSimplifyOutput,
  voxel: GPUSplatVoxelGrid = {origin: [-871, -496, -16], cellSize: 48, dimensions: [73, 42, 26]}
) {
  const settings = new GPUParameterBuffer(graph.device, {
    id: 'simplify-settings', format: 'float32',
    length: GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH,
    values: getGPUSplatSimplifyParameterValues({maximumMergedScale: 36}, voxel)
  });
  graph.add(new GPUSplatSimplify({
    scene, key: {voxel, semanticClass: true}, parameters: settings.importToGraph(graph),
    outputCapacity: output.positions.length, output
  }));
  return settings; // Keep alive while the graph uses it.
}`,
    preview: {
      kind: 'point-cloud',
      seed: 93203,
      caption: 'Synthetic survey before and after simplification, in the same class colours.'
    },
    related: ['splat-voxel-merge', 'splat-clustering', 'splat-frame'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-transport-morph',
    symbol: 'GPUSplatTransportMorph',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Transport Morph',
    summary: 'Interpolates between two small Gaussian splat scenes in a shared local frame.',
    explanation:
      'Pairwise Gaussian distances guide a balanced transport plan, then the contributor interpolates centres, covariances and colours. This research prototype supports up to 64 splats per scene and requires squared pair cost divided by epsilon to stay at or below 1024. Subnormal masses are suppressed, weighted coordinate terms may round to zero, and rendered alpha depends on compositing.',
    dataTypes: {input: ['splats'], output: ['splats', 'table']},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'source',
        type: 'GPUSplatScene',
        required: true,
        description: '1–64 decoded source rows with RGBA colours and an optional mask.'
      },
      {
        name: 'destination',
        type: 'GPUSplatScene',
        required: true,
        description: '1–64 decoded destination rows in the same frame, with RGBA colours.'
      },
      {
        name: 'search',
        type: "'exhaustive'",
        required: true,
        description: 'Opt in to a dense pair table and equal mass per eligible row.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Native planar metric for the shared local Cartesian frame.'
      },
      {
        name: 'destinationSpatialContext',
        type: 'GPUSpatialContext',
        description: 'When supplied, describes the same frame as spatialContext.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Live t, epsilon and tolerance from the parameter packer.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Sinkhorn sweep budget, from 0 to 256. Zero gives the independent plan.'
      }
    ],
    outputs: [
      {
        name: 'positions, scales, rotations',
        type: "GraphDataView<'float32x3' | 'float32x4'>",
        description: 'Per-pair centre, one-sigma axes and WXYZ orientation.'
      },
      {
        name: 'opacities, colors',
        type: "GraphDataView<'float32' | 'float32x4'>",
        description: 'Per-pair opacity weight and interpolated RGBA.'
      },
      {
        name: 'transportMass',
        type: "GraphDataView<'float32'>",
        description: 'Dense coupling probability, with source row outermost.'
      },
      {
        name: 'sourceRows, destinationRows, validity',
        type: "GraphDataView<'uint32'>",
        description: 'Both endpoint row indices and one live-pair flag per slot.'
      },
      {
        name: 'barycentricPositions',
        type: "GraphDataView<'float32x3'>",
        description: 'Conditional destination centre per source, NaN without mass.'
      },
      {
        name: 'maximumMarginalError',
        type: "GraphDataView<'float32'>",
        description: 'Largest absolute marginal error of the published plan, or NaN.'
      },
      {
        name: 'status',
        type: "GPUSplatTransportMorphOutput['status']",
        description: 'Sweep count, convergence, budget exit, validity and completeness.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatTransportMorph, getGPUSplatTransportMorphParameterValues
} from '@luma-contributors/analysis/splat-analysis';

// source and destination share a local Cartesian frame.
// output has pair-sized splat columns, a source-sized map and scalar status views.
const values = getGPUSplatTransportMorphParameterValues({t: 0.5, epsilon: 2});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'morph-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatTransportMorph({
  source, destination, search: 'exhaustive', parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9303,
      caption: 'Two blue splats morph into three orange splats. Dots mark input centres.'
    },
    related: ['splat-frame', 'splat-orthomosaic', 'splat-overlap'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-blocked-transport-morph',
    symbol: 'GPUSplatBlockedTransportMorph',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Blocked Splat Transport Morph',
    summary: 'Morphs Gaussian splats within compatible groups and reports unmatched mass by block.',
    explanation:
      'Pack both scenes in the same local Cartesian frame and supply contiguous compatibility blocks. The contributor evaluates eligible pairs in 8×8 tiles and weights each balanced plan by the smaller scene mass share.',
    interpretation: {
      summary: 'Use the per-block diagnostics to compare matched mass and unmatched mass.',
      cautions: [
        {
          text: 'Accepts 1–64 blocks, up to 128 rows per side, 16,384 pairs and 0–256 sweeps per block, and 32,768 graph commands in total. A sole two-sided block of at most 64 rows per side uses the dense path.'
        },
        {
          text: 'Positions must be within ±1e6, scales within [1e-6, 1e6] with a within-splat ratio of at most 64, and pair cost divided by epsilon at most 1,024. Device limits also apply.'
        },
        {
          text: 'If supplied, destinationSpatialContext must describe the same frame as spatialContext. A block may be empty on one side. Zero sweeps give the independent coupling when a block can publish a plan.'
        },
        {
          text: 'The diagnostics include scene shares, normalized marginal error, sweep count, convergence, budget exit, invalid rows, unresolved pairs, completeness and approximation. Float32 rounding and subnormal suppression affect mass, and compositing affects rendered alpha.'
        }
      ]
    },
    dataTypes: {input: ['splats'], output: ['splats', 'table']},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'source',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed decoded source rows with RGBA colours and an optional mask.'
      },
      {
        name: 'destination',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed decoded destination rows with RGBA colours and an optional mask.'
      },
      {
        name: 'blocks',
        type: 'readonly GPUSplatTransportBlock[]',
        required: true,
        description: 'Contiguous source and destination counts in block order for both scenes.'
      },
      {
        name: 'search',
        type: "'exhaustive'",
        required: true,
        description: 'Opt in to evaluating every eligible pair within each compatible block.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Native planar metric for the shared local Cartesian frame.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Live t, epsilon and tolerance from getGPUSplatTransportMorphParameterValues.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Sinkhorn sweeps per block, from 0 to 256.'
      },
      {
        name: 'output',
        type: 'GPUSplatBlockedTransportMorphOutput',
        required: true,
        description: 'Caller-owned pair columns, source-row map and block diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'positions, scales, rotations',
        type: "GraphDataView<'float32x3' | 'float32x4'>",
        description: 'Block-major pair centres, one-sigma axes and WXYZ orientations.'
      },
      {
        name: 'opacities, colors',
        type: "GraphDataView<'float32' | 'float32x4'>",
        description: 'Per-pair opacity weights and interpolated RGBA.'
      },
      {
        name: 'transportMass',
        type: "GraphDataView<'float32'>",
        description: 'Scene-normalized coupling mass, with source row outermost in each block.'
      },
      {
        name: 'sourceRows, destinationRows, validity',
        type: "GraphDataView<'uint32'>",
        description: 'Scene-relative endpoint row indices and a positive-mass validity flag.'
      },
      {
        name: 'barycentricPositions',
        type: "GraphDataView<'float32x3'>",
        description: 'Conditional destination centre per source row, NaN without published mass.'
      },
      {
        name: 'blockDiagnostics',
        type: 'GPUSplatTransportBlockDiagnostics',
        description: 'Per-block matched and unmatched mass, solve diagnostics and status.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatBlockedTransportMorph, getGPUSplatTransportMorphParameterValues
} from '@luma-contributors/analysis/splat-analysis';

// Pack the scenes in block order and allocate 96 pair slots and four diagnostic rows.
const blocks = [
  {sourceCount: 9, destinationCount: 10},
  {sourceCount: 2, destinationCount: 3},
  {sourceCount: 1, destinationCount: 0},
  {sourceCount: 0, destinationCount: 2}
];
const values = getGPUSplatTransportMorphParameterValues({t: 0.5, epsilon: 2.5});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'blocked-morph-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatBlockedTransportMorph({
  source, destination, blocks, search: 'exhaustive', parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9304,
      caption: 'Two groups morph from blue to orange. Isolated points have no partner block.'
    },
    related: ['splat-transport-morph', 'splat-frame', 'splat-orthomosaic'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-shape-statistics',
    symbol: 'GPUSplatShapeStatistics',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Shape Statistics',
    summary: 'Measures the linearity, planarity, sphericity and size of each Gaussian splat.',
    explanation:
      'Use shape scores to distinguish flat discs, needles and rounded splats. ' +
      'The operation also reports ellipsoid measures and a normal along the shortest axis. ' +
      'Check `rowStatus` before using normals because tied shortest axes are ambiguous.',
    dataTypes: {input: ['splats'], output: ['table']},
    useCases: ['measure', 'classify'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed centres, scales, rotations, opacities and optional mask.'
      },
      {
        name: 'output',
        type: 'GPUSplatShapeStatisticsOutput',
        required: true,
        description: 'Caller-owned rowStatus and any requested descriptor or tally views.'
      },
      {
        name: 'needleThreshold',
        type: 'number',
        default: '0.1',
        description: 'Flag when the middle-to-largest scale ratio falls below this value.'
      },
      {
        name: 'oversizedThreshold',
        type: 'number',
        default: 'largest finite float32',
        description: 'Flag when the largest one-sigma length exceeds this size in scene units.'
      },
      {
        name: 'nearTransparentThreshold',
        type: 'number',
        default: '1 / 255',
        description: 'Flag when the splat opacity falls below this value.'
      },
      {
        name: 'ambiguousNormalThreshold',
        type: 'number',
        default: '0.01',
        description: 'Flag when the shortest scale is tied or the planarity is below this value.'
      },
      {
        name: 'orientation',
        type: "'none' | 'viewpoint' | 'up'",
        default: 'none',
        description: 'Keep the axis sign, face the supplied viewpoint, or make z nonnegative.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Eight per-frame words from getGPUSplatShapeStatisticsParameterValues.'
      }
    ],
    outputs: [
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Bits for invalid, needle, oversized, transparent, ambiguous or masked.'
      },
      {
        name: 'shapes',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional linearity, planarity and sphericity, each between zero and one.'
      },
      {
        name: 'sortedScales',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional descending one-sigma lengths in scene units.'
      },
      {
        name: 'normals',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional scene-space unit shortest axis, with ties in local x, y, z order.'
      },
      {
        name: 'measures',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional ellipsoid volume, major-axis disc area and integrated opacity.'
      },
      {
        name: 'status',
        type: 'GPUSplatShapeStatisticsStatus',
        description: 'Optional scalar counts for flagged rows and unmasked invalid rows.'
      }
    ],
    example: `import {GPUSplatShapeStatistics, type GPUSplatScene}
  from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

export function addShapeStatistics(
  graph: GPUCommandGraph,
  scene: GPUSplatScene,
  shapes: GraphDataView<'float32x3'>,
  rowStatus: GraphDataView<'uint32'>
): void {
  graph.add(new GPUSplatShapeStatistics({
    scene, nearTransparentThreshold: 0.3, output: {shapes, rowStatus}
  }));
}

// From Scene and graph setup, allocate both destinations with one row per splat.
// addShapeStatistics(graph, scene, shapes, rowStatus);
// Compile and submit the graph before reading shapes.`,
    preview: {
      kind: 'point-cloud',
      seed: 9581,
      caption: 'Planarity of every splat in a synthetic mountain scene.'
    },
    related: ['splat-principal-axes', 'splat-attribute-raster', 'splat-selection'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-principal-axes',
    symbol: 'GPUSplatPrincipalAxes',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Principal Axes',
    summary: 'Finds the scene-space covariance and principal axes of each Gaussian splat.',
    explanation:
      'Use the eigenvectors and eigenvalues to see which directions a splat extends along ' +
      'and how much variance it has in each. ' +
      'Use shape statistics for linearity, planarity and sphericity. ' +
      'Near-tied eigenvalues can make an axis direction ambiguous even when a vector is returned.',
    dataTypes: {input: ['splats'], output: ['table']},
    useCases: ['measure'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed centres, scales, rotations, opacities and optional mask.'
      },
      {
        name: 'output',
        type: 'GPUSplatPrincipalAxesOutput',
        required: true,
        description: 'Caller-owned eigenvalues, covariances, row flags and optional views.'
      },
      {
        name: 'degeneracyTolerance',
        type: 'number',
        default: '1e-5',
        description: 'Flag adjacent eigenvalues whose gap relative to the larger is at most this.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'One per-frame word from getGPUSplatPrincipalAxesParameterValues.'
      }
    ],
    outputs: [
      {
        name: 'eigenvalues',
        type: "GraphDataView<'float32x3'>",
        description: 'Descending variances in squared scene units.'
      },
      {
        name: 'covariances',
        type: "GraphDataView<'float32'>",
        description: 'Six upper-triangle words per splat in order xx, xy, xz, yy, yz, zz.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Bits for invalid, masked, near-tied eigenvalues or variance overflow.'
      },
      {
        name: 'majorAxes',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional scene-space unit eigenvector for the largest eigenvalue.'
      },
      {
        name: 'middleAxes',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional scene-space unit eigenvector for the middle eigenvalue.'
      },
      {
        name: 'minorAxes',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional scene-space unit eigenvector for the smallest eigenvalue.'
      },
      {
        name: 'anisotropy',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional fractional anisotropy, elongation and flattening.'
      },
      {
        name: 'status',
        type: "Required<Pick<GPUInvalidStatusPort, 'invalidCount'>>",
        description: 'Optional scalar count of unmasked rows that fail scene validation.'
      }
    ],
    example: `import {
  GPUSplatPrincipalAxes, type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

export function addPrincipalAxes(
  graph: GPUCommandGraph,
  scene: GPUSplatScene,
  output: {
    eigenvalues: GraphDataView<'float32x3'>;
    majorAxes: GraphDataView<'float32x3'>;
    covariances: GraphDataView<'float32'>;
    rowStatus: GraphDataView<'uint32'>;
  }
): void {
  graph.add(new GPUSplatPrincipalAxes({scene, output}));
}

// From Scene and graph setup, allocate one row per splat in each destination.
// Covariances are packed scalars, six words per splat.
// addPrincipalAxes(graph, scene, {eigenvalues, majorAxes, covariances, rowStatus});
// Compile and submit the graph before reading the results.`,
    preview: {
      kind: 'lines',
      seed: 9582,
      caption: 'Principal axes at sampled centres in a synthetic mountain survey.'
    },
    related: ['splat-shape-statistics', 'splat-attribute-raster', 'splat-transform'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-collision-query',
    symbol: 'GPUSplatCollisionQuery',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Collision Query',
    summary:
      'Tests ellipsoid poses against Gaussian splats and reports contacts and signed margins.',
    explanation:
      'Use a batch of poses to check clearance against Gaussian ellipsoids at a chosen sigma level. Indexed search refits a GPU BVH and tests pairs where the bounds cannot certify pruning. Probe the map to read a sphere’s capped collision count and nearest margin.',
    dataTypes: {input: ['splats', 'points', 'table'], output: ['table']},
    useCases: ['index', 'classify'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Gaussian centres, one-sigma scales, WXYZ rotations and opacities.'
      },
      {
        name: 'queries',
        type: 'GPUSplatCollisionPoses',
        required: true,
        description: 'Packed pose centres, positive semi-axis lengths and WXYZ rotations.'
      },
      {
        name: 'search',
        type: '"exhaustive" | "indexed"',
        required: true,
        description: 'Cap of 1,048,576 pairs in exhaustive mode or subtree walks in indexed mode.'
      },
      {
        name: 'sourceIds',
        type: "GraphDataView<'uint32'>",
        description: 'Optional scene IDs for nearestSourceIds. Omit to publish scene rows.'
      },
      {
        name: 'sigmaLevel',
        type: 'number',
        default: '3',
        description: 'Positive multiplier for each Gaussian’s one-sigma semi-axis lengths.'
      },
      {
        name: 'maximumCollisionCount',
        type: 'number',
        default: '262144',
        description: 'Cap each pose’s published count. Accepts integers from 0 to 262144.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Two float32 words for changing sigma and the count cap on replay.'
      },
      {
        name: 'output',
        type: 'GPUSplatCollisionQueryOutput',
        required: true,
        description: 'Caller-owned pose results and one-word diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'collides',
        type: "GraphDataView<'uint32'>",
        description: 'One if any resolved pair meets the contact tolerance.'
      },
      {
        name: 'collisionCount',
        type: "GraphDataView<'uint32'>",
        description: 'Capped number of resolved contacts per pose.'
      },
      {
        name: 'nearestMargin',
        type: "GraphDataView<'float32'>",
        description: 'Minimum dimensionless margin. Negative means overlap.'
      },
      {
        name: 'nearestSourceIds',
        type: "GraphDataView<'uint32'>",
        description: 'Nearest splat ID, ties to lowest scene row. Missing is 0xffffffff.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One when the pose and parameters are usable and all pairs resolved.'
      },
      {
        name: 'status',
        type: 'GPUSplatCollisionQueryStatus',
        description: 'Invalid row count, unresolved pair count and count-cap overflow flag.'
      }
    ],
    example: `import {
  GPUSplatCollisionQuery, getGPUSplatCollisionQueryParameterValues
} from '@luma-contributors/analysis/splat-analysis';

// parameterBuffer backs the two-word parameters view.
parameterBuffer.write(getGPUSplatCollisionQueryParameterValues({
  sigmaLevel: 3, maximumCollisionCount: 8
}));
graph.add(new GPUSplatCollisionQuery({
  search: 'exhaustive', scene, queries, parameters,
  output: {collides, collisionCount, nearestMargin, validity, status}
}));`,
    preview: {
      kind: 'raster',
      caption: 'Probe sphere poses in a synthetic scene. Color shows the capped contact count.'
    },
    related: ['splat-overlap', 'splat-raycast'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-overlap',
    symbol: 'GPUSplatOverlap',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Overlap',
    summary: 'Measures how closely each Gaussian matches the support of its listed neighbors.',
    explanation:
      'Use opacity weighting to find visually redundant splats. ' +
      "For GPUSplatClustering, pass `overlaps` with `weightedBy: 'none'` " +
      'and reuse the same scene and neighbor lists. ' +
      'Truncated or incomplete lists and unresolved coefficients set `candidateOverflow`.',
    dataTypes: {input: ['splats'], output: ['table']},
    useCases: ['measure', 'relate'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed centres, scales, rotations, opacities and optional mask.'
      },
      {
        name: 'neighbors',
        type: 'GPUSplatNeighborsPort',
        required: true,
        description: 'Fixed-stride neighbor lists and counts in scene row order.'
      },
      {
        name: 'minimumOverlap',
        type: 'number',
        default: '0.5',
        description: 'Inclusive minimum coefficient for the overlap count, from zero to one.'
      },
      {
        name: 'weightedBy',
        type: "'none' | 'opacity'",
        default: "'none'",
        description: 'Opacity weighting multiplies each coefficient by both splat opacities.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'One per-frame threshold from getGPUSplatOverlapParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUSplatOverlapOutput',
        required: true,
        description: 'Caller-owned views for the coefficients, summaries and diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'overlaps',
        type: "GraphDataView<'float32'>",
        description: 'Coefficient per neighbor slot. Zero if excluded, NaN if unresolved.'
      },
      {
        name: 'maximumOverlaps',
        type: "GraphDataView<'float32'>",
        description: 'Largest eligible coefficient. Zero if none, NaN if any pair is unresolved.'
      },
      {
        name: 'maximumOverlapRows',
        type: "GraphDataView<'uint32'>",
        description: 'Smallest row attaining the maximum, or 0xffffffff if unavailable.'
      },
      {
        name: 'overlapSums',
        type: "GraphDataView<'float32'>",
        description: 'Sum of the resolved eligible coefficients per row.'
      },
      {
        name: 'overlapCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Number of resolved eligible pairs reaching minimumOverlap per row.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Flags for invalid, masked, truncated or incomplete rows.'
      },
      {
        name: 'status',
        type: 'GPUSplatOverlapStatus',
        description: 'candidateOverflow flags loss. invalidCount counts invalid unmasked rows.'
      }
    ],
    example: `import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {GPUSplatOverlap, type GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';
function addOverlap(graph: GPUCommandGraph, scene: GPUSplatScene) {
  const rows = scene.positions.length, capacity = 16; // Supply a grid for large scenes.
  const float = (name: string, length = rows) =>
    createTransientView(graph, 'overlap-' + name, 'float32', length);
  const uint = (name: string, length = rows) =>
    createTransientView(graph, 'overlap-' + name, 'uint32', length);
  const neighbors = {
    capacity, indices: uint('indices', rows * capacity), counts: uint('counts'),
    squaredDistances: float('distances', rows * capacity), status: uint('search-status')
  };
  graph.add(new GPUPointCloudNeighborhoods({id: 'overlap-neighbors',
    positions: scene.positions, radius: 1.5, capacity, output: neighbors
  }));
  const output = {
    overlaps: float('pairs', rows * capacity), maximumOverlaps: float('maximum'),
    maximumOverlapRows: uint('partner'), overlapSums: float('sum'),
    overlapCounts: uint('qualified'), rowStatus: uint('row-status'),
    status: {candidateOverflow: uint('loss', 1), invalidCount: uint('invalid', 1)}
  };
  graph.add(new GPUSplatOverlap({scene, neighbors, output}));
  return output; // Transient views for a downstream contributor.
}`,
    preview: {
      kind: 'point-cloud',
      seed: 9326,
      caption: 'Strongest Gaussian overlap at each centre in a synthetic survey.'
    },
    related: ['splat-density', 'splat-clustering', 'splat-outlier-detection'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-density',
    symbol: 'GPUSplatDensity',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Field Density',
    summary: 'Measures how strongly the surrounding Gaussian field supports each splat centre.',
    explanation:
      'Use the field to spot weakly supported splats or count per volume to measure crowding. ' +
      'Each neighbor contributes its opacity weighted by its shape at the query centre. ' +
      'Truncated or incomplete lists make the field a lower bound, and the producer radius ' +
      'takes precedence over density settings on replay.',
    dataTypes: {input: ['splats'], output: ['table']},
    useCases: ['measure', 'find-patterns'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed centres, scales, rotations, opacities and optional mask.'
      },
      {
        name: 'neighbors',
        type: 'GPUSplatNeighborsPort',
        required: true,
        description: 'Nearest-first lists in scene order. Kth outputs need squared distances.'
      },
      {
        name: 'radius',
        type: 'number',
        description:
          'Required for external lists without parameters. Match their scene-unit radius.'
      },
      {
        name: 'neighborCount',
        type: 'number',
        default: '1',
        description: 'One-based rank among usable retained neighbors, up to capacity.'
      },
      {
        name: 'minimumAlpha',
        type: 'number',
        default: '1 / 255',
        description: 'Minimum individual field term that counts toward support.'
      },
      {
        name: 'includeSelf',
        type: 'boolean',
        default: 'false',
        description: 'Adds the query splat opacity to the field at its own centre.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Four per-frame words from getGPUSplatDensityParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUSplatDensityOutput',
        required: true,
        description: 'Caller-owned density, support and diagnostic views.'
      }
    ],
    outputs: [
      {
        name: 'fieldDensities',
        type: "GraphDataView<'float32'>",
        description: 'Sum of opacity-weighted Gaussian terms at each centre.'
      },
      {
        name: 'neighborDensities',
        type: "GraphDataView<'float32'>",
        description: 'Reported geometric neighbor count per cubic scene unit.'
      },
      {
        name: 'eligibleNeighborDensities',
        type: "GraphDataView<'float32'>",
        description: 'Optional usable retained neighbor count per cubic scene unit.'
      },
      {
        name: 'supportCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Number of usable retained neighbors whose term reaches minimumAlpha.'
      },
      {
        name: 'kthDistances',
        type: "GraphDataView<'float32'>",
        description: 'Optional kth neighbor distance in scene units, or zero if unavailable.'
      },
      {
        name: 'kthDensities',
        type: "GraphDataView<'float32'>",
        description: 'Optional k per sphere volume at kth distance, or zero if unavailable.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Flags for exclusion, list loss, settings and kth-distance issues.'
      },
      {
        name: 'status',
        type: 'GPUSplatDensityStatus',
        description: 'candidateOverflow flags loss. invalidCount counts invalid unmasked rows.'
      }
    ],
    example: `import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {GPUSplatDensity, type GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';
// Small scenes can use this unindexed search. Supply a grid for large scenes.
function addDensity(graph: GPUCommandGraph, scene: GPUSplatScene) {
  const rows = scene.positions.length, capacity = 16, radius = 1.5;
  const float = (name: string, length = rows) =>
    createTransientView(graph, 'density-' + name, 'float32', length);
  const uint = (name: string, length = rows) =>
    createTransientView(graph, 'density-' + name, 'uint32', length);
  const neighborhood = new GPUPointCloudNeighborhoods({id: 'density-neighbors',
    positions: scene.positions, radius, capacity, output: {
      indices: uint('indices', rows * capacity), counts: uint('counts'),
      squaredDistances: float('distances', rows * capacity), status: uint('search-status')
    }
  });
  graph.add(neighborhood);
  const output = {
    fieldDensities: float('field'), neighborDensities: float('geometric'),
    supportCounts: uint('support'), rowStatus: uint('row-status'),
    status: {candidateOverflow: uint('loss', 1), invalidCount: uint('invalid', 1)}
  };
  graph.add(new GPUSplatDensity({scene, neighbors: neighborhood.outputNeighbors, output}));
  return output; // Transient views for a downstream contributor.
}`,
    preview: {
      kind: 'point-cloud',
      seed: 9327,
      caption: 'Gaussian field density at splat centres in an oblique synthetic survey.'
    },
    related: ['splat-overlap', 'splat-outlier-detection', 'splat-to-voxel-grid'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-outlier-detection',
    symbol: 'GPUSplatOutlierDetection',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Outlier Detection',
    summary: 'Flags isolated, oversized, faint or otherwise weakly supported Gaussian splats.',
    explanation:
      'Use the keep mask to remove reconstruction debris before estimating depth or geometry. ' +
      'Enable the tests that fit the survey and inspect the reason bits for each row. ' +
      'Incomplete neighbor evidence can suppress decisions and sets `status.candidateOverflow`.',
    dataTypes: {input: ['splats'], output: ['splats', 'table']},
    useCases: ['find-patterns', 'classify'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian centres, scales, rotations, opacities and optional mask.'
      },
      {
        name: 'neighbors',
        type: 'GPUSplatNeighborsPort',
        required: true,
        description: 'Scene-aligned radius lists. Oversized and sparse need squared distances.'
      },
      {
        name: 'criteria',
        type: 'GPUSplatOutlierDetectionCriteria',
        required: true,
        description: 'Selects which tests run. Omitted switches are off.'
      },
      {
        name: 'minimumNeighbors',
        type: 'number',
        default: '1',
        description: 'An eligible neighbor count below this triggers the isolated reason.'
      },
      {
        name: 'maximumScale',
        type: 'number',
        default: 'largest finite float32',
        description: 'Absolute upper limit on any one-sigma scale, in scene units.'
      },
      {
        name: 'minimumOpacity',
        type: 'number',
        default: '0.05',
        description: 'A linear opacity below this triggers the faint reason.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Eight per-frame words from getGPUSplatOutlierDetectionParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUSplatOutlierDetectionOutput',
        required: true,
        description: 'Separate caller-owned row buffers and scalar status views.'
      }
    ],
    outputs: [
      {
        name: 'reasons',
        type: "GraphDataView<'uint32'>",
        description: 'Per-splat bit mask. Each bit records a test that flagged the row.'
      },
      {
        name: 'mask',
        type: "GraphDataView<'uint32'>",
        description: 'One for an eligible row without a decisive outlier reason.'
      },
      {
        name: 'scores',
        type: "GraphDataView<'float32'>",
        description: 'Signed sparse z score, zero if unavailable or if the spread is zero.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Bits for truncated lists, incomplete searches and unusable evidence.'
      },
      {
        name: 'status',
        type: "GPUSplatOutlierDetectionOutput['status']",
        description: 'Separate flaggedCount, invalidCount and candidateOverflow scalars.'
      }
    ],
    example: `import {
  GPUSplatOutlierDetection, type GPUSplatNeighborsPort, type GPUSplatScene,
  type GPUSplatOutlierDetectionOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// For this survey, build the neighbors on scene.positions with a 26 m radius.
export function addOutlierMask(
  graph: GPUCommandGraph,
  scene: GPUSplatScene,
  neighbors: GPUSplatNeighborsPort & Required<Pick<GPUSplatNeighborsPort, 'squaredDistances'>>,
  output: GPUSplatOutlierDetectionOutput
): GPUSplatScene {
  graph.add(new GPUSplatOutlierDetection({
    scene, neighbors, output,
    criteria: {isolated: true, oversized: true, faint: true},
    minimumNeighbors: 1, maximumScale: 14, minimumOpacity: 0.05
  }));
  // Check output.status.candidateOverflow after submitting the graph.
  return {...scene, mask: output.mask};
}`,
    preview: {
      kind: 'point-cloud',
      seed: 9627,
      caption: 'Isolated, oversized and faint splats in a synthetic mountain survey.'
    },
    related: ['splat-selection', 'splat-density', 'splat-clustering'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-clustering',
    symbol: 'GPUSplatClustering',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Clustering',
    summary: 'Groups splats using distance and optional agreement rules on neighbor links.',
    explanation:
      'Use it to find connected objects and surfaces or assign merge groups for simplification. ' +
      'Each link must pass distance and all enabled overlap, color, class or normal tests. ' +
      'Lost neighbors can split groups, and a round limit can leave labels unconverged.',
    dataTypes: {input: ['splats'], output: ['splats', 'table']},
    useCases: ['find-patterns', 'classify'],
    domains: ['three-d'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed scene columns and optional mask in a local Cartesian frame.'
      },
      {
        name: 'neighbors',
        type: 'GPUSplatNeighborsPort',
        required: true,
        description: 'Fixed-stride radius lists in scene row order, with producer status.'
      },
      {
        name: 'distanceMode',
        type: "'absolute' | 'scale-aware'",
        default: "'absolute'",
        description: 'Uses a fixed cutoff or scales it by the sum of each splat’s largest axis.'
      },
      {
        name: 'linkDistance',
        type: 'number',
        default: '1',
        description: 'Inclusive centre distance in scene units for absolute mode.'
      },
      {
        name: 'minimumClusterSize',
        type: 'number',
        default: '1',
        description: 'Groups with fewer rows are published as noise.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '32',
        description: 'Compile-time round budget in [0, 64], including convergence checks.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Six per-frame words from getGPUSplatClusteringParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUSplatClusteringOutput',
        required: true,
        description: 'Separate caller-owned row buffers and six scalar status views.'
      }
    ],
    outputs: [
      {
        name: 'labels',
        type: "GraphDataView<'uint32'>",
        description: 'Smallest scene row per component at convergence. Noise is 0xffffffff.'
      },
      {
        name: 'clusterSizes',
        type: "GraphDataView<'uint32'>",
        description: 'Count of rows sharing each published label. Zero for noise.'
      },
      {
        name: 'denseLabels',
        type: "GraphDataView<'uint32'>",
        description:
          'Optional dense rank per scene row. Canonical label order. Noise is 0xffffffff.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Bits for invalid or masked rows and truncated or incomplete lists.'
      },
      {
        name: 'status',
        type: 'GPUSplatClusteringStatus',
        description: 'Group count, iteration progress, invalid row count and candidate loss.'
      }
    ],
    example: `import {
  GPUSplatClustering, type GPUSplatClusteringOutput,
  type GPUSplatNeighborsPort, type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

// Build the neighbors on scene.positions with a radius of at least 16 m.
export function addSplatClusters(
  graph: GPUCommandGraph,
  scene: GPUSplatScene,
  neighbors: GPUSplatNeighborsPort,
  output: GPUSplatClusteringOutput
): void {
  graph.add(new GPUSplatClustering({
    scene, neighbors, output, linkDistance: 16, minimumClusterSize: 5
  }));
  // Inspect output.status before using output.labels as merge keys.
}`,
    preview: {
      kind: 'point-clusters',
      seed: 9628,
      caption: 'Connected splat groups on a north-up map of a synthetic mountain survey.'
    },
    related: ['splat-outlier-detection', 'splat-overlap', 'splat-simplify'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-ray-grid',
    symbol: 'GPUSplatRayGrid',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Ray Grid',
    summary: 'Indexes Gaussian support boxes by 3D grid cell for reuse across ray queries.',
    explanation:
      'Build one grid for raycast, LiDAR, sky view or solar exposure over the same scene. ' +
      'Each cell lists the scene rows whose support boxes touch it. ' +
      'Check `overflow` for clipped pairs and `candidateOverflow` for possible box loss.',
    dataTypes: {input: ['splats'], output: ['cells', 'table']},
    useCases: ['index'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed centres, axes, rotations and opacities, with an optional mask.'
      },
      {
        name: 'dimensions',
        type: 'readonly [number, number, number]',
        required: true,
        description: 'Grid cell counts along x, y and z. Fixed at construction.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Eight words: origin xyz, cellSize, supportSigma (3.33), then three reserved.'
      },
      {
        name: 'maximumRowCells',
        type: 'number',
        default: '4096',
        description: 'Maximum cells per clipped box. A row over the cap is skipped.'
      },
      {
        name: 'output',
        type: 'GPUSplatRayGridOutput',
        required: true,
        description: 'Separate views for each list and status scalar.'
      }
    ],
    outputs: [
      {
        name: 'cellOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'One offset per x-fastest grid cell plus a terminator equal to count.'
      },
      {
        name: 'sceneRows',
        type: "GraphDataView<'uint32'>",
        description: 'One scene row per slot, ascending per cell. The count prefix is live.'
      },
      {
        name: 'status',
        type: "GPUSplatRayGridOutput['status']",
        description: 'count, requiredCount, overflow, candidateOverflow and optional diagnostics.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatRayGrid, getGPUSplatRayGridParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// graph owns scene. These padded bounds cover the 16:9 synthetic survey in metres.
const dimensions = [45, 26, 17] as const;
const values = getGPUSplatRayGridParameterValues({origin: [-895, -520, -40], cellSize: 40});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'ray-grid-settings', format: 'float32', length: values.length, values
});
const scalar = (id: string) => createTransientView(graph, id, 'uint32', 1);
const grid = new GPUSplatRayGrid({
  scene, dimensions, parameters: settings.importToGraph(graph),
  output: {
    cellOffsets: createTransientView(graph, 'offsets', 'uint32', 45 * 26 * 17 + 1),
    sceneRows: createTransientView(graph, 'pairs', 'uint32', 227_076),
    status: {
      count: scalar('count'), requiredCount: scalar('required'),
      overflow: scalar('overflow'), candidateOverflow: scalar('candidate-loss')
    }
  }
});
graph.add(grid); // Check overflow and candidateOverflow before trusting downstream hits.`,
    preview: {
      kind: 'raster',
      seed: 9621,
      caption: 'Candidate pairs summed over height in a synthetic mountain survey.'
    },
    related: ['splat-raycast', 'splat-simulate-lidar', 'splat-sky-view-factor'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-raycast',
    symbol: 'GPUSplatRaycast',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Raycast',
    summary: 'Measures hits, transmittance or integrated density along segments through splats.',
    explanation:
      'Use it for arbitrary segments through a scene with a shared ray grid. ' +
      'First-surface hits mark where ordered Gaussian responses reach a chosen opacity. ' +
      'Check `candidateOverflow` for incomplete results from the grid or ray walk.',
    dataTypes: {input: ['splats', 'lines'], output: ['point-cloud', 'table']},
    useCases: ['measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian scene columns matching the ray grid.'
      },
      {
        name: 'rayGrid',
        type: 'GPUSplatRayGridPort',
        required: true,
        description: 'Support-box lists and status from the same scene.'
      },
      {
        name: 'origins',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'One origin per ray in scene units.'
      },
      {
        name: 'directions',
        type: "GraphDataView<'float32x3'>",
        description: 'Required in origin-direction form. The kernel normalizes each vector.'
      },
      {
        name: 'hitMode',
        type: 'GPUSplatDepthStatistic',
        default: "'expected'",
        description: 'Expected, median, first-surface or maximum-weight hit. Compile-time.'
      },
      {
        name: 'firstSurfaceOpacity',
        type: 'number',
        default: '0.5',
        description: 'Accumulated opacity that selects a first-surface hit.'
      },
      {
        name: 'tMax',
        type: 'number',
        default: 'Largest finite float32',
        description: 'Inclusive far distance in scene units for direction rays without segments.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Five live words for opacity thresholds and distance bounds.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'hitDistances',
        type: "GraphDataView<'float32'>",
        description: 'Distance in scene units (weighted mean in expected mode), or NaN.'
      },
      {
        name: 'hitPositions',
        type: "GraphDataView<'float32x3'>",
        description: 'Selected point in scene coordinates, or NaN for no hit.'
      },
      {
        name: 'hitRows',
        type: "GraphDataView<'uint32'>",
        description: 'Expected mode uses the maximum-weight row. No hit uses 0xffffffff.'
      },
      {
        name: 'hitNormals',
        type: "GraphDataView<'float32x3'>",
        description: 'Shortest axis of the hitRows splat facing the origin, or NaN for no hit.'
      },
      {
        name: 'transmittances',
        type: "GraphDataView<'float32'>",
        description: 'Product of remaining transparency over eligible segment responses.'
      },
      {
        name: 'densityIntegrals',
        type: "GraphDataView<'float32'>",
        description: 'Gaussian line integrals in scene length units, without alpha clipping.'
      },
      {
        name: 'rowStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Per-ray flags for invalid ray, grid miss, no hit, truncation or zero length.'
      },
      {
        name: 'status',
        type: "GPUSplatRaycastOutput['status']",
        description: 'candidateOverflow is one after grid loss or truncation in any ray.'
      }
    ],
    example: `import {GPUSplatRaycast} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';

// grid is a GPUSplatRayGrid already on graph, built from scene.
// origins and directions are float32x3 graph views of equal length.
const hitPositions = createTransientView(graph, 'hits', 'float32x3', origins.length);
const hitDistances = createTransientView(graph, 'ranges', 'float32', origins.length);
const rowStatus = createTransientView(graph, 'ray-status', 'uint32', origins.length);
const candidateOverflow = createTransientView(graph, 'ray-loss', 'uint32', 1);
graph.add(new GPUSplatRaycast({
  scene, rayGrid: grid.port, origins, directions,
  hitMode: 'first-surface', firstSurfaceOpacity: 0.5, tMax: 580,
  output: {hitPositions, hitDistances, rowStatus, status: {candidateOverflow}}
}));`,
    preview: {
      kind: 'lines',
      seed: 9622,
      caption: 'A fan of first-surface rays over a synthetic mountain survey.'
    },
    related: ['splat-ray-grid', 'splat-depth', 'splat-simulate-lidar', 'splat-sky-view-factor'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-depth-camera',
    symbol: 'GPUSplatDepthCamera',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Depth Camera',
    summary:
      'Measures radial range, incidence and optional axial depth from Gaussian splat ray hits.',
    explanation:
      'Use the directions and selected hit distances and normals from the same origin-direction raycast. The adapter measures one return per ray with optional seeded Gaussian error, half-up quantization and incidence dropout.',
    interpretation: {
      summary:
        'Axial depth projects the measured radial range onto the camera forward axis. Incidence uses the shortest axis of the selected Gaussian.',
      cautions: [
        {text: 'A batch with candidate loss can still contain valid resolved rays.'},
        {
          text: 'Accepts up to 2,097,152 rays in single packed views with finite nonzero directions and normals in local Cartesian scene units. The closed clipping interval lies within approximately 0.0001 to 10,000,000 scene units.'
        },
        {
          text: 'The measurement pass uses eight storage bindings. The status and optional axial projection passes each use four. Real scanner calibration remains open.'
        }
      ]
    },
    dataTypes: {input: ['splats', 'table'], output: ['table']},
    useCases: ['measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'directions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Ray directions in the same row order used for raycast and seeded pixel draws.'
      },
      {
        name: 'cameraForward',
        type: "GraphDataView<'float32x3'>",
        description: 'One scene-space camera +Z vector for the optional axial depth output.'
      },
      {
        name: 'raycast',
        type: 'GPUSplatDepthCameraRaycast',
        required: true,
        description: 'Matched distances, normals, row status and candidate loss from one batch.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Seven uint32 words for clipping, seeded noise, quantization and dropout.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description:
          'Local planar Cartesian coordinates with the same native linear unit on all axes.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'range',
        type: "GraphDataView<'float32'>",
        description: 'Measured radial range in scene units, or NaN for an invalid return.'
      },
      {
        name: 'axialDepth',
        type: "GraphDataView<'float32'>",
        description: 'Optional camera-axis Z in scene units, or NaN without a valid forward return.'
      },
      {
        name: 'incidenceAngle',
        type: "GraphDataView<'float32'>",
        description: 'Acute angle to the selected Gaussian normal in radians, or NaN when invalid.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description:
          'One for a measured return. Zero for missing, rejected, clipped or dropped rows.'
      },
      {
        name: 'status',
        type: 'GPUSplatDepthCameraStatus',
        description: 'Two uint32 scalars for raycast candidate loss and batch completeness.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatDepthCamera, getGPUSplatDepthCameraParameterValues
} from '@luma-contributors/analysis/splat-analysis';

// directions and raycast describe the same first-surface batch on graph.
// output holds caller-owned range, incidenceAngle, validity and status views.
const values = getGPUSplatDepthCameraParameterValues({
  maximumRange: 9, rangeSigmaIntercept: 0.35, seed: 9623
});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'camera-settings', format: 'uint32', length: values.length, values
});
graph.add(new GPUSplatDepthCamera({
  directions, raycast, parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'raster',
      seed: 9623,
      caption: 'Clean and measured radial range for two overlapping synthetic splat planes.'
    },
    related: ['splat-raycast', 'virtual-depth-camera', 'splat-simulate-lidar', 'lidar-noise'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-simulate-lidar',
    symbol: 'GPUSplatSimulateLiDAR',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat LiDAR Simulation',
    summary: 'Samples a Gaussian splat scene with a LiDAR beam pattern to produce a point cloud.',
    explanation:
      'Use it to compare scanner poses and beam patterns over the same scene. ' +
      'Each beam records its first opacity-threshold crossing and can also record the last ' +
      'response that meets a minimum blending weight. ' +
      'Check `candidateOverflow` for loss in the support grid or the beam walk.',
    dataTypes: {input: ['splats'], output: ['point-cloud', 'table']},
    useCases: ['measure'],
    domains: ['three-d', 'remote-sensing'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Decoded Gaussian splats in local Cartesian coordinates.'
      },
      {
        name: 'rayGrid',
        type: 'GPUSplatRayGridPort',
        required: true,
        description: 'Support grid port built from the same scene.'
      },
      {
        name: 'pattern',
        type: "'spinning' | 'raster' | 'directions'",
        required: true,
        description: 'Spinning needs channelCount and azimuthStepCount. Raster needs width, height.'
      },
      {
        name: 'channelCount',
        type: 'number',
        description: 'Number of elevation channels, required for spinning scans.'
      },
      {
        name: 'azimuthStepCount',
        type: 'number',
        description: 'Number of azimuth steps, required for spinning scans.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: '33 live words with pose, angles, range gate and response thresholds.'
      },
      {
        name: 'directions',
        type: "GraphDataView<'float32x3'>",
        description: 'Required for the directions pattern. One vector per beam in sensor space.'
      },
      {
        name: 'output',
        type: 'GPUSplatSimulateLiDAROutput',
        required: true,
        description: 'One row per beam in each output. Status fields each use one row.'
      }
    ],
    outputs: [
      {
        name: 'ranges',
        type: "GraphDataView<'float32'>",
        description: 'Distance to the first return along each beam in scene units, or NaN.'
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'First-return scene positions. A missing return is three NaNs.'
      },
      {
        name: 'intensities',
        type: "GraphDataView<'float32'>",
        description: 'Uncalibrated opacity and incidence proxy, with optional range falloff.'
      },
      {
        name: 'returnCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Number of separated eligible response layers, capped at 255.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a valid first return inside the range gate, zero otherwise.'
      },
      {
        name: 'lastRanges',
        type: "GraphDataView<'float32'>",
        description: 'Optional distance to the last eligible response in scene units, or NaN.'
      },
      {
        name: 'lastPositions',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional scene positions of last returns. Missing returns are three NaNs.'
      },
      {
        name: 'status',
        type: 'GPUSplatSimulateLiDARStatus',
        description: 'firstReturnCount tallies valid first returns. candidateOverflow flags loss.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatSimulateLiDAR, getGPUSplatSimulateLiDARParameterValues, getGPUSplatLiDARRayCount,
  type GPUSplatRayGrid, type GPUSplatScene, type GPUSplatSimulateLiDAROutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const rayGrid: GPUSplatRayGrid; // already on graph and indexing scene
const scan = {pattern: 'spinning', channelCount: 8, azimuthStepCount: 128} as const;
const beamCount = getGPUSplatLiDARRayCount(scan);
declare const output: GPUSplatSimulateLiDAROutput; // separate views, beamCount rows per column
const values = getGPUSplatSimulateLiDARParameterValues({
  pattern: scan.pattern,
  sensorToSceneMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 15, 1],
  minimumElevationDegrees: -24, maximumElevationDegrees: 36,
  azimuthStartDegrees: 0, azimuthEndDegrees: 360, maximumRange: 1000
});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'scan-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatSimulateLiDAR({
  ...scan, scene, rayGrid: rayGrid.port, parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'point-cloud',
      seed: 9631,
      caption: 'First returns by range from a rotating scanner on a synthetic mountain.'
    },
    related: ['splat-ray-grid', 'splat-raycast', 'splat-depth-to-point-cloud'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-sky-view-factor',
    symbol: 'GPUSplatSkyViewFactor',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Sky View Factor',
    summary:
      'Estimates a cosine-weighted sky view factor or a uniform visible-sky fraction per target.',
    explanation:
      'Use uniform weighting to measure open sky beneath trees or between walls. ' +
      'Cosine weighting accounts for the receiving surface’s orientation. ' +
      'Grid loss or a truncated ray invalidates affected samples.',
    dataTypes: {input: ['splats', 'points'], output: ['table']},
    useCases: ['measure'],
    domains: ['three-d', 'ecology', 'urban'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian columns in local Cartesian coordinates with +z up.'
      },
      {
        name: 'rayGrid',
        type: 'GPUSplatRayGridPort',
        required: true,
        description: 'Ray-grid port built from the same scene and row order.'
      },
      {
        name: 'targets',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'One local Cartesian position per sample within the grid.'
      },
      {
        name: 'directionCount',
        type: 'number',
        required: true,
        description: 'Number of upper-hemisphere directions per target, from 1 to 8192.'
      },
      {
        name: 'weighting',
        type: "'cosine' | 'uniform'",
        default: "'cosine'",
        description: 'Surface-projected view factor or visible fraction of solid angle.'
      },
      {
        name: 'maximumDistance',
        type: 'number',
        default: '1000',
        description: 'Length of the ray past the start offset, in scene units.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Three live float32 words for start offset, distance and alpha cutoff.'
      },
      {
        name: 'output',
        type: 'GPUSplatSkyViewFactorOutput',
        required: true,
        description: 'Separate writable views for target results and batch status.'
      }
    ],
    outputs: [
      {
        name: 'skyViewFactors',
        type: "GraphDataView<'float32'>",
        description: 'One fraction in [0, 1] per target, or NaN if invalid.'
      },
      {
        name: 'openness',
        type: "GraphDataView<'float32'>",
        description: 'Optional mean transmittance in target order, sectorCount rows per target.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a usable sample with complete ray walks, zero otherwise.'
      },
      {
        name: 'targetStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Bits 1, 2 and 4 mark invalid data, outside the grid and candidate loss.'
      },
      {
        name: 'status',
        type: "GPUSplatSkyViewFactorOutput['status']",
        description: 'Candidate loss, invalid scene row count and optional approximation flag.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatSkyViewFactor, getGPUSplatSkyViewFactorParameterValues,
  type GPUSplatRayGrid, type GPUSplatScene, type GPUSplatSkyViewFactorOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const rayGrid: GPUSplatRayGrid; // Already added to graph for this scene.
declare const targets: GraphDataView<'float32x3'>;
// Use separate views for per-target results and one-word uint32 status fields.
declare const output: GPUSplatSkyViewFactorOutput;

const values = getGPUSplatSkyViewFactorParameterValues({maximumDistance: 120});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'sky-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatSkyViewFactor({
  scene, rayGrid: rayGrid.port, targets, directionCount: 128, weighting: 'uniform',
  parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'raster',
      seed: 9671,
      caption: 'Visible sky above ground on a synthetic mountain survey.'
    },
    related: ['splat-ray-grid', 'splat-solar-exposure', 'splat-viewshed'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  },
  {
    id: 'splat-solar-exposure',
    symbol: 'GPUSplatSolarExposure',
    kind: 'class',
    importPath: '@luma-contributors/analysis/splat-analysis',
    title: 'Splat Solar Exposure',
    summary: 'Estimates how much scheduled direct sunlight reaches each sample in a splat scene.',
    explanation:
      'Use it to follow direct sun over a schedule of directions, weighting each by daylight ' +
      'hours or irradiance times hours. ' +
      'Choose surface incidence to account for the angle of the light. ' +
      'Include relevant obstructions in the ray grid and check validity for candidate loss.',
    dataTypes: {input: ['splats', 'points'], output: ['table']},
    useCases: ['measure'],
    domains: ['three-d', 'ecology', 'urban'],
    params: [
      {
        name: 'scene',
        type: 'GPUSplatScene',
        required: true,
        description: 'Packed Gaussian columns in local Cartesian coordinates with +z up.'
      },
      {
        name: 'rayGrid',
        type: 'GPUSplatRayGridPort',
        required: true,
        description: 'Ray-grid port for the same scene, covering relevant obstructions.'
      },
      {
        name: 'targets',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'One local Cartesian position per sample within the grid.'
      },
      {
        name: 'sunDirections',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'Live rows with a direction toward the sun in xyz and daylight weight in w.'
      },
      {
        name: 'directionCount',
        type: 'number',
        required: true,
        description: 'Fixed schedule length from 0 to 8192, matching sunDirections.'
      },
      {
        name: 'startOffset',
        type: 'number',
        default: '0',
        description: 'Distance along the ray from a target to its start, in scene units.'
      },
      {
        name: 'maximumDistance',
        type: 'number',
        default: '1000',
        description: 'Length of the ray past the start offset, in scene units.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Four live words for ray start, distance, alpha cutoff and sunlit threshold.'
      }
    ],
    moreRequired: ['output'],
    outputs: [
      {
        name: 'exposures',
        type: "GraphDataView<'float32'>",
        description: 'Sum of daylight weight times transmittance and incidence per target.'
      },
      {
        name: 'unobstructedExposures',
        type: "GraphDataView<'float32'>",
        description: 'Optional exposure with all rays fully transmitting.'
      },
      {
        name: 'sunlitWeights',
        type: "GraphDataView<'float32'>",
        description: 'Optional sum of weights with transmittance at or above sunlitThreshold.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a complete result within the supplied grid, zero otherwise.'
      },
      {
        name: 'targetStatus',
        type: "GraphDataView<'uint32'>",
        description: 'Bits 1, 2 and 4 mark invalid data, outside the grid and candidate loss.'
      },
      {
        name: 'status',
        type: 'GPUSplatSolarExposureStatus',
        description: 'One-word candidate loss flag and one-word invalid scene row count.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatSolarExposure, getGPUSplatSolarExposureParameterValues,
  type GPUSplatRayGrid, type GPUSplatScene, type GPUSplatSolarExposureOutput
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';

declare const graph: GPUCommandGraph;
declare const scene: GPUSplatScene;
declare const rayGrid: GPUSplatRayGrid; // Already added to graph for this scene.
declare const targets: GraphDataView<'float32x3'>;
declare const sunDirections: GraphDataView<'float32x4'>; // Local xyz, hours in w.
declare const output: GPUSplatSolarExposureOutput; // Separate writable views.

const values = getGPUSplatSolarExposureParameterValues({startOffset: 0.1});
const settings = new GPUParameterBuffer(graph.device, {
  id: 'solar-settings', format: 'float32', length: values.length, values
});
graph.add(new GPUSplatSolarExposure({
  scene, rayGrid: rayGrid.port, targets, sunDirections,
  directionCount: sunDirections.length, incidence: 'none',
  parameters: settings.importToGraph(graph), output
}));`,
    preview: {
      kind: 'terrain',
      seed: 9672,
      caption: 'Direct-sun exposure across a synthetic mountain survey.'
    },
    related: ['splat-ray-grid', 'splat-sky-view-factor', 'splat-raycast'],
    reference: 'api/splat-analysis',
    maturity: 'experimental'
  }
];
