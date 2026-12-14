// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUGraphVectorFormat,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUSplatCrossSection,
  type GPUSplatCrossSectionSettings
} from '../operations/gpu-splat-cross-section';
import {validateSplatCompositeThreshold} from '../operations/splat-composite-nodes';
import {
  captureSplatFrameStatusNames,
  validateSplatFrameTileLayout,
  type GPUSplatFramePort
} from '../operations/splat-frame-port';
import {GPU_SPLAT_MAXIMUM_TILE_SPLATS} from '../operations/splat-limits';
import type {GPUSplatScene} from '../operations/splat-scene';

const IDENTIFIER = 'gpu-splat-cross-section';
const FRAME_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'precisionCullCount',
  'invalidCount'
] as const;
const OUTPUT_STATUS_FIELDS = ['candidateOverflow'] as const;

/** Graph value names for the packed scene, slice frame and rasters of GPUSplatCrossSection. */
export type SplatCrossSectionOperationProps = GPUSplatCrossSectionSettings & {
  id?: string;
  frame: Pick<GPUSplatFramePort, 'cameraKind' | 'width' | 'height' | 'tileSize' | 'rowCount'> & {
    cameraParameters: string;
    records: string;
    tileOffsets: string;
    sceneRows: string;
    status: {
      count: string;
      requiredCount: string;
      overflow: string;
      precisionCullCount: string;
      invalidCount?: string;
      /** Additional producer diagnostics, defaulting to uint32 when supplied as a name. */
      [field: string]: string | {value: string; format: GPUGraphVectorFormat} | undefined;
    };
  };
  scene?: {
    positions: string;
    scales: string;
    rotations: string;
    opacities: string;
    /** Packed float32x4 or uint32 words containing RGBA8 bytes (red in the low byte). */
    colors?: string;
    semanticIds?: string;
    mask?: string;
  };
  /** Two packed float32 words. When supplied, their contents override both initial thresholds. */
  parameters?: string;
  maximumTileSplats?: number;
  output: {
    fieldDensity: string;
    occupancy: string;
    validity: string;
    colors?: string;
    dominantFieldRows?: string;
    dominantFieldSemanticIds?: string;
    contributingCount?: string;
    status: {candidateOverflow: string};
  };
};

/**
 * Samples a local Cartesian plane in a mixed GPUGraph with the GPUSplatCrossSection kernels.
 * Names, frame dimensions, tile-walk cap and output selection are compile-time. Input contents
 * are per-frame. The frame's tileOffsets must end at status.count within sceneRows capacity.
 * Pixel outputs are row-major, and candidateOverflow accompanies partial rasters.
 */
export class GPUSplatCrossSectionOperation extends GPUContributorOperation {
  constructor(sourceProps: SplatCrossSectionOperationProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'scene',
      'parameters',
      'maximumTileSplats',
      'minimumAlpha',
      'minimumOpacity',
      'output'
    ]);
    const id = props.id ?? IDENTIFIER;
    validateRequirement(
      id,
      props.frame != null && typeof props.frame === 'object',
      'frame must be given as an object'
    );
    validateRequirement(
      id,
      props.output != null && typeof props.output === 'object',
      'output must be given as an object'
    );
    validateRequirement(
      id,
      props.scene == null || typeof props.scene === 'object',
      'scene must be an object when supplied'
    );
    const frame = captureConstructionFields(props.frame, [
      'cameraKind',
      'width',
      'height',
      'tileSize',
      'rowCount',
      'cameraParameters',
      'records',
      'tileOffsets',
      'sceneRows',
      'status'
    ]);
    const output = captureConstructionFields(props.output, [
      'fieldDensity',
      'occupancy',
      'validity',
      'colors',
      'dominantFieldRows',
      'dominantFieldSemanticIds',
      'contributingCount',
      'status'
    ]);
    const scene =
      props.scene == null
        ? undefined
        : captureConstructionFields(props.scene, [
            'positions',
            'scales',
            'rotations',
            'opacities',
            'colors',
            'semanticIds',
            'mask'
          ]);
    const frameStatus = captureSplatFrameStatusNames(id, frame.status);
    const frameCount = getFrameStatusValueName(id, 'count', frameStatus['count']);
    const frameRequiredCount = getFrameStatusValueName(
      id,
      'requiredCount',
      frameStatus['requiredCount']
    );
    const frameOverflow = getFrameStatusValueName(id, 'overflow', frameStatus['overflow']);
    const framePrecisionCullCount = getFrameStatusValueName(
      id,
      'precisionCullCount',
      frameStatus['precisionCullCount']
    );
    const frameInvalidCount =
      frameStatus['invalidCount'] === undefined
        ? undefined
        : getFrameStatusValueName(id, 'invalidCount', frameStatus['invalidCount']);
    const diagnostics = Object.entries(frameStatus).flatMap(([field, descriptor]) => {
      if (FRAME_STATUS_FIELDS.some(name => name === field) || descriptor === undefined) return [];
      if (typeof descriptor === 'string') {
        return [{field, value: descriptor, format: 'uint32' as const}];
      }
      validateRequirement(
        id,
        descriptor !== null && typeof descriptor === 'object',
        `frame.status.${field} must be a graph value name or a named numeric vector descriptor`
      );
      const {value, format} = captureConstructionFields(
        descriptor as {value: unknown; format: GPUGraphVectorFormat},
        ['value', 'format']
      );
      return [{field, value: getFrameStatusValueName(id, field, value), format}];
    });
    const outputStatus = captureStatusNames(
      id,
      'output.status',
      output.status,
      OUTPUT_STATUS_FIELDS
    );
    const {cameraKind, width, height, tileSize, rowCount} = frame;
    const {parameters, maximumTileSplats, minimumAlpha, minimumOpacity} = props;
    validateRequirement(
      id,
      cameraKind === 'slice',
      'frame.cameraKind must be slice (use getSplatSliceCamera or getSplatVerticalSectionCamera)'
    );
    validateSplatFrameTileLayout(id, width, height, tileSize);
    validateCapacity(id, 'frame.rowCount', rowCount, 0);
    if (maximumTileSplats != null) {
      validateCapacity(
        id,
        'maximumTileSplats',
        maximumTileSplats,
        1,
        GPU_SPLAT_MAXIMUM_TILE_SPLATS,
        'GPU_SPLAT_MAXIMUM_TILE_SPLATS'
      );
    }
    if (parameters === undefined) {
      if (minimumAlpha !== undefined) {
        validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
      }
      if (minimumOpacity !== undefined) {
        validateSplatCompositeThreshold(id, 'minimumOpacity', minimumOpacity);
      }
    }
    validateRequirement(
      id,
      scene !== undefined ||
        (output.colors === undefined && output.dominantFieldSemanticIds === undefined),
      'scene must be given for colors or dominantFieldSemanticIds'
    );
    validateRequirement(
      id,
      output.colors === undefined || scene?.colors !== undefined,
      'scene.colors must be given for output.colors'
    );
    validateRequirement(
      id,
      output.dominantFieldSemanticIds === undefined || scene?.semanticIds !== undefined,
      'scene.semanticIds must be given for output.dominantFieldSemanticIds'
    );

    const pixelCount = width * height;
    super({
      id,
      inputs: {
        cameraParameters: frame.cameraParameters,
        records: frame.records,
        tileOffsets: frame.tileOffsets,
        sceneRows: frame.sceneRows,
        frameCount,
        frameRequiredCount,
        frameOverflow,
        framePrecisionCullCount,
        ...(frameInvalidCount === undefined ? {} : {frameInvalidCount}),
        ...Object.fromEntries(
          diagnostics.map(({field, value}) => [`frame.status.${field}`, value])
        ),
        ...(parameters === undefined ? {} : {parameters}),
        ...(scene && {
          positions: scene.positions,
          scales: scene.scales,
          rotations: scene.rotations,
          opacities: scene.opacities,
          ...(scene.colors === undefined ? {} : {sceneColors: scene.colors}),
          ...(scene.semanticIds === undefined ? {} : {semanticIds: scene.semanticIds}),
          ...(scene.mask === undefined ? {} : {mask: scene.mask})
        })
      },
      outputs: {
        fieldDensity: {value: output.fieldDensity, format: 'float32', length: pixelCount},
        occupancy: {value: output.occupancy, format: 'float32', length: pixelCount},
        validity: {value: output.validity, format: 'uint32', length: pixelCount},
        ...(output.colors === undefined
          ? {}
          : {colors: {value: output.colors, format: 'float32x4' as const, length: pixelCount}}),
        ...(output.dominantFieldRows === undefined
          ? {}
          : {
              dominantFieldRows: {
                value: output.dominantFieldRows,
                format: 'uint32' as const,
                length: pixelCount
              }
            }),
        ...(output.dominantFieldSemanticIds === undefined
          ? {}
          : {
              dominantFieldSemanticIds: {
                value: output.dominantFieldSemanticIds,
                format: 'uint32' as const,
                length: pixelCount
              }
            }),
        ...(output.contributingCount === undefined
          ? {}
          : {
              contributingCount: {
                value: output.contributingCount,
                format: 'uint32' as const,
                length: pixelCount
              }
            }),
        candidateOverflow: {value: outputStatus.candidateOverflow, format: 'uint32', length: 1}
      },
      createContributor: getView => ({
        getCommandNodes: graph =>
          new GPUSplatCrossSection({
            id,
            frame: {
              cameraKind,
              width,
              height,
              tileSize,
              rowCount,
              cameraParameters: getView('cameraParameters', 'float32'),
              records: getView('records', 'float32'),
              tileOffsets: getView('tileOffsets', 'uint32'),
              sceneRows: getView('sceneRows', 'uint32'),
              status: {
                ...Object.fromEntries(
                  diagnostics.map(({field, format}) => [
                    field,
                    getView(`frame.status.${field}`, format)
                  ])
                ),
                count: getView('frameCount', 'uint32'),
                requiredCount: getView('frameRequiredCount', 'uint32'),
                overflow: getView('frameOverflow', 'uint32'),
                precisionCullCount: getView('framePrecisionCullCount', 'uint32'),
                invalidCount:
                  frameInvalidCount === undefined
                    ? undefined
                    : getView('frameInvalidCount', 'uint32')
              }
            },
            scene: scene && {
              positions: getView('positions', 'float32x3'),
              scales: getView('scales', 'float32x3'),
              rotations: getView('rotations', 'float32x4'),
              opacities: getView('opacities', 'float32'),
              colors:
                scene.colors === undefined
                  ? undefined
                  : resolveSceneColors(id, graph, getView('sceneColors', ['float32x4', 'uint32'])),
              semanticIds:
                scene.semanticIds === undefined ? undefined : getView('semanticIds', 'uint32'),
              mask: scene.mask === undefined ? undefined : getView('mask', 'uint32')
            },
            parameters: parameters === undefined ? undefined : getView('parameters', 'float32'),
            maximumTileSplats,
            minimumAlpha,
            minimumOpacity,
            output: {
              fieldDensity: getView('fieldDensity', 'float32'),
              occupancy: getView('occupancy', 'float32'),
              validity: getView('validity', 'uint32'),
              colors: output.colors === undefined ? undefined : getView('colors', 'float32x4'),
              dominantFieldRows:
                output.dominantFieldRows === undefined
                  ? undefined
                  : getView('dominantFieldRows', 'uint32'),
              dominantFieldSemanticIds:
                output.dominantFieldSemanticIds === undefined
                  ? undefined
                  : getView('dominantFieldSemanticIds', 'uint32'),
              contributingCount:
                output.contributingCount === undefined
                  ? undefined
                  : getView('contributingCount', 'uint32'),
              status: {candidateOverflow: getView('candidateOverflow', 'uint32')}
            }
          }).getCommandNodes(graph)
      })
    });
  }
}

function getFrameStatusValueName(id: string, field: string, value: unknown): string {
  validateRequirement(
    id,
    typeof value === 'string',
    `frame.status.${field} must be a graph value name`
  );
  return value;
}

function captureStatusNames<
  Status extends object,
  const Fields extends readonly (keyof Status & string)[]
>(
  id: string,
  path: string,
  status: Status,
  fields: Fields & (number extends Fields['length'] ? never : unknown)
): Readonly<Pick<Status, Fields[number]>> {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    `${path} must be given as an object`
  );
  const unsupported = (key: PropertyKey) =>
    `${path}.${String(key)} is unsupported; accepted fields are ${fields.join(', ')}`;
  validateStatusFields(id, status, fields, unsupported);
  const names = captureConstructionFields<Status, Fields>(status, fields);
  validateStatusFields(id, status, fields, unsupported);
  return names;
}

function resolveSceneColors<Parameters>(
  id: string,
  graph: GPUCommandGraph<Parameters>,
  view: GraphDataView<'float32x4' | 'uint32'>
): NonNullable<GPUSplatScene['colors']> {
  if (view.format === 'float32x4') {
    validateSinglePackedView(view, ['float32x4'], `${id} scene.colors`);
    return view;
  }
  validateSinglePackedView(view, ['uint32'], `${id} scene.colors`);
  // Both formats occupy one 4-byte row. Keep the same buffer and byte range.
  return graph.createDataView(view.buffer, {
    format: 'unorm8x4',
    length: view.length,
    byteOffset: view.byteOffset
  });
}
