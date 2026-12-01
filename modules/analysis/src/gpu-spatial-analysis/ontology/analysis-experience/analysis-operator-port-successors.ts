// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUSplatCoverage,
  GPUSplatCoverageProps
} from '../../../splat-analysis/operations/gpu-splat-coverage';
import type {
  GPUSplatDepthProps,
  GPUSplatDepthRasterPort
} from '../../../splat-analysis/operations/gpu-splat-depth';
import type {
  GPUSplatFrame,
  GPUSplatFrameProps
} from '../../../splat-analysis/operations/gpu-splat-frame';
import type {GPUSplatToMeshProps} from '../../../splat-analysis/operations/gpu-splat-to-mesh';
import type {GPUSplatTSDFFusionProps} from '../../../splat-analysis/operations/gpu-splat-tsdf-fusion';
import type {GPUAnalysisOperatorIdentity} from '../spatial-analysis-ontology';

/** Facts from the producer's readable port, when available. */
export type GPUAnalysisPortSuccessorFacts = Readonly<{
  cameraKind?: GPUSplatFrame['port']['cameraKind'];
  depthKind?: GPUSplatDepthRasterPort['depthKind'];
}>;

/** A named public prop or output path and the quantity it carries. */
export type GPUAnalysisSuccessorPort<Name extends string = string> = Readonly<{
  name: Name;
  quantity: string;
}>;

type CompanionPort<Name extends string = string> = GPUAnalysisSuccessorPort<Name> &
  Readonly<{
    appliesWhen?: string;
    /** Output on the matched producer that supplies this companion input. */
    producerPortName?: string;
  }>;

/** One possible connection in the audited chain. */
export type GPUAnalysisPortSuccessor = Readonly<{
  consumer: GPUAnalysisOperatorIdentity;
  producerPort: GPUAnalysisSuccessorPort;
  consumerPort: GPUAnalysisSuccessorPort;
  /** Other inputs needed for this connection, including inputs required only in a specific mode. */
  requiredCompanions: readonly CompanionPort[];
  /** Requirements to check or satisfy before connecting these ports. */
  unresolvedConditions: readonly string[];
}>;

/** An audited producer can have zero candidates. An unaudited producer has no result. */
export type GPUAnalysisPortSuccessorResult =
  | Readonly<{status: 'audited'; candidates: readonly GPUAnalysisPortSuccessor[]}>
  | Readonly<{status: 'not-audited'}>;

type InputPort<Name extends string> = GPUAnalysisSuccessorPort<Name> &
  Readonly<{
    accepts?: string;
    required?: true | string;
    companions?: readonly CompanionPort<Name>[];
    getUnresolvedConditions?: (facts: GPUAnalysisPortSuccessorFacts) => readonly string[];
  }>;

type OutputPort<Name extends string> = GPUAnalysisSuccessorPort<Name> &
  Readonly<{selection?: string}>;

type OperatorPorts<Input extends string = string, Output extends string = string> = Readonly<{
  inputs: readonly InputPort<Input>[];
  outputs: readonly OutputPort<Output>[];
}>;

type DepthProduct = Exclude<keyof GPUSplatDepthProps['output'], 'status'>;
type OutputPath<Props extends {output: object}> = `output.${keyof Props['output'] & string}`;

const SPLAT_ANALYSIS_PACKAGE = '@luma-contributors/analysis/splat-analysis';
const SPLAT_FRAME = 'projected splat frame';
const DEPTH_RASTER = 'depth raster in scene units';
const OPACITY = 'accumulated opacity per pixel';
const DISTANCES = 'normalized truncated signed distance per voxel';
const WEIGHTS = 'accumulated observation weight per voxel';
const GRID = 'voxel grid';

const FUSION_FIELD_STATUS = {
  name: 'fieldStatus',
  quantity:
    'fusion capacity loss, projection precision and completeness for the current submission',
  producerPortName: 'output.status' satisfies OutputPath<GPUSplatTSDFFusionProps>
} satisfies CompanionPort<keyof GPUSplatToMeshProps>;

const FUSION_MESH_CONDITIONS = [
  'Allocate fusion output.status.precisionCullCount.',
  'Forward fusion output.status.candidateOverflow, output.status.precisionCullCount and ' +
    'output.status.complete to the matching mesh fieldStatus fields.',
  'Allocate mesh output.status.candidateOverflow, output.status.precisionCullCount and output.status.complete.',
  "Set mesh orientation to 'increasing' for TSDF winding and normals.",
  'Check each fusion submission separately when accumulating a volume.'
];

function describeDepthOutput<Product extends DepthProduct>(
  product: Product
): OutputPort<`port.${Product}`> {
  return {
    name: `port.${product}`,
    quantity: DEPTH_RASTER,
    selection: `Request output.${product} to produce port.${product}.`
  };
}

const PORT_CONTRACTS = {
  [SPLAT_ANALYSIS_PACKAGE]: {
    GPUSplatFrame: {
      inputs: [
        {name: 'scene', quantity: 'packed Gaussian scene', required: true},
        {name: 'cameraKind', quantity: 'camera projection kind', required: true},
        {name: 'cameraParameters', quantity: 'packed camera parameters', required: true},
        {name: 'width', quantity: 'image columns', required: true},
        {name: 'height', quantity: 'image rows', required: true}
      ],
      outputs: [{name: 'port', quantity: SPLAT_FRAME}]
    },
    GPUSplatDepth: {
      inputs: [
        {
          name: 'frame',
          quantity: SPLAT_FRAME,
          accepts: SPLAT_FRAME,
          required: true,
          getUnresolvedConditions: ({cameraKind}) =>
            cameraKind === 'perspective' || cameraKind === 'orthographic'
              ? []
              : ["frame.cameraKind must be 'perspective' or 'orthographic'."]
        },
        {
          name: 'scene',
          quantity: 'original packed Gaussian scene in frame row order',
          required: "splatDepth === 'ray-maximum'"
        }
      ],
      outputs: [
        describeDepthOutput('expected'),
        describeDepthOutput('median'),
        describeDepthOutput('firstSurface'),
        describeDepthOutput('maximumWeight')
      ]
    },
    GPUSplatCoverage: {
      inputs: [{name: 'frame', quantity: SPLAT_FRAME, accepts: SPLAT_FRAME, required: true}],
      outputs: [{name: 'output.opacity', quantity: OPACITY}]
    },
    GPUSplatTSDFFusion: {
      inputs: [
        {
          name: 'depthRaster',
          quantity: 'camera-z depth raster in scene units',
          accepts: DEPTH_RASTER,
          required: true,
          getUnresolvedConditions: ({depthKind}) => {
            if (depthKind === 'z') return [];
            if (depthKind === 'range') {
              return ["Convert range to camera-z depth so depthRaster.depthKind is 'z'."];
            }
            return ["Confirm depthRaster.depthKind is 'z'."];
          }
        },
        {
          name: 'pixelWeights',
          quantity: 'observation weight per pixel',
          accepts: OPACITY,
          companions: [
            {
              name: 'weightStatus',
              quantity: 'upstream opacity loss evidence',
              producerPortName: 'status' satisfies keyof GPUSplatCoverage
            }
          ],
          getUnresolvedConditions: () => [
            'Align the opacity raster with the depthRaster camera and pixel grid.'
          ]
        },
        {name: 'grid', quantity: GRID, required: true},
        {
          name: 'truncation',
          quantity: 'signed-distance truncation band in scene units',
          required: true
        },
        {name: 'maximumWeight', quantity: 'upper bound on accumulated voxel weight', required: true}
      ],
      outputs: [
        {name: 'output.distances', quantity: DISTANCES},
        {name: 'output.weights', quantity: WEIGHTS}
      ]
    },
    GPUSplatToMesh: {
      inputs: [
        {
          name: 'field',
          quantity: 'scalar field sampled at voxel centres',
          accepts: DISTANCES,
          required: true,
          companions: [
            {
              name: 'weights',
              quantity: WEIGHTS,
              // Zero weights distinguish unobserved voxels from the finite reset distance.
              producerPortName: 'output.weights' satisfies OutputPath<GPUSplatTSDFFusionProps>
            },
            FUSION_FIELD_STATUS
          ],
          getUnresolvedConditions: () => [
            'Use the voxel grid dimensions and affine of the field.',
            ...FUSION_MESH_CONDITIONS
          ]
        },
        {
          name: 'weights',
          quantity: 'weight per voxel',
          accepts: WEIGHTS,
          companions: [FUSION_FIELD_STATUS],
          getUnresolvedConditions: () => [
            'Use weights on the same voxel grid as field.',
            ...FUSION_MESH_CONDITIONS
          ]
        },
        {name: 'grid', quantity: GRID, required: true}
      ],
      outputs: [{name: 'output.positions', quantity: 'triangle vertex positions'}]
    }
  } satisfies {
    GPUSplatFrame: OperatorPorts<keyof GPUSplatFrameProps, keyof Pick<GPUSplatFrame, 'port'>>;
    GPUSplatDepth: OperatorPorts<keyof GPUSplatDepthProps, `port.${DepthProduct}`>;
    GPUSplatCoverage: OperatorPorts<keyof GPUSplatCoverageProps, OutputPath<GPUSplatCoverageProps>>;
    GPUSplatTSDFFusion: OperatorPorts<
      keyof GPUSplatTSDFFusionProps,
      OutputPath<GPUSplatTSDFFusionProps>
    >;
    GPUSplatToMesh: OperatorPorts<keyof GPUSplatToMeshProps, OutputPath<GPUSplatToMeshProps>>;
  }
};

/**
 * Finds named port connections for the audited splat chain. Supply known producer facts to
 * resolve applicable conditions. Each candidate describes a single handoff and leaves the
 * caller to bind the other inputs and own the output destinations.
 */
export function getGPUAnalysisPortSuccessors(
  producer: GPUAnalysisOperatorIdentity,
  facts: GPUAnalysisPortSuccessorFacts = {}
): GPUAnalysisPortSuccessorResult {
  if (producer.package !== SPLAT_ANALYSIS_PACKAGE) return {status: 'not-audited'};
  const ports: Readonly<Record<string, OperatorPorts>> = PORT_CONTRACTS[producer.package];
  if (!Object.hasOwn(ports, producer.exportName)) return {status: 'not-audited'};
  const {outputs} = ports[producer.exportName];

  const candidates: GPUAnalysisPortSuccessor[] = [];
  for (const [exportName, consumer] of Object.entries(ports)) {
    for (const input of consumer.inputs) {
      for (const output of outputs) {
        if (output.quantity !== input.accepts) continue;
        const requiredCompanions = consumer.inputs.flatMap(({name, quantity, required}) => {
          if (name === input.name || !required) return [];
          return [{name, quantity, ...(typeof required === 'string' && {appliesWhen: required})}];
        });
        candidates.push({
          consumer: {package: producer.package, exportName},
          producerPort: {name: output.name, quantity: output.quantity},
          consumerPort: {name: input.name, quantity: input.quantity},
          requiredCompanions: [
            ...requiredCompanions,
            ...(input.companions?.map(companion => ({...companion})) ?? [])
          ],
          unresolvedConditions: [
            ...(output.selection ? [output.selection] : []),
            ...(input.getUnresolvedConditions?.(facts) ?? [])
          ]
        });
      }
    }
  }
  return {status: 'audited', candidates};
}
