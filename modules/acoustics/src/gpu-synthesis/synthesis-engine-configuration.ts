// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {MATERIALS} from '../modal-analysis/materials';
import type {ModalModel} from '../modal-analysis/modal-model';
import type {ExcitationEvent} from '../physical-synthesis/excitation';
import {computeHertzianContact, MALLETS} from '../physical-synthesis/hertzian-contact';
import {computeMeshBounds} from '../physical-synthesis/modal-resonator-bank';
import type {BankExcitation} from './excitation-scheduler';
import {SYNTHESIS_BLOCK_FRAMES, SYNTHESIS_SAMPLE_RATE} from './gpu-synthesis-types';
import type {MembraneBankOptions} from './membrane-bank-parameters';
import {resolveModalExcitationVertex, type ModalBankOptions} from './modal-bank-parameters';
import {prepareSynthesisChannels} from './synthesis-channel-map';
import {
  createStiffStringBankParameters,
  type StiffStringBankOptions
} from './string-bank-parameters';
import type {SynthesisElement, SynthesisEngineProps} from './synthesis-engine-types';

const ID = 'SynthesisEngine';
const DEFAULT_STRIKE_DURATION = 0.001;
const DEFAULT_PLUCK_DURATION = 0.005;

type ExcitationTarget = {
  readonly elementIndex: number;
  readonly element: SynthesisElement;
  readonly modal?: {
    readonly positions: ModalModel;
    readonly bounds: ReturnType<typeof computeMeshBounds>;
    readonly unitPeakForce: number;
    readonly stiffness: number;
    readonly hysteresis: number;
  };
  readonly hasHammer?: boolean;
};

/** Validates the scene and prepares stable bank order and bridge routing. @internal */
export function prepareSynthesisEngine(props: SynthesisEngineProps) {
  const {
    elements,
    sampleRate = SYNTHESIS_SAMPLE_RATE,
    blockFrames = SYNTHESIS_BLOCK_FRAMES,
    excitationCapacity = 64,
    maximumBlocksInFlight = 3,
    readback = true,
    gpuBudgetMilliseconds = (500 * blockFrames) / sampleRate,
    budgetHysteresisBlocks = 3,
    statsWindowBlocks = 128,
    membraneGridSize = 64
  } = props;
  validateCapacity(ID, 'maximumBlocksInFlight', maximumBlocksInFlight);
  validateCapacity(ID, 'budgetHysteresisBlocks', budgetHysteresisBlocks);
  validateCapacity(ID, 'statsWindowBlocks', statsWindowBlocks);
  validateRequirement(
    ID,
    gpuBudgetMilliseconds >= 0 && Number.isFinite(gpuBudgetMilliseconds),
    'gpuBudgetMilliseconds must be finite and nonnegative'
  );

  const elementById = new Map(elements.map(element => [element.id, element]));
  validateRequirement(
    ID,
    elementById.size === elements.length &&
      elements.every(
        element =>
          typeof element.id === 'string' &&
          element.id.length > 0 &&
          (element.kind === 'modal' || element.kind === 'string' || element.kind === 'membrane')
      ),
    'elements must have unique nonempty string IDs and supported kinds'
  );
  const externalIds = new Set<string>();
  for (const element of elements) {
    const {id, backend} = element;
    validateRequirement(
      ID,
      backend === undefined || backend === 'gpu' || backend === 'external',
      `element "${id}" backend must be gpu or external`
    );
    if (element.kind === 'string') {
      const {pluckTiming = 'onset', pluckModel = 'ramp'} = element;
      validateRequirement(
        ID,
        pluckTiming === 'onset' || pluckTiming === 'release',
        `string "${id}" pluckTiming must be onset or release`
      );
      validateRequirement(
        ID,
        pluckModel === 'ramp' || pluckModel === 'released',
        `string "${id}" pluckModel must be ramp or released`
      );
      const body = elementById.get(element.bodyId);
      if (body?.kind !== 'modal')
        throw new RangeError(`${ID} string "${id}" must reference a modal bodyId`);
      if (body.backend === 'external') {
        if (backend === 'gpu')
          throw new RangeError(`${ID} gpu string "${id}" cannot drive an external body`);
        externalIds.add(id);
      }
    }
    if (backend === 'external') externalIds.add(id);
  }
  const externalElementIds = Object.freeze([...externalIds]);
  const simulatedElements = elements.filter(element => !externalIds.has(element.id));
  const modals = simulatedElements
    .filter(element => element.kind === 'modal')
    .map(element => ({...element}));
  const strings = simulatedElements
    .filter(element => element.kind === 'string')
    .map(element => ({...element}));
  const membranes = simulatedElements.filter(element => element.kind === 'membrane');
  validateRequirement(
    ID,
    elements.some(element => element.kind === 'modal' || element.kind === 'membrane'),
    'elements must contain a modal or membrane emitter'
  );
  const modalIds = Object.freeze(modals.map(element => element.id));
  const stringIds = Object.freeze(strings.map(element => element.id));
  const membraneIds = Object.freeze(membranes.map(element => element.id));
  const emitterIds = Object.freeze([...modalIds, ...membraneIds]);
  const {channelCount, channelRoutes} = prepareSynthesisChannels(
    emitterIds,
    elementById,
    props.outputChannels,
    props.channelCount
  );

  const stringsByBody = modals.map(() => [] as number[]);
  const bodies = new Map(modalIds.map((id, index) => [id, index]));
  for (const [stringIndex, string] of strings.entries()) {
    const bodyIndex = bodies.get(string.bodyId);
    if (bodyIndex === undefined)
      throw new RangeError(`${ID} string "${string.id}" must reference a modal bodyId`);
    modals[bodyIndex].driveVertex ??= 0;
    stringsByBody[bodyIndex].push(stringIndex);
  }
  // Start/end indices followed by string indices, in declaration order within each body.
  const bridgeRoutes = new Uint32Array(modals.length + 1 + strings.length);
  let routeIndex = modals.length + 1;
  for (const [elementIndex, routes] of stringsByBody.entries()) {
    bridgeRoutes[elementIndex] = routeIndex;
    bridgeRoutes.set(routes, routeIndex);
    routeIndex += routes.length;
  }
  bridgeRoutes[modals.length] = routeIndex;

  const targets = new Map<string, ExcitationTarget>();
  for (const [elementIndex, element] of modals.entries()) {
    const {model, mallet = MALLETS['rubber-hard']} = element;
    validateRequirement(
      ID,
      model.radiationWeightUnits !== 'relative-pascal-per-modal-velocity' ||
        element.outputGain !== undefined,
      `modal "${element.id}" outputGain must calibrate relative weights to Pa at 1 m`
    );
    const material = model.material ?? MATERIALS.steel;
    const {peakForce: unitPeakForce, contactStiffness} = computeHertzianContact({
      mallet,
      surfaceYoungsModulus: material.youngsModulus,
      surfacePoissonRatio: material.poissonRatio,
      impactVelocity: 1
    });
    const positions = {...model, vertexPositions: model.vertexPositions.slice()};
    targets.set(element.id, {
      elementIndex,
      element,
      modal: {
        positions,
        bounds: computeMeshBounds(positions),
        unitPeakForce,
        stiffness: Math.fround(contactStiffness),
        hysteresis: Math.fround(element.mallet?.hysteresisDamping ?? 0)
      }
    });
  }
  for (const [elementIndex, element] of strings.entries()) {
    targets.set(element.id, {
      elementIndex,
      element,
      hasHammer: Boolean(element.hammer) && props.hammerCapacityPerString !== 0
    });
  }
  for (const [elementIndex, element] of membranes.entries())
    targets.set(element.id, {elementIndex, element});

  const modalOptions: ModalBankOptions = {sampleRate, blockFrames, excitationCapacity};
  const stringOptions: StiffStringBankOptions = {
    strings,
    sampleRate,
    blockFrames,
    hammerCapacityPerString: props.hammerCapacityPerString
  };
  // Use the physical coefficients in double precision for the static solve.
  const releasedPlucks = strings.some(string => string.pluckModel === 'released')
    ? createStiffStringBankParameters(stringOptions, Number)
    : undefined;
  const membraneOptions: MembraneBankOptions = {
    membranes,
    sampleRate,
    blockFrames,
    gridSize: membraneGridSize,
    airDensity: props.airDensity
  };
  return {
    sampleRate,
    blockFrames,
    excitationCapacity,
    maximumBlocksInFlight,
    readback,
    gpuBudgetMilliseconds,
    budgetHysteresisBlocks,
    statsWindowBlocks,
    modalIds,
    stringIds,
    membraneIds,
    emitterIds,
    externalElementIds,
    externalIds,
    channelCount,
    channelRoutes,
    bridgeRoutes,
    targets,
    modals,
    modalOptions,
    stringOptions,
    releasedPlucks,
    membraneOptions
  };
}

/** Tests whether a physical mechanism is implemented by the target bank. @internal */
export function supportsExcitation(target: ExcitationTarget, event: ExcitationEvent): boolean {
  return (
    event.kind === 'strike' ||
    (event.kind === 'hammer' && target.element.kind !== 'membrane') ||
    (event.kind === 'pluck' && target.element.kind === 'string')
  );
}

/** Converts a scheduled physical event to the target bank's packed fields. @internal */
export function convertExcitation(
  target: ExcitationTarget,
  event: ExcitationEvent
): BankExcitation | undefined {
  const {element, elementIndex, modal} = target;
  const {kind, position} = event;
  if (kind === 'bow' || kind === 'breath') return undefined;
  if (element.kind === 'modal' && modal) {
    const {positions: model, unitPeakForce} = modal;
    const vertex = resolveModalExcitationVertex(model, event, element.excitationVertexIndex);
    // As in DynamicMalletContact.excite, invert the rigid Hertz peak force (F ∝ v^(6/5)).
    const velocity =
      event.velocity ?? (event.force === undefined ? 1 : (event.force / unitPeakForce) ** (5 / 6));
    if (
      !Number.isInteger(vertex) ||
      vertex < 0 ||
      vertex >= model.vertexCount ||
      !isPositiveFloat(velocity)
    )
      return undefined;
    return {bank: 'modal', kind, elementIndex, positionX: vertex, amplitude: velocity};
  }

  const positionX = typeof position === 'number' ? position : position[0];
  const positionY = typeof position === 'number' ? 0.5 : position[1];
  if (!isNormalized(positionX) || (element.kind === 'membrane' && !isNormalized(positionY)))
    return undefined;

  if (
    kind === 'hammer' &&
    (event.duration === 0 || (event.duration === undefined && target.hasHammer))
  ) {
    const velocity = event.velocity ?? 1;
    if (!target.hasHammer || !isPositiveFloat(velocity)) return undefined;
    return {bank: 'string', kind, elementIndex, positionX, amplitude: velocity};
  }
  const amplitude = event.force ?? 1;
  if (!Number.isFinite(Math.fround(amplitude))) return undefined;
  if (kind === 'pluck' && element.kind === 'string' && element.pluckModel === 'released') {
    return {bank: 'string', kind, elementIndex, positionX, amplitude, releasedPluck: true};
  }
  const duration =
    event.duration ?? (kind === 'pluck' ? DEFAULT_PLUCK_DURATION : DEFAULT_STRIKE_DURATION);
  if (!isPositiveFloat(duration)) return undefined;
  return {
    bank: element.kind === 'membrane' ? 'membrane' : 'string',
    kind,
    elementIndex,
    positionX,
    positionY: element.kind === 'membrane' ? positionY : 0,
    amplitude,
    duration,
    pluckTiming: kind === 'pluck' && element.kind === 'string' ? element.pluckTiming : undefined
  };
}

function isNormalized(value: number): boolean {
  return value >= 0 && value <= 1;
}

function isPositiveFloat(value: number): boolean {
  return Math.fround(value) > 0 && Number.isFinite(Math.fround(value));
}
