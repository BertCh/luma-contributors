// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import {ROOM_SURFACE_MATERIALS} from './materials';
import type {RoomGeometry} from './room-types';

/** Shoebox geometry and a representative source/listener setup. */
export interface RoomPreset {
  /** Human-readable room name. */
  name: string;
  /** Description of the room's use and acoustic treatment. */
  description: string;
  /** Interior dimensions in metres and acoustic surface materials. */
  room: RoomGeometry;
  /** Source position in room coordinates, in metres. */
  sourcePosition: Vector3Tuple;
  /** Listener position in room coordinates, in metres. */
  listenerPosition: Vector3Tuple;
}

const {audienceSeated, brick, carpet, heavyCurtain, plaster, woodPanel} = ROOM_SURFACE_MATERIALS;

/** Example studio, occupied concert hall, cathedral, and small chamber. */
export const ROOM_PRESETS = {
  studio: {
    name: 'Studio',
    description: 'Small recording studio with heavy carpet and curtains on two walls.',
    room: {
      kind: 'shoebox',
      width: 6,
      depth: 5,
      height: 3,
      surfaces: {
        left: heavyCurtain,
        right: woodPanel,
        front: woodPanel,
        back: heavyCurtain,
        floor: carpet,
        ceiling: plaster
      }
    },
    sourcePosition: [2, 1.5, 1.4],
    listenerPosition: [3.5, 3.5, 1.4]
  },
  concertHall: {
    name: 'Concert hall',
    description: 'Occupied shoebox hall with wood panelling and a plaster ceiling.',
    room: {
      kind: 'shoebox',
      width: 40,
      depth: 25,
      height: 17,
      surfaces: {
        left: woodPanel,
        right: woodPanel,
        front: woodPanel,
        back: plaster,
        floor: audienceSeated,
        ceiling: plaster
      }
    },
    sourcePosition: [18, 3, 2],
    listenerPosition: [21, 16, 1.25]
  },
  cathedral: {
    name: 'Cathedral',
    description: 'Masonry nave with a plaster vault and wood panelling as a proxy for pews.',
    room: {
      kind: 'shoebox',
      width: 50,
      depth: 15,
      height: 11,
      surfaces: {
        left: brick,
        right: brick,
        front: brick,
        back: brick,
        floor: woodPanel,
        ceiling: plaster
      }
    },
    sourcePosition: [21, 4, 2],
    listenerPosition: [38, 10, 1.5]
  },
  smallChamber: {
    name: 'Small chamber',
    description: 'Recital room with a wood floor, a curtained wall, and a plaster ceiling.',
    room: {
      kind: 'shoebox',
      width: 10,
      depth: 7,
      height: 5,
      surfaces: {
        left: woodPanel,
        right: woodPanel,
        front: heavyCurtain,
        back: woodPanel,
        floor: woodPanel,
        ceiling: plaster
      }
    },
    sourcePosition: [3, 2, 1.4],
    listenerPosition: [6, 4.5, 1.3]
  }
} satisfies Record<string, RoomPreset>;
