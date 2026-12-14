// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck, OrbitView, type OrbitViewState} from '@deck.gl/core';
import {LineLayer, PointCloudLayer, TextLayer} from '@deck.gl/layers';
import type {Device} from '@luma.gl/core/api';
import {getBoxAxes, type SceneBox} from './object-scene';
import type {SceneRun} from './pipeline';
import type {Vector} from './room';

type Segment = {source: Vector; destination: Vector; color: [number, number, number, number]};
type Annotation = {position: Vector; name: string};
export type SceneHighlight = {objectIds: readonly number[]; pair?: readonly [number, number]};

const INACTIVE: Segment['color'] = [137, 220, 216, 175];
const ACTIVE: Segment['color'] = [252, 219, 137, 255];
const PARTIAL: Segment['color'] = [229, 174, 117, 170];

function toDeck([right, down, forward]: Vector): Vector {
  return [right, forward, -down];
}

export function getBoxEdges(box: SceneBox): readonly [Vector, Vector][] {
  const axes = getBoxAxes(box);
  const vertices = Array.from({length: 8}, (_, corner): Vector => {
    const point: Vector = [...box.center];
    for (const [axis, direction] of axes.entries()) {
      const radius = (((corner & (1 << axis)) !== 0 ? 1 : -1) * box.size[axis]) / 2;
      point[0] += radius * direction[0];
      point[1] += radius * direction[1];
      point[2] += radius * direction[2];
    }
    return point;
  });
  return vertices.flatMap((vertex, corner) =>
    [1, 2, 4]
      .filter(bit => (corner & bit) === 0)
      .map((bit): [Vector, Vector] => [vertex, vertices[corner | bit]])
  );
}

export function makeSceneView(device: Device, canvas: HTMLCanvasElement) {
  const initialViewState: OrbitViewState = {
    target: [0, 5, -0.3],
    zoom: 6.2,
    minZoom: -1,
    maxZoom: 12,
    rotationX: 20,
    rotationOrbit: -14
  };
  const deck = new Deck({
    device,
    canvas,
    views: new OrbitView({id: 'scene', controller: true, orbitAxis: 'Z'}),
    initialViewState: {...initialViewState},
    width: '100%',
    height: '100%'
  });

  function reset(scene?: SceneRun): void {
    const visible = scene?.boxes;
    if (!visible?.length || scene?.input.kind === 'synthetic') {
      deck.setProps({initialViewState: {...initialViewState}});
      return;
    }
    const coordinates = visible.map(box => toDeck(box.center));
    const middle = (axis: number) =>
      coordinates.reduce((sum, point) => sum + point[axis], 0) / coordinates.length;
    const target: Vector = [middle(0), middle(1), middle(2)];
    const spread = Math.max(
      1,
      ...visible.map(box => Math.max(...box.size)),
      ...coordinates.map(point =>
        Math.hypot(point[0] - target[0], point[1] - target[1], point[2] - target[2])
      )
    );
    deck.setProps({
      initialViewState: {...initialViewState, target, zoom: Math.min(8, Math.log2(160 / spread))}
    });
  }

  return {
    reset,
    show(scene: SceneRun, highlight: SceneHighlight, showCloud: boolean, showBoxes: boolean) {
      const edges: Segment[] = [];
      const labels: Annotation[] = [];
      const links: Segment[] = [];
      const {positions, colors, count} = scene.pointCloud;
      const selected = new Set(highlight.objectIds);
      for (const box of scene.boxes) {
        const color = selected.has(box.objectId) ? ACTIVE : box.partial ? PARTIAL : INACTIVE;
        for (const [source, destination] of getBoxEdges(box)) {
          edges.push({source: toDeck(source), destination: toDeck(destination), color});
        }
        const position = toDeck(box.center);
        position[2] += box.size[1] / 2 + 0.13;
        labels.push({
          position,
          name: scene.input.nameObject(box.objectId, scene.input.classes[box.classId])
        });
      }
      if (highlight.pair) {
        const [firstId, secondId] = highlight.pair;
        const first = scene.boxes.find(box => box.objectId === firstId);
        const second = scene.boxes.find(box => box.objectId === secondId);
        if (first && second)
          links.push({
            source: toDeck(first.center),
            destination: toDeck(second.center),
            color: ACTIVE
          });
      }
      const lineLayer = (id: string, data: Segment[], width: number) =>
        new LineLayer<Segment>({
          id,
          data,
          coordinateSystem: 'cartesian',
          getSourcePosition: row => row.source,
          getTargetPosition: row => row.destination,
          getColor: row => row.color,
          getWidth: width,
          widthUnits: 'pixels',
          parameters: {depthCompare: 'always', depthWriteEnabled: false}
        });
      const binaryPoints = {
        length: count,
        attributes: {
          instancePositions: {buffer: positions, size: 3, type: 'float32' as const, stride: 12},
          instanceColors: {buffer: colors, size: 4, type: 'unorm8' as const, stride: 4}
        }
      };
      deck.setProps({
        layers: [
          showCloud &&
            new PointCloudLayer({
              id: 'scene-points',
              data: binaryPoints,
              coordinateSystem: 'cartesian',
              colorFormat: 'RGBA',
              material: false,
              pointSize: 1.65
            }),
          showBoxes && lineLayer('scene-box-edges', edges, 1.25),
          showBoxes && lineLayer('queried-object-pair', links, 3),
          showBoxes &&
            new TextLayer<Annotation>({
              id: 'scene-labels',
              data: labels,
              coordinateSystem: 'cartesian',
              getPosition: row => row.position,
              getText: row => row.name,
              getSize: 13,
              getColor: [238, 247, 244, 255],
              getBackgroundColor: [11, 29, 40, 230],
              background: true,
              backgroundPadding: [4, 2],
              parameters: {depthCompare: 'always', depthWriteEnabled: false}
            })
        ]
      });
    },
    finalize: () => deck.finalize()
  };
}
