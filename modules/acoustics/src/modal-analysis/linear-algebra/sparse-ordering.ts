// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Orders a symmetric adjacency graph from low to high bandwidth using reversed BFS per component. */
export function computeReverseCuthillMcKee(graph: number[][]): Int32Array {
  const size = graph.length;
  const roots = Int32Array.from(graph, (_, index) => index);
  roots.sort((first, second) => graph[first].length - graph[second].length);
  const permutation = new Int32Array(size);
  const visited = new Uint8Array(size);
  const compareDegrees = (first: number, second: number) =>
    graph[first].length - graph[second].length;
  let count = 0;
  for (const root of roots) {
    if (visited[root]) {
      continue;
    }
    visited[root] = 1;
    const start = count;
    permutation[count++] = root;
    for (let front = start; front < count; front++) {
      const neighbors = graph[permutation[front]];
      neighbors.sort(compareDegrees);
      for (const neighbor of neighbors) {
        if (!visited[neighbor]) {
          visited[neighbor] = 1;
          permutation[count++] = neighbor;
        }
      }
    }
    permutation.subarray(start, count).reverse();
  }
  return permutation;
}

/**
 * Orders a symmetric graph by approximate minimum degree. The quotient graph stores a fill
 * clique as one element. Degree bounds count its members once per incident element, and a new
 * clique absorbs any element wholly inside it. The adjacency lists may be modified.
 */
export function computeApproximateMinimumDegree(graph: number[][]): Int32Array {
  const size = graph.length;
  const permutation = new Int32Array(size);
  const incidentElements: number[][] = Array.from({length: size}, () => []);
  const elements: (number[] | undefined)[] = new Array(size);
  const active = new Uint8Array(size).fill(1);
  const boundaryMarks = new Int32Array(size).fill(-1);
  const elementMarks = new Int32Array(size).fill(-1);
  const externalSizes = new Int32Array(size);
  const degrees = new Int32Array(size);
  const bucketHeads = new Int32Array(size).fill(-1);
  const next = new Int32Array(size).fill(-1);
  const previous = new Int32Array(size).fill(-1);
  let minimum = size;

  function insert(vertex: number, degree: number): void {
    const head = bucketHeads[degree];
    degrees[vertex] = degree;
    previous[vertex] = -1;
    next[vertex] = head;
    if (head >= 0) {
      previous[head] = vertex;
    }
    bucketHeads[degree] = vertex;
    minimum = Math.min(minimum, degree);
  }

  function remove(vertex: number): void {
    const left = previous[vertex];
    const right = next[vertex];
    if (left >= 0) {
      next[left] = right;
    } else {
      bucketHeads[degrees[vertex]] = right;
    }
    if (right >= 0) {
      previous[right] = left;
    }
  }

  for (let vertex = size - 1; vertex >= 0; vertex--) {
    insert(vertex, graph[vertex].length);
  }

  let position = 0;
  while (position < size) {
    while (bucketHeads[minimum] < 0) {
      minimum++;
    }
    const pivot = bucketHeads[minimum];
    remove(pivot);
    active[pivot] = 0;
    permutation[position++] = pivot;

    const boundary = graph[pivot];
    let boundaryCount = 0;
    for (const neighbor of boundary) {
      if (active[neighbor]) {
        boundaryMarks[neighbor] = pivot;
        boundary[boundaryCount++] = neighbor;
      }
    }
    boundary.length = boundaryCount;
    for (const element of incidentElements[pivot]) {
      const members = elements[element];
      if (!members) {
        continue;
      }
      for (const neighbor of members) {
        if (active[neighbor] && boundaryMarks[neighbor] !== pivot) {
          boundaryMarks[neighbor] = pivot;
          boundary.push(neighbor);
        }
      }
      elements[element] = undefined;
    }
    graph[pivot] = [];
    incidentElements[pivot] = [];
    elements[pivot] = boundary;

    for (const vertex of boundary) {
      for (const element of incidentElements[vertex]) {
        const members = elements[element];
        if (!members || elementMarks[element] === pivot) {
          continue;
        }
        elementMarks[element] = pivot;
        let externalSize = 0;
        for (const member of members) {
          if (active[member] && boundaryMarks[member] !== pivot) {
            externalSize++;
          }
        }
        externalSizes[element] = externalSize;
        if (externalSize === 0) {
          elements[element] = undefined;
        }
      }
    }

    let survivingCount = 0;
    for (const vertex of boundary) {
      remove(vertex);
      let externalDegree = 0;
      const neighbors = graph[vertex];
      for (const neighbor of neighbors) {
        if (active[neighbor] && boundaryMarks[neighbor] !== pivot) {
          neighbors[externalDegree++] = neighbor;
        }
      }
      neighbors.length = externalDegree;
      const incidence = incidentElements[vertex];
      let incidentCount = 0;
      for (const element of incidence) {
        if (elements[element]) {
          incidence[incidentCount++] = element;
          externalDegree += externalSizes[element];
        }
      }
      incidence.length = incidentCount;
      if (externalDegree === 0) {
        // A vertex whose entire neighborhood is this clique is simplicial.
        active[vertex] = 0;
        permutation[position++] = vertex;
      } else {
        incidence.push(pivot);
        degrees[vertex] = externalDegree;
        boundary[survivingCount++] = vertex;
      }
    }
    boundary.length = survivingCount;
    for (const vertex of boundary) {
      insert(vertex, Math.min(size - position - 1, survivingCount - 1 + degrees[vertex]));
    }
  }
  return permutation;
}
