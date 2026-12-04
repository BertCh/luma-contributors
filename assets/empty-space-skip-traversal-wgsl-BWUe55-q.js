import{n as e}from"./uint64-wgsl-j3I60ZlC.js";var t=8192,n=4194304,r=4294967295,i=2**22,a=`empty-space-skip-field`;function o(e,t,n){let r=e[0]*e[1]*e[2],i=[1,e[0],e[0]*e[1]],a=e.map((e,t)=>({length:e,stride:i[t]})),o=n?a.slice(1).filter(({length:e})=>e>1).map(({length:e,stride:t})=>{let n=Math.ceil(Math.log2(e));return{length:e,stride:t,levels:n,leafCount:2**n,lineCount:r/e}}):[],s=Math.max(0,...o.map(({leafCount:e,lineCount:t})=>2*e*t)),c=a.slice(0,t/2).reduce((e,{length:t})=>e+(t===1?1:22),0),l=o.length?o.reduce((e,{levels:t})=>e+2+t,0):Number(n);return{axes:a,cellCount:r,directionCount:t,chebyshevPasses:o,treeLength:s,usesScan:a.some(({length:e})=>e>1),estimatedCommandNodeCount:c+l+1}}function s(t=!0){return`
${t?e:``}

const EMPTY_SPACE_SKIP_NO_HIT: u32 = ${r}u;
const EMPTY_SPACE_SKIP_TICKS: i32 = 256i;

struct EmptySpaceSkipRay {
  origin: vec3i,
  signs: vec3i,
  speeds: vec3u,
}

struct EmptySpaceSkipExit {
  time: vec2u,
  axis: u32,
}

struct EmptySpaceSkipInterval {
  entry: vec2u,
  exit: vec2u,
}

// A time is the numerator and positive denominator of a segment fraction, in that order.
fn compareEmptySpaceSkipTime(first: vec2u, second: vec2u) -> i32 {
  return compareUint64(
    multiplyUint32Wide(first.x, second.y),
    multiplyUint32Wide(second.x, first.y)
  );
}

fn getEmptySpaceSkipFaceOffset(ray: EmptySpaceSkipRay, axis: u32, face: i32) -> i32 {
  return (face * EMPTY_SPACE_SKIP_TICKS - ray.origin[axis]) * ray.signs[axis];
}

fn getEmptySpaceSkipBoxExit(
  ray: EmptySpaceSkipRay, lower: vec3i, upper: vec3i
) -> EmptySpaceSkipExit {
  var next = EmptySpaceSkipExit(vec2u(1u, 1u), 3u);
  for (var axis = 0u; axis < 3u; axis++) {
    if (ray.speeds[axis] != 0u) {
      let face = select(lower[axis], upper[axis], ray.signs[axis] > 0i);
      let time = vec2u(u32(getEmptySpaceSkipFaceOffset(ray, axis, face)), ray.speeds[axis]);
      if (compareEmptySpaceSkipTime(time, next.time) < 0i) {
        next = EmptySpaceSkipExit(time, axis);
      }
    }
  }
  return next;
}

// Find the cell immediately after a crossing without floating-point division or nudging.
// The caller has already clipped the time to the interior time interval of the whole grid.
fn getEmptySpaceSkipCellAt(
  ray: EmptySpaceSkipRay, dimensions: vec3u, time: vec2u
) -> vec3i {
  var cell = vec3i(0i);
  for (var axis = 0u; axis < 3u; axis++) {
    if (ray.speeds[axis] == 0u) {
      cell[axis] = ray.origin[axis] / EMPTY_SPACE_SKIP_TICKS;
      continue;
    }
    let size = dimensions[axis];
    var lower = 0u;
    var upper = size;
    let positive = ray.signs[axis] > 0i;
    let reach = multiplyUint32Wide(time.x, ray.speeds[axis]);
    // Moving order puts the near face at rank zero and the far face at rank size.
    // contract-allow: single-invocation at most 13 bisections by GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS (8192).
    while (lower + 1u < upper) {
      let middle = lower + (upper - lower) / 2u;
      let face = i32(select(size - middle, middle, positive));
      let offset = getEmptySpaceSkipFaceOffset(ray, axis, face);
      if (offset <= 0i ||
          compareUint64(multiplyUint32Wide(u32(offset), time.y), reach) <= 0i) {
        lower = middle;
      } else {
        upper = middle;
      }
    }
    cell[axis] = i32(select(size - 1u - lower, lower, positive));
  }
  return cell;
}

fn stepEmptySpaceSkipCell(ray: EmptySpaceSkipRay, cell: vec3i, time: vec2u) -> vec3i {
  var next = cell;
  // Advance every axis tied at this event, using the pre-step bounds on all three axes.
  for (var axis = 0u; axis < 3u; axis++) {
    if (ray.speeds[axis] != 0u) {
      let face = cell[axis] + select(0i, 1i, ray.signs[axis] > 0i);
      let faceTime = vec2u(u32(getEmptySpaceSkipFaceOffset(ray, axis, face)), ray.speeds[axis]);
      if (compareEmptySpaceSkipTime(faceTime, time) == 0i) {
        next[axis] += ray.signs[axis];
      }
    }
  }
  return next;
}

fn areEmptySpaceSkipEndpointsInRange(start: vec3i, end: vec3i) -> bool {
  let endpointLimit = vec3i(${i}i);
  return all(start >= -endpointLimit) && all(start <= endpointLimit) &&
    all(end >= -endpointLimit) && all(end <= endpointLimit);
}

fn makeEmptySpaceSkipRay(start: vec3i, end: vec3i) -> EmptySpaceSkipRay {
  let delta = end - start;
  return EmptySpaceSkipRay(start, sign(delta), vec3u(abs(delta)));
}

fn clipEmptySpaceSkipRay(ray: EmptySpaceSkipRay, dimensions: vec3u) -> EmptySpaceSkipInterval {
  let empty = EmptySpaceSkipInterval(vec2u(1u, 1u), vec2u(1u, 1u));
  var entry = vec2u(0u, 1u);
  var exit = vec2u(1u, 1u);
  for (var axis = 0u; axis < 3u; axis++) {
    let size = i32(dimensions[axis]);
    if (ray.speeds[axis] == 0u) {
      if (ray.origin[axis] < 0i || ray.origin[axis] >= size * EMPTY_SPACE_SKIP_TICKS) {
        return empty;
      }
      continue;
    }
    let positive = ray.signs[axis] > 0i;
    let nearOffset = getEmptySpaceSkipFaceOffset(ray, axis, select(size, 0i, positive));
    let farOffset = getEmptySpaceSkipFaceOffset(ray, axis, select(0i, size, positive));
    if (farOffset <= 0i) {
      return empty;
    }
    let nearTime = vec2u(u32(max(nearOffset, 0i)), ray.speeds[axis]);
    let farTime = vec2u(u32(farOffset), ray.speeds[axis]);
    if (compareEmptySpaceSkipTime(entry, nearTime) < 0i) { entry = nearTime; }
    if (compareEmptySpaceSkipTime(farTime, exit) < 0i) { exit = farTime; }
  }
  return EmptySpaceSkipInterval(entry, exit);
}
`}function c(e=!1,r=!0){return`
${s(r)}

struct EmptySpaceSkipHit {
  cellIndex: u32,
  iterationCount: u32,
  complete: u32,
}

fn traceEmptySpaceSkipField(
  start: vec3i,
  end: vec3i,
  dimensions: vec3u,
  directionCount: u32,
  fieldComplete: u32,
  useSkip: bool
) -> EmptySpaceSkipHit {
  if (fieldComplete != 1u || !areEmptySpaceSkipEndpointsInRange(start, end) ||
      any(dimensions == vec3u(0u)) ||
      any(dimensions > vec3u(${t}u)) ||
      (directionCount != 4u && directionCount != 6u) ||
      (directionCount == 4u && (dimensions.z != 1u || start.z != 0i || end.z != 0i))) {
    return EmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, 0u, 0u);
  }
  let planeSize = dimensions.x * dimensions.y;
  if (planeSize > ${n}u / dimensions.z) {
    return EmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, 0u, 0u);
  }
  let ray = makeEmptySpaceSkipRay(start, end);
  let interval = clipEmptySpaceSkipRay(ray, dimensions);
  let entry = interval.entry;
  let exit = interval.exit;
  if (compareEmptySpaceSkipTime(entry, exit) >= 0i) {
    return EmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, 0u, 1u);
  }

  var cell = getEmptySpaceSkipCellAt(ray, dimensions, entry);
  // Each continuing iteration advances at least one monotone axis by at least one cell.
  let limit = dimensions.x + dimensions.y + dimensions.z;
  // contract-allow: single-invocation bounded DDA, at most 3 * GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS cells.
  for (var iteration = 0u; iteration < limit; iteration++) {
    let cellIndex = u32(cell.x) + dimensions.x * u32(cell.y) + planeSize * u32(cell.z);
    let firstWord = cellIndex * directionCount;
    if (emptySpaceSkipReadDirection(firstWord) == 0u) {
      return EmptySpaceSkipHit(cellIndex, iteration + 1u, 1u);
    }
    let upper = cell + vec3i(1i);
    let ordinary = getEmptySpaceSkipBoxExit(ray, cell, upper);
    if (compareEmptySpaceSkipTime(ordinary.time, exit) >= 0i) {
      return EmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, iteration + 1u, 1u);
    }
    var jumpTime = ordinary.time;
    if (useSkip) {
      // The first crossed axis can extend a one-cell-wide empty corridor. A competing
      // face is still a stopping event, including at an exact edge or corner tie.
      let axis = ordinary.axis;
      let positive = ray.signs[axis] > 0i;
      let directionalDistance = emptySpaceSkipReadDirection(
        firstWord + 2u * axis + select(0u, 1u, positive)
      );
      var corridorLower = cell;
      var corridorUpper = upper;
      if (positive) {
        corridorUpper[axis] += i32(min(directionalDistance - 1u, dimensions[axis] - u32(upper[axis])));
      } else {
        corridorLower[axis] -= i32(min(directionalDistance - 1u, u32(cell[axis])));
      }
      jumpTime = getEmptySpaceSkipBoxExit(ray, corridorLower, corridorUpper).time;
      ${e?`
      // Both certified regions start at the current cell, so their ray intervals overlap.
      // The later of their two exit times is safe. Clamp the radius before i32 conversion.
      let distance = emptySpaceSkipReadChebyshev(cellIndex);
      let radius = min(distance - 1u, ${t}u);
      if (radius > 0u) {
        let extent = vec3i(i32(radius));
        let boxLower = max(vec3i(0i), cell - extent);
        let boxUpper = min(vec3i(dimensions), upper + extent);
        let boxTime = getEmptySpaceSkipBoxExit(ray, boxLower, boxUpper).time;
        if (compareEmptySpaceSkipTime(jumpTime, boxTime) < 0i) {
          jumpTime = boxTime;
        }
      }`:``}
    }
    if (compareEmptySpaceSkipTime(jumpTime, exit) >= 0i) {
      return EmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, iteration + 1u, 1u);
    }
    if (compareEmptySpaceSkipTime(ordinary.time, jumpTime) < 0i) {
      cell = getEmptySpaceSkipCellAt(ray, dimensions, jumpTime);
    } else {
      cell = stepEmptySpaceSkipCell(ray, cell, ordinary.time);
    }
  }
  return EmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, limit, 0u);
}
`}export{n as a,t as i,c as n,r as o,a as r,o as s,s as t};