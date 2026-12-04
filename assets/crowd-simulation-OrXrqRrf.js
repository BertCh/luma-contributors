import{t as e}from"./crs-identifier-Dtoa_xyB.js";import{t}from"./wkt-crs-BF9NujhX.js";import{a as n}from"./spatial-frame-DJCrTFVk.js";import{D as r,I as i,M as a,N as o,O as s,_ as c,j as l,v as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,n as p}from"./raster-grid-metadata-DO6MhI3g.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{d as h,n as g}from"./construction-snapshot-DoJVhTks.js";import{r as _}from"./raster-band-utils-CSuUYOxG.js";import{r as v}from"./raster-storage-preflight-7PdhsIKy.js";import{p as y,r as b}from"./wgsl-common-BKrfDSni.js";import{o as x,s as S,t as C,u as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as ee}from"./gpu-grid-index-_DhdjU3a.js";import{r as T}from"./analysis-validation-error-CvcPbFHS.js";import{t as E}from"./raster-band-CkYV6eRc.js";import{t as D}from"./gpu-raster-grid-Czdi1kaA.js";import{n as O}from"./define-run-CmSjKmXo.js";import{a as k}from"./pointer-overlay-BrluZLp7.js";import{on as A,sn as j}from"./entry-preview-BpX85BBF.js";var te=`crowd-simulation`,M=65535,ne=1048576,N=4096,P=4194304,F=.5,I=1024,L=2**-12,R=2**20,z=2**-60,re=2**45,ie=2**23-1,B={originX:0,originY:1,columnStep:2,rowStep:3,timeStep:4,freeSpeed:5,relaxationTime:6,interactionRadius:7,avoidanceStrength:8,jamDensity:9,arrivalTolerance:10};function ae(e,t,n){c(e,`navigation.count`,t,1,16),s(e,`navigation.count * grid cell count`,t*n,P)}function oe(e,t){let n=te,[r,i,a,o]=se(n,t),s=Math.abs(a),{timeStep:c,freeSpeed:l,relaxationTime:u=c,interactionRadius:f=s,avoidanceStrength:p=l,jamDensity:m=4/(s*s),arrivalTolerance:h=s/4}=e;d(n,`timeStep`,c,L,R),d(n,`freeSpeed`,l,0,R),d(n,`relaxationTime`,u,L,R),d(n,`interactionRadius`,f,0,s),d(n,`avoidanceStrength`,p,0,R),d(n,`jamDensity`,m,z,re),d(n,`arrivalTolerance`,h,0,s);let g=Math.fround(Math.fround(Math.fround(l)/s)*Math.fround(c));return T(n,g<=F,`freeSpeed * timeStep / cellSize must be <= ${F} in float32`),Float32Array.of(r,i,a,o,c,l,u,f,p,m,h)}function se(e,t){T(e,t!=null,`grid must supply raster metadata`),T(e,Array.isArray(t.affine),`grid.affine must contain six finite values`);let n=f(e,t);c(e,`grid.width`,t.width,1,N),c(e,`grid.height`,t.height,1,N),c(e,`grid cell count`,n,1,ne),T(e,t.pixelInterpretation===`area`||t.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let[r,i,a,o,s,l]=t.affine;T(e,i===0&&o===0&&Math.abs(r)===Math.abs(s),`grid.affine must describe an axis-aligned square grid`),d(e,`grid.affine cell size`,Math.abs(r),L,R);let u=Math.fround(r),p=Math.fround(s),m=t.pixelInterpretation===`point`?-.5:0,h=Math.fround(a+m*r),g=Math.fround(l+m*s),_=Math.fround(h/u),v=Math.fround(g/p);return T(e,Math.max(Math.abs(_),Math.abs(Math.fround(_+t.width)),Math.abs(v),Math.abs(Math.fround(v+t.height)))<=ie,`grid.affine corners must be within ${ie} cell widths of the coordinate origin`),[h,g,u,p]}function ce(n,r,i){let a=i?.crs===void 0?void 0:e(i.crs);T(n,!V(a),`spatialContext.frame.crs must identify planar linear coordinates`);let o=r.coordinateReferenceSystem;if(!o)return;let{authority:s,wellKnownText:c,projectionJson:l}=o,u=`grid.coordinateReferenceSystem`,d;if(c!==void 0)try{d=t(c).root}catch{T(n,!1,`${u}.wellKnownText must contain valid CRS syntax`)}let f=d?.values.find(e=>e.type===`node`&&[`AUTHORITY`,`ID`].includes(e.keyword)),[p,m]=f?.type===`node`?f.values:[],h=l?.id,g=l?.coordinate_system,_=[s===void 0?void 0:e(s),le(p?.type===`string`?p.value:void 0,m?.type===`string`||m?.type===`number`?m.value:void 0),le(h?.authority,h?.code)].filter(e=>e!==void 0);T(n,_.every(e=>!V(e))&&(!d||[`PROJCS`,`PROJCRS`,`PROJECTEDCRS`,`LOCAL_CS`,`ENGCRS`,`ENGINEERINGCRS`].includes(d.keyword)&&!d.values.some(e=>e.type===`node`&&(e.keyword===`ANGLEUNIT`||e.keyword===`AXIS`&&e.values.some(e=>e.type===`node`&&e.keyword===`ANGLEUNIT`))))&&(!l||[`ProjectedCRS`,`EngineeringCRS`].includes(String(l.type)))&&g?.subtype!==`ellipsoidal`&&!(Array.isArray(g?.axis)&&g.axis.some(e=>ue(e?.unit))),`${u} must describe planar linear coordinates`);let[v]=_;T(n,_.every(e=>e===v),`${u} authority identifiers must agree`),T(n,v===void 0||a===void 0||v===a,`${u} authority must match spatialContext.frame.crs`)}function le(t,n){return typeof t==`string`&&(typeof n==`string`||typeof n==`number`)?e(`${t}:${n}`):void 0}function ue(e){return typeof e==`string`?/^(degree|radian|grad|gon)s?$/i.test(e):typeof e==`object`&&!!e&&`type`in e&&e.type===`AngularUnit`}function V(e){return e!==void 0&&(n(e)?.degreesPerUnit!==void 0||[`EPSG:4258`,`EPSG:4267`,`EPSG:4269`,`EPSG:4979`,`OGC:CRS83`,`OGC:CRS27`,`OGC:CRS84h`].includes(e))}var H=7;function U(e){return e>1?8:H}function de(e,t){return`
const GRID_WIDTH: u32 = ${e}u;
const GRID_HEIGHT: u32 = ${t}u;

fn inBounds(position: vec2f) -> bool {
  return all(position >= vec2f(0.0)) &&
    all(position < vec2f(f32(GRID_WIDTH), f32(GRID_HEIGHT)));
}

fn cellInBounds(cell: vec2i) -> bool {
  return all(cell >= vec2i(0)) && all(cell < vec2i(i32(GRID_WIDTH), i32(GRID_HEIGHT)));
}

fn rasterIndex(cell: vec2i) -> u32 {
  return u32(cell.y) * GRID_WIDTH + u32(cell.x);
}`}function fe(e){let t=e>1?`const AGENT_DESTINATION_SLOT: u32 = ${H}u;\n`:``;return`
const AGENT_STATE_STRIDE: u32 = ${U(e)}u;
${t}const INVALID_AGENT: f32 = 0.0;
const MOVING_AGENT: f32 = 1.0;
const ARRIVED_AGENT: f32 = 2.0;
`}var W=`
const PARAMETERS_VALID: u32 = 0u;
const INVALID_COUNT: u32 = 1u;
const ARRIVAL_COUNT: u32 = 2u;
const UNRESOLVED_COUNT: u32 = 3u;
const CANDIDATE_OVERFLOW: u32 = 4u;
const LIVE_COUNT: u32 = 5u;
const STEP_COUNT: u32 = 6u;
`,G=`
fn rasterOrigin() -> vec2f {
  return vec2f(controls[controlsOffset + ${B.originX}u],
    controls[controlsOffset + ${B.originY}u]);
}

fn signedCellSize() -> vec2f {
  return vec2f(controls[controlsOffset + ${B.columnStep}u],
    controls[controlsOffset + ${B.rowStep}u]);
}

fn toLattice(position: vec2f) -> vec2f {
  return (position - rasterOrigin()) / signedCellSize();
}

fn toWorld(position: vec2f) -> vec2f {
  return fma(position, signedCellSize(), rasterOrigin());
}
`,K=`
${G}

struct CrowdControls {
  timeStep: f32,
  freeSpeed: f32,
  relaxationTime: f32,
  interactionRadius: f32,
  avoidanceStrength: f32,
  jamDensity: f32,
  arrivalTolerance: f32,
}

fn readControls() -> CrowdControls {
  return CrowdControls(
    controls[controlsOffset + ${B.timeStep}u],
    controls[controlsOffset + ${B.freeSpeed}u],
    controls[controlsOffset + ${B.relaxationTime}u],
    controls[controlsOffset + ${B.interactionRadius}u],
    controls[controlsOffset + ${B.avoidanceStrength}u],
    controls[controlsOffset + ${B.jamDensity}u],
    controls[controlsOffset + ${B.arrivalTolerance}u]);
}
`,pe=`
${y}
${K}

fn inRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

override EXPECTED_ORIGIN_X: f32;
override EXPECTED_ORIGIN_Y: f32;
override EXPECTED_COLUMN_STEP: f32;
override EXPECTED_ROW_STEP: f32;

fn validControls() -> bool {
  let minimumScale = ${w(L)};
  let maximumScale = ${w(R)};
  let axes = signedCellSize();
  let spacing = abs(axes.x);
  let origin = rasterOrigin();
  if (!isFiniteValue(origin.x) || !isFiniteValue(origin.y) ||
      !isFiniteValue(axes.x) || !isFiniteValue(axes.y) ||
      any(origin != vec2f(EXPECTED_ORIGIN_X, EXPECTED_ORIGIN_Y)) ||
      any(axes != vec2f(EXPECTED_COLUMN_STEP, EXPECTED_ROW_STEP))) {
    return false;
  }
  let settings = readControls();
  return inRange(settings.timeStep, minimumScale, maximumScale) &&
    inRange(settings.freeSpeed, 0.0, maximumScale) &&
    inRange(settings.relaxationTime, minimumScale, maximumScale) &&
    inRange(settings.interactionRadius, 0.0, spacing) &&
    inRange(settings.avoidanceStrength, 0.0, maximumScale) &&
    inRange(settings.jamDensity, ${w(z)},
      ${w(re)}) &&
    inRange(settings.arrivalTolerance, 0.0, spacing) &&
    (settings.freeSpeed / spacing) * settings.timeStep <=
      ${w(F)};
}
`;function me(e,t){let n=e>1;return`
${n?`
const DESTINATION_FIELD_CELL_COUNT: u32 = ${t}u;
// Each invocation selects its field before any lookup by steering or swept wall checks.
var<private> destinationFieldOffset: u32;
`:``}fn cellCost(cell: vec2i) -> f32 {
  if (!cellInBounds(cell)) {
    return -1.0;
  }
  return field[fieldOffset + ${n?`destinationFieldOffset + `:``}rasterIndex(cell)];
}
`}var he=`
fn getDirection(displacement: vec2f) -> vec2f {
  let greatest = max(abs(displacement.x), abs(displacement.y));
  if (greatest == 0.0) {
    return vec2f(0.0);
  }
  return normalize(displacement / greatest);
}

fn capSpeed(velocity: vec2f, maximumSpeed: f32) -> vec2f {
  let greatest = max(abs(velocity.x), abs(velocity.y));
  if (greatest == 0.0) {
    return vec2f(0.0);
  }
  let scaled = velocity / greatest;
  // Leave a few float32 ulps for norm and component rounding at the cap.
  let maximumComponent = (maximumSpeed / length(scaled)) * 0.99999976;
  if (greatest > maximumComponent) {
    return scaled * maximumComponent;
  }
  return velocity;
}
`,ge=`
const MAXIMUM_NEIGHBORS_PER_CELL: u32 = 32u;

fn downhillComponent(cost: f32, minusCost: f32, plusCost: f32) -> f32 {
  let minusFall = select(0.0, max(0.0, cost - minusCost), minusCost >= 0.0);
  let plusFall = select(0.0, max(0.0, cost - plusCost), plusCost >= 0.0);
  return select(-minusFall, plusFall, plusFall > minusFall);
}

fn getSteering(position: vec2f, goal: vec2f, cell: vec2i) -> vec2f {
  if (all(cell == vec2i(floor(goal)))) {
    return getDirection(goal - position);
  }
  let center = cellCost(cell);
  return getDirection(vec2f(
    downhillComponent(center, cellCost(cell - vec2i(1, 0)), cellCost(cell + vec2i(1, 0))),
    downhillComponent(center, cellCost(cell - vec2i(0, 1)), cellCost(cell + vec2i(0, 1)))));
}

fn getRepulsion(agent: u32, position: vec2f, cell: vec2i, radius: f32) -> vec2f {
  if (radius <= 0.0) {
    return vec2f(0.0);
  }
  var correction = vec2f(0.0);
  for (var rowDelta = -1; rowDelta <= 1; rowDelta += 1) {
    for (var columnDelta = -1; columnDelta <= 1; columnDelta += 1) {
      let neighborCell = cell + vec2i(columnDelta, rowDelta);
      if (!cellInBounds(neighborCell)) {
        continue;
      }
      let bucket = rasterIndex(neighborCell);
      let start = offsets[offsetsOffset + bucket];
      let available = offsets[offsetsOffset + bucket + 1u] - start;
      if (available > MAXIMUM_NEIGHBORS_PER_CELL) {
        atomicOr(&diagnostics[diagnosticsOffset + CANDIDATE_OVERFLOW], 1u);
      }
      let inspected = min(available, MAXIMUM_NEIGHBORS_PER_CELL);
      for (var slot = 0u; slot < MAXIMUM_NEIGHBORS_PER_CELL; slot += 1u) {
        if (slot >= inspected) {
          break;
        }
        let neighbor = sortedRows[sortedRowsOffset + start + slot];
        if (neighbor == agent) {
          continue;
        }
        let base = agentsInOffset + neighbor * AGENT_STATE_STRIDE;
        let separation = position - toLattice(vec2f(agentsIn[base], agentsIn[base + 1u]));
        let distance = length(separation);
        if (distance < radius) {
          // Give coincident pairs opposite deterministic directions, without dividing by zero.
          var direction = vec2f(select(1.0, -1.0, agent < neighbor), 0.0);
          if (distance > 0.0) {
            direction = separation / distance;
          }
          correction += direction * (1.0 - distance / radius);
        }
      }
    }
  }
  return correction;
}

struct WallContact {
  fraction: f32,
  blocked: vec2<bool>,
}

// A half-cell move crosses at most one face on each axis. Visit crossings in time order.
// A simultaneous crossing also requires both incident side cells to be open.
fn firstWallContact(start: vec2f, end: vec2f) -> WallContact {
  let startCell = vec2i(floor(start));
  let endCell = vec2i(floor(end));
  let difference = endCell - startCell;
  if (any(abs(difference) > vec2i(1))) {
    // A world float32 round trip can coarsen the proposed displacement near the precision limit.
    return WallContact(0.0, vec2<bool>(true));
  }
  let displacement = end - start;
  var columnTime = 2.0;
  var rowTime = 2.0;
  if (difference.x != 0) {
    let edge = f32(max(startCell.x, endCell.x));
    columnTime = clamp((edge - start.x) / displacement.x, 0.0, 1.0);
  }
  if (difference.y != 0) {
    let edge = f32(max(startCell.y, endCell.y));
    rowTime = clamp((edge - start.y) / displacement.y, 0.0, 1.0);
  }
  if (columnTime < rowTime) {
    if (cellCost(vec2i(endCell.x, startCell.y)) < 0.0) {
      return WallContact(columnTime, vec2<bool>(true, false));
    }
    if (rowTime <= 1.0 && cellCost(endCell) < 0.0) {
      return WallContact(rowTime, vec2<bool>(false, true));
    }
  } else if (rowTime < columnTime) {
    if (cellCost(vec2i(startCell.x, endCell.y)) < 0.0) {
      return WallContact(rowTime, vec2<bool>(false, true));
    }
    if (columnTime <= 1.0 && cellCost(endCell) < 0.0) {
      return WallContact(columnTime, vec2<bool>(true, false));
    }
  } else if (columnTime <= 1.0) {
    let blocked = vec2<bool>(
      cellCost(vec2i(endCell.x, startCell.y)) < 0.0,
      cellCost(vec2i(startCell.x, endCell.y)) < 0.0);
    if (any(blocked)) {
      return WallContact(columnTime, blocked);
    }
    if (cellCost(endCell) < 0.0) {
      let preferColumn = abs(displacement.x) >= abs(displacement.y);
      return WallContact(columnTime, vec2<bool>(!preferColumn, preferColumn));
    }
  }
  return WallContact(1.0, vec2<bool>(false));
}

fn reachableWorldPosition(worldStart: vec2f, start: vec2f, end: vec2f) -> vec2f {
  if (all(start == end)) {
    return worldStart;
  }
  let candidate = toWorld(end);
  if (!any(firstWallContact(start, toLattice(candidate)).blocked)) {
    return candidate;
  }
  // A rounded endpoint on a closed face is outside the open prefix. Search that prefix
  // at a fixed subcell resolution, retaining only a representable, reachable point.
  var lower = 0.0;
  var upper = 1.0;
  var best = worldStart;
  for (var refinement = 0u; refinement < 20u; refinement += 1u) {
    let middle = (lower + upper) * 0.5;
    let midpoint = toWorld(mix(start, end, middle));
    if (any(firstWallContact(start, toLattice(midpoint)).blocked)) {
      upper = middle;
    } else {
      lower = middle;
      best = midpoint;
    }
  }
  return best;
}

fn closestPointOnMove(position: vec2f, next: vec2f, goal: vec2f) -> vec2f {
  let displacement = next - position;
  let lengthSquared = dot(displacement, displacement);
  if (lengthSquared == 0.0) {
    return position;
  }
  let fraction = clamp(dot(goal - position, displacement) / lengthSquared, 0.0, 1.0);
  return position + fraction * displacement;
}

struct MotionLeg {
  position: vec2f,
  blocked: vec2<bool>,
  arrived: bool,
}

fn moveLeg(worldStart: vec2f, proposed: vec2f, goal: vec2f, tolerance: f32) -> MotionLeg {
  let start = toLattice(worldStart);
  let contact = firstWallContact(start, proposed);
  let prefix = start + contact.fraction * (proposed - start);
  let closest = closestPointOnMove(start, prefix, goal);
  if (length(closest - goal) <= tolerance) {
    let arrival = reachableWorldPosition(worldStart, start, closest);
    if (length(toLattice(arrival) - goal) <= tolerance) {
      return MotionLeg(arrival, contact.blocked, true);
    }
  }
  let position = reachableWorldPosition(worldStart, start, prefix);
  return MotionLeg(position, contact.blocked, length(toLattice(position) - goal) <= tolerance);
}

fn advanceAgent(agent: u32, inputBase: u32, outputBase: u32) {
  let worldPosition = vec2f(agentsIn[inputBase], agentsIn[inputBase + 1u]);
  let velocity = vec2f(agentsIn[inputBase + 2u], agentsIn[inputBase + 3u]);
  let goal = vec2f(agentsIn[inputBase + 4u], agentsIn[inputBase + 5u]);
  let mode = agentsIn[inputBase + 6u];
  var next = worldPosition;
  var nextVelocity = velocity;
  var nextMode = mode;
  if (mode == MOVING_AGENT) {
    let settings = readControls();
    let axes = signedCellSize();
    let cellSize = abs(axes.x);
    let position = toLattice(worldPosition);
    let cell = vec2i(floor(position));
    let bucket = rasterIndex(cell);
    // Counts are integer occupancy (unit fixed point), using all live rows, including this agent.
    let occupancy = offsets[offsetsOffset + bucket + 1u] - offsets[offsetsOffset + bucket];
    let density = f32(occupancy) / (cellSize * cellSize);
    let walkingSpeed = settings.freeSpeed * max(0.0, 1.0 - density / settings.jamDensity);
    var correction = vec2f(0.0);
    if (settings.avoidanceStrength > 0.0) {
      correction = getRepulsion(agent, position, cell, settings.interactionRadius / cellSize);
    }
    let desired = (getSteering(position, goal, cell) * walkingSpeed +
      correction * settings.avoidanceStrength) * sign(axes);
    let blend = min(1.0, settings.timeStep / settings.relaxationTime);
    let adapted = capSpeed(mix(velocity, desired, blend), settings.freeSpeed);
    let displacement = (adapted / axes) * settings.timeStep;
    let proposed = position + displacement;
    let tolerance = settings.arrivalTolerance / cellSize;
    var leg = moveLeg(worldPosition, proposed, goal, tolerance);
    var blocked = leg.blocked;
    if (any(blocked) && !all(blocked) && !leg.arrived) {
      let slideStart = toLattice(leg.position);
      let direction = sign(displacement);
      let forward = direction * max(vec2f(0.0), direction * (proposed - slideStart));
      let slideEnd = slideStart + select(forward, vec2f(0.0), blocked);
      leg = moveLeg(leg.position, slideEnd, goal, tolerance);
      blocked = vec2<bool>(blocked.x || leg.blocked.x, blocked.y || leg.blocked.y);
    }
    next = leg.position;
    if (leg.arrived) {
      nextVelocity = vec2f(0.0);
      nextMode = ARRIVED_AGENT;
      atomicSub(&diagnostics[diagnosticsOffset + LIVE_COUNT], 1u);
    } else {
      nextVelocity = select(adapted, vec2f(0.0), blocked);
    }
  }
  agentsOut[outputBase] = next.x;
  agentsOut[outputBase + 1u] = next.y;
  agentsOut[outputBase + 2u] = nextVelocity.x;
  agentsOut[outputBase + 3u] = nextVelocity.y;
  agentsOut[outputBase + 4u] = goal.x;
  agentsOut[outputBase + 5u] = goal.y;
  agentsOut[outputBase + 6u] = nextMode;
}
`,q=`GPUCrowdSimulation`;function _e(e,t,n,r){let{grid:i,positions:a,velocities:o,goals:s,navigation:c,destinations:l,passability:u,parameters:d,output:f}=n,{width:p,height:m}=i,g=p*m,_=l?.count??1,v=_>1,w=v?`cellIndex`:`index`,E=g*_,D=U(_),O=fe(_),k=me(_,g),A=a.length,j=A>0&&n.maximumSteps>0,te=h(e,`${t}-field`,`float32`,E),M=h(e,`${t}-occupancy`,`uint32`,g),ne=h(e,`${t}-diagnostics`,`uint32`,7),N={name:`controls`,view:d,type:`f32`,access:`read`},P={name:`field`,view:te,type:`f32`,access:`read`},F={name:`diagnostics`,view:ne,type:`u32`,access:`read`},I={...F,type:`atomic<u32>`,access:`read_write`},L=de(p,m),R=[{name:`costs`,view:c.values,type:`f32`,access:`read`},{name:`openCells`,view:u.storage.values,type:`u32`,access:`read`},{...P,access:`read_write`}];c.validity&&R.push({name:`costValidity`,view:c.validity,type:`u32`,access:`read`}),u.validity&&R.push({name:`wallValidity`,view:u.validity,type:`u32`,access:`read`});let z=[S(e,{id:`${t}-begin`,operation:q,variant:`begin`,bindings:[N,{...F,access:`read_write`}],invocationCount:1,declarations:`${W}${pe}`,constants:{EXPECTED_ORIGIN_X:r[0],EXPECTED_ORIGIN_Y:r[1],EXPECTED_COLUMN_STEP:r[2],EXPECTED_ROW_STEP:r[3]},body:`
  let valid = validControls();
  diagnostics[diagnosticsOffset + PARAMETERS_VALID] = select(0u, 1u, valid);
  diagnostics[diagnosticsOffset + INVALID_COUNT] = 0u;
  diagnostics[diagnosticsOffset + ARRIVAL_COUNT] = 0u;
  diagnostics[diagnosticsOffset + UNRESOLVED_COUNT] = 0u;
  diagnostics[diagnosticsOffset + CANDIDATE_OVERFLOW] = 0u;
  diagnostics[diagnosticsOffset + LIVE_COUNT] = 0u;
  diagnostics[diagnosticsOffset + STEP_COUNT] = 0u;
  `}),S(e,{id:`${t}-field`,operation:q,variant:`field`,bindings:R,invocationCount:E,declarations:y,body:`
  let cost = costs[costsOffset + index];
  ${v?`let cellIndex = index % ${g}u;`:``}
  let isOpen = openCells[openCellsOffset + ${w}] != 0u &&
    ${c.validity?`costValidity[costValidityOffset + index] != 0u &&`:``}
    ${u.validity?`wallValidity[wallValidityOffset + ${w}] != 0u &&`:``}
    isFiniteValue(cost) && cost >= 0.0;
  field[fieldOffset + index] = select(-1.0, cost, isOpen);
  `}),C(e,{id:`${t}-clear-occupancy`,operation:q,view:M,type:`u32`,value:`0u`})];if(A>0){let r=h(e,`${t}-agent-a`,`float32`,A*D),i=j?h(e,`${t}-agent-b`,`float32`,A*D):void 0;if(z.push(S(e,{id:`${t}-initial-agents`,operation:q,variant:`initial-agents`,bindings:[{name:`positions`,view:a,type:`f32`,access:`read`},{name:`velocities`,view:o,type:`f32`,access:`read`},{name:`goals`,view:s,type:`f32`,access:`read`},{name:`agents`,view:r,type:`f32`,access:`read_write`},N,P,I,...l?[{name:`destinationRows`,view:l.agentDestinationRows,type:`u32`,access:`read`}]:[]],invocationCount:A,declarations:`
${L}${O}${W}${k}
${K}${he}${y}
`,body:`
  var position = vec2f(0.0);
  var velocity = vec2f(0.0);
  var goal = vec2f(0.0);
  var mode = INVALID_AGENT;
  ${l?`let destinationRow = destinationRows[destinationRowsOffset + index];`:``}
  if (atomicLoad(&diagnostics[diagnosticsOffset + PARAMETERS_VALID]) != 0u${l?` && destinationRow < ${_}u`:``}) {
    ${v?`destinationFieldOffset = destinationRow * DESTINATION_FIELD_CELL_COUNT;`:``}
    let row = index * 2u;
    let worldPosition = vec2f(positions[positionsOffset + row], positions[positionsOffset + row + 1u]);
    let worldGoal = vec2f(goals[goalsOffset + row], goals[goalsOffset + row + 1u]);
    let worldVelocity = vec2f(velocities[velocitiesOffset + row], velocities[velocitiesOffset + row + 1u]);
    if (isFiniteValue(worldPosition.x) && isFiniteValue(worldPosition.y) &&
        isFiniteValue(worldGoal.x) && isFiniteValue(worldGoal.y) &&
        isFiniteValue(worldVelocity.x) && isFiniteValue(worldVelocity.y)) {
      let initial = toLattice(worldPosition);
      let destination = toLattice(worldGoal);
      if (inBounds(initial) && inBounds(destination) &&
          cellCost(vec2i(floor(initial))) >= 0.0 && cellCost(vec2i(floor(destination))) >= 0.0) {
        let settings = readControls();
        position = worldPosition;
        goal = destination;
        mode = ARRIVED_AGENT;
        if (length(initial - destination) > settings.arrivalTolerance / abs(signedCellSize().x)) {
          mode = MOVING_AGENT;
          velocity = capSpeed(worldVelocity, settings.freeSpeed);
          atomicAdd(&diagnostics[diagnosticsOffset + LIVE_COUNT], 1u);
        }
      }
    }
  }
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  agents[base] = position.x;
  agents[base + 1u] = position.y;
  agents[base + 2u] = velocity.x;
  agents[base + 3u] = velocity.y;
  agents[base + 4u] = goal.x;
  agents[base + 5u] = goal.y;
  agents[base + 6u] = mode;
  ${v?`agents[base + AGENT_DESTINATION_SLOT] = f32(select(0u, destinationRow, mode != INVALID_AGENT));`:``}
  `})),i){let a=h(e,`${t}-grid-positions`,`float32x2`,A),o=h(e,`${t}-grid-offsets`,`uint32`,g+1),s=h(e,`${t}-grid-ids`,`uint32`,A),c=h(e,`${t}-grid-count`,`uint32`,1),l=h(e,`${t}-grid-overflow`,`uint32`,1),u=h(e,`${t}-ordered-neighbors`,`uint32`,A);for(let d=0;d<n.maximumSteps;++d){let n=`${t}-step-${d}`,f=new ee({id:`${n}-grid`,positions:a,gridSize:[p,m],bounds:[0,0,p,m],cellOffsets:o,objectIds:s,count:c,overflow:l}).getCommandNodes(e).map(n=>{let r=n.workload?.maximumWorkgroupCount;return T(t,n.type===`compute`&&n.condition===void 0&&n.workload?.commandCount===1&&r!=null&&Number.isInteger(r)&&r>=1&&r<=e.device.limits.maxComputeWorkgroupsPerDimension,`grid step requires a one-dimensional dispatch count for ${n.id}`),{node:n,shape:[r*2,2]}}),h=x(e,{id:`${n}-gate`,operation:q,shapes:[[A],...f.map(({shape:e})=>e)]});z.push(S(e,{id:`${n}-gate-update`,operation:q,variant:`step-gate`,bindings:[{...F,access:`read_write`},h.binding],invocationCount:1,declarations:W,body:`
  let runStep = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u &&
    diagnostics[diagnosticsOffset + LIVE_COUNT] != 0u;
  ${h.armWGSL}
  if (runStep) {
    diagnostics[diagnosticsOffset + STEP_COUNT] += 1u;
  } else {
    ${h.disarmWGSL}
  }
  `})),z.push(S(e,{id:`${n}-index-positions`,operation:q,variant:`index-positions`,bindings:[{name:`agents`,view:r,type:`f32`,access:`read`},{name:`gridPositions`,view:a,type:`f32`,access:`read_write`},{name:`sortedRows`,view:u,type:`u32`,access:`read_write`},N],invocationCount:A,...h.getGate(0),declarations:`${O}${G}`,body:`
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  var position = vec2f(-1.0);
  if (agents[base + 6u] == MOVING_AGENT) {
    // Bin exact raster membership through the cell center, away from grid-index roundoff at edges.
    position = floor(toLattice(vec2f(agents[base], agents[base + 1u]))) + vec2f(0.5);
  }
  gridPositions[gridPositionsOffset + index * 2u] = position.x;
  gridPositions[gridPositionsOffset + index * 2u + 1u] = position.y;
  sortedRows[sortedRowsOffset + index] = 0xffffffffu;
  `}));for(let[e,{node:t}]of f.entries()){let n=h.getGate(e+1);z.push({...t,condition:n.condition,resources:[...t.resources??[],...n.extraResources]})}z.push(S(e,{id:`${n}-order-neighbors`,operation:q,variant:`order-neighbors`,bindings:[{name:`objectIds`,view:s,type:`u32`,access:`read`},{name:`indexCount`,view:c,type:`u32`,access:`read`},{name:`gridPositions`,view:a,type:`f32`,access:`read`},{name:`offsets`,view:o,type:`u32`,access:`read`},{name:`sortedRows`,view:u,type:`atomic<u32>`,access:`read_write`}],invocationCount:A,...h.getGate(0),declarations:`${L}
const CAPACITY: u32 = 32u;`,body:`
  if (index >= indexCount[indexCountOffset]) {
    return;
  }
  var row = objectIds[objectIdsOffset + index];
  let positionRow = gridPositionsOffset + row * 2u;
  // Indexed positions sit at nonnegative cell centers. Truncation recovers the cell.
  let cellCenter = vec2f(gridPositions[positionRow], gridPositions[positionRow + 1u]);
  let bucket = rasterIndex(vec2i(cellCenter));
  let firstSlot = offsets[offsetsOffset + bucket];
  let available = offsets[offsetsOffset + bucket + 1u] - firstSlot;
  // Each slot retains the minimum row it received. Only the larger row proceeds to the
  // next slot, so the first min(available, CAPACITY) rows are stable under any interleaving.
  for (var slot = 0u; slot < CAPACITY; slot += 1u) {
    if (slot >= available || row == 0xffffffffu) {
      break;
    }
    let previous = atomicMin(&sortedRows[sortedRowsOffset + firstSlot + slot], row);
    row = max(row, previous);
  }
  `}),S(e,{id:`${n}-advance`,operation:q,variant:`advance`,bindings:[{name:`agentsIn`,view:r,type:`f32`,access:`read`},{name:`agentsOut`,view:i,type:`f32`,access:`read_write`},{name:`offsets`,view:o,type:`u32`,access:`read`},{name:`sortedRows`,view:u,type:`u32`,access:`read`},P,N,I],invocationCount:A,...h.getGate(0),declarations:`
${L}${O}${W}${k}
${K}${he}${ge}
`,body:`
  let row = index * AGENT_STATE_STRIDE;
  ${v?`
  // Initialization wrote only valid destination rows (exactly representable in float32).
  let destinationRow = u32(agentsIn[agentsInOffset + row + AGENT_DESTINATION_SLOT]);
  destinationFieldOffset = destinationRow * DESTINATION_FIELD_CELL_COUNT;
  `:``}
  advanceAgent(index, agentsInOffset + row, agentsOutOffset + row);
  ${v?`agentsOut[agentsOutOffset + row + AGENT_DESTINATION_SLOT] = f32(destinationRow);`:``}
  `}),S(e,{id:`${n}-commit`,operation:q,variant:`commit-agents`,bindings:[{name:`nextAgents`,view:i,type:`f32`,access:`read`},{name:`agents`,view:r,type:`f32`,access:`read_write`}],invocationCount:A,...h.getGate(0),declarations:O,body:`
  let row = index * AGENT_STATE_STRIDE;
  for (var component = 0u; component < AGENT_STATE_STRIDE; component += 1u) {
    agents[agentsOffset + row + component] = nextAgents[nextAgentsOffset + row + component];
  }
  `}))}}let c={name:`agents`,view:r,type:`f32`,access:`read`};z.push(S(e,{id:`${t}-count`,operation:q,variant:`count`,bindings:[c,I,N,{name:`occupancy`,view:M,type:`atomic<u32>`,access:`read_write`}],invocationCount:A,declarations:`${L}${O}${W}${G}`,body:`
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  let mode = agents[base + 6u];
  if (mode == MOVING_AGENT) {
    let cell = vec2i(floor(toLattice(vec2f(agents[base], agents[base + 1u]))));
    atomicAdd(&occupancy[occupancyOffset + rasterIndex(cell)], 1u);
    atomicAdd(&diagnostics[diagnosticsOffset + UNRESOLVED_COUNT], 1u);
  } else if (mode == ARRIVED_AGENT) {
    atomicAdd(&diagnostics[diagnosticsOffset + ARRIVAL_COUNT], 1u);
  } else {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
  }
  `}),S(e,{id:`${t}-agents`,operation:q,variant:`publish-agents`,bindings:[c,{name:`positions`,view:f.positions,type:`f32`,access:`read_write`},{name:`velocities`,view:f.velocities,type:`f32`,access:`read_write`},{name:`validity`,view:f.validity,type:`u32`,access:`read_write`},{name:`arrived`,view:f.arrived,type:`u32`,access:`read_write`}],invocationCount:A,declarations:`${O}${b}`,body:`
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  let mode = agents[base + 6u];
  var position = vec2f(getNaN());
  var velocity = vec2f(getNaN());
  if (mode != INVALID_AGENT) {
    position = vec2f(agents[base], agents[base + 1u]);
    velocity = vec2f(agents[base + 2u], agents[base + 3u]);
  }
  let row = index * 2u;
  positions[positionsOffset + row] = position.x;
  positions[positionsOffset + row + 1u] = position.y;
  velocities[velocitiesOffset + row] = velocity.x;
  velocities[velocitiesOffset + row + 1u] = velocity.y;
  validity[validityOffset + index] = select(0u, 1u, mode != INVALID_AGENT);
  arrived[arrivedOffset + index] = select(0u, 1u, mode == ARRIVED_AGENT);
  `}))}return z.push(S(e,{id:`${t}-density`,operation:q,variant:`publish-density`,bindings:[N,P,F,{name:`occupancy`,view:M,type:`u32`,access:`read`},{name:`density`,view:f.density.values,type:`f32`,access:`read_write`},{name:`validity`,view:f.density.validity,type:`u32`,access:`read_write`}],invocationCount:g,declarations:`${G}${W}${b}`,body:`
  var value = getNaN();
  ${v?`
  var openForAnyDestination = false;
  for (var destinationRow = 0u; destinationRow < ${_}u; destinationRow += 1u) {
    if (field[fieldOffset + destinationRow * ${g}u + index] >= 0.0) {
      openForAnyDestination = true;
      break;
    }
  }
  `:``}
  let valid = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u &&
    ${v?`openForAnyDestination`:`field[fieldOffset + index] >= 0.0`};
  if (valid) {
    let spacing = abs(signedCellSize().x);
    value = f32(occupancy[occupancyOffset + index]) / (spacing * spacing);
  }
  density[densityOffset + index] = value;
  validity[validityOffset + index] = select(0u, 1u, valid);
  `}),S(e,{id:`${t}-status`,operation:q,variant:`publish-status`,bindings:[F,{name:`arrivalCount`,view:f.arrivalCount,type:`u32`,access:`read_write`},{name:`stepCount`,view:f.status.stepCount,type:`u32`,access:`read_write`},{name:`invalidCount`,view:f.status.invalidCount,type:`u32`,access:`read_write`},{name:`unresolvedCount`,view:f.status.unresolvedCount,type:`u32`,access:`read_write`},{name:`candidateOverflow`,view:f.status.candidateOverflow,type:`u32`,access:`read_write`},{name:`complete`,view:f.status.complete,type:`u32`,access:`read_write`},{name:`approximation`,view:f.status.approximation,type:`u32`,access:`read_write`}],invocationCount:1,declarations:W,body:`
  let valid = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u;
  let invalid = diagnostics[diagnosticsOffset + INVALID_COUNT];
  let overflow = diagnostics[diagnosticsOffset + CANDIDATE_OVERFLOW];
  arrivalCount[arrivalCountOffset] = diagnostics[diagnosticsOffset + ARRIVAL_COUNT];
  stepCount[stepCountOffset] = diagnostics[diagnosticsOffset + STEP_COUNT];
  invalidCount[invalidCountOffset] = invalid;
  unresolvedCount[unresolvedCountOffset] = diagnostics[diagnosticsOffset + UNRESOLVED_COUNT];
  candidateOverflow[candidateOverflowOffset] = overflow;
  complete[completeOffset] = select(0u, 1u, valid && invalid == 0u && overflow == 0u);
  approximation[approximationOffset] = select(0u, 1u, valid);
  `})),z}var J=[`stepCount`,`invalidCount`,`unresolvedCount`,`candidateOverflow`,`complete`,`approximation`],ve=class{id;estimatedCommandNodeCount;props;affine;constructor(e){let t=g(e,[`id`,`grid`,`cellSizeMode`,`spatialContext`,`positions`,`velocities`,`goals`,`navigation`,`passability`,`parameters`,`maximumSteps`,`output`]),n=t.id??`crowd-simulation`;this.id=n;let{grid:r,affine:a}=be(n,t.grid);ce(n,r,xe(n,t).frame),this.affine=a;let{positions:o,velocities:s,goals:c,parameters:d}=t;l(o,[`float32x2`],`${n} positions`,n);let f=o.length;Se(n,f),X(n,`velocities`,s,`float32x2`,f),X(n,`goals`,c,`float32x2`,f),X(n,`parameters`,d,`float32`,11);let p=r.width*r.height,m=t.navigation,h,_;if(m&&typeof m==`object`&&`kind`in m){let e=ye(n,m,p),t=p*e.count;X(n,`navigation.agentDestinationRows`,e.agentDestinationRows,`uint32`,f),X(n,`navigation.values`,e.values,`float32`,t),e.validity!==void 0&&X(n,`navigation.validity`,e.validity,`uint32`,t),h={values:e.values,validity:e.validity},_={count:e.count,agentDestinationRows:e.agentDestinationRows}}else{let e=Y(n,`navigation`,m,`float32`,p);h={values:e.storage.values,validity:e.validity}}let v=Y(n,`passability`,t.passability,`uint32`,p);T(n,t.output!=null,`output must supply agent, density and status views`);let y=g(t.output,[`positions`,`velocities`,`validity`,`arrived`,`arrivalCount`,`density`,`status`]);T(n,y.density!=null,`output.density must supply values and validity`);let b=g(y.density,[`values`,`validity`]);Ce(n,y.status);let x=g(y.status,J),S={...y,density:b,status:x};X(n,`output.positions`,S.positions,`float32x2`,f),X(n,`output.velocities`,S.velocities,`float32x2`,f),X(n,`output.validity`,S.validity,`uint32`,f),X(n,`output.arrived`,S.arrived,`uint32`,f),X(n,`output.arrivalCount`,S.arrivalCount,`uint32`,1),X(n,`output.density.values`,b.values,`float32`,p),X(n,`output.density.validity`,b.validity,`uint32`,p);for(let e of J)X(n,`output.status.${e}`,x[e],`uint32`,1);this.props={grid:r,positions:o,velocities:s,goals:c,parameters:d,navigation:h,destinations:_,passability:v,output:S,maximumSteps:t.maximumSteps};let C=new Map;for(let e of Te(this.props))C.set(i(e),`an input`);for(let[e,t]of Object.entries(Ee(S))){let r=i(t),a=C.get(r);T(n,a===void 0,`output.${e} must use a distinct buffer from ${a}`),C.set(r,`output.${e}`)}let w=f===0?0:t.maximumSteps;this.estimatedCommandNodeCount=8+w*(I+5),u(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,i=n.positions.length,a=n.grid.width*n.grid.height,o=n.destinations?.count??1,s=[...Te(n),...Object.values(Ee(n.output))];return r(t,e,s),v(e,t,s.filter(e=>e.length>0),{"agent state":i*U(o)*Float32Array.BYTES_PER_ELEMENT,navigation:a*o*Float32Array.BYTES_PER_ELEMENT,occupancy:a*Uint32Array.BYTES_PER_ELEMENT,"grid index offsets":i>0&&n.maximumSteps>0?(a+1)*Uint32Array.BYTES_PER_ELEMENT:0}),_e(e,t,n,this.affine)}};function ye(e,t,n){let r=g(t,[`kind`,`count`,`agentDestinationRows`,`values`,`validity`]);return T(e,r.kind===`destination-stack`,`navigation.kind must be 'destination-stack' for a packed destination stack`),ae(e,r.count,n),r}function be(e,t){T(e,t!=null,`grid must supply raster metadata`);let n=g(t,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);T(e,Array.isArray(n.affine),`grid.affine must contain six finite values`);let r=p(n);return{grid:r,affine:se(e,r)}}function xe(e,t){return c(e,`maximumSteps`,t.maximumSteps,0,16),T(e,(t.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be 'uniform' for planar ground distances`),m(`${e} spatialContext`,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`],measure:`distance`})}function Se(e,t){c(e,`agent count (positions.length)`,t,0,M)}function Ce(e,t){T(e,t!=null,`output.status must supply the six uint32 status scalars`),a(e,t,J,()=>`output.status accepts only ${J.join(`, `)}`)}function we(e,t,n,r){T(e,typeof n.id==`string`&&n.id.length>0,`${t}.id must be nonempty`),T(e,n.format===r,`${t}.format must be ${r}`),T(e,(n.scale??1)===1&&(n.offset??0)===0,`${t} must use identity calibration (scale 1 and offset 0)`),T(e,n.noDataValue===void 0||(r===`float32`?Number.isNaN(n.noDataValue):n.noDataValue===0),`${t}.noDataValue must be absent or ${r===`float32`?`NaN`:`zero`}`)}function Y(e,t,n,r,i){T(e,n!=null,`${t} must supply a ${r} buffer band`);let a=g(n,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);we(e,t,a,r);let o=a.storage&&g(a.storage,[`kind`,`values`]);return T(e,o?.kind===`buffer`,`${t}.storage must use ${r} buffer storage`),X(e,`${t}.storage.values`,o.values,r,i),a.validity!==void 0&&X(e,`${t}.validity`,a.validity,`uint32`,i),{...a,storage:o}}function X(e,t,n,r,i){l(n,[r],`${e} ${t}`,e),o(e,t,n,i)}function Te(e){return[e.positions,e.velocities,e.goals,e.parameters,...e.destinations?[e.destinations.agentDestinationRows]:[],e.navigation.values,...e.navigation.validity?[e.navigation.validity]:[],..._(e.passability)]}function Ee(e){return{positions:e.positions,velocities:e.velocities,validity:e.validity,arrived:e.arrived,arrivalCount:e.arrivalCount,"density.values":e.density.values,"density.validity":e.density.validity,...Object.fromEntries(J.map(t=>[`status.${t}`,e.status[t]]))}}var Z=16,Q=1/Z,$=Z/2,De=1,Oe=k(j,{kind:`pad`,hint:`adjust walking flow`,x:`freeSpeed`,y:`jamDensity`}),ke=O({parameters:j,caption:`Synthetic doorway. Halos show final en-route density, and dot color marks arrivals.`,createInputs({world:e,random:t,pixelRows:n}){let r=Math.max(11,Math.floor(e.width/Q)),i=(e.width-r*Q)/2,a=Math.floor(r/2),o=a+2,s=D({width:r,height:Z,cellSize:Q,origin:[i,e.height]}),c=r*Z,l=new Float32Array(c),u=new Uint32Array(c),d=new Float32Array(2*c);for(let t=0;t<c;t++){let n=t%r,s=Math.floor(t/r);d[2*t]=i+(n+.5)*Q,d[2*t+1]=e.height-(s+.5)*Q,l[t]=Math.abs(n-o)+1.25*Math.abs(s-$),u[t]=Number(n!==a||s===$)}let f=[],p=[],m=$*r+o;for(let e=5;e<=11;e++)for(let n=a-5;n<a;n++){let i=e*r+n,o=e===$||n===a-1?2:1;for(let e=0;e<o;e++)f.push(d[2*i]+(t()-.5)*Q*.7,d[2*i+1]+(t()-.5)*Q*.7),p.push(d[2*m],d[2*m+1])}let h=i+(a+.5)*Q,g=Float32Array.of(h,e.height,h,e.height-$*Q,h,e.height-9*Q,h,0);return{grid:s,navigation:l,passability:u,centers:d,densityRadius:n===void 0?8:.45*n/Z,starts:Float32Array.from(f),goals:Float32Array.from(p),exit:d.slice(2*m,2*m+2),walls:g}},build(e,t){let{grid:n}=t,r=n.width*n.height,i=t.starts.length/2,a=e.upload(`starts`,`float32x2`,t.starts),o=e.allocate(`parameters`,`float32`,11),s=e.allocate(`positions`,`float32x2`,i),c=e.allocate(`arrived`,`uint32`,i),l=e.allocate(`arrival-count`,`uint32`,1),u=e.allocate(`density`,`float32`,r),d=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new ve({grid:n,maximumSteps:16,positions:a.view,velocities:e.allocate(`initial-velocities`,`float32x2`,i).view,goals:e.upload(`goals`,`float32x2`,t.goals).view,navigation:E(e.upload(`cost`,`float32`,t.navigation).view,n,{id:`cost`}),passability:E(e.upload(`open-cells`,`uint32`,t.passability).view,n,{id:`open-cells`}),parameters:o.view,output:{positions:s.view,velocities:e.allocate(`velocities`,`float32x2`,i).view,validity:e.allocate(`agent-validity`,`uint32`,i).view,arrived:c.view,arrivalCount:l.view,density:{values:u.view,validity:e.allocate(`density-validity`,`uint32`,r).view},status:{stepCount:d(`step-count`),invalidCount:d(`invalid-count`),unresolvedCount:d(`unresolved-count`),candidateOverflow:d(`candidate-overflow`),complete:d(`complete`),approximation:d(`approximation`)}}})),{outputs:{starts:a,positions:s,arrived:c,arrivalCount:l,density:u,centers:e.upload(`cell-centers`,`float32x2`,t.centers),exit:e.upload(`exit`,`float32x2`,t.exit),walls:e.upload(`walls`,`float32x4`,t.walls)},update:e=>o.write(oe({timeStep:De,freeSpeed:e.freeSpeed,jamDensity:e.jamDensity},n))}},interaction:{...Oe,resolve(e,t){let n=Oe.resolve(e,t),r=t.peek(t.outputs.arrivalCount)?.[0];return{...n,glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:r===void 0?n.readout:`${r}/${t.outputs.starts.length} arrived · ${n.values?.freeSpeed} units/s`}}},draw:({inputs:e,outputs:t})=>[{layer:`lines`,segments:t.walls,context:!0,radius:2.2},{layer:`dots`,positions:t.starts,context:!0,radius:1.5},{layer:`dots`,positions:t.exit,context:!0,radius:4.5},{layer:`dots`,positions:t.centers,values:t.density,ramp:`sequential`,range:[0,3/Q**2],fade:!0,radius:e.densityRadius},{layer:`dots`,positions:t.positions,values:t.arrived,ramp:`categorical`,categories:A,range:[0,1],radius:3.4}]});export{ke as default};