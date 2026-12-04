import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./flow-raster-placement--EOQUyg6.js";import{D as r,k as i,l as a,w as o,x as s,y as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as l,t as u}from"./philox-random-CF1QEW4n.js";import{d,f,n as p,v as m,y as h}from"./construction-snapshot-DoJVhTks.js";import{r as g}from"./raster-storage-preflight-7PdhsIKy.js";import{t as _}from"./gpu-scan-DYqXBYCv.js";import{s as v,t as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as b,c as x,l as S,o as C,s as w}from"./iteration-gate-nodes-BSiTEyn-.js";import{t as T}from"./vector-field-sampling-KzXxZj8z.js";import{n as E}from"./define-run-CmSjKmXo.js";import{d as D,o as O,s as k}from"./pointer-overlay-BrluZLp7.js";import{zt as A}from"./entry-preview-BpX85BBF.js";import{n as j,t as M}from"./vector-field-BqwWPbqG.js";var N=u.streamlinesJitter.id;function P(r,a=new Float32Array(12)){if(a.length<12)throw Error(`Streamlines parameter target must hold 12 elements`);let o=t(`GPUStreamlines`,r,`fieldPlacement`),c=t(`GPUStreamlines`,r,`gridPlacement`),[l,u]=n(`GPUStreamlines`,r.localOrigin),[,,d,f]=c;for(let e of[Math.fround(d),Math.fround(f)])if(!(e>0)||!Number.isFinite(e))throw Error(`GPUStreamlines gridPlacement cells must have a positive size that is finite in float32`);for(let[t,n]of[[`gridPlacement cellWidth`,d],[`gridPlacement cellHeight`,f]]){let r=Math.fround(1/Math.fround(n));e(`GPUStreamlines`,Number.isFinite(r)&&r>0,`${t} reciprocal must be positive and finite in float32; received cell size ${n}, reciprocal ${r}`)}i(`GPUStreamlines`,`fieldPlacement cellWidth`,o[2]),i(`GPUStreamlines`,`fieldPlacement cellHeight`,o[3]);for(let[e,t]of[[`fieldPlacement originX - localOrigin`,o[0]-l],[`fieldPlacement originY - localOrigin`,o[1]-u],[`gridPlacement originX - localOrigin`,c[0]-l],[`gridPlacement originY - localOrigin`,c[1]-u]])s(`GPUStreamlines`,`${e} (received ${t})`,t);return a.set([o[0]-l,o[1]-u,o[2],o[3],c[0]-l,c[1]-u,d,f,1/Math.fround(d),1/Math.fround(f),r.stepLength,r.minimumSpeed??0]),a}function F(e={},t=new Uint32Array(4)){if(t.length<4)throw Error(`Streamlines uint32 parameter target must hold 4 elements`);let n=e.seed??0,r=e.minimumPoints??2;for(let[e,t]of[[`seed`,n],[`minimumPoints`,r]])if(!Number.isInteger(t)||t<0||t>4294967295)throw Error(`Streamlines ${e} must be a uint32 integer`);return t.set([n,r,0,0]),t}var I=`GPUStreamlines`,L=65535,R=0,z=1,B=2,V=class{id;seedCount;maximumIterations;props;constructor(t){let n=p(t,[`id`,`velocities`,`fieldWidth`,`fieldHeight`,`gridWidth`,`gridHeight`,`seedColumns`,`seedRows`,`stepsPerDirection`,`maximumIterations`,`parameters`,`uint32Parameters`,`output`]),r=p(n.output,[`lines`,`positions`,`lineOffsets`,`positionCount`,`status`,`candidates`]),i=p(r.lines,[`ids`,`status`]),a=Object.freeze({...n,output:Object.freeze({...r,lines:Object.freeze({...i,status:p(i.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`])}),status:r.status&&p(r.status,[`iterationLimitReached`]),candidates:r.candidates&&p(r.candidates,[`positions`,`spans`])})}),s=a.id??`streamlines`;for(let[e,t]of[[`fieldWidth`,a.fieldWidth],[`fieldHeight`,a.fieldHeight],[`gridWidth`,a.gridWidth],[`gridHeight`,a.gridHeight],[`seedColumns`,a.seedColumns],[`seedRows`,a.seedRows]])if(!Number.isInteger(t)||t<1||t>65535)throw Error(`${s} ${e} must be an integer in [1, 65535]`);let l=a.seedColumns*a.seedRows;if(l>L)throw Error(`${s} seedColumns * seedRows must be at most ${L}`);if(!Number.isInteger(a.stepsPerDirection)||a.stepsPerDirection<1)throw Error(`${s} stepsPerDirection must be a positive integer`);let u=a.maximumIterations??32;if(!Number.isInteger(u)||u<1)throw Error(`${s} maximumIterations must be a positive integer`);if(h(a.velocities,[`float32x2`],`${s} velocities`),a.velocities.length!==a.fieldWidth*a.fieldHeight)throw Error(`${s} velocities must have fieldWidth * fieldHeight rows`);if(h(a.parameters,[`float32`],`${s} parameters`),a.parameters.length<12)throw Error(`${s} parameters must contain 12 float32 rows`);if(m(a.uint32Parameters,`${s} uint32Parameters`),a.uint32Parameters.length<4)throw Error(`${s} uint32Parameters must contain 4 uint32 rows`);let{output:d}=a;c(s,d.lines);let g=d.lines.status.candidateOverflow;if(e(s,!g||![d.lines.ids,d.lines.status.count,d.lines.status.overflow,d.lines.status.requiredCount,d.lineOffsets,d.positions,d.positionCount,d.status?.iterationLimitReached,d.candidates?.positions,d.candidates?.spans].some(e=>e&&f(e,g)),`output.lines.status.candidateOverflow must not overlap other outputs`),d.lines.ids.length<1)throw Error(`${s} output.lines.ids must hold at least one line`);if(m(d.lineOffsets,`${s} output.lineOffsets`),d.lineOffsets.length!==d.lines.ids.length+1)throw Error(`${s} output.lineOffsets must have lines.ids.length + 1 rows`);if(h(d.positions,[`float32x2`],`${s} output.positions`),d.positions.length<1)throw Error(`${s} output.positions must hold at least one point`);for(let[e,t]of[[`positionCount`,d.positionCount],[`status.iterationLimitReached`,d.status?.iterationLimitReached]])if(t&&(m(t,`${s} output.${e}`),t.length<1))throw Error(`${s} output.${e} must contain one uint32 row`);if(d.candidates&&(h(d.candidates.positions,[`float32x2`],`${s} candidates.positions`),m(d.candidates.spans,`${s} candidates.spans`),d.candidates.positions.length!==l*(2*a.stepsPerDirection+1)||d.candidates.spans.length!==l*4))throw Error(`${s} candidates must have seedCount * (2L + 1) points and seedCount * 4 spans`);o(s,[d.lines.ids,d.lines.status.count,d.lines.status.overflow,d.lines.status.candidateOverflow,d.lines.status.requiredCount,d.lineOffsets,d.positions,d.positionCount,d.status?.iterationLimitReached,d.candidates?.positions,d.candidates?.spans],[a.velocities,a.parameters,a.uint32Parameters]),this.id=s,this.seedCount=l,this.maximumIterations=u,this.props=a}getCommandNodes(e){let t=this.props;g(e,this.id,[t.velocities,t.parameters,t.uint32Parameters,...a(t.output),...a(t.output.lines),...Object.values(t.output.candidates??{})],{"candidate positions":t.output.candidates?.positions?0:this.seedCount*(2*t.stepsPerDirection+1)*8,"candidate spans":t.output.candidates?.spans?0:this.seedCount*16,"seed scalar planes":this.seedCount*4,"occupancy planes":t.gridWidth*t.gridHeight*4,"iteration state":8});let{id:n,props:i,seedCount:o,maximumIterations:s}=this,{output:c}=i;r(n,e,[i.velocities,i.parameters,i.uint32Parameters,c.lines.ids,c.lines.status.count,c.lines.status.overflow,c.lines.status.candidateOverflow,c.lines.status.requiredCount,c.lineOffsets,c.positions,c.positionCount,c.status?.iterationLimitReached,c.candidates?.positions,c.candidates?.spans]);let u=i.stepsPerDirection,f=2*u+1,p=i.gridWidth*i.gridHeight,m=c.lines.ids.length,h=c.positions.length,E=c.candidates?.positions??d(e,`${n}-candidates`,`float32x2`,o*f),D=c.candidates?.spans??d(e,`${n}-spans`,`uint32`,o*4),O=d(e,`${n}-keys`,`uint32`,o),k=d(e,`${n}-status`,`uint32`,o),A=d(e,`${n}-undecided`,`uint32`,p),j=d(e,`${n}-accepted`,`uint32`,p),M=d(e,`${n}-point-counts`,`uint32`,o),P=d(e,`${n}-point-offsets`,`uint32`,o),F=d(e,`${n}-line-flags`,`uint32`,o),L=d(e,`${n}-line-ranks`,`uint32`,o),V=d(e,`${n}-state`,`uint32`,2),H=`
const GRID_WIDTH: u32 = ${i.gridWidth}u;
const GRID_HEIGHT: u32 = ${i.gridHeight}u;
const STEPS: u32 = ${u}u;
const STRIDE: u32 = ${f}u;
fn readParameter(slot: u32) -> f32 { return parameters[parametersOffset + slot]; }
fn getGridLocal(position: vec2<f32>) -> vec2<f32> {
  return (position - vec2<f32>(readParameter(4u), readParameter(5u))) *
    vec2<f32>(readParameter(8u), readParameter(9u));
}
fn isInsideGrid(local: vec2<f32>) -> bool {
  return local.x >= 0.0 && local.y >= 0.0 && local.x < f32(GRID_WIDTH) && local.y < f32(GRID_HEIGHT);
}
fn getGridCell(position: vec2<f32>) -> u32 {
  let local = getGridLocal(position);
  let column = min(u32(max(local.x, 0.0)), GRID_WIDTH - 1u);
  let row = min(u32(max(local.y, 0.0)), GRID_HEIGHT - 1u);
  return row * GRID_WIDTH + column;
}
fn readCandidate(slot: u32) -> vec2<f32> {
  return vec2<f32>(candidates[candidatesOffset + 2u * slot], candidates[candidatesOffset + 2u * slot + 1u]);
}`,U=[];U.push(v(e,{id:`${n}-trace`,operation:I,variant:`trace`,bindings:[{name:`velocities`,view:i.velocities,type:`f32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`words`,view:i.uint32Parameters,type:`u32`,access:`read`},{name:`candidates`,view:E,type:`f32`,access:`read_write`},{name:`spans`,view:D,type:`u32`,access:`read_write`},{name:`keys`,view:O,type:`u32`,access:`read_write`},{name:`status`,view:k,type:`u32`,access:`read_write`}],invocationCount:o,declarations:`${l}
${T(`velocities`,i.fieldWidth,i.fieldHeight)}
${H}
const SEED_COLUMNS: u32 = ${i.seedColumns}u;
const SEED_ROWS: u32 = ${i.seedRows}u;
fn writeCandidate(slot: u32, position: vec2<f32>) {
  candidates[candidatesOffset + 2u * slot] = position.x;
  candidates[candidatesOffset + 2u * slot + 1u] = position.y;
}
fn getDirection(position: vec2<f32>, fieldExtent: vec4<f32>, directionSign: f32, minimumSpeed: f32) -> vec3<f32> {
  let sample = sampleField(position, fieldExtent);
  if (sample.z == 0.0) {
    return vec3<f32>(0.0);
  }
  let speed = length(sample.xy);
  if (!(speed > 0.0) || speed < minimumSpeed) {
    return vec3<f32>(0.0);
  }
  return vec3<f32>(directionSign * sample.xy / speed, 1.0);
}`,body:`
  let fieldExtent = vec4<f32>(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let gridOrigin = vec2<f32>(readParameter(4u), readParameter(5u));
  let seedCell = vec2<f32>(readParameter(6u), readParameter(7u)) *
    vec2<f32>(f32(GRID_WIDTH), f32(GRID_HEIGHT)) / vec2<f32>(f32(SEED_COLUMNS), f32(SEED_ROWS));
  let stepLength = readParameter(10u);
  let minimumSpeed = readParameter(11u);
  let seed = words[wordsOffset];
  let random = philox4x32(vec4<u32>(index, 0u, 0u, 0u), vec2<u32>(seed, ${N}u));
  keys[keysOffset + index] = ((random.z >> 16u) << 16u) | (0xffffu - index);
  let lattice = vec2<f32>(f32(index % SEED_COLUMNS), f32(index / SEED_COLUMNS));
  let start = gridOrigin + (lattice + vec2<f32>(philoxUnitFloat(random.x), philoxUnitFloat(random.y))) * seedCell;
  let base = index * STRIDE + STEPS;
  var nanBits = 0x7fc00000u;
  let nanPoint = vec2<f32>(bitcast<f32>(nanBits));
  for (var slot = 0u; slot < STRIDE; slot = slot + 1u) {
    writeCandidate(index * STRIDE + slot, nanPoint);
  }
  spans[spansOffset + 4u * index] = 0u;
  spans[spansOffset + 4u * index + 1u] = 0u;
  spans[spansOffset + 4u * index + 2u] = 0u;
  spans[spansOffset + 4u * index + 3u] = 0u;
  if (getDirection(start, fieldExtent, 1.0, minimumSpeed).z == 0.0 || !isInsideGrid(getGridLocal(start))) {
    status[statusOffset + index] = ${B}u;
    return;
  }
  status[statusOffset + index] = ${R}u;
  writeCandidate(base, start);
  for (var direction = 0u; direction < 2u; direction = direction + 1u) {
    let directionSign = select(-1.0, 1.0, direction == 1u);
    var position = start;
    var steps = 0u;
    for (var stepIndex = 1u; stepIndex <= STEPS; stepIndex = stepIndex + 1u) {
      let first = getDirection(position, fieldExtent, directionSign, minimumSpeed);
      if (first.z == 0.0) {
        break;
      }
      let middle = getDirection(position + 0.5 * stepLength * first.xy, fieldExtent, directionSign, minimumSpeed);
      if (middle.z == 0.0) {
        break;
      }
      let next = position + stepLength * middle.xy;
      // The landing needs velocity support too, or the line would end outside the field.
      if (sampleField(next, fieldExtent).z == 0.0 || !isInsideGrid(getGridLocal(next))) {
        break;
      }
      position = next;
      steps = stepIndex;
      if (direction == 1u) {
        writeCandidate(base + stepIndex, position);
      } else {
        writeCandidate(base - stepIndex, position);
      }
    }
    spans[spansOffset + 4u * index + direction] = steps;
  }`})),U.push(y(e,{id:`${n}-clear-accepted`,operation:I,view:j,type:`u32`,value:`0u`}));let W=x(e,`${n}-rounds`,I,o);U.push(w(e,{id:`${n}-rounds-reset`,operation:I,state:W}));let G=b(e,{id:`${n}-round-gate`,operation:I,groupSize:1});U.push(G.writeNode);let K=Math.ceil(o/256)*256;for(let t=0;t<s;t++){let r=S(W,`${n}-round-${t}-claim`),a=S(W,`${n}-round-${t}-decide`),c=S(W,`${n}-round-${t}-clear`);U.push(v(e,{id:`${n}-round-${t}-clear`,operation:I,variant:`clear-grid`,bindings:[{name:`undecidedMaximum`,view:A,type:`u32`,access:`read_write`}],invocationCount:o,guardIndex:!1,condition:c.condition,extraResources:c.extraResources,body:`for (var cell = index; cell < ${p}u; cell = cell + ${K}u) {
    undecidedMaximum[undecidedMaximumOffset + cell] = 0u;
  }`}),v(e,{id:`${n}-round-${t}-claim`,operation:I,variant:`claim`,condition:r.condition,extraResources:r.extraResources,bindings:[{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`words`,view:i.uint32Parameters,type:`u32`,access:`read`},{name:`candidates`,view:E,type:`f32`,access:`read`},{name:`spans`,view:D,type:`u32`,access:`read_write`},{name:`keys`,view:O,type:`u32`,access:`read`},{name:`status`,view:k,type:`u32`,access:`read_write`},{name:`accepted`,view:j,type:`u32`,access:`read`},{name:`undecidedMaximum`,view:A,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,declarations:H,body:`
  if (status[statusOffset + index] != ${R}u) {
    return;
  }
  // Occupancy only grows, so the line can keep at most the points before its first occupied
  // cell in each direction. Reject now when that cannot reach minimumPoints.
  let base = index * STRIDE + STEPS;
  if (accepted[acceptedOffset + getGridCell(readCandidate(base))] != 0u) {
    status[statusOffset + index] = ${B}u;
    return;
  }
  let backward = spans[spansOffset + 4u * index];
  let forward = spans[spansOffset + 4u * index + 1u];
  var keptBackward = 0u;
  while (keptBackward < backward &&
      accepted[acceptedOffset + getGridCell(readCandidate(base - keptBackward - 1u))] == 0u) {
    keptBackward = keptBackward + 1u;
  }
  var keptForward = 0u;
  while (keptForward < forward &&
      accepted[acceptedOffset + getGridCell(readCandidate(base + keptForward + 1u))] == 0u) {
    keptForward = keptForward + 1u;
  }
  if (1u + keptBackward + keptForward < words[wordsOffset + 1u]) {
    status[statusOffset + index] = ${B}u;
    return;
  }
  spans[spansOffset + 4u * index + 2u] = keptBackward;
  spans[spansOffset + 4u * index + 3u] = keptForward;
  let key = keys[keysOffset + index];
  for (var slot = base - keptBackward; slot <= base + keptForward; slot = slot + 1u) {
    atomicMax(&undecidedMaximum[undecidedMaximumOffset + getGridCell(readCandidate(slot))], key);
  }`}),v(e,{id:`${n}-round-${t}-decide`,operation:I,variant:`decide`,condition:a.condition,extraResources:a.extraResources,bindings:[{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`candidates`,view:E,type:`f32`,access:`read`},{name:`spans`,view:D,type:`u32`,access:`read`},{name:`keys`,view:O,type:`u32`,access:`read`},{name:`status`,view:k,type:`u32`,access:`read_write`},{name:`undecidedMaximum`,view:A,type:`u32`,access:`read`},{name:`accepted`,view:j,type:`u32`,access:`read_write`},{name:`iterationStatus`,view:W.status,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,declarations:H,body:`
  if (status[statusOffset + index] != ${R}u) {
    return;
  }
  let key = keys[keysOffset + index];
  let base = index * STRIDE + STEPS;
  let first = base - spans[spansOffset + 4u * index + 2u];
  let last = base + spans[spansOffset + 4u * index + 3u];
  for (var slot = first; slot <= last; slot = slot + 1u) {
    if (undecidedMaximum[undecidedMaximumOffset + getGridCell(readCandidate(slot))] != key) {
      return;
    }
  }
  // Ready: no undecided line with a higher key can still occupy these cells, every decided one
  // already has, and no line decided in this dispatch touches them, so the claimed span is the
  // greedy trim.
  status[statusOffset + index] = ${z}u;
  atomicOr(&iterationStatus[iterationStatusOffset], 1u);
  for (var slot = first; slot <= last; slot = slot + 1u) {
    accepted[acceptedOffset + getGridCell(readCandidate(slot))] = index + 1u;
  }`})),U.push(C(e,{id:`${n}-round-gate-${t}`,operation:I,state:W,maximumIterations:s,groupSize:G.getSlot(1)}))}U.push(y(e,{id:`${n}-clear-state`,operation:I,view:V,type:`u32`,value:`0u`}),v(e,{id:`${n}-counts`,operation:I,variant:`counts`,bindings:[{name:`spans`,view:D,type:`u32`,access:`read`},{name:`status`,view:k,type:`u32`,access:`read`},{name:`pointCounts`,view:M,type:`u32`,access:`read_write`},{name:`lineFlags`,view:F,type:`u32`,access:`read_write`},{name:`state`,view:V,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,body:`
  let lineStatus = status[statusOffset + index];
  let isAccepted = lineStatus == ${z}u;
  pointCounts[pointCountsOffset + index] = select(
    0u,
    1u + spans[spansOffset + 4u * index + 2u] + spans[spansOffset + 4u * index + 3u],
    isAccepted
  );
  lineFlags[lineFlagsOffset + index] = select(0u, 1u, isAccepted);
  if (lineStatus == ${R}u) {
    // Several seeds can remain undecided in this dispatch. Equal ordinary stores still race.
    atomicOr(&state[stateOffset + 1u], 1u);
  }`}),...new _({id:`${n}-point-scan`,input:M,output:P,mode:`exclusive`}).getCommandNodes(e),...new _({id:`${n}-line-scan`,input:F,output:L,mode:`inclusive`}).getCommandNodes(e));let q=`
const LINE_CAPACITY: u32 = ${m}u;
const POINT_CAPACITY: u32 = ${h}u;
fn getFittingRank(index: u32) -> u32 {
  if (lineFlags[lineFlagsOffset + index] == 0u) {
    return 0xffffffffu;
  }
  let rank = lineRanks[lineRanksOffset + index] - 1u;
  let end = pointOffsets[pointOffsetsOffset + index] + pointCounts[pointCountsOffset + index];
  if (rank >= LINE_CAPACITY || end > POINT_CAPACITY) {
    return 0xffffffffu;
  }
  return rank;
}`;U.push(v(e,{id:`${n}-emit-points`,operation:I,variant:`emit-points`,bindings:[{name:`candidates`,view:E,type:`f32`,access:`read`},{name:`spans`,view:D,type:`u32`,access:`read`},{name:`lineFlags`,view:F,type:`u32`,access:`read`},{name:`lineRanks`,view:L,type:`u32`,access:`read`},{name:`pointCounts`,view:M,type:`u32`,access:`read`},{name:`pointOffsets`,view:P,type:`u32`,access:`read`},{name:`points`,view:c.positions,type:`f32`,access:`read_write`}],invocationCount:o,declarations:`const STEPS: u32 = ${u}u;
const STRIDE: u32 = ${f}u;
${q}`,body:`
  if (getFittingRank(index) == 0xffffffffu) {
    return;
  }
  let first = index * STRIDE + STEPS - spans[spansOffset + 4u * index + 2u];
  let offset = pointOffsets[pointOffsetsOffset + index];
  let count = pointCounts[pointCountsOffset + index];
  for (var point = 0u; point < count; point = point + 1u) {
    points[pointsOffset + 2u * (offset + point)] = candidates[candidatesOffset + 2u * (first + point)];
    points[pointsOffset + 2u * (offset + point) + 1u] = candidates[candidatesOffset + 2u * (first + point) + 1u];
  }`}),v(e,{id:`${n}-emit-lines`,operation:I,variant:`emit-lines`,bindings:[{name:`lineFlags`,view:F,type:`u32`,access:`read`},{name:`lineRanks`,view:L,type:`u32`,access:`read`},{name:`pointCounts`,view:M,type:`u32`,access:`read`},{name:`pointOffsets`,view:P,type:`u32`,access:`read`},{name:`ids`,view:c.lines.ids,type:`u32`,access:`read_write`},{name:`pathOffsets`,view:c.lineOffsets,type:`u32`,access:`read_write`},{name:`state`,view:V,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,declarations:q,body:`
  let rank = getFittingRank(index);
  if (rank == 0xffffffffu) {
    return;
  }
  ids[idsOffset + rank] = index;
  pathOffsets[pathOffsetsOffset + rank + 1u] =
    pointOffsets[pointOffsetsOffset + index] + pointCounts[pointCountsOffset + index];
  atomicMax(&state[stateOffset], rank + 1u);`})),U.push(v(e,{id:`${n}-pad-offsets`,operation:I,variant:`pad-offsets`,bindings:[{name:`state`,view:V,type:`u32`,access:`read`},{name:`pathOffsets`,view:c.lineOffsets,type:`u32`,access:`read_write`}],invocationCount:c.lineOffsets.length,body:`
  let count = state[stateOffset];
  if (index > count) {
    var terminal = 0u;
    if (count > 0u) { terminal = pathOffsets[pathOffsetsOffset + count]; }
    pathOffsets[pathOffsetsOffset + index] = terminal;
  }`}));let J=[{name:`lineRanks`,view:L,type:`u32`,access:`read`},{name:`state`,view:V,type:`u32`,access:`read`},{name:`pathOffsets`,view:c.lineOffsets,type:`u32`,access:`read_write`},{name:`countOut`,view:c.lines.status.count,type:`u32`,access:`read_write`},{name:`overflowOut`,view:c.lines.status.overflow,type:`u32`,access:`read_write`},{name:`pointCountOut`,view:c.positionCount,type:`u32`,access:`read_write`}],Y=[...c.lines.status.requiredCount?[{name:`totalOut`,view:c.lines.status.requiredCount,type:`u32`,access:`read_write`}]:[],...c.status?.iterationLimitReached?[{name:`unconvergedOut`,view:c.status?.iterationLimitReached,type:`u32`,access:`read_write`}]:[]];return U.push(v(e,{id:`${n}-finalize`,operation:I,variant:`finalize`,bindings:[...J,...Y],invocationCount:1,body:`
  let total = lineRanks[lineRanksOffset + ${o-1}u];
  let count = state[stateOffset];
  pathOffsets[pathOffsetsOffset] = 0u;
  countOut[countOutOffset] = count;
  overflowOut[overflowOutOffset] = select(0u, 1u, count < total);
  pointCountOut[pointCountOutOffset] = select(0u, pathOffsets[pathOffsetsOffset + count], count > 0u);
  ${c.lines.status.requiredCount?`totalOut[totalOutOffset] = total;`:``}
  ${c.status?.iterationLimitReached?`unconvergedOut[unconvergedOutOffset] = state[stateOffset + 1u];`:``}`})),c.lines.status.candidateOverflow&&U.push(v(e,{id:`${n}-candidate-status`,operation:I,invocationCount:1,bindings:[{name:`state`,view:V,type:`u32`,access:`read`},{name:`candidateOverflowOut`,view:c.lines.status.candidateOverflow,type:`u32`,access:`read_write`}],body:`candidateOverflowOut[candidateOverflowOutOffset] = select(0u, 1u, state[stateOffset + 1u] != 0u);`})),U}},H=40,U=22,W=48,G=880,K=G*97,q=E({parameters:A,caption:`Evenly spaced lines that follow the vector field.`,createInputs:e=>M(e),build(e,t,n){let r=t.columns*t.cellSize,i=e.upload(`velocities`,`float32x2`,t.velocities),a=e.allocate(`parameters`,`float32`,12),o=e.allocate(`words`,`uint32`,4),s=e.upload(`speeds`,`float32`,t.speeds),c=e.allocate(`positions`,`float32x2`,K);e.graph.add(new V({velocities:i.view,fieldWidth:t.columns,fieldHeight:t.rows,gridWidth:80,gridHeight:44,seedColumns:H,seedRows:U,stepsPerDirection:W,parameters:a.view,uint32Parameters:o.view,output:{lines:{ids:e.allocate(`line-ids`,`uint32`,G).view,status:{count:e.allocate(`line-count`,`uint32`,1).view,overflow:e.allocate(`overflow`,`uint32`,1).view}},lineOffsets:e.allocate(`line-offsets`,`uint32`,881).view,positions:c.view,positionCount:e.allocate(`position-count`,`uint32`,1).view}}));let l=e.allocate(`slow-cells`,`uint32`,t.columns*t.rows);return{outputs:{speeds:s,positions:c,slowCells:l},update:e=>{let n={fieldPlacement:{origin:[0,0],cellSize:[t.cellSize,t.cellSize]},gridPlacement:{origin:[0,0],cellSize:[r/80,1/44]},stepLength:e.stepLength,minimumSpeed:e.minimumSpeed,seed:Math.round(e.seed),minimumPoints:8};a.write(P(n)),o.write(F(n)),c.write(new Float32Array(K*2).fill(NaN)),l.write(Uint32Array.from(t.operationSpeeds,t=>+(t<e.minimumSpeed)))}}},interaction:{kind:`level`,hint:`pick a speed`,rest:({inputs:e,toUnit:t})=>{let n=k(A,`minimumSpeed`),r=[e.columns/2,e.rows/2],i=1/0;for(let t=0;t<e.operationSpeeds.length;t++){if(D(n,e.operationSpeeds[t])!==n.default)continue;let a=t%e.columns,o=Math.floor(t/e.columns),s=Math.hypot(a-e.columns/2,o-e.rows/2);s<i&&(i=s,r=[a+.5,o+.5])}return t([r[0]*e.cellSize,(e.rows-r[1])*e.cellSize])},resolve(e,{inputs:t}){let n=k(A,`minimumSpeed`),r=t.operationSpeeds[j(t,e.x,e.y)],i=O(D(n,r),n.min,n.max);return{values:{minimumSpeed:i},glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`minimumSpeed ${i.toFixed(2)} (wind here)`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.speeds,columns:e.columns,rows:e.rows,smoothing:!0},{layer:`raster`,values:t.slowCells,columns:e.columns,rows:e.rows,categories:[[0,0,0,0],[0,0,0,.55]],ramp:`categorical`},{layer:`dots`,positions:t.positions,radius:1.7,color:[.92,.97,1,.95]}]});export{q as default};