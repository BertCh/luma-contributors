import{r as e}from"./raster-storage-preflight-7PdhsIKy.js";import{n as t}from"./status-MPS6789t.js";import{O as n,l as r,v as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as a}from"./construction-snapshot-DoJVhTks.js";import{s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as s,o as c,r as l,s as u}from"./raster-expansion-utils-Cvwnu3CN.js";import{c as d,i as f,l as p,s as m}from"./iteration-gate-nodes-BSiTEyn-.js";import{c as h,o as g}from"./distance-field-kernels-Kf4gq57g.js";import{l as _,r as v}from"./analysis-validation-error-CvcPbFHS.js";import{t as y}from"./gpu-distance-field-DyDU_qS8.js";function b(t,n,r){let{grid:i,output:s}=r,c=i.width*i.height,l=g(i),u=Math.max(c,8,4*l.columnBandCount*i.width,2*l.rowBandCount*i.height),d=new _(s.radius.buffer,{format:s.radius.format,byteOffset:s.radius.byteOffset,byteStride:s.radius.byteStride,rowByteLength:s.radius.rowByteLength,length:c});e(t,n,[r.input,s.medialAxis,d],{"distance-transform planes":u*4,"distance-transform merge slots":l.mergeRoundCount>0?(l.mergeRoundCount+1)*256:0});let f=a(t,`${n}-background`,`uint32`,c),p=a(t,`${n}-nearest-background`,`uint32`,c),m=a(t,`${n}-distance-parameters`,`float32`,8),h=t.createDataView(s.radius.buffer,{...s.radius,length:c});return[o(t,{id:`${n}-background`,operation:`GPURasterMedialAxis`,variant:`background`,invocationCount:c,bindings:[{name:`input`,view:r.input,type:`u32`,access:`read`},{name:`seeds`,view:f,type:`u32`,access:`read_write`}],body:`seeds[seedsOffset + index] = u32(input[inputOffset + index] == 0u);`}),o(t,{id:`${n}-distance-parameters`,operation:`GPURasterMedialAxis`,variant:`pixel-metric`,invocationCount:8,bindings:[{name:`settings`,view:m,type:`f32`,access:`read_write`}],body:`var value = select(0.0, 1.0, index >= 2u && index <= 5u);
  if (index == 6u) { value = bitcast<f32>(0x7f800000u | (index & 0u)); }
  settings[settingsOffset + index] = value;`}),...new y({id:`${n}-distance`,grid:i,parameters:m,seedMask:f,mode:`exact`,output:{distances:h,nearestCells:p}}).getCommandNodes(t),o(t,{id:`${n}-maximal-disks`,operation:`GPURasterMedialAxis`,variant:`primitive-step`,invocationCount:c,bindings:[{name:`nearest`,view:p,type:`u32`,access:`read`},{name:`radius`,view:s.radius,type:`f32`,access:`read_write`},{name:`axis`,view:s.medialAxis,type:`u32`,access:`read_write`}],declarations:`const WIDTH: u32 = ${i.width}u;
const HEIGHT: u32 = ${i.height}u;
fn squaredLength(value: vec2<i32>) -> u32 {
  let absolute = vec2<u32>(abs(value));
  return absolute.x * absolute.x + absolute.y * absolute.y;
}
// Four nearest virtual exterior centers suffice; farther exterior centers cannot win.
fn getBackgroundOffset(cell: u32) -> vec2<i32> {
  let column = i32(cell % WIDTH);
  let row = i32(cell / WIDTH);
  var offset = vec2<i32>(column + 1, 0);
  if (i32(WIDTH) - column < offset.x) { offset = vec2<i32>(column - i32(WIDTH), 0); }
  if (row + 1 < abs(offset.x)) { offset = vec2<i32>(0, row + 1); }
  if (i32(HEIGHT) - row < abs(offset.x) + abs(offset.y)) {
    offset = vec2<i32>(0, row - i32(HEIGHT));
  }
  let background = nearest[nearestOffset + cell];
  if (background != 0xffffffffu) {
    let interior = vec2<i32>(column - i32(background % WIDTH), row - i32(background / WIDTH));
    if (squaredLength(interior) < squaredLength(offset)) { offset = interior; }
  }
  return offset;
}
fn greatestCommonDivisor(first: u32, second: u32) -> u32 {
  var dividend = first;
  var divisor = second;
  loop {
    if (divisor == 0u) { return dividend; }
    let remainder = dividend % divisor;
    dividend = divisor;
    divisor = remainder;
  }
}`,body:`let column = index % WIDTH;
  let row = index / WIDTH;
  let exteriorRadius = min(min(column + 1u, WIDTH - column), min(row + 1u, HEIGHT - row));
  radius[radiusOffset + index] = min(radius[radiusOffset + index], f32(exteriorRadius));
  let offset = getBackgroundOffset(index);
  let squaredRadius = squaredLength(offset);
  var maximal = squaredRadius > 0u;
  if (maximal) {
    let divisor = greatestCommonDivisor(u32(abs(offset.x)), u32(abs(offset.y)));
    let step = offset / i32(divisor);
    let candidate = vec2<i32>(i32(column), i32(row)) + step;
    if (all(candidate >= vec2<i32>(0)) && candidate.x < i32(WIDTH) && candidate.y < i32(HEIGHT)) {
      let candidateCell = u32(candidate.y) * WIDTH + u32(candidate.x);
      // q and its background b are within [−1, dimension], so the two squares sum to < 2^32.
      maximal = squaredLength(getBackgroundOffset(candidateCell)) != squaredLength(offset + step);
    }
  }
  axis[axisOffset + index] = u32(maximal);`})]}var x=64,S=class{id;props;estimatedCommandNodeCount;roundCount;constructor(e){this.id=e.id??`raster-skeleton`,this.props=e;let{id:n}=this;c(n,e,{input:[`uint32`],"output.skeleton":[`uint32`],"output.status.converged":[`uint32`],"output.status.iterationLimitReached":[`uint32`],"output.status.iterationCount":[`uint32`]},[`output.status.iterationLimitReached`,`output.status.iterationCount`]);let a=u(n,e.grid,[e.input],r(e.output));l(e.input,a,n,`input`),l(e.output.skeleton,a,n,`output.skeleton`),l(e.output.status.converged,1,n,`output.status.converged`),l(e.output.status.iterationLimitReached,1,n,`output.status.iterationLimitReached`),l(e.output.status.iterationCount,1,n,`output.status.iterationCount`),t(n,e.output.status);let o=e.maximumIterations??x;v(n,Number.isInteger(o)&&o>0,`maximumIterations must be a positive integer`),this.roundCount=o+1,this.estimatedCommandNodeCount=4+3*this.roundCount,i(n,this.estimatedCommandNodeCount)}getCommandNodes(t){let n=this.props,i=n.grid.width*n.grid.height;e(t,this.id,[n.input,...r(n.output)],{"thinning planes":i*4,"iteration state":16});let{id:c,props:l,roundCount:u}=this,{grid:h,output:g}=l,_=h.width*h.height;s(c,t,[l.input,...r(g)]);let v=a(t,`${c}-first`,`uint32`,_),y=a(t,`${c}-second`,`uint32`,_),b=`GPURasterSkeleton`,x=d(t,`${c}-rounds`,b,_),S=`const WIDTH: u32 = ${h.width}u;
const HEIGHT: u32 = ${h.height}u;

// Value of the neighbor on side 0..7 (clockwise from north); outside the raster is background.
fn getNeighborValue(index: u32, side: u32) -> u32 {
  let columns = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
  let rows = array<i32, 8>(-1, -1, 0, 1, 1, 1, 0, -1);
  let column = i32(index % WIDTH) + columns[side];
  let row = i32(index / WIDTH) + rows[side];
  if (column < 0 || row < 0 || column >= i32(WIDTH) || row >= i32(HEIGHT)) { return 0u; }
  return previous[previousOffset + u32(row) * WIDTH + u32(column)];
}

// Zhang-Suen deletion test for sub-iteration phase 0 or 1.
fn shouldRemove(index: u32, phase: u32) -> bool {
  var neighborhood: array<u32, 8>;
  var neighbors = 0u;
  var transitions = 0u;
  for (var side = 0u; side < 8u; side++) {
    neighborhood[side] = getNeighborValue(index, side);
    neighbors += neighborhood[side];
  }
  for (var side = 0u; side < 8u; side++) {
    transitions += u32(neighborhood[side] == 0u && neighborhood[(side + 1u) % 8u] != 0u);
  }
  if (neighbors < 2u || neighbors > 6u || transitions != 1u) { return false; }
  if (phase == 0u) {
    return neighborhood[0] * neighborhood[2] * neighborhood[4] == 0u
      && neighborhood[2] * neighborhood[4] * neighborhood[6] == 0u;
  }
  return neighborhood[0] * neighborhood[2] * neighborhood[6] == 0u
    && neighborhood[0] * neighborhood[4] * neighborhood[6] == 0u;
}`,C=[o(t,{id:`${c}-initialize`,operation:b,invocationCount:_,bindings:[{name:`input`,view:l.input,type:`u32`,access:`read`},{name:`first`,view:v,type:`u32`,access:`read_write`}],body:`first[firstOffset+index]=u32(input[inputOffset+index]!=0u);`}),m(t,{id:`${c}-reset`,operation:b,state:x})];for(let e=0;e<u;e++){let n=e===u-1;for(let r=0;r<2;r++){let i=`${c}-${e}-${r}`,{condition:a,extraResources:s}=p(x,i);C.push(o(t,{id:i,operation:b,variant:`${n?`verification`:`thinning`}-phase-${r}`,invocationCount:_,bindings:[{name:`previous`,view:r===0||n?v:y,type:`u32`,access:`read`},...n?[]:[{name:`next`,view:r===0?y:v,type:`u32`,access:`read_write`}],{name:`status`,view:x.status,type:`atomic<u32>`,access:`read_write`}],declarations:S,body:`let original = previous[previousOffset + index];
  let remove = original != 0u && shouldRemove(index, ${r}u);
  ${n?``:`next[nextOffset + index] = select(original, 0u, remove);`}
  if (remove) { atomicOr(&status[statusOffset], 1u); }`,condition:a,extraResources:s}))}C.push(f(t,{id:`${c}-gate-${e}`,operation:b,state:x,maximumIterations:u}))}let w=[{name:`status`,view:x.status,type:`u32`,access:`read`},{name:`converged`,view:g.status.converged,type:`u32`,access:`read_write`},...g.status.iterationLimitReached?[{name:`iterationLimitReached`,view:g.status.iterationLimitReached,type:`u32`,access:`read_write`}]:[],...g.status.iterationCount?[{name:`iterationCount`,view:g.status.iterationCount,type:`u32`,access:`read_write`}]:[]];return C.push(o(t,{id:`${c}-status`,operation:b,variant:`iteration-status`,invocationCount:1,bindings:w,body:`converged[convergedOffset] = status[statusOffset + 3u];
  ${g.status.iterationLimitReached?`iterationLimitReached[iterationLimitReachedOffset] = 1u - status[statusOffset + 3u];`:``}
  ${g.status.iterationCount?`iterationCount[iterationCountOffset] = status[statusOffset + 2u];`:``}`}),o(t,{id:`${c}-publish`,operation:b,invocationCount:_,bindings:[{name:`first`,view:v,type:`u32`,access:`read`},{name:`skeleton`,view:g.skeleton,type:`u32`,access:`read_write`}],body:`skeleton[skeletonOffset+index]=first[firstOffset+index];`})),C}},C=class{id;props;constructor(e){this.id=e.id??`raster-medial-axis`,this.props=e,c(this.id,e,{input:[`uint32`],"output.medialAxis":[`uint32`],"output.radius":[`float32`]});let t=u(this.id,e.grid,[e.input],r(e.output));n(this.id,`grid.width`,e.grid.width,h),n(this.id,`grid.height`,e.grid.height,h),l(e.input,t,this.id,`input`),l(e.output.medialAxis,t,this.id,`output.medialAxis`),l(e.output.radius,t,this.id,`output.radius`)}getCommandNodes(e){let{id:t,props:n}=this;return s(t,e,[n.input,...r(n.output)]),b(e,t,n)}};export{S as n,C as t};