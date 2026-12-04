import{M as e,N as t,O as n,_ as r,j as i,v as a,w as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as c,f as l,u}from"./raster-grid-004g_EJ0.js";import{c as d,d as f,i as p,l as m,m as h,p as g}from"./raster-band-utils-CSuUYOxG.js";import{R as _}from"./dist-DkmyNt-b.js";import{t as v}from"./gpu-raster-DyQ7IG51.js";import{r as y}from"./analysis-validation-error-CvcPbFHS.js";import{d as b,n as x}from"./construction-snapshot-DoJVhTks.js";import{t as S}from"./raster-view-validation-CV1Y_wvR.js";import{t as C}from"./gpu-reduction-3lRYdrui.js";import{o as w,s as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as E}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as D}from"./scaled-quotient-wgsl-UDyhQag6.js";import{a as O,n as k}from"./raster-grid-metadata-DO6MhI3g.js";import{p as A,s as ee}from"./wgsl-common-BKrfDSni.js";import{n as te}from"./raster-fractional-tile-kernel-D4_JaGbn.js";import{t as j}from"./raster-band-CkYV6eRc.js";import{t as M}from"./gpu-raster-grid-Czdi1kaA.js";import{n as N}from"./define-run-CmSjKmXo.js";import{M as P,N as F,V as I}from"./pointer-overlay-BrluZLp7.js";import{Vt as L}from"./entry-preview-BpX85BBF.js";var R=`raster-travel-time`,z={cellSizeIndex:0,northEdgeIndex:2},B={uniform:0,geographic:1,"web-mercator":2};function V(e,t,n=new Float32Array(6)){m(R,n,6);let r=e.cellSizeMode??`uniform`;u(R,r),g(R,t,r),h(R,t);let i=e.convergenceTolerance??0;return s(R,`convergenceTolerance`,i,0),l(n,t,z),n[4]=i,n[5]=B[r],n}var H=`GPURasterTravelTime`,ne=8,U=256,W=256;function G({width:e,height:t}){return Math.ceil(e/2)*t}function K(e){let t=Math.ceil(G(e)/U),n=[t];for(;t>W;)t=Math.ceil(t/W),n.push(t);return n}var q=`const UNREACHED_TIME: u32 = 0x7f800000u;`,J=`
${D}
// Outside this denominator range WGSL does not guarantee division accuracy. In particular,
// a backend that uses a reciprocal can flush the reciprocal of a large denominator to zero.
fn getTravelTimeRatio(value: f32, step: f32) -> f32 {
  if (step < 0x1p-126 || step > 0x1p126) {
    return getScaledQuotient(value, step, 1.0, 0);
  }
  return value / step;
}
`,re=`
fn hasMatchingMedium(cell: u32, sampleBits: u32) -> bool {
  return mediumValidity[mediumValidityOffset + cell] != 0u &&
    bitcast<u32>(medium[mediumOffset + cell]) == sampleBits;
}

// With uniform spacing, matching valid medium values imply identical usable axial steps.
// Require both cells beside the diagonal as well as the seed so it cannot cut a corner.
fn hasHomogeneousDiagonalSeed(cell: u32, sampleBits: u32) -> bool {
  let column = i32(cell % WIDTH);
  let row = i32(cell / WIDTH);
  for (var rowOffset = -1; rowOffset <= 1; rowOffset += 2) {
    let seedRow = row + rowOffset;
    if (seedRow < 0 || seedRow >= i32(HEIGHT)) { continue; }
    for (var columnOffset = -1; columnOffset <= 1; columnOffset += 2) {
      let seedColumn = column + columnOffset;
      if (seedColumn < 0 || seedColumn >= i32(WIDTH)) { continue; }
      let vertical = u32(seedRow) * WIDTH + u32(column);
      let horizontal = u32(row) * WIDTH + u32(seedColumn);
      let seed = u32(seedRow) * WIDTH + u32(seedColumn);
      if (seedMask[seedMaskOffset + seed] != 0u &&
          hasMatchingMedium(seed, sampleBits) &&
          hasMatchingMedium(vertical, sampleBits) &&
          hasMatchingMedium(horizontal, sampleBits)) {
        return true;
      }
    }
  }
  return false;
}

fn getDiagonalTravelTime(steps: vec2<f32>) -> u32 {
  // Scale the hypotenuse calculation before squaring. Check the float32 limit before ldexp.
  let larger = max(steps.x, steps.y);
  let ratio = getTravelTimeRatio(min(steps.x, steps.y), larger);
  let scale = frexp(larger);
  let mantissa = scale.fract * sqrt(1.0 + ratio * ratio);
  if (scale.exp == 128 && mantissa >= 1.0) { return UNREACHED_TIME; }
  let bits = bitcast<u32>(ldexp(mantissa, scale.exp));
  return select(UNREACHED_TIME, bits, bits > 0u && bits < UNREACHED_TIME);
}
`,ie=`
${q}
${A}
${J}
var<workgroup> groupChanged: atomic<u32>;

fn getCellTime(cell: u32) -> u32 {
  return times[timesOffset + cell];
}

// Subtract the larger operand from float32 max. This difference is exact when the
// larger operand is at least half of max, the only case in which overflow is possible.
// Keep the unreached sentinel in integer space so shader arithmetic never consumes it.
fn addTravelTime(arrival: f32, increment: f32) -> u32 {
  let greater = max(arrival, increment);
  let lesser = min(arrival, increment);
  let headroom = bitcast<f32>(0x7f7fffffu) - greater;
  if (lesser > headroom) { return UNREACHED_TIME; }
  return bitcast<u32>(greater + lesser);
}

// Use the lower of the two neighbors on each axis. Measure the two-axis root from the larger
// neighbor and scale it by the smaller step to avoid squaring large times or reciprocal steps.
fn godunovTime(horizontal: u32, vertical: u32, horizontalStep: f32, verticalStep: f32) -> u32 {
  let horizontalFirst = horizontal <= vertical;
  let lower = bitcast<f32>(min(horizontal, vertical));
  let lowerStep = select(verticalStep, horizontalStep, horizontalFirst);
  let upperStep = select(horizontalStep, verticalStep, horizontalFirst);
  let upperBits = max(horizontal, vertical);
  if (upperBits == UNREACHED_TIME) { return addTravelTime(lower, lowerStep); }
  let upper = bitcast<f32>(upperBits);
  let gap = upper - lower;
  if (gap >= lowerStep) { return addTravelTime(lower, lowerStep); }
  let difference = getTravelTimeRatio(gap, lowerStep);
  if (difference >= 1.0) { return addTravelTime(lower, lowerStep); }

  let stepScale = min(lowerStep, upperStep);
  let lowerWeight = getTravelTimeRatio(stepScale, lowerStep);
  let upperWeight = getTravelTimeRatio(stepScale, upperStep);
  let quadratic = lowerWeight * lowerWeight + upperWeight * upperWeight;
  let linear = difference * lowerWeight;
  let constantTerm = (1.0 - difference) * (1.0 + difference);
  let root = constantTerm / (sqrt(linear * linear + quadratic * constantTerm) + linear);
  return min(addTravelTime(lower, lowerStep), addTravelTime(upper, stepScale * min(root, 1.0)));
}

fn relaxCell(column: u32, row: u32) -> bool {
  let cell = row * WIDTH + column;
  let oldTime = getCellTime(cell);
  let horizontalStep = stepX[stepXOffset + cell];
  if (oldTime == 0u || horizontalStep == 0.0) { return false; }

  var horizontal = UNREACHED_TIME;
  var vertical = UNREACHED_TIME;
  if (column > 0u) { horizontal = getCellTime(cell - 1u); }
  if (column + 1u < WIDTH) { horizontal = min(horizontal, getCellTime(cell + 1u)); }
  if (row > 0u) { vertical = getCellTime(cell - WIDTH); }
  if (row + 1u < HEIGHT) { vertical = min(vertical, getCellTime(cell + WIDTH)); }
  if (min(horizontal, vertical) == UNREACHED_TIME) { return false; }

  let candidateBits = godunovTime(horizontal, vertical, horizontalStep, stepY[stepYOffset + cell]);
  if (candidateBits >= oldTime) { return false; }
  times[timesOffset + cell] = candidateBits;
  if (oldTime == UNREACHED_TIME) { return true; }

  let suppliedTolerance = parameters[parametersOffset + 4u];
  let tolerance = select(0.0, suppliedTolerance, isFiniteValue(suppliedTolerance) && suppliedTolerance >= 0.0);
  return bitcast<f32>(oldTime) - bitcast<f32>(candidateBits) > tolerance;
}`,ae=`if (index < INVOCATION_COUNT) {
    let row = index / PAIR_WIDTH;
    let column = 2u * (index % PAIR_WIDTH) + ((row & 1u) ^ COLOR);
    if (column < WIDTH && relaxCell(column, row)) {
      atomicOr(&groupChanged, 1u);
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && workgroupIndex < GROUP_COUNT) {
    let changed = atomicLoad(&groupChanged);
    let flag = flagsOffset + workgroupIndex;
    if (COLOR == 0u) {
      flags[flag] = changed;
    } else {
      flags[flag] = max(flags[flag], changed);
    }
  }`;function Y(e,t,r,i,a){let{grid:o,medium:s,output:l,seedMask:u,parameters:d}=t,{width:f,height:m}=o,h=f*m,g=t.cellSizeMode??`uniform`,_=g===`uniform`&&i>0&&f>1&&m>1,v=t.mediumKind===`slowness`;if(te(e.device,r,`grid cell scratch`,h*4,`reduce grid.width or grid.height`),i>0){let{maxComputeWorkgroupSizeX:t,maxComputeInvocationsPerWorkgroup:i}=e.device.limits;n(r,`sweep workgroup size`,U,t,`maxComputeWorkgroupSizeX`),n(r,`sweep workgroup size`,U,i,`maxComputeInvocationsPerWorkgroup`)}E(e,r,a);let x=s.storage.kind!==`buffer`||s.format!==`float32`||!s.validity||s.scale!==void 0||s.offset!==void 0||s.noDataValue!==void 0;if(x){let t=e.device.limits,i=ne;n(r,`medium conversion grid width and height for the device dispatch limit`,Math.max(f,m),i*t.maxComputeWorkgroupsPerDimension,`maxComputeWorkgroupsPerDimension`),y(r,t.maxComputeWorkgroupSizeX>=i&&t.maxComputeWorkgroupSizeY>=i&&t.maxComputeInvocationsPerWorkgroup>=64,`medium conversion requires device workgroups of at least ${i} by ${i} and 64 invocations`)}let S=p(e,`${r}-medium`,s,o,x),{band:D}=S,O=b(e,`${r}-times`,`uint32`,h),k=b(e,`${r}-step-x`,`float32`,h),j=b(e,`${r}-step-y`,`float32`,h),M=b(e,`${r}-iteration`,`uint32`,2),N=G(o),P=K(o),[F]=P,I=i>0?w(e,{id:`${r}-dispatch`,operation:H,shapes:[[N,U],...P.map(e=>[e,W]),[1,W]]}):void 0,L={name:`parameters`,view:d,type:`f32`,access:`read`},R=T(e,{id:`${r}-initialize`,operation:H,invocationCount:h,bindings:[{name:`medium`,view:D.storage.values,type:`f32`,access:`read`},{name:`mediumValidity`,view:D.validity,type:`u32`,access:`read`},{name:`seedMask`,view:u,type:`u32`,access:`read`},L,{name:`times`,view:O,type:`u32`,access:`read_write`},{name:`stepX`,view:k,type:`f32`,access:`read_write`},{name:`stepY`,view:j,type:`f32`,access:`read_write`}],declarations:`
override WIDTH: u32;
override CELL_SIZE_MODE: u32;
${g!==`uniform`||_?`override HEIGHT: u32;`:``}
${q}
${A}
${c(g,{...z,settingsName:`parameters`})}
${!v||_?J:``}
${_?re:``}`,constants:{WIDTH:f,CELL_SIZE_MODE:B[g],...g!==`uniform`||_?{HEIGHT:m}:{}},body:`let sample = medium[mediumOffset + index];
  var steps = vec2<f32>(0.0);
  let packedMode = parameters[parametersOffset + 5u];
  let modeMatches = bitcast<u32>(packedMode) == bitcast<u32>(f32(CELL_SIZE_MODE));
  if (modeMatches && mediumValidity[mediumValidityOffset + index] != 0u && isFiniteValue(sample) && sample > 0.0) {
    let spacing = getGroundCellSize(index / WIDTH);
    steps = ${v?`spacing * sample`:`vec2<f32>(getTravelTimeRatio(spacing.x, sample), getTravelTimeRatio(spacing.y, sample))`};
  }
  let passable = isFiniteValue(steps.x) && isFiniteValue(steps.y) && all(steps > vec2<f32>(0.0));
  stepX[stepXOffset + index] = select(0.0, steps.x, passable);
  stepY[stepYOffset + index] = select(0.0, steps.y, passable);
  let seeded = passable && seedMask[seedMaskOffset + index] != 0u;
  var initialTime = select(UNREACHED_TIME, 0u, seeded);
  ${_?`if (passable && !seeded && hasHomogeneousDiagonalSeed(index, bitcast<u32>(sample))) {
    initialTime = getDiagonalTravelTime(steps);
  }`:``}
  times[timesOffset + index] = initialTime;`}),V={name:`iteration`,view:M,type:`u32`,access:`read_write`},Y=[...S.nodes,R,T(e,{id:`${r}-reset`,operation:H,invocationCount:1,bindings:I?[V,I.binding]:[V],body:`iteration[iterationOffset] = 0u;
  iteration[iterationOffset + 1u] = 0u;
  ${I?.armWGSL??``}`})];if(I){let t=b(e,`${r}-change-flags`,`uint32`,F),n=b(e,`${r}-any-change`,`uint32`,1),a=new C({id:`${r}-changes`,input:t,output:n,operation:`max`}).getCommandNodes(e);y(r,a.length===P.length+1&&a.every(e=>e.type===`compute`),`convergence reduction must provide one compute dispatch per level and a scalar finalize`);let o=[{name:`times`,view:O,type:`u32`,access:`read_write`},{name:`stepX`,view:k,type:`f32`,access:`read`},{name:`stepY`,view:j,type:`f32`,access:`read`},{name:`flags`,view:t,type:`u32`,access:`read_write`},L];for(let t=0;t<i;t++){for(let n of[0,1])Y.push(T(e,{id:`${r}-sweep-${t}-color-${n}`,operation:H,variant:`red-black-sweep`,invocationCount:N,workgroupSize:U,guardIndex:!1,...I.getGate(0),bindings:o,declarations:`override WIDTH: u32;
override HEIGHT: u32;
override PAIR_WIDTH: u32;
override GROUP_COUNT: u32;
override COLOR: u32;
${ie}`,constants:{WIDTH:f,HEIGHT:m,PAIR_WIDTH:Math.ceil(f/2),GROUP_COUNT:F,COLOR:n},body:ae}));for(let[e,n]of a.entries()){if(n.type!==`compute`)continue;let{condition:r,extraResources:i}=I.getGate(e+1);Y.push({...n,id:`${n.id}-sweep-${t}`,condition:r,resources:[...n.resources??[],...i]})}Y.push(T(e,{id:`${r}-sweep-${t}-gate`,operation:H,invocationCount:1,bindings:[V,{name:`changed`,view:n,type:`u32`,access:`read`},I.binding],body:`if (iteration[iterationOffset + 1u] != 0u) { return; }
  iteration[iterationOffset] += 1u;
  if (changed[changedOffset] == 0u) {
    iteration[iterationOffset + 1u] = 1u;
    ${I.disarmWGSL}
  }`}))}}let X=[{name:`iteration`,view:M,type:`u32`,access:`read`},{name:`converged`,view:l.status.converged,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:l.status.iterationLimitReached,type:`u32`,access:`read_write`}];return l.status.iterationCount&&X.push({name:`iterationCount`,view:l.status.iterationCount,type:`u32`,access:`read_write`}),Y.push(T(e,{id:`${r}-publish-times`,operation:H,invocationCount:h,bindings:[{name:`times`,view:O,type:`u32`,access:`read`},{name:`travelTimes`,view:l.travelTimes,type:`f32`,access:`read_write`},{name:`validity`,view:l.validity,type:`u32`,access:`read_write`}],declarations:`${q}
${ee}`,body:`let bits = times[timesOffset + index];
  let reached = bits < UNREACHED_TIME;
  travelTimes[travelTimesOffset + index] = select(getQuietNaN(), bitcast<f32>(bits), reached);
  validity[validityOffset + index] = u32(reached);`}),T(e,{id:`${r}-publish-status`,operation:H,invocationCount:1,bindings:X,body:`let settled = iteration[iterationOffset + 1u];
  converged[convergedOffset] = settled;
  iterationLimitReached[iterationLimitReachedOffset] = 1u - settled;
  ${l.status.iterationCount?`iterationCount[iterationCountOffset] = iteration[iterationOffset];`:``}`})),Y}var X=1024,oe=128,se=5,Z=[`converged`,`iterationLimitReached`,`iterationCount`];function ce(t,n){y(t,!!n,`output.status must provide converged and iterationLimitReached`),e(t,n,Z,e=>`output.status.${String(e)} is unsupported (allowed: ${Z.join(`, `)})`)}var le=class{id;maximumIterations;estimatedCommandNodeCount;props;bindingViews;constructor(e){let n=x(e,[`id`,`grid`,`medium`,`mediumKind`,`seedMask`,`parameters`,`cellSizeMode`,`maximumIterations`,`output`]);this.id=n.id??`raster-travel-time`;let{id:c}=this,l=k(n.grid),f=d(n.medium),p=x(n.output,[`travelTimes`,`validity`,`status`]);ce(c,p.status);let m=x(p.status,Z);this.props=Object.freeze({...n,grid:l,medium:f,output:Object.freeze({...p,status:m})});let b=O(c,l);u(c,n.cellSizeMode),g(c,l,n.cellSizeMode),h(c,l),y(c,n.mediumKind===void 0||n.mediumKind===`speed`||n.mediumKind===`slowness`,`mediumKind must be speed or slowness`),s(c,`medium.scale`,f.scale??1),s(c,`medium.offset`,f.offset??0),new v({id:`${c} medium`,metadata:l,bands:[f]}),f.storage.kind===`texture`&&y(c,(f.storage.view.texture.usage&_.SAMPLE)!==0,`medium.storage.view.texture.usage must include Texture.SAMPLE`),this.maximumIterations=n.maximumIterations??oe,r(c,`maximumIterations`,this.maximumIterations,0,X);let C=K(l).length;this.estimatedCommandNodeCount=se+this.maximumIterations*(C+4),a(c,this.estimatedCommandNodeCount),i(n.parameters,[`float32`],`${c} parameters`),y(c,n.parameters.length>=6,`parameters must contain at least 6 float32 values`),i(n.seedMask,[`uint32`],`${c} seedMask`),t(c,`seedMask`,n.seedMask,b),i(p.travelTimes,[`float32`],`${c} output.travelTimes`),t(c,`output.travelTimes`,p.travelTimes,b),i(p.validity,[`uint32`],`${c} output.validity`),t(c,`output.validity`,p.validity,b);for(let e of Z){let n=m[e];if(e===`iterationCount`&&n===void 0)continue;let r=`output.status.${e}`;y(c,n!==void 0,`${r} must contain one packed uint32 row`),i(n,[`uint32`],`${c} ${r}`),t(c,r,n,1)}let w={"output.travelTimes":p.travelTimes,"output.validity":p.validity,"output.status.converged":m.converged,"output.status.iterationLimitReached":m.iterationLimitReached,"output.status.iterationCount":m.iterationCount},T={"medium.storage.values":f.storage.kind===`buffer`?f.storage.values:void 0,"medium.validity":f.validity,seedMask:n.seedMask,parameters:n.parameters};o(c,w,T);let E=[p.travelTimes,p.validity],D=[m.converged,m.iterationLimitReached,m.iterationCount].filter(e=>e!==void 0);S(c,[],[...E,...D],[{inputs:[],outputs:E},{inputs:[],outputs:D}]),this.bindingViews=Object.freeze({...T,...w})}getCommandNodes(e){return f(this.id,e,this.props.medium,[]),Y(e,this.props,this.id,this.maximumIterations,this.bindingViews)}addToGraph(e){e.add(this)}},Q=41,$=37,ue=90/$,de=N({parameters:L,rebuildOn:[`mediumKind`,`maximumIterations`],caption:`Move the seed to see arrival bands bend at the boundary.`,createInputs:({world:e})=>{let t=new Uint32Array(1517),n=Float32Array.from(t,(e,t)=>t%Q<19.5?3:1),r=[0,0,e.width,e.height],i=M({width:Q,height:$,cellSize:[e.width/Q,e.height/$],origin:[r[0],r[3]]}),a=new Float32Array(t.length*2);for(let e=0;e<t.length;e++)a.set(I(Q,$,r,e%Q,Math.floor(e/Q)),e*2);return{grid:i,seeds:t,medium:n,centers:a,cellIndex:F(a),source:85}},build(e,t,n){let{grid:r}=t,i=e.upload(`medium`,`float32`,t.medium),a=e.allocate(`seed-mask`,`uint32`,t.seeds.length),o=e.upload(`parameters`,`float32`,V({},r)),s=e.allocate(`travel-times`,`float32`,t.seeds.length);return e.graph.add(new le({grid:r,medium:j(i.view,r,{id:`medium`,scale:1/3}),mediumKind:n.mediumKind===0?`speed`:`slowness`,seedMask:a.view,parameters:o.view,maximumIterations:n.maximumIterations,output:{travelTimes:s.view,validity:e.allocate(`validity`,`uint32`,t.seeds.length).view,status:{converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view}}})),{outputs:{medium:i,travelTimes:s},update:()=>{t.seeds.fill(0),t.seeds[t.source]=1,a.write(t.seeds)}}},interaction:{kind:`place`,hint:`move the seed`,rest:[3.5/Q,2.5/$],resolve(e,{inputs:t}){let n=P(t.cellIndex,e.x,e.y,t.source),r=n!==t.source;return t.source=n,{rerun:r,glyphs:[{shape:`crosshair`,at:[t.centers[n*2],t.centers[n*2+1]]}],readout:`seed [${n%Q}, ${Math.floor(n/Q)}]`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.medium,columns:Q,rows:$,range:[1,3]},{layer:`raster`,values:e.travelTimes,columns:Q,rows:$,range:[0,ue],bands:30,alpha:.95}]});export{de as default};