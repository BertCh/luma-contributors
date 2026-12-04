import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{s as i,u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as o,O as s,_ as c,f as l,j as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./masked-weak-components-ByeQee3s.js";import{i as f,l as p}from"./terrain-processing-utils-CjmoxC_q.js";import{a as m,n as h}from"./raster-grid-metadata-DO6MhI3g.js";import{c as g,d as _,f as v,i as y,n as b,r as x}from"./raster-band-utils-CSuUYOxG.js";import{n as S}from"./define-run-CmSjKmXo.js";import{h as C,i as w,s as T}from"./terrain-CcCFv0Z5.js";import{L as E}from"./entry-preview-BpX85BBF.js";var ee={jumpCount:0,repairedPixelCount:1,shiftedComponentCount:2,remainingJumpCount:3,converged:4},D=4294967295;function O(e){return l(e,32)}var k=127,A=16,j=8,M=0,N=1,P=2,F=4,I=`0xffffffffu`;function L(e,t){let n=Math.round((e??t)*100);return Math.abs((e??t)*100-n)<1e-9?n:void 0}var R=class{id;props;maximumComponentIterations;agreementPercent;maximumComponentPercent;constructor(t){let i=n(t,[`id`,`grid`,`elevation`,`step`,`jump`,`tolerance`,`agreement`,`maximumComponentFraction`,`maximumComponentIterations`,`output`]),a=i.id??`terrain-spike-repair`,o=r(a,i.output,[`values`,`validity`,`labels`,`statistics`,`status`],`output`),s=Object.freeze({...i,grid:h(i.grid),elevation:Object.freeze(g(i.elevation)),output:Object.freeze({...o,status:o.status&&r(a,o.status,[`converged`,`iterationLimitReached`])})});this.id=a,this.props=s;let{output:l}=s,d=m(a,s.grid),f=s.step??256,_=s.jump??200,y=s.tolerance??40;if(!Number.isFinite(f)||f<=0)throw Error(`${a} step must be finite and positive`);if(!Number.isFinite(_)||_<=0)throw Error(`${a} jump must be finite and positive`);if(!Number.isFinite(y)||y<=0||y>=f/2)throw Error(`${a} tolerance must be positive and less than step / 2`);let b=L(s.agreement,.8);if(b===void 0||b<=50||b>100)throw Error(`${a} agreement must be a multiple of 0.01 in (0.5, 1]`);let S=L(s.maximumComponentFraction,.25);if(S===void 0||S<1||S>100)throw Error(`${a} maximumComponentFraction must be a multiple of 0.01 in (0, 1]`);this.agreementPercent=b,this.maximumComponentPercent=S,this.maximumComponentIterations=s.maximumComponentIterations??32,c(a,`maximumComponentIterations`,this.maximumComponentIterations,1,1024),e(a,!!l.values,`output.values is required`),e(a,!!l.validity,`output.validity is required`);for(let[e,t,n]of[[`values`,l.values,`float32`],[`validity`,l.validity,`uint32`],...l.labels?[[`labels`,l.labels,`uint32`]]:[]])if(u(t,[n],`${a} output.${e}`),t.length!==d)throw Error(`${a} output.${e} must contain one value per pixel`);if(l.statistics&&(u(l.statistics,[`uint32`],`${a} output.statistics`),l.statistics.length<5))throw Error(`${a} output.statistics must contain at least 5 rows`);p(a,{converged:l.status?.converged,iterationLimitReached:l.status?.iterationLimitReached}),v(a,[l.values,l.validity,l.labels,l.statistics,l.status?.converged,l.status?.iterationLimitReached],x(s.elevation))}getCommandNodes(e){let{id:n,props:r}=this,{output:c}=r,{width:l,height:u}=r.grid,p=l*u;_(n,e,r.elevation,[]),o(n,e,[c.values,c.validity,c.labels,c.statistics,c.status?.converged,c.status?.iterationLimitReached]),s(n,`grid cells`,p,O(e.device));let m=j*p,h=`GPUTerrainSpikeRepair`,g=r.step??256,v=r.jump??200,x=r.tolerance??40,S=y(e,n,r.elevation,r.grid,!0),C=[...S.nodes],w=S.band.storage.values,T=S.band.validity,E=(r,i)=>t(e,`${n}-${r}`,`uint32`,i),L=E(`offsets`,p+1),R=E(`neighbors`,2*p),z=E(`labels`,p),B=E(`converged`,1),V=E(`component-size`,p),H=E(`seam-count`,p),U=E(`vote-count`,p),W=E(`agree-count`,p),G=E(`bit-count`,m),K=E(`scalars`,F),q=E(`shift-key`,p),J=c.statistics??E(`statistics`,5),Y=ee,X=`const WIDTH: u32 = ${l}u;
const HEIGHT: u32 = ${u}u;
const PIXEL_COUNT: u32 = ${p}u;
const NO_VERTEX: u32 = ${I};
const JUMP: f32 = ${a(v)};
const STEP: f32 = ${a(g)};
const INVERSE_STEP: f32 = ${a(1/g)};
const TOLERANCE: f32 = ${a(x)};
const BIT_COUNT: u32 = ${j}u;
${b}`,Z=`
fn isValidPixel(pixel: u32) -> bool {
  return validity[validityOffset + pixel] != 0u && isFiniteValue(values[valuesOffset + pixel]);
}
fn getNeighbor(pixel: u32, direction: u32) -> u32 {
  let column = pixel % WIDTH;
  let row = pixel / WIDTH;
  if (direction == 0u) { return select(NO_VERTEX, pixel + 1u, column + 1u < WIDTH); }
  if (direction == 1u) { return select(NO_VERTEX, pixel - 1u, column > 0u); }
  if (direction == 2u) { return select(NO_VERTEX, pixel + WIDTH, row + 1u < HEIGHT); }
  return select(NO_VERTEX, pixel - WIDTH, row > 0u);
}`,Q=`
// Biased step multiple k + 128 in 1..255 when the height difference votes, else 0.
fn getVoteKey(difference: f32) -> u32 {
  let multiple = round(difference * INVERSE_STEP);
  if (multiple == 0.0 || abs(multiple) > ${k}.0) { return 0u; }
  if (!(abs(difference - multiple * STEP) < TOLERANCE)) { return 0u; }
  return u32(i32(multiple) + 128);
}`;C.push(i(e,{id:`${n}-clear`,operation:h,variant:`clear`,bindings:[{name:`componentSize`,view:V,type:`u32`,access:`read_write`},{name:`seamCount`,view:H,type:`u32`,access:`read_write`},{name:`voteCount`,view:U,type:`u32`,access:`read_write`},{name:`agreeCount`,view:W,type:`u32`,access:`read_write`},{name:`bitCount`,view:G,type:`u32`,access:`read_write`},{name:`scalars`,view:K,type:`u32`,access:`read_write`},{name:`statistics`,view:J,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`const PIXEL_COUNT: u32 = ${p}u;`,body:`bitCount[bitCountOffset + index] = 0u;
  if (index < PIXEL_COUNT) {
    componentSize[componentSizeOffset + index] = 0u;
    seamCount[seamCountOffset + index] = 0u;
    voteCount[voteCountOffset + index] = 0u;
    agreeCount[agreeCountOffset + index] = 0u;
  }
  if (index < ${F}u) {
    scalars[scalarsOffset + index] = select(0u, 0xffffffffu, index == ${N}u);
  }
  if (index < 5u) {
    statistics[statisticsOffset + index] = 0u;
  }`})),C.push(i(e,{id:`${n}-graph`,operation:h,variant:`graph`,bindings:[{name:`values`,view:w,type:`f32`,access:`read`},{name:`validity`,view:T,type:`u32`,access:`read`},{name:`offsets`,view:L,type:`u32`,access:`read_write`},{name:`neighbors`,view:R,type:`u32`,access:`read_write`}],invocationCount:p+1,declarations:`${X}${Z}
fn getEdge(pixel: u32, direction: u32) -> u32 {
  let neighbor = getNeighbor(pixel, direction);
  if (neighbor == NO_VERTEX || !isValidPixel(pixel) || !isValidPixel(neighbor)) {
    return NO_VERTEX;
  }
  let difference = values[valuesOffset + pixel] - values[valuesOffset + neighbor];
  return select(NO_VERTEX, neighbor, abs(difference) <= JUMP);
}`,body:`offsets[offsetsOffset + index] = 2u * index;
  if (index < PIXEL_COUNT) {
    neighbors[neighborsOffset + 2u * index] = getEdge(index, 0u);
    neighbors[neighborsOffset + 2u * index + 1u] = getEdge(index, 2u);
  }`})),C.push(...d(e,{id:`${n}-components`,operation:h,nodeCount:p,offsets:L,neighbors:R,labels:z,converged:B,iterations:this.maximumComponentIterations})),C.push(i(e,{id:`${n}-sizes`,operation:h,variant:`sizes`,bindings:[{name:`values`,view:w,type:`f32`,access:`read`},{name:`validity`,view:T,type:`u32`,access:`read`},{name:`labels`,view:z,type:`u32`,access:`read`},{name:`componentSize`,view:V,type:`atomic<u32>`,access:`read_write`},{name:`statistics`,view:J,type:`atomic<u32>`,access:`read_write`}],invocationCount:Math.ceil(p/A),declarations:`${X}${Z}
const RUN_LENGTH: u32 = ${A}u;`,body:`var runLabel = NO_VERTEX;
  var runLength = 0u;
  var jumps = 0u;
  let first = index * RUN_LENGTH;
  for (var offset = 0u; offset < RUN_LENGTH; offset++) {
    let pixel = first + offset;
    if (pixel >= PIXEL_COUNT) {
      break;
    }
    if (!isValidPixel(pixel)) {
      continue;
    }
    let label = labels[labelsOffset + pixel];
    if (label < PIXEL_COUNT) {
      if (label == runLabel) {
        runLength++;
      } else {
        if (runLength > 0u) {
          atomicAdd(&componentSize[componentSizeOffset + runLabel], runLength);
        }
        runLabel = label;
        runLength = 1u;
      }
    }
    let value = values[valuesOffset + pixel];
    for (var direction = 0u; direction < 4u; direction += 2u) {
      let neighbor = getNeighbor(pixel, direction);
      if (neighbor != NO_VERTEX && isValidPixel(neighbor) &&
          abs(value - values[valuesOffset + neighbor]) > JUMP) {
        jumps++;
      }
    }
  }
  if (runLength > 0u) {
    atomicAdd(&componentSize[componentSizeOffset + runLabel], runLength);
  }
  if (jumps > 0u) {
    atomicAdd(&statistics[statisticsOffset + ${Y.jumpCount}u], jumps);
  }`})),C.push(i(e,{id:`${n}-main-size`,operation:h,variant:`main-size`,bindings:[{name:`componentSize`,view:V,type:`u32`,access:`read`},{name:`scalars`,view:K,type:`atomic<u32>`,access:`read_write`}],invocationCount:p,body:`let size = componentSize[componentSizeOffset + index];
  if (size > 0u) {
    atomicMax(&scalars[scalarsOffset + ${M}u], size);
    // Component sizes partition the valid pixels, so their sum is the valid pixel count: one
    // atomic per component instead of one per pixel on a single address.
    atomicAdd(&scalars[scalarsOffset + ${P}u], size);
  }`}),i(e,{id:`${n}-main-label`,operation:h,variant:`main-label`,bindings:[{name:`componentSize`,view:V,type:`u32`,access:`read`},{name:`scalars`,view:K,type:`atomic<u32>`,access:`read_write`}],invocationCount:p,body:`let size = componentSize[componentSizeOffset + index];
  if (size > 0u && size == atomicLoad(&scalars[scalarsOffset + ${M}u])) {
    atomicMin(&scalars[scalarsOffset + ${N}u], index);
  }`})),C.push(i(e,{id:`${n}-votes`,operation:h,variant:`votes`,bindings:[{name:`values`,view:w,type:`f32`,access:`read`},{name:`validity`,view:T,type:`u32`,access:`read`},{name:`labels`,view:z,type:`u32`,access:`read`},{name:`seamCount`,view:H,type:`atomic<u32>`,access:`read_write`},{name:`voteCount`,view:U,type:`atomic<u32>`,access:`read_write`},{name:`bitCount`,view:G,type:`atomic<u32>`,access:`read_write`}],invocationCount:Math.ceil(p/A),declarations:`${X}${Z}${Q}
const RUN_LENGTH: u32 = ${A}u;
var<private> runBits: array<u32, ${j}>;
var<private> runSeams: u32;
var<private> runVotes: u32;
// Adds the counters of the finished label run, one atomic per non-zero counter.
fn flushRun(label: u32) {
  if (runSeams > 0u) {
    atomicAdd(&seamCount[seamCountOffset + label], runSeams);
  }
  if (runVotes > 0u) {
    atomicAdd(&voteCount[voteCountOffset + label], runVotes);
    for (var bit = 0u; bit < BIT_COUNT; bit++) {
      if (runBits[bit] > 0u) {
        atomicAdd(&bitCount[bitCountOffset + label * BIT_COUNT + bit], runBits[bit]);
      }
    }
  }
  runSeams = 0u;
  runVotes = 0u;
  for (var bit = 0u; bit < BIT_COUNT; bit++) {
    runBits[bit] = 0u;
  }
}`,body:`var runLabel = NO_VERTEX;
  runSeams = 0u;
  runVotes = 0u;
  for (var bit = 0u; bit < BIT_COUNT; bit++) {
    runBits[bit] = 0u;
  }
  let first = index * RUN_LENGTH;
  for (var offset = 0u; offset < RUN_LENGTH; offset++) {
    let pixel = first + offset;
    if (pixel >= PIXEL_COUNT) {
      break;
    }
    if (!isValidPixel(pixel)) {
      continue;
    }
    let label = labels[labelsOffset + pixel];
    if (label >= PIXEL_COUNT) {
      continue;
    }
    if (label != runLabel) {
      if (runLabel != NO_VERTEX) {
        flushRun(runLabel);
      }
      runLabel = label;
    }
    let value = values[valuesOffset + pixel];
    for (var direction = 0u; direction < 4u; direction++) {
      let neighbor = getNeighbor(pixel, direction);
      if (neighbor == NO_VERTEX || !isValidPixel(neighbor) ||
          labels[labelsOffset + neighbor] == label) {
        continue;
      }
      runSeams++;
      let key = getVoteKey(value - values[valuesOffset + neighbor]);
      if (key == 0u) {
        continue;
      }
      runVotes++;
      for (var bit = 0u; bit < BIT_COUNT; bit++) {
        runBits[bit] += (key >> bit) & 1u;
      }
    }
  }
  if (runLabel != NO_VERTEX) {
    flushRun(runLabel);
  }`}));let $=`
// Majority-bit candidate key of a component, 0 when no bit has a majority.
fn getCandidateKey(label: u32) -> u32 {
  let votes = voteCount[voteCountOffset + label];
  var key = 0u;
  for (var bit = 0u; bit < BIT_COUNT; bit++) {
    if (bitCount[bitCountOffset + label * BIT_COUNT + bit] * 2u > votes) {
      key |= 1u << bit;
    }
  }
  return key;
}`;return C.push(i(e,{id:`${n}-agree`,operation:h,variant:`agree`,bindings:[{name:`values`,view:w,type:`f32`,access:`read`},{name:`validity`,view:T,type:`u32`,access:`read`},{name:`labels`,view:z,type:`u32`,access:`read`},{name:`voteCount`,view:U,type:`u32`,access:`read`},{name:`bitCount`,view:G,type:`u32`,access:`read`},{name:`agreeCount`,view:W,type:`atomic<u32>`,access:`read_write`}],invocationCount:Math.ceil(p/A),declarations:`${X}${Z}${Q}${$}
const RUN_LENGTH: u32 = ${A}u;`,body:`var runLabel = NO_VERTEX;
  var candidate = 0u;
  var runAgree = 0u;
  let first = index * RUN_LENGTH;
  for (var offset = 0u; offset < RUN_LENGTH; offset++) {
    let pixel = first + offset;
    if (pixel >= PIXEL_COUNT) {
      break;
    }
    if (!isValidPixel(pixel)) {
      continue;
    }
    let label = labels[labelsOffset + pixel];
    if (label >= PIXEL_COUNT) {
      continue;
    }
    if (label != runLabel) {
      if (runAgree > 0u) {
        atomicAdd(&agreeCount[agreeCountOffset + runLabel], runAgree);
      }
      runAgree = 0u;
      runLabel = label;
      candidate = getCandidateKey(label);
    }
    if (candidate == 0u) {
      continue;
    }
    let value = values[valuesOffset + pixel];
    for (var direction = 0u; direction < 4u; direction++) {
      let neighbor = getNeighbor(pixel, direction);
      if (neighbor == NO_VERTEX || !isValidPixel(neighbor) ||
          labels[labelsOffset + neighbor] == label) {
        continue;
      }
      if (getVoteKey(value - values[valuesOffset + neighbor]) == candidate) {
        runAgree++;
      }
    }
  }
  if (runAgree > 0u) {
    atomicAdd(&agreeCount[agreeCountOffset + runLabel], runAgree);
  }`})),C.push(i(e,{id:`${n}-decide`,operation:h,variant:`decide`,bindings:[{name:`componentSize`,view:V,type:`u32`,access:`read`},{name:`seamCount`,view:H,type:`u32`,access:`read`},{name:`voteCount`,view:U,type:`u32`,access:`read`},{name:`agreeCount`,view:W,type:`u32`,access:`read`},{name:`bitCount`,view:G,type:`u32`,access:`read`},{name:`scalars`,view:K,type:`u32`,access:`read`},{name:`converged`,view:B,type:`u32`,access:`read`},{name:`shiftKey`,view:q,type:`u32`,access:`read_write`}],invocationCount:p,declarations:`const PIXEL_COUNT: u32 = ${p}u;
const BIT_COUNT: u32 = ${j}u;
const AGREEMENT_PERCENT: u32 = ${this.agreementPercent}u;
const MAXIMUM_COMPONENT_PERCENT: u32 = ${this.maximumComponentPercent}u;${$}
// Exact 64-bit product of a u32 and a factor below 2^16, as (low, high) words: the percentage
// tests below would wrap in u32 for components or valid counts above about 42.9 million pixels.
fn getWideProduct(value: u32, factor: u32) -> vec2<u32> {
  let low = (value & 0xffffu) * factor;
  let high = (value >> 16u) * factor;
  let lowWord = low + (high << 16u);
  return vec2<u32>(lowWord, (high >> 16u) + select(0u, 1u, lowWord < low));
}
fn isWideLessOrEqual(left: vec2<u32>, right: vec2<u32>) -> bool {
  return left.y < right.y || (left.y == right.y && left.x <= right.x);
}`,body:`let size = componentSize[componentSizeOffset + index];
  let seams = seamCount[seamCountOffset + index];
  let key = getCandidateKey(index);
  let validCount = scalars[scalarsOffset + ${P}u];
  let mainLabel = scalars[scalarsOffset + ${N}u];
  let shift = converged[convergedOffset] != 0u && size > 0u && index != mainLabel &&
    isWideLessOrEqual(getWideProduct(size, 100u), getWideProduct(validCount, MAXIMUM_COMPONENT_PERCENT)) &&
    seams > 0u && key != 0u &&
    isWideLessOrEqual(getWideProduct(seams, AGREEMENT_PERCENT), getWideProduct(agreeCount[agreeCountOffset + index], 100u));
  shiftKey[shiftKeyOffset + index] = select(0u, key, shift);`})),C.push(i(e,{id:`${n}-shift`,operation:h,variant:`shift`,bindings:[{name:`values`,view:w,type:`f32`,access:`read`},{name:`validity`,view:T,type:`u32`,access:`read`},{name:`labels`,view:z,type:`u32`,access:`read`},{name:`shiftKey`,view:q,type:`u32`,access:`read`},{name:`converged`,view:B,type:`u32`,access:`read`},{name:`valuesOut`,view:c.values,type:`f32`,access:`read_write`},{name:`validityOut`,view:c.validity,type:`u32`,access:`read_write`},{name:`statistics`,view:J,type:`atomic<u32>`,access:`read_write`}],invocationCount:p,declarations:`${X}${Z}`,body:`if (index == 0u) {
    atomicStore(&statistics[statisticsOffset + ${Y.converged}u],
      select(0u, 1u, converged[convergedOffset] != 0u));
  }
  if (!isValidPixel(index)) {
    valuesOut[valuesOutOffset + index] = bitcast<f32>(0x7fc00000u | (index & 0u));
    validityOut[validityOutOffset + index] = 0u;
    return;
  }
  if (converged[convergedOffset] == 0u) {
    // Labelling stopped early: nothing is repaired and the pixel is marked, not copied.
    var infinityBits = 0x7f800000u;
    valuesOut[valuesOutOffset + index] = bitcast<f32>(infinityBits);
    validityOut[validityOutOffset + index] = 0u;
    return;
  }
  validityOut[validityOutOffset + index] = 1u;
  var value = values[valuesOffset + index];
  let label = labels[labelsOffset + index];
  var key = 0u;
  if (label < PIXEL_COUNT) {
    key = shiftKey[shiftKeyOffset + label];
  }
  if (key != 0u) {
    value = value - STEP * f32(i32(key) - 128);
    atomicAdd(&statistics[statisticsOffset + ${Y.repairedPixelCount}u], 1u);
    if (label == index) {
      atomicAdd(&statistics[statisticsOffset + ${Y.shiftedComponentCount}u], 1u);
    }
  }
  valuesOut[valuesOutOffset + index] = value;`})),c.labels&&C.push(i(e,{id:`${n}-publish-labels`,operation:h,variant:`labels`,bindings:[{name:`values`,view:w,type:`f32`,access:`read`},{name:`validity`,view:T,type:`u32`,access:`read`},{name:`labels`,view:z,type:`u32`,access:`read`},{name:`converged`,view:B,type:`u32`,access:`read`},{name:`labelsOut`,view:c.labels,type:`u32`,access:`read_write`}],invocationCount:p,declarations:`${X}${Z}`,body:`let unresolved = converged[convergedOffset] == 0u && isValidPixel(index);
  labelsOut[labelsOutOffset + index] =
    select(labels[labelsOffset + index], ${D}u, unresolved);`})),C.push(i(e,{id:`${n}-recount`,operation:h,variant:`recount`,bindings:[{name:`values`,view:c.values,type:`f32`,access:`read`},{name:`validity`,view:c.validity,type:`u32`,access:`read`},{name:`statistics`,view:J,type:`atomic<u32>`,access:`read_write`}],invocationCount:p,declarations:`${X}${Z}`,body:`if (!isValidPixel(index)) {
    return;
  }
  let value = values[valuesOffset + index];
  var count = 0u;
  for (var direction = 0u; direction < 4u; direction += 2u) {
    let neighbor = getNeighbor(index, direction);
    if (neighbor != NO_VERTEX && isValidPixel(neighbor) &&
        abs(value - values[valuesOffset + neighbor]) > JUMP) {
      count++;
    }
  }
  if (count > 0u) {
    atomicAdd(&statistics[statisticsOffset + ${Y.remainingJumpCount}u], count);
  }`})),C.push(i(e,{id:`${n}-recount-unresolved`,operation:h,variant:`recount-unresolved`,bindings:[{name:`converged`,view:B,type:`u32`,access:`read`},{name:`statistics`,view:J,type:`u32`,access:`read_write`}],invocationCount:1,body:`if (converged[convergedOffset] == 0u) {
    statistics[statisticsOffset + ${Y.remainingJumpCount}u] =
      statistics[statisticsOffset + ${Y.jumpCount}u];
  }`}),...f(e,{id:n,operation:h,source:B,ports:[{name:`converged`,view:c.status?.converged,expression:`source[sourceOffset]`},{name:`iterationLimitReached`,view:c.status?.iterationLimitReached,expression:`1u - source[sourceOffset]`}]})),C}destroy(){}},z=30,B=200,V=40,H=S({parameters:E,caption:`A damaged elevation tile in; the repaired tile out. Scenario: each damaged block is offset by one step plus up to 30 m, drawn at random; jump (200 m) and tolerance (40 m) are fixed.`,createInputs:async({random:e,world:t})=>{let n=await w(t,48),r=Array.from({length:12},()=>({column:Math.floor(e()*(n.columns-10)),row:Math.floor(e()*(n.rows-10)),width:3+Math.floor(e()*6),height:3+Math.floor(e()*6),offset:(e()<.5?-1:1)*(256+(e()*2-1)*z)}));return{...n,blocks:r}},build(e,t,n){let{grid:r,band:i,elevation:a,cellCount:o}=C(e,t),s=e.allocate(`repaired`,`float32`,o),c=e.allocate(`output-validity`,`uint32`,o),l=e.allocate(`statistics`,`uint32`,5);return e.graph.add(new R({grid:r,elevation:i,step:256,jump:B,tolerance:V,maximumComponentIterations:32,output:{values:s.view,validity:c.view,statistics:l.view}})),{outputs:{elevation:a,repaired:s},update:e=>{let n=Float32Array.from(t.elevation);for(let r of t.blocks.slice(0,e.spikeCount))for(let e=r.row;e<r.row+r.height;e++)for(let i=r.column;i<r.column+r.width;i++)n[e*t.columns+i]+=r.offset;a.write(n)}}},interaction:{kind:`swipe`,hint:`swipe damaged and repaired`,rest:[.5,.5],resolve:(e,{values:t})=>({curtain:e.x,glyphs:[{shape:`curtain`,x:e.x}],readout:`damaged | repaired · ${t.spikeCount} blocks shifted`})},draw:({inputs:e,outputs:t,interaction:n,world:r})=>{let i=n.curtain??r.width/2,a={range:[650,2300],hillshade:.6,elevation:60};return[T(e,t.elevation,{...a,clip:{side:`left`,x:i}}),T(e,t.repaired,{...a,clip:{side:`right`,x:i}})]}});export{H as default};