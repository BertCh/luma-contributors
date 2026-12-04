import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,n,o as r,r as i,s as a,t as o}from"./spectral-unmixing-parameters-BFNQXQT6.js";import{d as s,n as c,r as l}from"./construction-snapshot-DoJVhTks.js";import{_ as u,v as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,o as p,t as m}from"./raster-kernel-utils-DFXVd3el.js";import{n as h}from"./dense-solve-wgsl-TACaV1qx.js";import{p as g}from"./wgsl-common-BKrfDSni.js";import{o as _,s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as y}from"./raster-binding-validation-DX5ukTOn.js";import{n as b,t as x}from"./spectral-fit-status-kernel-DH7y1NB7.js";import{n as S}from"./define-run-CmSjKmXo.js";import{M as C,N as w}from"./pointer-overlay-BrluZLp7.js";import{ll as T}from"./entry-preview-BpX85BBF.js";import{s as E}from"./labels-DCti69jO.js";function D(e){let t=e-1;return`
${g}
${h(t)}
const INVALID_VOLUME: f32 = -3e38;
alias SimplexRows = array<u32, ${e}>;
fn spectrumDifference(cell: u32, anchor: u32, band: u32, scale: f32) -> f32 {
  let value = readSpectrum(cell, band);
  let reference = readSpectrum(anchor, band);
  let difference = value - reference;
  if (finite(difference)) { return difference / scale; }
  return value / scale - reference / scale;
}
fn logSquaredVolumeFromVertex(rows: SimplexRows, vertexCount: u32, anchorIndex: u32) -> f32 {
  var gram: array<f32, ${t**2}>;
  let scale = state[stateOffset + SCALE];
  let dimensions = vertexCount - 1u;
  let anchor = rows[anchorIndex];
  for (var first = 0u; first < dimensions; first++) {
    let firstCell = rows[(anchorIndex + first + 1u) % vertexCount];
    for (var second = 0u; second <= first; second++) {
      let secondCell = rows[(anchorIndex + second + 1u) % vertexCount];
      var product = 0.0;
      for (var band = 0u; band < BAND_COUNT; band++) {
        product += spectrumDifference(firstCell, anchor, band, scale) *
          spectrumDifference(secondCell, anchor, band, scale);
      }
      gram[first * ${t}u + second] = product;
    }
  }
  // Diagonal equilibration makes the pivot test relative to the columns' own norms.
  var factorization = factorDenseCholesky_${t}(&gram, dimensions, true, 1e-6);
  if (factorization.status != 0u) { return INVALID_VOLUME; }
  let volume = getDenseCholeskyLogDeterminant_${t}(&gram, &factorization);
  return select(INVALID_VOLUME, volume, finite(volume));
}
fn logSquaredVolume(rows: SimplexRows, vertexCount: u32) -> f32 {
  // Changing the base vertex preserves the exact volume, but changes the conditioning of D'D.
  // Keep the original order for ordinary candidates and try other vertices on pivot failure.
  for (var anchorIndex = 0u; anchorIndex < vertexCount; anchorIndex++) {
    let volume = logSquaredVolumeFromVertex(rows, vertexCount, anchorIndex);
    if (volume != INVALID_VOLUME) { return volume; }
  }
  return INVALID_VOLUME;
}
fn includesCell(rows: SimplexRows, length: u32, cell: u32) -> bool {
  for (var vertex = 0u; vertex < length; vertex++) {
    if (rows[vertex] == cell) { return true; }
  }
  return false;
}`}function O(e,r,a,o){let{bandCount:c,cellCount:l,endmemberCount:u,output:d}=a,p=`GPURasterEndmemberDiscovery`,h=5+u,g=h+l;y(e,r,[],{"endmember search state":g*4});let S=s(e,`${r}-state`,`float32`,g),C=_(e,{id:`${r}-dispatch`,operation:p,shapes:[[1]]}),w=f(`state`,S,!0),T=[f(`values`,a.values),f(`parameters`,a.parameters),...a.mask?[f(`mask`,a.mask)]:[],w],E=`
${t(l,c,!!a.mask,!1)}
${x}
${i}
const SCALE: u32 = 4u;
const ROWS: u32 = 5u;
const USABLE: u32 = ${h}u;
const ENDMEMBER_COUNT: u32 = ${u}u;
${D(u)}`,O=[v(e,{id:`${r}-initialize`,operation:p,invocationCount:1,bindings:[...T,C.binding],declarations:E+n,body:`
${C.disarmWGSL}
state[stateOffset + FIT_VALID] = 0.0;
state[stateOffset + ITERATION_COUNT] = 0.0;
state[stateOffset + CONVERGED] = 0.0;
var simplex: SimplexRows;
var anchorKey = 0xffffffffu;
var usableCount = 0u;
var scale = 0.0;
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  let usable = usableSpectrum(cell);
  state[stateOffset + USABLE + cell] = select(0.0, 1.0, usable);
  if (!usable) { continue; }
  let key = spectralRandomWord(cell, 705u);
  if (usableCount == 0u || key < anchorKey) { simplex[0] = cell; anchorKey = key; }
  usableCount++;
  for (var band = 0u; band < BAND_COUNT; band++) {
    scale = max(scale, abs(readSpectrum(cell, band)));
  }
}
state[stateOffset + INVALID_COUNT] = f32(CELL_COUNT - usableCount);
if (!validTolerance(readTolerance()) || usableCount < ENDMEMBER_COUNT || scale <= 0.0) { return; }
state[stateOffset + SCALE] = scale;

for (var member = 1u; member < ENDMEMBER_COUNT; member++) {
  var bestCell = 0xffffffffu;
  var bestVolume = INVALID_VOLUME;
  for (var cell = 0u; cell < CELL_COUNT; cell++) {
    if (state[stateOffset + USABLE + cell] == 0.0 || includesCell(simplex, member, cell)) { continue; }
    simplex[member] = cell;
    let volume = logSquaredVolume(simplex, member + 1u);
    if (volume > bestVolume) { bestCell = cell; bestVolume = volume; }
  }
  if (bestCell == 0xffffffffu) { return; }
  simplex[member] = bestCell;
}

for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
  state[stateOffset + ROWS + member] = f32(simplex[member]);
}
state[stateOffset + FIT_VALID] = 1.0;
${C.armWGSL}`})];for(let t=0;t<o;t++)O.push(v(e,{id:`${r}-swap-${t}`,operation:p,invocationCount:1,...C.getGate(0),bindings:T,declarations:E,body:`
var simplex = SimplexRows(${Array.from({length:u},(e,t)=>`u32(state[stateOffset + ROWS + ${t}u])`).join(`, `)});
let incumbentVolume = logSquaredVolume(simplex, ENDMEMBER_COUNT);
var bestVolume = incumbentVolume;
var bestMember = 0u;
var bestCell = 0xffffffffu;
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  if (state[stateOffset + USABLE + cell] == 0.0 || includesCell(simplex, ENDMEMBER_COUNT, cell)) { continue; }
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let oldCell = simplex[member];
    simplex[member] = cell;
    let volume = logSquaredVolume(simplex, ENDMEMBER_COUNT);
    simplex[member] = oldCell;
    if (volume > bestVolume) { bestVolume = volume; bestCell = cell; bestMember = member; }
  }
}
state[stateOffset + ITERATION_COUNT] += 1.0;
if (bestCell == 0xffffffffu || bestVolume - incumbentVolume <= log(1.0 + readTolerance())) {
  state[stateOffset + CONVERGED] = 1.0;
} else {
  state[stateOffset + ROWS + bestMember] = f32(bestCell);
}`}),v(e,{id:`${r}-gate-${t}`,operation:p,invocationCount:1,bindings:[f(`state`,S),C.binding],declarations:x,body:`if (state[stateOffset + CONVERGED] != 0.0) { ${C.disarmWGSL} }`}));return O.push(v(e,{id:`${r}-publish-fit`,operation:p,invocationCount:u,bindings:[f(`state`,S),f(`values`,a.values),f(`endmembers`,d.endmembers,!0),f(`sourceCellRows`,d.sourceCellRows,!0),f(`validity`,d.validity,!0)],declarations:`
${m}
${x}
const BAND_COUNT: u32 = ${c}u;
const ROWS: u32 = 5u;`,body:`
let usableFit = state[stateOffset + FIT_VALID] != 0.0;
if (index == 0u) { validity[validityOffset] = u32(usableFit); }
var cell = 0xffffffffu;
if (usableFit) { cell = u32(state[stateOffset + ROWS + index]); }
sourceCellRows[sourceCellRowsOffset + index] = cell;
for (var band = 0u; band < BAND_COUNT; band++) {
  var value = missing();
  if (usableFit) { value = values[valuesOffset + cell * BAND_COUNT + band]; }
  endmembers[endmembersOffset + index * BAND_COUNT + band] = value;
}`}),b(e,r,p,S,d.status,d.status.approximation)),O}var k=class{id;props;maximumIterations;estimatedCommandNodeCount;constructor(t){let n=c(t,[`id`,`cellCount`,`bandCount`,`endmemberCount`,`values`,`mask`,`parameters`,`maximumIterations`,`output`]);this.id=n.id??`raster-endmember-discovery`,e(this.id,n.output!==null&&typeof n.output==`object`,`output must contain endmembers, sourceCellRows, validity and status views`);let r=c(n.output,[`endmembers`,`sourceCellRows`,`validity`,`status`]);e(this.id,r.status!==null&&typeof r.status==`object`,`output.status must contain five uint32 scalar views`);let i=l(this.id,r.status,[...o,`approximation`]);this.props=Object.freeze({...n,output:Object.freeze({...r,status:i})}),this.maximumIterations=n.maximumIterations??16,this.estimatedCommandNodeCount=2*this.maximumIterations+3;let{id:s}=this,{cellCount:f,bandCount:p,endmemberCount:m}=n;u(s,`cellCount`,f,2,128),u(s,`bandCount`,p,1,32),u(s,`endmemberCount`,m,2,4),e(s,m<=f,`endmemberCount must be at most cellCount`),e(s,m<=p+1,`endmemberCount must be at most bandCount + 1`),u(s,`maximumIterations`,this.maximumIterations,0,32),d(s,this.estimatedCommandNodeCount),a(s,this.props,[[`output.endmembers`,r.endmembers,`float32`,p*m],[`output.sourceCellRows`,r.sourceCellRows,`uint32`,m],[`output.validity`,r.validity,`uint32`,1,!0],[`output.status.approximation`,i.approximation,`uint32`,1,!0]],[{inputs:[n.values],outputs:[r.endmembers,r.sourceCellRows,r.validity]},{inputs:[],outputs:Object.values(i)}],[],i)}getCommandNodes(e){let{id:t,props:n,maximumIterations:r}=this,{status:i,...a}=n.output;return p(t,e,[n.values,n.parameters,...n.mask?[n.mask]:[]],[...Object.values(a),...Object.values(i)]),O(e,t,n,r)}},A=[10,-5,8,14,-5,8,10,-2,12,11,-4,9,100,200,300,0,NaN,0],j=[1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1],M=S({parameters:T,rebuildOn:[`endmemberCount`,`maximumIterations`],caption:`Synthetic spectra plotted on the first two bands. The highlighted endmembers were selected using all three.`,createInputs({world:e}){let t=new Float32Array(8);for(let n=0;n<4;n++)t[n*2]=(.18+(A[n*3]-10)/4*.64)*e.width,t[n*2+1]=.24+(A[n*3+1]+5)/3*.55;return{points:t,index:w(t),pickedCell:-1}},build(e,t,{endmemberCount:n,maximumIterations:i}){let a=e.allocate(`source-cell-rows`,`uint32`,n),o=e.allocate(`iteration-count`,`uint32`,1),s=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new k({cellCount:A.length/3,bandCount:3,endmemberCount:n,maximumIterations:i,values:e.upload(`spectra`,`float32`,Float32Array.from(A)).view,mask:e.upload(`mask`,`uint32`,Uint32Array.from(j)).view,parameters:e.upload(`parameters`,`uint32`,r()).view,output:{sourceCellRows:a.view,endmembers:e.allocate(`endmembers`,`float32`,n*3).view,validity:s(`validity`),status:{iterationCount:o.view,converged:s(`converged`),iterationLimitReached:s(`iteration-limit-reached`),invalidCount:s(`invalid-count`),approximation:s(`approximation`)}}})),{outputs:{points:e.upload(`points`,`float32x2`,t.points),sourceCellRows:a,iterationCount:o}}},async afterRun({inputs:e,outputs:t,upload:n}){let r=await E(t.sourceCellRows);if(r.some(t=>t>=e.points.length/2))return;let i=new Float32Array(r.length*2);r.forEach((t,n)=>i.set(e.points.subarray(2*t,2*t+2),2*n));let a=r.length===2?1:r.length,o=new Float32Array(a*4);for(let e=0;e<a;e++){let t=(e+1)%r.length;o.set(i.subarray(2*e,2*e+2),4*e),o.set(i.subarray(2*t,2*t+2),4*e+2)}return{segments:n(`selected-simplex`,`float32x4`,o),selected:n(`selected-endmembers`,`float32x2`,i)}},interaction:{kind:`probe`,hint:`inspect a spectrum`,rest:[.34,.58],resolve(e,{inputs:t,outputs:n,peek:r}){let i=C(t.index,e.x,e.y,t.pickedCell);t.pickedCell=i;let a=r(n.sourceCellRows)?.includes(i),o=r(n.iterationCount)?.[0],s=A.slice(3*i,3*i+3).join(`, `);return{glyphs:[{shape:`ring`,at:[t.points[2*i],t.points[2*i+1]],radius:.035}],readout:`${s} · ${a?`selected`:`candidate`}${o===void 0?``:` · ${o} ${o===1?`round`:`rounds`}`}`}}},draw:({outputs:e,extra:t,theme:n})=>[{layer:`dots`,context:!0,positions:e.points,radius:6},...t?[{layer:`lines`,segments:t.segments,radius:3.5,color:[...n.categories[0],1]},{layer:`dots`,positions:t.selected,radius:9,color:[...n.categories[0],1]}]:[]]});export{M as default};