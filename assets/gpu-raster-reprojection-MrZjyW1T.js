import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./raster-storage-preflight-7PdhsIKy.js";import{a as n,b as r,c as i,d as a,g as o,h as s,i as c,l,o as u,r as d,v as f,y as p}from"./raster-band-utils-CSuUYOxG.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{O as h,a as g,c as _,l as v,t as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as b}from"./raster-grid-004g_EJ0.js";import{p as x}from"./wgsl-common-BKrfDSni.js";import{d as S,n as C}from"./construction-snapshot-DoJVhTks.js";import{a as w,n as T}from"./raster-grid-metadata-DO6MhI3g.js";import{i as E,o as D,r as O,s as k}from"./raster-expansion-utils-Cvwnu3CN.js";import{i as A,n as j,r as M,t as N}from"./raster-reprojection-filters-CkrL1ytA.js";import{t as P}from"./gpu-reduction-3lRYdrui.js";var F=2147483647,I=`
let windowLeft = rasterWindow[rasterWindowOffset];
let windowTop = rasterWindow[rasterWindowOffset + 1u];
let windowWidth = rasterWindow[rasterWindowOffset + 2u];
let windowHeight = rasterWindow[rasterWindowOffset + 3u];`;function L(e){let t=M(e);return`
fn reprojectionSupport(coordinate: f32) -> vec2i {
  let baseCoordinate = floor(coordinate);
  let base = i32(baseCoordinate);
  ${t?`
  let fullSupport = vec2i(base + (${t.firstOffset}), base + ${t.lastOffset});
  return select(fullSupport, vec2i(base), coordinate == baseCoordinate);`:e===`nearest`?`return vec2i(base + select(0, 1, fract(coordinate) >= 0.5));`:`return vec2i(base, i32(ceil(coordinate)));`}
}`}function R(e,t,n,r,i,a){let o=`GPURasterTileReprojection`,s=[`left`,`top`,`right`,`bottom`].map((n,r)=>({name:n,operation:r<2?`min`:`max`,candidates:S(e,`${t}-${n}-candidates`,`uint32`,a.invocationCount),result:S(e,`${t}-${n}`,`uint32`,1)})),c=m(e,{...a,id:`${t}-candidates`,operation:o,bindings:[...a.bindings,{name:`coordinates`,view:n.coordinates,type:`f32`,access:`read_write`},...s.map(({name:e,candidates:t})=>({name:e,view:t,type:`u32`,access:`read_write`}))],declarations:`${a.declarations}\n${L(i)}`,body:`${a.body}
// The lower sentinel is above the last source index. Upper bounds are exclusive, so
// zero is neutral for the corresponding max reduction, including when every row is invalid.
var lower = vec2u(${r.width}u, ${r.height}u);
var upper = vec2u(0u);
let usable = valid && abs(column) <= ${j}.0 && abs(row) <= ${j}.0;
let missing = bitcast<f32>(0x7fc00000u | (index & 0u));
coordinates[coordinatesOffset + 2u * index] = select(missing, column, usable);
coordinates[coordinatesOffset + 2u * index + 1u] = select(missing, row, usable);
if (usable) {
  let columnSupport = reprojectionSupport(column);
  let rowSupport = reprojectionSupport(row);
  let insideLower = max(vec2i(0), vec2i(columnSupport.x, rowSupport.x));
  let insideUpper = min(vec2i(${r.width}, ${r.height}), vec2i(columnSupport.y, rowSupport.y) + vec2i(1));
  if (all(insideLower < insideUpper)) {
    lower = vec2u(insideLower);
    upper = vec2u(insideUpper);
  }
}
left[leftOffset + index] = lower.x;
top[topOffset + index] = lower.y;
right[rightOffset + index] = upper.x;
bottom[bottomOffset + index] = upper.y;`}),l=s.flatMap(n=>new P({id:`${t}-reduce-${n.name}`,input:n.candidates,output:n.result,operation:n.operation}).getCommandNodes(e)),u=m(e,{id:`${t}-publish`,operation:o,invocationCount:1,bindings:[...s.map(({name:e,result:t})=>({name:e,view:t,type:`u32`,access:`read`})),{name:`rasterWindow`,view:n.bounds,type:`u32`,access:`read_write`},{name:`candidateOverflow`,view:n.candidateOverflow,type:`u32`,access:`read_write`}],body:`
let lower = vec2u(left[leftOffset], top[topOffset]);
let upper = vec2u(right[rightOffset], bottom[bottomOffset]);
var shape = vec2u(0u);
var overflow = false;
if (all(lower < upper)) {
  shape = upper - lower;
  overflow = shape.x > ${n.capacity}u / shape.y;
  if (overflow) { shape = vec2u(0u); }
}
let origin = select(vec2u(0u), lower, all(shape > vec2u(0u)));
rasterWindow[rasterWindowOffset] = origin.x;
rasterWindow[rasterWindowOffset + 1u] = origin.y;
rasterWindow[rasterWindowOffset + 2u] = shape.x;
rasterWindow[rasterWindowOffset + 3u] = shape.y;
candidateOverflow[candidateOverflowOffset] = u32(overflow);`});return[c,...l,u]}var z=[`nearest`,`bilinear`,`cubic`,`lanczos-3`];function B(t,n=new Float32Array(20)){let r=`getGPURasterReprojectionParameterValues`;l(r,n,20);let{sourceGrid:i,destinationGrid:a,inverseProjection:o}=t;p(r,i,a,o!==void 0),b(r,{grid:i,localOrigin:[i.affine[2],i.affine[5]]});let s=b(r,{grid:a,localOrigin:[a.affine[2],a.affine[5]]}),c=o?.destinationOrigin,u=o!==void 0,d=o?.precision===`double-single`?[i.affine[2],i.affine[5]]:[0,0],f=d.map(Math.fround),[m,h,g,_,v,y]=i.affine,[x,S,C,w,T,E]=a.affine,D=m*v-h*_,O=(v*x-h*w)/D,k=(v*S-h*T)/D,A=(m*w-_*x)/D,j=(m*T-_*S)/D,M=C-g,N=E-y,P=a.pixelInterpretation===`area`?.5:0,F=i.pixelInterpretation===`area`?.5:0,I=(v*M-h*N)/D+(O+k)*P-F,L=(m*N-_*M)/D+(A+j)*P-F,R=x*T-S*w,z=F*(m+h)-M,B=F*(_+v)-N,V=u?0:Math.min(a.width-1,Math.max(0,Math.round((T*z-S*B)/R-P))),H=u?0:Math.min(a.height-1,Math.max(0,Math.round((x*B-w*z)/R-P))),U=Float32Array.from([...u?[...s.parameterValues.subarray(2,6),C,E]:[O,k,A,j,O*V+k*H+I,A*V+j*H+L],...u?[v/D,-h/D,-_/D,m/D]:[0,0,0,0],0,u&&o.precision!==`double-single`?(c?.[0]??0)-i.affine[2]:0,u&&o.precision!==`double-single`?(c?.[1]??0)-i.affine[5]:0,f[0],d[0]-f[0],f[1],d[1]-f[1],3,V,H]);return e(r,U.every(Number.isFinite),`grid affine origins and differences must be finite in float32`),u&&e(r,U[6]*U[9]-U[7]*U[8]!==0,`sourceGrid.affine inverse must remain invertible in float32`),n.set(U),n}function V(e){let t=C(e,[`id`,`sourceGrid`,`destinationGrid`,`input`,`inverseProjection`,`method`,`noDataPolicy`,`parameters`,`output`]);return Object.freeze({...t,input:i(t.input),sourceGrid:T(t.sourceGrid),destinationGrid:T(t.destinationGrid),output:C(t.output,[`values`,`validity`,`labels`])})}function H(e,{id:t,buffer:n}){return e.importBuffer({id:t,byteLength:n.byteLength,usage:n.usage},n)}var U=class{id;props;projectionShader;mosaicWindow;initialAffineParameterValues;projectionParameters;projectionParameterBuffer;projectionParameterView;registeredPasses=new Set;transientBuffers=new Map;parameterCleanupPending=!1;affineParameters;affineParameterBuffer;affineParameterView;parameterDevice;failedParameterAllocation;terminalParameterCleanupErrors=[];constructor(t){let n=V(t);this.id=n.id??`raster-reprojection`,this.mosaicWindow=G.get(t),o(this.id,`method`,n.method??`bilinear`,z),o(this.id,`noDataPolicy`,n.noDataPolicy??`propagate`,[`propagate`,`renormalize`]),this.props=n,r(this.id,n.input,n.sourceGrid),E(this.id,`input`,n.input),D(this.id,n,{parameters:[`float32`],"output.values":[`float32`],"output.validity":[`uint32`],"output.labels":[`uint32`,`sint32`]},[`output.labels`,`parameters`]);let i=k(this.id,n.destinationGrid,[...d(n.input),...n.parameters?[n.parameters]:[]],Object.values(n.output));w(this.id,n.sourceGrid),(this.mosaicWindow||M(n.method??`bilinear`))&&K(this.id,n.sourceGrid),n.parameters&&f(this.id,n.parameters,20),O(n.output.values,i,this.id,`output.values`),O(n.output.validity,i,this.id,`output.validity`),n.output.labels&&(s(this.id,n.input,this.mosaicWindow?{...n.sourceGrid,width:this.mosaicWindow.capacity,height:1}:n.sourceGrid),e(this.id,n.method===`nearest`,`method must be nearest for output.labels (got ${n.method})`),e(this.id,n.output.labels.format===n.input.format,`output.labels.format must match input.format ${n.input.format} (got ${n.output.labels.format})`),O(n.output.labels,i,this.id,`output.labels`));let a=n.sourceGrid.affine;e(this.id,a[0]*a[4]-a[1]*a[3]!==0,`sourceGrid.affine must be invertible (nonzero determinant)`),this.projectionShader=u(this.id,n.sourceGrid,n.destinationGrid,n.inverseProjection);let c=B(n);n.parameters||(this.initialAffineParameterValues=c)}destroy(){this.parameterCleanupPending=!0;let e=[],t=this.projectionParameters||this.affineParameters||this.failedParameterAllocation?.state===`pending`,n=t=>{if(t)try{t.buffer.destroy()}catch(n){if(!t.buffer.destroyed)return e.push(n),t;this.terminalParameterCleanupErrors.push(n)}};this.projectionParameters=n(this.projectionParameters),this.projectionParameters||(this.projectionParameterBuffer=void 0,this.projectionParameterView=void 0),this.affineParameters=n(this.affineParameters),this.affineParameters||(this.affineParameterBuffer=void 0,this.affineParameterView=void 0),this.parameterDevice&&t&&g(this.parameterDevice);let r=this.failedParameterAllocation;if(r?.state===`terminal`?(this.terminalParameterCleanupErrors.push(r.error),this.failedParameterAllocation=void 0):r?.state===`released`&&(this.failedParameterAllocation=void 0),r?.state===`pending`&&e.push(r.error),this.terminalParameterCleanupErrors.length>0)throw AggregateError([...this.terminalParameterCleanupErrors,...e],`${this.id} parameter buffer cleanup failed permanently (${this.terminalParameterCleanupErrors.length} terminal, ${e.length} live pending)`);if(r?.state===`pending`||e.length>1)throw AggregateError(e,`${this.id} parameter buffer cleanup is pending for ${e.length} buffer(s). Call destroy() to retry`);if(e.length===1)throw e[0];this.parameterDevice=void 0,this.parameterCleanupPending=!1}createParameterBuffer(e,t){this.parameterDevice=e;try{return new y(e,t)}catch(e){throw this.failedParameterAllocation=_(t),this.parameterCleanupPending=this.failedParameterAllocation!==void 0,e}}getCommandNodes(r){e(this.id,!this.registeredPasses.has(`${this.id}-sample`),`getCommandNodes can run once; construct a new contributor for another graph`),e(this.id,!this.parameterCleanupPending,this.terminalParameterCleanupErrors.length>0||this.failedParameterAllocation?.state===`terminal`?`parameter buffer cleanup failed permanently`:`parameter buffer cleanup is pending. Call destroy() before retrying getCommandNodes`);let{id:i,props:o}=this,s=this.mosaicWindow,l=o.sourceGrid,u=o.destinationGrid,f=u.width*u.height,p=this.projectionShader,h=p?o.inverseProjection.packParameters():void 0,g=[...d(o.input),o.parameters,...v(o.output),s?.coordinates,s?.bounds,s?.candidateOverflow];if(t(r,i,g,{"canonical band planes":s?0:l.width*l.height*Float32Array.BYTES_PER_ELEMENT,"projection parameters":h?.byteLength??0,"affine parameters":this.initialAffineParameterValues?.byteLength??0}),o.input.storage.kind===`texture`&&a(i,r,o.input,[]),o.parameters||(this.affineParameters??=this.createParameterBuffer(r.device,{id:`${i}-affine-parameters`,format:`float32`,length:20,values:this.initialAffineParameterValues})),h&&!this.projectionParameterBuffer)try{this.projectionParameters=this.createParameterBuffer(r.device,{id:`${i}-projection-parameters`,format:`uint32`,length:h.length,values:h}),this.projectionParameterBuffer=H(r,this.projectionParameters)}catch(e){let t=this.projectionParameters?`import`:`allocation`;try{this.destroy()}catch(n){throw AggregateError([e,n],`${i} projection parameter ${t} and cleanup failed`,{cause:e})}throw e}this.projectionParameterBuffer&&(this.projectionParameterView??=r.createDataView(this.projectionParameterBuffer,{format:`uint32`,length:this.projectionParameters.length}));let _=this.projectionParameterView,y=o.parameters;if(!y){let e=this.affineParameters;this.affineParameterBuffer??=H(r,e),this.affineParameterView??=r.createDataView(this.affineParameterBuffer,{format:`float32`,length:e.length}),y=this.affineParameterView}let b=o.output.labels!==void 0,S=o.input.format===`uint32`?`u32`:`i32`,C=s||W.has(this)?{band:o.input,nodes:[]}:b?n(r,i,o.input,l,this.transientBuffers):c(r,i,o.input,l,!0,this.transientBuffers),w=`let destinationColumn=f32(index%${u.width}u)${p?`+${u.pixelInterpretation===`area`?`0.5`:`0.0`}`:`-readAffine(18u)`};
let destinationRow=f32(index/${u.width}u)${p?`+${u.pixelInterpretation===`area`?`0.5`:`0.0`}`:`-readAffine(19u)`};
let destinationPosition=vec2f(readAffine(0u)*destinationColumn+readAffine(1u)*destinationRow+readAffine(4u), readAffine(2u)*destinationColumn+readAffine(3u)*destinationRow+readAffine(5u));`,T=p?`let projected=${p.entryPoint}(destinationPosition, 1u);
${o.inverseProjection.precision===`double-single`?`let relativeX=sub_fp64(projected.position.xy, vec2f(readAffine(13u), readAffine(14u)));
let relativeY=sub_fp64(projected.position.zw, vec2f(readAffine(15u), readAffine(16u)));
let position=vec2f(relativeX.x+relativeX.y, relativeY.x+relativeY.y);`:`let position=projected.position+vec2f(readAffine(11u), readAffine(12u));`}`:`let position=destinationPosition;`,E=[...p&&_?[{name:p.bindingName,view:_,type:`u32`,access:`read`}]:[],{name:`affine`,view:y,type:`f32`,access:`read`}],D=`${p?.source??``}\n${x}\nfn readAffine(slot: u32) -> f32 { return affine[affineOffset + slot]; }`,O=`${w}\n${T}\n${p?`let column=readAffine(6u)*position.x+readAffine(7u)*position.y-${l.pixelInterpretation===`area`?`0.5`:`0.0`};let row=readAffine(8u)*position.x+readAffine(9u)*position.y-${l.pixelInterpretation===`area`?`0.5`:`0.0`};`:`let column=position.x;let row=position.y;`}
var valid=readAffine(17u)==3.0&&isFiniteValue(column)&&isFiniteValue(row)${p?`&&projected.valid!=0u`:``};`,k=o.method??`bilinear`,j=M(k),N=(e,t)=>s?`${e}<i32(windowLeft)||${t}<i32(windowTop)||${e}>=i32(windowLeft+windowWidth)||${t}>=i32(windowTop+windowHeight)`:`${e}<0||${t}<0||${e}>=${l.width}||${t}>=${l.height}`,P=(e,t)=>s?`(u32(${t})-windowTop)*windowWidth+(u32(${e})-windowLeft)`:`u32(${t})*${l.width}u+u32(${e})`,F=P(`sampleColumn`,`sampleRow`),L=N(`sampleColumn`,`sampleRow`),z=s?`!(${L})`:`sampleColumn>=0&&sampleRow>=0&&sampleColumn<${l.width}&&sampleRow<${l.height}`,B=j?A(j,o.noDataPolicy,N,P):k===`nearest`?`let sampleColumn=i32(floor(column))+select(0,1,fract(column)>=0.5);let sampleRow=i32(floor(row))+select(0,1,fract(row)>=0.5);if(${L}){valid=false;}else{let sampleIndex=${F};valid=valid&&sourceValidity[sourceValidityOffset+sampleIndex]!=0u;${b?`label=source[sourceOffset+sampleIndex];total=f32(label);`:`total=source[sourceOffset+sampleIndex];`}weightSum=1.0;}`:`
if (valid) {
  let samplePosition = vec2f(column, row);
  let lowerCoordinate = floor(samplePosition);
  let upperCoordinate = ceil(samplePosition);
  let atCenter = samplePosition == lowerCoordinate;
  // Distances to the opposite lattice neighbors give the axis weights. Just below zero,
  // deriving the earlier weight from 1.0 minus the rounded later weight loses the tap.
  let earlierWeight = select(upperCoordinate - samplePosition, vec2f(1.0), atCenter);
  let laterWeight = samplePosition - lowerCoordinate;
  for (var rowOffset = 0; rowOffset < 2; rowOffset++) {
    if (rowOffset == 1 && atCenter.y) { continue; }
    let rowWeight = select(earlierWeight.y, laterWeight.y, rowOffset == 1);
    for (var columnOffset = 0; columnOffset < 2; columnOffset++) {
      if (columnOffset == 1 && atCenter.x) { continue; }
      // Keep geometric support for strict validity even if the weight product underflows.
      let weight = rowWeight * select(earlierWeight.x, laterWeight.x, columnOffset == 1);
      let sampleColumn = i32(lowerCoordinate.x) + columnOffset;
      let sampleRow = i32(lowerCoordinate.y) + rowOffset;
      var sampleValid = ${z};
      if (sampleValid) {
        let sampleIndex = ${F};
        sampleValid = sourceValidity[sourceValidityOffset + sampleIndex] != 0u;
        if (sampleValid) {
          total += weight * source[sourceOffset + sampleIndex];
          weightSum += weight;
        }
      }
      ${o.noDataPolicy===`renormalize`?``:`valid = valid && sampleValid;`}
    }
  }
}`,V=s?`${I}
let projectedColumn = coordinates[coordinatesOffset + 2u * index];
let projectedRow = coordinates[coordinatesOffset + 2u * index + 1u];
var valid = isFiniteValue(projectedColumn) && isFiniteValue(projectedRow) && windowWidth != 0u;
let column = select(0.0, projectedColumn, valid);
let row = select(0.0, projectedRow, valid);`:O,U=j?`usableWeight`:`weightSum>0.0`,G=[...s?R(r,`${i}-window`,s,l,k,{invocationCount:f,bindings:E,declarations:D,modules:p?.modules,defines:p?.defines,body:O}):[],...C.nodes,m(r,{id:`${i}-sample`,operation:`GPURasterReprojection`,invocationCount:f,bindings:[...s?[{name:`coordinates`,view:s.coordinates,type:`f32`,access:`read`},{name:`rasterWindow`,view:s.bounds,type:`u32`,access:`read`}]:E,{name:`source`,view:C.band.storage.values,type:b?S:`f32`,access:`read`},{name:`sourceValidity`,view:C.band.validity,type:`u32`,access:`read`},{name:`values`,view:o.output.values,type:`f32`,access:`read_write`},{name:`validity`,view:o.output.validity,type:`u32`,access:`read_write`},...o.output.labels?[{name:`labels`,view:o.output.labels,type:S,access:`read_write`}]:[]],declarations:`${s?x:D}${j?`\n${j.source}`:``}`,modules:s?void 0:p?.modules,defines:s?void 0:p?.defines,body:`${V}var total=0.0;var weightSum=0.0;${b?`var label:${S}=0;`:``}
${B}
valid=valid&&${U};let result=total/select(1.0,weightSum,${U});valid=valid&&isFiniteValue(result);values[valuesOffset+index]=select(bitcast<f32>(0x7fc00000u | (index & 0u)),result,valid);validity[validityOffset+index]=u32(valid);${b?`labels[labelsOffset+index]=label;`:``}`})];return this.registeredPasses.add(`${i}-sample`),G}},W=new WeakSet,G=new WeakMap;function K(e,t){h(e,`sourceGrid.width`,t.width,N),h(e,`sourceGrid.height`,t.height,N)}function q(e,t){G.set(e,t);try{return new U(e)}finally{G.delete(e)}}function J(e){let t=new U(e);return W.add(t),t}export{B as a,I as c,q as i,z as n,K as o,J as r,F as s,U as t};