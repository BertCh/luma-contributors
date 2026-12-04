import{t as e}from"./spatial-statistics-bindings-Du05cp3H.js";import{a as t,l as n,n as r,s as i,t as a,u as o}from"./spatial-weights-loss-CW3ZOBX8.js";import{a as s,i as c,r as l,t as u}from"./gpu-spatial-weights-transform-BYNJZ3hr.js";import{t as d}from"./kernel-shape-name-CzYojROk.js";import{d as f}from"./construction-snapshot-DoJVhTks.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as h,j as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as v}from"./wgsl-common-BKrfDSni.js";import{t as y}from"./spatial-weights-aliases-KVlzJVdO.js";import{a as b,s as x}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{t as S}from"./gpu-chunked-spatial-weights-transpose-Cr8Em_JY.js";import{l as C}from"./spatial-context-DmS4L1rK.js";import{a as w,o as T,s as E}from"./weights-construction-snapshot-BSTQgOz3.js";import{n as D}from"./define-run-CmSjKmXo.js";import{f as O,r as k}from"./inputs-whB07slW.js";import{M as A,N as j}from"./pointer-overlay-BrluZLp7.js";import{fa as M}from"./entry-preview-BpX85BBF.js";import{S as N,d as P,h as F,i as I,n as L,p as R,u as z,v as B,x as V,y as H}from"./weights-D9RRnpbk.js";var U=`GPUChunkedSpatialWeightsTransform`;function W(e){return Object.fromEntries(Object.entries(e??{}).filter(([,e])=>e!==void 0))}var G=class{id;props;transformOutput;inputIncomplete;outputWeights;chunkTransforms;constructor(e){let t=w(e,[`id`,`operation`,`weights`,`output`,`doubleSum`,`kernel`,`bandwidth`,`spatialContext`]),a=e=>Array.isArray(e),s=t.output,c=s&&!a(s)?w(s,[`weights`,`status`]):void 0,f=s&&a(s)?s:c?.weights,p=Object.freeze({...t,output:f?Object.freeze([...f]):void 0,weights:T(t.weights),...t.spatialContext?{spatialContext:E(t.spatialContext)}:{}}),m=p.id??`chunked-spatial-weights-transform`;this.id=m,this.transformOutput=p.output,l(m,p.operation),p.kernel!==void 0&&d(m,p.kernel,[`gaussian`,`triangular`,`epanechnikov`,`quartic`,`uniform`]);let h=x(m,p.weights),{weights:v,output:S}=p;o(m,[v],!0);let D=n([v],m,!0);if(this.inputIncomplete=i(m,c?.status,[...b(v,!0),...Object.values(v.status??{}),...v.chunks.flatMap(e=>Object.values(e.weights.status??{})),...S??[],typeof p.bandwidth==`object`?p.bandwidth:void 0]),this.props=c?Object.freeze({...p,output:Object.freeze({weights:p.output,...c.status?{status:Object.freeze({inputIncomplete:this.inputIncomplete})}:{}})}):p,S&&S.length!==v.chunks.length)throw Error(`${m} output must hold one entry per chunk`);for(let e of S??[])e&&g(e,[`float32`],`${m} output`);let O=Object.fromEntries(v.chunks.map((e,t)=>[`chunk${t}.weights`,S?.[t]??e.weights.weights])),k=Object.fromEntries([...Object.entries(v.status??{}).map(([e,t])=>[`status.${e}`,t]),...v.chunks.flatMap((e,t)=>[[`chunk${t}.offsets`,e.weights.offsets],[`chunk${t}.neighbors`,e.weights.neighbors],[`chunk${t}.distances`,e.weights.distances],...Object.entries(e.weights.status??{}).map(([e,n])=>[`chunk${t}.status.${e}`,n]),...p.operation===`kernel`?[]:[[`chunk${t}.weights`,e.weights.weights]]])]);if(y(m,O,k,(e,t)=>e===t),p.operation===`average-reciprocal`)for(let[e,t]of v.chunks.entries())_(m,[S?.[e]],[t.weights.neighbors]);if(this.chunkTransforms=v.chunks.map((e,t)=>(v.spatialContext&&e.weights.spatialContext&&C(m,v.spatialContext,e.weights.spatialContext,{purpose:p.operation===`kernel`?`metric-results`:`coordinates`}),new u({...p,id:`${m}-chunk${t}`,weights:{...e.weights,status:void 0,spatialContext:e.weights.spatialContext??v.spatialContext,information:v.information||e.weights.information?{...v.information,...W(e.weights.information),rowCount:e.rowCount,provenance:{...v.information?.provenance,...W(e.weights.information?.provenance)}}:void 0},output:S?.[t],operation:p.operation===`double`||p.operation===`variance`||p.operation===`average-reciprocal`?`binary`:p.operation}))),p.operation===`average-reciprocal`&&this.chunkTransforms.some(e=>e.isInPlace()))throw Error(`${m} 'average-reciprocal' needs a separate output per chunk`);let A=v.information,j=p.operation===`binary`||p.operation===`double`||p.operation===`average-reciprocal`,M={rowCount:h,transform:p.operation===`average-reciprocal`?`symmetric`:p.operation,symmetric:A?.symmetric===!0&&j?!0:`unknown`,hasSelfWeights:A?.hasSelfWeights,provenance:{...A?.provenance,source:U,...p.operation===`kernel`&&typeof p.bandwidth==`number`?{radius:p.bandwidth}:{}}},N=r(m,v.chunks[0].weights.offsets,D,v.status?.complete);this.outputWeights={...v,information:M,status:N?{...v.status,complete:N}:v.status,chunks:v.chunks.map((e,t)=>({...e,weights:{...e.weights,spatialContext:this.chunkTransforms[t].outputWeights.spatialContext,weights:S?.[t]??e.weights.weights,information:{...this.chunkTransforms[t].outputWeights.information,transform:M.transform,symmetric:this.chunkTransforms[t].outputWeights.information?.symmetric===!0&&j?!0:`unknown`,rowCount:e.rowCount,provenance:{...this.chunkTransforms[t].outputWeights.information?.provenance,source:U}}}}))}}getCommandNodes(e){let{id:r,props:i,inputIncomplete:o}=this,s=n([i.weights],r,!0);h(r,e,[o]);let c=[...a(e,r,s,this.outputWeights.status?.complete),...t(e,r,s.complete,o)];return[...this.getTransformNodes(e),...c]}getTransformNodes(t){e(t,this.id,{chunks:this.props.weights.chunks.map((e,t)=>s({...this.props,weights:e.weights,output:this.transformOutput?.[t]}))},{"row scratch":this.props.operation===`average-reciprocal`?(this.props.weights.rowCount+1)*4:this.props.operation===`double`||this.props.operation===`variance`?this.props.weights.rowCount*4:0,"transpose scratch":this.props.operation===`average-reciprocal`?this.props.weights.chunks.reduce((e,t)=>e+t.weights.neighbors.length,0)*4:0});let{id:n,props:r}=this,{weights:i,operation:a}=r;if(h(n,t,[...b(i,!0),...Object.values(i.status??{}),...i.chunks.flatMap(e=>Object.values(e.weights.status??{})),...this.transformOutput??[],typeof r.bandwidth==`object`?r.bandwidth:void 0]),a===`row`||a===`binary`||a===`kernel`)return this.chunkTransforms.flatMap(e=>e.getCommandNodes(t));let o=i.rowCount,l=e=>this.chunkTransforms[e].isInPlace(),u=e=>{let t=i.chunks[e],n=l(e);return{source:n?`values`:`source`,bindings:[{name:`offsets`,view:t.weights.offsets,type:`u32`,access:`read`},...n?[{name:`values`,view:t.weights.weights,type:`f32`,access:`read_write`}]:[{name:`source`,view:t.weights.weights,type:`f32`,access:`read`},{name:`values`,view:this.transformOutput[e],type:`f32`,access:`read_write`}]]}};if(a===`average-reciprocal`)return this.getAverageReciprocalNodes(t);let d=f(t,`${n}-partials`,`float32`,o),g=f(t,`${n}-total`,`float32`,1),_=a===`variance`,y=e=>`var squares = 0.0;
  var sum = 0.0;
  var maximum = 0.0;
  for (var slot = begin; slot < end; slot++) {
    let value = ${e}[${e}Offset + slot];
    sum += value;
    squares += value * value;
    maximum = max(maximum, value);
  }
  var norm = sqrt(squares);
  var valid = norm > 0.0 && isFiniteFloat(norm) && isFiniteFloat(sum);
  var normalizationScale = 1.0;
  if ((!valid || squares < 1.1754943508222875e-38) && maximum > 0.0 && isFiniteFloat(maximum)) {
    normalizationScale = maximum;
    squares = 0.0;
    sum = 0.0;
    for (var slot = begin; slot < end; slot++) {
      let value = ${e}[${e}Offset + slot] / maximum;
      sum += value;
      squares += value * value;
    }
    norm = sqrt(squares);
    valid = norm > 0.0 && isFiniteFloat(norm) && isFiniteFloat(sum);
  }`,x=[];i.chunks.forEach((e,r)=>{let{source:i,bindings:o}=u(r),s=e=>`${i}[${i}Offset + ${e}]`;x.push(m(t,{id:`${n}-partials-chunk${r}`,operation:U,variant:`${a}-partials`,bindings:[...o,{name:`partials`,view:d,type:`f32`,access:`read_write`}],invocationCount:e.rowCount,declarations:`${v}\nconst WEIGHTS_ROW_START: u32 = ${e.rowStart}u;`,body:`let row = index + WEIGHTS_ROW_START;
  let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  ${_?`${y(i)}
  partials[partialsOffset + row] = select(0.0, sum / norm, valid);`:`var sum = 0.0;
  for (var slot = begin; slot < end; slot++) { sum += ${s(`slot`)}; }
  partials[partialsOffset + row] = sum;`}`}))}),x.push(...new p({id:`${n}-reduce`,input:d,output:g,operation:`sum`}).getCommandNodes(t));let S=_?`let totalValue = total[totalOffset];
  let scale = select(0.0, f32(ROWS) / totalValue, totalValue > 0.0 && isFiniteFloat(totalValue));`:`let totalValue = total[totalOffset];
  let normalization = getSpatialWeightsDoubleScale(totalValue, ${r.doubleSum===`rows`?`f32(ROWS)`:`1.0`});
  let scale = normalization.value;`;return i.chunks.forEach((e,i)=>{let{source:s,bindings:l}=u(i),d=e=>`${s}[${s}Offset + ${e}]`;x.push(m(t,{id:`${n}-apply-chunk${i}`,operation:U,variant:`${a}-apply`,bindings:[...l,{name:`total`,view:g,type:`f32`,access:`read`}],invocationCount:e.rowCount,declarations:`${v}\n${_?``:c}\nconst ROWS: u32 = ${o}u;`,body:`let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  ${S}
  ${_?`${y(s)}
  let rowScale = select(0.0, scale / norm, valid);`:`let rowScale = scale;`}
  for (var slot = begin; slot < end; slot++) {
    var value = ${d(`slot`)};
    ${_?`if (normalizationScale != 1.0) { value = value / normalizationScale; }`:``}
    var result = value * rowScale;
    ${_?``:`if (normalization.useScaledQuotient != 0u) {
      result = getScaledQuotient(value, totalValue, 1.0, 0i) * ${r.doubleSum===`rows`?`f32(ROWS)`:`1.0`};
    }`}
    values[valuesOffset + slot] = select(0.0, result, isFiniteFloat(result) && result >= 0.0);
  }`}))}),x}getAverageReciprocalNodes(e){let{id:t,props:n}=this,{weights:r}=n,i=r.rowCount,a=r.chunks.reduce((e,t)=>e+t.weights.neighbors.length,0),o={offsets:f(e,`${t}-reverse-offsets`,`uint32`,i+1),neighbors:f(e,`${t}-reverse-neighbors`,`uint32`,a),weights:f(e,`${t}-reverse-weights`,`float32`,a)},s=[...new S({id:`${t}-reverse`,weights:{rowCount:i,chunks:r.chunks.map(e=>({rowStart:e.rowStart,rowCount:e.rowCount,weights:{offsets:e.weights.offsets,neighbors:e.weights.neighbors,weights:e.weights.weights}}))},output:o}).getCommandNodes(e)];return r.chunks.forEach((n,r)=>{s.push(m(e,{id:`${t}-average-reciprocal-chunk${r}`,operation:U,variant:`average-reciprocal`,bindings:[{name:`offsets`,view:n.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.weights.neighbors,type:`u32`,access:`read`},{name:`source`,view:n.weights.weights,type:`f32`,access:`read`},{name:`values`,view:this.transformOutput[r],type:`f32`,access:`read_write`},{name:`reverseOffsets`,view:o.offsets,type:`u32`,access:`read`},{name:`reverseNeighbors`,view:o.neighbors,type:`u32`,access:`read`},{name:`reverseWeights`,view:o.weights,type:`f32`,access:`read`}],invocationCount:n.weights.neighbors.length,declarations:`${v}\n${c}\nconst ROWS: u32 = ${i}u;
const CHUNK_ROWS: u32 = ${n.rowCount}u;
const WEIGHTS_ROW_START: u32 = ${n.rowStart}u;`,body:`if (index >= offsets[offsetsOffset + CHUNK_ROWS]) {
    return;
  }
  var localRow = 0u;
  var high = CHUNK_ROWS;
  while (localRow + 1u < high) {
    let middle = (localRow + high) / 2u;
    if (offsets[offsetsOffset + middle] <= index) {
      localRow = middle;
    } else {
      high = middle;
    }
  }
  let row = localRow + WEIGHTS_ROW_START;
  let neighbor = neighbors[neighborsOffset + index];
  var reverse = 0.0;
  if (neighbor < ROWS) {
    // w_ji is entry j of row i of the transpose.
    var low = reverseOffsets[reverseOffsetsOffset + row];
    var upper = reverseOffsets[reverseOffsetsOffset + row + 1u];
    while (low < upper) {
      let middle = (low + upper) / 2u;
      let candidate = reverseNeighbors[reverseNeighborsOffset + middle];
      if (candidate == neighbor) {
        reverse = reverseWeights[reverseWeightsOffset + middle];
        break;
      }
      if (candidate < neighbor) {
        low = middle + 1u;
      } else {
        upper = middle;
      }
    }
  }
  values[valuesOffset + index] = averageSpatialWeights(source[sourceOffset + index], reverse);`}))}),s}},K=.1,q=[`row`,`binary`,`kernel`,`double`,`variance`],J=D({parameters:M,caption:`Row sums of the transformed weights, computed chunk by chunk.`,createInputs:({random:e,world:t})=>{let n=H(O(e,t,260,.1),t),r=B(n.positions,n.values);return{...r,index:j(r.positions),focus:{row:-1}}},build(e,t,n){let r=t.values.length,i=P(r,n.chunkCount),a=e.upload(`positions`,`float32x2`,t.positions),o=N(e,`band`,k(t.positions,K),i),s=o.chunks.map((t,n)=>e.allocate(`transformed-${n}`,`float32`,t.capacity));return e.graph.add(new G({operation:q[n.operation],weights:o.input,output:s.map(e=>e.view),kernel:`triangular`,bandwidth:n.bandwidth})),{outputs:{chunkStarts:o.chunks.map(e=>e.rowStart),boundaries:V(e,t.positions,o.chunks.map(e=>e.rowStart)),chunks:o.chunks.map((n,r)=>({positions:e.upload(`chunk-positions-${r}`,`float32x2`,t.positions.slice(n.rowStart*2,(n.rowStart+n.rowCount)*2)),rowSums:I(e,`transformed-${r}`,n,s[r]),links:L(e,`band-${r}`,n,a,{rowStart:n.rowStart})}))}}},rebuildOn:[`operation`,`bandwidth`,`chunkCount`],interaction:{kind:`probe`,hint:`hover a point`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=A(t.index,e.x,e.y,t.focus.row);if(t.focus.row=a,a<0)return{};let o=[t.positions[a*2],t.positions[a*2+1]],s=n.chunks.flatMap(e=>F(i(e.links),o)),c=z(n.chunkStarts,a),l=n.chunks[c-1],u=i(l.rowSums),d=u?u[a-n.chunkStarts[c-1]]:void 0;return{focus:a,glyphs:[{shape:`ring`,at:o,radius:r.bandwidth,dashed:!0},...R(o,s)],readout:`row ${a} (chunk ${c}) · ${s.length} links · sum ${d?.toFixed(2)??`-`}`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.boundaries,count:e.chunkStarts.length-1},...e.chunks.map(e=>({layer:`lines`,segments:e.links,color:[.6,.65,.85,.3],radius:1.1})),...e.chunks.map(e=>({layer:`dots`,positions:e.positions,values:e.rowSums,radius:3.6,range:[0,6]}))]});export{J as default};