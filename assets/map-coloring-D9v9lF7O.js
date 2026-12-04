import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as i,D as a,j as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{c,i as l,l as u,r as d,s as f,u as p}from"./iteration-gate-nodes-BSiTEyn-.js";import{t as m}from"./hash-uint32-wL4xFYeV.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as g}from"./geographic-distribution-validation-BXgIOa9a.js";import{r as _}from"./geometry-storage-validation-B30NLr5Y.js";import{a as v,c as y,i as b,t as x}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{r as S}from"./chunked-weights-kernels-ClytEkIa.js";import{o as C}from"./weights-construction-snapshot-BSTQgOz3.js";import{n as w}from"./define-run-CmSjKmXo.js";import{h as T,u as E}from"./inputs-whB07slW.js";import{L as D}from"./pointer-overlay-BrluZLp7.js";import{Bf as O}from"./entry-preview-BpX85BBF.js";var k=`GPUMapColoring`,A=`
  if (otherDegree != rowDegree) {
    return otherDegree > rowDegree;
  }`,j=4294967295;function M(e={}){let t=e.seed??0;if(!Number.isInteger(t)||t<0||t>4294967295)throw Error(`GPUMapColoring seed must be a uint32`);return Uint32Array.of(t)}var N=class{id;props;maximumIterations;priority;constructor(e){let n=t(e,[`id`,`weights`,`parameters`,`maximumIterations`,`priority`,`output`]),r=t(n.output,[`colors`,`colorCount`,`conflictCount`,`status`]),i=Object.freeze({...n,weights:C(n.weights),output:Object.freeze({...r,...r.status?{status:t(r.status,[`converged`,`iterationCount`])}:{}})}),a=i.id??`map-coloring`;if(this.id=a,this.props=i,this.maximumIterations=i.maximumIterations??64,p(a,`maximumIterations`,this.maximumIterations),this.priority=i.priority??`largest-degree-first`,this.priority!==`largest-degree-first`&&this.priority!==`random`)throw Error(`${a} priority must be 'largest-degree-first' or 'random'`);let c=y(a,i.weights),{output:l}=i;if(o(i.parameters,[`uint32`],`${a} parameters`),i.parameters.length<1)throw Error(`${a} parameters must hold 1 uint32`);if(o(l.colors,[`uint32`],`${a} output.colors`),l.colors.length!==c)throw Error(`${a} output.colors length must equal the weights row count`);for(let[e,t]of[[`colorCount`,l.colorCount],[`conflictCount`,l.conflictCount],[`status.converged`,l.status?.converged],[`status.iterationCount`,l.status?.iterationCount]])if(t&&(o(t,[`uint32`],`${a} output.${e}`),t.length<1))throw Error(`${a} output.${e} must hold one uint32`);s(a,P(l),[...v(i.weights),i.parameters]),g(a,{},{colors:l.colors,colorCount:l.colorCount,conflictCount:l.conflictCount,converged:l.status?.converged,iterationCount:l.status?.iterationCount},[{reads:{},writes:{colors:l.colors,colorCount:l.colorCount}},{reads:{},writes:{converged:l.status?.converged,iterationCount:l.status?.iterationCount}}]),_(a,[l.colors],[l.conflictCount])}getCommandNodes(t){let{id:o,props:s,maximumIterations:p,priority:g}=this,{weights:_,parameters:y,output:b}=s,{colors:C}=b,w=x(_);h(t,o,{parameters:y,...Object.fromEntries(P(b).map((e,t)=>[`output.${t}`,e])),...Object.fromEntries(w.flatMap((e,t)=>[[`offsets.${t}`,e.weights.offsets],[`neighbors.${t}`,e.weights.neighbors]]))});for(let[e,n]of[[`color iteration status scratch`,16],[`color indirect dispatch scratch`,12],[`color count scratch`,4],...g===`largest-degree-first`&&!w[0].isWhole?[[`color degree scratch`,C.length*4]]:[]])i(t.device,o,e,n,`reduce row count`);a(o,t,[...v(_),y,...P(b)]);let T=C.length,E=c(t,`${o}-rounds`,k,T),D=b.colorCount??e(t,`${o}-color-count`,`uint32`,1),O=g===`largest-degree-first`,M=`const UNCOLORED: u32 = ${j}u;

${m}
fn priorityHash(value: u32, seed: u32) -> u32 {
  return hashUint32(value ^ seed);
}

// True when row 'other' is claimed before row 'index' (a strict total order: no two rows tie).
fn outranks(other: u32, otherDegree: u32, index: u32, rowDegree: u32, seed: u32) -> bool {${O?A:``}
  let otherHash = priorityHash(other, seed);
  let rowHash = priorityHash(index, seed);
  return otherHash > rowHash || (otherHash == rowHash && other < index);
}`,N=[r(t,{id:`${o}-colors-clear`,operation:k,view:C,type:`u32`,value:`${j}u`}),r(t,{id:`${o}-color-count-clear`,operation:k,view:D,type:`u32`,value:`0u`,componentCount:1}),f(t,{id:`${o}-rounds-reset`,operation:k,state:E})],F=O&&!w[0].isWhole?e(t,`${o}-degrees`,`uint32`,T):void 0;F&&N.push(...w.map(e=>n(t,{id:`${o}-degrees${e.idSuffix}`,operation:k,variant:`degrees`,bindings:[{name:`offsets`,view:e.weights.offsets,type:`u32`,access:`read`},{name:`degrees`,view:F,type:`u32`,access:`read_write`}],invocationCount:e.rowCount,declarations:e.constantsWGSL,body:`degrees[degreesOffset + WEIGHTS_ROW_START + index] = offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index];`})));for(let e=0;e<p;e++){let r=`${o}-round-${e}`,i=u(E,r);N.push(...w.map(e=>{let a=O?F?`degrees[degreesOffset + other]`:`offsets[offsetsOffset + other + 1u] - offsets[offsetsOffset + other]`:`0u`;return n(t,{id:`${r}-select${e.idSuffix}`,operation:k,variant:`select-apply`,bindings:[{name:`offsets`,view:e.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.weights.neighbors,type:`u32`,access:`read`},{name:`parameters`,view:y,type:`u32`,access:`read`},{name:`colors`,view:C,type:`atomic<u32>`,access:`read_write`},{name:`status`,view:E.status,type:`atomic<u32>`,access:`read_write`},{name:`colorCount`,view:D,type:`atomic<u32>`,access:`read_write`},...F?[{name:`degrees`,view:F,type:`u32`,access:`read`}]:[]],invocationCount:e.rowCount,declarations:`${M}${e.constantsWGSL?`\n${e.constantsWGSL}`:``}`,body:S(o,e,e=>`if (atomicLoad(&colors[colorsOffset + index]) != UNCOLORED) {
    return;
  }
  let begin = ${e(`index`)};
  let end = ${e(`index`,1)};
  let seed = parameters[parametersOffset];
  let rowDegree = ${O?`end - begin`:`0u`};
  // One neighbor pass finds both a blocking (uncolored, higher-priority) neighbor and the used
  // colors of the first 32-color window.
  var used = 0u;
  var blocked = false;
  for (var slot = begin; slot < end; slot++) {
    let other = neighbors[neighborsOffset + slot];
    if (other == index) {
      continue;
    }
    let color = atomicLoad(&colors[colorsOffset + other]);
    if (color == UNCOLORED) {
      let otherDegree = ${a};
      if (outranks(other, otherDegree, index, rowDegree, seed)) {
        blocked = true;
        break;
      }
    } else if (color < 32u) {
      used = used | (1u << color);
    }
  }
  if (blocked) {
    atomicStore(&status[statusOffset], 1u);
    return;
  }
  var chosen = UNCOLORED;
  if (used != 0xffffffffu) {
    chosen = firstTrailingBit(~used);
  } else {
    // Rare: 32 or more colors used around this row; scan the following windows.
    var base = 32u;
    for (var window = 1u; window <= (end - begin) / 32u; window++) {
      var windowUsed = 0u;
      for (var slot = begin; slot < end; slot++) {
        let other = neighbors[neighborsOffset + slot];
        let color = atomicLoad(&colors[colorsOffset + other]);
        if (other != index && color != UNCOLORED && color >= base && color < base + 32u) {
          windowUsed = windowUsed | (1u << (color - base));
        }
      }
      if (windowUsed != 0xffffffffu) {
        chosen = base + firstTrailingBit(~windowUsed);
        break;
      }
      base += 32u;
    }
  }
  if (chosen != UNCOLORED) {
    atomicStore(&colors[colorsOffset + index], chosen);
    atomicMax(&colorCount[colorCountOffset], chosen + 1u);
  }`),condition:i.condition,extraResources:i.extraResources})}),l(t,{id:`${r}-gate`,operation:k,state:E,maximumIterations:p}))}return(b.status?.converged||b.status?.iterationCount)&&N.push(d(t,{id:`${o}-status`,operation:k,state:E,converged:b.status?.converged,iterationCount:b.status?.iterationCount})),b.conflictCount&&N.push(r(t,{id:`${o}-conflicts-clear`,operation:k,view:b.conflictCount,type:`u32`,value:`0u`,componentCount:1}),...w.map(e=>n(t,{id:`${o}-conflicts${e.idSuffix}`,operation:k,variant:`conflicts`,bindings:[{name:`offsets`,view:e.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.weights.neighbors,type:`u32`,access:`read`},{name:`colors`,view:C,type:`u32`,access:`read`},{name:`conflictCount`,view:b.conflictCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:e.rowCount,...e.constantsWGSL?{declarations:e.constantsWGSL}:{},body:S(o,e,e=>`let color = colors[colorsOffset + index];
  var conflicts = 0u;
  if (color != ${j}u) {
    for (var slot = ${e(`index`)}; slot < ${e(`index`,1)}; slot++) {
      let other = neighbors[neighborsOffset + slot];
      if (other > index && colors[colorsOffset + other] == color) {
        conflicts++;
      }
    }
  }
  if (conflicts > 0u) {
    atomicAdd(&conflictCount[conflictCountOffset], conflicts);
  }`)}))),N.push(...this.getIncompleteWeightsNodes(t)),N}getIncompleteWeightsNodes(e){let{id:t,props:r}=this,{output:i}=r,a=b(r.weights);if(a.length===0)return[];h(e,t,Object.fromEntries(a.map((e,t)=>[`weights loss ${t}`,e])));let o=[];for(let[e,t]of[[`colorCount`,i.colorCount],[`conflictCount`,i.conflictCount],[`converged`,i.status?.converged]])t&&o.push([e,t]);return a.flatMap((r,a)=>[n(e,{id:`${t}-incomplete-${a}`,operation:k,variant:`incomplete-input`,bindings:[{name:`loss`,view:r,type:`u32`,access:`read`},{name:`colors`,view:i.colors,type:`u32`,access:`read_write`}],invocationCount:i.colors.length,body:`if (loss[lossOffset] != 0u) {
    colors[colorsOffset + index] = ${j}u;
  }`}),...o.map(([i,o])=>n(e,{id:`${t}-incomplete-${a}-${i}`,operation:k,variant:`incomplete-input-${i}`,bindings:[{name:`loss`,view:r,type:`u32`,access:`read`},{name:i,view:o,type:`u32`,access:`read_write`}],invocationCount:1,body:`if (loss[lossOffset] != 0u) { ${i}[${i}Offset] = 0u; }`}))])}};function P(e){return[e.colors,e.colorCount,e.conflictCount,e.status?.converged,e.status?.iterationCount]}var F=w({parameters:O,caption:`Tracts colored so that no two neighbors share a color.`,createInputs:({random:e,world:t})=>E(e,t,9),build(e,t,n){let r=T(e,t.contiguity),i=e.allocate(`seed`,`uint32`,1),a=e.allocate(`colors`,`uint32`,t.count),o=e.allocate(`color-count`,`uint32`,1);return e.graph.add(new N({weights:r,parameters:i.view,priority:n.priority===0?`largest-degree-first`:`random`,output:{colors:a.view,colorCount:o.view}})),{outputs:{colors:a,vertices:e.upload(`vertices`,`float32x2`,t.vertices),indices:e.upload(`indices`,`uint32`,t.triangleIndices),owners:e.upload(`owners`,`uint32`,t.triangleOwners),outline:e.upload(`outline`,`float32x4`,t.outline)},update:e=>i.write(M({seed:e.seed}))}},rebuildOn:[`priority`],interaction:{kind:`probe`,hint:`hover a tract`,resolve(e,{inputs:t,outputs:n,peek:r}){let i=D(t.vertices,t.triangleIndices,t.triangleOwners,e.x,e.y,t.triangleCount);if(i<0)return{};let a=e=>Array.from(t.vertices.subarray(t.ringOffsets[e]*2,t.ringOffsets[e+1]*2)),o=[{shape:`polyline`,points:a(i),closed:!0}],s=r(n.colors),c=0,l=0;for(let e=t.contiguity.offsets[i];e<t.contiguity.offsets[i+1];e++){let n=t.contiguity.neighbors[e];c++,s&&s[n]===s[i]&&l++,o.push({shape:`polyline`,points:a(n),closed:!0,dashed:!0})}return{focus:i,glyphs:o,readout:`tract ${i}${s?` · color ${s[i]}`:``} · ${c} neighbors, ${l} share it`}}},draw:({inputs:e,outputs:t})=>[{layer:`polygons`,positions:t.vertices,indices:t.indices,owners:t.owners,values:t.colors,triangleCount:e.triangleCount,alpha:.9},{layer:`lines`,segments:t.outline,color:[.05,.07,.1,.9],radius:1.4,count:e.outlineCount}]});export{F as default};