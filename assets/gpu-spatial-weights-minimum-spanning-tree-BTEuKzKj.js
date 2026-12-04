import{r as e}from"./regional-moment-wgsl-BUdJYT1Y.js";import{t}from"./spatial-output-validation-j0DABPkV.js";import{a as n,o as r}from"./weights-construction-snapshot-BSTQgOz3.js";import{i,u as a}from"./spatial-weights-loss-CW3ZOBX8.js";import{d as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-compaction-By9Qv3eQ.js";import{t as c}from"./gpu-uint32-gather-BYA6opaB.js";import{r as l,s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as d,D as f,_ as p,j as m,v as h,w as g,y as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as v}from"./spatial-weights-PUAK1p6Y.js";import{d as y}from"./wgsl-common-BKrfDSni.js";import{a as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as x}from"./regionalization-inputs-C-2B3rKt.js";var S=`
// Slot of row \`row\` whose neighbor is \`needle\`, or NONE. Rows are strictly ascending.
fn findSlot(row: u32, needle: u32) -> u32 {
  let rowEnd = offsets[offsetsOffset + row + 1u];
  var low = offsets[offsetsOffset + row];
  var high = rowEnd;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (neighbors[neighborsOffset + middle] < needle) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < rowEnd && neighbors[neighborsOffset + low] == needle) {
    return low;
  }
  return NONE;
}

// First row whose slot range ends after \`slot\` (the row that owns the slot).
fn getRowOfSlot(slot: u32) -> u32 {
  var low = 0u;
  var high = ROWS - 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (offsets[offsetsOffset + middle + 1u] > slot) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  return low;
}
`,C=`const NONE: u32 = 0xffffffffu;`,w=`GPUSpatialWeightsMinimumSpanningTree`,T=128,E=7,D={invalidCount:0,candidateOverflow:1,length:2},O=class{id;estimatedCommandNodeCount;props;output;constructor(i){let s=n(i,[`id`,`weights`,`values`,`columnCount`,`standardize`,`output`]),c=n(s.output,[`treeEdgeFlags`,`componentLabels`,`standardizedValues`,`edges`,`status`,`edgeEndpoints`,`edgeDissimilarities`]),l=c.edges?n(c.edges,[`ids`,`status`]):void 0;i=Object.freeze({...s,weights:r(s.weights),output:Object.freeze({...c,...l?{edges:Object.freeze({...l,status:n(l.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`])})}:{}})});let u=i.id??`minimum-spanning-tree`;this.id=u,this.props=i;let d=v(u,i.weights);e(u,i.weights);let f=i.columnCount??1,{output:y}=i;if(p(u,`columnCount`,f,1,32),m(i.values,[`float32`],`${u} values`),i.values.length!==d*f)throw Error(`${u} values length must equal rows * columnCount`);if(m(y.treeEdgeFlags,[`uint32`],`${u} output.treeEdgeFlags`),y.treeEdgeFlags.length!==i.weights.neighbors.length)throw Error(`${u} output.treeEdgeFlags length must equal the weights slot capacity`);if(m(y.componentLabels,[`uint32`],`${u} output.componentLabels`),y.componentLabels.length!==d)throw Error(`${u} output.componentLabels length must equal the weights row count`);if(y.standardizedValues){if(m(y.standardizedValues,[`float32`],`${u} output.standardizedValues`),y.standardizedValues.length!==d*f)throw Error(`${u} output.standardizedValues length must equal rows * columnCount`);if(i.standardize===!1)throw Error(`${u} output.standardizedValues requires standardize`)}if(y.status&&(m(y.status,[`uint32`],`${u} output.status`),y.status.length<D.length))throw Error(`${u} output.status must hold ${D.length} word`);if(y.edges)_(u,y.edges);else if(y.edgeEndpoints||y.edgeDissimilarities)throw Error(`${u} edge details require output.edges`);let b=y.edges?.ids.length??0;if(y.edgeEndpoints&&(m(y.edgeEndpoints,[`uint32`],`${u} output.edgeEndpoints`),y.edgeEndpoints.length<2*b))throw Error(`${u} output.edgeEndpoints must hold two entries per edge slot`);if(y.edgeDissimilarities&&(m(y.edgeDissimilarities,[`float32`],`${u} output.edgeDissimilarities`),y.edgeDissimilarities.length<b))throw Error(`${u} output.edgeDissimilarities must hold one entry per edge slot`);let x=Math.max(1,Math.ceil(Math.log2(d)));this.estimatedCommandNodeCount=T+x*(E+x),h(u,this.estimatedCommandNodeCount),t(u,{treeEdgeFlags:y.treeEdgeFlags,componentLabels:y.componentLabels,standardizedValues:y.standardizedValues,status:y.status,edgeIds:y.edges?.ids,count:y.edges?.status.count,overflow:y.edges?.status.overflow,requiredCount:y.edges?.status.requiredCount,candidateOverflow:y.edges?.status.candidateOverflow,edgeEndpoints:y.edgeEndpoints,edgeDissimilarities:y.edgeDissimilarities},[[y.edges?.ids.length?y.edges.ids:void 0,y.edges?.status.count,y.edges?.status.overflow,y.edges?.status.requiredCount,y.edges?.status.candidateOverflow],...y.edgeEndpoints||y.edgeDissimilarities?[{read:[y.edges?.ids,y.edges?.status.count],write:[y.edgeEndpoints,y.edgeDissimilarities]}]:[]]),g(u,[y.treeEdgeFlags,y.componentLabels,y.standardizedValues,y.status,y.edges?.ids,y.edges?.status.count,y.edges?.status.overflow,y.edges?.status.requiredCount,y.edges?.status.candidateOverflow,y.edgeEndpoints,y.edgeDissimilarities],[i.values,i.weights.offsets,i.weights.neighbors,...a(u,[i.weights])]);let S=y.edges&&(i.weights.status?.overflow||i.weights.status?.candidateOverflow)?y.edges.status.candidateOverflow??o(y.treeEdgeFlags.buffer.graph,`${u}-${y.treeEdgeFlags.buffer.id}-${y.treeEdgeFlags.byteOffset}-candidate-loss`,`uint32`,1):y.edges?.status.candidateOverflow;this.output=Object.freeze({...y,...y.edges?{edges:Object.freeze({...y.edges,status:Object.freeze({...y.edges.status,candidateOverflow:S})})}:{}}),this.props=Object.freeze({...i,output:this.output})}getCommandNodes(e){let{id:t,props:n}=this,{weights:r,output:p}=n,{treeEdgeFlags:m,componentLabels:h}=p;f(t,e,[n.values,m,h,p.standardizedValues,p.status,p.edges?.ids,p.edges?.status.count,p.edges?.status.overflow,p.edges?.status.requiredCount,p.edges?.status.candidateOverflow,p.edgeEndpoints,p.edgeDissimilarities,r.offsets,r.neighbors,...a(t,[r])]);let g=r.offsets.length-1,_=r.neighbors.length,v=n.columnCount??1;b(e,t,{values:n.values,offsets:r.offsets,neighbors:r.neighbors,treeEdgeFlags:p.treeEdgeFlags,componentLabels:p.componentLabels,standardizedValues:p.standardizedValues,status:p.status,edgeIds:p.edges?.ids,count:p.edges?.status.count,overflow:p.edges?.status.overflow,requiredCount:p.edges?.status.requiredCount,edgeEndpoints:p.edgeEndpoints,edgeDissimilarities:p.edgeDissimilarities,inputOverflow:r.status?.overflow,inputCandidateOverflow:r.status?.candidateOverflow,candidateOverflow:p.edges?.status.candidateOverflow});for(let[n,r]of[[`standardized table`,g*v*4],[`row scratch`,Math.max(1,g)*4],[`slot costs and compaction`,Math.max(1,_)*4]])d(e.device,t,n,r,`reduce row or neighbor slot counts`);let T=n.standardize!==!1,E=[{name:`offsets`,view:r.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`}],O=`const ROWS: u32 = ${g}u;
const COLUMNS: u32 = ${v}u;
${y}
${C}
${S}`,k=i(e,t,[r]),A=[...k.nodes],j=n.values;T&&(j=p.standardizedValues??o(e,`${t}-table`,`float32`,g*v),A.push(x(e,{id:`${t}-standardize`,operation:w,values:n.values,scaled:j,rowCount:g,columnCount:v}))),p.status&&A.push(u(e,{id:`${t}-clear-invalid`,operation:w,variant:`clear-invalid`,bindings:[{name:`status`,view:p.status,type:`u32`,access:`read_write`},...k.view?[{name:`loss`,view:k.view,type:`u32`,access:`read`}]:[]],invocationCount:1,body:`status[statusOffset] = 0u;
  status[statusOffset + ${D.candidateOverflow}u] = ${k.view?`loss[lossOffset]`:`0u`};`}),u(e,{id:`${t}-count-invalid`,operation:w,variant:`count-invalid`,bindings:[{name:`values`,view:n.values,type:`f32`,access:`read`},{name:`status`,view:p.status,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,declarations:`const COLUMNS: u32 = ${v}u;
${y}`,body:`var invalid = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    invalid += select(1u, 0u, isFiniteFloat(values[valuesOffset + index * COLUMNS + column]));
  }
  if (invalid > 0u) { atomicAdd(&status[statusOffset], invalid); }`}));let M=o(e,`${t}-slot-cost`,`float32`,_),N=o(e,`${t}-slot-edge`,`uint32`,_),P=o(e,`${t}-component`,`uint32`,g),F=o(e,`${t}-best-cost`,`uint32`,g),I=o(e,`${t}-best-edge`,`uint32`,g),L=o(e,`${t}-parent-a`,`uint32`,g),R=o(e,`${t}-parent-b`,`uint32`,g),z=o(e,`${t}-minimum-label`,`uint32`,g);A.push(u(e,{id:`${t}-clear-flags`,operation:w,variant:`clear`,bindings:[{name:`flags`,view:m,type:`u32`,access:`read_write`}],invocationCount:_,body:`flags[flagsOffset + index] = 0u;`}),u(e,{id:`${t}-seed-components`,operation:w,variant:`seed`,bindings:[{name:`component`,view:P,type:`u32`,access:`read_write`},{name:`bestCost`,view:F,type:`u32`,access:`read_write`},{name:`bestEdge`,view:I,type:`u32`,access:`read_write`}],invocationCount:g,body:`component[componentOffset + index] = index;
  bestCost[bestCostOffset + index] = 0xffffffffu;
  bestEdge[bestEdgeOffset + index] = 0xffffffffu;`}),u(e,{id:`${t}-slot-costs`,operation:w,variant:`costs`,bindings:[...E,{name:`table`,view:j,type:`f32`,access:`read`},{name:`slotCost`,view:M,type:`f32`,access:`read_write`},{name:`slotEdge`,view:N,type:`u32`,access:`read_write`}],invocationCount:g,declarations:O,body:`for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let low = min(index, neighbor);
    let high = max(index, neighbor);
    var cost = 0.0;
    var finite = true;
    for (var column = 0u; column < COLUMNS; column++) {
      let lowValue = table[tableOffset + low * COLUMNS + column];
      let highValue = table[tableOffset + high * COLUMNS + column];
      finite = finite && isFiniteFloat(lowValue) && isFiniteFloat(highValue);
      let delta = lowValue - highValue;
      cost += delta * delta;
    }
    // A link touching a non-finite entry costs +Infinity: chosen last, never a NaN bit pattern. The
    // runtime operand keeps the infinity out of constant evaluation.
    slotCost[slotCostOffset + slot] = select(bitcast<f32>(0x7f800000u | (index & 0u)), cost, finite);
    var edge = slot;
    if (neighbor < index) {
      let twin = findSlot(neighbor, index);
      if (twin != NONE) {
        edge = twin;
      }
    }
    slotEdge[slotEdgeOffset + slot] = edge;
  }`}));let B=Math.max(1,Math.ceil(Math.log2(g)));for(let n=0;n<B;n++){let r=`${t}-round-${n}`;A.push(u(e,{id:`${r}-cheapest-cost`,operation:w,variant:`cheapest-cost`,bindings:[...E,{name:`component`,view:P,type:`u32`,access:`read`},{name:`slotCost`,view:M,type:`f32`,access:`read`},{name:`bestCost`,view:F,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,declarations:`const ROWS: u32 = ${g}u;`,body:`let own = component[componentOffset + index];
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    if (component[componentOffset + neighbors[neighborsOffset + slot]] != own) {
      atomicMin(&bestCost[bestCostOffset + own], bitcast<u32>(slotCost[slotCostOffset + slot]));
    }
  }`}),u(e,{id:`${r}-cheapest-edge`,operation:w,variant:`cheapest-edge`,bindings:[...E,{name:`component`,view:P,type:`u32`,access:`read`},{name:`slotCost`,view:M,type:`f32`,access:`read`},{name:`slotEdge`,view:N,type:`u32`,access:`read`},{name:`bestCost`,view:F,type:`u32`,access:`read`},{name:`bestEdge`,view:I,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,declarations:`const ROWS: u32 = ${g}u;`,body:`let own = component[componentOffset + index];
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    if (component[componentOffset + neighbors[neighborsOffset + slot]] != own &&
        bitcast<u32>(slotCost[slotCostOffset + slot]) == bestCost[bestCostOffset + own]) {
      atomicMin(&bestEdge[bestEdgeOffset + own], slotEdge[slotEdgeOffset + slot]);
    }
  }`}),u(e,{id:`${r}-hook`,operation:w,variant:`hook`,bindings:[...E,{name:`component`,view:P,type:`u32`,access:`read`},{name:`bestEdge`,view:I,type:`u32`,access:`read`},{name:`parentOut`,view:R,type:`u32`,access:`read_write`},{name:`flags`,view:m,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,declarations:O,body:`var parent = index;
  let edge = bestEdge[bestEdgeOffset + index];
  if (component[componentOffset + index] == index && edge != NONE) {
    let first = component[componentOffset + getRowOfSlot(edge)];
    let second = component[componentOffset + neighbors[neighborsOffset + edge]];
    parent = select(first, second, first == index);
    let isMutual = bestEdge[bestEdgeOffset + parent] == edge;
    parent = select(parent, index, isMutual && index < parent);
    atomicStore(&flags[flagsOffset + edge], 1u);
  }
  parentOut[parentOutOffset + index] = parent;`}));let i=Math.max(1,Math.ceil(Math.log2(Math.max(2,Math.ceil(g/2**n)))))+1,a=R,o=L;for(let t=0;t<i-1;t++)A.push(u(e,{id:`${r}-jump-${t}`,operation:w,variant:`jump`,bindings:[{name:`parentIn`,view:a,type:`u32`,access:`read`},{name:`parentOut`,view:o,type:`u32`,access:`read_write`}],invocationCount:g,body:`parentOut[parentOutOffset + index] =
    parentIn[parentInOffset + parentIn[parentInOffset + index]];`})),[a,o]=[o,a];let s=n===B-1;A.push(u(e,{id:`${r}-relabel`,operation:w,variant:`relabel`,bindings:[{name:`root`,view:a,type:`u32`,access:`read`},{name:`component`,view:P,type:`u32`,access:`read_write`},...s?[{name:`minimumLabel`,view:z,type:`u32`,access:`read_write`}]:[{name:`bestCost`,view:F,type:`u32`,access:`read_write`},{name:`bestEdge`,view:I,type:`u32`,access:`read_write`}]],invocationCount:g,body:`let label = component[componentOffset + index];
  component[componentOffset + index] = root[rootOffset + root[rootOffset + label]];
  ${s?`minimumLabel[minimumLabelOffset + index] = 0xffffffffu;`:`bestCost[bestCostOffset + index] = 0xffffffffu;
  bestEdge[bestEdgeOffset + index] = 0xffffffffu;`}`}))}if(A.push(u(e,{id:`${t}-label-minimum`,operation:w,variant:`label-minimum`,bindings:[{name:`component`,view:P,type:`u32`,access:`read`},{name:`minimumLabel`,view:z,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,body:`atomicMin(&minimumLabel[minimumLabelOffset + component[componentOffset + index]], index);`}),...new c({id:`${t}-label-write`,source:z,indices:P,output:h}).getCommandNodes(e)),k.view)for(let[n,r,i]of[[`tree-flags`,m,`0u`],[`component-labels`,h,`0xffffffffu`]])A.push(u(e,{id:`${t}-incomplete-${n}`,operation:w,invocationCount:r.length,bindings:[{name:`loss`,view:k.view,type:`u32`,access:`read`},{name:`result`,view:r,type:`u32`,access:`read_write`}],body:`if (loss[lossOffset] != 0u) { result[resultOffset + index] = ${i}; }`}));if(p.edges){let{edges:n}=p,r=o(e,`${t}-slot-ids`,`uint32`,_),i=o(e,`${t}-compact-slots`,`uint32`,_),a=o(e,`${t}-edge-total`,`uint32`,1);if(A.push(u(e,{id:`${t}-slot-ids`,operation:w,variant:`slot-ids`,bindings:[{name:`slotIds`,view:r,type:`u32`,access:`read_write`}],invocationCount:_,body:`slotIds[slotIdsOffset + index] = index;`}),...new s({id:`${t}-compaction`,input:r,flags:m,output:i,count:a}).getCommandNodes(e),l(e,{id:`${t}-publish`,operation:w,requiredCount:a,compactIds:i,candidateOverflowSources:k.view?[k.view]:[],output:n})),p.edgeEndpoints||p.edgeDissimilarities){let r=[...E,{name:`edgeIds`,view:n.ids,type:`u32`,access:`read`},{name:`edgeCount`,view:n.status.count,type:`u32`,access:`read`},{name:`slotCost`,view:M,type:`f32`,access:`read`},...p.edgeEndpoints?[{name:`endpoints`,view:p.edgeEndpoints,type:`u32`,access:`read_write`}]:[],...p.edgeDissimilarities?[{name:`dissimilarities`,view:p.edgeDissimilarities,type:`f32`,access:`read_write`}]:[]];A.push(u(e,{id:`${t}-edge-details`,operation:w,variant:`edge-details`,bindings:r,invocationCount:n.ids.length,declarations:O,body:`if (index >= edgeCount[edgeCountOffset]) {
    return;
  }
  let slot = edgeIds[edgeIdsOffset + index];
  ${p.edgeEndpoints?`endpoints[endpointsOffset + 2u * index] = getRowOfSlot(slot);
  endpoints[endpointsOffset + 2u * index + 1u] = neighbors[neighborsOffset + slot];`:``}
  ${p.edgeDissimilarities?`dissimilarities[dissimilaritiesOffset + index] = slotCost[slotCostOffset + slot];`:``}`}))}}return A}};export{C as i,D as n,S as r,O as t};