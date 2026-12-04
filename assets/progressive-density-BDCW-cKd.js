import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,D as c,N as l,O as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as h,t as g}from"./gpu-point-density-DJKdFTHp.js";import{f as _,r as v}from"./wgsl-common-BKrfDSni.js";import{s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b}from"./define-run-CmSjKmXo.js";import{B as x}from"./pointer-overlay-BrluZLp7.js";import{Qp as S}from"./entry-preview-BpX85BBF.js";var C=2**24,w=2**24;function T({rowOffset:e,remainingRowCount:t,maximumContribution:n}){for(let[r,i]of[[`rowOffset`,e],[`remainingRowCount`,t],[`maximumContribution`,n]])d(`progressive-density`,r,i,0,C);return Uint32Array.of(e,t,n)}var E=`GPUProgressiveDensity`;function D(e,t,r){let{positions:i,weights:a,parameters:o,populationRowCount:s,gridSize:c,state:l,output:u}=r,d=i.length,f=u.values.length,p=n(e,`${t}-batch-decision`,`uint32`,1),m=[y(e,{id:`${t}-prepare-batch`,operation:E,variant:`prepare-batch`,invocationCount:1,bindings:[{name:`batchParameters`,view:o,type:`u32`,access:`read`},{name:`progress`,view:l.progress,type:`u32`,access:`read_write`},{name:`decision`,view:p,type:`u32`,access:`read_write`}],constants:{BATCH_ROW_COUNT:d,POPULATION_ROW_COUNT:s,MAXIMUM_TOTAL:C},declarations:`
override BATCH_ROW_COUNT: u32;
override POPULATION_ROW_COUNT: u32;
override MAXIMUM_TOTAL: u32;
`,body:`
  let rowOffset = batchParameters[batchParametersOffset];
  let remainingRowCount = batchParameters[batchParametersOffset + 1u];
  let maximumContribution = batchParameters[batchParametersOffset + 2u];
  let retainedCap = progress[progressOffset + 2u];
  decision[decisionOffset] = 0u;
  if (rowOffset != progress[progressOffset] ||
      rowOffset > POPULATION_ROW_COUNT - BATCH_ROW_COUNT) {
    return;
  }
  if (remainingRowCount != POPULATION_ROW_COUNT - rowOffset - BATCH_ROW_COUNT ||
      maximumContribution > MAXIMUM_TOTAL / max(POPULATION_ROW_COUNT, 1u)) {
    return;
  }
  ${a?``:`if (maximumContribution != 1u) { return; }`}
  let encodedCap = maximumContribution + 1u;
  if (retainedCap != 0u && retainedCap != encodedCap) {
    return;
  }
  progress[progressOffset + 2u] = encodedCap;
  decision[decisionOffset] = 1u;
`})],h;if(d>0){let o=n(e,`${t}-finite-positions`,`float32x2`,d);m.push(y(e,{id:`${t}-sanitize-positions`,operation:E,variant:`sanitize-positions`,invocationCount:d,bindings:[{name:`positionWords`,view:i,type:`u32`,access:`read`},{name:`finiteWords`,view:o,type:`u32`,access:`read_write`}],declarations:_,body:`
  let sourceIndex = positionWordsOffset + 2u * index;
  let destination = finiteWordsOffset + 2u * index;
  let xWord = positionWords[sourceIndex];
  let yWord = positionWords[sourceIndex + 1u];
  let isFinitePosition = isFiniteValueBits(xWord) && isFiniteValueBits(yWord);
  // The largest finite positive float32 exceeds the supported narrow-grid endpoints.
  let outsideWord = 0x7f7fffffu;
  finiteWords[destination] = select(outsideWord, xWord, isFinitePosition);
  finiteWords[destination + 1u] = select(outsideWord, yWord, isFinitePosition);
`}));let s;a&&(s=n(e,`${t}-bounded-weights`,`float32`,d),m.push(y(e,{id:`${t}-validate-weights`,operation:E,variant:`validate-weights`,invocationCount:d,bindings:[{name:`weightWords`,view:a,type:`u32`,access:`read`},{name:`decision`,view:p,type:`u32`,access:`read`},{name:`progress`,view:l.progress,type:`atomic<u32>`,access:`read_write`},{name:`boundedWeights`,view:s,type:`u32`,access:`read_write`}],body:`
  let destination = boundedWeightsOffset + index;
  boundedWeights[destination] = 0u;
  if (decision[decisionOffset] == 0u) { return; }
  let word = weightWords[weightWordsOffset + index];
  // Accept both zero signs. Check the word before float arithmetic to catch subnormals too.
  if ((word & 0x7fffffffu) == 0u) { return; }
  let maximumContribution = atomicLoad(&progress[progressOffset + 2u]) - 1u;
  if (word < 0x3f800000u || word > bitcast<u32>(f32(maximumContribution))) {
    atomicAdd(&progress[progressOffset + 1u], 1u);
    return;
  }
  let weight = bitcast<f32>(word);
  if (weight != floor(weight)) {
    atomicAdd(&progress[progressOffset + 1u], 1u);
    return;
  }
  boundedWeights[destination] = word;
`}))),h=n(e,`${t}-batch-grid`,`float32`,f),m.push(...new g({id:`${t}-batch-density`,positions:o,weights:s,output:{values:h},statistic:a?`sum`:`count`,sumAccumulation:`atomic`,gridSize:c,bounds:r.bounds}).getCommandNodes(e))}return m.push(y(e,{id:`${t}-publish-progress`,operation:E,variant:`publish-progress`,invocationCount:1,bindings:[{name:`decision`,view:p,type:`u32`,access:`read`},{name:`progress`,view:l.progress,type:`u32`,access:`read_write`},{name:`countedRows`,view:u.rowCount,type:`u32`,access:`read_write`},{name:`coverage`,view:u.coverage,type:`f32`,access:`read_write`},{name:`complete`,view:u.status.complete,type:`u32`,access:`read_write`},{name:`approximation`,view:u.status.approximation,type:`u32`,access:`read_write`},{name:`invalidCount`,view:u.status.invalidCount,type:`u32`,access:`read_write`}],constants:{BATCH_ROW_COUNT:d,POPULATION_ROW_COUNT:s},declarations:`
override BATCH_ROW_COUNT: u32;
override POPULATION_ROW_COUNT: u32;
`,body:`
  let consumed = progress[progressOffset] + select(0u, BATCH_ROW_COUNT, decision[decisionOffset] != 0u);
  progress[progressOffset] = consumed;
  let rejected = progress[progressOffset + 1u];
  let counted = consumed - rejected;
  let usable = rejected == 0u && progress[progressOffset + 2u] != 0u;
  countedRows[countedRowsOffset] = counted;
  invalidCount[invalidCountOffset] = rejected;
  coverage[coverageOffset] = select(
    f32(counted) / f32(max(POPULATION_ROW_COUNT, 1u)), 1.0, POPULATION_ROW_COUNT == 0u
  );
  complete[completeOffset] = u32(usable && consumed == POPULATION_ROW_COUNT);
  approximation[approximationOffset] = u32(usable && consumed < POPULATION_ROW_COUNT);
`}),y(e,{id:`${t}-publish-interval`,operation:E,variant:`publish-interval`,invocationCount:f,bindings:[{name:`progress`,view:l.progress,type:`u32`,access:`read`},{name:`runningSum`,view:l.sum,type:`u32`,access:h?`read_write`:`read`},{name:`densityValues`,view:u.values,type:`f32`,access:`read_write`},{name:`densityUpper`,view:u.upperBound,type:`f32`,access:`read_write`},...h?[{name:`decision`,view:p,type:`u32`,access:`read`},{name:`batchGrid`,view:h,type:`f32`,access:`read`}]:[]],constants:{POPULATION_ROW_COUNT:s},declarations:`
override POPULATION_ROW_COUNT: u32;
${v}
`,body:`
  let cell = runningSumOffset + index;
  var observed = runningSum[cell];
  ${h?`
  if (decision[decisionOffset] != 0u) {
    observed += u32(batchGrid[batchGridOffset + index]);
    runningSum[cell] = observed;
  }
  `:``}
  let encodedCap = progress[progressOffset + 2u];
  if (encodedCap == 0u || progress[progressOffset + 1u] != 0u) {
    densityValues[densityValuesOffset + index] = getNaN();
    densityUpper[densityUpperOffset + index] = getNaN();
    return;
  }
  let remainingRowCount = POPULATION_ROW_COUNT - progress[progressOffset];
  let unseenBudget = remainingRowCount * (encodedCap - 1u);
  densityValues[densityValuesOffset + index] = f32(observed);
  densityUpper[densityUpperOffset + index] = f32(observed + unseenBudget);
`})),m}var O=[`complete`,`approximation`,`invalidCount`],k=[`values`,`upperBound`,`rowCount`,`coverage`],A=[`progress`,`sum`];function j(e){let{state:t,output:n}=e;return{"state.progress":t.progress,"state.sum":t.sum,"output.values":n.values,"output.upperBound":n.upperBound,"output.rowCount":n.rowCount,"output.coverage":n.coverage,"output.status.complete":n.status.complete,"output.status.approximation":n.status.approximation,"output.status.invalidCount":n.status.invalidCount}}var M=class{id;spatialContext;estimatedCommandNodeCount;cellCount;props;constructor(n){let a=r(n,[`id`,`spatialContext`,`populationRowCount`,`positions`,`weights`,`parameters`,`bounds`,`gridSize`,`state`,`output`]),s=a.id??`progressive-density`,c={id:s,contributor:`GPUProgressiveDensity`};this.id=s,this.spatialContext=t(s,a.spatialContext),e(s,Array.isArray(a.bounds)&&a.bounds.length===4,`bounds must contain four literal endpoints [minX, minY, maxX, maxY]`);let g=[a.bounds[0],a.bounds[1],a.bounds[2],a.bounds[3]];e(s,g.every(e=>typeof e==`number`&&Number.isFinite(Math.fround(e)))&&g[0]<=g[2]&&g[1]<=g[3],`bounds must be ordered finite float32 endpoints`),e(s,!h(g),`bounds must stay below the ordinary point density wide-bound threshold`),e(s,Array.isArray(a.gridSize)&&a.gridSize.length===2,`gridSize must contain two integers [columns, rows]`);let _=[a.gridSize[0],a.gridSize[1]],[v,y]=_;d(s,`gridSize[0]`,v,1,w),d(s,`gridSize[1]`,y,1,w),this.cellCount=v*y,u(s,`gridSize[0] * gridSize[1]`,this.cellCount,w),d(s,`populationRowCount`,a.populationRowCount,0,C),e(s,a.state&&typeof a.state==`object`,`state must be a map of packed views`),e(s,a.output&&typeof a.output==`object`,`output must be a map of packed views`);let b=r(a.state,A),x=r(a.output,[...k,`status`]);e(s,x.status&&typeof x.status==`object`,`output.status must be a map of one-row uint32 views`),this.props={...a,spatialContext:this.spatialContext,bounds:g,gridSize:_,state:b,output:{...x,status:i(s,x.status,O)}};let{positions:S,weights:T,parameters:E}=this.props;f(S,[`float32x2`],c,`positions`),d(s,`positions.length`,S.length,0,a.populationRowCount),T!==void 0&&(f(T,[`float32`],c,`weights`),l(s,`weights`,T,S.length));let D=[[`parameters`,E,`uint32`,3],[`state.progress`,b.progress,`uint32`,3],[`state.sum`,b.sum,`uint32`,this.cellCount],[`output.values`,x.values,`float32`,this.cellCount],[`output.upperBound`,x.upperBound,`float32`,this.cellCount],[`output.rowCount`,x.rowCount,`uint32`,1],[`output.coverage`,x.coverage,`float32`,1],...O.map(e=>[`output.status.${e}`,this.props.output.status[e],`uint32`,1])];for(let[e,t,n,r]of D)f(t,[n],c,e),l(s,e,t,r);for(let t of A)e(s,!b[t].buffer.transient,`state.${t} must use a non-transient buffer`);let M=j(this.props);m(s,M,{positions:S,weights:T,parameters:E});let{"state.progress":N,"state.sum":P,...F}=M;m(s,F,{"state.progress":N,"state.sum":P}),m(s,{"state.sum":P},{"state.progress":N}),o(s,M,{strictAlignedBindings:!0});let I=S.length>0?5+(T?3:0):0;this.estimatedCommandNodeCount=3+I,p(s,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,{positions:r,weights:i,parameters:o}=n,l={parameters:o,...j(n)};r.length===0&&c(t,e,[r,i]),a(e,t,r.length>0?{positions:r,weights:i,...l}:l),u(t,`storage buffers per shader stage`,7,e.device.limits.maxStorageBuffersPerShaderStage);let d=[[`batch decision scratch`,4],...r.length>0?[[`batch position scratch`,r.length*2*Float32Array.BYTES_PER_ELEMENT],[`batch grid scratch`,this.cellCount*Uint32Array.BYTES_PER_ELEMENT]]:[],...i&&i.length>0?[[`batch weight scratch`,i.length*4]]:[]];for(let[n,r]of d)s(e.device,t,n,r,`reduce batch or grid size`),u(t,`${n} byteLength`,r,e.device.limits.maxBufferSize);return D(e,t,n)}},N=64,P=16,F=[8,6],[I,L]=F,R=I*L,z=[.03,.19,.48,.86],B=[.52,.19,.97,.86],V=b({parameters:S,rebuildOn:[`remainingRowCount`],caption:`Observed mass on the left, upper bound on the right. A cluster arrives in the final rows.`,createInputs({random:e,world:t}){let n=new Float32Array(128),r=new Float32Array(N);for(let t=0;t<N;t++){let i=t>=48,a=i?[.81,.73]:t%3?[.27,.35]:[.61,.23],o=i?.03:.32;n[2*t]=a[0]+o*(e()-.5),n[2*t+1]=a[1]+o*(e()-.5),r[t]=i?3:1+t%3}return n[8]=2,{positions:n,weights:r,width:t.width}},build(e,t,n){let r=N-n.remainingRowCount,i=e.allocate(`progress`,`uint32`,3),a=e.allocate(`sum`,`uint32`,R),o=e.allocate(`lower`,`float32`,R),s=e.allocate(`upper`,`float32`,R),c=e.allocate(`row-count`,`uint32`,1),l=e.allocate(`complete`,`uint32`,1),u={values:o.view,upperBound:s.view,rowCount:c.view,coverage:e.allocate(`coverage`,`float32`,1).view,status:{complete:l.view,approximation:e.allocate(`approximation`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view}},d=[[0,P],[P,r]].map(([n,r])=>{let o=e.allocate(`parameters-${n}`,`uint32`,3),s=e.upload(`positions-${n}`,`float32x2`,t.positions.subarray(2*n,2*r)),c=e.upload(`weights-${n}`,`float32`,t.weights.subarray(n,r));return e.graph.add(new M({id:`progressive-density-${n}`,populationRowCount:N,positions:s.view,weights:c.view,parameters:o.view,bounds:[0,0,1,1],gridSize:F,state:{progress:i.view,sum:a.view},output:u})),{parameterBuffer:o,rowOffset:n,remainingRowCount:N-r}}),[f,p,m,h]=z,g=new Float32Array(2*r).fill(NaN);for(let e=0;e<r;e++){let n=t.positions[2*e],r=t.positions[2*e+1];n<=1&&(g[2*e]=(f+(m-f)*n)*t.width,g[2*e+1]=h-(h-p)*r)}let _=e.upload(`observed-points`,`float32x2`,g),v=new Uint32Array(3),y=new Uint32Array(R);return{outputs:{lower:o,upper:s,rowCount:c,complete:l,positions:_},update({maximumContribution:e}){i.write(v),a.write(y);for(let{parameterBuffer:t,rowOffset:n,remainingRowCount:r}of d)t.write(T({rowOffset:n,remainingRowCount:r,maximumContribution:e}))}}},interaction:{kind:`probe`,hint:`inspect a cell`,rest:[.39,.65],resolve(e,{outputs:t,world:n,peek:r}){let[i,a,o,s]=e.x<n.width/2?z:B,c=x(I,L,[i*n.width,a,o*n.width,s],e.x,e.y),l=r(t.lower)?.[c.index],u=r(t.upper)?.[c.index],d=r(t.rowCount)?.[0],f=r(t.complete)?.[0],p=`Reading cell bounds…`;return l!==void 0&&u!==void 0&&d!==void 0&&f!==void 0&&(p=f?`Census · ${l}`:`[${l}, ${u}] · ${d}/${N} rows`),{spotlight:null,glyphs:[z,B].map(([e,t,r,i])=>{let a=(r-e)*n.width/I,o=(i-t)/L,s=e*n.width+c.column*a,l=i-c.row*o;return{shape:`box`,minimum:[s,l-o],maximum:[s+a,l]}}),readout:p}}},draw:({outputs:e})=>{let t={layer:`raster`,columns:I,rows:L,logarithmic:!0,range:[0,9]};return[{...t,values:e.lower,panel:z},{...t,values:e.upper,panel:B},{layer:`dots`,positions:e.positions,context:!0,radius:2}]}});export{V as default};