import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{C as i,D as a,_ as o,w as s,y as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as u}from"./spatial-output-validation-j0DABPkV.js";import{n as d}from"./point-process-utils-BGEM_7jZ.js";import{s as f,u as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as m}from"./wgsl-common-BKrfDSni.js";import{n as h}from"./define-run-CmSjKmXo.js";import{Sm as g}from"./entry-preview-BpX85BBF.js";import{n as _}from"./gather-45TOX1fq.js";var v=1024,y=64,b=4294967295,x=2**-126,S=[`count`,`requiredCount`,`overflow`,`complete`,`unresolvedCount`,`inputIncomplete`];function C(t,n,r,i,a){let s=a===`gpu`?v:b,c=a===`gpu`?y:b;o(t,`waves`,n.waves,1,s),o(t,`capacity`,n.capacity,1,s),o(t,`waves times capacity`,n.waves*n.capacity,1,s),o(t,`stratumCount`,n.stratumCount,1,c),o(t,`output capacity`,n.outputCapacity,1,n.capacity),e(t,!i||r,`frameIds must be supplied with inclusionProbabilities to identify distinct finite units`)}var w=`GPUContinuousSurveyResponse`,T=S.length;function E(e,n,r){let{output:i}=r,a=i.sourceRows.length,o=t(e,`${n}-selection-status`,`uint32`,T);return[f(e,{id:`${n}-select`,operation:w,variant:`ordered-same-stratum-reserve`,workgroupSize:2,invocationCount:1,bindings:[{name:`waveStatus`,view:r.waveStatus,type:`u32`,access:`read`},{name:`provenance`,view:r.provenance,type:`u32`,access:`read`},{name:`strata`,view:r.strata,type:`u32`,access:`read`},{name:`mask`,view:r.mask,type:`u32`,access:`read`},...r.frameIds?[{name:`frameIds`,view:r.frameIds,type:`u32`,access:`read`}]:[],{name:`sourceRows`,view:i.sourceRows,type:`u32`,access:`read_write`},{name:`selectionStatus`,view:o,type:`u32`,access:`read_write`}],declarations:`
const WAVE_COUNT = ${r.waves}u;
const WAVE_CAPACITY = ${r.capacity}u;
const OUTPUT_CAPACITY = ${a}u;
const STRATUM_COUNT = ${r.stratumCount}u;
const MISSING_ROW = 0xffffffffu;
fn roleOf(row: u32) -> u32 { return provenance[provenanceOffset + 4u * row + 3u]; }
fn stratumOf(row: u32) -> u32 { return strata[strataOffset + row]; }
${r.frameIds?`fn sameUnit(first: u32, second: u32) -> bool {
  return stratumOf(first) == stratumOf(second) &&
    frameIds[frameIdsOffset + first] == frameIds[frameIdsOffset + second];
}`:``}
fn writeStatus(requiredCount: u32, unresolvedCount: u32, inputIncomplete: u32) {
  let count = min(requiredCount, OUTPUT_CAPACITY);
  let overflow = select(0u, 1u, requiredCount > OUTPUT_CAPACITY);
  let complete = select(0u, 1u, (overflow | unresolvedCount | inputIncomplete) == 0u);
  ${S.map((e,t)=>`selectionStatus[selectionStatusOffset + ${t}u] = ${e};`).join(`
  `)}
}
fn isUsableWave(wave: u32) -> bool {
  let statusWord = waveStatusOffset + 4u * wave;
  let written = waveStatus[statusWord];
  let required = waveStatus[statusWord + 1u];
  let expectedRandomCount = waveStatus[statusWord + 2u];
  if (waveStatus[statusWord + 3u] != 0u || written != required ||
      written > WAVE_CAPACITY || expectedRandomCount > written) {
    return false;
  }
  var randomCount = 0u;
  for (var slot = 0u; slot < written; slot++) {
    let row = wave * WAVE_CAPACITY + slot;
    let role = roleOf(row);
    if (role == 2u) { continue; }
    if (role != select(1u, 0u, wave == 0u) || stratumOf(row) >= STRATUM_COUNT
        ${r.frameIds?`|| frameIds[frameIdsOffset + row] == MISSING_ROW`:``}) {
      return false;
    }
    randomCount++;
    ${r.frameIds?`if (wave == 0u) {
      for (var previous = 0u; previous < slot; previous++) {
        if (roleOf(previous) == 0u && sameUnit(previous, row)) { return false; }
      }
    }`:``}
  }
  return randomCount == expectedRandomCount;
}`,body:`
  for (var slot = 0u; slot < OUTPUT_CAPACITY; slot++) {
    sourceRows[sourceRowsOffset + slot] = MISSING_ROW;
  }
  var usableWaveCount = 0u;
  // Later reserves cannot be substituted ahead of an unreadable earlier reserve.
  for (var wave = 0u; wave < WAVE_COUNT; wave++) {
    if (!isUsableWave(wave)) { break; }
    usableWaveCount++;
  }
  if (usableWaveCount == 0u) {
    writeStatus(0u, 0u, 1u);
    return;
  }
  var quota: array<u32, ${r.stratumCount}>;
  let primaryWritten = waveStatus[waveStatusOffset];
  for (var slot = 0u; slot < primaryWritten; slot++) {
    if (roleOf(slot) == 0u) { quota[stratumOf(slot)]++; }
  }

  // The final accepted count is bounded by primary legacy rows plus all primary quotas.
  // This also bounds the chosenRows prefix when output storage is smaller.
  var requiredCount = 0u;
  var filled: array<u32, ${r.stratumCount}>;
  ${r.frameIds?`var chosenRows: array<u32, ${r.capacity}>;`:``}
  for (var wave = 0u; wave < usableWaveCount; wave++) {
    let written = waveStatus[waveStatusOffset + 4u * wave];
    for (var slot = 0u; slot < written; slot++) {
      let row = wave * WAVE_CAPACITY + slot;
      if (roleOf(row) == 2u) {
        if (wave == 0u) {
          if (requiredCount < OUTPUT_CAPACITY) {
            sourceRows[sourceRowsOffset + requiredCount] = row;
          }
          ${r.frameIds?`chosenRows[requiredCount] = row;`:``}
          requiredCount++;
        }
        continue;
      }
      let stratum = stratumOf(row);
      if (mask[maskOffset + row] == 0u || filled[stratum] >= quota[stratum]) { continue; }
      ${r.frameIds?`if (wave != 0u) {
        var duplicate = false;
        for (var previous = 0u; previous < requiredCount; previous++) {
          let chosen = chosenRows[previous];
          if (roleOf(chosen) != 2u && sameUnit(chosen, row)) {
            duplicate = true;
            break;
          }
        }
        if (duplicate) { continue; }
      }
      chosenRows[requiredCount] = row;`:``}
      if (requiredCount < OUTPUT_CAPACITY) {
        sourceRows[sourceRowsOffset + requiredCount] = row;
      }
      requiredCount++;
      filled[stratum]++;
    }
  }

  var unresolvedCount = 0u;
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    unresolvedCount += quota[stratum] - filled[stratum];
  }
  writeStatus(requiredCount, unresolvedCount, select(0u, 1u, usableWaveCount != WAVE_COUNT));`}),f(e,{id:`${n}-provenance`,operation:w,variant:`selected-stratum-and-probability`,invocationCount:a,bindings:[{name:`provenance`,view:r.provenance,type:`u32`,access:`read`},{name:`strata`,view:r.strata,type:`u32`,access:`read`},...r.inclusionProbabilities?[{name:`probabilities`,view:r.inclusionProbabilities,type:`f32`,access:`read`},{name:`selectionStatus`,view:o,type:`u32`,access:`read`}]:[],{name:`sourceRows`,view:i.sourceRows,type:`u32`,access:`read`},{name:`selectedStrata`,view:i.strata,type:`u32`,access:`read_write`},{name:`selectedProbabilities`,view:i.inclusionProbabilities,type:`f32`,access:`read_write`}],declarations:r.inclusionProbabilities?m:void 0,body:`
  let row = sourceRows[sourceRowsOffset + index];
  selectedStrata[selectedStrataOffset + index] = 0xffffffffu;
  selectedProbabilities[selectedProbabilitiesOffset + index] = bitcast<f32>(0x7fc00000u | (index & 0u));
  if (row == 0xffffffffu) { return; }
  if (provenance[provenanceOffset + 4u * row + 3u] == 2u) { return; }
  selectedStrata[selectedStrataOffset + index] = strata[strataOffset + row];
  ${r.inclusionProbabilities?`
  let overflow = selectionStatus[selectionStatusOffset + ${S.indexOf(`overflow`)}u];
  let unresolvedCount = selectionStatus[selectionStatusOffset + ${S.indexOf(`unresolvedCount`)}u];
  let inputIncomplete = selectionStatus[selectionStatusOffset + ${S.indexOf(`inputIncomplete`)}u];
  if (overflow != 0u || (inputIncomplete != 0u && unresolvedCount != 0u)) { return; }
  let probability = probabilities[probabilitiesOffset + row];
  if (isFiniteValue(probability) &&
      probability >= ${p(x)} &&
      probability <= 1.0) {
    selectedProbabilities[selectedProbabilitiesOffset + index] = probability;
  }`:``}`}),f(e,{id:`${n}-publish-status`,operation:w,variant:`publish-status`,invocationCount:1,bindings:[{name:`selectionStatus`,view:o,type:`u32`,access:`read`},...S.map(e=>({name:`${e}Out`,view:i.status[e],type:`u32`,access:`read_write`}))],body:S.map((e,t)=>`${e}Out[${e}OutOffset] = selectionStatus[selectionStatusOffset + ${t}u];`).join(`
`)})]}var D=class{id;props;constructor(e){let t=n(e,[`id`,`waves`,`capacity`,`stratumCount`,`provenance`,`waveStatus`,`strata`,`mask`,`frameIds`,`inclusionProbabilities`,`output`]),i=t.id??`continuous-survey-response`,a=n(t.output,[`sourceRows`,`strata`,`inclusionProbabilities`,`status`]),o=r(i,a.status,S),l=Object.freeze({...t,output:Object.freeze({...a,status:o})});c(i,{ids:a.sourceRows,status:o});let f=a.sourceRows.length;C(i,{...l,outputCapacity:f},l.frameIds!==void 0,l.inclusionProbabilities!==void 0,`gpu`);let p=l.waves*l.capacity;d(i,`provenance`,l.provenance,[`uint32x4`],p),d(i,`waveStatus`,l.waveStatus,[`uint32x4`],l.waves),d(i,`strata`,l.strata,[`uint32`],p),d(i,`mask`,l.mask,[`uint32`],p),l.frameIds!==void 0&&d(i,`frameIds`,l.frameIds,[`uint32`],p),l.inclusionProbabilities!==void 0&&d(i,`inclusionProbabilities`,l.inclusionProbabilities,[`float32`],p),d(i,`output.strata`,a.strata,[`uint32`],f),d(i,`output.inclusionProbabilities`,a.inclusionProbabilities,[`float32`],f);for(let e of S)d(i,`output.status.${e}`,o[e],[`uint32`],1);let m={"output.sourceRows":a.sourceRows,"output.strata":a.strata,"output.inclusionProbabilities":a.inclusionProbabilities,"output.status.count":o.count,"output.status.requiredCount":o.requiredCount,"output.status.overflow":o.overflow,"output.status.complete":o.complete,"output.status.unresolvedCount":o.unresolvedCount,"output.status.inputIncomplete":o.inputIncomplete};s(i,m,O(l)),u(i,m,[[a.sourceRows],{read:[a.sourceRows],write:[a.strata,a.inclusionProbabilities]},Object.values(o)]),this.id=i,this.props=l}getCommandNodes(e){let{id:t,props:n}=this,r={...O(n),sourceRows:n.output.sourceRows,selectedStrata:n.output.strata,selectedProbabilities:n.output.inclusionProbabilities,...n.output.status};return a(t,e,Object.values(r)),l(e,t,r),i(e.device,t,`selection status scratch`,S.length*Uint32Array.BYTES_PER_ELEMENT,`requires one uint32 per named status field`),E(e,t,n)}};function O(e){return{provenance:e.provenance,waveStatus:e.waveStatus,strata:e.strata,mask:e.mask,frameIds:e.frameIds,inclusionProbabilities:e.inclusionProbabilities}}var k=[.5,.5],A=.23,j=.24,M=h({parameters:g,caption:`Synthetic survey waves. A site inside the box does not respond.`,createInputs:({world:e})=>({width:e.width,window:{x:k[0]*e.width,y:1-k[1]}}),build(e,{width:t,window:n},{waves:r,capacity:i}){let a=r*i,o=i/4,s=new Float32Array(a*2),c=new Uint32Array(a*4),l=new Uint32Array(a),u=new Uint32Array(r*4);for(let e=0;e<r;e++){let n=e===0?.25:.75;u.set([i,i,i,0],e*4);for(let r=0;r<i;r++){let a=e*i+r,u=Math.floor(r/o);s[2*a]=(.05+.9*(r%o+n)/o)*t,s[2*a+1]=.08+.84*(u+n)/4,l[a]=Number(u>=2),c.set([0,10+e,r,e],a*4)}}let d=e.upload(`positions`,`float32x2`,s),f=e.allocate(`response-mask`,`uint32`,a),p=e.allocate(`source-rows`,`uint32`,i),m=e.allocate(`selected-strata`,`uint32`,i),h=e.allocate(`selected-probabilities`,`float32`,i),g=e.allocate(`count`,`uint32`,1),v=e.allocate(`unresolved-count`,`uint32`,1),y=A*t,b=new Uint32Array(a);return e.graph.add(new D({waves:r,capacity:i,stratumCount:2,provenance:e.upload(`provenance`,`uint32x4`,c).view,waveStatus:e.upload(`wave-status`,`uint32x4`,u).view,strata:e.upload(`strata`,`uint32`,l).view,mask:f.view,output:{sourceRows:p.view,strata:m.view,inclusionProbabilities:h.view,status:{count:g.view,requiredCount:e.allocate(`required-count`,`uint32`,1).view,overflow:e.allocate(`overflow`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view,unresolvedCount:v.view,inputIncomplete:e.allocate(`input-incomplete`,`uint32`,1).view}}})),{outputs:{positions:d,selected:_(e,p,d,`selected-positions`),selectedStrata:m,count:g,unresolvedCount:v},update:()=>{for(let e=0;e<a;e++)b[e]=Number(Math.abs(s[2*e]-n.x)>y||Math.abs(s[2*e+1]-n.y)>j);f.write(b)}}},rebuildOn:[`waves`,`capacity`],interaction:{kind:`window`,hint:`move nonresponse box`,rest:k,resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=A*r.width,{x:o,y:s}=e,c=o!==t.window.x||s!==t.window.y;t.window.x=o,t.window.y=s;let l=i(n.count)?.[0],u=i(n.unresolvedCount)?.[0];return{rerun:c,glyphs:[{shape:`box`,minimum:[o-a,s-j],maximum:[o+a,s+j]}],readout:l===void 0||u===void 0?`Nonresponse window`:`${l} selected · ${u} unfilled`}}},draw:({outputs:e})=>[{layer:`dots`,positions:e.positions,radius:3,context:!0},{layer:`dots`,positions:e.selected,values:e.selectedStrata,radius:5,ramp:`categorical`}]});export{M as default};