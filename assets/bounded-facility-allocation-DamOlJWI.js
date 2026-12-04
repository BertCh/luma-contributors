import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as r}from"./facility-score-reduction-CVLIiT6V.js";import{t as i}from"./location-allocation-construction-Bs5UuzsN.js";import{C as a,D as o,O as s,_ as c,f as l,j as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as p}from"./gpu-network-cost-matrix-CHCDcUzN.js";import{n as m}from"./define-run-CmSjKmXo.js";import{m as h}from"./inputs-whB07slW.js";import{i as g,s as _}from"./access-D1nF2LEq.js";import{r as v}from"./display-Bh6QGL9b.js";import{p as y,v as b}from"./roads-B18-dw0U.js";import{bd as x}from"./entry-preview-BpX85BBF.js";var S=32,C=8,w=65536,T=4096,E=4294967232,D=class{id;subsetCount;props;status;constructor(n){n=i(n);let{ports:r,...a}=n.output,o=r?.status.complete;this.props=n,this.id=n.id??`bounded-facility-allocation`,e(this.id,[`p-center`,`capacitated-p-median`].includes(n.operation),`operation must be p-center or capacitated-p-median`),c(this.id,`facilityCount`,n.facilityCount,1,S),c(this.id,`selectCount`,n.selectCount,1,Math.min(C,n.facilityCount)),c(this.id,`demandCount`,n.demand.length,1,n.operation===`p-center`?Math.min(E,Math.floor(4294967295/n.facilityCount)):T),this.subsetCount=O(n.facilityCount,n.selectCount),c(this.id,`subsetCount`,this.subsetCount,1,w);for(let[t,r,i,a]of[[`costs`,n.costs,`float32`,n.demand.length*n.facilityCount],[`demand`,n.demand,`float32`,n.demand.length],[`capacities`,n.capacities,`float32`,n.facilityCount],[`output.selectedFacilities`,n.output.selectedFacilities,`uint32`,n.facilityCount],[`output.assignments`,n.output.assignments,`uint32`,n.demand.length],[`output.objective`,n.output.objective,`float32`,1],[`output.status`,n.output.status,`uint32`,3]])u(r,[i],`${this.id} ${t}`),e(this.id,r.length===a,`${t} length must equal ${a}`);for(let[t,r,i]of[[`costsComplete`,n.costsComplete,`uint32`],[`costLimit`,n.costLimit,`float32`],[`output.ports.status.complete`,o,`uint32`]])r&&(u(r,[i],`${this.id} ${t}`),e(this.id,r.length===1,`${t} length must equal 1; received ${r.length}`));let f=[...Object.values(a),o],p=f.filter(e=>e!==void 0).map(e=>e.buffer);e(this.id,new Set(p).size===p.length,`outputs must use distinct buffers`),d(this.id,f,[n.costs,n.demand,n.capacities,n.costsComplete,n.costLimit]),s(this.id,`demandCount`,n.demand.length,l(n.costs.buffer.graph.device,4*n.facilityCount)),this.status=Object.freeze({complete:o??t(n.costs.buffer.graph,`${this.id}-complete`,`uint32`,1)})}getCommandNodes(e){let{id:i,props:c,subsetCount:u}=this,{ports:d,...p}=c.output;s(i,`demandCount`,c.demand.length,l(e.device,4*c.facilityCount)),o(i,e,[c.costs,c.demand,c.capacities,c.costsComplete,c.costLimit,this.status.complete,...Object.values(p)]),f(e,i,{costs:c.costs,demand:c.demand,capacities:c.capacities,costsComplete:c.costsComplete,costLimit:c.costLimit,"output.ports.status.complete":this.status.complete,...Object.fromEntries(Object.entries(p).map(([e,t])=>[`output.${e}`,t]))}),a(e.device,i,`subset scores`,u*16,`reduce facilityCount or selectCount`);let m=t(e,`${i}-scores`,`uint32`,u*4),h=Array.from({length:297},(e,t)=>O(Math.floor(t/9),t%9)),g=`const FACILITY_COUNT: u32 = ${c.facilityCount}u; const SELECT_COUNT: u32 = ${c.selectCount}u; const DEMAND_COUNT: u32 = ${c.demand.length}u;
const CAPACITATED: bool = ${c.operation===`capacitated-p-median`};
const BINOMIALS: array<u32,297> = array<u32,297>(${h.map(e=>`${e}u`).join(`,`)});
var<private> selection: array<u32,8>;
var<private> remaining: array<f32,8>;
fn infiniteCost() -> f32 { var bits: u32 = 0x7f800000u; return bitcast<f32>(bits); }
fn initializeSubset(subset: u32) {
  var rank = subset; var first = 0u;
  for (var slot = 0u; slot < SELECT_COUNT; slot++) {
    for (var candidate = first; candidate < FACILITY_COUNT; candidate++) {
      let suffixCount = BINOMIALS[(FACILITY_COUNT - candidate - 1u) * 9u + SELECT_COUNT - slot - 1u];
      if (rank < suffixCount) { selection[slot] = candidate; remaining[slot] = capacities[capacitiesOffset + candidate]; first = candidate + 1u; break; }
      rank -= suffixCount;
    }
  }
}
fn chooseFacility(row: u32) -> u32 {
  let weight = demand[demandOffset + row]; var best = 0xffffffffu; var bestCost = infiniteCost();
  for (var slot = 0u; slot < SELECT_COUNT; slot++) {
    let cost = costs[costsOffset + row * FACILITY_COUNT + selection[slot]];
    if (cost >= 0.0 && cost < bestCost && (!CAPACITATED || remaining[slot] >= weight)) { best = slot; bestCost = cost; }
  }
  if (best != 0xffffffffu && CAPACITATED) { remaining[best] -= weight; }
  return best;
}
fn isFiniteNonnegative(value: f32) -> bool { return value >= 0.0 && (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }`,_=[{name:`costs`,view:c.costs,type:`f32`,access:`read`},{name:`demand`,view:c.demand,type:`f32`,access:`read`},{name:`capacities`,view:c.capacities,type:`f32`,access:`read`}],v=c.operation===`capacitated-p-median`,y=r(e,{id:`${i}-reduce`,operation:`GPUBoundedFacilityAllocation`,scores:m,candidateCount:u});return[n(e,{id:`${i}-score`,operation:`GPUBoundedFacilityAllocation`,variant:c.operation,invocationCount:u*(v?1:64),workgroupSize:64,guardIndex:v,bindings:[..._,{name:`scores`,view:m,type:`u32`,access:`read_write`}],declarations:v?g:`${g.replace(`var<private> selection`,`var<workgroup> selection`)}
var<workgroup> partialMissing: array<u32, 64>;
var<workgroup> partialMaximum: array<f32, 64>;
var<workgroup> partialInvalid: array<u32, 64>;`,body:v?`initializeSubset(index); var objective = 0.0; var unassigned = 0u; var valid = 1u;
  if (CAPACITATED) { for (var candidate = 0u; candidate < FACILITY_COUNT; candidate++) { if (!isFiniteNonnegative(capacities[capacitiesOffset + candidate])) { valid = 0u; } } }
  for (var row = 0u; row < DEMAND_COUNT; row++) {
    let weight = demand[demandOffset + row];
    if (!isFiniteNonnegative(weight)) { valid = 0u; unassigned++; continue; }
    let slot = chooseFacility(row);
    if (slot == 0xffffffffu) { unassigned++; continue; }
    let cost = costs[costsOffset + row * FACILITY_COUNT + selection[slot]];
    if (CAPACITATED) { objective += weight * cost; } else { objective = max(objective, cost); }
  }
  scores[scoresOffset + index * 4u] = unassigned;
  scores[scoresOffset + index * 4u + 1u] = bitcast<u32>(objective);
  scores[scoresOffset + index * 4u + 2u] = index;
  scores[scoresOffset + index * 4u + 3u] = 1u - valid;`:`if (localInvocationIndex == 0u && workgroupIndex < ${u}u) { initializeSubset(workgroupIndex); }
  workgroupBarrier();
  var missing = 0u; var maximum = 0.0; var invalid = 0u;
  if (workgroupIndex < ${u}u) {
    for (var row = localInvocationIndex; row < DEMAND_COUNT; row += 64u) {
      if (!isFiniteNonnegative(demand[demandOffset + row])) { missing++; invalid = 1u; continue; }
      let slot = chooseFacility(row);
      if (slot == 0xffffffffu) { missing++; continue; }
      maximum = max(maximum, costs[costsOffset + row * FACILITY_COUNT + selection[slot]]);
    }
  }
  partialMissing[localInvocationIndex] = missing;
  partialMaximum[localInvocationIndex] = maximum;
  partialInvalid[localInvocationIndex] = invalid;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      partialMissing[localInvocationIndex] += partialMissing[localInvocationIndex + stride];
      partialMaximum[localInvocationIndex] = max(partialMaximum[localInvocationIndex], partialMaximum[localInvocationIndex + stride]);
      partialInvalid[localInvocationIndex] |= partialInvalid[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && workgroupIndex < ${u}u) {
    scores[scoresOffset + workgroupIndex * 4u] = partialMissing[0];
    scores[scoresOffset + workgroupIndex * 4u + 1u] = bitcast<u32>(partialMaximum[0]);
    scores[scoresOffset + workgroupIndex * 4u + 2u] = workgroupIndex;
    scores[scoresOffset + workgroupIndex * 4u + 3u] = partialInvalid[0];
  }`}),...y.nodes,n(e,{id:`${i}-choose`,operation:`GPUBoundedFacilityAllocation`,variant:`choose`,invocationCount:1,workgroupSize:2,bindings:[..._,{name:`winner`,view:y.winner,type:`u32`,access:`read`},{name:`selected`,view:c.output.selectedFacilities,type:`u32`,access:`read_write`},...v?[{name:`assignments`,view:c.output.assignments,type:`u32`,access:`read_write`}]:[],{name:`objective`,view:c.output.objective,type:`f32`,access:`read_write`},{name:`status`,view:c.output.status,type:`u32`,access:`read_write`}],declarations:g,body:`initializeSubset(winner[winnerOffset + 2u]);
  for (var candidate = 0u; candidate < FACILITY_COUNT; candidate++) { selected[selectedOffset + candidate] = 0u; }
  for (var slot = 0u; slot < SELECT_COUNT; slot++) { selected[selectedOffset + selection[slot]] = 1u; }
  ${v?`for (var row = 0u; row < DEMAND_COUNT; row++) {
    var assignment = 0xffffffffu;
    if (isFiniteNonnegative(demand[demandOffset + row])) { let slot = chooseFacility(row); if (slot != 0xffffffffu) { assignment = selection[slot]; } }
    assignments[assignmentsOffset + row] = assignment;
  }`:``}
  let missing = winner[winnerOffset]; let valid = 1u - winner[winnerOffset + 3u];
  objective[objectiveOffset] = select(infiniteCost(), bitcast<f32>(winner[winnerOffset + 1u]), missing == 0u && valid == 1u);
  status[statusOffset] = missing; status[statusOffset + 1u] = valid;
  status[statusOffset + 2u] = select(0u, 1u, !CAPACITATED && valid == 1u);`}),...v||c.demand.length===0?[]:[n(e,{id:`${i}-assign`,operation:`GPUBoundedFacilityAllocation`,variant:`p-center-assign`,invocationCount:c.demand.length,bindings:[..._,{name:`winner`,view:y.winner,type:`u32`,access:`read`},{name:`assignments`,view:c.output.assignments,type:`u32`,access:`read_write`}],declarations:g,body:`initializeSubset(winner[winnerOffset + 2u]);
  var assignment = 0xffffffffu;
  if (isFiniteNonnegative(demand[demandOffset + index])) {
    let slot = chooseFacility(index);
    if (slot != 0xffffffffu) { assignment = selection[slot]; }
  }
  assignments[assignmentsOffset + index] = assignment;`})],n(e,{id:`${i}-cost-certificate`,operation:`GPUBoundedFacilityAllocation`,variant:`cost-certificate`,invocationCount:2,bindings:[...c.costsComplete?[{name:`costsComplete`,view:c.costsComplete,type:`u32`,access:`read`}]:[],...c.costLimit?[{name:`costLimit`,view:c.costLimit,type:`f32`,access:`read`}]:[],{name:`status`,view:c.output.status,type:`u32`,access:`read_write`},{name:`complete`,view:this.status.complete,type:`u32`,access:`read_write`}],body:`if (index == 0u) {
  let whole = status[statusOffset + 1u] != 0u${c.costsComplete?` && costsComplete[costsCompleteOffset] != 0u`:``}${c.costLimit?` && bitcast<u32>(costLimit[costLimitOffset]) == 0x7f800000u`:``};
  complete[completeOffset] = u32(whole);
  if (!whole) { status[statusOffset + 2u] = 0u; }
}`})]}};function O(e,t){if(t>e)return 0;let n=1;for(let r=1;r<=t;r++)n=n*(e-r+1)/r;return Math.round(n)}var k=48,A=8,j=m({parameters:x,caption:`The chosen facilities (bright) and the demand each serves. Capacitated mode assigns demand in row order.`,createInputs:({random:e,world:t})=>g(e,t,A,k),build(e,t,n){let{network:r}=t,{topology:i}=h(e,r),a=e.allocate(`cost-matrix`,`float32`,384),o=e.allocate(`costs-complete`,`uint32`,1);e.graph.add(new p({topology:i,startNodes:e.upload(`start-nodes`,`uint32`,t.demandNodes).view,targetNodes:e.upload(`target-nodes`,`uint32`,t.facilityNodes).view,maximumIterations:48,output:{costs:a.view,status:{converged:o.view}}}));let s=e.allocate(`capacities`,`float32`,A),c=e.allocate(`selected`,`uint32`,A),l=e.allocate(`assignments`,`uint32`,k),u=e.allocate(`objective`,`float32`,1),d=e.allocate(`status`,`uint32`,3),f=e.allocate(`allocation-complete`,`uint32`,1),m=Math.round(n.selectCount);e.graph.add(new D({operation:n.operation===0?`p-center`:`capacitated-p-median`,facilityCount:A,selectCount:m,costs:a.view,costsComplete:o.view,demand:e.upload(`demand`,`float32`,Float32Array.from(t.population,e=>Math.round(e))).view,capacities:s.view,output:{selectedFacilities:c.view,assignments:l.view,objective:u.view,status:d.view,ports:{status:{complete:f.view}}}}));let g=t.population.reduce((e,t)=>e+Math.round(t),0);return{outputs:{...b(e,r),assignments:l,selected:c,complete:f,selectedIds:v(e,{id:`selected`,flags:c,count:A}),demands:e.upload(`demands`,`float32x2`,t.demandPositions),candidates:e.upload(`candidates`,`float32x2`,t.facilityPositions)},update:e=>{s.write(new Float32Array(A).fill(g/m*e.capacity))}}},async afterRun({outputs:e}){let t=await e.complete.buffer.readAsync();return{complete:new Uint32Array(t.buffer,t.byteOffset,1)[0]!==0}},rebuildOn:[`operation`,`selectCount`],interaction:{kind:`probe`,hint:`hover a facility`,rest:({inputs:e,toUnit:t})=>t([e.facilityPositions[0],e.facilityPositions[1]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=i(n.complete),o=i(n.selected),s=i(n.assignments);if(!a)return{};if(!a[0])return{readout:`Assignments unavailable due to incomplete costs or invalid inputs`};if(!o||!s)return{};let c=0,l=1/0;for(let n=0;n<A;n++){if(o[n]!==1)continue;let r=Math.hypot(t.facilityPositions[n*2]-e.x,t.facilityPositions[n*2+1]-e.y);r<l&&(l=r,c=n)}let u=[t.facilityPositions[c*2],t.facilityPositions[c*2+1]],d=[{shape:`ring`,at:u,radius:.04}],f=0,p=0;for(let e=0;e<s.length;e++)s[e]===c&&(f++,p+=Math.round(t.population[e]),d.length<200&&d.push({shape:`line`,from:u,to:[t.demandPositions[e*2],t.demandPositions[e*2+1]]}));let m=t.population.reduce((e,t)=>e+Math.round(t),0)/Math.round(r.selectCount)*r.capacity,h=r.operation===0?`${p}`:`${p} of ${m.toFixed(0)}`;return{spotlight:null,glyphs:d,readout:`facility ${c+1} · serves ${f} · load ${h}`}}},draw:({outputs:e,extra:t,theme:n})=>[y(e),...t?.complete?[{layer:`dots`,positions:e.demands,values:e.assignments,radius:7},..._(e.candidates,n,{ids:e.selectedIds,radius:11})]:[{layer:`dots`,positions:e.demands,context:!0,radius:7}]]});export{j as default};