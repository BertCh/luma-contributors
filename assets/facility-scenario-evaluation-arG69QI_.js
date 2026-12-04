import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,o as i,r as a,t as o}from"./gpu-robust-facility-choice-CtX4CpGn.js";import{n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{b as l,d as u,s as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as f,i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as m,N as h,O as g,P as _,_ as v,j as y,v as b,w as x}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as S}from"./gpu-segmented-reduction-CKOHljCl.js";import{r as C}from"./wgsl-common-BKrfDSni.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{n as E,o as D}from"./text-fVlFSh6m.js";import{md as O}from"./entry-preview-BpX85BBF.js";var k=u;function A(e,t,n,r,i,a){let{mask:o,eligibilityComplete:s,output:c}=a,{ids:l,selectedFacilities:u,status:f}=c;return d(e,{id:`${t}-internal-generate-candidates`,operation:`GPUFacilityScenarioEvaluation`,variant:`generate-facility-candidates`,invocationCount:n,constants:{FACILITY_COUNT:r,SELECT_COUNT:i,DECISION_CAPACITY:n},bindings:[...o?[k(`mask`,o)]:[],...s?[k(`eligibilityComplete`,s)]:[],k(`candidateIds`,l,`read_write`),k(`selectedFacilities`,u,`read_write`),k(`count`,f.count,`read_write`),k(`requiredCount`,f.requiredCount,`read_write`),k(`overflow`,f.overflow,`read_write`),k(`complete`,f.complete,`read_write`)],declarations:`
override FACILITY_COUNT: u32;
override SELECT_COUNT: u32;
override DECISION_CAPACITY: u32;
const MISSING_ROW: u32 = 0xffffffffu;

// With at most 32 facilities and eight selections, even the maximum product
// before division is 8 * choose(32, 8) = 84,146,400, within uint32.
fn getCombinationCount(facilityCount: u32, selectCount: u32) -> u32 {
  if (facilityCount < selectCount) { return 0u; }
  var combinations = 1u;
  for (var pickedCount = 1u; pickedCount <= selectCount; pickedCount++) {
    combinations = combinations * (facilityCount - pickedCount + 1u) / pickedCount;
  }
  return combinations;
}`,body:`
  ${o?`var eligibleMask = 0u;
  for (var facilityRow = 0u; facilityRow < FACILITY_COUNT; facilityRow++) {
    if (mask[maskOffset + facilityRow] != 0u) {
      eligibleMask |= 1u << facilityRow;
    }
  }`:`let eligibleMask = 0xffffffffu >> (32u - FACILITY_COUNT);`}
  let eligibleCount = countOneBits(eligibleMask);
  let required = getCombinationCount(eligibleCount, SELECT_COUNT);
  let retained = min(required, DECISION_CAPACITY);
  if (index == 0u) {
    let dropped = required > DECISION_CAPACITY;
    let certified = ${s?`eligibilityComplete[eligibilityCompleteOffset] == 1u`:`true`};
    count[countOffset] = retained;
    requiredCount[requiredCountOffset] = required;
    overflow[overflowOffset] = select(0u, 1u, dropped);
    complete[completeOffset] = select(0u, 1u, !dropped && certified);
  }

  let rowOffset = selectedFacilitiesOffset + index * SELECT_COUNT;
  if (index >= retained) {
    candidateIds[candidateIdsOffset + index] = MISSING_ROW;
    for (var slot = 0u; slot < SELECT_COUNT; slot++) {
      selectedFacilities[rowOffset + slot] = MISSING_ROW;
    }
    return;
  }

  // Skip the lexicographic block for each possible next facility using its suffix count.
  var rank = index;
  var remainingMask = eligibleMask;
  var slot = 0u;
  var identity = 0u;
  for (var eligibleRow = 0u; eligibleRow < eligibleCount && slot < SELECT_COUNT; eligibleRow++) {
    let facilityRow = firstTrailingBit(remainingMask);
    remainingMask &= remainingMask - 1u;
    let suffixCount = getCombinationCount(eligibleCount - eligibleRow - 1u, SELECT_COUNT - slot - 1u);
    if (rank < suffixCount) {
      selectedFacilities[rowOffset + slot] = facilityRow;
      identity |= 1u << facilityRow;
      slot++;
    } else {
      rank -= suffixCount;
    }
  }
  candidateIds[candidateIdsOffset + index] = identity;`})}var j=2**20,M=2**59,N=`GPUFacilityScenarioEvaluation`,P=u;function F(e,t,n,r,i,a){let{facilityCount:o,selectCount:s,demandCount:c,selectedFacilities:u,travelCosts:f,demand:p}=n,m=r*i,h=m*c,g=(n,r,i)=>l(e,`${t}-internal-${n}`,r,i),_=g(`terms`,`float32`,h),v=g(`term-status`,`uint32`,h),y=g(`offsets`,`uint32`,m+1),b=g(`sums`,`float32`,m),x=g(`cell-status`,`uint32`,m);return{costs:b,cellStatus:x,nodes:[d(e,{id:`${t}-score-demand`,operation:N,variant:`score-demand`,invocationCount:Math.max(m+1,h),constants:{FACILITY_COUNT:o,SELECT_COUNT:s,DEMAND_COUNT:c,SCENARIO_COUNT:i,CELL_COUNT:m,MAXIMUM_INPUT:M},bindings:[P(`selectedFacilities`,u),{...P(`travelCostBits`,f),type:`u32`},{...P(`demandBits`,p),type:`u32`},P(`terms`,_,`read_write`),P(`termStatus`,v,`read_write`),P(`offsets`,y,`read_write`)],declarations:`
override FACILITY_COUNT: u32;
override SELECT_COUNT: u32;
override DEMAND_COUNT: u32;
override SCENARIO_COUNT: u32;
override CELL_COUNT: u32;
override MAXIMUM_INPUT: f32;
const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
// Max reduction keeps malformed operands observable even in an infeasible cell.
const UNREACHABLE: u32 = 1u;
const MALFORMED: u32 = 2u;

fn isUsableOperand(bits: u32) -> bool {
  return (bits & 0x7fffffffu) == 0u ||
    (bits >= MINIMUM_NORMAL_BITS && bits <= bitcast<u32>(MAXIMUM_INPUT));
}

fn getDemandTerm(decision: u32, scenarioRow: u32, demandRow: u32) -> vec2u {${a?`
  // Empty capacity rows contribute an infeasible decision without reading demand or travel costs.
  if (selectedFacilities[selectedFacilitiesOffset + decision * SELECT_COUNT] == 0xffffffffu) {
    return vec2u(0u, UNREACHABLE);
  }`:``}
  let weightBits = demandBits[demandBitsOffset + scenarioRow * DEMAND_COUNT + demandRow];
  if (!isUsableOperand(weightBits)) { return vec2u(0u, MALFORMED); }
  let hasDemand = (weightBits & 0x7fffffffu) != 0u;
  var selectedMask = 0u;
  var nearestCost = MAXIMUM_INPUT;
  var reachable = false;
  for (var slot = 0u; slot < SELECT_COUNT; slot++) {
    let facilityRow = selectedFacilities[selectedFacilitiesOffset + decision * SELECT_COUNT + slot];
    if (facilityRow >= FACILITY_COUNT) { return vec2u(0u, MALFORMED); }
    let facilityBit = 1u << facilityRow;
    if ((selectedMask & facilityBit) != 0u) { return vec2u(0u, MALFORMED); }
    selectedMask |= facilityBit;
    if (hasDemand) {
      let bits = travelCostBits[travelCostBitsOffset + facilityRow * DEMAND_COUNT + demandRow];
      if (bits != 0x7f800000u) {
        if (!isUsableOperand(bits)) { return vec2u(0u, MALFORMED); }
        let cost = bitcast<f32>(select(bits, 0u, (bits & 0x7fffffffu) == 0u));
        nearestCost = min(nearestCost, cost);
        reachable = true;
      }
    }
  }
  if (!hasDemand) { return vec2u(0u, 0u); }
  if (!reachable) { return vec2u(0u, UNREACHABLE); }
  let weightedCostBits = bitcast<u32>(bitcast<f32>(weightBits) * nearestCost);
  return vec2u(select(0u, weightedCostBits, weightedCostBits >= MINIMUM_NORMAL_BITS), 0u);
}`,body:`
  if (index <= CELL_COUNT) {
    offsets[offsetsOffset + index] = index * DEMAND_COUNT;
  }
  if (index < CELL_COUNT * DEMAND_COUNT) {
    let cell = index / DEMAND_COUNT;
    let contribution =
      getDemandTerm(cell / SCENARIO_COUNT, cell % SCENARIO_COUNT, index % DEMAND_COUNT);
    terms[termsOffset + index] = bitcast<f32>(contribution.x);
    termStatus[termStatusOffset + index] = contribution.y;
  }`}),...new S({id:`${t}-sum-demand`,input:_,segmentOffsets:y,output:b,operation:`sum`}).getCommandNodes(e),...new S({id:`${t}-reduce-demand-status`,input:v,segmentOffsets:y,output:x,operation:`max`}).getCommandNodes(e)]}}function I(e,t,n,r,i,o){let{scenario:s,candidatesComplete:c,output:l,decisionCount:u,scenarioCount:f}=n,p=[[`candidatesComplete`,c],[`sourceCostsComplete`,s.costsComplete],[`demandComplete`,s.demandComplete]],m=p.filter(([,e])=>e!==void 0).map(([e])=>`${e}[${e}Offset] == 1u`);return d(e,{id:`${t}-publish-costs`,operation:N,variant:o?`publish-generated-costs`:`publish-supplied-costs`,invocationCount:u*f,constants:o?{MAXIMUM_COST:a}:{},bindings:[{...P(`sourceCostBits`,r),type:`u32`},{...P(`costBits`,l.costs,`read_write`),type:`u32`},P(`costsComplete`,i,`read_write`),P(`inputIncomplete`,l.status.inputIncomplete,`read_write`),...o?[P(`cellStatus`,o)]:[],...p.flatMap(([e,t])=>t===void 0?[]:[P(e,t)])],declarations:o?`override MAXIMUM_COST: f32;\n${C}`:``,body:`
  let bits = sourceCostBits[sourceCostBitsOffset + index];
  ${o?`let classification = cellStatus[cellStatusOffset + index];
  let malformed = classification == 2u || bits > bitcast<u32>(MAXIMUM_COST);
  let costOrUnreachable = select(bits, 0x7f800000u, classification == 1u);
  costBits[costBitsOffset + index] = select(costOrUnreachable, bitcast<u32>(getNaN()), malformed);`:`costBits[costBitsOffset + index] = bits;`}
  if (index == 0u) {
    let certified = ${m.join(` && `)||`true`};
    costsComplete[costsCompleteOffset] = select(0u, 1u, certified);
    inputIncomplete[inputIncompleteOffset] = select(1u, 0u, certified);
  }`})}function L(e,t,n){let{candidateIds:r,decisionCount:i,output:a}=n;return d(e,{id:`${t}-publish-identities`,operation:N,variant:`publish-identities`,invocationCount:3,constants:{DECISION_COUNT:i},bindings:[P(`candidateIds`,r),P(`selectedDecisions`,a.selectedDecisions),P(`selectedDecisionIds`,a.selectedDecisionIds,`read_write`)],declarations:`override DECISION_COUNT: u32;`,body:`
  let decision = selectedDecisions[selectedDecisionsOffset + index];
  var identity = 0xffffffffu;
  if (decision < DECISION_COUNT) {
    identity = candidateIds[candidateIdsOffset + decision];
  }
  selectedDecisionIds[selectedDecisionIdsOffset + index] = identity;`})}var R=[`complete`,`invalidCount`,`inputIncomplete`],z=`GPUFacilityScenarioEvaluation`,B=[`count`,`requiredCount`,`overflow`,`complete`],V=[`facilityCount`,`selectCount`,`demandCount`,`travelCosts`,`demand`,`costsComplete`,`demandComplete`],H=class{id;estimatedCommandNodeCount;props;allowInfeasibleCosts;generation;inputViews;outputViews;constructor(t){let r=s(t,[`id`,`decisionCount`,`scenarioCount`,`candidateIds`,`candidatesComplete`,`scenario`,`parameters`,`output`]),i=r.id??`facility-scenario-evaluation`;this.id=i;let a=U(i,r.scenario);e(i,typeof r.output==`object`&&r.output!==null,`output must contain the caller-owned views`);let{candidates:o,...l}=s(r.output,[`costs`,`scenarioMinimum`,`regrets`,`maximumRegret`,`conditionalValueAtRisk`,`expectedCost`,`selectedDecisions`,`selectedDecisionIds`,`candidates`,`status`]);e(i,typeof l.status==`object`&&l.status!==null,`output.status must contain complete, invalidCount and inputIncomplete`);let u=c(i,l.status,R),d,f=r.candidateIds,m=r.candidatesComplete;if(a.kind===`generated-demand`){e(i,f===void 0,`candidateIds must be omitted for scenario.kind generated-demand (use output.candidates.ids)`);let t=W(i,o);this.generation={mask:a.mask,eligibilityComplete:m,output:t},f=t.ids,m=t.status.complete,d={kind:`demand`,...s(a,V),selectedFacilities:t.selectedFacilities}}else e(i,o===void 0,`output.candidates must be omitted for supplied facility rows or costs`),d=a;this.allowInfeasibleCosts=d.kind===`demand`||d.allowInfeasibleCosts===!0;let{decisionCount:h,scenarioCount:y}=r;v(i,`decisionCount`,h,1,n),v(i,`scenarioCount`,y,1,256);let S=h*y,C=[[`parameters`,r.parameters,`float32`,1]],w=[];if(d.kind===`costs`)C.push([`scenario.costs`,d.costs,`float32`,S]);else{let{facilityCount:e,selectCount:t,demandCount:n}=d;if(v(i,`scenario.facilityCount`,e,1,32),v(i,`scenario.selectCount`,t,1,Math.min(e,8)),v(i,`scenario.demandCount`,n,1,256),g(i,`decisionCount * scenarioCount * scenario.demandCount`,S*n,j),C.push([`scenario.travelCosts`,d.travelCosts,`float32`,e*n],[`scenario.demand`,d.demand,`float32`,y*n]),this.generation){let{mask:n,output:r}=this.generation;n!==void 0&&C.push([`scenario.mask`,n,`uint32`,e]),w.push([`output.candidates.selectedFacilities`,r.selectedFacilities,`uint32`,h*t],...B.map(e=>[`output.candidates.status.${e}`,r.status[e],`uint32`,1]))}else C.push([`scenario.selectedFacilities`,d.selectedFacilities,`uint32`,h*t])}d.demandComplete!==void 0&&C.push([`scenario.demandComplete`,d.demandComplete,`uint32`,1]),r.candidatesComplete!==void 0&&C.push([`candidatesComplete`,r.candidatesComplete,`uint32`,1]),d.costsComplete!==void 0&&C.push([`scenario.costsComplete`,d.costsComplete,`uint32`,1]);let T=this.generation?`output.candidates.ids`:`candidateIds`,E=K(i,T,f,`uint32`,h),D={[T]:E};this.props={...r,candidateIds:E,candidatesComplete:m,scenario:d,output:{...l,status:u}},this.inputViews={...this.generation?{}:D,...G(i,C)};let O=G(i,[[`output.scenarioMinimum`,l.scenarioMinimum,`float32`,y],[`output.regrets`,l.regrets,`float32`,S],[`output.maximumRegret`,l.maximumRegret,`float32`,h],[`output.conditionalValueAtRisk`,l.conditionalValueAtRisk,`float32`,h],[`output.expectedCost`,l.expectedCost,`float32`,h],[`output.selectedDecisions`,l.selectedDecisions,`uint32`,3],[`output.status.complete`,u.complete,`uint32`,1],[`output.status.invalidCount`,u.invalidCount,`uint32`,1]]);this.outputViews={...O,...this.generation?D:{},...G(i,[[`output.costs`,l.costs,`float32`,S],[`output.selectedDecisionIds`,l.selectedDecisionIds,`uint32`,3],[`output.status.inputIncomplete`,u.inputIncomplete,`uint32`,1],...w])},p(i,this.outputViews),x(i,this.outputViews,this.inputViews),x(i,O,{"output.costs":l.costs}),_(i,{"output.selectedDecisionIds":l.selectedDecisionIds},{"output.selectedDecisions":l.selectedDecisions,"output.candidates.ids":this.generation?.output.ids}),this.generation&&_(i,{"output.costs":l.costs,"output.status.inputIncomplete":u.inputIncomplete},{"output.candidates.status.complete":this.generation.output.status.complete}),this.estimatedCommandNodeCount=16+(d.kind===`demand`?3:0)+ +!!this.generation+(this.allowInfeasibleCosts?2:0),b(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,generation:i}=this,{decisionCount:a,scenarioCount:s,scenario:c,parameters:u,output:d}=n;if(f(e,t,{...this.inputViews,...this.outputViews}),c.kind===`demand`){let n=a*s,r=Math.max(n+1,n*c.demandCount)*4,i=`decisionCount * scenarioCount * scenario.demandCount scratch`;m(e.device,t,i,r,`reduce decisionCount, scenarioCount or scenario.demandCount`),g(t,`${i} byteLength`,r,e.device.limits.maxBufferSize)}let p=`${t}-choice`;r(e.device,p,a,s);let h=l(e,`${t}-internal-costs-complete`,`uint32`,1),_=c.kind===`costs`?{costs:c.costs,nodes:[],cellStatus:void 0}:F(e,t,c,a,s,i!==void 0),{complete:v,invalidCount:y}=d.status,b=new o({id:p,decisionCount:a,scenarioCount:s,parameters:u,costs:d.costs,costsComplete:h,allowInfeasibleCosts:this.allowInfeasibleCosts,output:{...d,status:{complete:v,invalidCount:y}}}).getCommandNodes(e);return[...i&&c.kind===`demand`?[A(e,t,a,c.facilityCount,c.selectCount,i)]:[],..._.nodes,I(e,t,n,_.costs,h,_.cellStatus),...b,L(e,t,n)]}};function U(t,n){e(t,typeof n==`object`&&!!n,`scenario must supply the costs or demand source, including generated-demand`);let r=n.kind;if(e(t,r===`costs`||r===`demand`||r===`generated-demand`,`scenario.kind must be costs or demand or generated-demand`),r===`costs`){let i=s(n,[`costs`,`costsComplete`,`demandComplete`,`allowInfeasibleCosts`]);return e(t,i.allowInfeasibleCosts===void 0||typeof i.allowInfeasibleCosts==`boolean`,`scenario.allowInfeasibleCosts must be a boolean`),{kind:r,...i}}return r===`generated-demand`?(e(t,n.selectedFacilities===void 0,`scenario.selectedFacilities must be omitted for scenario.kind generated-demand (use output.candidates.selectedFacilities)`),{kind:r,...s(n,[...V,`mask`])}):{kind:r,...s(n,[...V,`selectedFacilities`])}}function W(t,n){e(t,typeof n==`object`&&!!n,`output.candidates must contain caller-owned ids, selectedFacilities and status for generated-demand`);let r=s(n,[`ids`,`selectedFacilities`,`status`]);e(t,typeof r.status==`object`&&r.status!==null,`output.candidates.status must contain count, requiredCount, overflow and complete`);let i=c(t,r.status,B,`output.candidates.status`);return{...r,status:i}}function G(e,t){let n={};for(let[r,i,a,o]of t)n[r]=K(e,r,i,a,o);return n}function K(e,t,n,r,i){let a=n;return y(a,[r],{id:e,contributor:z},t),h(e,t,a,i),a}var q=[91,12,43],J=2,Y=4,ee=4,X=q.length,Z=X*Y,Q=[0,26],$=[{score:`maximumRegret`,label:`Max regret`,winner:`minimaxRegret`},{score:`conditionalValueAtRisk`,label:`Cost CVaR`,winner:`conditionalValueAtRisk`},{score:`expectedCost`,label:`Mean cost`,winner:`expectedCost`}],te=w({parameters:O,caption:`Four synthetic demand scenarios per plan. Stars mark the winning candidate IDs.`,createInputs:()=>({demand:Float32Array.of(0,6,7,1,4,0,3,4,4,1,0,10,4,1,0,8),travelCosts:Float32Array.of(0,1,1,2,1,0,1,2,1,1,0,2),selectedFacilities:Uint32Array.of(1,2,2,0,0,1)}),build(e,t){let n=e.upload(`demand`,`float32`,t.demand),r=e.allocate(`parameters`,`float32`,1),a=e.allocate(`costs`,`float32`,Z),o=e.allocate(`maximum-regret`,`float32`,X),s=e.allocate(`cost-cvar`,`float32`,X),c=e.allocate(`expected-cost`,`float32`,X),l=e.allocate(`selected-decision-ids`,`uint32`,$.length);return e.graph.add(new H({decisionCount:X,scenarioCount:Y,candidateIds:e.upload(`candidate-ids`,`uint32`,Uint32Array.from(q)).view,parameters:r.view,scenario:{kind:`demand`,facilityCount:3,selectCount:J,demandCount:ee,selectedFacilities:e.upload(`facility-rows`,`uint32`,t.selectedFacilities).view,travelCosts:e.upload(`travel-costs`,`float32`,t.travelCosts).view,demand:n.view},output:{costs:a.view,scenarioMinimum:e.allocate(`scenario-minimum`,`float32`,Y).view,regrets:e.allocate(`regrets`,`float32`,Z).view,maximumRegret:o.view,conditionalValueAtRisk:s.view,expectedCost:c.view,selectedDecisions:e.allocate(`selected-decisions`,`uint32`,$.length).view,selectedDecisionIds:l.view,status:{complete:e.allocate(`complete`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,inputIncomplete:e.allocate(`input-incomplete`,`uint32`,1).view}}})),{outputs:{costs:a,maximumRegret:o,conditionalValueAtRisk:s,expectedCost:c,selectedDecisionIds:l},update:e=>{t.demand[0]=e.demand,n.write(t.demand),r.write(i(e.alpha))}}},interaction:T(O,{kind:`pad`,hint:`vary risk and demand`,x:`alpha`,y:`demand`,decorate:(e,t,{outputs:n,peek:r})=>{let i=r(n.selectedDecisionIds);return{focus:i?Array.from(i):[],glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`alpha ${e.alpha.toFixed(3)} · demand ${e.demand}`}}}),draw:({interaction:e,outputs:n,world:r})=>{let i=[.08,.69,.94,.91],a=E({rectangle:D(r,i),x:{categories:q.map(String),title:`Scenario costs by plan`},y:{range:Q,ticks:[10,20]}});return[{layer:`text`,...a.grid},{layer:`chart`,kind:`bars`,values:n.costs,range:Q,rectangle:i},{layer:`text`,labels:a.labels,rules:a.rules},...$.flatMap(({score:i,label:a,winner:o},s)=>{let c=[.04+s/3,.23,.29+s/3,.52],l=Array.isArray(e.focus)?e.focus[t[o]]:void 0,u=E({rectangle:D(r,c),x:{categories:q.map(e=>e===l?`${e}*`:String(e)),title:a},y:{range:Q,ticks:[10,20]}});return[{layer:`text`,...u.grid},{layer:`chart`,kind:`bars`,values:n[i],range:Q,rectangle:c},{layer:`text`,labels:u.labels,rules:u.rules}]})]}});export{te as default};