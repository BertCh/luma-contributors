import{a as e,d as t,s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as i}from"./analysis-validation-error-CvcPbFHS.js";import{rt as a}from"./dist-DkmyNt-b.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{t as l}from"./validate-writable-import-handles-G4nkyxoD.js";import{C as u,D as d,N as f,O as p,_ as m,j as h,v as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as v,i as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as b,i as x,n as S,r as C,t as w}from"./gpu-active-set-B6c8ALLx.js";import{n as T}from"./define-run-CmSjKmXo.js";import{M as E,N as D,V as O}from"./pointer-overlay-BrluZLp7.js";import{hg as k}from"./entry-preview-BpX85BBF.js";var A=`active-set-iterations`,j={"active-set":0,adaptive:1,"whole-grid":2},M=[`iterationCount`,`converged`,`iterationLimitReached`,`activeCellCount`,`processedCellCount`,`wholeGridIterationCount`],N={iterationCount:0,activeCellCount:1,processedCellCount:2,wholeGridIterationCount:3,dispatchCount:4,wholeGrid:5},P=6,F=`
override ROW_COUNT: u32;
override DISPATCH_MODE: u32;`,I=`
  let frontierCount = currentCount[currentCountOffset];
  let hasWork = frontierCount != 0u;
  let denseEnough = frontierCount * 3u >= ROW_COUNT * 2u;
  let useWholeGrid = hasWork && (DISPATCH_MODE == 2u || (DISPATCH_MODE == 1u && denseEnough));
  let dispatchCount = select(frontierCount, ROW_COUNT, useWholeGrid);
  let iteration = control[controlOffset + ${N.iterationCount}u];
  nextCount[nextCountOffset] = 0u;
  control[controlOffset + ${N.iterationCount}u] = iteration + select(0u, 1u, hasWork);
  control[controlOffset + ${N.activeCellCount}u] += frontierCount;
  control[controlOffset + ${N.processedCellCount}u] += dispatchCount;
  control[controlOffset + ${N.wholeGridIterationCount}u] += select(0u, 1u, useWholeGrid);
  control[controlOffset + ${N.dispatchCount}u] = dispatchCount;
  control[controlOffset + ${N.wholeGrid}u] = select(0u, 1u, useWholeGrid);`,L=`
fn appendActiveSetRow(row: u32) {
  let destination = atomicAdd(&nextCount[nextCountOffset], 1u);
  nextRows[nextRowsOffset + destination] = row;
}`;function R(e){return 13+3*e}function z(a,s){let{id:c,seedMask:l,maximumIterations:p,dispatchMode:_=`active-set`,output:b,expansion:T}=s,E={id:c,contributor:A};h(l,[`uint32`],E,`seedMask`);let D=l.length,{activeCounts:O,status:k}=b;m(c,`seedMask.length`,D,1,x),m(c,`maximumIterations`,p,0,C),g(c,R(p)),i(c,Object.hasOwn(j,_),`dispatchMode must be active-set, adaptive, or whole-grid`),i(c,_===`active-set`||!!T.wholeGridPredicate?.trim(),`expansion.wholeGridPredicate must identify current rows in a dense dispatch mode`);let z={};for(let e of M){let t=k[e],n=`output.status.${e}`;h(t,[`uint32`],E,n),f(E,n,t,1),z[n]=t}O!==void 0&&(h(O,[`uint32`],E,`output.activeCounts`),f(E,`output.activeCounts`,O,p),d(c,a,[O])),y(c,z,{strictAlignedBindings:!0}),y(c,{...z,"output.activeCounts":O},{separateDispatches:!0}),v(a,c,{seedMask:l,...z,"output.activeCounts":p>0?O:void 0}),p>0&&S(a.device,c,`seedMask.length`,D,64),u(a.device,c,`frontier scratch`,4*D,`reduce seedMask.length`);let B=o(a,`${c}-control`,`uint32`,P),V=a.createDataView(B.buffer,{format:`uint32`,byteOffset:Uint32Array.BYTES_PER_ELEMENT*N.dispatchCount,length:1}),H=o(a,`${c}-frontier-first`,`uint32`,D),U=o(a,`${c}-frontier-second`,`uint32`,D),W=o(a,`${c}-count-first`,`uint32`,1),G=o(a,`${c}-count-second`,`uint32`,1),K=o(a,`${c}-seed-overflow`,`uint32`,1),q=[r(a,{id:`${c}-reset-control`,operation:A,view:B,type:`u32`,value:`0u`}),...new w({id:`${c}-seeds`,mask:l,output:{ids:H,status:{count:W,overflow:K}}}).getCommandNodes(a)];O&&p>0&&q.push(r(a,{id:`${c}-reset-active-counts`,operation:A,view:O,type:`u32`,value:`0u`}));for(let r=0;r<p;r++){let i=`${c}-iteration-${r}`;q.push(n(a,{id:`${i}-prepare`,operation:A,variant:`prepare-frontier`,invocationCount:1,bindings:[t(`currentCount`,W),t(`nextCount`,G,`read_write`),t(`control`,B,`read_write`),...O?[t(`activeCounts`,O,`read_write`)]:[]],declarations:F,constants:{ROW_COUNT:D,DISPATCH_MODE:j[_]},body:I+(O?`
  if (hasWork) { activeCounts[activeCountsOffset + iteration] = frontierCount; }`:``)}));let o=e(a,{id:`${i}-dispatch`,operation:A,count:V,maximumItemCount:D,workgroupSize:64});q.push(o.updateNode,n(a,{id:`${i}-expand`,operation:A,variant:`expand-frontier`,invocationCount:D,workgroupSize:64,condition:o.condition,extraResources:[{buffer:o.condition.buffer,usage:`indirect`}],bindings:[t(`control`,B),t(`currentRows`,H),t(`nextRows`,U,`read_write`),t(`nextCount`,G,`atomic`),...T.bindings??[]],declarations:`${L}\n${T.declarations??``}`,constants:T.constants,body:`
  if (index >= control[controlOffset + ${N.dispatchCount}u]) { return; }
  let nextIteration = control[controlOffset + ${N.iterationCount}u];
  var activeRow = index;
  if (control[controlOffset + ${N.wholeGrid}u] != 0u) {
    if (!(${T.wholeGridPredicate??`true`})) { return; }
  } else {
    activeRow = currentRows[currentRowsOffset + index];
  }
  ${T.body}`})),[H,U]=[U,H],[W,G]=[G,W]}return q.push(n(a,{id:`${c}-publish-status`,operation:A,variant:`publish-frontier-status`,invocationCount:1,bindings:[t(`control`,B),t(`frontierCount`,W),...M.map(e=>t(e,k[e],`read_write`))],body:`
  let finished = frontierCount[frontierCountOffset] == 0u;
  iterationCount[iterationCountOffset] = control[controlOffset + ${N.iterationCount}u];
  converged[convergedOffset] = select(0u, 1u, finished);
  iterationLimitReached[iterationLimitReachedOffset] = select(1u, 0u, finished);
  activeCellCount[activeCellCountOffset] = control[controlOffset + ${N.activeCellCount}u];
  processedCellCount[processedCellCountOffset] = control[controlOffset + ${N.processedCellCount}u];
  wholeGridIterationCount[wholeGridIterationCountOffset] = control[controlOffset + ${N.wholeGridIterationCount}u];`})),q}var B=`
  let seeded = mask[maskOffset + index] != 0u && seedMask[seedMaskOffset + index] != 0u;
  seedFlags[seedFlagsOffset + index] = select(0u, 1u, seeded);
  arrivalIterations[arrivalIterationsOffset + index] = select(${b}u, 0u, seeded);
  neighborCounts[neighborCountsOffset + index] = 0u;`,V=`
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
const UNREACHED: u32 = ${b}u;

fn addNeighborContribution(neighbor: u32, nextIteration: u32) {
  if (mask[maskOffset + neighbor] == 0u) { return; }
  // Each source reaches this function at most once per neighbor over the entire execution.
  // Exactly one contribution crosses the threshold of two; atomicMin preserves initial seeds.
  let previousCount = atomicAdd(&neighborCounts[neighborCountsOffset + neighbor], 1u);
  if (previousCount == 1u) {
    let previousArrival = atomicMin(&arrivalIterations[arrivalIterationsOffset + neighbor], nextIteration);
    if (previousArrival == UNREACHED) {
      appendActiveSetRow(neighbor);
    }
  }
}
`,H=`
  let column = activeRow % GRID_WIDTH;
  let row = activeRow / GRID_WIDTH;
  if (column > 0u) { addNeighborContribution(activeRow - 1u, nextIteration); }
  if (column + 1u < GRID_WIDTH) { addNeighborContribution(activeRow + 1u, nextIteration); }
  if (row > 0u) { addNeighborContribution(activeRow - GRID_WIDTH, nextIteration); }
  if (row + 1u < GRID_HEIGHT) { addNeighborContribution(activeRow + GRID_WIDTH, nextIteration); }`,U=`active-set-propagation`,W=class{id;props;cellCount;estimatedCommandNodeCount;boundViews;constructor(e){let t=s(e,[`id`,`grid`,`mask`,`seedMask`,`maximumIterations`,`dispatchMode`,`output`]),n=t.id??U,r={id:n,contributor:U},{mask:o,seedMask:u,maximumIterations:d,dispatchMode:v=`active-set`}=t;i(n,t.grid&&typeof t.grid==`object`,`grid must provide width and height`);let b=s(t.grid,[`width`,`height`]);m(n,`grid.width`,b.width,1,x),m(n,`grid.height`,b.height,1,x);let S=b.width*b.height;p(n,`grid cellCount`,S,x),m(n,`maximumIterations`,d,0,C),i(n,v===`active-set`||v===`adaptive`||v===`whole-grid`,`dispatchMode must be active-set, adaptive, or whole-grid`),i(n,t.output&&typeof t.output==`object`,`output must provide arrivalIterations and status`);let w=s(t.output,[`arrivalIterations`,`activeCounts`,`status`]);i(n,w.status&&typeof w.status==`object`,`output.status must provide iteration and work counts`);let T=Object.freeze({...w,status:c(r,w.status,M)}),{arrivalIterations:E,activeCounts:D,status:O}=T,k={mask:o,seedMask:u};for(let[e,t]of Object.entries({...k,"output.arrivalIterations":E}))h(t,[`uint32`],r,e),f(r,e,t,S);D!==void 0&&(h(D,[`uint32`],r,`output.activeCounts`),f(r,`output.activeCounts`,D,d));let A={};for(let e of M){let t=`output.status.${e}`,n=O[e];h(n,[`uint32`],r,t),f(r,t,n,1),A[t]=n}let j={"output.arrivalIterations":E,"output.activeCounts":D,...A};_(n,j,k),l(n,j,k),y(n,j,{separateDispatches:!0}),y(n,A,{strictAlignedBindings:!0});let N={...k,...j,"output.activeCounts":d>0?D:void 0};for(let[e,t]of Object.entries(N))t&&i(n,(t.buffer.usage&a.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`);let P=1+R(d);g(n,P),this.id=n,this.props=Object.freeze({...t,grid:b,dispatchMode:v,output:T}),this.cellCount=S,this.estimatedCommandNodeCount=P,this.boundViews=Object.freeze(N)}getCommandNodes(e){let{id:r,cellCount:i,props:a}=this,{grid:s,mask:c,seedMask:l,output:f,maximumIterations:p,dispatchMode:m}=a;d(r,e,[f.activeCounts]),v(e,r,this.boundViews),u(e.device,r,`frontier scratch`,4*i,`reduce grid cellCount`);let h=o(e,`${r}-seed-flags`,`uint32`,i),g=o(e,`${r}-neighbor-counts`,`uint32`,i);return[n(e,{id:`${r}-initialize`,operation:U,variant:`initialize-front`,invocationCount:i,bindings:[t(`mask`,c),t(`seedMask`,l),t(`seedFlags`,h,`read_write`),t(`arrivalIterations`,f.arrivalIterations,`read_write`),t(`neighborCounts`,g,`read_write`)],body:B}),...z(e,{id:r,seedMask:h,maximumIterations:p,dispatchMode:m,output:f,expansion:{bindings:[t(`mask`,c),t(`neighborCounts`,g,`atomic`),t(`arrivalIterations`,f.arrivalIterations,`atomic`)],declarations:V,constants:{GRID_WIDTH:s.width,GRID_HEIGHT:s.height},wholeGridPredicate:`atomicLoad(&arrivalIterations[arrivalIterationsOffset + activeRow]) == nextIteration - 1u`,body:H}})]}},G={width:39,height:25},K=G.width*G.height,q=[`active-set`,`adaptive`,`whole-grid`],J=[.74,.43,.94,.91],Y=T({parameters:k,rebuildOn:[`maximumIterations`,`dispatchMode`],caption:`Move the seed edges. The bar shows logical cell visits as a share of whole-grid visits.`,createInputs({world:e}){let t=[0,0,e.width,e.height],n=Array.from({length:K},(e,n)=>O(G.width,G.height,t,n%G.width,Math.floor(n/G.width))),r=Uint32Array.from({length:K},(e,t)=>{let n=t%G.width,r=Math.floor(t/G.width);return Number(!(n>=25&&n<=29&&r>=15&&r<=18))});return{centers:n,cellIndex:D(n.flat()),mask:r,seeds:new Uint32Array(K),selectedCell:14*G.width+12}},build(e,r,i){let a=e.upload(`mask`,`uint32`,r.mask),o=e.allocate(`seed-mask`,`uint32`,K),s=e.allocate(`arrivals`,`uint32`,K),c=e.allocate(`iteration-count`,`uint32`,1),l=e.allocate(`processed-cell-count`,`uint32`,1),u=e.allocate(`work-share`,`float32`,1);return e.graph.add(new W({grid:G,mask:a.view,seedMask:o.view,maximumIterations:i.maximumIterations,dispatchMode:q[i.dispatchMode],output:{arrivalIterations:s.view,status:{iterationCount:c.view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,activeCellCount:e.allocate(`active-cell-count`,`uint32`,1).view,processedCellCount:l.view,wholeGridIterationCount:e.allocate(`whole-grid-iteration-count`,`uint32`,1).view}}})),e.graph.add(n(e.graph,{id:`normalize-work-share`,operation:`active-set-propagation-display`,invocationCount:1,bindings:[t(`processed`,l.view),t(`rounds`,c.view),t(`share`,u.view,`read_write`)],body:`
let denseVisitCount = f32(rounds[roundsOffset]) * ${K}.0;
share[shareOffset] = f32(processed[processedOffset]) / max(1.0, denseVisitCount);`})),{outputs:{mask:a,arrivals:s,workShare:u},update(){let e=r.selectedCell%G.width,t=Math.floor(r.selectedCell/G.width);for(let n=0;n<K;n++){let i=n%G.width,a=Math.floor(n/G.width);r.seeds[n]=Number(i<=e||a<=t)}o.write(r.seeds)}}},interaction:{kind:`place`,hint:`move seed edges`,rest:[12.5/G.width,14.5/G.height],resolve(e,{inputs:t,outputs:n,peek:r}){let i=E(t.cellIndex,e.x,e.y,t.selectedCell),a=i!==t.selectedCell;t.selectedCell=i;let o=i%G.width,s=Math.floor(i/G.width),c=r(n.workShare)?.[0];return{rerun:a,glyphs:[{shape:`crosshair`,at:t.centers[i]}],readout:c===void 0?`Seed edges ${o}, ${s}`:`${Math.round(c*100)}% of whole-grid visits`}}},draw:({outputs:e,values:t})=>[{layer:`raster`,values:e.mask,columns:G.width,rows:G.height,ramp:`grey`,range:[0,1],context:!0},{layer:`raster`,values:e.arrivals,columns:G.width,rows:G.height,ramp:`sequential`,range:[0,Math.max(1,t.maximumIterations)]},{layer:`chart`,kind:`bars`,values:e.workShare,rectangle:J,range:[0,1]}]});export{Y as default};