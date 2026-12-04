import{r as e}from"./raster-storage-preflight-7PdhsIKy.js";import{b as t,r as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,j as a,l as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as s}from"./raster-grid-metadata-DO6MhI3g.js";import{t as c}from"./raster-view-validation-CV1Y_wvR.js";import{a as l,i as u,n as d,t as f}from"./cost-vdi6i8Jw.js";import{n as p}from"./construction-snapshot-DoJVhTks.js";import{n as m}from"./define-run-CmSjKmXo.js";import{ln as h}from"./entry-preview-BpX85BBF.js";import{o as g}from"./pointer-overlay-BrluZLp7.js";var _=`GPUCostDistancePath`,v=class{id;props;constructor(e){let t=p(e,[`id`,`grid`,`backLinks`,`target`,`output`]),n=p(t.output,[`path`,`status`]),r=p(n.path,[`ids`,`status`]),i=p(r.status,[`count`,`overflow`,`requiredCount`,`candidateOverflow`]),o=p(t.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);this.props=Object.freeze({...t,grid:Object.freeze({...o,affine:Object.freeze([...o.affine])}),output:Object.freeze({...n,path:Object.freeze({...r,status:i}),...n.status?{status:p(n.status,[`iterationLimitReached`])}:{}})});let l=this.props,{path:u}=l.output;this.id=l.id??`cost-distance-path`;let{id:d}=this,f=s(d,l.grid),m=l.output.status?.iterationLimitReached;for(let[e,t]of[[`backLinks`,l.backLinks],[`target`,l.target],[`output.path.ids`,u.ids],[`output.path.count`,u.status.count],[`output.path.overflow`,u.status.overflow],[`output.path.requiredCount`,u.status.requiredCount],[`output.path.status.candidateOverflow`,u.status.candidateOverflow],[`output.status.iterationLimitReached`,m]])t&&a(t,[`uint32`],`${d} ${e}`);if(l.backLinks.length!==f)throw Error(`${d} backLinks must contain one value per cell`);for(let[e,t]of[[`target`,l.target],[`output.path.count`,u.status.count],[`output.path.overflow`,u.status.overflow],[`output.path.requiredCount`,u.status.requiredCount],[`output.path.status.candidateOverflow`,u.status.candidateOverflow],[`output.status.iterationLimitReached`,m]])if(t&&t.length!==1)throw Error(`${d} ${e} must contain exactly one row`);if(u.ids.length<1)throw Error(`${d} output.path.ids must have a capacity of at least one`);let h=[u.status.count,u.status.overflow,u.status.requiredCount,u.status.candidateOverflow].filter(e=>e!==void 0),g=[u.ids,m].filter(e=>e!==void 0);c(d,[l.backLinks,l.target],[u.ids,...h,...m?[m]:[]],[{inputs:[l.backLinks,l.target],outputs:g},{inputs:[],outputs:h}])}getCommandNodes(a){let s=this.props;e(a,this.id,[s.backLinks,s.target,...o(s.output.path),...Object.values(s.output.status??{})],{"path total":4,"path jump planes":s.backLinks.length>256?s.backLinks.length*4:0});let{id:c,props:d}=this,{output:f}=d,{path:p}=f,{width:m,height:h}=d.grid,g=f.status?.iterationLimitReached;i(c,a,[d.backLinks,d.target,p.ids,p.status.count,p.status.overflow,p.status.requiredCount,p.status.candidateOverflow,g]);let v=m*h,y=t(a,`${c}-total`,`uint32`,1);return v>256?this.getParallelNodes(a,y):[r(a,{id:`${c}-walk`,operation:_,variant:`walk`,bindings:[{name:`backLinks`,view:d.backLinks,type:`u32`,access:`read`},{name:`targetCells`,view:d.target,type:`u32`,access:`read`},{name:`ids`,view:p.ids,type:`u32`,access:`read_write`},{name:`total`,view:y,type:`u32`,access:`read_write`},...g?[{name:`iterationLimitReached`,view:g,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:`const GRID_WIDTH: u32 = ${m}u;
const GRID_HEIGHT: u32 = ${h}u;
const CELL_COUNT: u32 = ${v}u;
const CAPACITY: u32 = ${p.ids.length}u;
const NONE: u32 = ${u}u;
const UNRESOLVED: u32 = ${l}u;

fn getColumnOffset(direction: u32) -> i32 {
  var offsets = array<i32, 8>(1, 1, 0, -1, -1, -1, 0, 1);
  return offsets[direction];
}
fn getRowOffset(direction: u32) -> i32 {
  var offsets = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
  return offsets[direction];
}
fn getNeighbor(cell: u32, direction: u32) -> u32 {
  let column = i32(cell % GRID_WIDTH) + getColumnOffset(direction);
  let row = i32(cell / GRID_WIDTH) + getRowOffset(direction);
  if (column < 0 || row < 0 || column >= i32(GRID_WIDTH) || row >= i32(GRID_HEIGHT)) { return NONE; }
  return u32(row) * GRID_WIDTH + u32(column);
}`,body:`let targetCell = targetCells[targetCellsOffset];
  var pathLength = 0u;
  var unresolved = false;
  if (targetCell < CELL_COUNT && backLinks[backLinksOffset + targetCell] != NONE) {
    var cell = targetCell;
    // Only a walk that ends at a source (code 0) is a path; every other exit reports none.
    var complete = false;
    for (var walkIndex = 0u; walkIndex < CELL_COUNT; walkIndex++) {
      let code = backLinks[backLinksOffset + cell];
      if (code == UNRESOLVED) { unresolved = true; break; }
      if (pathLength < CAPACITY) { ids[idsOffset + pathLength] = cell; }
      pathLength++;
      if (code == 0u) { complete = true; break; }
      if (code > 128u || countOneBits(code) != 1u) { break; }
      let next = getNeighbor(cell, firstTrailingBit(code));
      if (next == NONE || backLinks[backLinksOffset + next] == NONE) { break; }
      cell = next;
    }
    if (!complete) { pathLength = 0u; }
  }
  total[totalOffset] = pathLength;
  ${g?`iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, unresolved);`:``}`}),n(a,{id:`${c}-publish`,operation:_,requiredCount:y,output:p})]}getParallelNodes(e,i){let{id:a,props:o}=this,{path:s}=o.output,c=o.grid.width*o.grid.height,d=Math.ceil(Math.log2(c)),f=n=>t(e,`${a}-${n}`,`uint32`,c),p=f(`successors-first`),m=f(`lengths-first`),h=f(`states-first`),g=f(`successors-second`),v=f(`lengths-second`),y=f(`states-second`),b=[r(e,{id:`${a}-initialize`,operation:_,variant:`parallel-initialize`,invocationCount:c,bindings:[{name:`backLinks`,view:o.backLinks,type:`u32`,access:`read`},{name:`targetCells`,view:o.target,type:`u32`,access:`read`},{name:`successors`,view:p,type:`u32`,access:`read_write`},{name:`lengths`,view:m,type:`u32`,access:`read_write`},{name:`states`,view:h,type:`u32`,access:`read_write`},{name:`ids`,view:s.ids,type:`u32`,access:`read_write`}],declarations:`const WIDTH: u32 = ${o.grid.width}u;
const HEIGHT: u32 = ${o.grid.height}u;
const NONE: u32 = ${u}u;
const UNRESOLVED: u32 = ${l}u;`,body:`let code = backLinks[backLinksOffset + index];
  var successor = index;
  var length = 0u;
  var state = 2u;
  if (code == 0u) { length = 1u; state = 1u; }
  else if (code == UNRESOLVED) { state = 3u; }
  else if (code <= 128u && countOneBits(code) == 1u) {
    let direction = firstTrailingBit(code);
    var columns = array<i32, 8>(1, 1, 0, -1, -1, -1, 0, 1);
    var rows = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
    let column = i32(index % WIDTH) + columns[direction];
    let row = i32(index / WIDTH) + rows[direction];
    if (column >= 0 && row >= 0 && column < i32(WIDTH) && row < i32(HEIGHT)) {
      let neighbor = u32(row) * WIDTH + u32(column);
      if (backLinks[backLinksOffset + neighbor] != NONE) {
        successor = neighbor; length = 1u; state = 0u;
      }
    }
  }
  successors[successorsOffset + index] = successor;
  lengths[lengthsOffset + index] = length;
  states[statesOffset + index] = state;
  if (index == 0u) {
    let targetCell = targetCells[targetCellsOffset];
    ids[idsOffset] = select(0u, targetCell, targetCell < ${c}u);
  }`})];for(let t=0;t<d;t++){let n=2**t,i=Math.min(n,s.ids.length-n,c-n);i>0&&b.push(r(e,{id:`${a}-gather-${t}`,operation:_,variant:`parallel-gather`,invocationCount:i,bindings:[{name:`successors`,view:p,type:`u32`,access:`read`},{name:`ids`,view:s.ids,type:`u32`,access:`read_write`}],body:`let cell = ids[idsOffset + index];
  ids[idsOffset + ${n}u + index] = successors[successorsOffset + cell];`})),b.push(r(e,{id:`${a}-jump-${t}`,operation:_,variant:`parallel-jump`,invocationCount:c,bindings:[{name:`successors`,view:p,type:`u32`,access:`read`},{name:`lengths`,view:m,type:`u32`,access:`read`},{name:`states`,view:h,type:`u32`,access:`read`},{name:`nextSuccessors`,view:g,type:`u32`,access:`read_write`},{name:`nextLengths`,view:v,type:`u32`,access:`read_write`},{name:`nextStates`,view:y,type:`u32`,access:`read_write`}],body:`var successor = successors[successorsOffset + index];
  var length = lengths[lengthsOffset + index];
  var state = states[statesOffset + index];
  if (state == 0u) {
    let next = successor;
    successor = successors[successorsOffset + next];
    length += lengths[lengthsOffset + next];
    state = states[statesOffset + next];
  }
  nextSuccessors[nextSuccessorsOffset + index] = successor;
  nextLengths[nextLengthsOffset + index] = length;
  nextStates[nextStatesOffset + index] = state;`})),[p,g]=[g,p],[m,v]=[v,m],[h,y]=[y,h]}let x=o.output.status?.iterationLimitReached;return b.push(r(e,{id:`${a}-certify`,operation:_,variant:`parallel-certify`,invocationCount:1,bindings:[{name:`lengths`,view:m,type:`u32`,access:`read`},{name:`states`,view:h,type:`u32`,access:`read`},{name:`targetCells`,view:o.target,type:`u32`,access:`read`},{name:`total`,view:i,type:`u32`,access:`read_write`},...x?[{name:`iterationLimitReached`,view:x,type:`u32`,access:`read_write`}]:[]],body:`let targetCell = targetCells[targetCellsOffset];
  var length = 0u;
  var state = 2u;
  if (targetCell < ${c}u) {
    state = states[statesOffset + targetCell];
    if (state == 1u) { length = lengths[lengthsOffset + targetCell]; }
  }
  total[totalOffset] = length;
  ${x?`iterationLimitReached[iterationLimitReachedOffset] = u32(state == 3u);`:``}`}),n(e,{id:`${a}-publish`,operation:_,requiredCount:i,output:s})),b}};function y(e,t,n){let r=Math.min(e.columns-1,Math.floor(e.columns*t/100)),i=Math.min(e.rows-1,Math.floor(e.rows*n/100));return{column:r,row:i,index:i*e.columns+r}}var b=m({parameters:h,caption:`The route follows the cheapest valley and detours through a gap in the wall.`,createInputs:async e=>({...await d(e),lastTarget:[h[0].default,h[1].default]}),build(e,t){let n=f(e,t),r=e.allocate(`target`,`uint32`,1),i=e.allocate(`path-ids`,`uint32`,t.cellCount),a=e.allocate(`path-count`,`uint32`,1);e.graph.add(new v({grid:t.grid,backLinks:n.backLinks.view,target:r.view,output:{path:{ids:i.view,status:{count:a.view,overflow:e.allocate(`overflow`,`uint32`,1).view}}}}));let o=e.upload(`cell-centers`,`float32x2`,t.cellCenters);return{outputs:{terrainContext:n.context,costs:n.costs,sources:n.sources,cellCenters:o,pathIds:i,pathCount:a},update:e=>{n.writeSettings({...e,sourceCount:1}),r.write(Uint32Array.of(y(t,e.targetColumn,e.targetRow).index))}}},interaction:{kind:`place`,hint:`move the target`,rest:[h[0].default/100,h[1].default/100],resolve(e,{inputs:t,outputs:n,peek:r}){let i=g(Math.round(e.unitX*100),0,99),a=g(Math.round(e.unitY*100),0,99);t.isWallCell[y(t,i,a).index]?[i,a]=t.lastTarget:t.lastTarget=[i,a];let o=y(t,i,a),s=r(n.costs),c=s?s[o.index]:NaN;return{values:{targetColumn:i,targetRow:a},glyphs:[{shape:`ring`,at:[t.cellCenters[o.index*2],t.cellCenters[o.index*2+1]],radius:t.cellSize*2.5}],readout:`target [${o.column}, ${o.row}]${Number.isFinite(c)?` · cost ${c.toFixed(1)}`:``}`}}},draw:({inputs:e,outputs:t})=>[t.terrainContext,{layer:`raster`,context:!0,values:t.costs,columns:e.columns,rows:e.rows,ramp:`sequential`,bands:14,smoothing:!0,alpha:.6},{layer:`dots`,context:!0,positions:t.sources,count:1,radius:5,color:[1,1,1,1]},{layer:`paths`,nodes:t.cellCenters,ids:t.pathIds,count:t.pathCount,radius:5,color:[1,.95,.45,1]}]});export{b as default};