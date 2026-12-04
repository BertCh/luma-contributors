import{c as e}from"./hydrography-N8loF-Ds.js";import{t}from"./s2-covering-option-validation-Bi1dSWQ9.js";import{t as n}from"./assert-unit-vector-CYkih_L1.js";import{a as r,c as i,n as a,r as o,s}from"./spherical-limits-D3n_fm7G.js";import{b as c}from"./spatial-context-DmS4L1rK.js";import{D as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as m}from"./gpu-scan-DYqXBYCv.js";import{c as h,d as ee,n as g}from"./construction-snapshot-DoJVhTks.js";import{s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as v}from"./analysis-validation-error-CvcPbFHS.js";import{i as y,r as te}from"./cell-dispatch-validation--MeYF3T2.js";import{i as b,n as x}from"./s2-covering-support-Dggs18Wm.js";import{t as S}from"./dggs-DHUGOOTR.js";import{n as C}from"./define-run-CmSjKmXo.js";import{t as w}from"./cells-CRsd45TB.js";import{d as T}from"./kernels-dkC2Ti97.js";import{n as E}from"./polygons--0zAAHu9.js";import{Tg as D}from"./entry-preview-BpX85BBF.js";var O=4096;function ne(e,t=!0){let n=`${S.source}\n${b}
const COVER_TOLERANCE:f32=${e};
const COVER_INPUT_TILE:u32=${O}u;
fn coverPosition(row:u32)->vec3f {let offset=positionsOffset+row*3u;return vec3f(positions[offset],positions[offset+1u],positions[offset+2u]);}
fn coverEdgeCross(first:vec3f,second:vec3f)->vec3f {
  let difference=second-select(-first,first,dot(first,second)>=0.0);
  return cross(first,difference);
}
fn coverOnArc(first:vec3f,second:vec3f,point:vec3f)->bool {
  let firstDirection=normalize(first);
  let secondDirection=normalize(second);
  let pointDirection=normalize(point);
  if(min(distance(firstDirection,pointDirection),distance(secondDirection,pointDirection))<=2.0*sin(COVER_TOLERANCE*0.5)){return true;}
  let normal=normalize(coverEdgeCross(first,second));
  let firstSide=dot(coverEdgeCross(firstDirection,pointDirection),normal);
  let secondSide=dot(coverEdgeCross(pointDirection,secondDirection),normal);
  return dot(firstDirection+secondDirection,pointDirection)>0.0&&firstSide>=0.0&&secondSide>=0.0&&abs(dot(normal,pointDirection))<=sin(COVER_TOLERANCE);
}
fn coverArcsIntersect(first:vec3f,second:vec3f,third:vec3f,fourth:vec3f)->bool {
  let crossing=cross(coverEdgeCross(first,second),coverEdgeCross(third,fourth));
  if(length(crossing)>COVER_TOLERANCE*COVER_TOLERANCE) {
    let point=normalize(crossing);
    return (coverOnArc(first,second,point)&&coverOnArc(third,fourth,point))||(coverOnArc(first,second,-point)&&coverOnArc(third,fourth,-point));
  }
  return coverOnArc(first,second,third)||coverOnArc(first,second,fourth);
}
struct CoverContribution { winding:vec4i, boundary:u32, touched:u32 }
// Signed ray crossings compute the same integer winding degree as the angle sum. Integer
// partials combine exactly across tiles; no floating atomic sum or polygon-sized reduction.
fn coverRingContribution(cell:vec2u,ringBegin:u32,ringEnd:u32,begin:u32,end:u32)->CoverContribution {
  var vertices:array<vec3f,4>;var normals:array<vec3f,4>;
  for(var corner=0u;corner<4u;corner++){vertices[corner]=s2AnalysisVertex(cell,corner);}
  for(var corner=0u;corner<4u;corner++){normals[corner]=normalize(coverEdgeCross(vertices[corner],vertices[(corner+1u)%4u]));}
  var winding=vec4i(0);var boundary=0u;var touched=0u;
  for(var vertex=begin;vertex<end&&vertex-begin<COVER_INPUT_TILE;vertex++) {
    let first=coverPosition(vertex);let second=coverPosition(select(vertex+1u,ringBegin,vertex+1u==ringEnd));
    var vertexInside=true;
    for(var corner=0u;corner<4u;corner++){vertexInside=vertexInside&&dot(normals[corner],first)>=-COVER_TOLERANCE;}
    if(vertexInside){touched=1u;}
    for(var corner=0u;corner<4u;corner++) {
      let query=vertices[corner];let direction=normalize(query);
      if(coverOnArc(first,second,query)){boundary|=1u<<corner;}
      let firstDifference=first-select(-direction,direction,dot(direction,first)>=0.0);
      let secondDifference=second-select(-direction,direction,dot(direction,second)>=0.0);
      let firstTangent=cross(direction,firstDifference);let secondTangent=cross(direction,secondDifference);
      let magnitude=abs(direction);var axis=vec3f(0.0,0.0,1.0);
      if(magnitude.x<=magnitude.y&&magnitude.x<=magnitude.z){axis=vec3f(1.0,0.0,0.0);}
      else if(magnitude.y<=magnitude.z){axis=vec3f(0.0,1.0,0.0);}
      let firstHeight=dot(firstTangent,axis);let secondHeight=dot(secondTangent,axis);
      let side=dot(direction,cross(firstTangent,secondTangent));
      if(firstHeight<=0.0&&secondHeight>0.0&&side>0.0){winding[corner]+=1;}
      if(firstHeight>0.0&&secondHeight<=0.0&&side<0.0){winding[corner]-=1;}
      if(coverArcsIntersect(query,vertices[(corner+1u)%4u],first,second)){touched=1u;}
    }
  }
  return CoverContribution(winding,boundary,touched);
}
fn coverPositiveWindingMask(cell:vec2u,pole:vec3f,winding:vec4i)->u32 {
  var mask=0u;
  for(var corner=0u;corner<4u;corner++) {
    // A valid ring and its interior lie in its validated hemisphere. This also excludes
    // the antipodal image, including the undefined tangent at an antipodal ring vertex.
    if(winding[corner]>0&&dot(pole,s2AnalysisVertex(cell,corner))>0.0){mask|=1u<<corner;}
  }
  return mask;
}`;if(!t){let e=n.indexOf(`fn coverPosition(`),t=n.indexOf(`fn coverEdgeCross(`,e);n=n.slice(0,e)+n.slice(t);let r=n.indexOf(`fn coverRingContribution(`),i=n.indexOf(`fn coverPositiveWindingMask(`,r);n=n.slice(0,r)+n.slice(i)}return n}var k=134217728,A=4294967295,j=6,M=8,N=64;function P(e){let t=e.positions.length,n=e.ringOffsets.length-1,r=e.maximumVisitedCells??65536,i=e.maximumLevel+1,a=O,o=Math.max(0,Math.min(n,Math.floor((t-3*n)/(a-2)))),s=Math.max(1,o),c=Math.max(1,o+Math.ceil(t/a)),l=Math.min(r,Math.max(1,Math.floor(k/(16*s)))),u=Math.max(1,Math.floor(A/Math.max(1,Math.ceil(t/a))));return{positionCount:t,ringCount:n,budget:r,rounds:i,tile:a,longRingCapacity:s,tileCapacity:c,batchCapacity:l,rowChunks:u,pairChunks:Math.ceil(Math.max(t,1)/u),reductionStages:Math.ceil(Math.log2(Math.max(t,1)))}}function F(e,t){return Math.ceil(e/Math.max(1,Math.floor(A/t)))}function I(e){if(e.positions.length<3*(e.ringOffsets.length-1))return 2;let t=P(e),{budget:n,batchCapacity:r,ringCount:i,tileCapacity:a,longRingCapacity:o,rounds:s}=t,c=Math.floor(n/r),l=n%r,u=e=>2+Math.ceil(e/Math.max(1,Math.floor(A/i)))+F(e,a)+F(e,o),d=c*u(r)+(l?u(l):0);return 10+2*t.reductionStages+2*x(i)+t.pairChunks+s*(d+x(n)+3+ +(e.refinement===`level-synchronous`))+1}function L(e,t,n){if(t.positions.length<3*(t.ringOffsets.length-1))return te(e,n,{positions:t.positions,ringOffsets:t.ringOffsets,...t.output},[]),[_(e,{id:`${n}-invalid-cells`,operation:`GPUS2PolygonCovering`,variant:`invalid-shape`,invocationCount:t.capacity,bindings:[{name:`cells`,view:t.output.cells,type:`u32`,access:`read_write`}],body:`cells[cellsOffset+index*2u]=0u;cells[cellsOffset+index*2u+1u]=0u;`}),_(e,{id:`${n}-invalid-status`,operation:`GPUS2PolygonCovering`,variant:`invalid-shape`,invocationCount:1,bindings:[{name:`counts`,view:t.output.counts,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`},...t.output.visitedCount?[{name:`visited`,view:t.output.visitedCount,type:`u32`,access:`read_write`}]:[]],body:`counts[countsOffset]=0u;counts[countsOffset+1u]=0u;status[statusOffset]=1u;${t.output.visitedCount?`visited[visitedOffset]=0u;`:``}`})];let r=P(t),{positionCount:i,ringCount:a,budget:o,rounds:s,tile:c,longRingCapacity:l,tileCapacity:u,batchCapacity:d}=r;te(e,n,{positions:t.positions,ringOffsets:t.ringOffsets,...t.output},[[`vertex reduction scratch`,Math.max(i,1)*12],[`ring center scratch`,a*12],[`tile metadata scratch`,u*16],[`winding scratch`,d*l*16],[`tree cells and counts scratch`,o*8],[`cell predicate scratch`,d*16]]);let f=[],p=(t,r,i)=>ee(e,`${n}-${t}`,r,i),h=p(`control`,`uint32`,M),g=p(`level-counts`,`uint32`,s+1),y=p(`vertex-rings`,`uint32`,Math.max(i,1)),b=[p(`vertex-sums-a`,`float32x3`,Math.max(i,1)),p(`vertex-sums-b`,`float32x3`,Math.max(i,1))],x=[p(`vertex-areas-a`,`float32`,Math.max(i,1)),p(`vertex-areas-b`,`float32`,Math.max(i,1))],S=p(`ring-centers`,`float32x3`,a),C=p(`ring-orientation`,`uint32`,a),w=p(`long-ring-counts`,`uint32`,a),T=p(`long-ring-offsets`,`uint32`,a),E=p(`tile-counts`,`uint32`,a),D=p(`tile-offsets`,`uint32`,a),O=p(`long-rings`,`uint32`,l),k=p(`tiles`,`uint32x4`,u),F=p(`oriented-positions`,`float32x3`,Math.max(i,1)),L=p(`cell-state`,`uint32x4`,d),R=p(`cell-ring-winding`,`uint32x4`,d*l),z=Array.from({length:s},(e,t)=>({cells:p(`tree-cells-${t}`,`uint32x2`,o),parents:p(`tree-parents-${t}`,`uint32`,o),codes:p(`tree-codes-${t}`,`uint32`,o),counts:p(`tree-counts-${t}`,`uint32`,o),offsets:p(`tree-offsets-${t}`,`uint32`,o),subtree:p(`tree-subtree-${t}`,`uint32x2`,o),ranks:p(`tree-ranks-${t}`,`uint32x2`,o)})),B=p(`round-parameters`,`uint32`,s*N),V=z.map((t,n)=>e.createDataView(B.buffer,{format:`uint32`,length:2,byteOffset:n*N*Uint32Array.BYTES_PER_ELEMENT})),H=(e,t,n=`u32`,r=`read`)=>({name:e,view:t,type:n,access:r}),U=()=>H(`control`,h,`atomic<u32>`,`read_write`),W=()=>H(`control`,h),G=()=>H(`positions`,t.positions,`f32`),K=()=>H(`positions`,F,`f32`),q=()=>H(`ranges`,t.ringOffsets),J=ne(t.tolerance??1e-6),Y=ne(t.tolerance??1e-6,!1),X=(r,i,a,o,s=``)=>{f.push(_(e,{id:`${n}-${r}`,operation:`GPUS2PolygonCovering`,variant:t.refinement??`serial`,invocationCount:i,bindings:a,body:o,declarations:s}))},re=(e,t,n,r,i,a=``)=>{let o=Math.max(1,Math.floor(A/n));for(let s=0;s<t;s+=o)X(`${e}-${s}`,Math.min(o,t-s)*n,r,i(s),a)};X(`initialize`,Math.max(t.capacity,j,M,s+1),[H(`cells`,t.output.cells,`u32`,`read_write`),H(`control`,h,`u32`,`read_write`),H(`totals`,g,`u32`,`read_write`),H(`roots`,z[0].cells,`u32`,`read_write`),H(`roundParameters`,B,`u32`,`read_write`)],`if(index<${t.capacity}u){cells[cellsOffset+index*2u]=0u;cells[cellsOffset+index*2u+1u]=0u;}
if(index<${M}u){control[controlOffset+index]=0u;}
if(index<${s}u){let offset=roundParametersOffset+index*${N}u;roundParameters[offset]=index;roundParameters[offset+1u]=${t.maximumLevel}u;}
if(index<${s+1}u){totals[totalsOffset+index]=0u;}
if(index==0u){totals[totalsOffset]=${j}u;}
if(index<${j}u){roots[rootsOffset+index*2u]=0u;roots[rootsOffset+index*2u+1u]=(2u*index+1u)<<28u;}`),X(`validate-ranges`,a,[q(),U()],`let begin=ranges[rangesOffset+index];let end=ranges[rangesOffset+index+1u];
if(begin>end||end>${i}u||end-begin<3u){atomicOr(&control[controlOffset],1u);}`),X(`prepare-vertices`,Math.max(i,1),[G(),q(),H(`owners`,y,`u32`,`read_write`),H(`sums`,b[0],`f32`,`read_write`),U()],`
if(index>=${i}u){return;}
var owner=0u;var point=vec3f(0.0);
if(atomicLoad(&control[controlOffset])==0u){
  var lower=0u;var upper=${a}u;
  for(var step=0u;step<32u&&lower<upper;step++){
    let middle=lower+(upper-lower)/2u;
    if(ranges[rangesOffset+middle+1u]<=index){lower=middle+1u;}else{upper=middle;}
  }
  if(lower<${a}u&&index>=ranges[rangesOffset+lower]&&index<ranges[rangesOffset+lower+1u]){
    owner=lower+1u;point=coverPosition(index);let squared=dot(point,point);
    if((bitcast<u32>(squared)&0x7f800000u)==0x7f800000u||abs(squared-1.0)>1e-4){atomicOr(&control[controlOffset],1u);point=vec3f(0.0);}
  }
}
owners[ownersOffset+index]=owner;let offset=sumsOffset+index*3u;
sums[offset]=point.x;sums[offset+1u]=point.y;sums[offset+2u]=point.z;`,J);let Z=0;for(let e=1;e<i;e*=2){let t=b[Z];Z=1-Z,X(`reduce-center-${e}`,i,[H(`source`,t,`f32`),H(`destination`,b[Z],`f32`,`read_write`),H(`owners`,y)],`
let offset=sourceOffset+index*3u;var value=vec3f(source[offset],source[offset+1u],source[offset+2u]);
if(index>=${e}u&&owners[ownersOffset+index]==owners[ownersOffset+index-${e}u]){
  let previous=sourceOffset+(index-${e}u)*3u;value+=vec3f(source[previous],source[previous+1u],source[previous+2u]);}
let destinationIndex=destinationOffset+index*3u;destination[destinationIndex]=value.x;destination[destinationIndex+1u]=value.y;destination[destinationIndex+2u]=value.z;`)}X(`prepare-centers`,a,[q(),H(`sums`,b[Z],`f32`),H(`centers`,S,`f32`,`read_write`),U()],`
if(atomicLoad(&control[controlOffset])!=0u){return;}
let end=ranges[rangesOffset+index+1u];let offset=sumsOffset+(end-1u)*3u;
var pole=vec3f(sums[offset],sums[offset+1u],sums[offset+2u]);
${t.hemisphereCenter?`pole=vec3f(${t.hemisphereCenter.join(`,`)});`:``}
if(length(pole)<=${t.tolerance??1e-6}){atomicOr(&control[controlOffset],1u);return;}
pole=normalize(pole);let destinationIndex=centersOffset+index*3u;centers[destinationIndex]=pole.x;centers[destinationIndex+1u]=pole.y;centers[destinationIndex+2u]=pole.z;`),X(`prepare-area`,Math.max(i,1),[G(),q(),H(`owners`,y),H(`centers`,S,`f32`),H(`areas`,x[0],`f32`,`read_write`),W()],`
if(index>=${i}u){return;}var area=0.0;let owner=owners[ownersOffset+index];
if(control[controlOffset]==0u&&owner!=0u){
  let ring=owner-1u;let begin=ranges[rangesOffset+ring];let end=ranges[rangesOffset+ring+1u];
  if(index>begin&&index+1u<end){let offset=centersOffset+ring*3u;let pole=vec3f(centers[offset],centers[offset+1u],centers[offset+2u]);
    let anchor=coverPosition(begin);let first=coverPosition(index);let second=coverPosition(index+1u);
    let firstDifference=first-anchor;let secondDifference=second-anchor;
    let firstDelta=(firstDifference-anchor*(dot(pole,firstDifference)/dot(pole,anchor)))/dot(pole,first);
    let secondDelta=(secondDifference-anchor*(dot(pole,secondDifference)/dot(pole,anchor)))/dot(pole,second);
    area=dot(pole,cross(firstDelta,secondDelta));
  }
}areas[areasOffset+index]=area;`,J);let Q=0;for(let e=1;e<i;e*=2){let t=x[Q];Q=1-Q,X(`reduce-area-${e}`,i,[H(`source`,t,`f32`),H(`destination`,x[Q],`f32`,`read_write`),H(`owners`,y)],`
var value=source[sourceOffset+index];
if(index>=${e}u&&owners[ownersOffset+index]==owners[ownersOffset+index-${e}u]){value+=source[sourceOffset+index-${e}u];}
destination[destinationOffset+index]=value;`)}X(`orient-rings`,a,[q(),H(`areas`,x[Q],`f32`),H(`orientation`,C,`u32`,`read_write`),H(`longCounts`,w,`u32`,`read_write`),H(`tileCounts`,E,`u32`,`read_write`),U()],`
orientation[orientationOffset+index]=0u;longCounts[longCountsOffset+index]=0u;tileCounts[tileCountsOffset+index]=0u;
if(atomicLoad(&control[controlOffset])!=0u){return;}
let begin=ranges[rangesOffset+index];let end=ranges[rangesOffset+index+1u];let area=areas[areasOffset+end-1u];
if((bitcast<u32>(area)&0x7f800000u)==0x7f800000u||area==0.0){atomicOr(&control[controlOffset],1u);return;}
orientation[orientationOffset+index]=select(0u,1u,area<0.0);
if(end-begin>${c}u){longCounts[longCountsOffset+index]=1u;tileCounts[tileCountsOffset+index]=(end-begin+${c-1}u)/${c}u;}`),f.push(...new m({id:`${n}-scan-long-rings`,input:w,output:T,mode:`exclusive`}).getCommandNodes(e)),f.push(...new m({id:`${n}-scan-input-tiles`,input:E,output:D,mode:`exclusive`}).getCommandNodes(e)),X(`index-long-rings`,a,[H(`longCounts`,w),H(`longOffsets`,T),H(`tileCounts`,E),H(`tileOffsets`,D),H(`longRings`,O,`u32`,`read_write`),H(`control`,h,`u32`,`read_write`)],`
if(longCounts[longCountsOffset+index]!=0u){longRings[longRingsOffset+longOffsets[longOffsetsOffset+index]]=index;}
if(index==${a-1}u){control[controlOffset+5u]=longOffsets[longOffsetsOffset+index]+longCounts[longCountsOffset+index];control[controlOffset+6u]=tileOffsets[tileOffsetsOffset+index]+tileCounts[tileCountsOffset+index];}`),X(`describe-input-tiles`,u,[q(),H(`tileOffsets`,D),H(`longOffsets`,T),H(`tiles`,k,`u32`,`read_write`),W()],`
let destinationIndex=tilesOffset+index*4u;tiles[destinationIndex]=0xffffffffu;tiles[destinationIndex+1u]=0u;tiles[destinationIndex+2u]=0u;tiles[destinationIndex+3u]=0u;
if(control[controlOffset]!=0u||index>=control[controlOffset+6u]){return;}
var lower=0u;var upper=${a}u;
for(var step=0u;step<32u&&lower<upper;step++){
  let middle=lower+(upper-lower)/2u;
  if(tileOffsets[tileOffsetsOffset+middle]<=index){lower=middle+1u;}else{upper=middle;}
}
let ring=lower-1u;tiles[destinationIndex]=ring;tiles[destinationIndex+1u]=longOffsets[longOffsetsOffset+ring];
tiles[destinationIndex+2u]=ranges[rangesOffset+ring]+(index-tileOffsets[tileOffsetsOffset+ring])*${c}u;`),X(`copy-oriented`,Math.max(i,1),[G(),q(),H(`owners`,y),H(`orientation`,C),H(`oriented`,F,`f32`,`read_write`)],`
if(index>=${i}u){return;}var source=index;let owner=owners[ownersOffset+index];
if(owner!=0u){let ring=owner-1u;if(orientation[orientationOffset+ring]!=0u){let begin=ranges[rangesOffset+ring];let end=ranges[rangesOffset+ring+1u];source=end-1u-(index-begin);}}
let point=coverPosition(source);let offset=orientedOffset+index*3u;oriented[offset]=point.x;oriented[offset+1u]=point.y;oriented[offset+2u]=point.z;`,J),X(`validate-edges`,Math.max(i,1),[K(),q(),H(`owners`,y),H(`centers`,S,`f32`),U()],`
if(index>=${i}u||atomicLoad(&control[controlOffset])!=0u){return;}let owner=owners[ownersOffset+index];if(owner==0u){return;}
let ring=owner-1u;let begin=ranges[rangesOffset+ring];let end=ranges[rangesOffset+ring+1u];let offset=centersOffset+ring*3u;
let center=vec3f(centers[offset],centers[offset+1u],centers[offset+2u]);let first=coverPosition(index);let second=coverPosition(select(index+1u,begin,index+1u==end));
if(dot(center,first)<=COVER_TOLERANCE||length(coverEdgeCross(first,second))<=COVER_TOLERANCE){atomicOr(&control[controlOffset],1u);}`,J);let $=Math.max(1,Math.ceil(i/c));for(let e=0;e<Math.max(i,1);e+=r.rowChunks){let t=Math.min(r.rowChunks,Math.max(i,1)-e);X(`validate-pairs-${e}`,t*$,[K(),q(),H(`owners`,y),U()],`
let vertex=${e}u+index/${$}u;
if(vertex>=${i}u||atomicLoad(&control[controlOffset])!=0u){return;}
let owner=owners[ownersOffset+vertex];if(owner==0u){return;}let ring=owner-1u;
let begin=ranges[rangesOffset+ring];let end=ranges[rangesOffset+ring+1u];let next=select(vertex+1u,begin,vertex+1u==end);
let first=coverPosition(vertex);let second=coverPosition(next);let start=(index%${$}u)*${c}u;
for(var slot=0u;slot<${c}u;slot++){
  let other=start+slot;if(other>=end){break;}if(other<=vertex||other<begin){continue;}
  let otherNext=select(other+1u,begin,other+1u==end);if(other==next||otherNext==vertex){continue;}
  if(coverArcsIntersect(first,second,coverPosition(other),coverPosition(otherNext))){atomicOr(&control[controlOffset],1u);}
}`,J)}for(let r=0;r<s;r++){let i=z[r];t.refinement===`level-synchronous`&&X(`gate-round-${r}`,1,[H(`control`,h,`u32`,`read_write`),H(`totals`,g)],`
if(control[controlOffset]!=0u){return;}let count=totals[totalsOffset+${r}u];
if(count+control[controlOffset+2u]>${o}u){control[controlOffset]|=4u;return;}
if(count+control[controlOffset+1u]>${o}u){control[controlOffset]|=4u;control[controlOffset+1u]=${o}u;return;}
control[controlOffset+1u]+=count;`);for(let e=0;e<o;e+=d){let n=Math.min(d,o-e),s=`round-${r}-batch-${e}`,f=`control[controlOffset]==0u&&${e}u+row<min(totals[totalsOffset+${r}u],${o}u)`,p=`let cellOffset=cellsOffset+(${e}u+row)*2u;let cell=vec2u(cells[cellOffset+1u],cells[cellOffset]);`,m=`let centerOffset=centersOffset+ring*3u;let pole=vec3f(centers[centerOffset],centers[centerOffset+1u],centers[centerOffset+2u]);`;X(`${s}-clear`,Math.max(n,n*l),[H(`state`,L,`u32`,`read_write`),H(`winding`,R,`u32`,`read_write`)],`if(index<${n}u){let offset=stateOffset+index*4u;state[offset]=0u;state[offset+1u]=0u;state[offset+2u]=0u;state[offset+3u]=0u;}
let offset=windingOffset+index*4u;winding[offset]=0u;winding[offset+1u]=0u;winding[offset+2u]=0u;winding[offset+3u]=0u;`);let h=Math.max(1,Math.floor(A/a));for(let e=0;e<n;e+=h)X(`${s}-short-rings-${e}`,Math.min(h,n-e)*a,[K(),q(),H(`centers`,S,`f32`),H(`cells`,i.cells),H(`state`,L,`atomic<u32>`,`read_write`),W(),H(`totals`,g)],`
let row=${e}u+index/${a}u;let ring=index%${a}u;
if(!(${f})){return;}let begin=ranges[rangesOffset+ring];let end=ranges[rangesOffset+ring+1u];if(end-begin>${c}u){return;}
${p}${m}
let contribution=coverRingContribution(cell,begin,end,begin,end);let mask=coverPositiveWindingMask(cell,pole,contribution.winding);
let offset=stateOffset+row*4u;atomicOr(&state[offset+select(1u,0u,ring==0u)],mask);atomicOr(&state[offset+2u],contribution.boundary);atomicOr(&state[offset+3u],contribution.touched);`,J);re(`${s}-long-tiles`,n,u,[K(),q(),H(`tiles`,k),H(`cells`,i.cells),H(`state`,L,`atomic<u32>`,`read_write`),H(`winding`,R,`atomic<u32>`,`read_write`),W(),H(`totals`,g)],e=>`
let row=${e}u+index/${u}u;let descriptor=tilesOffset+(index%${u}u)*4u;
if(!(${f})){return;}let ring=tiles[descriptor];if(ring==0xffffffffu){return;}
let longIndex=tiles[descriptor+1u];let begin=ranges[rangesOffset+ring];let end=ranges[rangesOffset+ring+1u];let start=tiles[descriptor+2u];
${p}
let contribution=coverRingContribution(cell,begin,end,start,min(end,start+${c}u));let offset=stateOffset+row*4u;
atomicOr(&state[offset+2u],contribution.boundary);atomicOr(&state[offset+3u],contribution.touched);
let destinationIndex=windingOffset+(row*${l}u+longIndex)*4u;
for(var corner=0u;corner<4u;corner++){atomicAdd(&winding[destinationIndex+corner],bitcast<u32>(contribution.winding[corner]));}`,J),re(`${s}-finish-long-rings`,n,l,[H(`longRings`,O),H(`centers`,S,`f32`),H(`cells`,i.cells),H(`winding`,R),H(`state`,L,`atomic<u32>`,`read_write`),W(),H(`totals`,g)],e=>`
let row=${e}u+index/${l}u;let longIndex=index%${l}u;
if(!(${f})||longIndex>=control[controlOffset+5u]){return;}let ring=longRings[longRingsOffset+longIndex];
${p}${m}
let offset=windingOffset+(row*${l}u+longIndex)*4u;
let degree=vec4i(bitcast<i32>(winding[offset]),bitcast<i32>(winding[offset+1u]),bitcast<i32>(winding[offset+2u]),bitcast<i32>(winding[offset+3u]));
let mask=coverPositiveWindingMask(cell,pole,degree);atomicOr(&state[stateOffset+row*4u+select(1u,0u,ring==0u)],mask);`,Y),X(`${s}-classify`,n,[H(`state`,L),H(`codes`,i.codes,`u32`,`read_write`),H(`counts`,i.counts,`u32`,`read_write`),U(),H(`totals`,g),H(`roundParameters`,V[r])],`
let currentLevel=roundParameters[roundParametersOffset];let maximumLevel=roundParameters[roundParametersOffset+1u];
let row=index;let destinationIndex=${e}u+row;var code=0u;
if(atomicLoad(&control[controlOffset])==0u&&${e}u+row<min(totals[totalsOffset+currentLevel],${o}u)){
  let offset=stateOffset+row*4u;var inside=state[offset]&(~state[offset+1u])&15u;
  ${t.complement?`inside^=15u;`:``}
  let boundary=state[offset+2u];let touched=state[offset+3u]!=0u;
  let intersects=inside!=0u||boundary!=0u||touched;let contained=inside==15u&&boundary==0u&&!touched;
  if(intersects){
    if(currentLevel>=${t.minimumLevel??0}u&&(contained||(${t.mode!==`interior`}&&currentLevel==maximumLevel))){code=1u;${t.refinement===`level-synchronous`?`atomicAdd(&control[controlOffset+2u],1u);`:``}}
    else if(currentLevel<maximumLevel){code=4u;}
  }
}
codes[codesOffset+destinationIndex]=code;counts[countsOffset+destinationIndex]=select(0u,4u,code==4u);`)}f.push(...new m({id:`${n}-tree-scan-${r}`,input:i.counts,output:i.offsets,mode:`exclusive`}).getCommandNodes(e));let s=z[r+1];X(`expand-tree-${r}`,o,[H(`cells`,i.cells),H(`counts`,i.counts),H(`offsets`,i.offsets),H(`totals`,g,`u32`,`read_write`),...s?[H(`children`,s.cells,`u32`,`read_write`),H(`parents`,s.parents,`u32`,`read_write`)]:[]],`
let count=counts[countsOffset+index];let start=offsets[offsetsOffset+index];
if(index==${o-1}u){totals[totalsOffset+${r+1}u]=start+count;}
${s?`if(count==4u){
 let offset=cellsOffset+index*2u;let cell=vec2u(cells[offset+1u],cells[offset]);
 let marker=dggs_u64_shift_left(vec2u(0u,1u),${60-2*r}u);let childMarker=dggs_u64_shift_right(marker,2u);
 var child=dggs_u64_add(dggs_u64_subtract(cell,marker),childMarker);let step=dggs_u64_shift_left(childMarker,1u);
 for(var slot=0u;slot<4u;slot++){
   if(start+slot<${o}u){let destinationIndex=childrenOffset+(start+slot)*2u;children[destinationIndex]=child.y;children[destinationIndex+1u]=child.x;parents[parentsOffset+start+slot]=index;}
   child=dggs_u64_add(child,step);
 }
}`:``}`,Y)}for(let e=s-1;e>=0;e--){let t=z[e],n=z[e+1];X(`subtree-${e}`,o,[H(`codes`,t.codes),H(`offsets`,t.offsets),H(`totals`,g),H(`subtree`,t.subtree,`u32`,`read_write`),W(),...n?[H(`children`,n.subtree)]:[]],`
var count=0u;var emitted=0u;
if(control[controlOffset]==0u&&index<min(totals[totalsOffset+${e}u],${o}u)){
 count=1u;let code=codes[codesOffset+index];if(code==1u){emitted=1u;}
 ${n?`if(code==4u){let start=offsets[offsetsOffset+index];
   if(start+4u>${o}u){count=${o+1}u;}
   else{for(var slot=0u;slot<4u;slot++){let offset=childrenOffset+(start+slot)*2u;count=min(${o+1}u,count+children[offset]);emitted+=children[offset+1u];}}
 }`:``}
}
subtree[subtreeOffset+index*2u]=count;subtree[subtreeOffset+index*2u+1u]=emitted;`)}for(let e=0;e<s;e++){let n=z[e],r=z[e-1];X(`publish-prefix-${e}`,o,[H(`cells`,n.cells),H(`subtree`,n.subtree),H(`ranks`,n.ranks,`u32`,`read_write`),H(`outputCells`,t.output.cells,`u32`,`read_write`),U(),H(`parents`,n.parents),H(`previousRanks`,r?.ranks??n.subtree),H(`roundParameters`,V[e])],`
if(atomicLoad(&control[controlOffset])!=0u||subtree[subtreeOffset+index*2u]==0u){return;}
var visitRank=0u;var emitRank=0u;
let currentLevel=roundParameters[roundParametersOffset];
if(currentLevel==0u){
 for(var root=0u;root<${j}u;root++){if(root<index){visitRank=min(${o+1}u,visitRank+subtree[subtreeOffset+root*2u]);emitRank+=subtree[subtreeOffset+root*2u+1u];}}
 atomicAdd(&control[controlOffset+4u],subtree[subtreeOffset+index*2u]);
}else{
 let parent=parents[parentsOffset+index];visitRank=previousRanks[previousRanksOffset+parent*2u]+1u;emitRank=previousRanks[previousRanksOffset+parent*2u+1u];let sibling=index%4u;
 for(var slot=0u;slot<4u;slot++){if(slot<sibling){let offset=subtreeOffset+(index-sibling+slot)*2u;visitRank=min(${o+1}u,visitRank+subtree[offset]);emitRank+=subtree[offset+1u];}}
}
ranks[ranksOffset+index*2u]=visitRank;ranks[ranksOffset+index*2u+1u]=emitRank;
// A one-node subtree emitting one cell is exactly a selected leaf (code 1).
if(visitRank<${o}u&&subtree[subtreeOffset+index*2u]==1u&&subtree[subtreeOffset+index*2u+1u]==1u){
 atomicAdd(&control[controlOffset+3u],1u);
 if(emitRank<${t.capacity}u){outputCells[outputCellsOffset+emitRank*2u]=cells[cellsOffset+index*2u];outputCells[outputCellsOffset+emitRank*2u+1u]=cells[cellsOffset+index*2u+1u];}
}`)}return X(`publish`,1,[W(),H(`counts`,t.output.counts,`u32`,`read_write`),H(`status`,t.output.status,`u32`,`read_write`),...t.output.visitedCount?[H(`visited`,t.output.visitedCount,`u32`,`read_write`)]:[]],`
var failure=control[controlOffset];var required=0u;var visitedCount=0u;
if(failure==0u){required=control[controlOffset+3u];${t.refinement===`level-synchronous`?`visitedCount=control[controlOffset+1u];`:`visitedCount=min(control[controlOffset+4u],${o}u);if(control[controlOffset+4u]>${o}u){failure|=4u;}`}
 if(required>${t.capacity}u){failure|=2u;}
}else{visitedCount=control[controlOffset+1u];}
counts[countsOffset]=min(required,${t.capacity}u);counts[countsOffset+1u]=required;status[statusOffset]=failure;
${t.output.visitedCount?`visited[visitedOffset]=visitedCount;`:``}`),v(n,f.length===I(t),`parallel command-node estimate ${I(t)} must equal emitted ${f.length}`),f}var R=4294967295,z=15,B=1048576;function V(e){let t=g(e,[`id`,`spatialContext`,`positions`,`ringOffsets`,`complement`,`minimumLevel`,`maximumLevel`,`mode`,`capacity`,`maximumVisitedCells`,`tolerance`,`hemisphereCenter`,`refinement`,`output`]);return Object.freeze({...t,output:g(t.output,[`cells`,`counts`,`status`,`visitedCount`]),...t.hemisphereCenter?{hemisphereCenter:Object.freeze([...t.hemisphereCenter])}:{},...t.spatialContext?{spatialContext:h(t.spatialContext)}:{}})}var H=class{id;spatialContext;estimatedCommandNodeCount;props;constructor(e){let l=V(e);this.props=l,this.id=l.id??`s2-polygon-covering`,this.spatialContext=c(this.id,l.spatialContext??a,s),l.hemisphereCenter&&n(l.hemisphereCenter,this.id,`hemisphereCenter`),d(l.positions,[`float32x3`],this.id),d(l.ringOffsets,[`uint32`],this.id),d(l.output.cells,[`uint32x2`],this.id),d(l.output.counts,[`uint32x2`],this.id),d(l.output.status,[`uint32`],this.id),u(this.id,`output.cells components`,l.output.cells.length*2,0,R),u(this.id,`positions components`,l.positions.length*3,0,R),u(this.id,`ringOffsets.length`,l.ringOffsets.length,2,R),l.output.visitedCount&&(d(l.output.visitedCount,[`uint32`],this.id),v(this.id,l.output.visitedCount.length===1,`output.visitedCount must hold one entry`)),u(this.id,`maximumLevel`,l.maximumLevel,0,z),u(this.id,`minimumLevel`,l.minimumLevel??0,0,l.maximumLevel),u(this.id,`capacity`,l.capacity),v(this.id,l.output.cells.length===l.capacity&&l.output.counts.length===1&&l.output.status.length===1,`output.cells must hold capacity entries, and output.counts and output.status one entry`),u(this.id,`maximumVisitedCells`,l.maximumVisitedCells??65536,6,B),i(this.id,l.tolerance??1e-6,r,o),t(this.id,l,[`serial`,`level-synchronous`]),v(this.id,l.ringOffsets.length>=2,`ringOffsets must hold at least 2 entries (one ring)`),this.estimatedCommandNodeCount=I(l),f(this.id,this.estimatedCommandNodeCount),y(this.id,l.output,l.refinement===`level-synchronous`?[{counts:l.output.counts,status:l.output.status,visitedCount:l.output.visitedCount}]:[l.output]),p(this.id,Object.values(l.output),[l.positions,l.ringOffsets])}getCommandNodes(e){return l(this.id,e,[this.props.positions,this.props.ringOffsets,...Object.values(this.props.output)]),L(e,this.props,this.id)}},U=1536,W=C({parameters:D,caption:`Adaptive S2 cover: coarse cells inside, fine cells on the boundary.`,createInputs:({world:t})=>({ring:e(3,t.width*.5,.5,.45,24),origin:[t.width*.5,.5],center:[t.width*.5,.5]}),build(e,t,n){let r=t.ring.length,i=e.allocate(`positions`,`float32x3`,r),a=e.allocate(`outline`,`float32x4`,r),o=e.upload(`ring-offsets`,`uint32`,Uint32Array.of(0,r)),s=e.allocate(`cells`,`uint32x2`,U),c=e.allocate(`counts`,`uint32x2`,1),l=e.allocate(`cover-status`,`uint32`,1);return e.graph.add(new H({positions:i.view,ringOffsets:o.view,minimumLevel:6,maximumLevel:n.maximumLevel,mode:n.mode===0?`exterior`:`interior`,capacity:U,output:{cells:s.view,counts:c.view,status:l.view}})),{outputs:{outline:a,counts:c,levels:T(e,`cover`,s),fill:w(e,`s2`,s)},update:e=>{let n=t.ring.map(([n,r])=>[t.center[0]+(n-t.origin[0])*e.size,t.center[1]+(r-t.origin[1])*e.size]);i.write(Float32Array.from(n.flatMap(([e,t])=>E(e,t)))),a.write(Float32Array.from(n.flatMap(([e,t],i)=>[e,t,...n[(i+1)%r]])))}}},rebuildOn:[`maximumLevel`,`mode`],interaction:{kind:`drag`,hint:`drag the polygon`,rest:({toUnit:e,inputs:t})=>e(t.origin),resolve(e,{inputs:t,outputs:n,peek:r}){t.center=[e.x,e.y];let i=r(n.counts),a=r(n.levels),o=`cover …`;if(i&&a){let e=30,t=0;for(let n=0;n<i[0];n++)e=Math.min(e,a[n]),t=Math.max(t,a[n]);o=`cover ${i[0]} cells · levels ${e} to ${t}`}return{rerun:!0,glyphs:[{shape:`crosshair`,at:t.center}],readout:o}}},draw:({outputs:e})=>[{layer:`polygons`,positions:e.fill.boundaries,indices:e.fill.indices,owners:e.fill.owners,values:e.levels,triangleCount:e.fill.triangleCount,ramp:`sequential`,range:[5,11],alpha:.75},{layer:`triangles`,positions:e.fill.boundaries,triangles:e.fill.wireframe,count:e.fill.wireframeCount,radius:1,color:[1,1,1,.5]},{layer:`lines`,context:!0,segments:e.outline,radius:1.8,color:[1,1,1,.95]}]});export{W as default};