import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t,t as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-reduction-3lRYdrui.js";import{a as o,n as s}from"./raster-grid-metadata-DO6MhI3g.js";import{M as c,N as l,_ as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as h,s as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as _}from"./spectral-poisson-parameters-BJ8Vky-9.js";import{r as v}from"./terrain-binding-preflight-BtK0W7sy.js";import{t as y}from"./raster-band-CkYV6eRc.js";import{t as b}from"./gpu-raster-grid-Czdi1kaA.js";import{n as x}from"./define-run-CmSjKmXo.js";import{M as S,N as C,V as w}from"./pointer-overlay-BrluZLp7.js";import{Ct as T}from"./entry-preview-BpX85BBF.js";var E=2**-110,D=2**127,O=1/256,k=2**128-2**104,A=8388608,j=1n<<1074n,M=(1n<<52n)-1n,N={minimumRankedKey:0,maximumRankedKey:1,rankInversion:2,scoreMask:3,noDataKey:4,firstOffset:5};function P(t,n,r,i){e(t,Number.isFinite(r)&&r>=0&&r<=D,`searchDistance must be a finite number in [0, ${D}]`);let{scale:a=1,offset:o=0,noDataValue:s}=i;m(t,`accumulation.scale`,a),m(t,`accumulation.offset`,o),e(t,s===void 0||typeof s==`number`,`accumulation.noDataValue must be a number when supplied`),s!==void 0&&!Number.isNaN(s)&&m(t,`accumulation.noDataValue`,s);let[c,l,,u,d]=n.affine,f=Math.max(Math.abs(c),Math.abs(l),Math.abs(u),Math.abs(d));e(t,f>=E&&f<=D,`grid.affine largest linear coefficient magnitude must be in [${E}, ${D}]`);let p=new DataView(new ArrayBuffer(Float64Array.BYTES_PER_ELEMENT)),h=I(p,c),g=I(p,l),_=I(p,u),v=I(p,d),y=(h*v-g*_)**2n,b=I(p,2**Math.floor(Math.log2(f))*Math.sqrt(O))**2n;e(t,y>=b**2n,`grid.affine normalized determinant magnitude must be at least ${O}`);let x=I(p,r)**2n,S=F(t,`column`,n.width-1,y,x*(v**2n+g**2n)),C=F(t,`row`,n.height-1,y,x*(_**2n+h**2n)),w=[];for(let e=-C;e<=C;e++){let t=g*BigInt(e),n=v*BigInt(e);for(let r=-S;r<=S;r++){let i=h*BigInt(r)+t,a=_*BigInt(r)+n,o=i**2n+a**2n;o<=x&&w.push({column:r,row:e,squaredDistance:o})}}w.sort((e,t)=>e.squaredDistance<t.squaredDistance?-1:e.squaredDistance>t.squaredDistance?1:e.row-t.row||e.column-t.column);let T=new Uint32Array(N.firstOffset+w.length*2),k=Math.fround(a),A=R(p,k,Math.fround(o));T[N.minimumRankedKey]=A.minimumRankedKey,T[N.maximumRankedKey]=A.maximumRankedKey,T[N.rankInversion]=A.rankInversion,T[N.scoreMask]=k===0?0:4294967295,T[N.noDataKey]=s===void 0||Number.isNaN(s)?4294967295:L(p,s);let j=new Float32Array(T.buffer);for(let[e,{column:t,row:n}]of w.entries()){let r=N.firstOffset+e*2;T[r]=n+32<<8|t+32,j[r+1]=Math.hypot(c*t+l*n,u*t+d*n)}return{values:T,offsetCount:w.length}}function F(t,n,r,i,a){e(t,r<=32||BigInt(33)**2n*i>a,`searchDistance ${n} radius in pixels must be at most 32`);let o=Math.min(r,32);for(;BigInt(o)**2n*i>a;)o--;return o}function I(e,t){e.setFloat64(0,t);let n=e.getBigUint64(0),r=n>>52n&2047n,i=n&M,a=r===0n?i:(1n<<52n|i)<<r-1n;return n>>63n?-a:a}function L(e,t){e.setFloat32(0,t);let n=e.getUint32(0);return n&2147483647?(n^(n>=2147483648?4294967295:2147483648))>>>0:2147483648}function R(e,t,n){let r=t<0?4294967295:0,i=I(e,t),a=I(e,n)*j,o=I(e,k)*j,s=(t,n)=>{let o=A,s=4286578688;for(;o<s;){let c=Math.floor((o+s)/2),l=(c^r)>>>0;e.setUint32(0,l^(l>=2147483648?2147483648:4294967295));let u=I(e,e.getFloat32(0))*i+a;(t?u>n:u>=n)?s=c:o=c+1}return o};return{rankInversion:r,minimumRankedKey:s(!1,0n),maximumRankedKey:s(!0,o)-1}}var z=`
override WIDTH: u32;
override HEIGHT: u32;
override OFFSET_COUNT: u32;
const MAXIMUM_PIXEL_RADIUS: u32 = 32u;
const MAXIMUM_OFFSET_COUNT: u32 = 4225u;
const MISSING_CELL: u32 = 0xffffffffu;
const MISSING_DISTANCE_BITS: u32 = 0x7fc00000u;
`;function B(e,t){return`
  let outlet = outlets[outletsOffset + index];
  var bestCell = MISSING_CELL;
  var bestScore = 0u;
  var bestDistanceBits = MISSING_DISTANCE_BITS;
  if (outlet < WIDTH * HEIGHT${t?` && accumulationConverged[accumulationConvergedOffset] == 1u`:``}) {
    let outletColumn = outlet % WIDTH;
    let outletRow = outlet / WIDTH;
    let minimumColumnDelta = -i32(min(outletColumn, MAXIMUM_PIXEL_RADIUS));
    let maximumColumnDelta = i32(min(WIDTH - 1u - outletColumn, MAXIMUM_PIXEL_RADIUS));
    let minimumRowDelta = -i32(min(outletRow, MAXIMUM_PIXEL_RADIUS));
    let maximumRowDelta = i32(min(HEIGHT - 1u - outletRow, MAXIMUM_PIXEL_RADIUS));
    let minimumKey = parameters[parametersOffset + ${N.minimumRankedKey}u];
    let maximumKey = parameters[parametersOffset + ${N.maximumRankedKey}u];
    let rankInversion = parameters[parametersOffset + ${N.rankInversion}u];
    let scoreMask = parameters[parametersOffset + ${N.scoreMask}u];
    let noDataKey = parameters[parametersOffset + ${N.noDataKey}u];
    for (var candidate = 0u; candidate < MAXIMUM_OFFSET_COUNT; candidate++) {
      if (candidate >= OFFSET_COUNT) { break; }
      let word = parametersOffset + ${N.firstOffset}u + candidate * 2u;
      let packedOffset = parameters[word];
      let columnDelta = i32(packedOffset & 0xffu) - i32(MAXIMUM_PIXEL_RADIUS);
      let rowDelta = i32(packedOffset >> 8u) - i32(MAXIMUM_PIXEL_RADIUS);
      if (columnDelta < minimumColumnDelta || columnDelta > maximumColumnDelta ||
          rowDelta < minimumRowDelta || rowDelta > maximumRowDelta) { continue; }
      // Unsigned addition of the checked signed displacements preserves large grid indices.
      let row = outletRow + bitcast<u32>(rowDelta);
      let column = outletColumn + bitcast<u32>(columnDelta);
      let cell = row * WIDTH + column;
      ${e?`if (sourceValidity[sourceValidityOffset + cell] == 0u) { continue; }`:``}
      let rawBits = sourceAccumulation[sourceAccumulationOffset + cell];
      // Order the float32 words in integer space so subnormal values and both zeros are stable.
      let bits = select(rawBits, 0u, (rawBits & 0x7fffffffu) == 0u);
      let rawKey = bits ^ select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
      let rankedKey = rawKey ^ rankInversion;
      if (rawKey == noDataKey || rankedKey < minimumKey || rankedKey > maximumKey) { continue; }
      let score = rankedKey & scoreMask;
      // Equal scores retain the first offset, ordered by exact distance then raster position.
      if (bestCell == MISSING_CELL || score > bestScore) {
        bestCell = cell;
        bestScore = score;
        bestDistanceBits = parameters[word + 1u];
      }
    }
  }
  snappedCells[snappedCellsOffset + index] = bestCell;
  validity[validityOffset + index] = select(0u, 1u, bestCell != MISSING_CELL);
  distance[distanceOffset + index] = bestDistanceBits;`}var V=`GPUTerrainPourPointSnap`,H=256,U=class{id;estimatedCommandNodeCount;props;search;constructor(t){let n=i(t,[`id`,`grid`,`cellSizeMode`,`searchDistance`,`accumulation`,`accumulationConverged`,`pourPoints`,`pourPointIds`,`output`]),r=n.id??`terrain-pour-point-snap`;this.id=r,e(r,(n.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be uniform`);let a=s(n.grid),m=o(r,a);_(r,a.coordinateReferenceSystem);let g=i(n.accumulation,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),v=g.storage;e(r,g.format===`float32`&&v?.kind===`buffer`,`accumulation must be a buffer-backed float32 raster band`);let y=Object.freeze({...g,storage:i(v,[`kind`,`values`])}),b=i(n.output,[`pourPoints`,`pourPointIds`,`distance`,`validity`,`status`]);e(r,b.status&&typeof b.status==`object`,`output.status must provide the unresolvedCount scalar view`),c(r,b.status,[`unresolvedCount`],e=>`output.status.${String(e)} is unsupported; only unresolvedCount is available`);let x=Object.freeze({...b,status:i(b.status,[`unresolvedCount`])});this.props=Object.freeze({...n,grid:a,accumulation:y,output:x}),this.search=P(r,a,n.searchDistance,y),d(n.pourPoints,[`uint32`],`${r} pourPoints`);let S=n.pourPoints.length;u(r,`pourPoints length`,S,0);for(let[t,i,a]of[[`pourPointIds`,n.pourPointIds,S],[`accumulation.validity`,y.validity,m],[`accumulationConverged`,n.accumulationConverged,1],[`output.pourPoints`,x.pourPoints,S],[`output.pourPointIds`,x.pourPointIds,S],[`output.validity`,x.validity,S],[`output.status.unresolvedCount`,x.status.unresolvedCount,1]])(i!==void 0||t!==`accumulation.validity`&&t!==`accumulationConverged`)&&(e(r,i!==void 0,`${t} must be a packed uint32 view`),d(i,[`uint32`],`${r} ${t}`),l(r,t,i,a));d(y.storage.values,[`float32`],`${r} accumulation.storage.values`),l(r,`accumulation.storage.values`,y.storage.values,m),d(x.distance,[`float32`],`${r} output.distance`),l(r,`output.distance`,x.distance,S);let C=S>0,w={"output.pourPoints":C?x.pourPoints:void 0,"output.pourPointIds":C?x.pourPointIds:void 0,"output.distance":C?x.distance:void 0,"output.validity":C?x.validity:void 0,"output.status.unresolvedCount":x.status.unresolvedCount};p(r,w,{pourPoints:C?n.pourPoints:void 0,pourPointIds:C?n.pourPointIds:void 0,"accumulation.storage.values":y.storage.values,"accumulation.validity":y.validity,accumulationConverged:n.accumulationConverged}),C&&h(r,w,{strictAlignedBindings:!0});let T=Math.max(1,Math.ceil(Math.log2(Math.max(S,1))/Math.log2(H)));this.estimatedCommandNodeCount=S===0?1:5+T,f(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:i,props:o,search:s}=this,{grid:c,accumulation:l,accumulationConverged:u,pourPoints:d,pourPointIds:f,output:p}=o,{unresolvedCount:m}=p.status,h=d.length;if(h===0)return v(e,i,{output:{status:{unresolvedCount:m}}}),[n(e,{id:`${i}-publish-unresolved-count`,operation:V,view:m,type:`u32`,value:`0u`})];v(e,i,o,{parameters:s.values.byteLength,"reduction scratch":Math.ceil(h/H)*Uint32Array.BYTES_PER_ELEMENT});let _=g(e,`${i}-parameters`,s.values),y=[{name:`outlets`,view:d,type:`u32`,access:`read`},{name:`parameters`,view:_.parameters,type:`u32`,access:`read`},{name:`sourceAccumulation`,view:l.storage.values,type:`u32`,access:`read`},{name:`snappedCells`,view:p.pourPoints,type:`u32`,access:`read_write`},{name:`validity`,view:p.validity,type:`u32`,access:`read_write`},{name:`distance`,view:p.distance,type:`u32`,access:`read_write`}];l.validity&&y.push({name:`sourceValidity`,view:l.validity,type:`u32`,access:`read`}),u&&y.push({name:`accumulationConverged`,view:u,type:`u32`,access:`read`});let b=t(e,{id:`${i}-snap`,operation:V,invocationCount:h,bindings:y,declarations:z,constants:{WIDTH:c.width,HEIGHT:c.height,OFFSET_COUNT:s.offsetCount},body:B(!!l.validity,!!u)}),x=t(e,{id:`${i}-publish-ids`,operation:V,invocationCount:h,bindings:[{name:`sourceIds`,view:f,type:`u32`,access:`read`},{name:`resultIds`,view:p.pourPointIds,type:`u32`,access:`read_write`}],body:`resultIds[resultIdsOffset + index] = sourceIds[sourceIdsOffset + index];`}),S=r(e,`${i}-resolved-count`,`uint32`,1),C=new a({id:`${i}-reduce-validity`,input:p.validity,output:S,operation:`sum`}).getCommandNodes(e),w=t(e,{id:`${i}-publish-unresolved-count`,operation:V,invocationCount:1,bindings:[{name:`resolvedCount`,view:S,type:`u32`,access:`read`},{name:`unresolvedCount`,view:m,type:`u32`,access:`read_write`}],declarations:`override OUTLET_COUNT: u32;`,constants:{OUTLET_COUNT:h},body:`unresolvedCount[unresolvedCountOffset] = OUTLET_COUNT - resolvedCount[resolvedCountOffset];`});return[..._.nodes,b,x,...C,w]}},W=21,G=13,K=273,q=-9999,J=x({parameters:T,rebuildOn:[`searchDistance`],caption:`Move an outlet on a synthetic sheared grid. Lines show where the GPU snaps each outlet.`,createInputs({world:e}){let t=b({width:W,height:G});t.affine=[50,25,0,0,-25,0];let n=[0,0,e.width,e.height],r=new Float32Array(2*K),i=new Float32Array(K),a=new Uint32Array(K);for(let e=0;e<G;e++)for(let t=0;t<W;t++){let o=e*W+t;r.set(w(W,G,n,t,e),o*2);let s=Math.max(0,4-Math.floor(t/3)),c=Math.min(Math.abs(e-(6-s)),Math.abs(e-(6+s)));a[o]=Number(c<=1),i[o]=(20+3*t)/(1+c*c)}return i[142]=q,{grid:t,centers:r,pointIndex:C(r),accumulation:i,sourceValidity:a,outletCells:Uint32Array.of(177,67,121,20),outletIds:Uint32Array.of(901,17,44,7)}},build(e,n,r){let{graph:i}=e,a=n.outletIds.length,o=e.upload(`accumulation`,`float32`,n.accumulation),s=e.upload(`source-validity`,`uint32`,n.sourceValidity),c=e.allocate(`accumulation-converged`,`uint32`,1),l=e.allocate(`outlet-cells`,`uint32`,a),u=e.upload(`outlet-ids`,`uint32`,n.outletIds),d=e.allocate(`snapped-cells`,`uint32`,a),f=e.allocate(`snapped-ids`,`uint32`,a),p=e.allocate(`snap-distance`,`float32`,a),m=e.allocate(`snap-validity`,`uint32`,a),h=e.allocate(`unresolved-count`,`uint32`,1);i.add(new U({grid:n.grid,searchDistance:r.searchDistance,accumulation:y(o.view,n.grid,{validity:s.view,noDataValue:q}),accumulationConverged:c.view,pourPoints:l.view,pourPointIds:u.view,output:{pourPoints:d.view,pourPointIds:f.view,distance:p.view,validity:m.view,status:{unresolvedCount:h.view}}}));let g=e.upload(`cell-centers`,`float32x2`,n.centers),_=e.allocate(`origin-positions`,`float32x2`,a),v=e.allocate(`destination-positions`,`float32x2`,a),b=e.allocate(`snap-links`,`float32x4`,a);return i.add({getCommandNodes:e=>[t(e,{id:`draw-snap-links`,operation:`draw-snap-links`,invocationCount:a,bindings:[{name:`centers`,view:g.view,type:`f32`,access:`read`},{name:`originCells`,view:l.view,type:`u32`,access:`read`},{name:`targetCells`,view:d.view,type:`u32`,access:`read`},{name:`origins`,view:_.view,type:`f32`,access:`read_write`},{name:`destinations`,view:v.view,type:`f32`,access:`read_write`},{name:`links`,view:b.view,type:`f32`,access:`read_write`}],declarations:`
fn drawCellCenter(cell: u32) -> vec2f {
  let word = centersOffset + 2u * cell;
  return vec2f(centers[word], centers[word + 1u]);
}`,body:`
  let origin = drawCellCenter(originCells[originCellsOffset + index]);
  let targetCell = targetCells[targetCellsOffset + index];
  var destination = vec2f(-10.0);
  var line = vec4f(-10.0);
  if (targetCell < ${K}u) {
    destination = drawCellCenter(targetCell);
    line = vec4f(origin, destination);
  }
  let originWord = originsOffset + 2u * index;
  origins[originWord] = origin.x;
  origins[originWord + 1u] = origin.y;
  let destinationWord = destinationsOffset + 2u * index;
  destinations[destinationWord] = destination.x;
  destinations[destinationWord + 1u] = destination.y;
  let linkWord = linksOffset + 4u * index;
  links[linkWord] = line.x;
  links[linkWord + 1u] = line.y;
  links[linkWord + 2u] = line.z;
  links[linkWord + 3u] = line.w;`})]}),{outputs:{accumulation:o,origins:_,outletIds:u,destinations:v,snappedIds:f,links:b,distance:p,unresolvedCount:h},update(e){l.write(n.outletCells),c.write(Uint32Array.of(e.accumulationConverged))}}},interaction:{kind:`place`,hint:`place an outlet`,rest:[9.5/W,8.5/G],resolve(e,{inputs:t,outputs:n,peek:r}){let i=t.outletCells[0],a=S(t.pointIndex,e.x,e.y,i);t.outletCells[0]=a;let o=r(n.distance),s=r(n.unresolvedCount),c=a!==i,l=c?void 0:o?.[0],u=`outlet`;return l!==void 0&&(u=Number.isFinite(l)?`${l.toFixed(0)} m snap`:`no match`),{rerun:c,glyphs:[{shape:`crosshair`,at:[t.centers[2*a],t.centers[2*a+1]]}],readout:`${u}${!c&&s?` · ${s[0]} unresolved`:``}`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.accumulation,columns:W,rows:G,range:[0,80]},{layer:`dots`,context:!0,positions:e.origins,values:e.outletIds,radius:4},{layer:`lines`,segments:e.links,segmentValues:e.snappedIds,radius:2},{layer:`dots`,positions:e.destinations,values:e.snappedIds,radius:6}]});export{J as default};