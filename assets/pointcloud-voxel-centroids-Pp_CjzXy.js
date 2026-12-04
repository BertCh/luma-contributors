import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{r as i}from"./analysis-validation-error-CvcPbFHS.js";import{b as a}from"./spatial-context-DmS4L1rK.js";import{N as o,O as s,_ as c,v as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as u,i as d,n as f,t as p}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{n as m,r as h}from"./pointcloud-limits-D7Eoz48I.js";import{t as g}from"./gpu-sort-DJW-ayr2.js";import{a as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as v}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as y}from"./sorted-segment-sums-CXGMYNg_.js";import{a as b}from"./pointcloud-grid-index-Q_wrDRH7.js";import{p as x}from"./wgsl-common-BKrfDSni.js";import{n as S}from"./uint64-wgsl-j3I60ZlC.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{th as T}from"./entry-preview-BpX85BBF.js";function E(e){let t=127-Math.ceil(Math.log2(Math.max(...e)));return`
${x}
fn validVoxelGrid() -> bool {
  let sizeWord = bitcast<u32>(readParameters(3u));
  return sizeWord >= 0x00800000u && sizeWord <= bitcast<u32>(0x1p+${t}f) &&
    isFiniteValue(readParameters(0u)) && isFiniteValue(readParameters(1u)) &&
    isFiniteValue(readParameters(2u));
}`}var D=`
${S}
// In units of 2^-149, a float32 significand is shifted by at most 253 bits.
// Multiplying it by a face index <= 2^24 still fits in ten signed words.
fn addVoxelFaceTerm(total: ptr<function, array<u32, 10>>, word: u32, factor: u32, negate: bool) {
  let magnitude = word & 0x7fffffffu;
  if (magnitude == 0u || factor == 0u) { return; }
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let product = multiplyUint32Wide(significand, factor);
  let bit = shift % 32u;
  let words = shiftLeftUint64(product, bit);
  var top = 0u;
  if (bit != 0u) { top = product.x >> (32u - bit); }
  let firstWord = shift / 32u;
  let subtract = ((word & 0x80000000u) != 0u) != negate;
  var carry = 0u;
  for (var slot = firstWord; slot < 10u; slot++) {
    let relative = slot - firstWord;
    var addend = 0u;
    if (relative == 0u) { addend = words.y; }
    else if (relative == 1u) { addend = words.x; }
    else if (relative == 2u) { addend = top; }
    else if (carry == 0u) { break; }
    let previous = (*total)[slot];
    if (subtract) {
      let difference = previous - addend;
      (*total)[slot] = difference - carry;
      carry = u32(previous < addend || difference < carry);
    } else {
      let partial = previous + addend;
      let sum = partial + carry;
      (*total)[slot] = sum;
      carry = u32(partial < previous || sum < partial);
    }
  }
}

fn isBelowVoxelFace(pointWord: u32, originWord: u32, sizeWord: u32, face: u32) -> bool {
  var difference: array<u32, 10>;
  addVoxelFaceTerm(&difference, pointWord, 1u, false);
  addVoxelFaceTerm(&difference, originWord, 1u, true);
  addVoxelFaceTerm(&difference, sizeWord, face, true);
  return (difference[9] & 0x80000000u) != 0u;
}

fn getVoxelAxis(point: f32, origin: f32, voxelSize: f32, dimension: u32) -> u32 {
  let pointWord = bitcast<u32>(point);
  let originWord = bitcast<u32>(origin);
  let pointMagnitude = pointWord & 0x7fffffffu;
  let originMagnitude = originWord & 0x7fffffffu;
  if (pointWord == originWord || (pointMagnitude | originMagnitude) == 0u) { return 0u; }
  let magnitude = max(pointMagnitude, originMagnitude);
  // Opposite signs at this magnitude either place the point below the origin or at least
  // 2^127 away. A valid grid excludes it, so no potentially overflowing subtraction is needed.
  if (((pointWord ^ originWord) & 0x80000000u) != 0u && magnitude >= 0x7f000000u) {
    return dimension;
  }
  let sizeWord = bitcast<u32>(voxelSize);
  let hasSubnormalOperand = (pointMagnitude != 0u && pointMagnitude < 0x00800000u) ||
    (originMagnitude != 0u && originMagnitude < 0x00800000u);
  if (!hasSubnormalOperand) {
    let delta = point - origin;
    if (voxelSize <= 0x1p+102f && abs(delta) >= voxelSize * 0x1p+25f) { return dimension; }
    // Keep scaled division away from underflow. Use exact face comparisons if the offset
    // is very small or the hardware may have flushed the subtraction to zero.
    if (abs(delta) >= voxelSize) {
      let coordinate = getScaledQuotient(delta, voxelSize, 1.0, 0);
      let margin = max(1.0, abs(coordinate)) * 0x1p-18f;
      let nearestFace = round(coordinate);
      if (abs(coordinate - nearestFace) > margin) {
        if (coordinate < 0.0 || coordinate >= f32(dimension)) { return dimension; }
        return u32(floor(coordinate));
      }
      // With an error envelope below half a cell there is only one ambiguous face.
      if (margin < 0.5) {
        if (nearestFace < 0.0 || nearestFace > f32(dimension)) { return dimension; }
        let face = u32(nearestFace);
        if (!isBelowVoxelFace(pointWord, originWord, sizeWord, face)) { return face; }
        return select(face - 1u, dimension, face == 0u);
      }
    }
  }
  // First face strictly above the point, among faces 0 through dimension inclusive.
  var lower = 0u;
  var upper = dimension + 1u;
  for (var step = 0u; step < 25u && lower < upper; step++) {
    let face = lower + (upper - lower) / 2u;
    if (isBelowVoxelFace(pointWord, originWord, sizeWord, face)) { upper = face; }
    else { lower = face + 1u; }
  }
  return select(lower - 1u, dimension, lower == 0u);
}`;function O(e){let[t,n,r]=e;return`
${x}
${D}
fn getVoxelKey(point: vec3f) -> u32 {
  if (!(isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z))) {
    return ${t*n*r}u;
  }
  let origin = vec3f(readParameters(0u), readParameters(1u), readParameters(2u));
  let voxelSize = readParameters(3u);
  let dimensions = vec3u(${t}u, ${n}u, ${r}u);
  var cell = vec3u(0u);
  for (var axis = 0u; axis < 3u; axis++) {
    cell[axis] = getVoxelAxis(point[axis], origin[axis], voxelSize, dimensions[axis]);
    if (cell[axis] >= dimensions[axis]) { return ${t*n*r}u; }
  }
  return (cell.z * ${n}u + cell.y) * ${t}u + cell.x;
}`}var k=`
fn blendVoxelCoordinate(first: f32, second: f32, firstWeight: f32, secondWeight: f32) -> f32 {
  // A same-sign difference is finite. Opposite signs instead use a sum of two
  // weighted terms, whose addition also cannot overflow.
  var result: f32;
  if (((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) == 0u) {
    // At the top binade, keep interpolation roundoff away from the overflow boundary.
    if (max(abs(first), abs(second)) >= 0x1p+127f) {
      let firstHalf = first * 0.5;
      let secondHalf = second * 0.5;
      let resultHalf = firstHalf + (secondHalf - firstHalf) * secondWeight;
      return 2.0 * clamp(resultHalf, min(firstHalf, secondHalf), max(firstHalf, secondHalf));
    }
    result = first + (second - first) * secondWeight;
  } else {
    result = first * firstWeight + second * secondWeight;
  }
  return clamp(result, min(first, second), max(first, second));
}

fn mergeVoxelMeans(first: vec3f, second: vec3f, firstCount: u32, secondCount: u32) -> vec3f {
  if (firstCount == 0u) { return second; }
  if (secondCount == 0u) { return first; }
  let count = f32(firstCount + secondCount);
  let firstWeight = f32(firstCount) / count;
  let secondWeight = f32(secondCount) / count;
  return vec3f(
    blendVoxelCoordinate(first.x, second.x, firstWeight, secondWeight),
    blendVoxelCoordinate(first.y, second.y, firstWeight, secondWeight),
    blendVoxelCoordinate(first.z, second.z, firstWeight, secondWeight)
  );
}`;function A(e,t){return`
var begin = readSegmentOffsets(index);
var end = readSegmentOffsets(index + 1u);
let count = end - begin;
writeCounts(index, count);
if (count == 0u) {
  writeCentroids(index, vec3f(0.0));
  writeRepresentatives(index, 0xffffffffu);
  return;
}
writeRepresentatives(index, readSortedRows(begin));
var firstMean = vec3f(0.0);
var secondMean = vec3f(0.0);
var firstCount = 0u;
var secondCount = 0u;
var levelOffset = 0u;
var levelLength = ${e}u;
var span = 1u;
// Peel boundary blocks until [begin, end) is empty. After removing odd boundaries,
// each pair of remaining blocks exists as a full parent on the next level.
for (var level = 0u; level < ${t}u && begin < end; level++) {
  if ((begin & 1u) != 0u) {
    firstMean = mergeVoxelMeans(firstMean, readMeanTree(levelOffset + begin), firstCount, span);
    firstCount += span;
    begin += 1u;
  }
  if ((end & 1u) != 0u) {
    end -= 1u;
    secondMean = mergeVoxelMeans(readMeanTree(levelOffset + end), secondMean, span, secondCount);
    secondCount += span;
  }
  begin /= 2u;
  end /= 2u;
  levelOffset += levelLength;
  levelLength /= 2u;
  span *= 2u;
}
writeCentroids(index, mergeVoxelMeans(firstMean, secondMean, firstCount, secondCount));`}function j(e){let t=0,n=0;for(let r=e;r>0;r=Math.floor(r/2))t+=r,n++;return{treeLength:t,levelCount:n}}function M(n,r,i,a){let{positions:o,mask:c,parameters:l,gridSize:d,output:m}=i,{counts:h,centroids:x,representatives:S,status:{complete:C}}=m,w={counts:h,centroids:x,representatives:S},T=o.length,{treeLength:D,levelCount:M}=j(T);_(n,r,{positions:o,mask:c,parameters:l,...w,complete:C}),s(r,`storage bindings per kernel`,T?6:3,n.device.limits.maxStorageBuffersPerShaderStage),T&&(b(n,r,o,d),u(n,r,{"centroid mean tree":D*12}));let N=[e(n,{id:`${r}-grid-status`,operation:`GPUPointCloudVoxelCentroids`,invocationCount:1,bindings:[{name:`parameters`,view:l,type:`f32`,access:`read`},{name:`complete`,view:C,type:`u32`,access:`read_write`}],declarations:`${p({inputs:{parameters:l},outputs:{complete:C}})}
${E(d)}`,body:`writeComplete(0u, u32(validVoxelGrid()));`})];if(!T)return N.push(...f(n,{id:`${r}-empty`,length:a,inputs:{},outputs:w,body:`writeCounts(index, 0u);
writeCentroids(index, vec3f(0.0));
writeRepresentatives(index, 0xffffffffu);`})),N;let P=t(n,`${r}-internal-keys`,`uint32`,T),F=t(n,`${r}-internal-source-rows`,`uint32`,T),I=t(n,`${r}-internal-sorted-keys`,`uint32`,T),L=t(n,`${r}-internal-sorted-rows`,`uint32`,T),R=t(n,`${r}-internal-segment-offsets`,`uint32`,a+1),z=t(n,`${r}-internal-mean-tree`,`float32x3`,D);N.push(...f(n,{id:`${r}-bin`,length:T,inputs:{positions:o,parameters:l,complete:C,...c?{mask:c}:{}},outputs:{keys:P,sourceRows:F},declarations:O(d),body:`writeSourceRows(index, index);
var key = ${a}u;
if (readComplete(0u) != 0u${c?` && readMask(index) != 0u`:``}) {
  key = getVoxelKey(readPositions(index));
}
writeKeys(index, key);`})),N.push(...new g({id:`${r}-sort`,keys:P,values:F,outputKeys:I,outputValues:L,keyBits:y(a)}).getCommandNodes(n)),N.push(v(n,{id:`${r}-segment-offsets`,operation:`GPUPointCloudVoxelCentroids`,segmentCount:a,sortedKeys:I,segmentOffsets:R})),N.push(...f(n,{id:`${r}-leaves`,length:T,inputs:{positions:o,sortedRows:L,sortedKeys:I},outputs:{meanTree:z},body:`var point = vec3f(0.0);
if (readSortedKeys(index) < ${a}u) { point = readPositions(readSortedRows(index)); }
writeMeanTree(index, point);`}));let B=0,V=T;for(let e=1;e<M;e++){let t=B+V,i=Math.floor(V/2),a=2**(e-1);N.push(...f(n,{id:`${r}-tree-level-${e}`,length:i,inputs:{},outputs:{meanTree:z},declarations:k,body:`let child = ${B}u + 2u * index;
let mean = mergeVoxelMeans(readMeanTree(child), readMeanTree(child + 1u), ${a}u, ${a}u);
writeMeanTree(${t}u + index, mean);`})),B=t,V=i}return N.push(...f(n,{id:`${r}-publish`,length:a,inputs:{segmentOffsets:R,sortedRows:L,meanTree:z},outputs:w,declarations:k,body:A(T,M)})),N}var N=`gpu-pointcloud-voxel-centroids`,P=2**-126;function F(e){let t=n(e,[`origin`,`voxelSize`]),r=t.origin===void 0?[0,0,0]:t.origin;i(N,Array.isArray(r)&&r.length===3,`origin must have exactly three coordinates`);let a=[r[0],r[1],r[2]].map(e=>typeof e==`number`?Math.fround(e):NaN);i(N,a.every(Number.isFinite),`origin coordinates must be finite in float32`);let o=typeof t.voxelSize==`number`?Math.fround(t.voxelSize):NaN;return i(N,Number.isFinite(o)&&o>=P,`voxelSize must be a positive normal finite float32`),Float32Array.of(...a,o)}var I=2**24,L={required:!0,viewType:`data`,formats:[`uint32`]},R={required:!0,viewType:`data`,formats:[`float32x3`]},z=class{id;estimatedCommandNodeCount;spatialContext;props;voxelCount;constructor(e){let t=n(e,[`id`,`positions`,`mask`,`parameters`,`gridSize`,`spatialContext`,`output`]);this.id=t.id??`gpu-pointcloud-voxel-centroids`,i(this.id,Array.isArray(t.gridSize)&&t.gridSize.length===3,`gridSize must have exactly three dimensions`);let u=Object.freeze([t.gridSize[0],t.gridSize[1],t.gridSize[2]]);u.forEach((e,t)=>c(this.id,`gridSize[${t}]`,e,1,m)),this.voxelCount=u[0]*u[1]*u[2],s(this.id,`gridSize voxel count`,this.voxelCount,h),this.spatialContext=a(this.id,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),i(this.id,!!t.output,`output must be given`);let f=n(t.output,[`counts`,`centroids`,`representatives`,`status`]);i(this.id,!!f.status,`output.status must be given`);let p=r(this.id,f.status,[`complete`]),g={positions:t.positions,mask:t.mask,parameters:t.parameters},_={"output.counts":f.counts,"output.centroids":f.centroids,"output.representatives":f.representatives,"output.status.complete":p.complete};d(this.id,g,_,void 0,{positions:R,mask:{...L,required:!1},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"output.counts":L,"output.centroids":R,"output.representatives":L,"output.status.complete":L}),c(this.id,`positions.length`,t.positions.length,0,I),t.mask&&o(this.id,`mask`,t.mask,t.positions.length),o(this.id,`parameters`,t.parameters,4),o(this.id,`output.counts`,f.counts,this.voxelCount),o(this.id,`output.centroids`,f.centroids,this.voxelCount),o(this.id,`output.representatives`,f.representatives,this.voxelCount),o(this.id,`output.status.complete`,p.complete,1),this.props=Object.freeze({...t,gridSize:u,spatialContext:this.spatialContext,output:Object.freeze({...f,status:p})}),this.estimatedCommandNodeCount=t.positions.length?516+j(t.positions.length).levelCount:2,l(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){return M(e,this.id,this.props,this.voxelCount)}},B=300,V=C({parameters:T,caption:`Synthetic XYZ returns in plan view. Brighter centroids represent more returns.`,createInputs({random:e,world:t}){let n=new Float32Array(B*3),r=new Float32Array(B*2),i=new Uint32Array(B).fill(1);for(let i=0;i<B;i++){let a=.09+.82*e(),o=i%3==0,s=a*t.width,c=(o?.68:.33)+.12*Math.sin(a*2*Math.PI)+(e()-.5)*.15,l=(o?.12:.02)+.09*e();n.set([s,c,l],i*3),r.set([s,c],i*2)}return i[0]=0,n[5]=0,{positions:n,plan:r,mask:i,gridSize:[Math.ceil((t.width+.22)/.06),17,4]}},build(t,{positions:n,plan:r,mask:i,gridSize:a}){let o=a[0]*a[1]*a[2],s=t.allocate(`parameters`,`float32`,4),c=t.allocate(`counts`,`uint32`,o),l=t.allocate(`centroids`,`float32x3`,o),u=t.allocate(`representatives`,`uint32`,o),d=t.allocate(`complete`,`uint32`,1);t.graph.add(new z({positions:t.upload(`positions`,`float32x3`,n).view,mask:t.upload(`mask`,`uint32`,i).view,parameters:s.view,gridSize:a,output:{counts:c.view,centroids:l.view,representatives:u.view,status:{complete:d.view}}}));let f=t.allocate(`projected`,`float32x2`,o),p=t.allocate(`populations`,`float32`,o);return t.graph.add({getCommandNodes:t=>[e(t,{id:`display-voxel-centroids`,operation:`VoxelCentroidRunDisplay`,invocationCount:o,bindings:[{name:`counts`,view:c.view,type:`u32`,access:`read`},{name:`centroids`,view:l.view,type:`f32`,access:`read`},{name:`projected`,view:f.view,type:`f32`,access:`read_write`},{name:`populations`,view:p.view,type:`f32`,access:`read_write`}],body:`let population = counts[countsOffset + index];
let centroidStart = centroidsOffset + 3u * index;
let projectedStart = projectedOffset + 2u * index;
projected[projectedStart] = select(-10.0, centroids[centroidStart], population > 0u);
projected[projectedStart + 1u] = select(-10.0, centroids[centroidStart + 1u], population > 0u);
populations[populationsOffset + index] = f32(population);`})]}),{outputs:{plan:t.upload(`plan`,`float32x2`,r),projected:f,populations:p},update:({origin:e,voxelSize:t})=>s.write(F({origin:[e,0,0],voxelSize:t}))}},interaction:w(T,{kind:`pad`,hint:`resize and shift`,x:`voxelSize`,y:`origin`,decorate({voxelSize:e,origin:t},n){let r=t+Math.max(0,Math.floor((n.x-t)/e))*e,i=Math.floor(n.y/e)*e;return{glyphs:[{shape:`box`,minimum:[r,i],maximum:[r+e,i+e]}]}}}),draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.plan,radius:1.5},{layer:`dots`,positions:e.projected,values:e.populations,range:[-1,5],logarithmic:!0,radius:12,sizeByValue:!0}]});export{V as default};