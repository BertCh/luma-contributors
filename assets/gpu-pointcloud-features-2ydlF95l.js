import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{N as n,T as r,_ as i,j as a,v as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as c}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{p as l}from"./wgsl-common-BKrfDSni.js";import{i as u,n as d,t as f}from"./pointcloud-chunk-kernel-nodes-BLEtAgtM.js";import{a as p,o as m,r as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as g}from"./pointcloud-neighbor-capacity-Bw3OWR4O.js";var _=8,v=[`parameters`,`id`,`positions`,`indices`,`counts`,`neighborhoodStatus`,`capacity`,`viewpoint`,`output`],y=[`normals`,`eigenvalues`,`covariance`,`shapes`,`status`],b=class{id;estimatedCommandNodeCount;props;chunkPlan;constructor(c){let l=t(c,v),d=Object.freeze({...l,...l.viewpoint&&{viewpoint:Object.freeze([...l.viewpoint])},...l.output&&{output:t(l.output,y)}});this.id=d.id??`gpu-pointcloud-features`,r(this.id,d,{positions:{required:!0,viewType:`data`,formats:[`float32x3`]},indices:{required:!0,viewType:`either`,formats:[`uint32`]},counts:{required:!0,viewType:`either`,formats:[`uint32`]},neighborhoodStatus:{required:!1,viewType:`either`,formats:[`uint32`]},parameters:{required:!1,viewType:`data`,formats:[`float32`]},"output.normals":{required:!0,viewType:`either`,formats:[`float32x3`]},"output.eigenvalues":{required:!0,viewType:`either`,formats:[`float32x3`]},"output.shapes":{required:!0,viewType:`either`,formats:[`float32x3`]},"output.covariance":{required:!1,viewType:`either`,formats:[`float32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]}}),e(this.id,d.output!==void 0&&d.output!==null,`output must be given`);let p=d.capacity??g(this.id,d.counts.length,d.indices.length);this.props=Object.freeze({...d,capacity:p}),i(this.id,`capacity`,p,1,64),n(this.id,`indices`,d.indices,d.counts.length*p),d.neighborhoodStatus&&n(this.id,`neighborhoodStatus`,d.neighborhoodStatus,d.counts.length),n(this.id,`normals`,d.output.normals,d.counts.length),n(this.id,`eigenvalues`,d.output.eigenvalues,d.counts.length),n(this.id,`shapes`,d.output.shapes,d.counts.length),n(this.id,`status`,d.output.status,d.counts.length),d.output.covariance&&n(this.id,`covariance`,d.output.covariance,d.counts.length*6),d.parameters&&n(this.id,`parameters`,d.parameters,4),d.viewpoint?.forEach((e,t)=>s(this.id,`viewpoint[${t}]`,e)),a(d.positions,[`float32x3`],`${this.id} positions`),d.parameters&&a(d.parameters,[`float32`],`${this.id} parameters`),this.chunkPlan=f(this.id,h(this.id,{counts:d.counts,...d.neighborhoodStatus?{neighborhoodStatus:d.neighborhoodStatus}:{},normals:d.output.normals,eigenvalues:d.output.eigenvalues,shapes:d.output.shapes,status:d.output.status}),{indices:{view:d.indices,stride:p},covariances:{view:d.output.covariance,stride:6}}),u(this.id,this.chunkPlan,[`counts`,`indices`,`neighborhoodStatus`],[`normals`,`eigenvalues`,`shapes`,`status`,`covariances`],{positions:d.positions,parameters:d.parameters},[{inputNames:[`indices`,`counts`],outputNames:[`normals`,`eigenvalues`,`status`,`covariances`],inputs:{positions:d.positions}},{inputNames:[`eigenvalues`,`status`],outputNames:[`shapes`]},...d.neighborhoodStatus?[{inputNames:[`neighborhoodStatus`],outputNames:[`status`]}]:[],...d.parameters?[{inputNames:[`indices`,`counts`],outputNames:[`normals`],inputs:{positions:d.positions,parameters:d.parameters}}]:[]]),this.estimatedCommandNodeCount=((d.parameters?3:2)+ +!!d.neighborhoodStatus)*(1+this.chunkPlan.nonemptyChunkCount),o(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{positions:t,counts:n,capacity:r,viewpoint:i,parameters:a,output:{covariance:o}}=this.props;if(!this.chunkPlan.nonemptyChunkCount)return[];m(e,this.id,this.chunkPlan),p(e,this.id,{positions:t,parameters:a});let s=this.chunkPlan.chunks[0].views,u=d(e,{id:this.id,length:n.length,plan:this.chunkPlan,rowStrides:{indices:r,covariances:6},inputs:{positions:t,indices:s.indices,counts:s.counts},outputs:{normals:s.normals,eigenvalues:s.eigenvalues,status:s.status,...o?{covariances:s.covariances}:{}},declarations:l+c(3),body:`
let count = min(readCounts(index), ${r}u);
var flags = select(0u, 2u, readCounts(index) > ${r}u);
${o?`for (var component = 0u; component < 6u; component++) { writeCovariances(index * 6u + component, 0.0); }`:``}
writeNormals(index, vec3f(0.0)); writeEigenvalues(index, vec3f(0.0)); 
if (count < 3u) { writeStatus(index, flags | 1u); return; }
let origin = readPositions(readIndices(index * ${r}u));
var mean = vec3f(0.0);
for (var slot = 0u; slot < count; slot++) { mean += readPositions(readIndices(index * ${r}u + slot)) - origin; }
mean /= f32(count);
var covariance = mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0));
for (var slot = 0u; slot < count; slot++) {
  let difference = readPositions(readIndices(index * ${r}u + slot)) - origin - mean;
  covariance += mat3x3f(difference * difference.x, difference * difference.y, difference * difference.z) * (1.0 / f32(count));
}
${o?`writeCovariances(index * 6u, covariance[0][0]); writeCovariances(index * 6u + 1u, covariance[0][1]); writeCovariances(index * 6u + 2u, covariance[0][2]); writeCovariances(index * 6u + 3u, covariance[1][1]); writeCovariances(index * 6u + 4u, covariance[1][2]); writeCovariances(index * 6u + 5u, covariance[2][2]);`:``}
// The shared solver consumes a row-major lower triangle and returns ascending eigenpairs.
var matrix: array<f32, 9>;
for (var row = 0u; row < 3u; row++) {
  for (var column = 0u; column < 3u; column++) { matrix[row * 3u + column] = covariance[column][row]; }
}
var vectors: array<f32, 9>;
let decomposition = getSymmetricEigen_3(&matrix, &vectors, 3u, ${_}u, 1e-6);
if (decomposition.status != 0u) { flags |= 4u; }
let values = vec3f(max(decomposition.values[0], 0.0), max(decomposition.values[1], 0.0), max(decomposition.values[2], 0.0));
var normal = safeNormal(vec3f(vectors[0], vectors[3], vectors[6]));
${a?``:i?`if (dot(normal, vec3f(${i.map(Math.fround).join(`,`)}) - (origin+mean)) < 0.0) { normal = -normal; }`:`if (normal.z < 0.0 || (normal.z == 0.0 && normal.y < 0.0) || (normal.z == 0.0 && normal.y == 0.0 && normal.x < 0.0)) { normal = -normal; }`}
let largest = max(max(values.x,values.y),values.z);
let least = min(min(values.x,values.y),values.z);
let middle = values.y;
writeEigenvalues(index, vec3f(largest, middle, least));
if (!(middle > largest * 1e-6) || !(largest > 1e-30)) { flags |= 1u; }
else { writeNormals(index, normal); }
writeStatus(index, flags);`});return u.push(...d(e,{id:`${this.id}-shapes`,length:n.length,plan:this.chunkPlan,inputs:{eigenvalues:s.eigenvalues,status:s.status},outputs:{shapes:s.shapes},body:`var shape = vec3f(0.0);
if ((readStatus(index) & 1u) == 0u) {
  let values = readEigenvalues(index);
  shape = vec3f((values.x-values.y)/values.x, (values.y-values.z)/values.x, values.z/values.x);
}
writeShapes(index, shape);`})),a&&u.push(...d(e,{id:`${this.id}-orient`,length:n.length,plan:this.chunkPlan,rowStrides:{indices:r},inputs:{positions:t,indices:s.indices,counts:s.counts,parameters:a},outputs:{normals:s.normals},body:`var normal = readNormals(index);
if (dot(normal, normal) < 0.5) { return; }
if (readParameters(3u) == 0.0) {
  if (normal.z < 0.0 || (normal.z == 0.0 && normal.y < 0.0) || (normal.z == 0.0 && normal.y == 0.0 && normal.x < 0.0)) { normal = -normal; }
} else {
  let count = min(readCounts(index), ${r}u);
  let origin = readPositions(readIndices(index * ${r}u));
  var mean = vec3f(0.0);
  for (var slot = 0u; slot < count; slot++) { mean += readPositions(readIndices(index * ${r}u + slot)) - origin; }
  mean /= f32(count);
  let viewpoint = vec3f(readParameters(0u), readParameters(1u), readParameters(2u));
  if (dot(normal, viewpoint - (origin + mean)) < 0.0) { normal = -normal; }
}
writeNormals(index, normal);`})),this.props.neighborhoodStatus&&u.push(...d(e,{id:`${this.id}-support`,length:n.length,plan:this.chunkPlan,inputs:{neighborhoodStatus:s.neighborhoodStatus},outputs:{status:s.status},body:`let upstream = readNeighborhoodStatus(index);
var flags = readStatus(index);
if ((upstream & 5u) != 0u) { flags |= 8u; }
if ((upstream & 2u) != 0u) { flags |= 2u; }
writeStatus(index, flags);`})),u}};export{b as t};