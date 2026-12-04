import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{c as n,d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o,s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,N as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as g}from"./gpu-scan-DYqXBYCv.js";import{a as _}from"./wgsl-common-BKrfDSni.js";import{d as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as b,r as x}from"./splat-scene-BBLMb_cA.js";import{a as S}from"./splat-frame-port-TZgT9z1c.js";import{r as C}from"./splat-voxel-grid-BAR_1WPC.js";var w=`
const MESH_CASES = array<vec2u, 256>(
  vec2u(0x00000000u, 0x00000000u),
  vec2u(0x00000380u, 0x10000000u),
  vec2u(0x00000910u, 0x10000000u),
  vec2u(0x00189381u, 0x20000000u),
  vec2u(0x00000a21u, 0x10000000u),
  vec2u(0x00a21380u, 0x20000000u),
  vec2u(0x00920a29u, 0x20000000u),
  vec2u(0x9a8a2382u, 0x30000008u),
  vec2u(0x000002b3u, 0x10000000u),
  vec2u(0x000b82b0u, 0x20000000u),
  vec2u(0x00b32091u, 0x20000000u),
  vec2u(0x89b912b1u, 0x3000000bu),
  vec2u(0x003ab1a3u, 0x20000000u),
  vec2u(0xb8a801a0u, 0x3000000au),
  vec2u(0xab9b3093u, 0x30000009u),
  vec2u(0x00b8aa89u, 0x20000000u),
  vec2u(0x00000874u, 0x10000000u),
  vec2u(0x00437034u, 0x20000000u),
  vec2u(0x00748910u, 0x20000000u),
  vec2u(0x37174914u, 0x30000001u),
  vec2u(0x00748a21u, 0x20000000u),
  vec2u(0x21403743u, 0x3000000au),
  vec2u(0x48209a29u, 0x30000007u),
  vec2u(0x727929a2u, 0x40004973u),
  vec2u(0x002b3748u, 0x20000000u),
  vec2u(0x0242b74bu, 0x30000004u),
  vec2u(0x32748109u, 0x3000000bu),
  vec2u(0xb9b49b74u, 0x40001292u),
  vec2u(0x87ab31a3u, 0x30000004u),
  vec2u(0x01b41ab1u, 0x40004b74u),
  vec2u(0xb9b09874u, 0x400030bau),
  vec2u(0xb99b4b74u, 0x3000000au),
  vec2u(0x00000459u, 0x10000000u),
  vec2u(0x00380459u, 0x20000000u),
  vec2u(0x00051450u, 0x20000000u),
  vec2u(0x13538458u, 0x30000005u),
  vec2u(0x00459a21u, 0x20000000u),
  vec2u(0x94a21803u, 0x30000005u),
  vec2u(0x04245a25u, 0x30000002u),
  vec2u(0x535235a2u, 0x40008434u),
  vec2u(0x00b32459u, 0x20000000u),
  vec2u(0x94b802b0u, 0x30000005u),
  vec2u(0x32510450u, 0x3000000bu),
  vec2u(0x82852512u, 0x4000584bu),
  vec2u(0x5931ab3au, 0x30000004u),
  vec2u(0xa8180594u, 0x4000ab81u),
  vec2u(0xb5b05045u, 0x400030bau),
  vec2u(0x8aa85845u, 0x3000000bu),
  vec2u(0x00975879u, 0x20000000u),
  vec2u(0x75359039u, 0x30000003u),
  vec2u(0x51710870u, 0x30000007u),
  vec2u(0x00753351u, 0x20000000u),
  vec2u(0x1a759879u, 0x30000002u),
  vec2u(0x3505921au, 0x40003750u),
  vec2u(0x58528208u, 0x400025a7u),
  vec2u(0x533525a2u, 0x30000007u),
  vec2u(0xb3987597u, 0x30000002u),
  vec2u(0x29279759u, 0x4000b720u),
  vec2u(0x71810b32u, 0x40007518u),
  vec2u(0x1771b12bu, 0x30000005u),
  vec2u(0x1a758859u, 0x4000b3a3u),
  vec2u(0xb7905075u, 0x50aba010u),
  vec2u(0x5a30b0abu, 0x50757080u),
  vec2u(0x005b75abu, 0x20000000u),
  vec2u(0x0000056au, 0x10000000u),
  vec2u(0x006a5380u, 0x20000000u),
  vec2u(0x006a5109u, 0x20000000u),
  vec2u(0xa5891381u, 0x30000006u),
  vec2u(0x00162561u, 0x20000000u),
  vec2u(0x03621561u, 0x30000008u),
  vec2u(0x20609569u, 0x30000006u),
  vec2u(0x25285895u, 0x40008236u),
  vec2u(0x0056ab32u, 0x20000000u),
  vec2u(0x6a02b80bu, 0x30000005u),
  vec2u(0xa5b32910u, 0x30000006u),
  vec2u(0xb92916a5u, 0x4000b892u),
  vec2u(0x15356b36u, 0x30000003u),
  vec2u(0x505b0b80u, 0x40006b51u),
  vec2u(0x606306b3u, 0x40009505u),
  vec2u(0x9bb96956u, 0x30000008u),
  vec2u(0x008746a5u, 0x20000000u),
  vec2u(0x56374034u, 0x3000000au),
  vec2u(0x486a5091u, 0x30000007u),
  vec2u(0x7179156au, 0x40004973u),
  vec2u(0x74156216u, 0x30000008u),
  vec2u(0x03625521u, 0x40007434u),
  vec2u(0x60509748u, 0x40006205u),
  vec2u(0x23497937u, 0x59626959u),
  vec2u(0x6a4872b3u, 0x30000005u),
  vec2u(0x242746a5u, 0x4000b720u),
  vec2u(0x32874910u, 0x40006a5bu),
  vec2u(0x492b9129u, 0x56a54b7bu),
  vec2u(0x535b3748u, 0x40006b51u),
  vec2u(0x016b5b15u, 0x5b404b7bu),
  vec2u(0x30560950u, 0x574836b6u),
  vec2u(0x74b96956u, 0x40009b79u),
  vec2u(0x00a4694au, 0x20000000u),
  vec2u(0x80a946a4u, 0x30000003u),
  vec2u(0x4606a10au, 0x30000000u),
  vec2u(0x68618138u, 0x4000a164u),
  vec2u(0x62421941u, 0x30000004u),
  vec2u(0x42921803u, 0x40004629u),
  vec2u(0x00624420u, 0x20000000u),
  vec2u(0x24428238u, 0x30000006u),
  vec2u(0x2b46a94au, 0x30000003u),
  vec2u(0x94b82280u, 0x40006a4au),
  vec2u(0x606102b3u, 0x4000a164u),
  vec2u(0x84a16146u, 0x51b8b121u),
  vec2u(0x19639469u, 0x400036b3u),
  vec2u(0x6b0181b8u, 0x51464191u),
  vec2u(0x600636b3u, 0x30000004u),
  vec2u(0x0086b846u, 0x20000000u),
  vec2u(0x98a876a7u, 0x3000000au),
  vec2u(0x907a0370u, 0x4000a76au),
  vec2u(0x717a176au, 0x40000818u),
  vec2u(0x7117a76au, 0x30000003u),
  vec2u(0x81861621u, 0x40007689u),
  vec2u(0x76192962u, 0x59373909u),
  vec2u(0x06607087u, 0x30000002u),
  vec2u(0x00276237u, 0x20000000u),
  vec2u(0x8a86ab32u, 0x40007689u),
  vec2u(0x90b72702u, 0x57a9a767u),
  vec2u(0xa1871081u, 0x5b32a767u),
  vec2u(0x6a71b12bu, 0x40001761u),
  vec2u(0x19768698u, 0x563136b6u),
  vec2u(0x0076b190u, 0x20000000u),
  vec2u(0xb3607087u, 0x400006b0u),
  vec2u(0x000006b7u, 0x10000000u),
  vec2u(0x00000b67u, 0x10000000u),
  vec2u(0x0067b803u, 0x20000000u),
  vec2u(0x0067b910u, 0x20000000u),
  vec2u(0x7b138918u, 0x30000006u),
  vec2u(0x007b621au, 0x20000000u),
  vec2u(0xb6803a21u, 0x30000007u),
  vec2u(0xb69a2092u, 0x30000007u),
  vec2u(0x8a3a27b6u, 0x400089a3u),
  vec2u(0x00726327u, 0x20000000u),
  vec2u(0x26067807u, 0x30000000u),
  vec2u(0x10732672u, 0x30000009u),
  vec2u(0x91681261u, 0x40006788u),
  vec2u(0x3171a67au, 0x30000007u),
  vec2u(0x81a7167au, 0x40008017u),
  vec2u(0xa0a70730u, 0x40007a69u),
  vec2u(0xa88a7a67u, 0x30000009u),
  vec2u(0x0068b486u, 0x20000000u),
  vec2u(0x40603b63u, 0x30000006u),
  vec2u(0x09648b68u, 0x30000001u),
  vec2u(0x39369649u, 0x400063b1u),
  vec2u(0xa28b6486u, 0x30000001u),
  vec2u(0x60b03a21u, 0x4000640bu),
  vec2u(0x20b648b4u, 0x40009a29u),
  vec2u(0x4923a39au, 0x536463b3u),
  vec2u(0x64248328u, 0x30000002u),
  vec2u(0x00264240u, 0x20000000u),
  vec2u(0x42432091u, 0x40008346u),
  vec2u(0x42241491u, 0x30000006u),
  vec2u(0x48168318u, 0x40001a66u),
  vec2u(0x0660a01au, 0x30000004u),
  vec2u(0xa6834364u, 0x539a9303u),
  vec2u(0x004a649au, 0x20000000u),
  vec2u(0x00b67594u, 0x20000000u),
  vec2u(0x7b594380u, 0x30000006u),
  vec2u(0x67045105u, 0x3000000bu),
  vec2u(0x5343867bu, 0x40005134u),
  vec2u(0x6721a459u, 0x3000000bu),
  vec2u(0x80a217b6u, 0x40005943u),
  vec2u(0x24a45b67u, 0x4000204au),
  vec2u(0x23453843u, 0x567b25a5u),
  vec2u(0x45267327u, 0x30000009u),
  vec2u(0x60680459u, 0x40007862u),
  vec2u(0x51673263u, 0x40000450u),
  vec2u(0x12786826u, 0x58515848u),
  vec2u(0x7161a459u, 0x40007316u),
  vec2u(0x01671a61u, 0x54590787u),
  vec2u(0x305a4a04u, 0x5a737a6au),
  vec2u(0x458a7a67u, 0x4000a84au),
  vec2u(0x8b9b6596u, 0x30000009u),
  vec2u(0x50360b63u, 0x40005906u),
  vec2u(0x10b508b0u, 0x4000b655u),
  vec2u(0x355363b6u, 0x30000001u),
  vec2u(0xb9b59a21u, 0x400065b8u),
  vec2u(0x90b603b0u, 0x5a219656u),
  vec2u(0x0865b58bu, 0x552025a5u),
  vec2u(0xa25363b6u, 0x400035a3u),
  vec2u(0x65825985u, 0x40002832u),
  vec2u(0x60069659u, 0x30000002u),
  vec2u(0x65081851u, 0x58262838u),
  vec2u(0x00612651u, 0x20000000u),
  vec2u(0x83a61631u, 0x56989656u),
  vec2u(0x5960a01au, 0x40000650u),
  vec2u(0x00a65830u, 0x20000000u),
  vec2u(0x0000065au, 0x10000000u),
  vec2u(0x00b57a5bu, 0x20000000u),
  vec2u(0x3857ba5bu, 0x30000000u),
  vec2u(0x91ba57b5u, 0x30000000u),
  vec2u(0x897ba57au, 0x40001381u),
  vec2u(0x5717b21bu, 0x30000001u),
  vec2u(0x71721380u, 0x4000b275u),
  vec2u(0x09729579u, 0x40007b22u),
  vec2u(0x95b27257u, 0x52898232u),
  vec2u(0x73532a52u, 0x30000005u),
  vec2u(0x78258028u, 0x400052a5u),
  vec2u(0x353a5109u, 0x40002a37u),
  vec2u(0x78129289u, 0x525752a2u),
  vec2u(0x00573531u, 0x20000000u),
  vec2u(0x71170780u, 0x30000005u),
  vec2u(0x35539309u, 0x30000007u),
  vec2u(0x00795789u, 0x20000000u),
  vec2u(0xba8a5485u, 0x30000008u),
  vec2u(0xa50b5405u, 0x400003bbu),
  vec2u(0xa8a48910u, 0x400054abu),
  vec2u(0x3b54a4bau, 0x54131494u),
  vec2u(0xb2582152u, 0x40008548u),
  vec2u(0x543b0b40u, 0x5b151b2bu),
  vec2u(0xb2950520u, 0x558b8545u),
  vec2u(0x003b2549u, 0x20000000u),
  vec2u(0x43253a52u, 0x40004835u),
  vec2u(0x244252a5u, 0x30000000u),
  vec2u(0x83a532a3u, 0x59108545u),
  vec2u(0x914252a5u, 0x40002492u),
  vec2u(0x53358548u, 0x30000001u),
  vec2u(0x00501540u, 0x20000000u),
  vec2u(0x09358548u, 0x40005305u),
  vec2u(0x00000549u, 0x10000000u),
  vec2u(0xa9b947b4u, 0x3000000bu),
  vec2u(0xb9794380u, 0x4000ba97u),
  vec2u(0x414b1ba1u, 0x4000b470u),
  vec2u(0xa1843413u, 0x54bab474u),
  vec2u(0x294b97b4u, 0x4000219bu),
  vec2u(0x197b9479u, 0x53801b2bu),
  vec2u(0x4224b47bu, 0x30000000u),
  vec2u(0x3824b47bu, 0x40004234u),
  vec2u(0x32972a92u, 0x40009477u),
  vec2u(0x2a4797a9u, 0x57020787u),
  vec2u(0x472a3a73u, 0x5a040a1au),
  vec2u(0x004782a1u, 0x20000000u),
  vec2u(0x17714194u, 0x30000003u),
  vec2u(0x80714194u, 0x40001781u),
  vec2u(0x00347304u, 0x20000000u),
  vec2u(0x00000784u, 0x10000000u),
  vec2u(0x008ba8a9u, 0x20000000u),
  vec2u(0x9bb93903u, 0x3000000au),
  vec2u(0xa88a0a10u, 0x3000000bu),
  vec2u(0x00a3ba13u, 0x20000000u),
  vec2u(0xb99b1b21u, 0x30000008u),
  vec2u(0x21b93903u, 0x40009b29u),
  vec2u(0x00b08b20u, 0x20000000u),
  vec2u(0x00000b23u, 0x10000000u),
  vec2u(0x8aa82832u, 0x30000009u),
  vec2u(0x002902a9u, 0x20000000u),
  vec2u(0x10a82832u, 0x40008a18u),
  vec2u(0x000002a1u, 0x10000000u),
  vec2u(0x00819831u, 0x20000000u),
  vec2u(0x00000190u, 0x10000000u),
  vec2u(0x00000830u, 0x10000000u),
  vec2u(0x00000000u, 0x00000000u)
);
`,T=`GPUSplatToMesh`,E=8,D=5,O=`fn getMeshFieldKey(value: f32) -> u32 {
  // Treat +0 and -0 as equal while preserving the ordering of subnormal values.
  if ((bitcast<u32>(value) & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return getOrderedKey(value);
}`,k=`fn getMeshOrigin() -> vec3f {
  return vec3f(settings[settingsOffset], settings[settingsOffset + 1u], settings[settingsOffset + 2u]);
}`,A=`let isoValue = settings[settingsOffset + 4u];
let minimumWeight = settings[settingsOffset + 5u];
let cellSize = settings[settingsOffset + 3u];
let cellSizeWord = bitcast<u32>(cellSize);
// 2^-126 is the smallest normal float32 cell size accepted by the voxel grid.
if (!isSplatFinite(isoValue) || !isSplatFinite(minimumWeight) ||
    getMeshFieldKey(minimumWeight) < 0x80000000u ||
    cellSizeWord < 0x00800000u || cellSizeWord >= 0x7f800000u) { return; }
let origin = getMeshOrigin();
let displacement = (vec3f(getMeshVoxelDimensions()) - vec3f(0.5)) * cellSize;
let lastCentre = origin + displacement;
if (!isSplatFinite(origin.x) || !isSplatFinite(origin.y) || !isSplatFinite(origin.z) ||
    !isSplatFinite(displacement.x) || !isSplatFinite(displacement.y) || !isSplatFinite(displacement.z) ||
    !isSplatFinite(lastCentre.x) || !isSplatFinite(lastCentre.y) || !isSplatFinite(lastCentre.z)) { return; }`,j=`
const MESH_CORNERS = array<vec3u, ${E}>(
  vec3u(0u, 0u, 0u), vec3u(1u, 0u, 0u), vec3u(1u, 1u, 0u), vec3u(0u, 1u, 0u),
  vec3u(0u, 0u, 1u), vec3u(1u, 0u, 1u), vec3u(1u, 1u, 1u), vec3u(0u, 1u, 1u)
);
`,M=`
// The first corner is always lexicographically lower along the changing axis, so adjacent
// extraction cells interpolate any shared edge with identical endpoints and arithmetic.
const MESH_EDGES = array<vec2u, 12>(
  vec2u(0u, 1u), vec2u(1u, 2u), vec2u(3u, 2u), vec2u(0u, 3u),
  vec2u(4u, 5u), vec2u(5u, 6u), vec2u(7u, 6u), vec2u(4u, 7u),
  vec2u(0u, 4u), vec2u(1u, 5u), vec2u(2u, 6u), vec2u(3u, 7u)
);
fn getMeshEdgeCorners(caseRow: vec2u, entry: u32) -> vec2u {
  let word = caseRow[entry >> 3u];
  let edge = (word >> ((entry & 7u) * 4u)) & 15u;
  return MESH_EDGES[edge];
}
`,N=`
// Decode and shift subnormal or huge inputs by a shared power before differencing. All
// significands are exactly representable. The largest scaled magnitude is below 2.
fn getMeshScaledValue(value: f32, sharedExponent: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x007fffffu) | select(0u, 0x00800000u, exponent != 0u);
  let magnitude = ldexp(f32(significand), i32(max(exponent, 1u)) - sharedExponent - 23);
  return select(magnitude, -magnitude, (bits & 0x80000000u) != 0u);
}
struct MeshEdgeInterpolation {
  fraction: f32,
  fromSecond: bool,
}
fn getMeshEdgeInterpolation(first: f32, second: f32, isovalue: f32) -> MeshEdgeInterpolation {
  let isoKey = getMeshFieldKey(isovalue);
  if (getMeshFieldKey(first) == isoKey) { return MeshEdgeInterpolation(0.0, false); }
  if (getMeshFieldKey(second) == isoKey) { return MeshEdgeInterpolation(0.0, true); }
  var span = abs(second - first);
  var firstDistance = abs(isovalue - first);
  var secondDistance = abs(second - isovalue);
  if (!isSplatFinite(span) || span < 0x1p-126f || span > 0x1p+126f ||
      min(firstDistance, secondDistance) < 0x1p-126f) {
    let magnitudes = bitcast<vec2u>(vec2f(first, second)) & vec2u(0x7fffffffu);
    let sharedExponent = i32(max(max(magnitudes.x, magnitudes.y) >> 23u, 1u));
    let scaledFirst = getMeshScaledValue(first, sharedExponent);
    let scaledSecond = getMeshScaledValue(second, sharedExponent);
    let scaledIso = getMeshScaledValue(isovalue, sharedExponent);
    span = abs(scaledSecond - scaledFirst);
    firstDistance = abs(scaledIso - scaledFirst);
    secondDistance = abs(scaledSecond - scaledIso);
  }
  if (span < 0x1p-126f) { return MeshEdgeInterpolation(0.5, false); }
  // Measure from the nearer endpoint to retain a small displacement. Ties use the first
  // endpoint in canonical lattice order, independent of which cell owns the edge.
  return MeshEdgeInterpolation(min(0.5, min(firstDistance, secondDistance) / span),
    secondDistance < firstDistance);
}
`,P=`
fn getMeshDerivative(location: vec3u, axis: u32, centre: f32, minimumWeight: f32) -> f32 {
  var lower = location;
  var upper = location;
  lower[axis] = max(lower[axis], 1u) - 1u;
  upper[axis] = min(upper[axis] + 1u, getMeshVoxelDimensions()[axis] - 1u);
  let lowerIndex = getMeshVoxelIndex(lower);
  let upperIndex = getMeshVoxelIndex(upper);
  let lowerValue = field[fieldOffset + lowerIndex];
  let upperValue = field[fieldOffset + upperIndex];
  let hasLower = lower[axis] != location[axis] && isMeshUsable(lowerIndex, lowerValue, minimumWeight);
  let hasUpper = upper[axis] != location[axis] && isMeshUsable(upperIndex, upperValue, minimumWeight);
  // The common extra factor of 1/2 prevents overflow at float32 extremes. The grid is cubic,
  // so the common 1/cellSize factor can also be omitted when the gradient is normalized.
  if (hasLower && hasUpper) { return 0.25 * upperValue - 0.25 * lowerValue; }
  if (hasLower) { return 0.5 * centre - 0.5 * lowerValue; }
  if (hasUpper) { return 0.5 * upperValue - 0.5 * centre; }
  return 0.0;
}
fn getMeshGradient(location: vec3u, value: f32, minimumWeight: f32) -> vec3f {
  return vec3f(
    getMeshDerivative(location, 0u, value, minimumWeight),
    getMeshDerivative(location, 1u, value, minimumWeight),
    getMeshDerivative(location, 2u, value, minimumWeight)
  );
}
fn getMeshUnitVector(direction: vec3f, fallback: vec3f) -> vec3f {
  // Rescale by an exponent to avoid reciprocal overflow or flush-to-zero at either extreme.
  let magnitudes = bitcast<vec3u>(direction) & vec3u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), magnitudes.z);
  if (largest == 0u || largest >= 0x7f800000u) { return fallback; }
  let sharedExponent = i32(max(largest >> 23u, 1u));
  let scaled = vec3f(
    getMeshScaledValue(direction.x, sharedExponent),
    getMeshScaledValue(direction.y, sharedExponent),
    getMeshScaledValue(direction.z, sharedExponent)
  );
  return scaled * inverseSqrt(dot(scaled, scaled));
}
`;function F(e,t){let{id:n,extractionCellCount:i,capacity:a}=t;if(i===0)return z(e,t);let{parameters:o,nodes:c}=s(e,`${n}-parameter-view`,t.parameters??t.initialValues),l=r(e,`${n}-case-indices`,`uint32`,i),u=r(e,`${n}-triangle-counts`,`uint32`,i),d=r(e,`${n}-triangle-prefix`,`uint32`,i),f={...t,parameters:o,meshCases:l,triangleCounts:u,trianglePrefix:d};return c.push(L(e,f),...new g({id:`${n}-scan`,input:u,output:d,mode:`inclusive`}).getCommandNodes(e)),a>0&&c.push(R(e,f)),c.push(...z(e,{...t,trianglePrefix:d})),c}function I({dimensions:e,field:t,weights:n,parameters:r}){let[i,a,o]=e;return{bindings:[v(`field`,t),v(`settings`,r),...n?[v(`weights`,n)]:[]],constants:{VOXEL_COLUMNS:i,VOXEL_ROWS:a,VOXEL_LAYERS:o},declarations:`
override VOXEL_COLUMNS: u32;
override VOXEL_ROWS: u32;
override VOXEL_LAYERS: u32;
${b}
${_}
${w}
${j}
fn getMeshVoxelDimensions() -> vec3u {
  return vec3u(VOXEL_COLUMNS, VOXEL_ROWS, VOXEL_LAYERS);
}
fn getMeshCellLocation(index: u32) -> vec3u {
  let columns = VOXEL_COLUMNS - 1u;
  let rows = VOXEL_ROWS - 1u;
  return vec3u(index % columns, index / columns % rows, index / (columns * rows));
}
fn getMeshVoxelIndex(location: vec3u) -> u32 {
  return location.x + VOXEL_COLUMNS * (location.y + VOXEL_ROWS * location.z);
}
${O}
fn isMeshUsable(sampleIndex: u32, value: f32, minimumWeight: f32) -> bool {
  ${n?`let weight = weights[weightsOffset + sampleIndex];
  return isSplatFinite(value) && isSplatFinite(weight)
    && getMeshFieldKey(weight) > getMeshFieldKey(minimumWeight);`:`return isSplatFinite(value);`}
}
${k}
`}}function L(e,t){let{id:n,extractionCellCount:r,meshCases:i,triangleCounts:a}=t,o=I(t);return y(e,{...o,id:`${n}-classify`,operation:T,variant:`marching-cubes-classify`,bindings:[...o.bindings,v(`meshCases`,i,`read_write`),v(`triangleCounts`,a,`read_write`)],invocationCount:r,body:`
meshCases[meshCasesOffset + index] = 0u;
triangleCounts[triangleCountsOffset + index] = 0u;
${A}

let cell = getMeshCellLocation(index);
let isoKey = getMeshFieldKey(isoValue);
var caseIndex = 0u;
for (var corner = 0u; corner < ${E}u; corner++) {
  let sampleIndex = getMeshVoxelIndex(cell + MESH_CORNERS[corner]);
  let value = field[fieldOffset + sampleIndex];
  if (!isMeshUsable(sampleIndex, value, minimumWeight)) { return; }
  caseIndex |= select(0u, 1u << corner, getMeshFieldKey(value) < isoKey);
}
meshCases[meshCasesOffset + index] = caseIndex;
triangleCounts[triangleCountsOffset + index] = MESH_CASES[caseIndex].y >> 28u;
`})}function R(e,t){let{id:n,extractionCellCount:r,capacity:i,orientation:a,meshCases:o,trianglePrefix:s,output:c}=t,l=I(t),{normals:u,extractionCellIndices:d}=c,f=a===`increasing`;return y(e,{...l,id:`${n}-emit`,operation:T,variant:`marching-cubes-emit`,bindings:[...l.bindings,v(`meshCases`,o),v(`trianglePrefix`,s),v(`positions`,c.positions,`read_write`),...u?[v(`normals`,u,`read_write`)]:[],...d?[v(`extractionCellIndices`,d,`read_write`)]:[]],constants:{...l.constants,TRIANGLE_CAPACITY:i},declarations:`
${l.declarations}
override TRIANGLE_CAPACITY: u32;
${M}
${N}
${u?P:``}
struct MeshVertex {
  corner: vec3u,
  displacement: vec3f,
  ${u?`gradient: vec3f, crossingDirection: vec3f,`:``}
}
${u?`fn getMeshVertexDelta(first: MeshVertex, second: MeshVertex) -> vec3f {
  return (vec3f(second.corner) - vec3f(first.corner)) + (second.displacement - first.displacement);
}`:``}
fn getMeshVertex(cell: vec3u, corners: vec2u, isovalue: f32, minimumWeight: f32) -> MeshVertex {
  let first = MESH_CORNERS[corners.x];
  let second = MESH_CORNERS[corners.y];
  let firstValue = field[fieldOffset + getMeshVoxelIndex(cell + first)];
  let secondValue = field[fieldOffset + getMeshVoxelIndex(cell + second)];
  let interpolation = getMeshEdgeInterpolation(firstValue, secondValue, isovalue);
  let axis = vec3f(second - first);
  let corner = select(first, second, interpolation.fromSecond);
  let displacement = interpolation.fraction * select(axis, -axis, interpolation.fromSecond);
  ${u?`
  let firstGradient = getMeshGradient(cell + first, firstValue, minimumWeight);
  let secondGradient = getMeshGradient(cell + second, secondValue, minimumWeight);
  let direction = ${f?`1.0`:`-1.0`};
  let crossingDirection = select(-axis, axis, getMeshFieldKey(firstValue) < getMeshFieldKey(secondValue));
  let nearGradient = select(firstGradient, secondGradient, interpolation.fromSecond);
  let farGradient = select(secondGradient, firstGradient, interpolation.fromSecond);
  return MeshVertex(corner, displacement,
    direction * ((1.0 - interpolation.fraction) * nearGradient + interpolation.fraction * farGradient),
    direction * crossingDirection);`:`return MeshVertex(corner, displacement);`}
}
fn writeMeshVertex(row: u32, vertex: MeshVertex, cell: vec3u${u?`, faceNormal: vec3f`:``}) {
  let origin = getMeshOrigin();
  let cellSize = settings[settingsOffset + 3u];
  let endpoint = fma(vec3f(cell + vertex.corner) + vec3f(0.5), vec3f(cellSize), origin);
  let position = fma(vertex.displacement, vec3f(cellSize), endpoint);
  let word = positionsOffset + row * 3u;
  positions[word] = position.x;
  positions[word + 1u] = position.y;
  positions[word + 2u] = position.z;
  ${u?`
  let fallback = select(vertex.crossingDirection, faceNormal, any(faceNormal != vec3f(0.0)));
  let gradientNormal = getMeshUnitVector(vertex.gradient, fallback);
  let normal = select(gradientNormal, faceNormal, dot(gradientNormal, faceNormal) < 0.0);
  let normalWord = normalsOffset + row * 3u;
  normals[normalWord] = normal.x;
  normals[normalWord + 1u] = normal.y;
  normals[normalWord + 2u] = normal.z;`:``}
}
`,invocationCount:r,body:`
let caseRow = MESH_CASES[meshCases[meshCasesOffset + index]];
let triangleCount = caseRow.y >> 28u;
if (triangleCount == 0u) { return; }
let firstTriangle = trianglePrefix[trianglePrefixOffset + index] - triangleCount;
if (firstTriangle >= TRIANGLE_CAPACITY) { return; }
let writtenCount = min(triangleCount, TRIANGLE_CAPACITY - firstTriangle);
let cell = getMeshCellLocation(index);
let isoValue = settings[settingsOffset + 4u];
let minimumWeight = settings[settingsOffset + 5u];
for (var triangle = 0u; triangle < ${D}u; triangle++) {
  if (triangle >= writtenCount) { break; }
  let entry = triangle * 3u;
  let first = getMeshVertex(cell, getMeshEdgeCorners(caseRow, entry), isoValue, minimumWeight);
  let second = getMeshVertex(cell, getMeshEdgeCorners(caseRow, entry + ${f?`2u`:`1u`}), isoValue, minimumWeight);
  let third = getMeshVertex(cell, getMeshEdgeCorners(caseRow, entry + ${f?`1u`:`2u`}), isoValue, minimumWeight);
  ${u?`let faceNormal = getMeshUnitVector(
    cross(getMeshVertexDelta(first, second), getMeshVertexDelta(first, third)),
    vec3f(0.0)
  );`:``}
  let outputTriangle = firstTriangle + triangle;
  let firstVertex = outputTriangle * 3u;
  writeMeshVertex(firstVertex, first, cell${u?`, faceNormal`:``});
  writeMeshVertex(firstVertex + 1u, second, cell${u?`, faceNormal`:``});
  writeMeshVertex(firstVertex + 2u, third, cell${u?`, faceNormal`:``});
  ${d?`extractionCellIndices[extractionCellIndicesOffset + outputTriangle] = index;`:``}
}
`})}function z(e,{id:t,dimensions:n,extractionCellCount:r,capacity:i,fieldStatus:a,parameters:o,output:{status:{count:s,requiredCount:c,overflow:l,candidateOverflow:u,approximation:d,unresolvedCount:f,precisionCullCount:p,complete:m}},trianglePrefix:h}){let g=[y(e,{id:`${t}-status`,operation:T,variant:`marching-cubes-status`,bindings:[...h?[v(`trianglePrefix`,h)]:[],v(`count`,s,`read_write`),v(`requiredCount`,c,`read_write`),v(`overflow`,l,`read_write`)],invocationCount:1,declarations:`override TRIANGLE_CAPACITY: u32;${h?`
override LAST_CELL: u32;`:``}`,constants:{TRIANGLE_CAPACITY:i,...h?{LAST_CELL:r-1}:{}},body:`
let required = ${h?`trianglePrefix[trianglePrefixOffset + LAST_CELL]`:`0u`};
requiredCount[requiredCountOffset] = required;
count[countOffset] = min(required, TRIANGLE_CAPACITY);
overflow[overflowOffset] = select(0u, 1u, required > TRIANGLE_CAPACITY);
`})],x=[[`fieldOverflow`,a?.overflow],[`fieldCandidateOverflow`,a?.candidateOverflow]].flatMap(([e,t])=>t?[v(e,t)]:[]),S=a?.unresolvedCount&&v(`fieldUnresolvedCount`,a.unresolvedCount),C=e=>`${e.name}[${e.name}Offset]`,w=x.map(e=>`${C(e)} != 0u`);if(u||d||f){let n=a?.approximation&&v(`fieldApproximation`,a.approximation);g.push(y(e,{id:`${t}-field-loss`,operation:T,bindings:[...x,...n?[n]:[],...S?[S]:[],...u?[v(`meshCandidateOverflow`,u,`read_write`)]:[],...d?[v(`approximation`,d,`read_write`)]:[],...f?[v(`unresolvedCount`,f,`read_write`)]:[]],invocationCount:1,body:[u&&`meshCandidateOverflow[meshCandidateOverflowOffset] = select(0u, 1u, ${w.join(` || `)||`false`});`,d&&`approximation[approximationOffset] = ${n?`select(0u, 1u, ${C(n)} != 0u)`:`0u`};`,f&&`unresolvedCount[unresolvedCountOffset] = ${S?C(S):`0u`};`].filter(Boolean).join(`
`)}))}let E=a?.precisionCullCount,D=E&&v(`fieldPrecisionCullCount`,E);if(p&&g.push(y(e,{id:`${t}-projection-precision`,operation:T,invocationCount:1,bindings:[...D?[D]:[],v(`precisionCullCount`,p,`read_write`)],body:`precisionCullCount[precisionCullCountOffset] = ${D?C(D):`0u`};`})),!m)return g;let j=a?.complete&&v(`fieldComplete`,a.complete),M=r>0?o:void 0,[N,P,F]=n,I=[...w,...S?[`${C(S)} != 0u`]:[],...D?[`${C(D)} != 0u`]:[],...j?[`${C(j)} == 0u`]:[],...h?[`trianglePrefix[trianglePrefixOffset + LAST_CELL] > TRIANGLE_CAPACITY`]:[]];return g.push(y(e,{id:`${t}-complete`,operation:T,bindings:[...x,...S?[S]:[],...j?[j]:[],...D?[D]:[],...h?[v(`trianglePrefix`,h)]:[],...M?[v(`settings`,M)]:[],v(`complete`,m,`read_write`)],invocationCount:1,constants:h?{LAST_CELL:r-1,TRIANGLE_CAPACITY:i}:void 0,declarations:`
${h?`override LAST_CELL: u32;
override TRIANGLE_CAPACITY: u32;`:``}
${M?`
${b}
${_}
${O}
${k}
fn getMeshVoxelDimensions() -> vec3u { return vec3u(${N}u, ${P}u, ${F}u); }
`:``}`,body:`
complete[completeOffset] = 0u;
${M?A:``}
complete[completeOffset] = select(1u, 0u, ${I.join(` || `)||`false`});
`})),g}var B=`gpu-splat-to-mesh`,V=3,H=[`count`,`requiredCount`,`overflow`],U=[`candidateOverflow`,`approximation`,`unresolvedCount`,`precisionCullCount`],W=[...H,...U,`complete`],G=[`overflow`,`candidateOverflow`,`approximation`,`unresolvedCount`,`precisionCullCount`,`complete`],K=3728270;function q(e,t){return C(B,t),J(B,e,t)}function J(t,{isovalue:n=0,minimumWeight:r=0},{origin:i,cellSize:a,dimensions:o}){h(t,`isovalue`,n),h(t,`minimumWeight`,r,0);for(let[n,r]of o.entries()){let o=Math.fround((r-.5)*Math.fround(a)),s=Math.fround(Math.fround(i[n])+o);e(t,Number.isFinite(o)&&Number.isFinite(s),`grid.origin[${n}] and grid.cellSize must give finite float32 voxel centres`)}return new Float32Array([...i,a,n,r])}var Y=class{id;spatialContext;estimatedCommandNodeCount;dimensions;extractionCellCount;capacity;orientation;field;fieldStatus;weights;parameters;initialValues;output;ownershipViews;bindingViews;constructor(r){let{id:a=B,grid:s,spatialContext:c,orientation:l=`decreasing`,isovalue:h,minimumWeight:g,field:_,fieldStatus:v,weights:y,parameters:b,output:w}=i(r,[`id`,`grid`,`spatialContext`,`orientation`,`isovalue`,`minimumWeight`,`field`,`fieldStatus`,`weights`,`parameters`,`output`]);this.id=a,this.spatialContext=n(t(a,c,{coordinateSpaces:[`planar`],metrics:[`native`]})),e(a,l===`decreasing`||l===`increasing`,`orientation must be 'decreasing' or 'increasing'`),this.orientation=l,e(a,s!=null,`grid must be given`);let T=i(s,[`origin`,`cellSize`,`dimensions`]),E={...T,origin:T.origin&&[...T.origin],dimensions:T.dimensions&&[...T.dimensions]},D=C(a,E);this.dimensions=E.dimensions;let[O,k,A]=this.dimensions;this.extractionCellCount=(O-1)*(k-1)*(A-1),this.initialValues=J(a,{isovalue:h,minimumWeight:g},E),e(a,_!=null,`field must be given`),f(_,[`float32`],`${a} field`),u(a,`field`,_,D),y!==void 0&&(f(y,[`float32`],`${a} weights`),u(a,`weights`,y,D)),b!==void 0&&(f(b,[`float32`],`${a} parameters`),u(a,`parameters`,b,6)),this.field=_;let j=S(a,`fieldStatus`,v,G);this.fieldStatus=j,this.weights=y,this.parameters=b,e(a,w!=null,`output must be given`);let{positions:M,normals:N,extractionCellIndices:P,status:F}=i(w,[`positions`,`normals`,`extractionCellIndices`,`status`]);e(a,M!=null,`output.positions must be given`),f(M,[`float32x3`],`${a} output.positions`),this.capacity=M.length/V,d(a,`output.positions.length / 3 (triangle capacity)`,this.capacity,0,K,`GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES`),N!==void 0&&(f(N,[`float32x3`],`${a} output.normals`),u(a,`output.normals`,N,M.length)),P!==void 0&&(f(P,[`uint32`],`${a} output.extractionCellIndices`),u(a,`output.extractionCellIndices`,P,this.capacity)),x(a,F,W);let I=i(F,W),L={count:!0,requiredCount:!0,overflow:!0,candidateOverflow:j.overflow||j.candidateOverflow,approximation:j.approximation,unresolvedCount:j.unresolvedCount,precisionCullCount:j.precisionCullCount,complete:j.complete};for(let t of W){let n=I[t];(n!==void 0||L[t])&&(e(a,n!=null,`output.status.${t} must be given`),f(n,[`uint32`],`${a} output.status.${t}`),u(a,`output.status.${t}`,n,1))}this.output={positions:M,normals:N,extractionCellIndices:P,status:I};let R={"output.positions":M,"output.normals":N,"output.extractionCellIndices":P},z=Object.fromEntries(W.map(e=>[`output.status.${e}`,I[e]])),H=Object.fromEntries(G.map(e=>[`fieldStatus.${e}`,j[e]])),U=Object.fromEntries(Object.entries(j).map(([e,t])=>[`fieldStatus.${e}`,t])),q={...R,...z},Y={field:_,weights:y,parameters:b};m(a,q,{...Y,...U}),o(a,q,{separateDispatches:!0}),o(a,z);let X=this.extractionCellCount>0;X&&this.capacity>0&&o(a,R),this.ownershipViews=Object.values({...Y,...U,...q}),this.bindingViews={...z,...H,...X?Y:{},...X&&this.capacity>0?R:{}},this.estimatedCommandNodeCount=1+Number(!!(I.candidateOverflow||I.approximation||I.unresolvedCount))+Number(I.precisionCullCount!==void 0)+Number(I.complete!==void 0)+(X?8+Number(!b)+Number(this.capacity>0):0),p(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,extractionCellCount:n,dimensions:r,orientation:i,weights:o,field:s,fieldStatus:u,parameters:f,initialValues:p,capacity:m,output:h}=this;if(l(t,e,this.ownershipViews),a(e,t,this.bindingViews),n>0){let r=Math.max(n*Uint32Array.BYTES_PER_ELEMENT,f?0:p.byteLength);d(t,`mesh scratch allocation byteLength`,r,0,e.device.limits.maxBufferSize,`device maxBufferSize`),c(e.device,t,`mesh scratch`,r,`reduce grid.dimensions`)}return F(e,{id:t,extractionCellCount:n,dimensions:r,orientation:i,field:s,fieldStatus:u,weights:o,parameters:f,initialValues:p,capacity:m,output:h})}};export{q as n,Y as t};