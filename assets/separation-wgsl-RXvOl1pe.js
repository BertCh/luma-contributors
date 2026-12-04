import{a as e,b as t,v as n}from"./spatial-context-DmS4L1rK.js";import{u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as i}from"./geodesic-wgsl-BfTTZBab.js";var a=Object.freeze({...e,measure:`distance`});function o(e,r,i=`clipped`){let o=t(e,r,a),s=o.coordinateSpace===`longitude-latitude`;return{context:o,geographic:s,wrappedLongitude:s&&i===`wrapped`,sphereRadius:n(o)}}function s(e){if(!e.geographic)return`
struct QueryBox { minimum: vec2f, maximum: vec2f, }
fn getSeparationKey(position: vec2f, query: vec2f) -> f32 {
  let delta = position - query;
  return dot(delta, delta);
}
fn getRadiusKey(radius: f32) -> f32 { return radius * radius; }
fn getSeparationMeters(key: f32) -> f32 { return sqrt(key); }
fn getSquaredMeters(key: f32) -> f32 { return key; }
fn getPairMeters(a: vec2f, b: vec2f) -> f32 {
  let separation = b - a;
  return sqrt(dot(separation, separation));
}
fn isExactHit(key: f32, position: vec2f, query: vec2f) -> bool { return key == 0.0; }
fn getQueryBox(center: vec2f, radius: f32) -> QueryBox {
  return QueryBox(center - vec2f(radius), center + vec2f(radius));
}`;let t=r(e.sphereRadius);return`
${i}
const SPHERE_RADIUS: f32 = ${t};
struct QueryBox { minimum: vec2f, maximum: vec2f, }
// The key is the haversine term h = sin^2(d / 2R): monotonic in distance, so ordering and radius
// tests need no inverse trigonometry.
fn getSeparationKey(position: vec2f, query: vec2f) -> f32 {
  return geodesicHaversineTerm(query, position);
}
fn getRadiusKey(radius: f32) -> f32 {
  let halfAngle = min(0.5 * radius / SPHERE_RADIUS, 1.5707963);
  let sine = sin(halfAngle);
  return sine * sine;
}
fn getSeparationMeters(key: f32) -> f32 {
  return 2.0 * SPHERE_RADIUS * asin(sqrt(clamp(key, 0.0, 1.0)));
}
fn getSquaredMeters(key: f32) -> f32 {
  let meters = getSeparationMeters(key);
  return meters * meters;
}
fn getPairMeters(a: vec2f, b: vec2f) -> f32 { return geodesicHaversineDistance(a, b, SPHERE_RADIUS); }
fn isExactHit(key: f32, position: vec2f, query: vec2f) -> bool { return all(position == query); }
// Conservative lon/lat box around the cap of the given radius: the latitude half-span is r / R,
// the longitude half-span is that divided by the cosine of the highest latitude the box reaches
// (1 percent slack for f32), and a box reaching a pole spans every longitude. The clipped
// route intersects this box with the index; wrapped scans also visit its shifted intervals.
fn getUnwrappedQueryBox(center: vec2f, radius: f32) -> QueryBox {
  ${e.wrappedLongitude?`// Reduce the query before choosing shifted intervals. Avoid adding 180 before reduction:
  // that addition can round a longitude just below +180 onto the seam in binary32.
  var longitude = center.x - 360.0 * floor(center.x / 360.0);
  if (longitude >= 180.0) { longitude -= 360.0; }
  let queryCenter = vec2f(longitude, center.y);`:`let queryCenter = center;`}
  let latitudeSpan = min(radius / SPHERE_RADIUS * 57.29577951308232 * 1.01, 180.0);
  let highestLatitude = min(abs(center.y) + latitudeSpan, 90.0);
  var longitudeSpan = 360.0;
  if (highestLatitude < 89.9) {
    longitudeSpan = min(latitudeSpan / geodesicCosLatitude(highestLatitude), 360.0);
  }
  let span = vec2f(longitudeSpan, latitudeSpan);
  return QueryBox(queryCenter - span, queryCenter + span);
}
fn getQueryBox(center: vec2f, radius: f32) -> QueryBox {
  var box = getUnwrappedQueryBox(center, radius);
  ${e.wrappedLongitude?`if (box.minimum.x <= -180.0 || box.maximum.x >= 180.0) {
    box.minimum.x = -180.0;
    box.maximum.x = 180.0;
  }`:``}
  return box;
}`}export{o as n,s as t};