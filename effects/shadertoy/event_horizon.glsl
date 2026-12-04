// Event Horizon: a black hole in the wall. A black shadow, a thin photon ring, the accretion disc
// seen nearly edge-on crossing in front, and its far side bent up over and under the hole by
// gravity; the side turning toward you is brighter. It turns with the tempo. Written for sfere.
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++) { v += a * noise(p); p = p * 2.03 + 1.7; a *= 0.5; }
    return v;
}

// the disc's light at radius rr (in shadow radii) and angle ang
vec3 disc(float rr, float ang) {
    float band = smoothstep(2.0, 2.5, rr) * smoothstep(6.5, 3.4, rr);
    if (band <= 0.0) return vec3(0.0);
    float speed = (uBpm > 0.0 ? uBpm / 120.0 : 1.0) * spin;
    float w = ang - iTime * speed * 1.4 * pow(2.6 / rr, 1.5);
    float streaks = fbm(vec2(cos(w), sin(w)) * 2.5 + vec2(rr * 1.3, 0.0));
    float heat = clamp((6.5 - rr) / 4.0, 0.0, 1.0);
    vec3 col = mix(uPalette[2], uPalette[0], heat) + uPalette[3] * heat * heat * 0.5;
    float doppler = 1.0 + 0.7 * cos(ang);
    return col * band * (0.25 + 1.1 * streaks * streaks) * doppler * (1.0 + 0.35 * uBeat);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 ball = iMouse.z >= 0.0 ? iMouse.xy : res * 0.5;
    vec2 c = mix(res * 0.5, ball, follow);
    vec2 p = (fragCoord - c) / res.y;
    float R = size * (1.0 + 0.05 * uSub);
    float r = length(p) / R, a = atan(p.y, p.x);
    vec3 col = vec3(0.0);
    // faint stars around it, pulled into a ring by the lensing
    vec2 lp = p * (1.0 - 1.0 / max(r * r, 1.0)) * 26.0;
    vec2 cell = floor(lp), f = fract(lp) - 0.5;
    float h = hash(cell);
    col += uPalette[3] * smoothstep(0.1, 0.0, length(f)) * step(0.88, h) * wall * 4.0 * smoothstep(1.0, 1.6, r);
    // the far side of the disc, bent over the top and under the bottom of the shadow
    if (r > 1.02 && r < 2.0) {
        float rr = 2.1 + (r - 1.02) * 4.4;
        col += disc(rr, a) * 0.55 * smoothstep(2.0, 1.6, r);
    }
    // the photon ring
    col += mix(uPalette[3], vec3(1.0), 0.4) * exp(-abs(r - 1.03) * 70.0) * (0.6 + 0.6 * uBeat);
    if (r < 1.0) col = vec3(0.0);
    // the front of the disc, seen at a slant: an ellipse crossing in front of the shadow; its far
    // half (above) goes behind the shadow
    vec2 e = vec2(p.x, p.y / tilt) / R;
    float re = length(e);
    if (!(e.y > 0.0 && r < 1.0)) col += disc(re, atan(e.y, e.x));
    fragColor = vec4(col, 1.0);
}
