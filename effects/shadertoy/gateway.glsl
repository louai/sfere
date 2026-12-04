// Gateway: a portal in the wall. A ring of turning glyphs and nine chevrons that light one by one
// with the beats, around a rippling surface you could step through; a strong beat makes it surge.
// Written for sfere.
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

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 ball = iMouse.z >= 0.0 ? iMouse.xy : res * 0.5;
    vec2 c = mix(res * 0.5, ball, follow);
    vec2 p = (fragCoord - c) / res.y;
    float R = size;
    float r = length(p) / R, a = atan(p.y, p.x);
    vec3 col = vec3(0.0);
    // the surface
    if (r < 0.84) {
        // a watery surface: caustic lines over a deep blue, rings rolling out from the middle
        vec2 q = p / R * 3.0;
        float n = fbm(q + vec2(iTime * 0.2, -iTime * 0.15));
        float m = fbm(q * 1.7 - vec2(iTime * 0.12, iTime * 0.2) + n * 2.0);
        float caustic = pow(1.0 - abs(sin((n + m) * 9.0 + iTime * 0.8)), 6.0);
        float ripple = 0.5 + 0.5 * sin(r * 24.0 - iTime * 2.2 + n * 3.0);
        vec3 deep = uPalette[1] * (0.18 + 0.12 * ripple) * (0.5 + 0.5 * r);
        col = (deep + mix(uPalette[2], vec3(1.0), 0.3) * caustic * 0.55) * surface * (0.75 + 0.5 * uSub);
        col += uPalette[2] * uBeat * uBass * exp(-r * 2.5) * 0.8;        // the surge
        col *= smoothstep(0.84, 0.8, r);
    }
    // the ring and its glyph track, turning
    float band = smoothstep(0.84, 0.86, r) * smoothstep(1.0, 0.98, r);
    float track = smoothstep(0.88, 0.89, r) * smoothstep(0.95, 0.94, r);
    float g = step(0.55, hash(vec2(floor((a + iTime * 0.15) / 6.2831 * 39.0), 2.0)));
    float metal = 0.55 + 0.45 * dot(normalize(p + 1e-5), normalize(vec2(-0.4, 1.0)));   // lit from above
    col += uPalette[3] * band * (0.1 + 0.3 * track * g) * metal;
    col += uPalette[3] * exp(-abs(r - 1.0) * 120.0) * 0.4 + uPalette[3] * exp(-abs(r - 0.84) * 120.0) * 0.4;
    // nine chevrons, lighting up one beat at a time
    int lit = int(mod(floor(iTime * (uBpm > 0.0 ? uBpm / 60.0 : 2.0)), 10.0));
    for (int k = 0; k < 9; k++) {
        float ang = 1.5708 - 6.2831853 * float(k) / 9.0;
        vec2 dir = vec2(cos(ang), sin(ang));
        float x = dot(p / R, dir), y = dot(p / R, vec2(-dir.y, dir.x));
        float shape = smoothstep(0.03, 0.0, abs(x - 1.0 + abs(y) * 0.9)) * step(abs(y), 0.1) * step(0.86, x);
        col += uPalette[0] * shape * (k < lit ? 1.6 : 0.15);
    }
    fragColor = vec4(col, 1.0);
}
