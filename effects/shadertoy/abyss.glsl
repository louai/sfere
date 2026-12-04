// Abyss: a deep, quiet well in the wall. Steps ring down into the dark, each lit on its upper
// edge, the deeper ones sliding against the ball as if you leaned over the edge. It breathes with
// the sub-bass. Written for sfere.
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
    vec2 eye = (ball - res * 0.5) / res.y;
    float R = size * (1.0 + 0.04 * uSub);
    vec2 L = normalize(vec2(-0.5, 1.0));                         // light from the upper left
    vec3 col = vec3(0.0);
    float rr = length(p);
    if (rr > R) {
        col = mix(vec3(1.0), uPalette[3], 0.3) * wall * (0.75 + 0.25 * fbm(p * 16.0)) * smoothstep(R, R + 0.05, rr);
    }
    // which step the point is on: inside step k's circle but not step k + 1's
    int k = -1;
    vec2 off = vec2(0.0);
    for (int i = 0; i < 14; i++) {
        float s = pow(0.83, float(i));
        vec2 o = -eye * (1.0 - s) * 0.35;
        if (length(p - o) < R * s) { k = i; off = o; }
    }
    if (k >= 0) {
        float s = pow(0.83, float(k));
        vec2 q = p - off;
        float d = R * s - length(q);                             // in from the step's edge
        vec2 dir = normalize(q + 1e-5);
        float lam = 0.5 + 0.5 * dot(dir, L);
        float fog = pow(0.8, float(k));
        float a = atan(q.y, q.x);
        float tex = 0.75 + 0.25 * fbm(vec2(cos(a), sin(a)) * 3.0 + float(k) * 3.7 + iTime * 0.02);
        vec3 tint = mix(uPalette[2], uPalette[1], float(k) / 14.0);
        col = tint * fog * tex * (0.07 + 0.15 * lam) * (0.8 + 0.4 * uLevel);
        // the lit lip; on each beat a glint runs down the steps, one step at a time
        float glint = uBeat * exp(-abs(float(k) - (1.0 - uBeat) * 10.0) * 0.8);
        col += mix(tint, vec3(1.0), 0.3) * fog * lam * exp(-d * 260.0) * (0.9 + 1.5 * glint + 0.6 * uBeat);
        col *= 1.0 - 0.6 * exp(-d * 60.0) * (1.0 - lam);                                // shade under it
    }
    fragColor = vec4(col, 1.0);
}
