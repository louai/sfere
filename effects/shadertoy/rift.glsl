// Rift: the wall splits open. A jagged crack runs up the wall, light pours out of it and spills
// across the plaster, sparks drift out, and it gapes wider with the bass. It follows the ball
// across the wall. Written for sfere.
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

float crackX(float y, float x0) {
    return x0 + (fbm(vec2(y * 2.5, 1.7)) - 0.5) * 0.35 + (noise(vec2(y * 16.0, 5.0)) - 0.5) * 0.035;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 ball = iMouse.z >= 0.0 ? iMouse.xy : res * 0.5;
    vec2 uv = fragCoord / res.y;
    float x0 = mix(res.x * 0.5, ball.x, follow) / res.y;
    float y = uv.y;
    float dx = uv.x - crackX(y, x0);
    float ends = smoothstep(0.0, 0.2, y) * smoothstep(1.0, 0.8, y);
    float w = width * (1.0 + 1.6 * uBass) * (0.35 + 0.65 * ends) * (0.7 + 0.6 * noise(vec2(y * 9.0, 2.0)));
    float inside = smoothstep(w, w * 0.5, abs(dx));
    float n = fbm(vec2(dx * 30.0, y * 5.0 - iTime * 1.3));
    vec3 col = mix(uPalette[0], uPalette[3], n) * inside * (1.0 + 1.2 * uBeat);
    col += vec3(1.0) * exp(-abs(dx) / (w * 0.22)) * 0.5 * ends;                     // the hot core
    col += uPalette[0] * 0.16 * exp(-abs(dx) / 0.07) * (0.5 + uLevel) * (0.4 + 0.6 * ends);   // the spill
    // plaster, faintly lit by it
    col += mix(vec3(1.0), uPalette[3], 0.3) * wall * (0.7 + 0.3 * fbm(uv * 16.0)) * smoothstep(w, w * 3.0, abs(dx));
    // three branches off to the side
    for (int b = 0; b < 3; b++) {
        float yb = 0.25 + 0.22 * float(b) + 0.06 * hash(vec2(float(b), 4.0));
        float side = b == 1 ? -1.0 : 1.0;
        float along = (uv.x - crackX(yb, x0)) * side;
        float len = 0.12 + 0.1 * hash(vec2(float(b), 9.0));
        float yl = yb + along * (0.5 - hash(vec2(float(b), 7.0))) + (noise(vec2(along * 30.0, float(b))) - 0.5) * 0.02;
        float br = smoothstep(0.004, 0.0, abs(y - yl)) * step(0.0, along) * smoothstep(len, 0.0, along);
        col += uPalette[1] * br * (0.5 + 0.8 * uBass);
    }
    // sparks drifting out of it
    for (int k = 0; k < 12; k++) {
        float fk = float(k);
        float life = fract(iTime * 0.5 + hash(vec2(fk, 1.0)));
        float cyc = floor(iTime * 0.5 + hash(vec2(fk, 1.0)));
        float ys = 0.15 + 0.7 * hash(vec2(fk, cyc));
        float side = hash(vec2(cyc, fk)) > 0.5 ? 1.0 : -1.0;
        vec2 pos = vec2(crackX(ys, x0) + side * life * 0.25, ys + life * 0.05 - life * life * 0.15);
        col += uPalette[3] * smoothstep(0.005, 0.0, length(uv - pos)) * (1.0 - life) * 1.5;
    }
    fragColor = vec4(col, 1.0);
}
