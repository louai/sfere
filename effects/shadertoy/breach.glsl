// Breach: a hole torn in the wall. A jagged rim lit from inside, the wall's cut edge seen on the
// far side, and beyond it a starry depth whose layers slide against the ball's movement, so the
// wall seems to open onto space. Cracks run out across the plaster and glow on the bass.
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

// the rim's radius at angle a (noise on the unit circle, so it joins up)
float rim(float a, float R) { return R * (0.75 + 0.55 * fbm(vec2(cos(a), sin(a)) * 2.2 + 4.1)); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 ball = iMouse.z >= 0.0 ? iMouse.xy : res * 0.5;
    vec2 c = mix(res * 0.5, ball, follow);
    vec2 p = (fragCoord - c) / res.y;
    vec2 eye = (ball - res * 0.5) / res.y;         // the depth slides against the ball
    float R = size * (1.0 + 0.08 * uSub);
    float a = atan(p.y, p.x), r = length(p);
    float d = r - rim(a, R);                       // < 0 inside the hole
    // the far edge of the cut: the same outline, smaller and shifted away from the eye
    vec2 pb = (p + eye * 0.07) * 1.15;
    float db = length(pb) - rim(atan(pb.y, pb.x), R);
    vec3 plasterc = mix(vec3(1.0), uPalette[3], 0.3);
    vec3 col = vec3(0.0);
    if (d > 0.0) {
        // plaster, lit from above, a shadow under the lip
        float plaster = 0.7 + 0.3 * fbm(p * 18.0);
        col = plasterc * wall * plaster * (0.85 + 0.3 * p.y) * smoothstep(0.0, 0.06, d);
        // cracks running out from the hole, lit from inside on the bass
        float s = a / 6.2831 * 9.0 + 0.9 * fbm(p * 5.0);
        float crack = smoothstep(0.03, 0.0, abs(fract(s) - 0.5) * (0.5 + r * 4.0));
        crack *= smoothstep(0.18 + 0.25 * uBass, 0.0, d) * step(0.35, hash(vec2(floor(s), 3.0)));
        col *= 1.0 - 0.8 * crack;
        col += uPalette[0] * crack * (0.1 + 0.9 * uBass) * smoothstep(0.3, 0.0, d);
    } else if (db > 0.0) {
        // the wall's cut side, seen through the hole: darker going in
        float t = clamp(-d / max(-d + db, 1e-4), 0.0, 1.0);
        col = plasterc * wall * (0.6 - 0.5 * t) * (0.7 + 0.3 * fbm(p * 34.0));
    } else {
        // beyond: layers of stars, the deeper ones smaller, dimmer and sliding further
        for (int i = 0; i < 5; i++) {
            float z = 1.0 + float(i) * 0.9;
            vec2 q = (p + eye * 0.07 * z) * (9.0 + 7.0 * float(i)) + vec2(iTime * 0.04 * float(i + 1), float(i) * 7.3);
            vec2 cell = floor(q), f = fract(q) - 0.5;
            float h = hash(cell + float(i) * 13.1);
            vec2 at = (vec2(hash(cell + 1.3), hash(cell + 2.7)) - 0.5) * 0.7;
            float star = smoothstep(0.09, 0.0, length(f - at)) * step(0.82, h);
            star *= 0.6 + 0.4 * sin(iTime * (1.0 + 3.0 * h) + h * 40.0);
            col += uPalette[(i + 1) % 4] * star * (1.6 / z);
        }
        float glow = exp(-length(p + eye * 0.25) / (R * 0.5));
        col += uPalette[2] * glow * (0.12 + 0.35 * uLevel);
        col *= smoothstep(0.0, 0.05, -db);
    }
    col += uPalette[0] * exp(-abs(d) * 170.0) * (0.25 + 0.8 * uBeat);   // light around the lip
    fragColor = vec4(col, 1.0);
}
