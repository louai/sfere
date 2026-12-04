// Maelstrom: a violent vortex. Spiral arms whip round a black eye, streaks pour inward, and every
// beat jerks it round harder. The eye leans toward the ball. Written for sfere.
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
    float r = length(p) + 1e-4, a = atan(p.y, p.x);
    float t = iTime * speed * (uBpm > 0.0 ? uBpm / 120.0 : 1.0);
    float lr = log(r);
    float s = a * arms + 4.5 * lr - t * 3.0 - uBeat * 0.6;          // along the spiral
    float arm = pow(0.5 + 0.5 * cos(s), 2.5);
    // streaks pouring in along the arms
    float w = a + 4.5 / arms * lr - t * 3.0 / arms;
    float streak = fbm(vec2(cos(w), sin(w)) * 3.0 + vec2(lr * 5.0 + t * 2.5, 0.0));
    streak = pow(streak, 2.0) * 2.2;
    float eye = smoothstep(size * 0.18, size * 0.42, r);
    float fall = exp(-r / (size * 0.75)) * smoothstep(size * 2.6, size * 0.6, r);   // dark beyond it
    vec3 col = mix(uPalette[3], uPalette[0], clamp(1.3 - r / size, 0.0, 1.0));
    col = mix(col, uPalette[1], 0.5 * streak * clamp(1.0 - r / size, 0.0, 1.0));
    col *= (0.08 + arm * 0.8 + streak * 0.6) * eye * fall * (1.0 + 1.4 * uBeat) * (0.55 + 0.8 * uLevel);
    col += uPalette[0] * exp(-abs(r - size * 0.3) * 110.0) * (0.3 + 1.0 * uBass);   // the eye's burning rim
    fragColor = vec4(col, 1.0);
}
