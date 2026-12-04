// Wormhole: a tunnel into the wall. Rings rush away into the depth along a throat that bends
// toward the ball, so the far end swings round as the ball moves. Written for sfere.
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 ball = iMouse.z >= 0.0 ? iMouse.xy : res * 0.5;
    vec2 c = mix(res * 0.5, ball, follow);
    vec2 p = (fragCoord - c) / res.y;
    vec2 bend = (ball - c) / res.y + (ball - res * 0.5) / res.y * 0.5;
    float R = size;
    float go = iTime * speed * (uBpm > 0.0 ? uBpm / 120.0 : 1.0) * 0.6;
    float shift = fract(go);
    vec3 col = vec3(0.0);
    for (int i = 0; i < 24; i++) {
        float k = float(i) + shift;                   // its depth, in rings
        float z = 1.0 + k * 0.32;
        vec2 q = p - bend * (1.0 - 1.0 / z) * 0.9;     // the throat bends toward the ball
        float d = length(q) - R / z;
        float a = atan(q.y, q.x);
        float seg = 0.5 + 0.5 * cos(a * 10.0 + (k - go) * 0.8);
        float line = exp(-abs(d) / (0.0016 + 0.004 / z));
        float fog = exp(-k * 0.14) * smoothstep(0.0, 1.0, k);
        float flash = 1.0 + 1.6 * uBeat * exp(-k * 0.6);
        col += uPalette[int(mod(floor(go) + float(i), 4.0))] * line * fog * (0.35 + 0.65 * seg) * flash;
    }
    col *= smoothstep(R * 1.01, R * 0.97, length(p));
    col += uPalette[0] * exp(-abs(length(p) - R) * 220.0) * (0.5 + 0.5 * uBass);   // the mouth
    col += uPalette[1] * wall * smoothstep(R, R * 1.4, length(p)) * exp(-(length(p) - R) * 4.0);
    fragColor = vec4(col, 1.0);
}
