// Gravity Well: the wall's surface sinks into a funnel. A grid on the wall is dragged down into a
// well where the ball is, twisting as it falls in, with points of light spiralling down.
// Written for sfere.
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 ball = iMouse.z >= 0.0 ? iMouse.xy : res * 0.5;
    vec2 c = mix(res * 0.5, ball, follow);
    vec2 p = (fragCoord - c) / res.y;
    float M = size * (1.0 + 0.1 * uSub);
    float r = length(p) + 1e-4;
    // where on the flat grid this point comes from: pulled in from further out, and twisted
    float tw = spin * M / (r + 0.04) * (1.0 + 0.3 * sin(iTime * 0.3));
    float cs = cos(tw), sn = sin(tw);
    vec2 s = mat2(cs, -sn, sn, cs) * p * (1.0 + M * 0.6 / (r + 0.02));
    vec2 g = abs(fract(s * cells + 0.5) - 0.5);
    float lw = 0.04 + 0.03 * uBeat;
    float line = smoothstep(lw, 0.0, min(g.x, g.y));
    line *= smoothstep(M * 0.12, M * 0.5, r);                    // too dense to see near the bottom
    float depth = smoothstep(0.0, M * 2.5, r);                   // darker going down
    vec3 col = mix(uPalette[1], uPalette[2], depth) * line * (0.15 + 0.5 * depth) * (0.8 + 0.5 * uLevel);
    col += uPalette[0] * exp(-abs(r - M * 0.22) * 150.0) * (0.3 + uBass);   // the bottom's edge
    // lights spiralling in
    for (int k = 0; k < 6; k++) {
        float fk = float(k);
        float ph = fract(iTime * 0.05 * (1.0 + 0.3 * fk / 6.0) + fk / 6.0);
        float rad = M * (0.25 + 2.4 * pow(1.0 - ph, 1.4));
        float ang = fk * 1.047 + spin * iTime * 0.8 * pow(M / rad, 1.5) * 2.0;
        vec2 pos = rad * vec2(cos(ang), sin(ang));
        col += uPalette[3] * smoothstep(0.007, 0.0, length(p - pos)) * (0.4 + 0.6 * (1.0 - ph)) * 1.5;
    }
    fragColor = vec4(col, 1.0);
}
