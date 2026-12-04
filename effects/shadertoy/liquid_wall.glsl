// Liquid Wall: the wall turns to water. Waves spread from the ball and a ring rolls out on every
// beat; the wall's tiles waver through the surface and light glints off the crests.
// Written for sfere.
float height(vec2 p, vec2 b) {
    float r = length(p - b);
    float h = sin(r * 34.0 - iTime * 4.0) * exp(-r * 2.6) * (0.25 + 0.6 * uLevel);
    float ring = uBeatPhase * 0.7;
    h += exp(-pow((r - ring) * 22.0, 2.0)) * (1.0 - uBeatPhase) * (0.4 + 0.8 * uBass);
    h += 0.12 * sin(p.x * 7.0 + iTime * 0.6) * sin(p.y * 6.0 - iTime * 0.45);
    return h;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 ballpx = iMouse.z >= 0.0 ? iMouse.xy : res * 0.5;
    vec2 p = fragCoord / res.y, b = ballpx / res.y;
    float e = 1.5 / res.y;
    float h = height(p, b);
    vec2 g = vec2(height(p + vec2(e, 0.0), b) - h, height(p + vec2(0.0, e), b) - h) / e;
    vec2 q = p + g * 0.0035 * refraction;                        // the tiles, seen through the water
    vec2 tile = abs(fract(q * tiles) - 0.5);
    float grout = smoothstep(0.455, 0.49, max(tile.x, tile.y));
    vec3 nrm = normalize(vec3(-g * 0.03, 1.0));
    float spec = pow(max(dot(nrm, normalize(vec3(-0.3, 0.5, 1.0))), 0.0), 45.0);
    vec3 col = uPalette[2] * grout * wall * 2.0 + uPalette[3] * wall * 0.5 * (0.8 + 0.4 * h);
    col += mix(uPalette[1], vec3(1.0), 0.4) * spec * (1.4 + 1.2 * uBeat);
    col += uPalette[1] * wall * uBeat * 0.6;                     // the wall flickers with the beat
    fragColor = vec4(col, 1.0);
}
