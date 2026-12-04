// Pierced: a ring of energy turning through the wall. In front of the wall it blazes; behind it,
// it's hidden; where it passes through, the plaster glows, cracks and throws sparks. Energy runs
// round the ring with the tempo. Written for sfere.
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

vec3 ringPoint(float th, vec3 u, vec3 v, float R) { return R * (cos(th) * u + sin(th) * v); }

float scorch(vec2 p, vec2 e, float seed) {
    vec2 q = p - e;
    float d = length(q), a = atan(q.y, q.x);
    float s = a / 6.2831 * 7.0 + 0.8 * fbm(q * 9.0 + seed);
    float crack = smoothstep(0.03, 0.0, abs(fract(s) - 0.5) * (0.4 + d * 6.0)) * exp(-d * 9.0);
    return crack;
}

float sparks(vec2 p, vec2 e, float seed) {
    float v = 0.0;
    for (int k = 0; k < 7; k++) {
        float fk = float(k) + seed;
        float life = fract(iTime * 0.9 + hash(vec2(fk, 1.0)));
        float cyc = floor(iTime * 0.9 + hash(vec2(fk, 1.0)));
        float ang = hash(vec2(fk, cyc)) * 6.2831;
        vec2 pos = e + vec2(cos(ang), sin(ang)) * life * (0.08 + 0.12 * hash(vec2(cyc, fk))) - vec2(0.0, life * life * 0.08);
        v += smoothstep(0.006, 0.0, length(p - pos)) * (1.0 - life);
    }
    return v;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 ball = iMouse.z >= 0.0 ? iMouse.xy : res * 0.5;
    vec2 c = mix(res * 0.5, ball, follow);
    vec2 p = (fragCoord - c) / res.y;
    float R = size;
    float phi = iTime * 0.3 * spin;
    float tau = 0.42;
    vec3 n = normalize(vec3(sin(phi) * cos(tau), sin(tau), cos(phi) * cos(tau)));
    vec3 u = normalize(cross(n, vec3(0.0, 1.0, 0.0)));
    vec3 v = cross(n, u);
    // the ring's nearest point on the wall: coarse, then finer around it
    // the nearest point of the ring's front half (in front of the wall) and of its back half,
    // each found coarsely, then finer around it
    float bf = 1e9, bb = 1e9, thf = 0.0, thb = 0.0;
    for (int i = 0; i < 32; i++) {
        float th = float(i) / 32.0 * 6.2831853;
        vec3 P = ringPoint(th, u, v, R);
        float d = length(p - P.xy);
        if (P.z >= 0.0 && d < bf) { bf = d; thf = th; }
        if (P.z < 0.0 && d < bb) { bb = d; thb = th; }
    }
    float tf = thf, tb = thb;
    for (int i = -4; i <= 4; i++) {
        float o = float(i) / 4.0 * (6.2831853 / 32.0);
        vec3 P = ringPoint(tf + o, u, v, R);
        float d = length(p - P.xy) + max(-P.z, 0.0) * 4.0;      // fade out as it dips behind the wall
        if (d < bf) { bf = d; thf = tf + o; }
        P = ringPoint(tb + o, u, v, R);
        d = length(p - P.xy);
        if (P.z < 0.0 && d < bb) { bb = d; thb = tb + o; }
    }
    float best = bf, bth = thf;
    float beats = iTime * (uBpm > 0.0 ? uBpm / 60.0 : 2.0);
    float pulse = 0.55 + 0.45 * pow(0.5 + 0.5 * cos(bth * 4.0 - beats * 1.5708), 6.0);
    float w = 0.006 + 0.004 * uBass;
    float core = exp(-best / w);
    float glow = exp(-best / (w * 5.0));
    vec3 col = (mix(uPalette[0], vec3(1.0), core * 0.6) * core * 1.3 + uPalette[1] * glow * 0.5) * pulse;
    col += uPalette[1] * exp(-bb / (w * 5.0)) * 0.06;             // a hint of the half behind the wall
    col += uPalette[0] * 0.05 * exp(-best * 8.0);                 // its light on the wall
    // where it goes through: the two points where the ring meets the wall
    float t0 = atan(-u.z, v.z);
    vec2 e0 = ringPoint(t0, u, v, R).xy, e1 = -e0;
    for (int k = 0; k < 2; k++) {
        vec2 e = k == 0 ? e0 : e1;
        float d = length(p - e);
        float molten = exp(-abs(d - 0.02 - 0.015 * uBass) * 140.0) + exp(-d * 30.0) * 0.6;
        col += uPalette[3] * molten * (0.6 + 0.8 * uBeat);
        col += uPalette[0] * scorch(p, e, float(k) * 5.0) * (0.25 + 0.75 * uHigh);
        col += mix(uPalette[3], vec3(1.0), 0.5) * sparks(p, e, float(k) * 11.0) * 1.2;
    }
    fragColor = vec4(col, 1.0);
}
