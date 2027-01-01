// exp and softplus with a relative error of a few 1e-7. The built-in exp may lose |x| ulp, and log(1 + e)
// loses everything when e is small.
float exp_exact(float x) {
    if (x < -87.0) return 0.0;
    precise const float k = roundEven(min(x, 88.0) * 1.44269504);
    precise float r = min(x, 88.0) - k * 0.693145752;      // ln 2 in two parts: k * high is exact
    r = r - k * 1.42860677e-6;
    precise const float p = 1.0 + r * (1.0 + r * (0.5 + r * (1.6666667e-1 + r * (4.1666668e-2 + r * (8.3333338e-3 + r * (1.3888889e-3 + r * 1.984127e-4))))));
    return ldexp(p, int(k));
}
float softplus(float x) {
    const float e = exp_exact(-abs(x)), z = e / (2.0 + e), z2 = z * z;
    const float l = 2.0 * z * (1.0 + z2 * (1.0 / 3.0 + z2 * (1.0 / 5.0 + z2 * (1.0 / 7.0 + z2 * (1.0 / 9.0 + z2 * (1.0 / 11.0 + z2 * (1.0 / 13.0 + z2 / 15.0)))))));
    return max(x, 0.0) + l;
}
float sigmoid(float x) {
    const float e = exp_exact(-abs(x));
    return x >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}
