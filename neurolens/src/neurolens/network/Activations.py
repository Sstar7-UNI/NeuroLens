from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict

import tensorflow as tf

_PI = math.pi
_sg = tf.math.sigmoid
_sp = tf.math.softplus


@dataclass(frozen=True)
class ActSpec:
    family: str
    fn: Callable
    params: Dict[str, float] = field(default_factory=dict)
    div: int = 1
    ctx: bool = False


REGISTRY: Dict[str, ActSpec] = {}

ALIASES: Dict[str, str] = {
    "silu": "swish",
    "swish_1": "swish",
    "telu": "tanhexp",
    "crelu": "relu",
    "complex_relu": "relu",
    "type_a_split": "tanh",
}


def _reg(name, family, fn, params=None, div=1, ctx=False):
    REGISTRY[name] = ActSpec(family, fn, dict(params or {}), int(div), bool(ctx))


def resolve_alias(key: str) -> str:
    return ALIASES.get(key, key)


def _ste(hard, soft):
    return soft + tf.stop_gradient(hard - soft)


def _relu(x):
    return tf.nn.relu(x)


def _split(x):
    h = int(x.shape[-1]) // 2
    return x[..., :h], x[..., h : 2 * h]


def _merge(re, im):
    return tf.concat([re, im], axis=-1)


def _cnorm(re, im):
    return tf.sqrt(re * re + im * im + 1e-8)


def _ts_sigmoid(x):
    return _sg(4.0 * (x - 1.0)) + _sg(4.0 * (x + 1.0)) - 1.0


def _improved_sigmoid(x, p):
    a, b = 0.2, 2.0
    s_pos = 1.0 / (1.0 + math.exp(-b))
    s_neg = 1.0 / (1.0 + math.exp(b))
    return tf.where(
        x >= b,
        a * (x - b) + s_pos,
        tf.where(x <= -b, a * (x + b) + s_neg, _sg(x)),
    )


def _smht(x, p):
    xc = tf.clip_by_value(x, -15.0, 15.0)
    a, b, c, d = 1.0, 0.5, 1.0, 0.5
    return (tf.exp(a * xc) - tf.exp(-b * xc)) / (tf.exp(c * xc) + tf.exp(-d * xc))


def _soft_root_sign(x, p):
    a, b = 2.0, 3.0
    return x / (x / a + tf.exp(tf.minimum(-x / b, 30.0)))


def _soft_clip(x, p):
    k = 2.0
    return (_sp(k * x) - _sp(k * (x - 1.0))) / k


def _blrelu(x, p):
    a, s = 4.0, 0.1
    return tf.where(x < 0.0, s * x, tf.where(x > a, a + s * (x - a), x))


def _bfire(x, p):
    a = 0.5
    return tf.where(x > a, x - a, tf.where(x < -a, x + a, 0.0 * x))


def _bbfire(x, p):
    return tf.clip_by_value(_bfire(x, p), -2.0, 2.0)


def _rep_sigmoid(x, p):
    return tf.where(x > 0.0, x, p["a"] * (2.0 * _sg(p["b"] * x) - 1.0))


def _maxout(x, p):
    g = int(x.shape[-1]) // 2
    return tf.maximum(x[..., 0 : 2 * g : 2], x[..., 1 : 2 * g : 2])


def _apl(x, p):
    return (
        _relu(x)
        + p["a1"] * _relu(-x + p["b1"])
        + p["a2"] * _relu(-x + p["b2"])
    )


def _rsigelu(x, p):
    al = 0.5
    neg = al * (tf.exp(tf.minimum(x, 0.0)) - 1.0)
    big = x * _sg(x) * al + x
    return tf.where(x > 1.0, big, tf.where(x > 0.0, x, neg))


def _rsigelud(x, p):
    al = 0.5
    neg = al * x * _sg(x)
    big = x * _sg(x) * al + x
    return tf.where(x > 1.0, big, tf.where(x > 0.0, x, neg))


def _rand_softplus(x, p, training, step):
    if training:
        nu = tf.random.uniform(tf.shape(x), 0.0, 1.0)
    else:
        nu = 0.5
    return (1.0 - nu) * _relu(x) + nu * _sp(x)


def _elish(x, p):
    neg = (tf.exp(tf.minimum(x, 0.0)) - 1.0) * _sg(x)
    return tf.where(x >= 0.0, x * _sg(x), neg)


def _acon(x, p):
    d = (p["p1"] - p["p2"]) * x
    return d * _sg(p["beta"] * d) + p["p2"] * x


def _grbf(x, p):
    return tf.exp(-tf.square(x - p["c"]) / (2.0 * (p["s"] * p["s"] + 1e-3)))


def _polyharmonic(x, p):
    r = tf.sqrt(x * x + 1e-6)
    return r * r * tf.math.log(r)


def _cubic_bspline(u):
    a = tf.abs(u)
    inner = 2.0 / 3.0 - a * a + 0.5 * a * a * a
    t = 2.0 - a
    outer = t * t * t / 6.0
    return tf.where(a < 1.0, inner, tf.where(a < 2.0, outer, 0.0 * a))


def _fourier(x, p):
    out = 0.0 * x
    for k in (1, 2, 3):
        out = out + p[f"a{k}"] * tf.sin(k * x) + p[f"b{k}"] * tf.cos(k * x)
    return out


def _chebyshev(x, p):
    t = tf.tanh(x)
    basis = [tf.ones_like(t), t, 2.0 * t * t - 1.0, 4.0 * t * t * t - 3.0 * t]
    out = 0.0 * x
    for k, b in enumerate(basis):
        out = out + p[f"c{k}"] * b
    return out


def _jacobi_basis(t, n_max, a, b):
    P = [tf.ones_like(t), (a + 1.0) + (a + b + 2.0) * (t - 1.0) / 2.0]
    for n in range(2, n_max + 1):
        s = 2.0 * n + a + b
        c1 = 2.0 * n * (n + a + b) * (s - 2.0)
        c2 = (s - 1.0) * (a * a - b * b)
        c3 = (s - 1.0) * s * (s - 2.0)
        c4 = 2.0 * (n + a - 1.0) * (n + b - 1.0) * s
        P.append(((c2 + c3 * t) * P[n - 1] - c4 * P[n - 2]) / c1)
    return P


def _jacobi(x, p):
    t = tf.tanh(x)
    basis = _jacobi_basis(t, 3, 1.0, 0.5)
    out = 0.0 * x
    for k, b in enumerate(basis):
        out = out + p[f"c{k}"] * b
    return out


_KAF_D = [-2.0 + 0.5 * i for i in range(9)]
_KAF_G = 1.0 / (6.0 * 0.25)


def _kaf(x, p):
    out = 0.0 * x
    for i, d in enumerate(_KAF_D):
        out = out + p[f"a{i}"] * tf.exp(-_KAF_G * tf.square(x - d))
    return out


_HTK_D = [-2.0, -1.2, -0.4, 0.4, 1.2, 2.0]
_HTK_NORM = sum(d * d for d in _HTK_D)


def _htk(x, p):
    out = 0.0 * x
    for i, d in enumerate(_HTK_D):
        out = out + p[f"a{i}"] * tf.tanh(d * x)
    return out


def _pau(x, p):
    ax = tf.abs(x)
    num = 0.0 * x
    pw = tf.ones_like(x)
    for k in range(6):
        num = num + p[f"a{k}"] * pw
        pw = pw * x
    den = tf.ones_like(x)
    pa = ax
    for k in range(1, 5):
        den = den + tf.abs(p[f"b{k}"]) * pa
        pa = pa * ax
    return num / den


_KAN_G = [-3.0 + float(i) for i in range(7)]


def _kan(x, p):
    spline = 0.0 * x
    for i, g in enumerate(_KAN_G):
        spline = spline + p[f"c{i}"] * _cubic_bspline(x - g)
    return p["wb"] * x * _sg(x) + p["ws"] * spline


_RKAN_S = [-3.0 + float(i) for i in range(5)]


def _relu_kan(x, p):
    out = p["wb"] * _relu(x)
    for i, s in enumerate(_RKAN_S):
        e = s + 4.0
        r = _relu(e - x) * _relu(x - s)
        out = out + p[f"c{i}"] * (r * r) * (16.0 / (4.0 ** 4))
    return out


def _bla(x, p):
    return (
        p["w0"] * x
        + p["w1"] * _relu(x)
        + p["w2"] * tf.tanh(x)
        + p["w3"] * _sg(x)
    )


def _uaf(x, p):
    inner = p["A"] * (p["p"] * (x + p["B"]) + p["C"] * x * x)
    return _sp(inner) - _sp(p["D"] * p["p"] * (x - p["B"]))


def _vaf(x, p):
    return p["a"] * _relu(x) + p["b"] * tf.tanh(p["c"] * x)


def _afu(x, p):
    out = 0.0 * x
    for h in range(4):
        out = out + p[f"v{h}"] * _relu(p[f"w{h}"] * x + p[f"b{h}"])
    return out


def _fab(x, p):
    bag = [_relu(x), tf.tanh(x), x * _sg(x), tf.nn.elu(x), tf.math.softsign(x)]
    out = 0.0 * x
    for i, f in enumerate(bag):
        out = out + p[f"w{i}"] * f
    return out


def _noisy(x, p, training, step):
    out = _relu(x)
    if training:
        out = out + 0.1 * tf.random.normal(tf.shape(x))
    return out


def _rnn_trainable(x, p):
    r = _sp(p["r"]) + 1e-3
    r_in = _relu(x)
    return tf.minimum(1.0, r_in / (r + _sp(p["l"]) * r_in))


_AFCS_PERIOD = 200.0


def _afcs(x, p, training, step):
    idx = tf.cast(tf.math.floormod(tf.floor(step / _AFCS_PERIOD), 4.0), tf.int32)
    return tf.switch_case(
        idx,
        [
            lambda: _relu(x),
            lambda: x * _sg(x),
            lambda: tf.nn.elu(x),
            lambda: tf.nn.gelu(x),
        ],
    )


def _gumbel_select(x, p, training, step):
    logits = tf.stack([p[f"l{i}"] for i in range(4)], axis=-1)
    tau = tf.maximum(0.3, 2.0 * tf.exp(-step / 2000.0))
    if training:
        u = tf.random.uniform(tf.shape(logits), 1e-6, 1.0)
        g = -tf.math.log(-tf.math.log(u))
        w = tf.nn.softmax((logits + g) / tau, axis=-1)
    else:
        w = tf.nn.softmax(logits / tau, axis=-1)
    bag = tf.stack([_relu(x), x * _sg(x), tf.nn.elu(x), tf.nn.gelu(x)], axis=-1)
    return tf.reduce_sum(bag * w, axis=-1)


def _quant_unit(x, bits):
    n = float(2 ** bits - 1)
    xc = tf.clip_by_value(x, 0.0, 1.0)
    return _ste(tf.round(xc * n) / n, xc)


def _binary_1bit(x, p):
    return _ste(tf.where(x >= 0.0, 1.0, -1.0), tf.clip_by_value(x, -1.0, 1.0))


def _ternary(x, p):
    hard = tf.where(x > 0.5, 1.0, tf.where(x < -0.5, -1.0, 0.0))
    return _ste(hard, tf.clip_by_value(x, -1.0, 1.0))


def _ternary_spike(x, p):
    hard = tf.where(x > 1.0, 1.0, tf.where(x < -1.0, -1.0, 0.0))
    return _ste(hard, tf.clip_by_value(x / 1.5, -1.0, 1.0))


def _heaviside_hard(x, thr=0.0):
    return tf.cast(x > thr, tf.float32)


def _sgs(x, p):
    scale = 1.0 / (tf.stop_gradient(tf.math.reduce_std(x)) + 1e-3)
    return _ste(_heaviside_hard(x), _sg(4.0 * scale * x))


def _type_b(x, p):
    re, im = _split(x)
    m = _cnorm(re, im)
    s = tf.tanh(m) / m
    return _merge(re * s, im * s)


def _complex_tanh(x, p):
    re, im = _split(x)
    re = tf.clip_by_value(re, -20.0, 20.0)
    d = tf.cosh(2.0 * re) + tf.cos(2.0 * im) + 1e-6
    return _merge(tf.sinh(2.0 * re) / d, tf.sin(2.0 * im) / d)


def _modrelu(x, p):
    re, im = _split(x)
    m = _cnorm(re, im)
    s = _relu(m + p["b"]) / m
    return _merge(re * s, im * s)


def _zrelu(x, p):
    re, im = _split(x)
    mask = tf.cast(tf.logical_and(re > 0.0, im > 0.0), tf.float32)
    return _merge(re * mask, im * mask)


def _cardioid(x, p):
    re, im = _split(x)
    m = _cnorm(re, im)
    s = 0.5 * (1.0 + re / m)
    return _merge(re * s, im * s)


def _rot_cardioid(x, p):
    re, im = _split(x)
    m = _cnorm(re, im)
    s = 0.5 * (1.0 + (re * tf.cos(p["phi"]) + im * tf.sin(p["phi"])) / m)
    return _merge(re * s, im * s)


def _mvn_continuous(x, p):
    re, im = _split(x)
    m = _cnorm(re, im)
    return _merge(re / m, im / m)


def _mvn_discrete(x, p):
    k = 8.0
    re, im = _split(x)
    m = _cnorm(re, im)
    ang = tf.math.floormod(tf.atan2(im, re), 2.0 * _PI)
    j = tf.floor(ang * k / (2.0 * _PI))
    hard = _merge(tf.cos(2.0 * _PI * j / k), tf.sin(2.0 * _PI * j / k))
    soft = _merge(re / m, im / m)
    return _ste(hard, soft)


def _complex_magnitude(x, p):
    re, im = _split(x)
    return _cnorm(re, im)


_reg("identity", "Linear", lambda x, p: x)
_reg("linear", "Linear", lambda x, p: p["a"] * x + p["b"], {"a": 1.0, "b": 0.0})
_reg("null_function", "Linear", lambda x, p: x * 0.0)

_reg(
    "binary_step",
    "Step",
    lambda x, p: _ste(_heaviside_hard(x), 0.5 * tf.clip_by_value(x, -1.0, 1.0) + 0.5),
)
_reg(
    "heaviside",
    "Step",
    lambda x, p: _ste(
        tf.where(x > 0.0, 1.0, tf.where(x < 0.0, 0.0, 0.5)), _sg(4.0 * x)
    ),
)
_reg("sign", "Step", lambda x, p: _ste(tf.sign(x), tf.tanh(x)))

_reg("sigmoid", "Sigmoid", lambda x, p: _sg(x))
_reg("scaled_sigmoid", "Sigmoid", lambda x, p: _sg(p["a"] * x), {"a": 2.0})
_reg("improved_sigmoid", "Sigmoid", _improved_sigmoid)
_reg("ts_sigmoid", "Sigmoid", lambda x, p: _ts_sigmoid(x))
_reg("siglin", "Sigmoid", lambda x, p: _sg(x) + 0.1 * x)
_reg(
    "sigmoid_gumbel",
    "Sigmoid",
    lambda x, p: tf.exp(-tf.exp(-tf.clip_by_value(x, -20.0, 20.0))),
)
_reg(
    "probit",
    "Sigmoid",
    lambda x, p: 0.5 * (1.0 + tf.math.erf(x / math.sqrt(2.0))),
)
_reg(
    "aranda_ordaz",
    "Sigmoid",
    lambda x, p: 1.0 - tf.pow(1.0 + 0.5 * tf.exp(tf.minimum(x, 20.0)), -2.0),
)

_reg("tanh", "Tanh", lambda x, p: tf.tanh(x))
_reg("scaled_tanh", "Tanh", lambda x, p: 1.7159 * tf.tanh(2.0 * x / 3.0))
_reg(
    "parameterized_tanh",
    "Tanh",
    lambda x, p: p["a"] * tf.tanh(p["b"] * x),
    {"a": 1.0, "b": 1.0},
)
_reg("ptanh", "Tanh", lambda x, p: tf.where(x > 0.0, tf.tanh(x), 0.25 * tf.tanh(x)))
_reg("smht", "Tanh", _smht)
_reg("lrtanh", "Tanh", lambda x, p: tf.tanh(x) + 0.1 * x)
_reg("tanh3", "Tanh", lambda x, p: 3.0 * tf.tanh(x / 3.0))
_reg("tanh36", "Tanh", lambda x, p: 3.0 * tf.tanh(x / 6.0))
_reg(
    "prppsg",
    "Tanh",
    lambda x, p: _relu(x) * _sg(p["a"] * x) + p["b"] * tf.minimum(x, 0.0),
    {"a": 1.0, "b": 0.1},
)
_reg("soft_clipping", "Soft", _soft_clip)
_reg("softsign", "Soft", lambda x, p: tf.math.softsign(x))
_reg("soft_root_sign", "Soft", _soft_root_sign)
_reg("satlin", "Saturating", lambda x, p: tf.clip_by_value(x, 0.0, 1.0))
_reg("modified_satlin", "Saturating", lambda x, p: tf.clip_by_value(x, -1.0, 1.0))
_reg("softmax", "Saturating", lambda x, p: tf.nn.softmax(x, axis=-1))

_reg(
    "dprelu",
    "Rectified",
    lambda x, p: tf.where(x >= 0.0, p["a"] * x, p["b"] * x),
    {"a": 1.0, "b": 0.01},
)
_reg("brelu", "Rectified", lambda x, p: tf.minimum(_relu(x), 2.0))
_reg("blrelu", "Rectified", _blrelu)
_reg("shifted_clipped_relu", "Rectified", lambda x, p: tf.clip_by_value(x - 0.5, 0.0, 5.5))
_reg("trec", "Rectified", lambda x, p: x * tf.cast(x > 0.5, tf.float32))
_reg("vrelu", "Rectified", lambda x, p: tf.abs(x))
_reg("bfire", "Rectified", _bfire)
_reg("bbfire", "Rectified", _bbfire)
_reg("app_relu", "Rectified", lambda x, p: 0.5 * (x + tf.sqrt(x * x + 0.01)))
_reg("rep_sigmoid", "Rectified", _rep_sigmoid, {"a": 1.0, "b": 1.0})
_reg(
    "apl",
    "Adaptive",
    _apl,
    {"a1": 0.0, "a2": 0.0, "b1": -0.5, "b2": 0.5},
)
_reg("maxout", "Adaptive", _maxout)

_reg("repu", "Power", lambda x, p: tf.pow(_relu(x), 1.5))
_reg("requ", "Power", lambda x, p: _relu(x) * _relu(x))
_reg("recu", "Power", lambda x, p: _relu(x) * _relu(x) * _relu(x))
_reg("quadratic", "Power", lambda x, p: x * x)
_reg(
    "plaf",
    "Power",
    lambda x, p: tf.where(tf.abs(x) > 1.0, x, x * tf.abs(x)),
)
_reg(
    "eplaf",
    "Power",
    lambda x, p: tf.where(tf.abs(x) > 1.0, tf.abs(x), x * x),
)
_reg(
    "oplaf",
    "Power",
    lambda x, p: tf.where(tf.abs(x) > 1.0, x, x * x * x),
)

_reg("rsigelu", "Exponential", _rsigelu)
_reg("rsigelud", "Exponential", _rsigelud)
_reg("softplus", "Soft", lambda x, p: _sp(x))
_reg("soft_plus_plus", "Soft", lambda x, p: _sp(x) + 0.1 * x - math.log(2.0))
_reg("rand_softplus", "Soft", _rand_softplus, ctx=True)

_reg("ts_swish", "SmoothGated", lambda x, p: x * _ts_sigmoid(x))
_reg("relu_swish", "SmoothGated", lambda x, p: tf.where(x >= 0.0, x * _sg(x), 0.0 * x))
_reg("elish", "SmoothGated", _elish)
_reg("smish", "SmoothGated", lambda x, p: x * tf.tanh(tf.math.log1p(_sg(x))))
_reg(
    "tanhexp",
    "SmoothGated",
    lambda x, p: x * tf.tanh(tf.exp(tf.minimum(x, 10.0))),
)
_reg(
    "acon",
    "SmoothGated",
    _acon,
    {"p1": 1.0, "p2": 0.0, "beta": 1.0},
)
_reg("zorro", "SmoothGated", lambda x, p: 0.5 * (_relu(x) + x * _sg(x)))
_reg(
    "lipschitz_swish",
    "SmoothGated",
    lambda x, p: x * _sg(x) / 1.0998,
)

_reg("sine", "Periodic", lambda x, p: tf.sin(x))
_reg("gaussian", "Radial", lambda x, p: tf.exp(-x * x))
_reg("grbf", "Radial", _grbf, {"c": 0.5, "s": 1.0})
_reg("multiquadratic", "Radial", lambda x, p: tf.sqrt(x * x + 1.0))
_reg("inverse_multiquadratic", "Radial", lambda x, p: tf.math.rsqrt(x * x + 1.0))
_reg("polyharmonic_spline", "Radial", _polyharmonic)

_reg("b_spline", "Basis", lambda x, p: 1.5 * _cubic_bspline(x))
_reg(
    "fourier_poly",
    "Basis",
    _fourier,
    {"a1": 1.0, "a2": 0.2, "a3": 0.1, "b1": 0.0, "b2": 0.2, "b3": 0.1},
)
_reg(
    "chebyshev_poly",
    "Basis",
    _chebyshev,
    {"c0": 0.0, "c1": 1.0, "c2": 0.1, "c3": 0.1},
)
_reg(
    "jacobi_poly",
    "Basis",
    _jacobi,
    {"c0": 0.0, "c1": 0.5, "c2": 0.05, "c3": 0.02},
)
_reg(
    "kaf",
    "Learnable",
    _kaf,
    {f"a{i}": d / 4.0 for i, d in enumerate(_KAF_D)},
)
_reg(
    "tanh_kernel",
    "Learnable",
    _htk,
    {f"a{i}": d / _HTK_NORM for i, d in enumerate(_HTK_D)},
)
_reg(
    "pau",
    "Learnable",
    _pau,
    {
        "a0": 0.02,
        "a1": 0.5,
        "a2": 0.25,
        "a3": 0.01,
        "a4": 0.0,
        "a5": 0.0,
        "b1": 0.01,
        "b2": 0.01,
        "b3": 0.01,
        "b4": 0.01,
    },
)
_reg(
    "kan_spline",
    "Learnable",
    _kan,
    {"wb": 1.0, "ws": 1.0, **{f"c{i}": 0.0 for i in range(7)}},
)
_reg(
    "relu_kan",
    "Learnable",
    _relu_kan,
    {"wb": 1.0, **{f"c{i}": 0.0 for i in range(5)}},
)
_reg(
    "bla",
    "Learnable",
    _bla,
    {"w0": 0.0, "w1": 1.0, "w2": 0.0, "w3": 0.0},
)
_reg(
    "uaf",
    "Learnable",
    _uaf,
    {"A": 1.0, "p": 1.0, "B": 0.0, "C": 0.0, "D": 0.0},
)
_reg("vaf", "Learnable", _vaf, {"a": 1.0, "b": 0.1, "c": 1.0})
_reg(
    "afu",
    "Learnable",
    _afu,
    {
        **{f"w{h}": v for h, v in enumerate([1.0, 1.0, -1.0, -1.0])},
        **{f"b{h}": v for h, v in enumerate([0.0, 0.5, 0.5, 0.0])},
        **{f"v{h}": v for h, v in enumerate([1.0, 0.0, 0.0, 0.0])},
    },
)
_reg("fab", "Learnable", _fab, {f"w{i}": 0.2 for i in range(5)})
_reg(
    "locally_adaptive",
    "Learnable",
    lambda x, p: tf.nn.elu(10.0 * p["a"] * x),
    {"a": 0.1},
)
_reg("noisy_relu", "Stochastic", _noisy, ctx=True)
_reg("rnn_trainable", "Learnable", _rnn_trainable, {"r": 0.5, "l": 0.5})
_reg("afcs", "Switching", _afcs, ctx=True)
_reg(
    "gumbel_select",
    "Switching",
    _gumbel_select,
    {f"l{i}": 0.0 for i in range(4)},
    ctx=True,
)
_reg(
    "eafo_crrelu",
    "Optimized",
    lambda x, p: _relu(x) + p["e"] * x * tf.exp(-0.5 * x * x),
    {"e": 0.1},
)
_reg("wafbc", "Optimized", lambda x, p: tf.minimum(x, 0.0))
_reg("evolved_max_x_sigmoid", "Evolved", lambda x, p: tf.maximum(x, _sg(x)))
_reg("evolved_cos_minus_x", "Evolved", lambda x, p: tf.cos(x) - x)
_reg("evolved_min_x_sin", "Evolved", lambda x, p: tf.minimum(x, tf.sin(x)))

_reg("dorefa_2bit", "Quantized", lambda x, p: _quant_unit(x, 2))
_reg("dorefa_4bit", "Quantized", lambda x, p: _quant_unit(x, 4))
_reg(
    "quant_8bit",
    "Quantized",
    lambda x, p: 6.0 * _quant_unit(x / 6.0, 8),
)
_reg("binary_1bit", "Quantized", _binary_1bit)
_reg("ternary_1_58bit", "Quantized", _ternary)

_reg(
    "binary_spike",
    "Spiking",
    lambda x, p: _ste(
        _heaviside_hard(x, 0.5), tf.clip_by_value(x - 0.5 + 0.5, 0.0, 1.0)
    ),
)
_reg("ternary_spike", "Spiking", _ternary_spike)
_reg(
    "superspike",
    "Spiking",
    lambda x, p: _ste(_heaviside_hard(x), x / (1.0 + 25.0 * tf.abs(x))),
)
_reg(
    "sigmoid_surrogate",
    "Spiking",
    lambda x, p: _ste(_heaviside_hard(x), _sg(4.0 * x)),
)
_reg(
    "fast_sigmoid_surrogate",
    "Spiking",
    lambda x, p: _ste(_heaviside_hard(x), x / (1.0 + 5.0 * tf.abs(x))),
)
_reg(
    "atan_surrogate",
    "Spiking",
    lambda x, p: _ste(_heaviside_hard(x), tf.atan(_PI * x) / _PI),
)
_reg(
    "boxcar_surrogate",
    "Spiking",
    lambda x, p: _ste(_heaviside_hard(x), tf.clip_by_value(x + 0.5, 0.0, 1.0)),
)
_reg(
    "learnable_surrogate",
    "Spiking",
    lambda x, p: _ste(_heaviside_hard(x), _sg(p["k"] * x)),
    {"k": 4.0},
)
_reg("sgs_surrogate", "Spiking", _sgs)

_reg("type_b_split", "Complex", _type_b, div=1)
_reg("complex_tanh", "Complex", _complex_tanh)
_reg("modrelu", "Complex", _modrelu, {"b": -0.3}, div=2)
_reg("zrelu", "Complex", _zrelu)
_reg("cardioid", "Complex", _cardioid)
_reg("rotated_cardioid", "Complex", _rot_cardioid, {"phi": 0.0}, div=2)
_reg("mvn_continuous", "Complex", _mvn_continuous)
_reg("mvn_discrete", "Complex", _mvn_discrete)
_reg("complex_magnitude", "Complex", _complex_magnitude)


@tf.keras.utils.register_keras_serializable(package="neurolens")
class RegisteredActivation(tf.keras.layers.Layer):
    def __init__(self, key: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.key = str(key)
        self._spec = REGISTRY[self.key]
        self._pnames = list(self._spec.params.keys())
        self._counter = None

    def build(self, input_shape) -> None:
        shape = tf.TensorShape(input_shape)
        c = int(shape[-1]) // self._spec.div
        for pname, init in self._spec.params.items():
            var = self.add_weight(
                name=pname,
                shape=(c,),
                initializer=tf.keras.initializers.Constant(init),
                trainable=True,
            )
            setattr(self, f"p_{pname}", var)
        if self._spec.ctx:
            self._counter = self.add_weight(
                name="step",
                shape=(),
                initializer="zeros",
                trainable=False,
            )
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = tf.cast(inputs, tf.float32)
        p = {n: tf.cast(getattr(self, f"p_{n}"), tf.float32) for n in self._pnames}
        if self._spec.ctx:
            step = tf.cast(self._counter, tf.float32)
            y = self._spec.fn(x, p, bool(training), step)
            if training:
                self._counter.assign_add(1.0)
        else:
            y = self._spec.fn(x, p)
        return tf.cast(y, inputs.dtype)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"key": self.key})
        return cfg


@tf.keras.utils.register_keras_serializable(package="neurolens")
class DyReLU(tf.keras.layers.Layer):
    def __init__(self, k: int = 2, reduction: int = 4, **kwargs) -> None:
        super().__init__(**kwargs)
        self.k = int(k)
        self.reduction = int(reduction)
        self.fc1 = None
        self.fc2 = None

    def build(self, input_shape) -> None:
        shape = tf.TensorShape(input_shape)
        c = int(shape[-1])
        hidden = max(4, c // self.reduction)
        self.fc1 = tf.keras.layers.Dense(hidden, activation="relu")
        self.fc2 = tf.keras.layers.Dense(
            2 * self.k * c, kernel_initializer="zeros"
        )
        self.fc1.build((None, c))
        self.fc2.build((None, hidden))
        super().build(input_shape)

    def call(self, inputs):
        x = tf.cast(inputs, tf.float32)
        c = int(x.shape[-1])
        spatial = x.shape.rank == 4
        ctx = tf.reduce_mean(x, axis=[1, 2]) if spatial else x
        theta = 2.0 * _sg(self.fc2(self.fc1(ctx))) - 1.0
        theta = tf.reshape(theta, [-1, 2 * self.k, c])
        init_a = [1.0] + [0.0] * (self.k - 1)
        outs = []
        for i in range(self.k):
            a = init_a[i] + 0.5 * theta[:, i, :]
            b = 0.5 * theta[:, self.k + i, :]
            if spatial:
                a = a[:, None, None, :]
                b = b[:, None, None, :]
            outs.append(a * x + b)
        y = tf.reduce_max(tf.stack(outs, axis=0), axis=0)
        return tf.cast(y, inputs.dtype)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"k": self.k, "reduction": self.reduction})
        return cfg


FAMILY_OF = {name: spec.family for name, spec in REGISTRY.items()}
FAMILY_OF["dy_relu"] = "Adaptive"

ALL_NEW_ACTIVATIONS = [(spec.family, name) for name, spec in REGISTRY.items()]
ALL_NEW_ACTIVATIONS.insert(
    next(i for i, (f, _) in enumerate(ALL_NEW_ACTIVATIONS) if f == "Power"),
    ("Adaptive", "dy_relu"),
)


def build_registered_activation(key: str, name: str):
    key = resolve_alias(key)
    if key in {"dy_relu", "dyrelu"}:
        return DyReLU(name=name)
    if key in REGISTRY:
        return RegisteredActivation(key, name=name)
    return None
