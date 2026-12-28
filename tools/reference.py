"""Writes tests/reference.json: the same small nets trained by JAX and Optax.

JAX finds the gradients by automatic differentiation and Optax takes the steps,
so neither shares anything with the code in src/net.
Needs: pip install jax optax numpy. Run: python tools/reference.py
"""
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_enable_x64", True)
F = {
    "sigmoid": jax.nn.sigmoid,
    "tanh": jnp.tanh,
    "relu": jax.nn.relu,
    "leaky": lambda z: jax.nn.leaky_relu(z, 0.01),
}


def loss(params, xs, ys, f):
    a = xs
    for k, (w, b) in enumerate(params):
        z = a @ w.T + b
        a = f(z) if k < len(params) - 1 else z
    return optax.softmax_cross_entropy_with_integer_labels(a, ys).mean()


def step_rule(kind, rate, decay):
    # L2 on the weights only, never on the biases, added before the optimiser.
    mask = lambda p: [(True, False) for _ in p]
    core = {"sgd": optax.sgd(rate), "momentum": optax.sgd(rate, momentum=0.9), "adam": optax.adam(rate)}[kind]
    return optax.chain(optax.add_decayed_weights(decay, mask=mask), core)


rng = np.random.default_rng(7)
cases = []
for activation, kind, rate, decay in [
    ("sigmoid", "sgd", 0.5, 0.0), ("tanh", "momentum", 0.1, 0.0), ("relu", "adam", 0.01, 0.0),
    ("leaky", "adam", 0.02, 0.01), ("tanh", "sgd", 0.2, 0.05), ("relu", "momentum", 0.05, 0.001),
]:
    sizes = [3, 5, 4, 3]
    params = [(jnp.array(rng.normal(size=(o, i)) * 0.6), jnp.array(rng.normal(size=o) * 0.2)) for i, o in zip(sizes, sizes[1:])]
    case = {"sizes": sizes, "activation": activation, "optimiser": kind, "rate": rate, "decay": decay,
            "startWeights": [w.ravel().tolist() for w, _ in params], "startBiases": [b.tolist() for _, b in params],
            "batches": [], "losses": []}
    rule = step_rule(kind, rate, decay)
    state = rule.init(params)
    grad = jax.jit(jax.value_and_grad(lambda p, x, y: loss(p, x, y, F[activation])))
    for n in range(25):
        size = 4 if n % 5 else 3  # the last batch of a round can be smaller
        xs, ys = rng.normal(size=(size, 3)), rng.integers(0, 3, size=size)
        value, g = grad(params, jnp.array(xs), jnp.array(ys))
        change, state = rule.update(g, state, params)
        params = optax.apply_updates(params, change)
        case["batches"].append([[x.tolist(), int(y)] for x, y in zip(xs, ys)])
        case["losses"].append(float(value))
    case["endWeights"] = [w.ravel().tolist() for w, _ in params]
    case["endBiases"] = [b.tolist() for _, b in params]
    cases.append(case)

out = pathlib.Path(__file__).parent.parent / "tests" / "reference.json"
out.write_text(json.dumps(cases) + "\n")
print(out, len(cases), "cases")
