"""Fixed two-skill dynamic Bayesian network. No rater, logits or parameter fitting."""
from itertools import product
import json


def probability(value, p):
    return p if value else 1.0 - p


def predict(answer, *, linked=True, forgetting=True):
    """Enumerate four binary latent variables and condition only on the first answer."""
    if answer not in ("correct", "incorrect", "missing"):
        raise ValueError("Select correct, incorrect or missing")
    retention = .95 if forgetting else 1.
    out = dict(a1=0., b1=0., a2=0., b2=0., correct=0.)
    total = 0.
    for a1, b1, a2, b2 in product((0, 1), repeat=4):
        prior = probability(a1, .4) * probability(b1, .3)
        observation = (1. if answer == "missing" else
                       probability(answer == "correct", .9 if a1 else .2))
        # Removing the edge preserves the marginal acquisition probability at
        # this first transition: .4 * .60 + .6 * .10 = .30.
        acquisition = (.6 if a1 else .1) if linked else .3
        transition = (probability(a2, retention if a1 else .2) *
                      probability(b2, retention if b1 else acquisition))
        weight = prior * observation * transition
        total += weight
        for key, value in zip(out, (a1, b1, a2, b2, .9 if b2 else .2), strict=True):
            out[key] += weight * value
    return {key: value / total for key, value in out.items()}


def cases():
    return [{"answer": answer, "linked": linked, "forgetting": forgetting,
             **predict(answer, linked=linked, forgetting=forgetting)}
            for linked, forgetting, answer in product(
                (True, False), (True, False), ("correct", "incorrect", "missing"))]


if __name__ == "__main__":
    print(json.dumps(cases(), indent=2))
