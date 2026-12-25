"""Behavior cloning of scripted recordings (actor + central critic).

The actor is trained with cross-entropy on the three action heads over live
teacher ships; the critic is trained with 0.5 x squared error against the
recorded returns.  One optimizer step consumes one padded time window from one
shard; the GRU carry starts at zero for every window.  Adam uses a 3e-4
learning rate.
"""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from navaltrain.network import Actor, Critic, PolicyLogits
from navalsim.policy_io import ShipInputs

DEFAULT_CHECKPOINT = "checkpoints/bc.msgpack"
DEFAULT_WINDOW = 32


def _as_batch(batch, offset, window):
    """Crop or zero-pad one Batch sequence to a fixed leading window."""
    own = jnp.asarray(batch.inputs.own)
    entities = jnp.asarray(batch.inputs.entities)
    present = jnp.asarray(batch.inputs.present, bool)
    torpedoes = jnp.asarray(batch.inputs.torpedoes)
    target_mask = jnp.asarray(batch.inputs.target_mask, bool)
    global_state = jnp.asarray(batch.global_state)
    turn = jnp.asarray(batch.action.turn)
    speed = jnp.asarray(batch.action.speed)
    target = jnp.asarray(batch.action.target)
    alive = jnp.asarray(batch.alive, bool)
    reset = jnp.asarray(batch.reset, bool)
    returns = jnp.asarray(batch.returns, jnp.float32)
    side_value = jnp.asarray(getattr(batch, "side", 0), jnp.int32)
    side = None if side_value.ndim == 0 else side_value

    length = own.shape[0]
    if length >= window:
        start = int(offset)
        stop = start + window
        own = own[start:stop]
        entities = entities[start:stop]
        present = present[start:stop]
        torpedoes = torpedoes[start:stop]
        target_mask = target_mask[start:stop]
        global_state = global_state[start:stop]
        turn = turn[start:stop]
        speed = speed[start:stop]
        target = target[start:stop]
        alive = alive[start:stop]
        reset = reset[start:stop]
        returns = returns[start:stop]
        if side is not None:
            side = side[start:stop]
    else:
        pad = window - length

        def pad_leading(x, value=0):
            widths = [(0, pad)] + [(0, 0)] * (x.ndim - 1)
            return jnp.pad(x, widths, constant_values=value)

        own = pad_leading(own)
        entities = pad_leading(entities)
        present = pad_leading(present, False)
        torpedoes = pad_leading(torpedoes)
        target_mask = pad_leading(target_mask, False)
        global_state = pad_leading(global_state)
        turn = pad_leading(turn)
        speed = pad_leading(speed)
        target = pad_leading(target)
        alive = pad_leading(alive, False)
        reset = pad_leading(reset, False)
        returns = pad_leading(returns)
        if side is not None:
            side = pad_leading(side)
    if side is None:
        side = jnp.full((window,), side_value, jnp.int32)

    return {
        "own": own,
        "entities": entities,
        "present": present,
        "torpedoes": torpedoes,
        "target_mask": target_mask,
        "global_state": global_state,
        "turn": turn,
        "speed": speed,
        "target": target,
        "alive": alive,
        "reset": reset,
        "returns": returns,
        "side": side,
    }


def _actor_logits(actor, params, window):
    n = window["own"].shape[1]
    carry0 = jnp.zeros((n, actor.width), jnp.float32)

    def step(carry, xs):
        own, entities, present, torpedoes, target_mask, reset = xs
        inputs = ShipInputs(own=own, entities=entities, present=present,
                            torpedoes=torpedoes, target_mask=target_mask)
        logits, new_carry = actor.apply(params, inputs, carry, reset)
        return new_carry, logits

    xs = (window["own"], window["entities"], window["present"],
          window["torpedoes"], window["target_mask"], window["reset"])
    _, logits = jax.lax.scan(step, carry0, xs)
    return logits


def actor_logits(actor, params, batch):
    """Logits for every step of one unpadded Batch sequence (for evaluation)."""
    window = _as_batch(batch, 0, jnp.asarray(batch.inputs.own).shape[0])
    return _actor_logits(actor, params, window)


def _loss_and_metrics(actor, critic, params, window):
    logits = _actor_logits(actor, params["actor"], window)
    logp_turn = jax.nn.log_softmax(logits.turn, axis=-1)
    logp_speed = jax.nn.log_softmax(logits.speed, axis=-1)
    logp_target = jax.nn.log_softmax(logits.target, axis=-1)

    ce_turn = -jnp.take_along_axis(
        logp_turn, window["turn"][..., None], axis=-1)[..., 0]
    ce_speed = -jnp.take_along_axis(
        logp_speed, window["speed"][..., None], axis=-1)[..., 0]
    ce_target_each = -jnp.take_along_axis(
        logp_target, window["target"][..., None], axis=-1)[..., 0]
    ce_target = ce_target_each.mean(axis=-1)

    alive = window["alive"].astype(jnp.float32)
    denom = jnp.maximum(alive.sum(), 1.0)
    actor_loss = (((ce_turn + ce_speed + ce_target) * alive).sum()) / denom

    values = critic.apply(params["critic"], window["global_state"],
                          window["side"])
    value_error = ((values[:, None] - window["returns"]) ** 2) * alive
    value_loss = value_error.sum() / denom

    loss = actor_loss + 0.5 * value_loss
    metrics = {
        "loss": loss,
        "actor_loss": actor_loss,
        "value_loss": value_loss,
    }
    return loss, metrics


def save_checkpoint(path, params, *, step=0, settings_hashes=None):
    payload = {
        "actor": params["actor"],
        "critic": params["critic"],
        "step": int(step),
    }
    if settings_hashes is not None:
        payload["settings_hashes"] = json.dumps(
            {str(k): str(v) for k, v in dict(settings_hashes).items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(flax.serialization.msgpack_serialize(payload))


def load_checkpoint(path):
    data = flax.serialization.msgpack_restore(Path(path).read_bytes())
    if "settings_hashes" in data:
        hashes = data["settings_hashes"]
        if isinstance(hashes, (bytes, bytearray)):
            hashes = hashes.decode("utf-8")
        if isinstance(hashes, str):
            data["settings_hashes"] = json.loads(hashes)
    return data


def train_bc(batches, key, steps, *, window=DEFAULT_WINDOW, actor=None,
             critic=None, checkpoint_path=None, settings_hashes=None,
             learning_rate=3e-4, log_every=0):
    """Behavior-clone a recording stream and return ``{"actor", "critic"}`` params.

    ``batches`` is either one ``Batch`` sequence or a re-iterable collection
    (e.g. a list of batches or a dataset object).  Each step draws one window
    from the next sequence (restarting the collection at epoch boundaries).
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    if window <= 0:
        raise ValueError("window must be positive")
    actor = actor or Actor()
    critic = critic or Critic()

    from navaltrain.record import Batch

    if isinstance(batches, Batch):
        iterator = iter([batches])
        one_shot = False
        restart = lambda: iter([batches])
    else:
        iterator = iter(batches)
        one_shot = iterator is batches
        restart = lambda: iter(batches)

    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2 ** 31 - 1)))
    params = None
    opt_state = None
    optimizer = optax.adam(learning_rate)

    @jax.jit
    def update(params, opt_state, window_data):
        def objective(p):
            return _loss_and_metrics(actor, critic, p, window_data)

        (loss, metrics), grads = jax.value_and_grad(objective, has_aux=True)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        metrics = dict(metrics)
        metrics["loss"] = loss
        return new_params, new_opt_state, metrics

    for step in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            if one_shot:
                raise ValueError("batches exhausted before steps completed")
            iterator = restart()
            try:
                batch = next(iterator)
            except StopIteration:
                raise ValueError("batches iterator is empty")
        length = int(np.asarray(batch.inputs.own).shape[0])
        if length >= window:
            offset = int(rng.integers(0, length - window + 1))
        else:
            offset = 0
        window_data = _as_batch(batch, offset, window)

        if params is None:
            init_key_a, init_key_c = jax.random.split(key)
            carry = jnp.zeros(window_data["own"].shape[:-1] + (actor.width,),
                              jnp.float32)
            params = {
                "actor": actor.init(init_key_a, ShipInputs(
                    own=window_data["own"],
                    entities=window_data["entities"],
                    present=window_data["present"],
                    torpedoes=window_data["torpedoes"],
                    target_mask=window_data["target_mask"],
                ), carry, window_data["reset"]),
                "critic": critic.init(
                    init_key_c, window_data["global_state"], window_data["side"]),
            }
            opt_state = optimizer.init(params)

        params, opt_state, metrics = update(params, opt_state, window_data)
        if log_every and (step + 1) % log_every == 0:
            values = {name: float(jax.device_get(value_))
                      for name, value_ in metrics.items()}
            print(f"step {step + 1}/{steps} loss={values['loss']:.4f} "
                  f"actor={values['actor_loss']:.4f} "
                  f"value={values['value_loss']:.4f}", flush=True)

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, params, step=steps,
                        settings_hashes=settings_hashes)
    return params


class ScenarioEpochs:
    """Re-iterable stream interleaving shards from several scenario recordings."""

    def __init__(self, root, scenarios):
        self.root = Path(root)
        self.scenarios = tuple(scenarios)

    def __iter__(self):
        from navaltrain.record import load_shards

        iterators = [iter(load_shards(self.root, scenario))
                     for scenario in self.scenarios]
        active = list(range(len(iterators)))
        while active:
            for index in list(active):
                try:
                    yield next(iterators[index])
                except StopIteration:
                    active.remove(index)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", default="recordings")
    parser.add_argument("--scenarios", nargs="*",
                        default=["destroyer_duel", "flotilla_action"])
    parser.add_argument("--out", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from navaltrain.record import settings_hash

    # Validate each recording's settings hash before spending time training.
    hashes = {scenario: settings_hash(scenario) for scenario in args.scenarios}
    for scenario in args.scenarios:
        from navaltrain.record import load_shards

        iterator = load_shards(args.recordings, scenario)
        try:
            next(iterator)
        except StopIteration:
            raise ValueError(f"no shards found for {scenario} in {args.recordings}")
    stream = ScenarioEpochs(args.recordings, args.scenarios)
    key = jax.random.PRNGKey(args.seed)
    params = train_bc(
        stream, key, args.steps, window=args.window,
        checkpoint_path=args.out, settings_hashes=hashes,
        log_every=args.log_every,
    )
    print(json.dumps({
        "checkpoint": str(args.out),
        "steps": args.steps,
        "window": args.window,
        "scenarios": list(args.scenarios),
    }, indent=2))


if __name__ == "__main__":
    main()
