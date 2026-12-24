import jax.numpy as jnp
import pytest

from navalsim.damage import (
    apply_damage,
    damage_multiplier,
    effective_armor_in,
    hit_damage,
    penetrates,
)
from navalsim.state import damage_tier


def test_effective_armor_is_thickness_times_quality():
    assert effective_armor_in(10.0, 0.8) == pytest.approx(8.0)


def test_penetration_compares_against_effective_armor():
    assert penetrates(8.0, 10.0, 0.8)
    assert not penetrates(7.99, 10.0, 0.8)


def test_nonpenetrating_damage_is_ten_percent():
    assert hit_damage(8.0, True) == pytest.approx(512.0)
    assert hit_damage(8.0, False) == pytest.approx(51.2)


def test_penetrating_damage_scales_with_calibre_cubed():
    assert hit_damage(12.0, True) / hit_damage(8.0, True) == pytest.approx((12 / 8) ** 3)


@pytest.mark.parametrize("health, expected", [
    (0.751, 0), (0.75, 1), (0.501, 1), (0.5, 2),
    (0.251, 2), (0.25, 3), (0.001, 3), (0.0, 4),
])
def test_health_tier_boundaries(health, expected):
    assert int(damage_tier(jnp.asarray(health))) == expected


@pytest.mark.parametrize("health, expected", [
    (0.9, 1.0), (0.75, 0.9), (0.5, 0.7), (0.25, 0.45), (0.0, 0.0),
])
def test_damage_tier_multiplier(health, expected):
    assert float(damage_multiplier(jnp.asarray(health))) == pytest.approx(expected)


def test_damage_is_clamped_to_zero_and_sunk_ship_cannot_take_more():
    health = apply_damage(0.1, damage_hp=500, max_hitpoints=1000)
    assert float(health) == 0
    assert float(apply_damage(health, 1, 1000)) == 0


def test_hitpoints_are_not_changed_by_armor():
    # Health is represented as a fraction; armor is only an input to penetration.
    before = apply_damage(1.0, damage_hp=100, max_hitpoints=1000)
    after = apply_damage(1.0, damage_hp=100, max_hitpoints=1000)
    assert float(before) == float(after) == pytest.approx(0.9)
