from helpers import X0, Y0, advance, blank, place, scout_sees_enemy, two_ships
from navalsim.sighting import shared_contacts, update_contacts, visible


def moved(state, slot, y):
    return state._replace(pos=state.pos.at[slot, 1].set(y))


def test_radius_edge():                      # radius 20_000
    assert visible(two_ships(19_999))[0, 50]
    assert not visible(two_ships(20_001))[0, 50]


def test_night_radius():                     # radius 5_000
    assert visible(two_ships(4_999, night=True))[0, 50]
    assert not visible(two_ships(5_001, night=True))[0, 50]


def test_observer_radius_is_what_counts():
    state = place(place(blank(), 0), 50, y=Y0 + 10_000, spot_day_m=5_000)
    sees = visible(state)
    assert sees[0, 50] and not sees[50, 0]


def test_friendlies_are_always_visible():
    state = place(place(blank(), 0), 1, y=Y0 + 70_000)
    assert visible(state)[0, 1] and visible(state)[1, 0]


def test_sunk_ships_are_never_seen():
    state = two_ships(1_000, enemy_alive=False)
    assert not visible(state)[0, 50] and not visible(state)[50, 0]


def test_withdrawn_ships_neither_see_nor_are_seen():
    state = two_ships(1_000)
    state = state._replace(withdrawn=state.withdrawn.at[50].set(True))
    assert not visible(state)[0, 50] and not visible(state)[50, 0]


def test_shared_contact_is_60s_late():
    s = scout_sees_enemy()
    assert not shared_contacts(advance(s, steps=2)).known[0, 50]
    c = shared_contacts(advance(s, steps=3))
    assert c.known[0, 50] and c.age_s[0, 50] == 60


def test_lost_contact_keeps_last_known_position_and_ages():
    s = moved(scout_sees_enemy(), 50, Y0 + 60_000)     # slips out of sight
    c = shared_contacts(advance(s, steps=6))
    assert c.known[0, 50]
    assert c.pos[0, 50, 1] == Y0 + 10_000 and c.pos[0, 50, 0] == X0
    assert c.age_s[0, 50] == 120


def test_resighting_replaces_the_old_position():
    s = advance(scout_sees_enemy(), steps=4)
    s = advance(moved(s, 50, Y0 + 12_000), steps=4)
    c = shared_contacts(s)
    assert c.pos[0, 50, 1] == Y0 + 12_000 and c.age_s[0, 50] == 60


def test_contacts_hold_only_enemies():
    s = place(two_ships(10_000), 1, y=Y0 + 500)
    c = shared_contacts(advance(update_contacts(s), steps=3))
    assert c.known[0, 50] and c.known[1, 0] and c.known[1, 1]
    assert not c.known[0, 0] and not c.known[0, 1] and not c.known[1, 50]
    assert int(c.known.sum()) == 3


def test_sunk_enemy_leaves_the_shared_picture():
    s = advance(scout_sees_enemy(), steps=3)
    s = s._replace(alive=s.alive.at[50].set(False))
    c = shared_contacts(s)
    assert not c.known[0, 50] and not c.pos[0, 50].any() and c.age_s[0, 50] == 0
