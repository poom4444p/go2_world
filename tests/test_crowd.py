"""People making way for the dog (go2_world/crowd.py)."""
import math
import threading

import mujoco
import pytest

from go2_world import crowd
from go2_world.crowd import DOG_R, MIN_GAP, RADIUS, Movers, Walker

DT = 0.01
DOG_Z = 0.30                     # the trunk standing on floor 1


def walk(w, seconds, dog=None, room=None):
    """Tick w for `seconds`; the positions it went through."""
    return [w.tick(DT, dog, room) for _ in range(round(seconds / DT))]


def gap(p, dog):
    return math.hypot(p[0] - dog[0], p[1] - dog[1]) - RADIUS - DOG_R


def test_without_the_dog_still_back_and_forth_at_its_speed():
    w = Walker(1, 0.7, 6.0, 16.0, 1.0)
    xs = [p[0] for p in walk(w, 25.0)]
    assert min(xs) >= 6.0 and max(xs) <= 16.0 and max(xs) > 15.9 and min(xs) < 6.1
    assert all(abs(b - a) <= 1.0 * DT + 1e-9 for a, b in zip(xs, xs[1:]))
    assert {p[1] for p in walk(w, 1.0)} == {0.7}


def test_phase_starts_part_way_along_and_on_the_way_back():
    w = Walker(1, 0.0, 0.0, 10.0, 1.0, phase=0.75)     # 15 m of 20: on the way back
    assert w.pos()[0] == pytest.approx(5.0) and w.u == -1.0


def test_steps_away_from_the_dog_and_walks_past_slowly():
    dog = (10.0, 0.0, DOG_Z)                          # standing in the middle of the corridor
    w = Walker(1, 0.5, 6.0, 16.0, 1.0)
    path = walk(w, 12.0, dog, room=lambda side: 0.9)  # 0.9 m free either way
    alongside = [p for p in path if abs(p[0] - dog[0]) < 0.3]
    assert alongside, "it never got past the dog"
    aside = min(crowd.SIDE_M, 0.9 - RADIUS - crowd.WALL_KEEP)          # as far as the room allows
    assert min(p[1] for p in alongside) >= 0.5 + aside - 1e-6           # stepped away (+y)
    assert all(gap(p, dog) >= MIN_GAP - 1e-6 for p in path)
    speeds = [abs(b[0] - a[0]) / DT for a, b in zip(path, path[1:]) if abs(a[0] - dog[0]) < 0.3]
    assert max(speeds) <= crowd.PASS_V + 1e-6
    assert path[-1][1] == pytest.approx(0.5, abs=0.1)  # past it: back to the lane (SIDE_V)


def test_the_side_step_is_only_as_far_as_the_room():
    dog = (10.0, 0.0, DOG_Z)
    w = Walker(1, 0.7, 6.0, 16.0, 1.0)
    path = walk(w, 4.0, dog, room=lambda side: 0.5 if side > 0 else 3.0)
    assert max(p[1] for p in path) <= 0.7 + 0.5 - RADIUS - crowd.WALL_KEEP + 1e-9


def test_no_room_to_pass_stops_short_then_turns_back():
    dog = (10.0, 0.3, DOG_Z)                          # the dog on the person's line, no room
    w = Walker(1, 0.3, 6.0, 16.0, 1.0)
    path = walk(w, 7.0, dog, room=lambda side: RADIUS)    # slows, stops, stands
    stop = path[-1]
    assert stop[0] < dog[0] and gap(stop, dog) >= MIN_GAP
    assert walk(w, 0.5, dog, lambda side: RADIUS)[-1][0] == pytest.approx(stop[0], abs=1e-6)
    later = walk(w, crowd.GIVE_UP_S + 3.0, dog, lambda side: RADIUS)
    assert min(p[0] for p in later) < stop[0] - 0.5                 # went back the way it came
    assert all(gap(p, dog) >= MIN_GAP - 1e-6 for p in path + later)


def test_never_closes_on_the_dog_even_when_it_steps_in():
    w = Walker(1, 0.0, 6.0, 16.0, 1.0)
    walk(w, 2.0)                                      # at x 8, walking +x
    dog = (w.x + RADIUS + DOG_R + MIN_GAP + 0.02, 0.0, DOG_Z)   # right in front, suddenly
    path = walk(w, 3.0, dog, room=lambda side: 0.0)
    assert all(gap(p, dog) >= MIN_GAP - 1e-6 for p in path)


def test_the_dog_on_another_floor_or_behind_is_no_reason_to_stop():
    w = Walker(1, 0.0, 6.0, 16.0, 1.0)
    upstairs = (9.0, 0.0, crowd.FLOOR_HEIGHT + DOG_Z)
    assert w.aim(upstairs, None) == (1.0, 0.0)
    behind = (w.x - 2.0, 0.0, DOG_Z)
    assert w.aim(behind, None) == (1.0, 0.0)


def test_speed_and_side_step_change_smoothly():
    dog = (10.0, 0.0, DOG_Z)
    w = Walker(1, 0.5, 6.0, 16.0, 1.0)
    path = walk(w, 12.0, dog, room=lambda side: 0.9)
    for a, b in zip(path, path[1:]):
        assert abs(b[0] - a[0]) <= 1.0 * DT + 1e-9
        assert abs(b[1] - a[1]) <= crowd.SIDE_V * DT + 1e-9


WALLED = """<mujoco><worldbody>
  <geom name="floor" type="plane" size="20 20 0.1"/>
  <geom name="wall_n" type="box" pos="0 1.4 1" size="20 0.05 1"/>
  <body name="dog" pos="5 0 0.3"><freejoint/><geom type="box" size="0.35 0.15 0.1"/></body>
  {people}
</worldbody></mujoco>"""


def test_movers_find_the_wall_and_the_dog_in_the_scene():
    m = mujoco.MjModel.from_xml_string(WALLED.format(people=crowd.people_xml()))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    movers = Movers(m, d, threading.Lock(), 1)
    assert movers.dog() == pytest.approx((5.0, 0.0, 0.3))
    w = movers.walkers[0]
    w.x, w.y = 0.0, 0.7
    d.mocap_pos[movers.mocap[0]] = w.pos()
    mujoco.mj_forward(m, d)
    assert movers.room(0, w, +1.0) == pytest.approx(1.4 - 0.05 - 0.7, abs=1e-6)   # its own capsule skipped
    assert movers.room(0, w, -1.0) == math.inf


def test_keeping_right_they_walk_on_the_right_of_their_way():
    east = Walker(1, 0.7, 6.0, 16.0, 1.0, keep_right=True)            # going +x first
    assert east.u > 0 and east.y == -0.7                              # +x: right is -y
    west = Walker(1, 0.7, 16.0, 6.0, 1.0, keep_right=True)            # going -x first
    assert west.u < 0 and west.y == 0.7


def test_keeping_right_they_cross_over_after_turning_round():
    w = Walker(1, 0.7, 6.0, 16.0, 1.0, keep_right=True)
    w.x = 15.95
    for _ in range(400):                                             # 4 s at 10 ms
        w.tick(0.01)
    assert w.u < 0 and abs(w.y - 0.7) < 1e-9                         # back west, on the north side


@pytest.mark.parametrize("dog_x, yaw", [(10.6, math.pi), (11.0, math.pi), (11.4, 0.0)])
def test_crossing_over_after_turning_round_never_closes_on_the_dog(dog_x, yaw):
    # A dog standing near a lane's end, on the side they cross over to:
    # the crossing came to 0.54 m centre to centre (HIL floor 3, person 8).
    dog = (dog_x, 0.3, DOG_Z)
    w = Walker(1, 0.6, 5.0, 12.0, 0.8, keep_right=True)
    w.x = 8.0
    path = [w.tick(DT, dog, lambda side: 1.4 - side * (w.y + w.o), dog_yaw=yaw)
            for _ in range(round(40.0 / DT))]
    assert w.u < 0, "it never turned round"
    assert all(gap(p, crowd.party_point(dog, yaw, p[0], p[1])) >= MIN_GAP - 1e-6 for p in path)


def test_fixed_lanes_unless_asked():
    w = Walker(1, 0.7, 16.0, 6.0, 1.0)
    assert w.y == 0.7
    for _ in range(100):
        w.tick(0.01)
    assert w.y == 0.7


def walk_with_dog(w, seconds, dog0, dog_v, room):
    """Tick w beside a dog walking at dog_v from dog0; (person, dog) positions."""
    out, (x, y, z) = [], dog0
    for _ in range(round(seconds / DT)):
        x, y = x + dog_v[0] * DT, y + dog_v[1] * DT
        out.append((w.tick(DT, (x, y, z), room, dog_v), (x, y)))
    return out


def test_overtakes_a_dog_going_its_way_at_its_own_pace():
    w = Walker(1, -0.6, 6.0, 30.0, 1.0)                 # going +x, on the right (-y)
    # the corridor's other half free: 2 m from the lane to the far wall
    path = walk_with_dog(w, 25.0, (9.0, -0.6, DOG_Z), (0.5, 0.0), room=lambda side: 2.0)
    passed = [k for k, (p, d) in enumerate(path) if p[0] > d[0] + 1.0]
    assert passed, "it never got past the dog"
    alongside = [p for p, d in path if abs(p[0] - d[0]) < 0.3]
    assert min(p[1] for p in alongside) >= -0.6 + crowd.SIDE_M - 1e-6   # stepped out (+y)
    speeds = [abs(b[0][0] - a[0][0]) / DT for a, b in zip(path, path[1:])
              if abs(a[0][0] - a[1][0]) < 0.3]
    assert max(speeds) > crowd.PASS_V + 0.3            # its own pace, not PASS_V
    assert all(gap(p, (d[0], d[1])) >= MIN_GAP - 1e-6 for p, d in path)


def test_no_room_to_overtake_follows_at_the_dogs_pace():
    w = Walker(1, -0.3, 6.0, 30.0, 1.0)
    path = walk_with_dog(w, 15.0, (9.0, -0.3, DOG_Z), (0.5, 0.0), room=lambda side: RADIUS)
    late = path[len(path) // 2:]
    v = [(b[0][0] - a[0][0]) / DT for a, b in zip(late, late[1:])]
    assert sum(v) / len(v) == pytest.approx(0.5, abs=0.05)   # behind it, not stopped
    assert all(gap(p, (d[0], d[1])) >= MIN_GAP - 1e-6 for p, d in path)


def test_a_dog_coming_the_other_way_is_still_passed_slowly():
    w = Walker(1, -0.6, 6.0, 30.0, 1.0)
    path = walk_with_dog(w, 12.0, (16.0, 0.3, DOG_Z), (-0.5, 0.0), room=lambda side: 0.9)
    speeds = [abs(b[0][0] - a[0][0]) / DT for a, b in zip(path, path[1:])
              if abs(a[0][0] - a[1][0]) < 0.3]
    assert speeds and max(speeds) <= crowd.PASS_V + 1e-6


def test_an_overtaker_steps_back_in_only_well_past_the_dog():
    w = Walker(1, -0.6, 6.0, 40.0, 1.0)
    path = walk_with_dog(w, 30.0, (9.0, -0.6, DOG_Z), (0.5, 0.0), room=lambda side: 2.0)
    back = [(p, d) for p, d in path if p[0] > d[0] and abs(p[1] - (-0.6)) < 0.05]
    assert back, "it never got back into its lane"
    assert min(p[0] - d[0] for p, d in back) >= crowd.RETURN_M - 0.05


def test_no_overtaking_into_somebody_coming():
    w = Walker(1, -0.6, 6.0, 40.0, 1.0)
    path = walk_with_dog(w, 10.0, (9.0, -0.6, DOG_Z), (0.5, 0.0), room=lambda side: 2.0)
    w2 = Walker(1, -0.6, 6.0, 40.0, 1.0)
    out = []
    x, y = 9.0, -0.6
    for _ in range(round(10.0 / DT)):
        x += 0.5 * DT
        out.append((w2.tick(DT, (x, y, DOG_Z), lambda side: 2.0, (0.5, 0.0),
                            oncoming=lambda side: True), (x, y)))
    assert max(p[1] for p, _ in out) <= -0.6 + 1e-6          # stayed in its lane
    assert max(p[0] for p, _ in out) < max(d[0] for _, d in out)   # behind the dog
    assert all(gap(p, d) >= MIN_GAP - 1e-6 for p, d in out)
    assert max(p[1] for p, _ in path) > -0.6 + 0.5          # without anybody coming, it went out


def test_a_stander_stays_put_whatever_the_dog_does():
    s = crowd.Stander(3.0, 0.8)
    for _ in range(500):
        p = s.tick(DT, (3.5, 0.8, DOG_Z), lambda side: 0.0, (0.5, 0.0))
    assert p == (3.0, 0.8, 0.0)


def test_a_stander_leaves_after_its_time():
    s = crowd.Stander(3.0, 0.8, floor=3, stay=2.0)
    assert s.tick(1.0) == (3.0, 0.8, 2 * crowd.FLOOR_HEIGHT)
    s.tick(1.5)
    assert s.pos() == crowd.PARKED


def test_movers_put_standers_after_the_walkers():
    m = mujoco.MjModel.from_xml_string(WALLED.format(people=crowd.people_xml()))
    d = mujoco.MjData(m)
    movers = Movers(m, d, threading.Lock(), 2, standers=[crowd.Stander(3.0, 0.8)])
    assert len(movers.walkers) == 2 * len(crowd.LANES)          # 2 on every floor
    assert movers.state()["people"][len(movers.walkers)] == [3.0, 0.8, 0.0]
    with pytest.raises(ValueError):                               # per floor, at most PER_FLOOR
        Movers(m, d, threading.Lock(), crowd.PER_FLOOR + 1)
    with pytest.raises(ValueError):                               # no body left for a stander
        Movers(m, d, threading.Lock(), crowd.PER_FLOOR,
               standers=[crowd.Stander(0, k) for k in range(crowd.EXTRA + 1)])


def test_people_per_floor_walk_every_floor_clear_of_the_spawn():
    for n in range(crowd.PER_FLOOR + 1):
        lanes = crowd.lanes(n)
        assert [sum(1 for l in lanes if l[0] == f) for f in (1, 2, 3)] == [n, n, n]
    for k, lane in enumerate(crowd.lanes(crowd.PER_FLOOR)):
        floor, y, x0, x1, v = lane
        assert -18.0 < min(x0, x1) and max(x0, x1) < 23.0 and 0.5 <= abs(y) <= 0.75
        if floor == 1:          # nobody starts on the dog at (0, 0) or its user behind it
            x = Walker(*lane, phase=0.37 * k, keep_right=True).pos()[0]
            assert x > 2.0 or x < -3.0


def test_a_slow_walker_waits_parked_until_the_dog_comes_near():
    w = crowd.SlowWalker(6.0, 0.5)
    assert w.tick(DT, (-2.0, -0.6, DOG_Z), sim_dt=DT) == crowd.PARKED     # 8 m behind
    assert w.tick(DT, (6.0, -0.6, DOG_Z + 2 * crowd.FLOOR_HEIGHT), sim_dt=DT) == crowd.PARKED  # floor 3
    assert w.tick(DT, (6.0 - crowd.APPEAR_M + 0.5, -0.6, DOG_Z), sim_dt=DT) == (6.0, -0.6, 0.0)


def test_a_slow_walker_walks_on_simulated_time_and_is_gone_at_its_end():
    w = crowd.SlowWalker(6.0, 0.5, x1=8.0)
    w.tick(DT, (2.0, -0.6, DOG_Z), sim_dt=0.0)                    # set off
    for _ in range(100):                                         # 1 s of wall, 0.8 s simulated
        p = w.tick(DT, None, sim_dt=0.8 * DT)
    assert abs(p[0] - (6.0 + 0.5 * 0.8)) < 1e-9 and p[1] == -0.6
    for _ in range(1000):
        p = w.tick(DT, None, sim_dt=DT)
    assert p == crowd.PARKED


def test_a_slow_walker_never_steps_into_a_dog_cut_in_ahead():
    w = crowd.SlowWalker(6.0, 0.5)
    w.tick(DT, (2.0, -0.6, DOG_Z), sim_dt=0.0)
    dog = (6.0 + crowd.RADIUS + crowd.DOG_R + crowd.MIN_GAP + 0.02, -0.6, DOG_Z)
    for _ in range(100):
        p = w.tick(DT, dog, sim_dt=DT)
    assert math.hypot(dog[0] - p[0], dog[1] - p[1]) >= crowd.RADIUS + crowd.DOG_R + crowd.MIN_GAP


def test_movers_put_slow_walkers_with_the_standers():
    m = mujoco.MjModel.from_xml_string(WALLED.format(people=crowd.people_xml()))
    d = mujoco.MjData(m)
    w = crowd.SlowWalker(6.0, 0.5)
    movers = Movers(m, d, threading.Lock(), 2, standers=[crowd.Stander(3.0, 0.8), w])
    assert movers.state()["people"][len(movers.walkers) + 1] == list(crowd.PARKED)


def test_walkers_walk_on_simulated_time_when_given():
    # The physics runs ~0.83x real time and the dog walks on it: on the wall
    # clock people were ~20 % quick against it (HANDOFF 11-10, item 3).
    wall, sim = Walker(1, 0.7, 6.0, 16.0, 1.0), Walker(1, 0.7, 6.0, 16.0, 1.0)
    for _ in range(300):                               # 3 s of wall clock, 2.49 s simulated
        wall.tick(DT)
        sim.tick(DT, sim_dt=0.83 * DT)
    assert sim.x - 6.0 == pytest.approx(0.83 * (wall.x - 6.0), rel=0.02)


def test_waiting_for_the_dog_is_counted_in_simulated_seconds():
    dog = (10.0, 0.0, DOG_Z)
    w = Walker(1, 0.0, 0.0, 16.0, 1.0, phase=8.4 / 32)  # in front of it, no room either side: stops
    u = w.u
    for _ in range(round(crowd.GIVE_UP_S / DT) + 300):  # GIVE_UP_S + 3 s of wall clock...
        w.tick(DT, dog, room=lambda side: 0.0, sim_dt=0.5 * DT)
    assert w.u == u and w.waited > 0.0                 # ...is not GIVE_UP_S simulated: still waiting


def test_the_user_behind_the_dog_is_given_room_too():
    # The dog at x 10 facing +x; its user 1.1 m behind it at x 8.9. Somebody
    # coming the other way along the dog's line has to keep MIN_GAP from the
    # user as well, not only from the dog.
    dog, yaw = (10.0, 0.0, DOG_Z), 0.0
    user = (dog[0] - crowd.HANDLER_BEHIND, 0.0)
    w = Walker(1, 0.3, 14.0, 4.0, 1.0)
    path = [w.tick(DT, dog, lambda side: 0.9, None, dog_yaw=yaw) for _ in range(1500)]
    assert min(p[0] for p in path) < user[0] - 0.5, "it never got past the user"
    assert all(gap(p, user) >= MIN_GAP - 1e-6 for p in path)
    assert all(gap(p, dog) >= MIN_GAP - 1e-6 for p in path)


def test_party_point_is_the_nearest_point_between_dog_and_user():
    dog = (10.0, 0.0, DOG_Z)
    assert crowd.party_point(dog, None, 0.0, 0.0) == dog
    assert crowd.party_point(dog, 0.0, 12.0, 1.0)[:2] == pytest.approx((10.0, 0.0))
    assert crowd.party_point(dog, 0.0, 9.5, 1.0)[:2] == pytest.approx((9.5, 0.0))
    assert crowd.party_point(dog, 0.0, 5.0, 1.0)[:2] == pytest.approx((10.0 - crowd.HANDLER_BEHIND, 0.0))


def box_wall(boxes, half=1.4):
    """wall() for a corridor along x, walls at y = +-half, and axis-aligned
    boxes (x0, x1, y0, y1): metres free from (x, y) towards (dx, dy)."""
    def free(x, y, dx, dy):
        best = math.inf
        if dy > 0:
            best = half - y
        elif dy < 0:
            best = y + half
        for x0, x1, y0, y1 in boxes:
            if dx and y0 <= y <= y1:
                t = (x0 - x) / dx if dx > 0 else (x1 - x) / dx
                if t >= 0:
                    best = min(best, t)
            if dy and x0 <= x <= x1:
                t = (y0 - y) / dy if dy > 0 else (y1 - y) / dy
                if t >= 0:
                    best = min(best, t)
        return best
    return free


def into_box(p, box):
    x0, x1, y0, y1 = box
    cx, cy = min(max(p[0], x0), x1), min(max(p[1], y0), y1)
    return crowd.RADIUS - math.hypot(p[0] - cx, p[1] - cy)


def test_a_crate_in_the_lane_is_gone_round_not_through():
    box = (10.0, 10.6, -0.55, 0.05)                    # the floor-3 cartons, across the lane
    w = Walker(1, -0.6, 6.0, 16.0, 1.0)                # walking +x at y -0.6
    wall = box_wall([box])
    path = [w.tick(DT, wall=wall) for _ in range(1500)]
    assert max(p[0] for p in path) > 11.5, "it never got past the crate"
    assert max(into_box(p, box) for p in path) <= 1e-6
    assert all(abs(p[1]) <= 1.4 - crowd.RADIUS + 1e-6 for p in path)


def test_never_steps_aside_into_a_wall():
    dog = (10.0, 0.5, DOG_Z)                           # pushes them towards the +y wall
    w = Walker(1, 0.7, 6.0, 16.0, 1.0)
    wall = box_wall([])
    path = [w.tick(DT, dog, lambda side: 3.0, wall=wall) for _ in range(1200)]   # room says plenty
    assert all(p[1] <= 1.4 - crowd.RADIUS + 1e-6 for p in path)


def test_people_line_says_where_everybody_is_and_who_is_held():
    # world.log had no people in it: where person 8 stood in HIL S r1 was never known.
    m = mujoco.MjModel.from_xml_string(WALLED.format(people=crowd.people_xml()))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    movers = Movers(m, d, threading.Lock(), 1,
                    standers=[crowd.Stander(3.0, 0.8), crowd.SlowWalker(6.0, 0.5)])
    w = movers.walkers[0]                                         # floor 1
    w.x, w.y, w.o, w.v, w.want, w.waited = 4.0, 0.0, 0.0, 0.0, 0.9, 0.0
    line = movers.people_line()
    assert line.startswith("people: t=") and "dog f1 (5.00, 0.00)" in line
    assert "| 0 f1 (4.00, 0.00) d1.00 v0.00 want0.90 waited0.0" in line   # held, not waiting
    k = len(movers.walkers)
    assert f"| {k} f1 (3.00, 0.80) d2.15 |" in line + " |"         # the stander: no v
    assert f"| {k + 1} " not in line                               # the slow walker, parked
    other = next(j for j, v in enumerate(movers.walkers) if v.z > 0)
    assert f"| {other} f2 (" in line and f"| {other} f2 (" + "d" not in line
    assert not line.startswith("world: t=")                        # run_hil.sh's summary skips it


def test_a_walker_remembers_what_it_wanted():
    w = Walker(1, 0.7, 6.0, 16.0, 1.0)
    w.tick(DT, (w.x + 1.0 * w.u, w.y, DOG_Z), lambda side: 0.0, sim_dt=DT)   # dog ahead, no room aside
    assert w.want == 0.0
    w.tick(DT, None, sim_dt=DT)
    assert w.want == 1.0


def test_held_short_of_the_dog_while_wanting_to_pass_still_gives_up():
    # The room says it can step aside and pass, but the wall will not let it
    # (HIL U EE r1: person 4 stood beside the still dog ~25 min, want PASS_V,
    # waited 0): held by the dog all the same, it turns back after GIVE_UP_S.
    dog = (10.0, 0.0, DOG_Z)
    w = Walker(1, 0.0, 6.0, 16.0, 1.0)
    side_blocked = lambda x, y, dx, dy: 0.0 if dx == 0.0 else 10.0
    path = [w.tick(DT, dog, lambda side: 3.0, wall=side_blocked) for _ in range(round(8.0 / DT))]
    stop = max(p[0] for p in path)
    assert stop < dog[0] and w.want > 0.0             # held short, still wanting to pass
    later = [w.tick(DT, dog, lambda side: 3.0, wall=side_blocked)
             for _ in range(round((crowd.GIVE_UP_S + 3.0) / DT))]
    assert min(p[0] for p in later) < stop - 0.5      # went back the way it came
    assert all(gap(p, dog) >= MIN_GAP - 1e-6 for p in path + later)


def test_held_by_the_dog_beside_a_crate_still_gives_up():
    # HIL V biology r1 / chemistry r2: person 8 stood beside the floor-3 cartons,
    # the dog in the gap, v 0 want 0 waited 0 for 70-90 s: going round the crate
    # kept waited at 0 though the side step no longer moved them.
    box = (10.0, 10.6, -0.55, 0.05)
    dog = (10.1, 1.0, DOG_Z)
    w = Walker(1, -0.6, 6.0, 16.0, 1.0)                # walking +x towards the crate and the dog
    wall = box_wall([box])
    path = [w.tick(DT, dog, lambda side: 3.0, wall=wall) for _ in range(round(6.0 / DT))]
    stop = max(p[0] for p in path)
    later = [w.tick(DT, dog, lambda side: 3.0, wall=wall)
             for _ in range(round((crowd.GIVE_UP_S + 3.0) / DT))]
    assert min(p[0] for p in later) < stop - 0.5      # went back the way it came
    assert all(gap(p, dog) >= MIN_GAP - 1e-6 for p in path + later)
    assert max(into_box(p, box) for p in path + later) <= 1e-6
