"""The run's truth, scored in the world (go2_world/score.py)."""
import threading

import mujoco
import pytest

from go2_world import crowd, score
from go2_world.crowd import Movers

# A dog (free joint, a trunk and a foot under it), the floor it stands on, a
# wall, a trolley and the lift car's floor; the people as the building has them.
SCENE = """<mujoco><worldbody>
  <geom name="ground" type="plane" size="20 20 0.1"/>
  <geom name="slab1_0" type="box" pos="0 0 -0.05" size="20 20 0.05"/>
  <geom name="f1w0" type="box" pos="0 1.4 1" size="20 0.05 1"/>
  <geom name="obs1_trolley" type="box" pos="-3 0 0.4" size="0.3 0.3 0.4"/>
  <geom name="lift_plate" type="box" pos="8 0 -0.1" size="1 1 0.1"/>
  <body name="dog" pos="{x} {y} 0.3"><freejoint/>
    <geom name="trunk" type="box" size="0.35 0.15 0.1"/>
    <body name="foot" pos="0 0 -0.28"><geom name="foot" type="sphere" size="0.022"/></body>
  </body>
  {people}
</worldbody></mujoco>"""


def world(x=0.0, y=0.0):
    m = mujoco.MjModel.from_xml_string(SCENE.format(x=x, y=y, people=crowd.people_xml()))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def quiet(m):
    lines = []
    return score.Score(m, log=lines.append), lines


def test_the_dog_its_geoms_and_what_it_may_touch():
    m, _ = world()
    s, _ = quiet(m)
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in s.dog}
    assert names == {"trunk", "foot"}
    scene = {n: k for n, k in s.scene.values()}
    assert scene == {"f1w0": "wall", "obs1_trolley": "trolley"}    # not ground, slab, lift_plate, people


def test_standing_on_the_floor_is_no_collision():
    m, d = world()
    s, lines = quiet(m)
    d.qpos[2] = 0.3 - 0.28 + 0.02 - 0.001        # the foot just into the floor
    mujoco.mj_forward(m, d)
    assert d.ncon > 0
    s.tick(d, 0.01, [])
    assert s.touch_s == {} and not lines
    assert "collisions: none" in s.summary()[1]


def test_a_trunk_in_the_wall_is_scored_and_said_when():
    m, d = world(y=1.4 - 0.05 - 0.15 + 0.01)      # trunk 1 cm into the wall
    s, lines = quiet(m)
    for _ in range(3):
        s.tick(d, 0.01, [])
    assert s.touch_s == {"wall": pytest.approx(0.03)}
    dog = [l for l in lines if "COLLISION" in l]       # the user behind it is in the wall too
    assert len(dog) == 1 and "COLLISION starts" in dog[0] and "wall f1w0" in dog[0]
    d.qpos[1] = 0.0
    mujoco.mj_forward(m, d)
    s.tick(d, 0.01, [])
    assert "COLLISION ends" in [l for l in lines if "COLLISION" in l][-1]
    assert s.summary()[1] == "world truth: COLLISIONS: 0.0s touching wall 0.0s"


def test_an_obstacle_is_named_as_the_brain_names_it():
    m, d = world(x=-3 + 0.3 + 0.35 - 0.01)
    s, _ = quiet(m)
    s.tick(d, 0.5, [])
    assert s.touch_s == {"trolley": 0.5}
    assert "trolley 0.5s" in s.summary()[1]


def test_people_scored_by_distance_on_the_dogs_floor_only():
    m, d = world()
    s, lines = quiet(m)
    upstairs = (0.3, 0.0, crowd.FLOOR_HEIGHT)
    s.tick(d, 0.1, [crowd.PARKED, upstairs])
    assert s.min_d == float("inf") and "nobody was ever on its floor" in s.summary()[2]
    s.tick(d, 0.1, [(0.5, 0.0, 0.0)])
    assert s.near_s == pytest.approx(0.1) and s.min_d == pytest.approx(0.5)
    assert "CONTACT starts" in lines[-1] and "person 0" in lines[-1]
    s.tick(d, 0.1, [(2.0, 0.0, 0.0)])
    assert "CONTACT ends" in lines[-1]
    assert s.summary()[2] == ("world truth: CONTACT: 0.1s within 0.55 m of a person"
                              " (closest 0.50 m)")


def test_nobody_near_says_how_near():
    m, d = world()
    s, _ = quiet(m)
    s.tick(d, 0.1, [(1.2, 0.3, 0.0)])
    assert s.summary()[2] == "world truth: contact: none -- closest it came to anybody was 1.24 m"


def test_movers_score_on_the_physics_with_the_people_where_the_physics_has_them():
    m, d = world()
    movers = Movers(m, d, threading.Lock(), 1)
    movers.score.log = lambda line: None
    d.mocap_pos[movers.mocap[0]] = (0.4, 0.0, 0.0)
    movers.score.tick(d, 0.01, [d.mocap_pos[k] for k in movers.mocap])
    assert movers.score.min_d == pytest.approx(0.4)


# The user on the handle (score.Score.handler_touches): 1.1 m behind the trunk
# along its heading, a 0.25 m disc. The dog faces +x (identity quaternion), so
# the user stands at x - 1.1.

def test_the_user_behind_a_clear_dog_touches_nothing():
    m, d = world()
    s, lines = quiet(m)
    s.tick(d, 0.1, [])
    assert s.handler_s == {} and not lines
    assert s.summary()[3] == "world truth: handler: none -- the user on the handle never touched anything"


def test_the_user_scraping_a_wall_the_dog_clears_is_a_touch():
    # Dog 1.0 m from the wall face line (y 1.35); turned to face -y, the user
    # is 1.1 m behind it: at y + 1.1, inside the wall's 0.25 m reach.
    import math
    m, d = world(y=0.3)
    s, lines = quiet(m)
    yaw = -math.pi / 2
    d.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    mujoco.mj_forward(m, d)
    s.tick(d, 0.2, [])
    assert s.touch_s == {}                                   # the dog itself is clear
    assert s.handler_s == {"wall": pytest.approx(0.2)}
    assert "HANDLER touch starts" in lines[-1] and "wall f1w0" in lines[-1]
    assert s.summary()[3] == ("world truth: HANDLER: 0.2s with the user on the handle"
                              " touching wall 0.2s")


def test_the_user_standing_inside_a_crate_is_a_touch():
    # The rings start inside the trolley and do not see it; the ray down does.
    m, d = world(x=-3 + 1.1)
    s, _ = quiet(m)
    s.tick(d, 0.1, [])
    assert s.touch_s == {} and s.handler_s == {"trolley": pytest.approx(0.1)}


def test_a_walking_person_against_the_user_is_a_touch_scored_apart_from_the_dog():
    m, d = world()
    s, _ = quiet(m)
    s.tick(d, 0.1, [(-1.1, 0.4, 0.0)])                      # 0.4 m from the user, 1.17 from the dog
    assert s.near_s == 0.0 and s.handler_s == {"person": pytest.approx(0.1)}
    s2, _ = quiet(m)
    s2.tick(d, 0.1, [(-1.1, 0.6, 0.0)])                     # 0.6 m: clear of 0.25 + 0.22
    assert s2.handler_s == {}


# In the lift car (lift_plate: x 7..9, y -1..1 in SCENE) the user follows
# instead of being swung on a rigid handle (score.Score.user_at).

def pose(m, d, x, y, yaw, z=0.3):
    import math
    d.qpos[0:3] = (x, y, z)
    d.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    mujoco.mj_forward(m, d)


def test_turning_in_the_car_does_not_swing_the_user():
    import math
    m, d = world()
    s, _ = quiet(m)
    pose(m, d, 6.0, 0.0, 0.0)
    s.tick(d, 0.1, [])
    assert s.follow is None                                  # outside: the rigid handle
    pose(m, d, 8.5, 0.0, 0.0)
    s.tick(d, 0.1, [])
    assert s.follow == pytest.approx((7.4, 0.0))             # in: following from there
    pose(m, d, 8.5, 0.0, math.pi)                            # turned round on the spot
    s.tick(d, 0.1, [])
    assert s.follow == pytest.approx((7.4, 0.0)) and s.handler_s == {}


def test_the_dog_stepping_into_its_own_user_is_a_touch():
    m, d = world()
    s, _ = quiet(m)
    pose(m, d, 8.5, 0.0, 0.0)
    s.tick(d, 0.1, [])                                       # user following at (7.4, 0)
    pose(m, d, 7.9, 0.0, 0.0)                                # trunk's back at 7.55: 0.15 from them
    s.tick(d, 0.1, [])
    assert s.handler_s == {"dog": pytest.approx(0.1)}


def test_the_user_in_the_open_face_while_the_car_moves_is_a_touch():
    m, d = world()
    s, _ = quiet(m)
    pose(m, d, 7.8, 0.0, 0.0)
    s.tick(d, 0.1, [])                                       # user at (6.7, 0): outside the car
    assert s.handler_s == {}                                 # at a floor: boarding, fine
    pose(m, d, 7.8, 0.0, 0.0, z=0.3 + 1.0)                   # between floors
    s.tick(d, 0.1, [])
    assert s.handler_s == {"lift door": pytest.approx(0.1)}


def test_walking_out_draws_the_user_along_then_the_handle_is_rigid_again():
    import math
    m, d = world()
    s, _ = quiet(m)
    pose(m, d, 8.5, 0.0, 0.0)
    s.tick(d, 0.1, [])
    pose(m, d, 7.6, 0.4, math.pi)                            # turned, beside them
    s.tick(d, 0.1, [])
    for x in [7.0, 6.4, 5.8, 5.2, 4.6, 4.0, 3.4, 2.8, 2.2]:
        pose(m, d, x, 0.4, math.pi)
        s.tick(d, 0.1, [])
        if s.follow is not None:
            assert math.hypot(s.follow[0] - x, s.follow[1] - 0.4) <= 1.1 + 1e-9
    assert s.follow is None                                  # out, and behind the dog again
