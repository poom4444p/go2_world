"""Ground truth for a run: what the dog really touched, and how near it came
to the people -- scored in the world, where the truth is.

The brain scores the same things itself (run_building's score_collision and
score_people), but in a HIL run it can only score them on the pose the board
reports and against its own crowd, which is empty there: with the board's
odometry (POSE=lio) that pose is up to ~0.4 m off, and the people walk here,
not in the brain. So the world scores both on its own physics, and run_hil.sh
prints this next to the brain's summary.

Same rules as the brain, so the two can be compared on a simulated run:
- collisions: any MuJoCo contact between a geom under the dog's free joint
  (trunk, hips, legs, feet) and the scene, except what it walks on (`ground`,
  the `slab`s, the lift car's `lift_plate`) and the people, who are scored by
  distance instead;
- people: the trunk's centre within PED_NEAR of a person's, on the same floor;
- the handler, the person on the handle: not a body in the scene, so asked
  with rays, as the brain's score_handler does -- a disc of HANDLER_R at
  HANDLER_BEHIND behind the trunk's centre along its heading (a rigid handle),
  a ring of HANDLER_RAYS at each of HANDLER_H above their floor, and a hit
  within HANDLER_R is a touch; one ray straight down from above the crates
  catches them standing inside a box (a ray that starts inside a box does not
  see it). A walking person nearer than HANDLER_R + crowd.RADIUS to them,
  centre to centre, is a touch too. The dog guides a blind user: where the
  dog fits and they do not is not a pass.
- in the lift car the handle is not taken as rigid: the team turns there as
  guide-dog users do, the user turning on the spot and the dog walking round
  them (cyberdog scene/lift.py, turn_path). From the moment the dog's centre is
  in the car the user is a follower: they stand where they are unless the dog
  is more than HANDLER_BEHIND away, and are then drawn along the handle to it.
  Back to the rigid handle once both are out of the car and the follower is
  within REJOIN_M of where the rigid handle puts them. While following, the
  dog's own body within HANDLER_R of them is a touch ("own user"), and while
  the car moves any part of them outside its footprint is a touch ("lift
  door": the open face they would be standing in).

Sampled when the people are moved (~100 Hz, the physics steps at 500 Hz): a
touch shorter than ~10 ms can be missed. Coordinates are go2_world's frame
(the dog spawns at (0, 0)); the brain's map frame is this + (21.0, 9.5).
"""
import math

import numpy as np

from go2_world.crowd import HANDLER_BEHIND, RADIUS as PERSON_R

PED_NEAR = 0.55              # m, centre to centre: run_building's PED_NEAR
HANDLER_R = 0.25             # m, half the user's shoulder width (run_building.HANDLER_R)
HANDLER_H = (0.4, 1.0)       # m above their floor: crate height, hip/hand height
HANDLER_RAYS = 12
TRUNK_Z = 0.30               # m, the trunk's centre above the floor it walks on
DOG_HALF = (0.35, 0.155)     # m, the trunk's half length and half width (the dog's own body)
REJOIN_M = 0.20              # m, follower to rigid-handle point at which the handle is rigid again
FLOOR_H = 2.2                # m between floors (go2_world.lift.FLOOR_HEIGHT)
LEVEL_M = 0.05               # m off a floor's height: the car is between floors
SAME_FLOOR_Z = (0.0, 1.5)    # trunk height above a person's floor: their floor (crowd.DOG_FLOOR_Z)
WALKED_ON = ("ground", "lift_plate")


def what(name):
    """What a scene geom is, for the summary: as run_building's body_contacts."""
    if name.startswith("obs"):
        return name.split("_", 1)[1] if "_" in name else name
    if name.startswith("step"):
        return "stairs"
    if name.startswith("lift"):
        return "lift"
    return "wall"


class Score:
    """Counts touching and nearness over a run. tick() under the physics lock."""

    def __init__(self, model, log=print):
        import mujoco
        self.log, self.model = log, model
        root = next(model.jnt_bodyid[j] for j in range(model.njnt)
                    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)

        def ours(b):
            while b:
                if b == root:
                    return True
                b = model.body_parentid[b]
            return False

        self.root = int(root)
        self.car = None              # (x0, x1, y0, y1) of the lift car's floor
        for g in range(model.ngeom):
            if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) == "lift_plate":
                b = model.geom_bodyid[g]
                cx = float(model.body_pos[b][0] + model.geom_pos[g][0])
                cy = float(model.body_pos[b][1] + model.geom_pos[g][1])
                hx, hy = float(model.geom_size[g][0]), float(model.geom_size[g][1])
                self.car = (cx - hx, cx + hx, cy - hy, cy + hy)
        self.follow = None           # the user's (x, y) while following in the lift
        self.dog, self.scene = set(), {}
        for g in range(model.ngeom):
            if ours(model.geom_bodyid[g]):
                self.dog.add(g)
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if (name in WALKED_ON or name.startswith("slab") or name.startswith("person_")
                    or not model.geom_contype[g] and not model.geom_conaffinity[g]):
                continue
            self.scene[g] = (name, what(name))
        self.touch_s = {}            # what -> seconds touching it
        self.touching = None         # (since, names) while touching
        self.near_s, self.min_d = 0.0, math.inf
        self.near = None             # since, while within PED_NEAR of somebody
        self.handler_s = {}          # what -> seconds the handler touched it
        self.handler = None          # since, while the handler touches something
        self.t = 0.0
        self._gid = np.zeros(1, np.int32)

    def tick(self, data, dt, people):
        """dt: simulated seconds since the last tick; people: their (x, y, z)."""
        self.t = float(data.time)
        x, y, z = (float(v) for v in data.qpos[0:3])
        names = set()
        for c in data.contact[:data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 in self.dog else g1 if g2 in self.dog else None
            if other in self.scene:
                names.add(self.scene[other])
        for kind in {k for _, k in names}:
            self.touch_s[kind] = self.touch_s.get(kind, 0.0) + dt
        if names and self.touching is None:
            self.touching = self.t
            self.log(f"world: t={self.t:6.1f}s  COLLISION starts: dog ({x:.2f}, {y:.2f}) touching "
                     + ", ".join(sorted(f"{k} {n}" for n, k in names)))
        elif not names and self.touching is not None:
            self.log(f"world: t={self.t:6.1f}s  COLLISION ends after {self.t - self.touching:.1f}s:"
                     f" dog ({x:.2f}, {y:.2f})")
            self.touching = None

        close = None
        for k, p in enumerate(people):
            if not SAME_FLOOR_Z[0] <= z - p[2] < SAME_FLOOR_Z[1]:
                continue                       # another floor, or parked under the ground
            d = math.hypot(p[0] - x, p[1] - y)
            self.min_d = min(self.min_d, d)
            if d < PED_NEAR and (close is None or d < close[0]):
                close = (d, k, p)
        if close is not None:
            self.near_s += dt
            if self.near is None:
                self.near = self.t
                d, k, p = close
                self.log(f"world: t={self.t:6.1f}s  CONTACT starts: dog ({x:.2f}, {y:.2f}),"
                         f" person {k} ({p[0]:.2f}, {p[1]:.2f}), {d:.2f} m")
        elif self.near is not None:
            self.log(f"world: t={self.t:6.1f}s  CONTACT ends after {self.t - self.near:.1f}s:"
                     f" dog ({x:.2f}, {y:.2f})")
            self.near = None
        self.tick_handler(data, dt, people, x, y, z)

    @staticmethod
    def heading(data):
        """The trunk's yaw from its free joint's quaternion (w, x, y, z)."""
        w, qx, qy, qz = (float(v) for v in data.qpos[3:7])
        return math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    def in_car(self, x, y, r=0.0):
        """(x, y) in the car's footprint; with r, a disc of radius r wholly in it."""
        if self.car is None:
            return False
        x0, x1, y0, y1 = self.car
        return x0 + r <= x <= x1 - r and y0 + r <= y <= y1 - r

    def user_at(self, x, y, yaw):
        """Where the user is, this tick: on the rigid handle, or following in the lift."""
        rigid = (x - HANDLER_BEHIND * math.cos(yaw), y - HANDLER_BEHIND * math.sin(yaw))
        if self.follow is None:
            if not self.in_car(x, y):
                return rigid
            self.follow = rigid
        ux, uy = self.follow
        d = math.hypot(x - ux, y - uy)
        if d > HANDLER_BEHIND:                       # drawn along the handle
            ux, uy = x + (ux - x) * HANDLER_BEHIND / d, y + (uy - y) * HANDLER_BEHIND / d
        self.follow = (ux, uy)
        if (not self.in_car(x, y) and not self.in_car(ux, uy, -HANDLER_R)
                and math.hypot(ux - rigid[0], uy - rigid[1]) <= REJOIN_M):
            self.follow = None
            return rigid
        return ux, uy

    @staticmethod
    def dog_reach(px, py, x, y, yaw):
        """The user's centre to the nearest point of the dog's trunk (a box)."""
        c, s = math.cos(yaw), math.sin(yaw)
        fx, fy = (px - x) * c + (py - y) * s, -(px - x) * s + (py - y) * c
        dx, dy = max(abs(fx) - DOG_HALF[0], 0.0), max(abs(fy) - DOG_HALF[1], 0.0)
        return math.hypot(dx, dy)

    def handler_touches(self, model, data, people, x, y, z, yaw):
        """{(name, what)} the handler touches with the dog at (x, y, z, yaw)."""
        import mujoco
        px, py = self.user_at(x, y, yaw)
        z0 = z - TRUNK_Z
        touched = set()
        if self.follow is not None:
            if self.dog_reach(px, py, x, y, yaw) < HANDLER_R:
                touched.add(("own user", "dog"))
            level = round(z0 / FLOOR_H) * FLOOR_H
            if abs(z0 - level) > LEVEL_M and not self.in_car(px, py, HANDLER_R):
                touched.add(("open face", "lift door"))

        def ray(p, v, reach):
            dist = mujoco.mj_ray(model, data, np.array(p, float), np.array(v, float),
                                 None, 1, self.root, self._gid)
            g = int(self._gid[0])
            if 0 <= dist <= reach and g in self.scene:
                touched.add(self.scene[g])

        for h in HANDLER_H:
            for k in range(HANDLER_RAYS):
                a = 2 * math.pi * k / HANDLER_RAYS
                ray((px, py, z0 + h), (math.cos(a), math.sin(a), 0.0), HANDLER_R)
        ray((px, py, z0 + 1.5), (0.0, 0.0, -1.0), 1.45)
        for k, p in enumerate(people):
            if (SAME_FLOOR_Z[0] <= z - p[2] < SAME_FLOOR_Z[1]
                    and math.hypot(p[0] - px, p[1] - py) < HANDLER_R + PERSON_R):
                touched.add((f"person_{k}", "person"))
        return touched, (px, py)

    def tick_handler(self, data, dt, people, x, y, z):
        touched, (px, py) = self.handler_touches(self.model, data, people, x, y, z,
                                                 self.heading(data))
        for kind in {k for _, k in touched}:
            self.handler_s[kind] = self.handler_s.get(kind, 0.0) + dt
        if touched and self.handler is None:
            self.handler = self.t
            self.log(f"world: t={self.t:6.1f}s  HANDLER touch starts: dog ({x:.2f}, {y:.2f}),"
                     f" user ({px:.2f}, {py:.2f}) touching "
                     + ", ".join(sorted(f"{k} {n}" for n, k in touched)))
        elif not touched and self.handler is not None:
            self.log(f"world: t={self.t:6.1f}s  HANDLER touch ends after {self.t - self.handler:.1f}s:"
                     f" user ({px:.2f}, {py:.2f})")
            self.handler = None

    def summary(self):
        """The two lines run_hil.sh prints, in the brain's words."""
        if self.touch_s:
            hit = (f"world truth: COLLISIONS: {sum(self.touch_s.values()):.1f}s touching "
                   + ", ".join(f"{k} {s:.1f}s" for k, s in sorted(self.touch_s.items())))
        else:
            hit = "world truth: collisions: none -- no part of the dog touched a wall or an obstacle"
        if self.near_s:
            ppl = (f"world truth: CONTACT: {self.near_s:.1f}s within {PED_NEAR} m of a person"
                   f" (closest {self.min_d:.2f} m)")
        elif self.min_d == math.inf:
            ppl = "world truth: contact: none -- nobody was ever on its floor"
        else:
            ppl = f"world truth: contact: none -- closest it came to anybody was {self.min_d:.2f} m"
        if self.handler_s:
            usr = (f"world truth: HANDLER: {sum(self.handler_s.values()):.1f}s with the user on the"
                   " handle touching " + ", ".join(f"{k} {s:.1f}s" for k, s in sorted(self.handler_s.items())))
        else:
            usr = "world truth: handler: none -- the user on the handle never touched anything"
        return [f"world truth: {self.t:.0f}s of simulated time scored", hit, ppl, usr]
