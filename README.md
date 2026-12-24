# go2_world: the simulated world of the guide dog

This is the world that the [guide dog](https://github.com/poom4444p/cyberdog_jetson) walks in when there is no real
robot. It runs on a Mac. It has the Unitree Go2 with its legs, a three-floor building, a moving lift, people, a camera and
a simulated Livox Mid-360 LiDAR.

The dog's own software runs somewhere else, usually on the Jetson. It gets the same kind of messages as from a real
robot, so it does not have to be changed for the simulation.

```
Mac                                              Jetson (or the same Mac)
  run_world.py   physics, building, people  <-- DDS motor messages -->   go2_board
  run_lidar.py   simulated Mid-360          --- UDP Livox packets --->   go2_board
```

## Install

You need Unitree's [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) and
[unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) first. Set `UNITREE_MUJOCO` to the folder of
the first one, if it is not in `~/Work/unitree/unitree_mujoco`. Then, in this folder:

```
pip install -e .            # add [record] to save videos: pip install -e ".[record]"
```

## Run

For a full test with the Jetson, use `scripts/hil/run_hil.sh` in `cyberdog_jetson`. It starts everything in the right
order. To run only the world:

```
python scripts/run_world.py --headless       # terminal 1: the physics, without a window
python scripts/run_lidar.py                  # terminal 2: the LiDAR
python -m pytest -q                          # the tests
```

To see a window, use `mjpython scripts/run_world.py`. Without the window, the timing is steadier.

| Option of `run_world.py` | What it does |
|---|---|
| `--people=N` | N people on every floor, up to 6 |
| `--stand=X,Y` | a person who stands still at this place |
| `--walker=X0,V` | a slower person who walks in front of the dog |
| `--spawn=X,Y,YAW` | where the dog starts |
| `--camera=IP` | sends the dog's camera image to the brain |
| `--record=run.mp4` | saves a video |

`run_lidar.py` can make the LiDAR worse on purpose: `--noise 0.02` (metres), `--drop 0.01`, `--delay-ms 5`.

## How a run is judged

The world itself checks every run (`go2_world/score.py`), and not the dog. It reports

- `COLLISION`: the dog touched a wall, an obstacle or the lift,
- `CONTACT`: the dog came closer than 0.55 m to a person,
- when the user on the handle touched something. The user is a circle 1.1 m behind the dog.

## Files

| File in `go2_world/` | What it is |
|---|---|
| `scene.py` | puts the Go2 into the building |
| `crowd.py` | the people. They keep right, make room for the dog, and turn back after 3 s if they cannot pass |
| `lift.py` | the moving lift, called over UDP port 9880 |
| `mid360.py`, `raycast.py`, `livox_packets.py`, `emulator.py` | the simulated LiDAR |
| `camera.py`, `recorder.py` | the dog's camera, and the video of a run |
| `score.py` | the judge |

The building is `assets/building.xml`. `tools/export_building.py` makes it from the scene of `cyberdog_jetson`.

## What is different from the real world

- The physics runs at about 0.83 times real speed.
- The people always walk on the same lanes, so two runs differ only by their timing.
- The LiDAR uses a regular pattern of rays. The real one never repeats its pattern.
- The place of the LiDAR on the dog (0.20 m above the body, tilted 20 degrees down) is a guess until the real mount exists.
