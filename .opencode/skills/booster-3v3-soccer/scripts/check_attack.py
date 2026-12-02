"""Checks for attack(): shot aim, staging point, and strike alignment."""
import math
import sys
from types import SimpleNamespace

from src.framework.types import ADULT_FIELD_DIMENSIONS, BallState, Context, Pose2D, RobotState
from src.param import CHASE_FIELD_MARGIN_M, KICK_POWER_DEFAULT, GOAL_CORNER_INSET_M
from src.player import Player, _behind_ball
from src.utils import clamp_inside_field

failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" :: " + detail if detail else ""))
    if not ok:
        failures.append(name)


FIELD = ADULT_FIELD_DIMENSIONS
goal_x = FIELD.length / 2.0
ball_xy = (2.0, 1.0)


def make(our_xy, ball=ball_xy, opponents=(), mates=()):
    ctx = Context(
        now=1.0, dt=1.0 / 30.0, team_id=0, field=FIELD,
        ball=BallState(x=ball[0], y=ball[1]),
        teammates={
            1: RobotState(player_id=1, pose=Pose2D(*our_xy, 0.0)),
            **{
                i + 2: RobotState(player_id=i + 2, pose=Pose2D(*xy, 0.0))
                for i, xy in enumerate(mates)
            },
        },
        opponents={
            i + 1: RobotState(player_id=i + 1, pose=Pose2D(*xy, 0.0))
            for i, xy in enumerate(opponents)
        },
    )
    p = Player(1, SimpleNamespace(team_id=0), None)
    p.context = ctx
    p.calls = []
    p.walk_to = lambda target, **kw: p.calls.append(("walk", target, kw))
    p.kick = lambda d, power: p.calls.append(("kick", d, power))
    return p


# 1. Default aim is the goal center candidate when nothing blocks it.
p = make((0.0, 0.0))
direction, power = p.plan_kick()
expected = math.atan2(0.0 - ball_xy[1], goal_x - ball_xy[0])
check("aim: open goal -> center", abs(direction - expected) < 1e-9,
      f"dir={direction:.4f} expected={expected:.4f}")
check("aim: shot power is the hard default", power == KICK_POWER_DEFAULT,
      f"power={power}")

# 2. A covered center moves the aim to a corner, with a real post margin.
p = make((0.0, 0.0), opponents=[(6.8, 0.0)])
direction, _ = p.plan_kick()
corner_y = FIELD.goal_width / 2.0 - GOAL_CORNER_INSET_M
expected = math.atan2(corner_y - ball_xy[1], goal_x - ball_xy[0])
check("aim: covered center -> corner with margin",
      abs(direction - expected) < 1e-9,
      f"dir={direction:.4f} expected={expected:.4f}")
check("aim: corner target keeps clear of the post",
      abs(FIELD.goal_width / 2.0 - corner_y - GOAL_CORNER_INSET_M) < 1e-9,
      f"margin={FIELD.goal_width / 2.0 - corner_y:.2f}")

# 3. Custom target changes the aim.
target = (goal_x, 1.5)
p = make((0.0, 0.0))
direction, _ = p.plan_kick(target)
expected = math.atan2(1.5 - ball_xy[1], goal_x - ball_xy[0])
check("aim: custom target is honoured", abs(direction - expected) < 1e-9,
      f"dir={direction:.4f}")

# 4. Out of range: walk to the clamped staging point, no strike.
p = make((0.0, 0.0))
p.attack(target)
kind, chase, kw = p.calls[-1]
expected_point = clamp_inside_field(
    p.context, *_behind_ball(ball_xy[0], ball_xy[1], target, 0.35),
    margin=CHASE_FIELD_MARGIN_M,
)
check("chase: staging point behind the ball",
      kind == "walk" and math.dist(chase, expected_point) < 1e-9,
      f"target={chase}")
check("chase: robot avoidance enabled", kw.get("avoid_robots") is True)

# 5. In range and behind the ball: strike with the planned direction.
p = make((1.7, 1.0))
p.attack(target)
kind, direction, power = p.calls[-1]
check("strike: aligned robot kicks",
      kind == "kick" and abs(direction - expected) < 1e-9,
      f"call={p.calls[-1]}")

# 5b. In range but beside the ball: stage on the strike line, no kick.
p = make((2.0, 0.3))
p.attack(target)
kinds = [c[0] for c in p.calls]
face = p.calls[-1][2].get("face")
check("strike: robot beside the ball stages with strike heading",
      "kick" not in kinds and face is not None and abs(face - expected) < 1e-6,
      f"call={p.calls[-1]}")

# 5c. In range but beyond the ball (goal side): stage back, no kick.
p = make((2.3, 1.0))
p.attack(target)
kinds = [c[0] for c in p.calls]
check("strike: robot beyond the ball stages back",
      "kick" not in kinds and p.calls[-1][0] == "walk",
      f"call={p.calls[-1]}")

# 5d. Contested by an opponent: alignment relaxes to a 90-degree poke.
p = make((2.0, 0.3), opponents=[(2.3, 1.2)])
p.attack(target)
kinds = [c[0] for c in p.calls]
check("strike: contested ball pokes without full alignment",
      "kick" in kinds, f"call={p.calls[-1]}")

# 5e. Danger-zone sweeps are exempt from the alignment gate.
p = make((-6.5, 1.0), ball=(-6.5, 0.0))
p.attack()
kinds = [c[0] for c in p.calls]
check("strike: danger-zone sweep kicks from any angle",
      "kick" in kinds, f"call={p.calls[-1]}")

# 5f. With no explicit target, a blocked shot becomes a pass to the open
#     teammate through attack()'s full kick planning.
p = make((1.7, 1.0), opponents=[(4.0, 0.55)], mates=[(4.5, 1.6)])
p.attack()
kicks = [c for c in p.calls if c[0] == "kick"]
expected_pass = math.atan2(1.6 - 1.0, 4.5 - 2.0)
check("attack: blocked shot passes to the open teammate",
      len(kicks) == 1 and abs(kicks[0][1] - expected_pass) < 1e-6,
      f"call={p.calls[-1]}")

print()
print("ALL PASS" if not failures else f"{len(failures)} FAILURES")
sys.exit(1 if failures else 0)
