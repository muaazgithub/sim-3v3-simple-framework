"""Player control handle for one robot, designed for direct user editing.

Platform primitives such as ``set_velocity``, ``kick``, ``release_kick``,
``request_mode``, and ``get_up`` delegate to the injected framework
``_backend``. State properties such as ``pose``, ``mode``, ``is_fallen``, and
``penalty`` read from ``self.context`` or the backend.

Movement behaviors such as ``walk_to``, ``face_to``, and ``ensure_ready`` are
also Player methods because they command this player and may need cross-frame
state for hysteresis or avoidance. Pure coordinate calculations such as
``dist``, ``angle_to``, and goal coordinates belong in utils/geom.

Instances live for the entire match, while the framework replaces
``self.context`` every frame. Add custom skills directly to this class.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from .framework.types import Context, Penalty, Pose2D
from .framework import debugdraw

from .param import *
from . import param as _param

# Defensive fallbacks for the newest tunables: a stale param.py in a
# not-fully-synced working copy must not crash the strategy. getattr reads
# the live param.py value whenever it exists, so tuning there still works.
STRIKE_ALIGN_DEG = getattr(_param, "STRIKE_ALIGN_DEG", 22.0)
STRIKE_CONTEST_OPP_DIST_M = getattr(_param, "STRIKE_CONTEST_OPP_DIST_M", 1.5)
STRIKE_CONTEST_ALIGN_DEG = getattr(_param, "STRIKE_CONTEST_ALIGN_DEG", 90.0)
TOUCHLINE_MARGIN_M = getattr(_param, "TOUCHLINE_MARGIN_M", 1.5)
TOUCHLINE_INWARD_M = getattr(_param, "TOUCHLINE_INWARD_M", 1.5)
CLEAR_ROLL_MARGIN = getattr(_param, "CLEAR_ROLL_MARGIN", 1.25)
from .utils.geom import (
    angle_to,
    clamp,
    clamp_inside_field,
    dist,
    normalize_angle,
    opponent_goal,
    own_goal,
    own_goal_area_center,
)
from .utils.obstacles import collect_obstacles
from .utils.path_planner import plan_global_path

if TYPE_CHECKING:
    from .framework.config import SoccerConfig
    from .framework.robot_backend import RobotBackend


__all__ = ["Player"]


_log = logging.getLogger(__name__)

def _heading_clearance(
    px: float, py: float, heading: float, obstacles: list,
) -> float:
    """Return clearance along a lookahead ray for local obstacle avoidance.

    Only obstacles ahead of (px, py), with projection t > 0, block this heading.
    Ignoring obstacles behind or to the rear prevents a nearby rear obstacle
    from reducing clearance in every direction. Return infinity when clear;
    larger values mean more space and negative values indicate a collision.
    """
    ux, uy = math.cos(heading), math.sin(heading)
    min_clear = math.inf
    for obs in obstacles:
        t = (obs.x - px) * ux + (obs.y - py) * uy
        if t <= 0.0:
            continue                      # Rear obstacles do not block this heading.
        if t > PLAN_LOOKAHEAD:
            t = PLAN_LOOKAHEAD
        nx, ny = px + ux * t, py + uy * t
        clear = math.hypot(obs.x - nx, obs.y - ny) - obs.radius
        if clear < min_clear:
            min_clear = clear
    return min_clear


def _behind_ball(
    ball_x: float, ball_y: float, aim: tuple[float, float], offset: float,
) -> tuple[float, float]:
    """Return a position ``offset`` behind the ball relative to ``aim``.

    This is used as the chase target so the ball lies between the robot and
    ``aim``, naturally aligning the robot on arrival. If ``aim`` coincides with
    the ball and the direction is undefined, return the ball position.
    """
    dx, dy = aim[0] - ball_x, aim[1] - ball_y
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return (ball_x, ball_y)
    ux, uy = dx / d, dy / d              # Unit vector from the ball to aim.
    return (ball_x - ux * offset, ball_y - uy * offset)   # Move away from aim.


def roll_power(distance: float, margin: float = 1.0) -> float:
    """Return the kick power that rolls ``distance * margin`` meters.

    Meters of roll per unit of power come from the calibration constant; the
    margin makes the ball arrive at the target with pace instead of dying
    short of it. Result is clamped to the firmware's power range.
    """
    roll = distance * margin
    return max(KICK_POWER_MIN, min(KICK_POWER_MAX, roll / KICK_ROLL_M_PER_POWER))


class Player:
    """Handle for one player. Add new skills here.
    """

    def __init__(
        self,
        player_id: int,
        config: "SoccerConfig",
        _backend: "RobotBackend | None",
    ) -> None:
        self.id: int = player_id
        self.config: "SoccerConfig" = config
        self._backend = _backend           # Robot control wrapper; rarely changed
        self.context: Context | None = None

        # Current high-level action for visualization and debugging. Strategy
        # dispatch updates it each frame; actions such as guard refine substates
        # internally. The visualization pass in main.py uses it as a label.
        self.action: str = "init"

        # SDK cache fields updated automatically by the framework backend.
        self._mode: str | None = None
        self._fall_down_state: str | None = None

        # Cross-frame detour-side memory; None means no active detour.
        self._avoid_side: float | None = None

        # Cross-frame kick hysteresis state.
        self._kicking: bool = False

        # Cross-frame pass hysteresis state: whether the current kick task is
        # a pass, and the receiver it targets.
        self._passing: bool = False
        self._pass_target_id: int | None = None

        # Cross-frame guard hysteresis state.
        self._guard_threatened: bool = False
        # Previous ball position while guarding, used to predict shot crossings.
        self._guard_prev_ball: tuple[float, float] | None = None

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------

    @property
    def is_kicking(self) -> bool:
        """Return whether the player is currently kicking."""
        return self._kicking

    @property
    def pose(self) -> Pose2D | None:
        ctx = self.context
        if ctx is None:
            return None
        robot = ctx.teammates.get(self.id)
        return None if robot is None else robot.pose

    @property
    def mode(self) -> str | None:
        if self._backend is not None:
            return self._backend.mode
        return self._mode

    @property
    def is_fallen(self) -> bool:
        return self.fall_down_state not in (None, "normal")

    @property
    def fall_down_state(self) -> str | None:
        if self._backend is not None:
            return getattr(self._backend, "fall_down_state", None)
        return self._fall_down_state

    @property
    def penalty(self) -> Penalty:
        ctx = self.context
        game = ctx.game if ctx is not None else None
        if game is None:
            return Penalty.NONE
        state = game.get_player_state(self.config.team_id, self.id)
        return Penalty.NONE if state is None else state.penalty

    @property
    def is_penalized(self) -> bool:
        return self.penalty != Penalty.NONE

    # ------------------------------------------------------------------
    # Chassis control
    # ------------------------------------------------------------------

    def set_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        if self._backend is None:
            _log.debug(
                "player %d set_velocity vx=%.3f vy=%.3f vyaw=%.3f (no backend)",
                self.id, vx, vy, vyaw,
            )
            return
        self._backend.set_velocity(vx, vy, vyaw)

    def stop(self) -> None:
        self.release_kick()
        self.set_velocity(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    # Kicking
    # ------------------------------------------------------------------

    def kick(
        self,
        kick_direction: float | None = None,
        power: float = KICK_POWER_DEFAULT,
    ) -> None:
        pose = self.pose
        if pose is None:
            _log.warning("player %d kick skipped: pose unknown", self.id)
            return

        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ball is None:
            _log.warning("player %d kick skipped: ball unknown", self.id)
            return

        if kick_direction is None:
            kick_plan = self.plan_kick()
            if kick_plan is None:
                _log.warning("player %d kick skipped: kick plan unavailable", self.id)
                return
            kick_direction, power = kick_plan

        if self._backend is None:
            _log.debug(
                "player %d kick ball=(%.3f, %.3f) dir=%.3f (no backend)",
                self.id, ball.x, ball.y, kick_direction,
            )
            return
        # Transform field coordinates to body coordinates using the current pose.
        dx = ball.x - pose.x
        dy = ball.y - pose.y
        cos_t = math.cos(pose.theta)
        sin_t = math.sin(pose.theta)
        ball_x_body = dx * cos_t + dy * sin_t
        ball_y_body = -dx * sin_t + dy * cos_t
        kick_direction = normalize_angle(kick_direction)
        direction_body = normalize_angle(kick_direction - pose.theta)
        power_clamped = max(KICK_POWER_MIN, min(KICK_POWER_MAX, power))
        self._kicking = True
        self._backend.kick(direction_body, power_clamped, ball_x_body, ball_y_body)

    def plan_kick(
        self,
        kick_target: tuple[float, float] | None = None,
        power: float | None = None,
    ) -> tuple[float, float] | None:
        """Calculate kick direction and power.

        Aim from the current ball position toward ``kick_target``, which
        defaults to the opponent's goal center. With the default target, a
        shot lane blocked below ``SHOT_MIN_CLEARANCE_M`` becomes a pass to
        the best open teammate instead of a hopeful strike into the blocker.
        A ball deep in our end is cleared upfield instead of shot, and a ball
        near a touchline is aimed upfield and inward so it cannot be pushed
        or sliced out of play. ``power``, when given, overrides the planned
        power. Return ``(kick_direction, kick_power)``, or None when the
        ball or context is unavailable.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return None

        if kick_target is None and self._ball_in_danger():
            return self._clear_plan(ctx, ball, power)

        if kick_target is None and abs(ball.y) >= TOUCHLINE_MARGIN_M:
            # Near a touchline: clear upfield and inward instead of shooting.
            # A shot from the wide channel slices out or crosses uselessly,
            # and the inward aim keeps a contested poke from pushing the
            # ball out of play.
            lateral = -TOUCHLINE_INWARD_M * (1.0 if ball.y >= 0.0 else -1.0)
            target = clamp_inside_field(
                ctx,
                ball.x + 4.0,
                ball.y + lateral,
                margin=CHASE_FIELD_MARGIN_M,
            )
            self._draw_kick_target(target)
            return angle_to(ball.x, ball.y, *target), (
                power if power is not None else (
                    KICK_POWER_BACKFIELD if self._in_backfield()
                    else KICK_POWER_DEFAULT
                )
            )

        if kick_target is None:
            kick_target, lane_clear = self._choose_shot_target()
            # A blocked shot becomes a pass to the best open teammate. Once
            # passing, the lane must reopen by PASS_EXIT_MARGIN_M before
            # shooting resumes, so the kick does not flip between shot and
            # pass while an opponent hovers on the line.
            exit_margin = PASS_EXIT_MARGIN_M if self._passing else 0.0
            if lane_clear < SHOT_MIN_CLEARANCE_M + exit_margin:
                pass_plan = self._pass_plan(ball)
                if pass_plan is not None:
                    return pass_plan
            self._passing = False
            self._pass_target_id = None
        kick_direction = angle_to(ball.x, ball.y, *kick_target)
        # The marker shows where the shot crosses the goal line, not the
        # caller's (possibly deeper) target point.
        self._draw_kick_target(self._goal_target_for_direction(kick_direction))
        if power is not None:
            return kick_direction, power
        kick_power = (
            KICK_POWER_BACKFIELD if self._in_backfield()
            else KICK_POWER_DEFAULT
        )

        return kick_direction, kick_power

    def _ball_in_danger(self) -> bool:
        """Return whether the ball sits deep enough in our end to force a clearance.

        Inside this zone the shot staging point would lie between the ball and
        our goal line, where any miscue risks our own goal.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return False
        return ball.x < -ctx.field.length / 2.0 + DEFENSE_DANGER_DEPTH_M

    def _clear_plan(
        self, ctx: Context, ball, power: float | None = None,
    ) -> tuple[float, float]:
        """Plan an upfield clearance toward the middle of the field.

        The aim point lies ahead of the ball but is biased AWAY from the
        nearer touchline - biasing toward it carried the ball out of play
        from our own area - and is clamped inside the field. The direction
        therefore always has cos > 0, so it can never point back at our own
        goal. Power rolls the ball to the aim point with pace instead of a
        fixed near-cap blast that flies out of play, capped at
        ``KICK_POWER_BACKFIELD`` (player request 2026-12-02).
        """
        lateral = -DEFENSE_CLEAR_LATERAL_M * (1.0 if ball.y >= 0.0 else -1.0)
        target = clamp_inside_field(
            ctx,
            ball.x + DEFENSE_CLEAR_RANGE_M,
            ball.y + lateral,
            margin=CHASE_FIELD_MARGIN_M,
        )
        self._draw_kick_target(target)
        if power is not None:
            return angle_to(ball.x, ball.y, *target), power
        measured = min(
            roll_power(dist(ball.x, ball.y, *target), CLEAR_ROLL_MARGIN),
            KICK_POWER_BACKFIELD,
        )
        return angle_to(ball.x, ball.y, *target), measured

    def _choose_shot_target(
        self,
    ) -> tuple[tuple[float, float], float]:
        """Pick the aim point inside the opponent's goal with the most room.

        Candidates are the goal center and both inner-post corners. The center
        is usually covered by the keeper, so an unblocked corner wins when one
        exists; with nothing open the shot falls back to the goal center,
        because clearing the ball matters more than placement. Returns the
        target and the widest clearance across all candidates, which the
        caller uses to decide between shooting and passing.
        """
        ctx = self.context
        if ctx is None:
            # Unreachable: callers check the context before kicking.
            return (0.0, 0.0), 0.0
        ball = ctx.ball
        if ball is None:
            return opponent_goal(ctx), math.inf

        goal_x = ctx.field.length / 2.0
        corner_y = max(ctx.field.goal_width / 2.0 - GOAL_CORNER_INSET_M, 0.0)
        candidates = [(goal_x, 0.0), (goal_x, corner_y), (goal_x, -corner_y)]
        scored = [(t, self._shot_clearance(ball, t)) for t in candidates]
        best_clear = max(clearance for _, clearance in scored)
        open_targets = [
            t for t, clearance in scored
            if clearance >= OPPONENT_RADIUS
            and self.kick_can_score(angle_to(ball.x, ball.y, *t))
        ]
        if not open_targets:
            return opponent_goal(ctx), best_clear
        return max(open_targets, key=lambda t: self._shot_clearance(ball, t)), best_clear

    def _pass_plan(self, ball) -> tuple[float, float] | None:
        """Plan a pass to the best open teammate when the shot is blocked.

        Candidates are teammates with known poses at least
        ``PASS_BACKWARD_MARGIN_M`` upfield of the ball, never deep inside our
        defensive danger zone, with a pass lane that clears every opponent by
        ``PASS_MIN_LANE_CLEAR_M``. The current pass target is kept unless a
        clearly closer candidate appears, so the kick direction does not flap
        between teammates. Return ``(kick_direction, kick_power)`` or None
        when no teammate offers an open lane.
        """
        ctx = self.context
        if ctx is None:
            return None

        candidates: list[tuple[float, int, float, float]] = []
        for mate_id, mate in ctx.teammates.items():
            if mate_id == self.id:
                continue
            pose = mate.pose
            if pose is None:
                continue
            # Never pass deep into our defensive danger zone: a blocked shot
            # must not turn into a pass toward our own goal.
            if pose.x < -ctx.field.length / 2.0 + DEFENSE_DANGER_DEPTH_M:
                continue
            # The pass must go upfield of the ball, never backward.
            if pose.x < ball.x - PASS_BACKWARD_MARGIN_M:
                continue
            if self._shot_clearance(ball, (pose.x, pose.y)) < PASS_MIN_LANE_CLEAR_M:
                continue
            candidates.append((
                dist(ball.x, ball.y, pose.x, pose.y),
                mate_id, pose.x, pose.y,
            ))
        if not candidates:
            self._pass_target_id = None
            return None

        candidates.sort()
        chosen = candidates[0]
        if self._pass_target_id is not None:
            current = next(
                (c for c in candidates if c[1] == self._pass_target_id), None,
            )
            if (
                current is not None
                and current[0] <= candidates[0][0] + PASS_TARGET_SWITCH_M
            ):
                chosen = current
        self._pass_target_id = chosen[1]
        self._passing = True

        target = (chosen[2], chosen[3])
        power = roll_power(chosen[0], PASS_ROLL_MARGIN)
        self._draw_kick_target(target)
        debugdraw.line(
            [(ball.x, ball.y), target], rgb=(0.2, 0.8, 1.0), ns="pass_lane",
        )
        return angle_to(ball.x, ball.y, *target), power

    def _shot_clearance(
        self, ball, target: tuple[float, float],
    ) -> float:
        """Return the narrowest gap between the shot line and any opponent.

        The value is the smallest perpendicular distance from an opponent to
        the ball-to-target segment; opponents beyond the segment are ignored.
        Infinity means no opponent stands on the line.
        """
        ctx = self.context
        if ctx is None:
            return math.inf
        vx, vy = target[0] - ball.x, target[1] - ball.y
        length2 = vx * vx + vy * vy
        if length2 < 1e-6:
            return math.inf
        length = math.sqrt(length2)
        best = math.inf
        for opponent in ctx.opponents.values():
            pose = opponent.pose
            if pose is None:
                continue
            rx, ry = pose.x - ball.x, pose.y - ball.y
            t = (rx * vx + ry * vy) / length2
            if t < 0.0 or t > 1.0:
                continue
            best = min(best, abs(rx * vy - ry * vx) / length)
        return best

    def _goal_target_for_direction(
        self, kick_direction: float,
    ) -> tuple[float, float]:
        """Project the shot direction onto the opponent's goal line for display."""
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return (0.0, 0.0)

        dx = math.cos(kick_direction)
        if dx <= 1e-6:
            return opponent_goal(ctx)
        goal_x = ctx.field.length / 2.0
        t = max(0.0, (goal_x - ball.x) / dx)
        return (goal_x, ball.y + math.sin(kick_direction) * t)

    def _in_backfield(self) -> bool:
        """Return whether the ball is in our half, where kicks use more power."""
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return False
        # own_penalty_edge_x = -ctx.field.length / 2.0 + ctx.field.penalty_area_length
        # return ball.x < own_penalty_edge_x
        return ball.x < 0

    def _draw_kick_target(self, target: tuple[float, float]) -> None:
        """Mark the kick target selected by plan_kick with an X."""
        from .framework import debugdraw

        x, y = target
        s = KICK_TARGET_MARK_SIZE_M
        debugdraw.line(
            [(x - s, y - s), (x + s, y + s)],
            rgb=(1.0, 0.0, 1.0), ns="kick_target",
        )
        debugdraw.line(
            [(x - s, y + s), (x + s, y - s)],
            rgb=(1.0, 0.0, 1.0), ns="kick_target",
        )

    def release_kick(self) -> None:
        self._kicking = False  # Clear kick hysteresis and cube visualization.
        if self._backend is None:
            _log.debug("player %d release_kick (no backend)", self.id)
            return
        self._backend.release_kick()

    def kick_can_score(self, kick_direction: float) -> bool:
        """Return whether a straight kick in ``kick_direction`` can score.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            return False

        goal_x = ctx.field.length / 2.0
        dx = math.cos(kick_direction)
        dy = math.sin(kick_direction)
        if dx <= 1e-6:
            return False

        half_goal = ctx.field.goal_width / 2.0
        if half_goal <= 0.0:
            return False
        if ball.x >= goal_x:
            y_at_goal = ball.y
        else:
            t = (goal_x - ball.x) / dx
            if t < 0.0:
                return False
            y_at_goal = ball.y + dy * t
        return -half_goal <= y_at_goal <= half_goal

    # ------------------------------------------------------------------
    # Slow operations, invoked asynchronously to avoid blocking
    # ------------------------------------------------------------------

    @property
    def is_getting_up(self) -> bool:
        """Return whether recovery is queued or still executing in the SDK."""
        return self._backend is not None and self._backend.is_getting_up

    def request_mode(self, mode: str) -> None:
        if self._backend is None:
            _log.debug("player %d request_mode -> %s (no backend)", self.id, mode)
            return
        self._backend.request_mode(mode)

    def get_up(self) -> None:
        if self._backend is None:
            _log.debug("player %d get_up (no backend)", self.id)
            return
        self._backend.get_up()

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def ensure_ready(self) -> bool:
        """Recover from falls and switch to walk mode asynchronously.

        Return whether the player is ready to act during this frame. Mode
        changes must wait for the get-up task, not just a normal fall snapshot.
        """
        if self.is_getting_up:
            return False
        if self.is_fallen:
            self.get_up()
            return False
        if self.mode != "walk":
            self.request_mode("walk")
            return False
        return True

    def face_to(self, target_theta: float) -> None:
        """Turn in place to the target heading."""
        pose = self.pose
        if pose is None:
            self.stop()
            return
        err = normalize_angle(target_theta - pose.theta)
        self.set_velocity(0.0, 0.0, self._angular(err))

    def walk_to(
        self,
        target: tuple[float, float],
        *,
        face: float | None = None,
        avoid_ball: bool = False,
        avoid_robots: bool = False,
        arrive_dist: float = ARRIVE_DIST,
    ) -> bool:
        """Walk toward a target point and return whether it has been reached.

        With ``avoid_ball`` or ``avoid_robots`` enabled, the simplified VFH
        local planner models the ball, robots, and goals as circular obstacles.
        It scans candidate headings and selects the one closest to the target
        that remains collision-free over ``PLAN_LOOKAHEAD``. This handles
        multiple obstacles, concave structures, and symmetric conflicts more
        reliably than single-obstacle detours or potential-field repulsion.

        Nearby targets use omnidirectional walking; distant targets use a
        turn-walk-turn sequence. ``face`` sets the heading near or at the target.
        """
        self.release_kick() # Walking is overridden while kicking, so release first.
        pose = self.pose
        if pose is None:
            self.stop()
            return False

        tx, ty = target
        dx = tx - pose.x
        dy = ty - pose.y
        distance = math.hypot(dx, dy)

        if distance < arrive_dist:
            # At the target, turn to the requested heading if needed.
            if face is not None:
                err = normalize_angle(face - pose.theta)
                if abs(err) > 0.1:
                    self.set_velocity(0.0, 0.0, self._angular(err))
                else:
                    self.stop()
            else:
                self.stop()
            return True

        # Prefer global A* planning and fall back to the legacy local planner.
        goal_dir = math.atan2(dy, dx)
        planned_path: list[tuple[float, float]] | None = None
        waypoint: tuple[float, float] | None = None
        ctx = self.context
        if (avoid_ball or avoid_robots) and ctx is not None:
            obstacles = collect_obstacles(
                ctx, self.id,
                ball=avoid_ball, robots=avoid_robots,
                goals=(avoid_ball or avoid_robots),
            )
            if USE_GLOBAL_PATH_PLANNER:
                planned_path = plan_global_path(
                    ctx,
                    (pose.x, pose.y),
                    (tx, ty),
                    obstacles,
                )
                if planned_path is not None:
                    waypoint = self._path_waypoint(pose, planned_path)
                    heading = angle_to(pose.x, pose.y, waypoint[0], waypoint[1])
                else:
                    heading = self._plan_heading(pose, goal_dir, obstacles)
            else:
                heading = self._plan_heading(pose, goal_dir, obstacles)
        else:
            heading = goal_dir

        # Visualize the target (green), direct line (gray), planned heading
        # (yellow), and forward lookahead probe (cyan).
        from .framework import debugdraw
        debugdraw.point(tx, ty, rgb=(0.0, 1.0, 0.0), scale=0.15, ns="target")
        debugdraw.line([(pose.x, pose.y), (tx, ty)], rgb=(0.4, 0.4, 0.4), ns="to_target")
        if planned_path is not None and len(planned_path) >= 2:
            debugdraw.line(planned_path, rgb=(0.2, 0.8, 1.0), ns="global_path")
        if waypoint is not None:
            debugdraw.point(
                waypoint[0], waypoint[1],
                rgb=(0.2, 0.8, 1.0), scale=0.12, ns="global_waypoint",
            )
        debugdraw.arrow(
            pose.x, pose.y,
            pose.x + math.cos(heading) * 0.6, pose.y + math.sin(heading) * 0.6,
            rgb=(1.0, 1.0, 0.0), ns="heading",
        )
        debugdraw.line(
            [(pose.x, pose.y),
             (pose.x + math.cos(heading) * PLAN_LOOKAHEAD,
              pose.y + math.sin(heading) * PLAN_LOOKAHEAD)],
            rgb=(0.0, 0.8, 0.8), ns="lookahead",
        )

        if distance <= OMNI_DIST:
            # Nearby: translate along heading while turning toward face.
            wdx, wdy = math.cos(heading) * distance, math.sin(heading) * distance
            cos_t, sin_t = math.cos(pose.theta), math.sin(pose.theta)
            vx = LINEAR_GAIN * (wdx * cos_t + wdy * sin_t)
            vy = LINEAR_GAIN * (-wdx * sin_t + wdy * cos_t)
            speed = math.hypot(vx, vy)
            if speed > MAX_LINEAR:
                vx *= MAX_LINEAR / speed
                vy *= MAX_LINEAR / speed
            vyaw = (
                self._angular(normalize_angle(face - pose.theta))
                if face is not None else 0.0
            )
            self.set_velocity(vx, vy, vyaw)
        else:
            # Distant: turn, walk, and turn along heading.
            angle_err = normalize_angle(heading - pose.theta)
            if abs(angle_err) > TURN_THRESHOLD:
                self.set_velocity(0.0, 0.0, self._angular(angle_err))
            else:
                vx = clamp(
                    LINEAR_GAIN * distance * math.cos(angle_err), 0.0, MAX_LINEAR,
                )
                self.set_velocity(vx, 0.0, self._angular(angle_err))
        return False

    def _path_waypoint(
        self, pose: Pose2D, path: list[tuple[float, float]],
    ) -> tuple[float, float]:
        """Pick a short lookahead waypoint from a planned global path."""
        if not path:
            return (pose.x, pose.y)
        prev = (pose.x, pose.y)
        points = path[1:] if len(path) > 1 else path
        for point in points:
            seg_len = dist(prev[0], prev[1], point[0], point[1])
            if seg_len >= GLOBAL_PATH_LOOKAHEAD_M:
                ratio = GLOBAL_PATH_LOOKAHEAD_M / max(seg_len, 1e-6)
                return (
                    prev[0] + (point[0] - prev[0]) * ratio,
                    prev[1] + (point[1] - prev[1]) * ratio,
                )
            prev = point
        return path[-1]

    def _plan_heading(
        self, pose: Pose2D, goal_dir: float, obstacles: list,
    ) -> float:
        """Choose the clearest candidate heading nearest the target direction.

        Candidates are tested by increasing absolute offset from the target.
        Player ID parity chooses which side is tried first, breaking symmetry
        when two players avoid each other.
        """
        sign_first = 1.0 if self.id % 2 == 0 else -1.0
        best_h = goal_dir
        best_clear = -math.inf

        offsets = [0.0]
        k = 1
        while k * PLAN_STEP <= PLAN_MAX_OFFSET + 1e-9:
            offsets.append(sign_first * k * PLAN_STEP)
            offsets.append(-sign_first * k * PLAN_STEP)
            k += 1

        for off in offsets:
            h = goal_dir + off
            clear = _heading_clearance(pose.x, pose.y, h, obstacles)
            if clear >= PLAN_CLEARANCE:
                return h
            if clear > best_clear:
                best_clear, best_h = clear, h
        return best_h

    # ------------------------------------------------------------------
    # High-level actions called directly by the strategy in main.py
    # ------------------------------------------------------------------


    def block_path_projection(
        self, opponent_id: int,
    ) -> tuple[float, float, float, float] | None:
        """Project this player onto an opponent-to-ball segment.

        Return ``(x, y, perpendicular_distance, segment_parameter_t)``.
        """
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        opponent = ctx.opponents.get(opponent_id) if ctx is not None else None
        if ctx is None or pose is None or ball is None or opponent is None:
            return None
        opponent_pose = opponent.pose
        if opponent_pose is None:
            return None

        ax, ay = opponent_pose.x, opponent_pose.y
        bx, by = ball.x, ball.y
        vx, vy = bx - ax, by - ay
        length2 = vx * vx + vy * vy
        if length2 < 1e-6:
            return None

        raw_t = ((pose.x - ax) * vx + (pose.y - ay) * vy) / length2
        t = clamp(raw_t, 0.0, 1.0)
        tx = ax + vx * t
        ty = ay + vy * t
        return tx, ty, dist(pose.x, pose.y, tx, ty), raw_t

    def _is_ball_contested(self, ball) -> bool:
        """Return whether an opponent is close enough to contest the ball."""
        ctx = self.context
        if ctx is None:
            return False
        for opp in ctx.opponents.values():
            pose = opp.pose
            if pose is not None and dist(
                pose.x, pose.y, ball.x, ball.y,
            ) <= STRIKE_CONTEST_OPP_DIST_M:
                return True
        return False

    @staticmethod
    def _strike_aligned(
        pose: Pose2D, ball, direction: float,
        tolerance_deg: float = STRIKE_ALIGN_DEG,
    ) -> bool:
        """Whether the robot stands behind the ball on the strike line.

        ``direction`` is the field angle from the ball to the aim point. The
        robot->ball direction must match it within ``tolerance_deg``: from
        the far side, or from well off to one side, the ball leaves at an
        angle instead of going straight at the target.
        """
        to_ball = math.atan2(ball.y - pose.y, ball.x - pose.x)
        return abs(normalize_angle(to_ball - direction)) <= math.radians(
            tolerance_deg
        )

    def attack(
        self,
        kick_target: tuple[float, float] | None = None,
        power: float | None = None,
    ) -> None:
        """Chase the ball and shoot toward ``kick_target`` or the opponent goal.

        ``power``, when given, overrides the planned kick power.

        Kick hysteresis enters below ENTER and exits above EXIT, where EXIT is
        greater than ENTER, to prevent threshold oscillation. The chase avoids
        robots but not the ball. The chase target lies ``CHASE_BEHIND_M`` behind
        the ball on the ball-to-target line, naturally aligning the player for a
        shot on arrival, and the same target also sets the shot direction.
        A strike only fires once the robot is actually behind the ball on that
        line (``STRIKE_ALIGN_DEG``); danger-zone sweeps are exempt. When
        contested by an opponent, alignment relaxes to win the 50-50 scramble.
        """
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None or pose is None:
            self.stop()
            return

        d = dist(pose.x, pose.y, ball.x, ball.y)
        in_range = d <= (KICK_EXIT_M if self._kicking else KICK_ENTER_M)
        kick_plan = self.plan_kick(kick_target, power) if in_range else None
        # A ball inside 2.0 m is not enough: striking from beside or past it
        # sends the ball off at an angle. Wait until the robot is behind the
        # ball on the ball->target line. Danger-zone sweeps are exempt.
        # If an opponent is challenging the ball, relax the alignment limit so
        # our robot pokes/strikes rather than conceding possession while
        # repositioning.
        contested = self._is_ball_contested(ball)
        align_limit = STRIKE_CONTEST_ALIGN_DEG if contested else STRIKE_ALIGN_DEG
        to_ball = math.atan2(ball.y - pose.y, ball.x - pose.x)
        angle_err = (
            abs(normalize_angle(to_ball - kick_plan[0]))
            if kick_plan is not None else math.pi
        )
        aligned = self._ball_in_danger() or (
            kick_plan is not None and angle_err <= math.radians(align_limit)
        )
        if kick_plan is not None and aligned:
            self._kicking = True
            self.kick(*kick_plan)
            return

        self._kicking = False
        self.release_kick()

        # Determine the effective target for chase staging.
        if kick_target is not None:
            effective_target = kick_target
        elif self._ball_in_danger():
            effective_target = None
        elif abs(ball.y) >= TOUCHLINE_MARGIN_M:
            lateral = -TOUCHLINE_INWARD_M * (1.0 if ball.y >= 0.0 else -1.0)
            effective_target = clamp_inside_field(
                ctx, ball.x + 4.0, ball.y + lateral, margin=CHASE_FIELD_MARGIN_M,
            )
        else:
            effective_target = self._choose_shot_target()[0]

        if self._ball_in_danger() or effective_target is None:
            # Stage upfield of the ball instead of between the ball and
            # our goal line: any body contact then pushes the ball away
            # from our goal, never into it.
            chase = (ball.x + CHASE_BEHIND_M, ball.y)
        else:
            chase = _behind_ball(ball.x, ball.y, effective_target, CHASE_BEHIND_M)
            # Near the touchline with the robot on the in-field side, never
            # let the chase point lie deeper toward the touchline than the
            # ball: the robot would walk outward across the ball and push
            # it out of play.
            if abs(ball.y) >= TOUCHLINE_MARGIN_M and abs(pose.y) < abs(ball.y):
                if ball.y > 0.0 and chase[1] > ball.y:
                    chase = (chase[0], ball.y - 0.05)
                elif ball.y < 0.0 and chase[1] < ball.y:
                    chase = (chase[0], ball.y + 0.05)

        # Arrive ALREADY facing the strike line: walk_to applies the face
        # heading in its final stretch, removing the long turn-in-place the
        # kick task would otherwise need before touching the ball. Danger-zone
        # staging keeps no face, as before.
        face = (
            angle_to(ball.x, ball.y, *effective_target)
            if effective_target is not None and not self._ball_in_danger()
            else None
        )
        self.walk_to(
            clamp_inside_field(ctx, *chase, margin=CHASE_FIELD_MARGIN_M),
            face=face, avoid_robots=True,
        )

    def guard(self) -> None:
        """Guard the goal: sweep balls at the mouth, meet shots on their line.

        Three behaviours, most urgent first:

        - a ball within ``GUARD_SWEEP_M`` of the keeper or the goal-area
          center is swept: the keeper goes for it and clears it upfield
          instead of watching it roll in;
        - otherwise, with the ball in our half and moving toward goal, the
          keeper takes the point where the ball will cross its line
          (``GUARD_PREDICT_HORIZON_S``), so it meets the shot rather than
          chasing it;
        - with the ball quiet it shades toward the ball's side of the mouth
          and returns to the goal-area center when the ball is far away.

        Threat uses hysteresis on ``GUARD_THREAT_ENTER_X`` and
        ``GUARD_THREAT_EXIT_X`` to avoid flicker at the boundary.
        """
        ctx = self.context
        pose = self.pose
        if ctx is None or pose is None:
            self.action = "guard:stop"
            self.stop()
            return
        home = own_goal_area_center(ctx)

        ball = ctx.ball
        if ball is None:
            self._guard_prev_ball = None
            self.action = "guard:home"
            self.walk_to(home, face=0.0, avoid_ball=True, avoid_robots=True)
            return

        # Ball motion from the previous frame (zero when unknown).
        vx = vy = 0.0
        prev = self._guard_prev_ball
        self._guard_prev_ball = (ball.x, ball.y)
        if prev is not None and ctx.dt > 1e-6:
            vx = (ball.x - prev[0]) / ctx.dt
            vy = (ball.y - prev[1]) / ctx.dt
            if math.hypot(vx, vy) > GUARD_VELOCITY_CAP_MPS:
                # Ball teleported (restart placement); not a shot.
                vx = vy = 0.0

        # Sweep: a loose ball at the mouth — or anywhere in our goal area —
        # is cleared. A fast ball is not chased — running into a shot can
        # deflect it in — so it falls through to the crossing-point
        # positioning below.
        half_len = ctx.field.length / 2.0
        in_goal_area = (
            ball.x <= -half_len + ctx.field.goal_area_length
            + GUARD_SWEEP_AREA_MARGIN_M
            and abs(ball.y) <= ctx.field.goal_area_width / 2.0
            + GUARD_SWEEP_AREA_MARGIN_M
        )
        near = (
            dist(pose.x, pose.y, ball.x, ball.y) <= GUARD_SWEEP_M
            or dist(home[0], home[1], ball.x, ball.y) <= GUARD_SWEEP_M
            or in_goal_area
        )
        if near and abs(vx) <= GUARD_SWEEP_MAX_MPS:
            self.action = "guard:clear"
            self.attack()
            return

        # Predict where a moving ball crosses the keeper's line.
        target_y = ball.y
        if vx < -GUARD_PREDICT_MIN_VX_MPS:
            t = (home[0] - ball.x) / vx
            if 0.0 < t <= GUARD_PREDICT_HORIZON_S:
                target_y = ball.y + vy * t

        if ball.x < GUARD_THREAT_ENTER_X:
            self._guard_threatened = True
        elif ball.x > GUARD_THREAT_EXIT_X:
            self._guard_threatened = False

        if self._guard_threatened:
            mouth = ctx.field.goal_width / 2.0 + GUARD_TRACK_MARGIN_M
            target = clamp_inside_field(
                ctx, home[0], clamp(target_y, -mouth, mouth), margin=0.3,
            )
            self.action = "guard:track"
        else:
            target = home
            self.action = "guard:home"

        # Face the ball for faster reactions.
        face = 0.0
        if GUARD_FACE_BALL:
            face = angle_to(pose.x, pose.y, ball.x, ball.y)

        debugdraw.point(
            target[0], target[1], rgb=(0.0, 0.6, 1.0), scale=0.2, ns="guard_home",
        )
        self.walk_to(target, face=face, avoid_ball=True, avoid_robots=True)

    def support(self) -> None:
        """Support the play: block behind the ball, or receive ahead of it.

        With the ball in our half the support stands on the ball-to-own-goal
        line at ``SUPPORT_DIST_M``, blocking the direct route to our goal.
        With the ball in the opponent half the support instead takes an
        advanced receiving spot toward the opponent goal, giving the carrier
        a forward pass option instead of waiting behind the play.
        """
        ctx = self.context
        ball = ctx.ball if ctx is not None else None
        if ctx is None or ball is None:
            self.stop()
            return

        bx, by = (ball.x, ball.y)
        if ball.x >= 0.0:
            # Attacking: hold an advanced receiving spot on the ball-to-goal
            # lane, offset laterally toward the ball's side of the field so
            # the receiver never stands in our own shot lane.
            gx2, gy2 = opponent_goal(ctx)
            adx, ady = gx2 - bx, gy2 - by
            ad = math.hypot(adx, ady)
            if ad < 1e-6:
                aux, auy = 1.0, 0.0
            else:
                aux, auy = adx / ad, ady / ad
            along = min(ATTACK_RECEIVE_DIST_M, max(ad - 1.2, 0.0))
            side = 1.0 if by >= 0.0 else -1.0
            tx = bx + aux * along - auy * side * ATTACK_RECEIVE_OFFSET_M
            ty = by + auy * along + aux * side * ATTACK_RECEIVE_OFFSET_M
            # Keep the receiver off the opponent's goal line itself.
            tx = min(tx, ctx.field.length / 2.0 - 0.5)
        else:
            # Defending: block on the line between the ball and our goal.
            gx, gy = own_goal(ctx)
            dx, dy = gx - bx, gy - by
            d = math.hypot(dx, dy)
            if d < 1e-6:
                ux, uy = -1.0, 0.0
            else:
                ux, uy = dx / d, dy / d
            along = min(SUPPORT_DIST_M, d)
            tx = bx + ux * along
            ty = by + uy * along

        # Stay 0.3 m inside our goal line and clamp laterally inside the field.
        half_l = ctx.field.length / 2.0
        half_w = ctx.field.width / 2.0 - 0.3
        tx = clamp(tx, -half_l + 0.3, half_l)
        ty = clamp(ty, -half_w, half_w)

        # Clamping near our goal line can pull the point back next to the ball
        # (goal kicks, pinned balls). Standing there draws the inactivity
        # penalty, so push the point away from the ball on whichever side
        # keeps it closest to the intended spot — the escape along the
        # intended direction, not a coin-flip to the opposite side.
        if dist(tx, ty, bx, by) < INACTIVITY_CLEAR_M:
            ux_t, uy_t = tx - bx, ty - by
            norm = math.hypot(ux_t, uy_t)
            ux_t, uy_t = (
                (ux_t / norm, uy_t / norm) if norm >= 1e-6 else (-1.0, 0.0)
            )
            options = []
            for sign in (1.0, -1.0):
                ox = clamp(
                    bx + sign * ux_t * INACTIVITY_CLEAR_M,
                    -half_l + 0.3, half_l,
                )
                oy = clamp(
                    by + sign * uy_t * INACTIVITY_CLEAR_M, -half_w, half_w,
                )
                options.append((dist(ox, oy, tx, ty), ox, oy))
            _, tx, ty = min(options)
        self.move_to_position((tx, ty))

    def move_to_position(self, target: tuple[float, float] | None) -> None:
        """Move to a support/defense position while facing and avoiding the ball."""
        if target is None:
            self.stop()
            return
        face = None
        ctx = self.context
        pose = self.pose
        ball = ctx.ball if ctx is not None else None
        if ball is not None and pose is not None:
            face = angle_to(pose.x, pose.y, ball.x, ball.y)
        self.release_kick()
        self.walk_to(target, face=face, avoid_ball=True, avoid_robots=True)

    @staticmethod
    def _angular(err: float) -> float:
        return clamp(ANGULAR_GAIN * err, -MAX_ANGULAR, MAX_ANGULAR)
