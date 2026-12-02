"""Stateless geometry helpers operating on Context or coordinates.

These framework-provided examples can be read, changed, or forked. Users can
also add utilities such as out-of-bounds checks. These calculations remain
valid across strategies and are shared by navigation and strategy code.

Coordinate system: team-relative field view, +x toward the opponent's goal,
-x toward our goal, with the field center at (0, 0).
"""

from __future__ import annotations

import math

from ..framework.types import Context
from ..param import GOAL_TARGET_DEPTH_M, INACTIVITY_CLEAR_M


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def normalize_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def angle_to(fx: float, fy: float, tx: float, ty: float) -> float:
    """Return the field-relative angle from (fx, fy) to (tx, ty)."""
    return math.atan2(ty - fy, tx - fx)


def opponent_goal(ctx: Context) -> tuple[float, float]:
    """Return a point behind the opponent's goal line for stable aiming."""
    return (ctx.field.length / 2.0 + GOAL_TARGET_DEPTH_M, 0.0)


def own_goal(ctx: Context) -> tuple[float, float]:
    """Return the center of our goal, the defensive reference point."""
    return (-ctx.field.length / 2.0, 0.0)


def own_goal_area_center(ctx: Context) -> tuple[float, float]:
    """Return the default goalkeeper position at our goal-area center.

    The goal area extends ``goal_area_length`` along +x from our goal line, so
    its center lies half that distance inside the field.
    """
    return (-ctx.field.length / 2.0 + ctx.field.goal_area_length / 2.0, 0.0)


def clamp_inside_field(
    ctx: Context, x: float, y: float, margin: float = 2.0,
) -> tuple[float, float]:
    """Clamp (x, y) inside the rectangular field with the given margin."""
    half_l = ctx.field.length / 2.0 - margin
    half_w = ctx.field.width / 2.0 - margin
    return (clamp(x, -half_l, half_l), clamp(y, -half_w, half_w))


def push_clear_of_ball(
    ctx: Context, point: tuple[float, float], ball,
    clear_dist: float = INACTIVITY_CLEAR_M,
) -> tuple[float, float]:
    """Push a point away from the ball until it clears ``clear_dist``.

    Clamping near a boundary can drag a stand-off point back next to the
    ball, where standing still draws the inactivity penalty. The point is
    pushed along its own ball-to-point direction on whichever side stays
    inside the field. Both pushed options normally reach the full distance;
    when clamping cuts one short the rounded capped distance keeps near-ties
    from flipping the spot to the opposite side, and the upfield option wins
    the remaining tie.
    """
    bx, by = ball.x, ball.y
    if dist(point[0], point[1], bx, by) >= clear_dist:
        return point
    ux, uy = point[0] - bx, point[1] - by
    norm = math.hypot(ux, uy)
    if norm >= 1e-6:
        ux, uy = ux / norm, uy / norm
    else:
        ux, uy = 1.0, 0.0
    half_l = ctx.field.length / 2.0 - 0.3
    half_w = ctx.field.width / 2.0 - 0.3
    options = []
    for sign in (1.0, -1.0):
        ox = clamp(bx + sign * ux * clear_dist, -half_l, half_l)
        oy = clamp(by + sign * uy * clear_dist, -half_w, half_w)
        options.append((dist(ox, oy, bx, by), ox, oy))
    _, x, y = max(
        options,
        key=lambda o: (round(min(o[0], clear_dist), 6), o[1]),
    )
    return (x, y)
