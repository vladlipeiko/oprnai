"""Боевая логика бота. Не зависит от сервера: State на входе, Command на выходе.

Единицы: 1.0 = одна клетка карты, время в секундах, скорость в клетках/с.
"""
import heapq
import math
import random
from dataclasses import dataclass, field


@dataclass
class Fighter:
    id: int
    x: float
    y: float
    hp: float
    max_hp: float
    vx: float = 0.0
    vy: float = 0.0
    speed: float = 2.6
    ammo: float = 3.0
    super_ready: bool = False
    range: float = 8.0
    bullet_speed: float = 11.0
    damage: float = 1000.0
    team: int = -1      # -1 = сам за себя


@dataclass
class Bullet:
    x: float
    y: float
    vx: float
    vy: float
    owner: int
    team: int = -1


@dataclass
class State:
    time: float
    me: Fighter
    enemies: list       # только видимые боту враги
    bullets: list
    items: list         # [(x, y)] кубы силы, кристаллы и т.п.
    grid: list          # строки карты: '#' стена, 'b' куст, '.' пусто
    safe: tuple         # (x0, y0, x1, y1): зона без газа


@dataclass
class Command:
    move: tuple = (0.0, 0.0)    # единичный вектор или (0, 0)
    attack: tuple = None        # единичный вектор прицела или None
    super: tuple = None


@dataclass
class Skill:
    reaction: float = 0.15      # как часто бот принимает решения, с
    aim_error: float = 0.05     # разброс прицела, радианы
    dodge: float = 0.8          # шанс заметить летящую пулю
    retreat_hp: float = 0.35    # доля здоровья, ниже которой отступает


EASY = Skill(0.45, 0.22, 0.2, 0.2)
MEDIUM = Skill(0.25, 0.10, 0.5, 0.3)
HARD = Skill()

RADIUS = 0.4
DIRS = [(math.cos(i * math.pi / 8), math.sin(i * math.pi / 8)) for i in range(16)]


def norm(x, y):
    d = math.hypot(x, y)
    return (x / d, y / d) if d > 1e-9 else (0.0, 0.0)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_wall(grid, x, y):
    cx, cy = math.floor(x), math.floor(y)
    return not (0 <= cy < len(grid) and 0 <= cx < len(grid[0])) or grid[cy][cx] == '#'


def fits(grid, x, y, r=RADIUS):
    return not any(is_wall(grid, x + dx, y + dy) for dx in (-r, r) for dy in (-r, r))


def clear_line(grid, x0, y0, x1, y1, r=0.0):
    n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / 0.2))
    for i in range(n + 1):
        x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
        if (not fits(grid, x, y, r)) if r else is_wall(grid, x, y):
            return False
    return True


def lead(me, target):
    """Точка, где пуля встретит цель при её текущей скорости."""
    dx, dy = target.x - me.x, target.y - me.y
    a = target.vx ** 2 + target.vy ** 2 - me.bullet_speed ** 2
    b = 2 * (dx * target.vx + dy * target.vy)
    c = dx * dx + dy * dy
    disc = b * b - 4 * a * c
    if a >= 0 or disc < 0:
        return target.x, target.y
    t = (-b - math.sqrt(disc)) / (2 * a)
    return target.x + target.vx * t, target.y + target.vy * t


def next_step(grid, start, goal, safe):
    """A*: направление к goal в обход стен; клетки в газе дороже."""
    if clear_line(grid, *start, *goal, RADIUS):
        return norm(goal[0] - start[0], goal[1] - start[1])
    s = (math.floor(start[0]), math.floor(start[1]))
    g = (math.floor(goal[0]), math.floor(goal[1]))
    queue, cost, prev = [(0, s)], {s: 0}, {}
    while queue:
        _, cur = heapq.heappop(queue)
        if cur == g:
            break
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx, ny = cur[0] + dx, cur[1] + dy
                if (dx, dy) == (0, 0) or is_wall(grid, nx, ny):
                    continue
                if dx and dy and (is_wall(grid, cur[0] + dx, cur[1]) or is_wall(grid, cur[0], cur[1] + dy)):
                    continue    # не срезать углы
                gas = not (safe[0] <= nx + .5 <= safe[2] and safe[1] <= ny + .5 <= safe[3])
                c = cost[cur] + math.hypot(dx, dy) * (5 if gas else 1)
                if c < cost.get((nx, ny), math.inf):
                    cost[nx, ny], prev[nx, ny] = c, cur
                    heapq.heappush(queue, (c + math.hypot(nx - g[0], ny - g[1]), (nx, ny)))
    if g not in cost:
        return 0.0, 0.0
    path = [g]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    # самая дальняя точка пути, до которой можно дойти по прямой
    for cx, cy in path:
        if clear_line(grid, *start, cx + .5, cy + .5, RADIUS):
            return norm(cx + .5 - start[0], cy + .5 - start[1])
    return norm(s[0] + .5 - start[0], s[1] + .5 - start[1])


class Bot:
    """Один экземпляр на бойца. Вызывай decide() каждый тик сервера."""

    def __init__(self, skill=HARD, seed=None):
        self.skill = skill
        self.rng = random.Random(seed)
        self.next_think = 0.0
        self.move = (0.0, 0.0)
        self.strafe = 1
        self.goal = None

    def decide(self, s: State) -> Command:
        if s.time < self.next_think:
            return Command(self.move)
        self.next_think = s.time + self.skill.reaction * self.rng.uniform(0.8, 1.2)
        if self.rng.random() < 0.1:
            self.strafe *= -1
        target = self.pick_target(s)
        self.move = self.pick_move(s, target)
        cmd = Command(self.move)
        if target and self.can_hit(s, target):
            aim = self.aim(s.me, target)
            if s.me.super_ready:
                cmd.super = aim
            elif s.me.ammo >= 1:
                cmd.attack = aim
        return cmd

    # --- прицел и цель ---
    def pick_target(self, s):
        foes = [e for e in s.enemies if e.hp > 0 and (e.team == -1 or e.team != s.me.team)]
        # ближе и слабее = лучше; цель за стеной хуже
        return min(foes, default=None, key=lambda e: dist(s.me, e) + 4 * e.hp / s.me.damage / 3
                   + (0 if clear_line(s.grid, s.me.x, s.me.y, e.x, e.y) else 6))

    def can_hit(self, s, e):
        x, y = lead(s.me, e)
        return (math.hypot(x - s.me.x, y - s.me.y) <= s.me.range
                and clear_line(s.grid, s.me.x, s.me.y, x, y))

    def aim(self, me, e):
        x, y = lead(me, e)
        a = math.atan2(y - me.y, x - me.x) + self.rng.gauss(0, self.skill.aim_error)
        return math.cos(a), math.sin(a)

    # --- движение: первое сработавшее правило ---
    def pick_move(self, s, target):
        me = s.me
        x0, y0, x1, y1 = s.safe
        m = min(1.5, (x1 - x0) / 4, (y1 - y0) / 4)
        if not (x0 + m <= me.x <= x1 - m and y0 + m <= me.y <= y1 - m):
            return self.go(s, self.near_center(s))
        dodge = self.dodge(s)
        if dodge:
            return dodge
        if target:
            d = dist(me, target)
            weak = me.hp < me.max_hp * self.skill.retreat_hp and target.hp > me.damage
            if weak or me.ammo < 1:
                if d < max(me.range, target.range) + 2:
                    return self.retreat(s)
            elif d < me.range * 1.6:
                if not self.can_hit(s, target):
                    return self.go(s, (target.x, target.y))
                # держать дистанцию около 80% дальности и двигаться боком
                fx, fy = norm(target.x - me.x, target.y - me.y)
                k = max(-1.0, min(1.0, d - me.range * 0.8))
                return self.slide(s, norm(fx * k - fy * self.strafe, fy * k + fx * self.strafe))
        elif me.hp < me.max_hp * 0.6:
            return self.hide(s)
        items = [i for i in s.items if x0 <= i[0] <= x1 and y0 <= i[1] <= y1]
        if items:
            return self.go(s, min(items, key=lambda i: math.hypot(i[0] - me.x, i[1] - me.y)))
        return self.hide(s)

    def go(self, s, goal):
        return next_step(s.grid, (s.me.x, s.me.y), goal, s.safe)

    def near_center(self, s):
        cx, cy = (s.safe[0] + s.safe[2]) / 2, (s.safe[1] + s.safe[3]) / 2
        return min(((x + .5, y + .5) for y, row in enumerate(s.grid) for x, c in enumerate(row) if c != '#'),
                   key=lambda p: math.hypot(p[0] - cx, p[1] - cy))

    def hide(self, s):
        """Ближайший куст в безопасной зоне, иначе центр."""
        x0, y0, x1, y1 = s.safe
        spots = [(x + .5, y + .5) for y, row in enumerate(s.grid) for x, c in enumerate(row)
                 if c == 'b' and x0 + 2 < x < x1 - 3 and y0 + 2 < y < y1 - 3]
        if self.goal not in spots:
            self.goal = min(spots, default=None, key=lambda p: math.hypot(p[0] - s.me.x, p[1] - s.me.y))
        goal = self.goal or self.near_center(s)
        if math.hypot(goal[0] - s.me.x, goal[1] - s.me.y) < 0.3:
            return 0.0, 0.0
        return self.go(s, goal)

    def dodge(self, s):
        me = s.me
        for b in s.bullets:
            if b.owner == me.id or (b.team != -1 and b.team == me.team):
                continue
            speed = math.hypot(b.vx, b.vy)
            if not speed:
                continue
            ux, uy = b.vx / speed, b.vy / speed
            rx, ry = me.x - b.x, me.y - b.y
            ahead, side = rx * ux + ry * uy, ux * ry - uy * rx
            if 0 < ahead < speed * 0.7 and abs(side) < 0.8 and self.rng.random() < self.skill.dodge:
                k = 1 if side >= 0 else -1
                for k in (k, -k):
                    d = (-uy * k, ux * k)
                    if fits(s.grid, me.x + d[0] * .6, me.y + d[1] * .6):
                        return d
        return None

    def retreat(self, s):
        me = s.me

        def score(d):
            x, y = me.x + d[0] * 2, me.y + d[1] * 2
            if not clear_line(s.grid, me.x, me.y, x, y, RADIUS):
                return -math.inf
            v = 0.0
            for e in s.enemies:
                v += min(12, math.hypot(x - e.x, y - e.y))
                v += 0 if clear_line(s.grid, x, y, e.x, e.y) else 3     # за стеной безопаснее
            if not (s.safe[0] + 1 < x < s.safe[2] - 1 and s.safe[1] + 1 < y < s.safe[3] - 1):
                v -= 20
            return v
        best = max(DIRS, key=score)
        return best if score(best) > -math.inf else self.go(s, self.near_center(s))

    def slide(self, s, d):
        """Если путь упирается в стену, повернуть в другую сторону."""
        me = s.me
        if fits(s.grid, me.x + d[0] * .6, me.y + d[1] * .6):
            return d
        self.strafe *= -1
        free = [v for v in DIRS if fits(s.grid, me.x + v[0] * .6, me.y + v[1] * .6)]
        return max(free, default=(0.0, 0.0), key=lambda v: -v[0] * d[0] - v[1] * d[1])
