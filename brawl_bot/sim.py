"""Мини-симулятор одиночного столкновения для проверки бота без сервера.

python3 sim.py [число_матчей]
"""
import copy
import math
import random
import sys
from multiprocessing import Pool

from bot import EASY, HARD, MEDIUM, RADIUS, Bot, Bullet, Command, Fighter, State, dist, fits, is_wall, norm

DT = 1 / 20
SIZE = 32
TROPHIES = [10, 8, 7, 6, 4, 2, 0, -2, -4, -6]     # условная таблица, место 1..10


class NaiveBot:
    """Для сравнения: идёт на ближайшего и стреляет без упреждения."""

    def decide(self, s):
        if not s.enemies:
            cx, cy = (s.safe[0] + s.safe[2]) / 2, (s.safe[1] + s.safe[3]) / 2
            return Command(norm(cx - s.me.x, cy - s.me.y))
        e = min(s.enemies, key=lambda e: dist(s.me, e))
        d = norm(e.x - s.me.x, e.y - s.me.y)
        near = dist(s.me, e) <= s.me.range
        return Command(d, d if near else None, d if near and s.me.super_ready else None)


def make_map(rng):
    g = [['.'] * SIZE for _ in range(SIZE)]
    for ch, n in (('#', 22), ('b', 22)):
        for _ in range(n):
            x, y = rng.randrange(3, SIZE - 5), rng.randrange(3, SIZE - 5)
            w, h = rng.choice([(3, 1), (1, 3), (2, 2)])
            for i in range(w):
                for j in range(h):
                    g[y + j][x + i] = ch
    return [''.join(r) for r in g]


class Match:
    def __init__(self, bots, seed):
        self.rng = random.Random(seed)
        self.grid = make_map(self.rng)
        self.bots, self.time = bots, 0.0
        self.bullets, self.places = [], {}      # пули: [Bullet, остаток, урон]
        self.f, self.charge, self.last_hit, self.shown = [], {}, {}, {}
        slots = list(range(len(bots)))
        self.rng.shuffle(slots)
        for i, k in enumerate(slots):
            a = 2 * math.pi * k / len(bots)
            x, y = SIZE / 2 + 13 * math.cos(a), SIZE / 2 + 13 * math.sin(a)
            while not fits(self.grid, x, y):
                x, y = x + self.rng.uniform(-1, 1), y + self.rng.uniform(-1, 1)
            self.f.append(Fighter(i, x, y, 4000, 4000))
            self.charge[i], self.last_hit[i], self.shown[i] = 0, -9, -9
        self.items = []
        while len(self.items) < 12:
            p = self.rng.uniform(3, SIZE - 3), self.rng.uniform(3, SIZE - 3)
            if fits(self.grid, *p):
                self.items.append(p)

    @property
    def safe(self):
        m = min(SIZE / 2 - 0.5, max(0, self.time - 20) / 6)
        return m, m, SIZE - m, SIZE - m

    def view(self, me):
        def seen(e):
            return (self.grid[int(e.y)][int(e.x)] != 'b' or dist(me, e) < 2.5
                    or self.time - self.shown[e.id] < 1)
        return State(self.time, copy.copy(me),
                     [copy.copy(e) for e in self.f if e.hp > 0 and e is not me and seen(e)],
                     [copy.copy(b[0]) for b in self.bullets], list(self.items), self.grid, self.safe)

    def shoot(self, f, aim, n, dmg):
        a = math.atan2(aim[1], aim[0])
        for i in range(n):
            t = a + (i - (n - 1) / 2) * 0.12
            v = f.bullet_speed
            self.bullets.append([Bullet(f.x, f.y, v * math.cos(t), v * math.sin(t), f.id), f.range, dmg])
        self.shown[f.id] = self.last_hit[f.id] = self.time

    def step(self):
        alive = [f for f in self.f if f.hp > 0]
        cmds = [(f, self.bots[f.id].decide(self.view(f))) for f in alive]
        for f, c in cmds:
            ox, oy = f.x, f.y
            dx, dy = norm(*c.move)
            if fits(self.grid, f.x + dx * f.speed * DT, f.y):
                f.x += dx * f.speed * DT
            if fits(self.grid, f.x, f.y + dy * f.speed * DT):
                f.y += dy * f.speed * DT
            f.vx, f.vy = (f.x - ox) / DT, (f.y - oy) / DT
            f.ammo = min(3, f.ammo + DT / 1.6)
            if c.super and f.super_ready:
                f.super_ready, self.charge[f.id] = False, 0
                self.shoot(f, c.super, 5, f.damage)
            elif c.attack and f.ammo >= 1:
                f.ammo -= 1
                self.shoot(f, c.attack, 1, f.damage)
            for it in [i for i in self.items if math.hypot(i[0] - f.x, i[1] - f.y) < 0.7]:
                self.items.remove(it)
                f.max_hp += 400
                f.hp += 400
                f.damage *= 1.1
            if self.time - self.last_hit[f.id] > 3:
                f.hp = min(f.max_hp, f.hp + f.max_hp * 0.13 * DT)
            x0, y0, x1, y1 = self.safe
            if not (x0 <= f.x <= x1 and y0 <= f.y <= y1):
                f.hp -= 1000 * DT
                self.last_hit[f.id] = self.time
        keep = []
        for b in self.bullets:
            p = b[0]
            p.x, p.y, b[1] = p.x + p.vx * DT, p.y + p.vy * DT, b[1] - math.hypot(p.vx, p.vy) * DT
            if b[1] <= 0 or is_wall(self.grid, p.x, p.y):
                continue
            hit = next((f for f in alive if f.id != p.owner and f.hp > 0
                        and math.hypot(f.x - p.x, f.y - p.y) < RADIUS + 0.15), None)
            if not hit:
                keep.append(b)
                continue
            hit.hp -= b[2]
            self.last_hit[hit.id] = self.shown[hit.id] = self.time
            self.charge[p.owner] += 1
            self.f[p.owner].super_ready = self.charge[p.owner] >= 5
        self.bullets = keep
        dead = [f for f in alive if f.hp <= 0]
        self.rng.shuffle(dead)
        for i, f in enumerate(dead):
            self.places[f.id] = len(alive) - i
        self.time += DT

    def run(self):
        while len(self.places) < len(self.f) - 1:
            self.step()
        for f in self.f:
            self.places.setdefault(f.id, 1)
        return self.places


# состав каждого матча
NAMES = ['HARD'] * 3 + ['MEDIUM'] * 2 + ['EASY'] * 2 + ['NAIVE'] * 3
SKILLS = {'HARD': HARD, 'MEDIUM': MEDIUM, 'EASY': EASY}


def play(seed):
    bots = [Bot(SKILLS[n], seed * 100 + i) if n in SKILLS else NaiveBot() for i, n in enumerate(NAMES)]
    return Match(bots, seed).run()


def compare(matches):
    res = {n: [] for n in NAMES}
    with Pool() as pool:
        for places in pool.imap(play, range(matches)):
            for i, place in places.items():
                res[NAMES[i]].append(place)
    return res


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    print(f'{"бот":8}{"ср. место":>10}{"победы":>9}{"кубков/бой":>12}')
    for name, p in compare(n).items():
        print(f'{name:8}{sum(p) / len(p):10.2f}{p.count(1) / len(p):9.1%}'
              f'{sum(TROPHIES[x - 1] for x in p) / len(p):+12.2f}')
