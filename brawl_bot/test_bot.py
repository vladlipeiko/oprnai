import math
import unittest

from bot import Bot, Bullet, Fighter, Skill, State, lead, next_step

OPEN = ['.' * 20] * 20
SAFE = (0, 0, 20, 20)
EXACT = Skill(0.1, 0, 1, 0.35)


def state(me, enemies=(), bullets=(), grid=OPEN, safe=SAFE):
    return State(0, me, list(enemies), list(bullets), [], grid, safe)


def fighter(i, x, y, **k):
    return Fighter(i, x, y, k.pop('hp', 4000), 4000, **k)


class BotTest(unittest.TestCase):
    def test_lead_meets_target(self):
        me, e = fighter(0, 5, 5), fighter(1, 10, 5, vy=2.5)
        x, y = lead(me, e)
        self.assertAlmostEqual(math.hypot(x - 5, y - 5) / me.bullet_speed, (y - 5) / 2.5)

    def test_no_shot_through_wall(self):
        grid = ['.' * 7 + '#' + '.' * 12] * 20
        c = Bot(EXACT, 1).decide(state(fighter(0, 5, 5), [fighter(1, 10, 5)], grid=grid))
        self.assertIsNone(c.attack)

    def test_shoots_in_range(self):
        c = Bot(EXACT, 1).decide(state(fighter(0, 5, 5), [fighter(1, 10, 5)]))
        self.assertAlmostEqual(c.attack[0], 1)

    def test_path_goes_around_wall(self):
        grid = [r if y == 18 else r[:10] + '#' + r[11:] for y, r in enumerate(OPEN)]
        self.assertGreater(next_step(grid, (5.5, 5.5), (15.5, 5.5), SAFE)[1], 0.5)

    def test_leaves_gas(self):
        c = Bot(EXACT, 1).decide(state(fighter(0, 2, 10), safe=(6, 6, 14, 14)))
        self.assertGreater(c.move[0], 0.9)

    def test_retreats_when_weak(self):
        c = Bot(EXACT, 1).decide(state(fighter(0, 10, 10, hp=500), [fighter(1, 14, 10)]))
        self.assertLess(c.move[0], 0)

    def test_dodges_sideways(self):
        c = Bot(EXACT, 1).decide(state(fighter(0, 10, 10), bullets=[Bullet(6, 10, 11, 0, 1)]))
        self.assertAlmostEqual(abs(c.move[1]), 1)


if __name__ == '__main__':
    unittest.main()
