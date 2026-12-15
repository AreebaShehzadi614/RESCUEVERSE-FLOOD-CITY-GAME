"""
RESCUEVERSE - 3D Flood Rescue, Survival & Emergency Decision-Making Game
=========================================================================
HCI & Computer Graphics (LAB) - Project
Developed with Python + Ursina Engine (Panda3D)

Scenario : ONE complete flood-rescue mission in a compact 3D city.
Goal     : Carry 8 stranded civilians to the Relief Camp before the water
           rises and the clock runs out.

Computer Graphics concepts (search for the "CG:" comments in this file)
    * 3D transformations  - translation (movement), rotation (heading, spinning
                            pickups, waving arms), scaling (pulsing markers,
                            rising water, UI pops)
    * Camera control      - smooth chase camera, overview camera, first-person
                            camera, orbit with mouse, zoom, camera shake
    * Lighting            - ambient + directional light, real-time shadows,
                            lightning flashes, Storm / Dusk / Night presets,
                            emissive street lamps, fog
    * Collision detection - circle-vs-AABB test with axis-separated sliding,
                            trigger volumes (pickups, hazards, flood zones,
                            relief camp)
    * Animation           - walk cycle, waving civilians, rising/flowing water,
                            rain particles, sparks, ripples, flag, beacon

HCI concepts (search for the "HCI:" comments in this file)
    * Visibility of system status  - HUD, flood-level gauge, timers, bars
    * Immediate feedback           - toasts, screen flash, camera shake, colours
    * Error prevention / warnings  - live-wire and deep-water warnings
    * Recognition over recall      - on-screen prompts and control hints
    * User control & freedom       - pause, restart, drop civilian, 3 cameras
    * Consistency & minimalism     - one colour language (green/amber/red)
    * Onboarding                   - guided hints, "How to play" screen
    * Help & documentation         - F1 concept monitor, mini-map

Run:   python rescueverse.py            (add --shadows for real-time shadows on a good GPU)
"""

import sys
import json
import math
import random
import datetime
from pathlib import Path

from ursina import *
from ursina.shaders import lit_with_shadows_shader, basic_lighting_shader, unlit_shader
from ursina.shaders.unlit_with_fog_shader import unlit_with_fog_shader

# ----------------------------------------------------------------------------
#  Configuration
# ----------------------------------------------------------------------------
SHADOWS = '--shadows' in sys.argv      # real-time shadow mapping (needs a decent GPU)
WORLD_SHADER = lit_with_shadows_shader if SHADOWS else basic_lighting_shader

GAME_TIME = 300.0              # default mission length (seconds) - see DIFFICULTY below
SOUND_DIR = Path(__file__).resolve().parent / 'sounds'
# HCI: difficulty levels let different users choose a suitable challenge
DIFFICULTY = {
    'EASY':   dict(time=420, decay=0.70, flood=0.80, wire=0.7, jackets=4, medkits=3, score=0.8),
    'NORMAL': dict(time=360, decay=1.00, flood=1.00, wire=1.0, jackets=3, medkits=2, score=1.0),
    'HARD':   dict(time=300, decay=1.30, flood=1.25, wire=1.4, jackets=2, medkits=1, score=1.25),
}
DIFF_ORDER = ['EASY', 'NORMAL', 'HARD']
# Practice mode: no time limit, no flood, gentle hazards (guided tutorial)
TUTORIAL_DIFF = dict(time=99999, decay=0.12, flood=0.0, wire=0.3, jackets=1, medkits=1, score=1.0)
TUTORIAL_HOMES = [(10, 16), (-10, 5)]
BOAT_DOCK = (-10.0, -12.0)
BOAT_FUEL = 40.0
WORLD_LIMIT = 35.5             # invisible map boundary (+/-)
WALK_SPEED = 5.6               # metres per second
SPRINT_MULT = 1.55
PLAYER_RADIUS = 0.5
ROAD_CENTRES = (-30, -10, 10, 30)
BLOCK_CENTRES = (-20, 0, 20)
CAMP_RECT = (-6.0, 6.0, -6.0, 6.0)       # xmin, xmax, zmin, zmax
CAMP_HEIGHT = 0.4
DEEP_WATER = 0.70              # depth (m) from which water is dangerous
SCORES_FILE = Path(__file__).with_name('rescueverse_scores.json')
ARROW_SIGN = 1                 # flips direction of UI compass needles if needed


def rgb(r, g, b, a=255):
    """Colour helper using familiar 0-255 values."""
    return color.rgba(r / 255, g / 255, b / 255, a / 255)


COL_TEXT = rgb(235, 240, 248)
COL_DIM = rgb(160, 172, 190)
COL_GOOD = rgb(80, 220, 120)
COL_WARN = rgb(255, 190, 50)
COL_BAD = rgb(255, 80, 70)
COL_INFO = rgb(110, 190, 255)
COL_PANEL = rgb(10, 16, 26, 175)

WATER_BODY = rgb(30, 110, 190, 150)
WATER_TOP = rgb(170, 215, 255, 55)

LIGHT_PRESETS = {
    'Storm': dict(ambient=(100, 108, 128), sun=(165, 172, 188), fog=(98, 108, 124),
                  sky=(205, 215, 232), windows=(120, 140, 165), lamp=0.25,
                  bg=(98, 108, 124)),
    'Dusk': dict(ambient=(118, 92, 88), sun=(255, 170, 120), fog=(150, 108, 100),
                 sky=(255, 175, 135), windows=(255, 210, 140), lamp=0.7,
                 bg=(150, 108, 100)),
    'Night': dict(ambient=(46, 56, 92), sun=(88, 102, 160), fog=(16, 22, 38),
                  sky=(42, 52, 92), windows=(255, 222, 140), lamp=1.0,
                  bg=(16, 22, 38)),
}
LIGHT_ORDER = ['Storm', 'Dusk', 'Night']
# CG: automatic day-night cycle - (mission progress, preset) key-frames that are blended
LIGHT_KEYS = [(0.0, 'Storm'), (0.42, 'Storm'), (0.70, 'Dusk'), (0.90, 'Night'), (1.0, 'Night')]
# guided tutorial: (instruction, flag)
TUT_STEPS = [
    ('Walk with  W A S D  (about 8 metres).', 'move'),
    ('Hold  SHIFT  while walking to sprint.', 'sprint'),
    ('Rotate the camera: hold the RIGHT MOUSE button\nand drag  (or use the Left / Right arrow keys).', 'camera'),
    ('Press  C  to change the camera view\n(press it again to return to Chase).', 'cammode'),
    ('Follow the compass (top right) to the survivor,\nstand close and press  E  to pick them up.', 'pickup'),
    ('Carry the survivor into the green Relief Camp\n(the circle with the H).', 'deliver'),
    ('Press  F  to put on a life jacket\n(it protects you in deep water).', 'jacket'),
    ('Walk to the INJURED survivor (red bar) and\npress  R  to use a medkit on them.', 'medkit'),
    ('Pick them up (E) and deliver them to the camp.', 'deliver2'),
]
CAMERA_MODES = [
    ('Chase', dict(dist=9.0, pitch=26.0)),
    ('Overview', dict(dist=32.0, pitch=72.0)),
    ('First-person', dict(dist=0.0, pitch=6.0)),
]

# name, (x, z), kind, decay per second, shirt colour
CIVILIAN_DATA = [
    ('Hassan (child)', (-10, -27), 'child', 1.00, (80, 160, 230)),
    ('Mrs. Akhtar (elderly)', (30, -29), 'elderly', 0.90, (170, 90, 150)),
    ('Bilal (injured)', (-30, 8), 'injured', 1.60, (220, 80, 80)),
    ('Sana (adult)', (10, 31), 'adult', 0.60, (90, 190, 130)),
    ('Imran (injured)', (23, 10), 'injured', 1.55, (230, 130, 60)),
    ('Zainab (child)', (-30, 29), 'child', 0.95, (240, 210, 90)),
    ('Farhan (adult)', (30, 24), 'adult', 0.65, (110, 160, 220)),
    ('Ayesha (elderly)', (-20, -30), 'elderly', 0.90, (200, 120, 160)),
]

# kind, (x, z)
CRATE_DATA = [
    ('jacket', (-8, -10)), ('jacket', (10, -8)), ('jacket', (-30, 20)),
    ('medkit', (10, 22)), ('medkit', (-30, -4)), ('medkit', (30, 18)),
    ('jacket', (30, 30)), ('medkit', (-20, -28)),
]

# (x, z, radius)
WIRE_DATA = [(-10, -19, 2.4), (16, 10, 2.4), (-30, -12, 2.4)]

# name, rect(xmin,xmax,zmin,zmax), delay (s), rise rate (m/s), max depth (m)
ZONE_DATA = [
    ('Old Market Street', (-14, -6, -34, -14), 8, 0.020, 1.30),
    ('West Road', (-34, -26, -14, 14), 15, 0.018, 1.20),
    ('Canal Road', (6, 34, 6, 14), 35, 0.016, 1.25),
    ('South Lane', (-34, -14, -14, -6), 22, 0.017, 1.10),
    ('Low Junction', (26, 34, -34, -22), 55, 0.020, 1.30),
    ('East Avenue', (26, 34, 14, 30), 45, 0.018, 1.25),
]


class Batch:
    """Static-geometry batching (performance): every object with the same colour is merged into
    ONE mesh, so ~2000 cubes are drawn with only a few dozen draw calls."""

    def __init__(self):
        self.groups = {}

    def add(self, model, pos, scale, col, **kw):
        shader = kw.pop('shader', WORLD_SHADER)
        key = (round(col.r, 3), round(col.g, 3), round(col.b, 3), round(col.a, 3), id(shader))
        if key not in self.groups:
            self.groups[key] = Entity(color=col, shader=shader)
        return Entity(parent=self.groups[key], model=model, position=pos, scale=scale, **kw)

    def finish(self):
        for g in self.groups.values():
            try:
                g.combine(include_normals=True)
            except Exception:
                pass
        return list(self.groups.values())


def box(parent, pos, scale, col, **kw):
    if isinstance(parent, Batch):
        return parent.add('cube', pos, scale, col, **kw)
    kw.setdefault('shader', WORLD_SHADER)
    return Entity(parent=parent, model='cube', position=pos, scale=scale, color=col, **kw)


def ball(parent, pos, scale, col, **kw):
    if isinstance(parent, Batch):
        return parent.add('sphere', pos, scale, col, **kw)
    kw.setdefault('shader', WORLD_SHADER)
    return Entity(parent=parent, model='sphere', position=pos, scale=scale, color=col, **kw)


def glow(parent, pos, scale, col, model='sphere', **kw):
    """Unlit / emissive object - ignores scene lighting (used for lamps, UI-like markers)."""
    return Entity(parent=parent, model=model, position=pos, scale=scale, color=col,
                  shader=unlit_with_fog_shader, **kw)


def ui_quad(parent=None, **kw):
    kw.setdefault('shader', unlit_shader)
    kw.setdefault('model', 'quad')
    return Entity(parent=parent or camera.ui, **kw)


def mk_text(text='', x=0, y=0, scale=1.0, col=COL_TEXT, origin=(-.5, .5), parent=None, z=-0.2):
    t = Text(text=text, parent=parent or camera.ui, x=x, y=y, z=z, origin=origin, scale=scale)
    t.color = col
    return t


def set_text(t, value):
    """Only rebuild the text geometry when the string really changed (performance)."""
    if getattr(t, '_last', None) != value:
        t.text = value
        t._last = value


def circle_rect_overlap(px, pz, r, rect):
    """CG: collision detection - circle (player) versus axis-aligned box (AABB)."""
    cx = clamp(px, rect[0], rect[1])
    cz = clamp(pz, rect[2], rect[3])
    return (px - cx) ** 2 + (pz - cz) ** 2 < r * r


def angle_diff(a, b):
    return (a - b + 180) % 360 - 180


# ----------------------------------------------------------------------------
#  Small reusable UI widgets
# ----------------------------------------------------------------------------
class Bar:
    """A horizontal progress bar (HCI: visibility of system status)."""

    def __init__(self, parent, x, y, w, h, col):
        self.w = w
        self.bg = ui_quad(parent, x=x + w / 2, y=y, scale=(w, h), color=rgb(12, 16, 24, 210), z=0.3)
        self.fg = ui_quad(parent, x=x, y=y, scale=(w, h), origin=(-.5, 0), color=col, z=0.2)

    def set(self, frac, col=None):
        self.fg.scale_x = max(self.w * clamp(frac, 0, 1), 0.0001)
        if col is not None:
            self.fg.color = col


def panel(parent, w, h, x, y, col=COL_PANEL, z=0.5):
    try:
        model = Quad(radius=0.012, aspect=w / h)
    except Exception:
        model = 'quad'
    return Entity(parent=parent, model=model, x=x, y=y, z=z, scale=(w, h), color=col, shader=unlit_shader)


# ----------------------------------------------------------------------------
#  Game objects
# ----------------------------------------------------------------------------
class FloodZone:
    """A low-lying road section that fills with water over time.
    CG: scaling animation (water volume grows), texture-offset animation (flow)."""

    def __init__(self, name, rect, delay, rate, max_depth):
        self.name, self.rect = name, rect
        self.delay, self.rate, self.max_depth = delay, rate, max_depth
        x0, x1, z0, z1 = rect
        self.cx, self.cz = (x0 + x1) / 2, (z0 + z1) / 2
        self.w, self.d = x1 - x0, z1 - z0
        self.depth = 0.0
        self.stage = 0           # 0 dry, 1 rising, 2 deep (for announcements)
        self.body = Entity(model='cube', position=(self.cx, 0, self.cz), scale=(self.w, 0.01, self.d),
                           color=WATER_BODY, shader=unlit_with_fog_shader)
        self.top = Entity(model='plane', position=(self.cx, 0.05, self.cz), scale=(self.w, 1, self.d),
                          texture='noise', texture_scale=(self.w / 16, self.d / 16),
                          color=WATER_TOP, shader=unlit_with_fog_shader)
        try:
            self.top.texture.filtering = 'bilinear'
        except Exception:
            pass
        self.body.enabled = self.top.enabled = False

    def level_at(self, t):
        return clamp((t - self.delay) * self.rate, 0, self.max_depth)

    def contains(self, x, z):
        return self.rect[0] <= x <= self.rect[1] and self.rect[2] <= z <= self.rect[3]

    def refresh(self, t, clock):
        self.depth = self.level_at(t)
        on = self.depth > 0.04
        self.body.enabled = self.top.enabled = on
        if not on:
            return
        self.body.y = self.depth / 2
        self.body.scale_y = self.depth
        self.top.y = self.depth + 0.012 + math.sin(clock * 2.2 + self.cx * 0.3) * 0.025
        self.top.texture_offset = (clock * 0.045, clock * 0.028)


class LiveWire:
    """Fallen power line - an electrical hazard zone."""

    def __init__(self, x, z, r):
        self.x, self.z, self.r = x, z, r
        self.inside = False
        self.root = Entity(position=(x, 0, z))
        self.disc = Entity(parent=self.root, model='circle', rotation_x=90, y=0.07, scale=r * 2,
                           color=rgb(255, 60, 40, 90), shader=unlit_shader)
        self.ring = Entity(parent=self.root, model='circle', rotation_x=90, y=0.075, scale=r * 2.0,
                           color=rgb(255, 220, 40, 60), shader=unlit_shader)
        box(self.root, (0, 2.6, 0), (0.22, 5.2, 0.22), rgb(70, 60, 50), rotation_z=14)
        box(self.root, (-0.3, 5.1, 0), (2.4, 0.15, 0.15), rgb(70, 60, 50), rotation_z=14)
        # warning cones around the edge
        for i in range(8):
            a = i / 8 * math.tau
            box(self.root, (math.cos(a) * (r + 0.1), 0.4, math.sin(a) * (r + 0.1)), (0.35, 0.8, 0.35),
                rgb(255, 120, 20) if i % 2 else rgb(240, 240, 240))
        self.sparks = [glow(self.root, (0, 1, 0), 0.16, rgb(255, 235, 80)) for _ in range(7)]

    def animate(self, clock, dt, nearby):
        pulse = 1 + math.sin(clock * 6) * 0.04
        self.disc.scale = self.r * 2 * pulse
        self.disc.color = rgb(255, 60, 40, 70 + int(40 * (0.5 + 0.5 * math.sin(clock * 8))))
        for s in self.sparks:
            if random.random() < (0.55 if nearby else 0.18):
                s.position = Vec3(random.uniform(-self.r, self.r) * 0.8, random.uniform(0.3, 2.2),
                                  random.uniform(-self.r, self.r) * 0.8)
                s.enabled = True
            elif random.random() < 0.5:
                s.enabled = False


class Crate:
    """Supply pickup: life jacket or medkit (HCI: limited resources create decisions)."""

    def __init__(self, kind, pos):
        self.kind = kind
        self.x, self.z = pos
        self.taken = False
        base = rgb(255, 130, 30) if kind == 'jacket' else rgb(245, 245, 245)
        self.root = Entity(position=(self.x, 1.0, self.z))
        box(self.root, (0, 0, 0), (0.85, 0.62, 0.85), base)
        if kind == 'jacket':
            box(self.root, (0, 0, 0), (0.88, 0.16, 0.88), rgb(250, 250, 250))
        else:
            for zz in (0.435, -0.435):
                box(self.root, (0, 0, zz), (0.52, 0.14, 0.02), rgb(220, 30, 30))
                box(self.root, (0, 0, zz), (0.14, 0.52, 0.02), rgb(220, 30, 30))
        halo = rgb(255, 160, 40, 55) if kind == 'jacket' else rgb(120, 255, 170, 55)
        self.halo = glow(self.root, (0, 0, 0), 1.9, halo)

    def animate(self, clock):
        # CG: rotation (spin) + translation (bob) + scaling (halo pulse)
        self.root.rotation_y += 90 * time.dt
        self.root.y = 1.0 + math.sin(clock * 2.5 + self.x) * 0.14
        self.halo.scale = 1.9 + math.sin(clock * 4 + self.z) * 0.25


class Civilian:
    def __init__(self, name, pos, kind, decay, shirt):
        self.name, self.kind, self.base_decay = name, kind, decay
        self.home = Vec3(pos[0], 0, pos[1])
        self.home0 = Vec3(pos[0], 0, pos[1])
        self.state = 'waiting'      # waiting | carried | rescued | lost
        self.cond = 100.0
        self.phase = random.uniform(0, 6)
        s = 0.78 if kind == 'child' else 1.0
        self.root = Entity(position=self.home, scale=s)
        r = self.root
        skin = rgb(222, 170, 132)
        shirt_c = rgb(*shirt)
        self.torso = box(r, (0, 1.0, 0), (0.62, 0.8, 0.36), shirt_c)
        self.head = ball(r, (0, 1.68, 0), 0.5, skin)
        self.hair = ball(r, (0, 1.82, -0.03), (0.52, 0.34, 0.52), rgb(45, 35, 30))
        for sx in (-0.16, 0.16):
            box(r, (sx, 0.32, 0), (0.24, 0.64, 0.26), rgb(60, 70, 100))
        self.arm_l = Entity(parent=r, position=(-0.42, 1.35, 0))
        self.arm_r = Entity(parent=r, position=(0.42, 1.35, 0))
        box(self.arm_l, (0, -0.3, 0), (0.15, 0.68, 0.15), shirt_c)
        box(self.arm_r, (0, -0.3, 0), (0.15, 0.68, 0.15), shirt_c)
        self.marker = glow(r, (0, 2.85, 0), 0.38, rgb(255, 170, 30), model='cube')
        self.ring = Entity(parent=r, model='circle', rotation_x=90, y=0.08, scale=2.8,
                           color=rgb(255, 160, 30, 110), shader=unlit_shader)
        self.bar_holder = Entity(parent=r, y=3.45, billboard=True)
        self.bar_bg = ui_quad(self.bar_holder, scale=(1.3, 0.17), color=rgb(10, 10, 14, 215))
        self.bar_fg = ui_quad(self.bar_holder, x=-0.65, z=-0.01, origin=(-.5, 0), scale=(1.3, 0.17),
                              color=COL_GOOD)

    def reset(self):
        self.state, self.cond = 'waiting', 100.0
        self.root.parent = scene
        self.root.position = self.home
        self.root.rotation = Vec3(0, random.uniform(0, 360), 0)
        self.torso.color = self.torso.color  # keep colour
        for e in (self.marker, self.ring, self.bar_holder):
            e.enabled = True

    def cond_color(self):
        return COL_GOOD if self.cond > 60 else (COL_WARN if self.cond > 30 else COL_BAD)

    def animate(self, clock):
        if self.state == 'lost':
            return
        self.phase += time.dt
        if self.state == 'waiting':
            # CG: rotation animation - the survivor waves for help (faster when in danger)
            speed = 5 + (100 - self.cond) * 0.06
            wave = math.sin(clock * speed + self.phase) * 25
            self.arm_r.rotation_z = -(155 + wave)
            self.arm_l.rotation_z = 0
            self.marker.rotation_y += 140 * time.dt
            self.marker.rotation_x = 35
            self.marker.y = 2.85 + math.sin(clock * 3 + self.phase) * 0.12
            # CG: scaling animation - pulsing ground ring
            self.ring.scale = 2.8 + math.sin(clock * 4 + self.phase) * 0.35
            self.marker.color = self.cond_color()
        elif self.state == 'rescued':
            self.arm_r.rotation_z = -(150 + math.sin(clock * 6 + self.phase) * 20)
            self.root.y = CAMP_HEIGHT + abs(math.sin(clock * 4 + self.phase)) * 0.12
        self.bar_fg.scale_x = max(1.3 * clamp(self.cond / 100, 0, 1), 0.001)
        self.bar_fg.color = self.cond_color()


class Player:
    def __init__(self):
        self.root = Entity(position=(0, 0, 4))
        self.body = Entity(parent=self.root)
        m = self.body
        vest, pants, skin = rgb(255, 118, 22), rgb(40, 52, 84), rgb(222, 170, 132)
        self.torso = box(m, (0, 1.05, 0), (0.7, 0.86, 0.42), vest)
        box(m, (0, 1.12, 0.22), (0.72, 0.1, 0.03), rgb(240, 240, 120))
        box(m, (0, 0.92, 0.22), (0.72, 0.1, 0.03), rgb(240, 240, 120))
        ball(m, (0, 1.78, 0), 0.52, skin)
        ball(m, (0, 1.96, 0), (0.62, 0.36, 0.62), rgb(255, 215, 40))      # helmet
        box(m, (0, 1.9, 0.28), (0.6, 0.06, 0.2), rgb(255, 215, 40))       # helmet brim
        box(m, (0, 1.2, -0.3), (0.5, 0.6, 0.2), rgb(60, 70, 60))          # backpack
        self.leg_l = Entity(parent=m, position=(-0.18, 0.7, 0))
        self.leg_r = Entity(parent=m, position=(0.18, 0.7, 0))
        for leg in (self.leg_l, self.leg_r):
            box(leg, (0, -0.33, 0), (0.25, 0.68, 0.27), pants)
            box(leg, (0, -0.68, 0.05), (0.28, 0.14, 0.38), rgb(25, 25, 30))
        self.arm_l = Entity(parent=m, position=(-0.47, 1.42, 0))
        self.arm_r = Entity(parent=m, position=(0.47, 1.42, 0))
        for arm in (self.arm_l, self.arm_r):
            box(arm, (0, -0.32, 0), (0.17, 0.7, 0.17), vest)
            ball(arm, (0, -0.7, 0), 0.2, skin)
        self.jacket_vis = ball(m, (0, 1.3, 0), (1.25, 0.55, 0.85), rgb(255, 205, 30, 235))
        self.jacket_vis.enabled = False
        self.carry_slot = Entity(parent=m, position=(0.0, 1.55, -0.12))
        self.phase = 0.0
        self.heading = 0.0
        self.px, self.pz = 0.0, 4.0

    def set_position(self, x, z):
        self.px, self.pz = x, z
        self.root.x, self.root.z = x, z

    def animate(self, dt, moving_ratio, sprinting, carrying, jacket_on):
        # CG: hierarchical transformations - legs/arms are children of the body entity,
        # rotated about their hip/shoulder pivots to make a walk cycle.
        if moving_ratio > 0.01:
            self.phase += dt * (9 + 5 * sprinting) * moving_ratio
            sw = math.sin(self.phase) * (38 + 12 * sprinting)
            self.leg_l.rotation_x, self.leg_r.rotation_x = sw, -sw
            if carrying:
                self.arm_l.rotation_x = self.arm_r.rotation_x = -25
            else:
                self.arm_l.rotation_x, self.arm_r.rotation_x = -sw * 0.8, sw * 0.8
            self.body.y = abs(math.sin(self.phase)) * 0.07
        else:
            for part in (self.leg_l, self.leg_r, self.arm_l, self.arm_r):
                part.rotation_x = lerp(part.rotation_x, 0, min(1, dt * 10))
            self.body.y = lerp(self.body.y, 0, min(1, dt * 10))
            self.phase += dt * 2
            self.body.scale_y = 1 + math.sin(self.phase) * 0.008      # breathing
        self.jacket_vis.enabled = jacket_on
        if jacket_on:
            self.jacket_vis.scale = (1.25 + math.sin(self.phase * 3) * 0.04, 0.55, 0.85)

    def sit(self, dt):
        """Pose used while driving the rescue boat."""
        self.leg_l.rotation_x = self.leg_r.rotation_x = -80
        self.arm_l.rotation_x = self.arm_r.rotation_x = -35
        self.body.y = 0.1
        self.jacket_vis.enabled = False

    def turn_towards(self, dx, dz, dt):
        target = math.degrees(math.atan2(dx, dz))
        diff = angle_diff(target, self.heading)
        self.heading += diff * min(1, dt * 14)
        self.root.rotation_y = self.heading


# ----------------------------------------------------------------------------
#  Main game controller
# ----------------------------------------------------------------------------
class Boat:
    """Rescue boat: limited fuel, fast and safe in deep water, slow on dry roads.
    HCI: one more resource decision - where to use the boat's limited fuel."""

    def __init__(self):
        self.root = Entity()
        r = self.root
        hull, rim = rgb(235, 238, 245), rgb(220, 60, 40)
        box(r, (0, 0.1, 0), (1.8, 0.5, 3.4), hull)
        box(r, (0, 0.38, 0), (1.95, 0.12, 3.5), rim)
        box(r, (0, 0.1, 1.9), (1.3, 0.5, 1.3), hull, rotation_y=45)
        box(r, (0, 0.5, -0.7), (1.2, 0.22, 0.5), rgb(60, 60, 70))
        box(r, (0, 0.4, -1.85), (0.4, 0.7, 0.3), rgb(40, 40, 46))
        self.lamp = glow(r, (0, 1.25, 0.2), 0.22, rgb(255, 90, 60))
        box(r, (0, 0.8, 0.2), (0.06, 0.9, 0.06), rgb(200, 200, 205))
        self.reset()

    def reset(self):
        self.x, self.z = BOAT_DOCK
        self.heading = 0.0
        self.fuel = BOAT_FUEL
        self.aboard = False
        self.root.position = Vec3(self.x, 0.2, self.z)
        self.root.rotation_y = 0
        self.root.enabled = True

    def refresh(self, clock, depth, px, pz, heading, ground):
        if self.aboard:
            self.x, self.z, self.heading = px, pz, heading
        self.root.position = Vec3(self.x, ground + depth + 0.12 + math.sin(clock * 2 + self.x) * 0.04, self.z)
        self.root.rotation_y = self.heading
        self.root.rotation_z = math.sin(clock * 1.7) * 2.5
        self.lamp.color = rgb(255, 90, 60) if int(clock * 2) % 2 == 0 else rgb(255, 230, 120)


class RescueVerse(Entity):
    def __init__(self):
        super().__init__()
        self.state = 'menu'            # menu | howto | playing | paused | results
        self.clock = 0.0
        self.solids = []               # AABB rectangles (xmin, xmax, zmin, zmax)
        self.cam_blockers = []         # (rect, height) - buildings the camera must not enter
        self.flood_t = 0.0
        self.play_t = 0.0
        self.light_name = 'Storm'
        self.diff_name = 'NORMAL'
        self.diff = DIFFICULTY['NORMAL']
        self.game_time = GAME_TIME
        self.sfx = {}
        self.muted = False
        self.step_timer = 0.0
        self.warn_timer = 0.0
        self.pending_thunder = None
        self.cam_mode = 0
        self.cam_yaw, self.cam_pitch, self.cam_dist = 0.0, 26.0, 9.0
        self.cam_aim = Vec3(0, 2, 0)
        self.cam_eye = Vec3(0, 8, -8)
        self.shake = 0.0
        self.flash = 0.0               # screen damage flash
        self.lightning_t = 0.0
        self.next_strike = 6.0
        self.toasts = []
        self.fps = 60.0
        self.show_concepts = False
        self.show_hints = True
        self.map_big = False
        self.hazard_cool = 0.0
        self.rings = []
        self.ring_i = 0
        self.ring_timer = 0.0
        self.collision_tests = 0
        self.results_cache = None
        self.best_scores = self.load_scores()
        self.tutorial = False
        self.auto_light = True
        self.music_on = True
        self.light_stage = 0
        self.tut_step = 0
        self.tut_flags = {}
        self.tut_done_timer = None
        self.sprint_time = 0.0
        self.cam_turned = 0.0
        self.prev_yaw = 0.0

        self.setup_window()
        self.setup_lighting()
        self.build_world()
        self.build_rain()
        self.load_audio()
        self.build_ui()
        self.reset_game()
        self.apply_light('Storm')
        self.go_menu()

    # ------------------------------------------------------------------ setup
    def setup_window(self):
        window.exit_button.visible = False
        window.fps_counter.enabled = False
        for name in ('entity_counter', 'collider_counter'):
            try:
                getattr(window, name).enabled = False
            except Exception:
                pass
        window.title = 'RESCUEVERSE - 3D Flood Rescue'
        camera.fov = 80
        camera.clip_plane_far = 400
        camera.clip_plane_near = 0.1

    def setup_lighting(self):
        # CG: lighting - ambient fill + one directional "sun/moon" light with shadows.
        self.ambient = AmbientLight(color=rgb(100, 108, 128))
        self.sun = DirectionalLight(shadows=SHADOWS, shadow_map_resolution=Vec2(2048, 2048))
        self.sun.look_at(Vec3(0.55, -1.0, 0.45))
        self.sky = Sky()
        scene.fog_density = (35, 150)

    # ------------------------------------------------------------------ world
    def build_world(self):
        rng = random.Random(11)
        # --- ground
        Entity(model='plane', scale=(160, 1, 160), color=rgb(58, 74, 52), texture='grass',
               texture_scale=(70, 70), shader=WORLD_SHADER)

        city = Batch()                               # all static solid geometry (merged for speed)
        wins = Batch()                               # window glass (emissive, separate)

        # --- roads, markings and sidewalks
        asphalt, line = rgb(46, 48, 54), rgb(215, 205, 150)
        for c in ROAD_CENTRES:
            box(city, (c, 0.02, 0), (8, 0.04, 76), asphalt)
            box(city, (0, 0.021, c), (76, 0.04, 8), asphalt)
        for c in ROAD_CENTRES:
            for t in range(-36, 37, 4):
                if all(abs(t - o) > 5.5 for o in ROAD_CENTRES):
                    box(city, (c, 0.05, t), (0.25, 0.02, 2.0), line)
                    box(city, (t, 0.05, c), (2.0, 0.02, 0.25), line)
        for bx in BLOCK_CENTRES:
            for bz in BLOCK_CENTRES:
                if (bx, bz) != (0, 0):
                    box(city, (bx, 0.09, bz), (12, 0.18, 12), rgb(118, 118, 112))

        # --- buildings (one empty lot per block becomes a small garden)
        palette = [(196, 170, 130), (168, 98, 82), (130, 145, 160), (205, 195, 175),
                   (150, 130, 115), (120, 140, 125)]
        for bx in BLOCK_CENTRES:
            for bz in BLOCK_CENTRES:
                if (bx, bz) == (0, 0):
                    continue
                garden = rng.randrange(4)
                for i, (ox, oz) in enumerate([(-3, -3), (3, -3), (-3, 3), (3, 3)]):
                    cx, cz = bx + ox + rng.uniform(-0.2, 0.2), bz + oz + rng.uniform(-0.2, 0.2)
                    if i == garden:
                        box(city, (cx, 1.2, cz), (0.4, 2.0, 0.4), rgb(90, 60, 40))
                        ball(city, (cx, 3.0, cz), 2.8, rgb(46, 110, 56))
                        self.solids.append((cx - 0.4, cx + 0.4, cz - 0.4, cz + 0.4))
                        continue
                    w, d = rng.uniform(4.2, 4.8), rng.uniform(4.2, 4.8)
                    h = rng.uniform(5, 13)
                    col = rgb(*rng.choice(palette))
                    box(city, (cx, 0.18 + h / 2, cz), (w, h, d), col)
                    box(city, (cx, 0.18 + h + 0.1, cz), (w + 0.3, 0.2, d + 0.3), rgb(70, 70, 76))
                    box(city, (cx + rng.uniform(-1, 1), 0.18 + h + 0.55, cz + rng.uniform(-1, 1)),
                        (1.0, 0.7, 1.0), rgb(110, 110, 118))
                    rect = (cx - w / 2 - 0.05, cx + w / 2 + 0.05, cz - d / 2 - 0.05, cz + d / 2 + 0.05)
                    self.solids.append(rect)
                    self.cam_blockers.append((rect, h + 0.4))
                    for k in range(int((h - 1.2) // 3)):
                        wy = 1.8 + k * 3.0
                        for off in (-1.1, 1.1):
                            box(wins, (cx + off, wy, cz - d / 2 - 0.03), (0.8, 1.1, 0.06), color.white, shader=unlit_shader)
                            box(wins, (cx + off, wy, cz + d / 2 + 0.03), (0.8, 1.1, 0.06), color.white, shader=unlit_shader)
                            box(wins, (cx - w / 2 - 0.03, wy, cz + off), (0.06, 1.1, 0.8), color.white, shader=unlit_shader)
                            box(wins, (cx + w / 2 + 0.03, wy, cz + off), (0.06, 1.1, 0.8), color.white, shader=unlit_shader)

        # --- street lamps (poles are static; bulbs are emissive and can flicker)
        self.lamps = []
        for a in ROAD_CENTRES:
            for b in BLOCK_CENTRES:
                lx, lz = a + 3.4, b
                box(city, (lx, 2.4, lz), (0.15, 4.8, 0.15), rgb(55, 58, 64))
                box(city, (lx - 0.35, 4.8, lz), (0.8, 0.12, 0.12), rgb(55, 58, 64))
                self.solids.append((lx - 0.25, lx + 0.25, lz - 0.25, lz + 0.25))
                bulb = glow(None, (lx - 0.7, 4.65, lz), 0.35, rgb(255, 235, 170))
                halo = glow(None, (lx - 0.7, 4.65, lz), 1.8, rgb(255, 225, 150, 40))
                self.lamps.append((bulb, halo))

        # --- relief camp (the safe, elevated zone)
        self.build_camp(city)

        # --- obstacles: cars, barricades, debris
        self.make_car(city, -30, 16, True, (200, 40, 40))
        self.make_car(city, 10, -22, False, (40, 90, 200))
        self.make_car(city, 30, -14, True, (235, 235, 235))
        self.make_car(city, -20, -10, False, (240, 200, 30))
        self.make_barricade(city, 30, 2)
        self.make_barricade(city, -10, 12)
        box(city, (20, 0.5, -30), (3.0, 1.0, 5.0), rgb(92, 66, 44), rotation_y=12)
        box(city, (19, 1.1, -29), (0.5, 0.5, 4.0), rgb(70, 50, 36), rotation_y=40)
        self.solids.append((18.2, 21.8, -32.8, -27.2))

        groups = city.finish()
        self.city = max(groups, key=lambda g: len(g.model.vertices) if g.model else 0)
        self.wins = wins.finish()[0]

        # --- dynamic gameplay objects
        self.zones = [FloodZone(*z) for z in ZONE_DATA]
        self.wires = [LiveWire(*w) for w in WIRE_DATA]
        self.crates = [Crate(k, p) for k, p in CRATE_DATA]
        self.all_civs = [Civilian(*c) for c in CIVILIAN_DATA]
        self.civilians = list(self.all_civs)
        self.boat = Boat()
        self.player = Player()
        if SHADOWS:
            try:
                self.sun.update_bounds(self.city)
            except Exception:
                pass

    def build_camp(self, city):
        box(city, (0, CAMP_HEIGHT / 2, 0), (12, CAMP_HEIGHT, 12), rgb(165, 168, 170))
        box(city, (0, CAMP_HEIGHT + 0.01, 0), (11, 0.02, 11), rgb(185, 190, 190))
        # helipad "H"
        self.pad = Entity(model='circle', rotation_x=90, position=(0, CAMP_HEIGHT + 0.04, 0), scale=8.6,
                          color=rgb(30, 130, 80), shader=unlit_with_fog_shader)
        for hx in (-1.0, 1.0):
            box(city, (hx, CAMP_HEIGHT + 0.06, 0), (0.4, 0.02, 3.0), rgb(240, 240, 240))
        box(city, (0, CAMP_HEIGHT + 0.06, 0), (2.0, 0.02, 0.4), rgb(240, 240, 240))
        # tents (cone with 4 sides = pyramid)
        try:
            tent_model = Cone(4)
            tent_model.generate_normals()
        except Exception:
            tent_model = 'cube'
        for tx, tz, col in [(-4.2, -4.2, (240, 240, 240)), (4.2, -4.2, (255, 150, 50))]:
            Entity(model=tent_model, position=(tx, CAMP_HEIGHT + 1.1, tz), scale=(4.2, 2.2, 4.2),
                   rotation_y=45, color=rgb(*col), shader=WORLD_SHADER)
            self.solids.append((tx - 1.7, tx + 1.7, tz - 1.7, tz + 1.7))
        # medical cross sign
        box(city, (-4.2, CAMP_HEIGHT + 2.6, -4.2), (0.9, 0.28, 0.1), rgb(220, 30, 30))
        box(city, (-4.2, CAMP_HEIGHT + 2.6, -4.2), (0.28, 0.9, 0.1), rgb(220, 30, 30))
        # flag pole with waving flag
        box(city, (-4.8, 3.2, 4.6), (0.14, 6.0, 0.14), rgb(210, 210, 215))
        self.flag = Entity(position=(-4.1, 5.4, 4.6))
        box(self.flag, (0, 0, 0), (1.5, 0.95, 0.05), rgb(10, 100, 50))
        box(self.flag, (-0.52, 0, -0.03), (0.38, 0.95, 0.05), rgb(245, 245, 245))
        # beacon column and ring (visible from far away)
        self.beacon = glow(None, (0, 9, 0), (0.5, 18, 0.5), rgb(60, 255, 150, 55), model='cube')
        self.beacon_ring = Entity(model='circle', rotation_x=90, position=(0, CAMP_HEIGHT + 0.08, 0),
                                  scale=10.5, color=rgb(80, 255, 170, 90), shader=unlit_with_fog_shader)
        self.solids.append((-5.2, -4.4, 4.0, 5.2))     # flag pole base

    def make_car(self, parent, x, z, along_z, rgbcol):
        sx, sz = (2.1, 4.4) if along_z else (4.4, 2.1)
        cabin = (1.7, 2.3) if along_z else (2.3, 1.7)
        box(parent, (x, 0.75, z), (sx, 0.8, sz), rgb(*rgbcol))
        box(parent, (x, 1.45, z), (cabin[0], 0.65, cabin[1]), rgb(*[max(0, c - 40) for c in rgbcol]))
        box(parent, (x, 1.47, z), (cabin[0] + 0.04, 0.4, cabin[1] + 0.04), rgb(40, 55, 75))
        for wx in (-1, 1):
            for wz in (-1, 1):
                px = x + wx * (sx / 2 - (0.05 if along_z else 0.9))
                pz = z + wz * (sz / 2 - (0.9 if along_z else 0.05))
                box(parent, (px, 0.32, pz), (0.35, 0.65, 0.65) if along_z else (0.65, 0.65, 0.35), rgb(20, 20, 24))
        self.solids.append((x - sx / 2, x + sx / 2, z - sz / 2, z + sz / 2))

    def make_barricade(self, parent, x, z):
        box(parent, (x, 0.6, z), (8, 1.0, 0.5), rgb(245, 245, 245))
        for i in range(-3, 4, 2):
            box(parent, (x + i, 0.6, z), (0.9, 1.02, 0.52), rgb(230, 60, 40))
        for sx in (-3.6, 3.6):
            box(parent, (x + sx, 0.3, z), (0.2, 0.6, 0.2), rgb(60, 60, 60))
        self.solids.append((x - 4, x + 4, z - 0.4, z + 0.4))

    # ------------------------------------------------------------------ audio
    def load_audio(self):
        """Loads the sound effects and background music from /sounds (game still runs without audio)."""
        names = ['rain', 'music', 'thunder', 'pickup', 'deliver', 'jacket', 'medkit', 'click', 'warn', 'lost',
                 'win', 'lose', 'zap', 'siren', 'step', 'splash']
        for n in names:
            try:
                path = SOUND_DIR / f'{n}.wav'
                if path.exists():
                    vol = {'rain': 0.28, 'music': 0.22}.get(n, 0.7)
                    self.sfx[n] = Audio(path, autoplay=False, loop=(n in ('rain', 'music')), volume=vol)
            except Exception:
                pass
        self.start_loops()

    def start_loops(self):
        for n in ('rain', 'music'):
            s = self.sfx.get(n)
            if s is None or getattr(s, 'clip', None) is None or self.muted:
                continue
            if n == 'music' and not self.music_on:
                continue
            try:
                s.play()
            except Exception:
                pass

    def play(self, name, vol=None):
        s = self.sfx.get(name)
        if s is None or self.muted or getattr(s, 'clip', None) is None:
            return
        try:
            if vol is not None:
                s.volume = vol
            s.play()
        except Exception:
            pass

    def toggle_mute(self):
        self.muted = not self.muted
        for n, s in self.sfx.items():
            try:
                if getattr(s, 'clip', None) is not None and self.muted:
                    s.stop(destroy=False)
            except Exception:
                pass
        if not self.muted:
            self.start_loops()
        self.toast('Sound OFF' if self.muted else 'Sound ON', COL_DIM, 2)

    def toggle_music(self):
        self.music_on = not self.music_on
        m = self.sfx.get('music')
        try:
            if m is not None and getattr(m, 'clip', None) is not None:
                if self.music_on and not self.muted:
                    m.play()
                else:
                    m.stop(destroy=False)
        except Exception:
            pass
        self.toast('Music ON' if self.music_on else 'Music OFF', COL_DIM, 2)

    def build_rain(self):
        # CG: simple particle system - 100 falling streaks that follow the camera
        self.drops = []
        for _ in range(100):
            d = Entity(model='cube', scale=(0.018, 0.55, 0.018), color=rgb(205, 215, 235, 120),
                       shader=unlit_shader, position=(0, -50, 0))
            d.off = Vec3(random.uniform(-16, 16), random.uniform(0, 14), random.uniform(-16, 16))
            self.drops.append(d)
        # ripple pool for water movement
        for _ in range(10):
            r = Entity(model='circle', rotation_x=90, scale=0.1, color=rgb(255, 255, 255, 0),
                       shader=unlit_shader)
            r.age = 9.9
            self.rings.append(r)

    # --------------------------------------------------------------------- UI
    def build_ui(self):
        U = camera.ui
        # ================= HUD =================
        self.hud = Entity(parent=U)
        h = self.hud
        panel(h, 0.40, 0.17, -0.67, 0.405)
        self.t_time = mk_text('05:00', -0.865, 0.475, 2.4, COL_TEXT, parent=h)
        self.t_score = mk_text('Score 0', -0.865, 0.395, 1.3, COL_INFO, parent=h)
        self.t_resc = mk_text('Rescued 0/8   Lost 0', -0.865, 0.352, 1.1, COL_TEXT, parent=h)

        panel(h, 0.56, 0.255, -0.60, -0.355)
        self.t_h = mk_text('HEALTH', -0.865, -0.245, 0.9, COL_DIM, parent=h)
        self.bar_health = Bar(h, -0.745, -0.262, 0.30, 0.022, COL_GOOD)
        self.t_s = mk_text('STAMINA', -0.865, -0.294, 0.9, COL_DIM, parent=h)
        self.bar_stam = Bar(h, -0.745, -0.311, 0.30, 0.022, COL_INFO)
        self.t_c = mk_text('CARRYING', -0.865, -0.343, 0.9, COL_DIM, parent=h)
        self.bar_carry = Bar(h, -0.745, -0.360, 0.30, 0.022, COL_GOOD)
        self.t_carry_name = mk_text('-', -0.435, -0.343, 0.8, COL_DIM, parent=h)
        self.t_items = mk_text('LIFE JACKET x3 [F]    MEDKIT x2 [R]', -0.865, -0.405, 1.0, COL_TEXT, parent=h)
        self.t_jacket = mk_text('', -0.865, -0.442, 0.95, COL_WARN, parent=h)

        panel(h, 0.50, 0.105, 0, 0.445)
        self.t_obj = mk_text('', 0, 0.485, 1.05, COL_TEXT, origin=(0, .5), parent=h)
        self.t_flood_lbl = mk_text('FLOOD LEVEL', -0.225, 0.438, 0.75, COL_DIM, parent=h)
        self.bar_flood = Bar(h, -0.225, 0.425, 0.45, 0.018, COL_INFO)

        # compass (points to nearest survivor or to the relief camp)
        panel(h, 0.24, 0.17, 0.745, 0.405)
        self.compass = Entity(parent=h, x=0.665, y=0.405, z=-0.1)
        ui_quad(self.compass, scale=(0.085, 0.085), color=rgb(30, 45, 65, 230), model='circle', z=0.1)
        self.needle = Entity(parent=self.compass)
        ui_quad(self.needle, y=0.012, scale=(0.012, 0.05), color=COL_WARN)
        ui_quad(self.needle, y=0.043, scale=0.026, rotation_z=45, color=COL_WARN)
        self.t_target = mk_text('Target', 0.715, 0.462, 0.85, COL_DIM, parent=h)
        self.t_target_d = mk_text('', 0.715, 0.425, 1.0, COL_TEXT, parent=h)
        self.t_cam = mk_text('', 0.715, 0.385, 0.75, COL_DIM, parent=h)

        self.t_prompt = mk_text('', 0, -0.30, 1.4, COL_TEXT, origin=(0, 0), parent=h)
        self.t_warn = mk_text('', 0, -0.23, 1.9, COL_BAD, origin=(0, 0), parent=h)
        self.t_hint = mk_text('WASD move  |  Shift sprint  |  E pick up  |  R medkit  |  F jacket  |  '
                              'B boat  |  C camera  |  M map  |  N sound  |  F1 concepts  |  Esc pause / controls',
                              0, -0.485, 0.72, rgb(150, 162, 180), origin=(0, 0), parent=h)

        self.toast_texts = [mk_text('', 0, 0.355 - i * 0.042, 1.1, COL_TEXT, origin=(0, .5), parent=h)
                            for i in range(4)]

        # mini-map (bottom right)
        self.mm = Entity(parent=h, x=0.655, y=-0.255, z=0.1)
        self.mm_size = 0.40
        self.mm_scale = self.mm_size / 76.0
        panel(self.mm, 0.44, 0.44, 0, 0, rgb(8, 14, 22, 200), z=0.6)
        ui_quad(self.mm, scale=(self.mm_size, self.mm_size), color=rgb(55, 72, 52), z=0.5)
        s = self.mm_scale
        for c in ROAD_CENTRES:
            ui_quad(self.mm, x=c * s, scale=(8 * s, 76 * s), color=rgb(70, 72, 80), z=0.45)
            ui_quad(self.mm, y=c * s, scale=(76 * s, 8 * s), color=rgb(70, 72, 80), z=0.45)
        self.mm_zones = []
        for z in self.zones:
            q = ui_quad(self.mm, x=z.cx * s, y=z.cz * s, scale=(z.w * s, z.d * s), color=rgb(60, 140, 255, 0), z=0.4)
            self.mm_zones.append(q)
        ui_quad(self.mm, scale=(12 * s, 12 * s), color=rgb(40, 190, 110), z=0.35)
        for w in self.wires:
            ui_quad(self.mm, x=w.x * s, y=w.z * s, scale=0.011, color=COL_BAD, z=0.3, model='circle')
        self.mm_crates = []
        for c in self.crates:
            q = ui_quad(self.mm, x=c.x * s, y=c.z * s, scale=0.011,
                        color=rgb(255, 150, 40) if c.kind == 'jacket' else rgb(240, 240, 240), z=0.3)
            self.mm_crates.append(q)
        self.mm_civs = [ui_quad(self.mm, scale=0.016, color=COL_WARN, z=0.25, model='circle')
                        for _ in self.civilians]
        self.mm_player = Entity(parent=self.mm, z=0.1)
        ui_quad(self.mm_player, scale=0.014, color=color.white, model='circle')
        ui_quad(self.mm_player, y=0.016, scale=(0.005, 0.02), color=color.white)
        self.mm_boat = ui_quad(self.mm, scale=0.014, rotation_z=45, color=rgb(60, 220, 255), z=0.28)
        self.t_map = mk_text('MAP  [M] enlarge', -0.21, 0.208, 0.7, COL_DIM, parent=self.mm)

        self.t_boat = mk_text('', -0.60, -0.442, 0.95, COL_INFO, parent=h)
        self.tut_panel = Entity(parent=h, enabled=False)
        panel(self.tut_panel, 0.62, 0.17, -0.56, 0.20)
        self.t_tut_head = mk_text('', -0.865, 0.268, 1.0, COL_WARN, parent=self.tut_panel)
        self.t_tut_body = mk_text('', -0.865, 0.232, 0.95, COL_TEXT, parent=self.tut_panel)

        # damage / lightning overlays
        self.dmg = ui_quad(U, scale=(3, 2), color=rgb(255, 0, 0, 0), z=5)
        self.flashq = ui_quad(U, scale=(3, 2), color=rgb(255, 255, 255, 0), z=4.9)

        # F1 concept monitor
        self.concepts = Entity(parent=U, enabled=False)
        panel(self.concepts, 0.62, 0.50, -0.55, 0.02, rgb(5, 10, 18, 215))
        self.t_concepts = mk_text('', -0.855, 0.255, 0.82, rgb(200, 235, 255), parent=self.concepts)

        # ================= MENU =================
        self.menu = Entity(parent=U, enabled=False)
        panel(self.menu, 0.95, 0.90, 0, 0.0, rgb(6, 12, 22, 205))
        mk_text('RESCUEVERSE', 0, 0.35, 4.2, rgb(255, 160, 40), origin=(0, 0), parent=self.menu)
        mk_text('3D FLOOD RESCUE  -  SURVIVAL  -  EMERGENCY DECISIONS', 0, 0.275, 1.1, COL_INFO,
                origin=(0, 0), parent=self.menu)
        mk_text('Rescue 8 stranded civilians before the city floods and time runs out.\n'
                'Plan your routes, ration your supplies, avoid live wires.', 0, 0.20, 1.0, COL_TEXT,
                origin=(0, 0), parent=self.menu)
        Button(parent=self.menu, text='START MISSION', y=0.085, scale=(0.36, 0.07), color=rgb(30, 120, 80),
               highlight_color=rgb(40, 160, 105), on_click=self.start_game)
        Button(parent=self.menu, text='TUTORIAL (PRACTICE)', y=0.005, scale=(0.36, 0.07), color=rgb(100, 60, 150),
               highlight_color=rgb(135, 85, 195), on_click=self.start_tutorial)
        self.btn_diff = Button(parent=self.menu, text='DIFFICULTY: NORMAL', y=-0.075, scale=(0.36, 0.07),
                               color=rgb(140, 100, 20), highlight_color=rgb(190, 140, 30), on_click=self.cycle_difficulty)
        Button(parent=self.menu, text='HOW TO PLAY', y=-0.155, scale=(0.36, 0.07), color=rgb(30, 90, 150),
               highlight_color=rgb(45, 120, 190), on_click=self.go_howto)
        Button(parent=self.menu, text='QUIT', y=-0.235, scale=(0.36, 0.07), color=rgb(130, 40, 40),
               highlight_color=rgb(170, 55, 55), on_click=application.quit)
        self.t_best = mk_text('', 0, -0.315, 0.95, COL_WARN, origin=(0, 0), parent=self.menu)
        mk_text('HCI & Computer Graphics (LAB)   |   Areeba Shehzadi   |   BSCS-5A   |   242201007', 0, -0.39,
                0.8, COL_DIM, origin=(0, 0), parent=self.menu)

        # ================= HOW TO PLAY =================
        self.howto = Entity(parent=U, enabled=False)
        panel(self.howto, 1.4, 0.94, 0, 0, rgb(6, 12, 22, 238))
        mk_text('HOW TO PLAY', 0, 0.42, 2.2, rgb(255, 160, 40), origin=(0, 0), parent=self.howto)
        mk_text(
            'MISSION\n'
            'Pick up every survivor (orange markers) and carry them to the green Relief Camp in the centre of the\n'
            'city. You carry ONE person at a time. New to the game? Try the TUTORIAL from the main menu first.\n\n'
            'CONTROLS\n'
            'W A S D move        Shift sprint        E pick up / put down        R medkit        F life jacket (15 s)\n'
            'B board / leave the rescue boat        C camera view        Right-mouse drag / arrows rotate camera\n'
            'Mouse wheel zoom        M map        L lighting        T auto day-night        N sound        U music\n'
            'F1 CG & HCI concept monitor        H hide hints        Esc pause (shows all controls)\n\n'
            'DECISIONS THAT MATTER\n'
            '- Water keeps rising. Shallow water slows you. DEEP water hurts unless you wear a life jacket.\n'
            '- Life jackets and medkits are LIMITED. Collect crates (orange = jacket, white = medkit).\n'
            '- The RESCUE BOAT (near the south-west of the camp) crosses deep water fast and safely, but it has\n'
            '  limited fuel and is slow on dry roads. Decide where to use it.\n'
            '- Injured survivors lose condition fastest. A medkit restores their condition.\n'
            '- Fallen power lines (red zones) electrocute you. Cars and barricades block roads.\n'
            '- Evening falls during the mission: it gets darker, follow the compass and street lamps.\n'
            '- Reach 0 condition and the survivor is lost. Health 0 and the mission fails.',
            -0.66, 0.37, 0.82, COL_TEXT, parent=self.howto)
        Button(parent=self.howto, text='BACK', y=-0.415, scale=(0.26, 0.06), color=rgb(30, 90, 150),
               highlight_color=rgb(45, 120, 190), on_click=self.go_menu)

        # ================= PAUSE =================
        self.pause = Entity(parent=U, enabled=False)
        panel(self.pause, 0.92, 0.80, 0, 0, rgb(6, 12, 22, 232))
        mk_text('PAUSED', 0, 0.34, 2.8, COL_TEXT, origin=(0, 0), parent=self.pause)
        mk_text('CONTROLS', -0.43, 0.26, 1.1, rgb(255, 160, 40), parent=self.pause)
        mk_text('W A S D      move\nShift        sprint\nE            pick up / put down\nR            medkit\n'
                'F            life jacket\nB            board / leave boat\nC            camera view\nV            recentre camera',
                -0.43, 0.22, 0.88, COL_TEXT, parent=self.pause)
        mk_text('Right-mouse  rotate camera\nMouse wheel  zoom\nM            map\nL            lighting\n'
                'T            auto day-night\nN            sound on/off\nU            music on/off\nF1           CG & HCI monitor',
                0.02, 0.22, 0.88, COL_TEXT, parent=self.pause)
        Button(parent=self.pause, text='RESUME', x=-0.30, y=-0.30, scale=(0.26, 0.065), color=rgb(30, 120, 80),
               highlight_color=rgb(40, 160, 105), on_click=self.resume_game)
        Button(parent=self.pause, text='RESTART', x=0.0, y=-0.30, scale=(0.26, 0.065), color=rgb(30, 90, 150),
               highlight_color=rgb(45, 120, 190), on_click=self.restart_current)
        Button(parent=self.pause, text='MAIN MENU', x=0.30, y=-0.30, scale=(0.26, 0.065), color=rgb(130, 40, 40),
               highlight_color=rgb(170, 55, 55), on_click=self.go_menu)

        # ================= RESULTS =================
        self.results = Entity(parent=U, enabled=False)
        panel(self.results, 1.24, 0.94, 0, 0, rgb(6, 12, 22, 236))
        self.t_res_title = mk_text('', 0, 0.42, 2.4, COL_GOOD, origin=(0, 0), parent=self.results)
        self.t_res_rating = mk_text('A', 0.40, 0.25, 8, COL_WARN, origin=(0, 0), parent=self.results)
        self.stars = []
        for i in range(3):
            sx = 0.28 + i * 0.12
            a = ui_quad(self.results, x=sx, y=0.115, scale=0.05, color=rgb(255, 205, 50), z=0.1)
            b = ui_quad(self.results, x=sx, y=0.115, scale=0.05, rotation_z=45, color=rgb(255, 205, 50), z=0.1)
            self.stars.append((a, b))
        self.t_res_lines = mk_text('', -0.58, 0.34, 0.95, COL_TEXT, parent=self.results)
        self.t_res_goals = mk_text('', 0.06, 0.06, 0.88, COL_TEXT, parent=self.results)
        self.t_res_tips = mk_text('', -0.58, -0.17, 0.88, COL_INFO, parent=self.results)
        Button(parent=self.results, text='PLAY AGAIN', x=-0.17, y=-0.42, scale=(0.30, 0.06),
               color=rgb(30, 120, 80), highlight_color=rgb(40, 160, 105), on_click=self.start_game)
        Button(parent=self.results, text='MAIN MENU', x=0.17, y=-0.42, scale=(0.30, 0.06),
               color=rgb(30, 90, 150), highlight_color=rgb(45, 120, 190), on_click=self.go_menu)

    # --------------------------------------------------------- state changes
    def cycle_difficulty(self):
        self.diff_name = DIFF_ORDER[(DIFF_ORDER.index(self.diff_name) + 1) % len(DIFF_ORDER)]
        self.diff = DIFFICULTY[self.diff_name]
        self.btn_diff.text = f'DIFFICULTY: {self.diff_name}'
        self.play('click')

    def hide_all_screens(self):
        for s in (self.menu, self.howto, self.pause, self.results):
            s.enabled = False

    def go_menu(self):
        self.hide_all_screens()
        self.state = 'menu'
        self.tutorial = False
        self.diff = DIFFICULTY[self.diff_name]
        self.hud.enabled = False
        self.concepts.enabled = False
        self.reset_game()
        self.apply_light('Storm')
        self.flood_t = 70            # show a flooded city behind the menu
        self.menu.enabled = True
        self.player.body.enabled = True
        best = self.best_scores[0] if self.best_scores else None
        set_text(self.t_best, f"Best score: {best['score']}  (rating {best['rating']})" if best else 'No missions played yet')

    def go_howto(self):
        self.hide_all_screens()
        self.state = 'howto'
        self.howto.enabled = True

    def start_game(self):
        self.hide_all_screens()
        self.tutorial = False
        self.diff = DIFFICULTY[self.diff_name]
        self.reset_game()
        self.apply_light('Storm')
        self.state = 'playing'
        self.hud.enabled = True
        self.set_cam_mode(0, snap=True)
        self.toast(f'Mission started ({self.diff_name}) - find the survivors!', COL_INFO)
        self.play('siren', 0.5)

    def start_tutorial(self):
        self.hide_all_screens()
        self.tutorial = True
        self.diff = TUTORIAL_DIFF
        self.reset_game()
        self.apply_light('Storm')
        self.state = 'playing'
        self.hud.enabled = True
        self.set_cam_mode(0, snap=True)
        self.toast('Practice mission - follow the steps on the left. No time limit!', COL_INFO, 6)
        self.play('click')

    def restart_current(self):
        if self.tutorial:
            self.start_tutorial()
        else:
            self.start_game()

    def resume_game(self):
        self.pause.enabled = False
        self.hud.enabled = True
        self.state = 'playing'

    def reset_game(self):
        self.play_t = 0.0
        self.flood_t = 0.0
        self.score = 0
        self.health = 100.0
        self.stamina = 100.0
        self.game_time = self.diff['time']
        self.jackets = self.diff['jackets']
        self.medkits = self.diff['medkits']
        self.pending_thunder = None
        self.jacket_t = 0.0
        self.carrying = None
        self.rescued_count = 0
        self.lost_count = 0
        self.delivery_points = 0
        self.stats = dict(jackets_used=0, medkits_used=0, deep_time=0.0, wire_hits=0, bumps=0,
                          distance=0.0, near_misses=0, boat_time=0.0)
        self.hint_stage = 99 if self.tutorial else 0
        self.end_timer = None
        self.bump_cool = 0.0
        self.light_stage = 0
        self.tut_step = 0
        self.tut_flags = {}
        self.sprint_time = 0.0
        self.cam_turned = 0.0
        self.prev_yaw = 0.0
        self.toasts.clear()
        self.player.set_position(0, 4)
        self.player.root.y = CAMP_HEIGHT
        self.player.heading = 180
        self.player.root.rotation_y = 180
        self.cam_yaw = 0.0
        # survivors: the tutorial uses only the first two, placed close to the camp
        self.civilians = self.all_civs[:2] if self.tutorial else list(self.all_civs)
        for i, c in enumerate(self.all_civs):
            if self.tutorial and i < 2:
                c.home = Vec3(TUTORIAL_HOMES[i][0], 0, TUTORIAL_HOMES[i][1])
            else:
                c.home = Vec3(c.home0.x, 0, c.home0.z)
            c.reset()
            c.root.enabled = c in self.civilians
        if self.tutorial:
            self.all_civs[1].cond = 45.0
        for c in self.crates:
            c.taken = False
            c.root.enabled = True
        for q in self.mm_crates:
            q.enabled = True
        for z in self.zones:
            z.stage = 0
        self.boat.reset()
        self.cam_aim = Vec3(0, 2, 4)
        self.cam_eye = Vec3(0, 9, -6)

    def set_cam_mode(self, idx, snap=False):
        self.cam_mode = idx % len(CAMERA_MODES)
        p = CAMERA_MODES[self.cam_mode][1]
        self.cam_dist_target = p['dist']
        self.cam_pitch = p['pitch']
        if snap:
            self.cam_dist = p['dist']

    def set_stars(self, count, visible=True):
        for i, (a, b) in enumerate(self.stars):
            a.enabled = b.enabled = visible
            col = rgb(255, 205, 50) if i < count else rgb(70, 78, 92)
            a.color = b.color = col

    def end_game(self, reason):
        if self.state != 'playing':
            return
        self.state = 'results'
        self.hud.enabled = False
        self.concepts.enabled = False
        n = len(self.civilians)
        if self.tutorial:
            self.t_res_title.text, self.t_res_title.color = 'TUTORIAL COMPLETE', COL_GOOD
            self.t_res_rating.text = ''
            self.set_stars(0, visible=False)
            self.t_res_lines.text = ('You practised:\n\n  [x] Walking and sprinting\n  [x] Rotating and changing the camera\n'
                                     '  [x] Picking up and delivering survivors\n  [x] Life jacket and medkit\n\n'
                                     'Not covered yet:\n  - Rising flood zones, live wires and the rescue boat [B]\n'
                                     '  - Evening falls: day turns to night')
            self.t_res_goals.text = ''
            self.t_res_tips.text = 'Ready? Press PLAY AGAIN (or Enter) to start the real mission.'
            self.play('win')
            self.results.enabled = True
            return
        alive = self.health > 0
        all_done = self.rescued_count == n
        base = self.delivery_points
        time_bonus = int(max(0, self.game_time - self.play_t) * 0.5) if (all_done and alive) else 0
        health_bonus = int(self.health * 0.5) if alive else 0
        res_bonus = (self.jackets + self.medkits) * 15 if (all_done and alive) else 0
        pen_lost = self.lost_count * 75
        pen_wire = self.stats['wire_hits'] * 10
        total = max(0, base + time_bonus + health_bonus + res_bonus - pen_lost - pen_wire)
        total = int(total * self.diff['score'])
        k = max(1, n) / 6
        th = [350 * k, 550 * k, 750 * k, 900 * k]
        rating = 'S' if total >= th[3] else 'A' if total >= th[2] else 'B' if total >= th[1] else 'C' if total >= th[0] else 'D'
        stars = sum(1 for t in th[:3] if total >= t)
        title, tcol = {
            'complete': ('MISSION COMPLETE', COL_GOOD),
            'timeup': ('TIME IS UP', COL_WARN),
            'down': ('RESCUER DOWN', COL_BAD),
        }[reason]
        lines = (f"Survivors rescued ........ {self.rescued_count} / {n}\n"
                 f"Survivors lost ........... {self.lost_count}\n"
                 f"Time used ................ {int(self.play_t // 60):02d}:{int(self.play_t % 60):02d}\n"
                 f"Health remaining ......... {int(max(0, self.health))}%\n\n"
                 f"Rescue points ............ {base}\n"
                 f"Time bonus ............... +{time_bonus}\n"
                 f"Health bonus ............. +{health_bonus}\n"
                 f"Unused supplies bonus .... +{res_bonus}\n"
                 f"Lost survivors ........... -{pen_lost}\n"
                 f"Electric shocks .......... -{pen_wire}\n"
                 f"FINAL SCORE ({self.diff_name}, x{self.diff['score']}) ... {total}")
        goals = [
            ('All survivors rescued', self.rescued_count == n),
            ('No survivors lost', self.lost_count == 0),
            ('No electric shocks', self.stats['wire_hits'] == 0),
            ('25% of the time left at the end', all_done and (self.game_time - self.play_t) >= 0.25 * self.game_time),
            ('Health above 60%', self.health > 60),
            ('Used the rescue boat', self.stats['boat_time'] > 3),
        ]
        goal_txt = 'GOALS FOR A PERFECT RUN\n' + '\n'.join(('[x] ' if ok else '[ ] ') + name for name, ok in goals)
        if stars < 3:
            goal_txt += f'\n\nNext star: +{int(th[stars] - total) + 1} points'
        else:
            goal_txt += '\n\nThree stars - excellent!'
        tips = ['DECISION FEEDBACK']
        if self.lost_count:
            tips.append('- Survivors were lost. Rescue injured people first - their condition drops fastest.')
        if self.stats['deep_time'] > 6 and self.stats['jackets_used'] == 0:
            tips.append(f"- You spent {self.stats['deep_time']:.0f}s in deep water without a life jacket.")
        if self.stats['boat_time'] < 3 and self.stats['deep_time'] > 10:
            tips.append('- The rescue boat [B] crosses deep water safely. Use its fuel on the flooded roads.')
        if self.medkits > 0 and self.lost_count:
            tips.append('- You ended with unused medkits. Use them on injured survivors early.')
        if self.stats['wire_hits']:
            tips.append(f"- You touched live wires {self.stats['wire_hits']}x. Water + electricity is lethal; detour.")
        if self.stats['bumps'] > 25:
            tips.append('- Many collisions with obstacles. Plan routes around cars and barricades.')
        if len(tips) == 1:
            tips.append('- Excellent route planning and resource management!')
        self.t_res_title.text, self.t_res_title.color = title, tcol
        self.t_res_rating.text = rating
        self.t_res_rating.color = {'S': rgb(255, 215, 60), 'A': COL_GOOD, 'B': COL_INFO, 'C': COL_WARN,
                                   'D': COL_BAD}[rating]
        self.set_stars(stars)
        self.t_res_lines.text = lines
        self.t_res_goals.text = goal_txt
        self.t_res_tips.text = '\n'.join(tips[:5])
        self.play('win' if reason == 'complete' and self.lost_count == 0 else ('lose' if reason == 'down' else 'deliver'))
        self.results.enabled = True
        self.results_cache = dict(score=total, rating=rating, rescued=self.rescued_count, level=self.diff_name,
                                  stars=stars, date=datetime.date.today().isoformat())
        self.save_score(self.results_cache)

    # ------------------------------------------------------------ persistence
    def load_scores(self):
        try:
            return json.loads(SCORES_FILE.read_text())
        except Exception:
            return []

    def save_score(self, entry):
        self.best_scores.append(entry)
        self.best_scores.sort(key=lambda e: e['score'], reverse=True)
        self.best_scores = self.best_scores[:5]
        try:
            SCORES_FILE.write_text(json.dumps(self.best_scores, indent=2))
        except Exception:
            pass

    # --------------------------------------------------------------- feedback
    def toast(self, msg, col=COL_TEXT, dur=4.0):
        """HCI: immediate, non-blocking feedback messages."""
        if self.toasts and self.toasts[-1]['msg'] == msg and self.toasts[-1]['life'] > dur - 1:
            return
        self.toasts.append(dict(msg=msg, col=col, life=dur))
        self.toasts = self.toasts[-4:]

    def hurt(self, amount, shake=0.25):
        self.health -= amount
        self.flash = min(1.0, self.flash + 0.35)
        self.shake = max(self.shake, shake)

    # ----------------------------------------------------------------- lights
    def apply_light(self, name):
        self.light_name = name
        self._set_light(LIGHT_PRESETS[name])

    def _set_light(self, p):
        self.ambient.color = rgb(*p['ambient'])
        self.sun.color = rgb(*p['sun'])
        scene.fog_color = rgb(*p['fog'])
        self.sky.color = rgb(*p['sky'])
        window.color = rgb(*p['bg'])
        self.win_color = rgb(*p['windows'])
        self.lamp_level = p['lamp']
        self.wins.color = self.win_color
        self.base_ambient = p['ambient']
        self.base_sun = p['sun']

    def auto_light_update(self):
        """CG: lighting animation - blend Storm -> Dusk -> Night over the mission."""
        prog = clamp(self.play_t / max(1.0, self.game_time), 0, 1)
        for (t0, n0), (t1, n1) in zip(LIGHT_KEYS, LIGHT_KEYS[1:]):
            if t0 <= prog <= t1:
                u = 0 if t1 == t0 else (prog - t0) / (t1 - t0)
                a, b = LIGHT_PRESETS[n0], LIGHT_PRESETS[n1]
                mix = {}
                for key in ('ambient', 'sun', 'fog', 'sky', 'windows', 'bg'):
                    mix[key] = tuple(a[key][i] + (b[key][i] - a[key][i]) * u for i in range(3))
                mix['lamp'] = a['lamp'] + (b['lamp'] - a['lamp']) * u
                self._set_light(mix)
                break
        stage = 0 if prog < 0.42 else (1 if prog < 0.70 else 2)
        self.light_name = ('Storm', 'Dusk', 'Night')[stage]
        if stage > self.light_stage:
            self.light_stage = stage
            self.toast('Evening is falling - visibility is dropping.' if stage == 1 else
                       'Night has fallen! Follow the compass and the street lamps.', COL_WARN, 5)

    # ------------------------------------------------------------- game logic
    def zone_depth(self, x, z):
        best, zone = 0.0, None
        for zn in self.zones:
            if zn.contains(x, z) and zn.depth > best:
                best, zone = zn.depth, zn
        return best, zone

    def in_camp(self, x, z, margin=0.0):
        r = CAMP_RECT
        return r[0] - margin <= x <= r[1] + margin and r[2] - margin <= z <= r[3] + margin

    def blocked(self, x, z, r=PLAYER_RADIUS):
        for rect in self.solids:
            self.collision_tests += 1
            if circle_rect_overlap(x, z, r, rect):
                return True
        return False

    def move_player(self, dx, dz, r=PLAYER_RADIUS):
        """CG: collision detection + response - axis-separated so the player slides along walls."""
        p = self.player
        hit = False
        nx = clamp(p.px + dx, -WORLD_LIMIT, WORLD_LIMIT)
        if self.blocked(nx, p.pz, r):
            hit = True
        else:
            p.px = nx
        nz = clamp(p.pz + dz, -WORLD_LIMIT, WORLD_LIMIT)
        if self.blocked(p.px, nz, r):
            hit = True
        else:
            p.pz = nz
        if hit and self.bump_cool <= 0:
            self.stats['bumps'] += 1
            self.bump_cool = 0.35
        p.root.x, p.root.z = p.px, p.pz

    def nearest_waiting(self, radius):
        best, bd = None, radius
        for c in self.civilians:
            if c.state == 'waiting':
                d = distance_xz(self.player.root.position, c.root.position)
                if d < bd:
                    best, bd = c, d
        return best

    def pick_up(self, c):
        c.state = 'carried'
        self.carrying = c
        self.tut_flags['pickup'] = True
        c.root.parent = self.player.carry_slot
        c.root.position = Vec3(0.63, -0.25, -0.1)
        c.root.rotation = Vec3(0, 0, 90)
        c.root.scale = 0.7
        c.marker.enabled = False
        c.ring.enabled = False
        self.play('pickup')
        self.toast(f'Picked up {c.name}. Carry them to the Relief Camp!', COL_GOOD)

    def put_down(self):
        c = self.carrying
        if not c:
            return
        c.state = 'waiting'
        c.root.parent = scene
        c.root.position = Vec3(self.player.px, 0, self.player.pz)
        c.root.rotation = Vec3(0, 0, 0)
        c.root.scale = 0.78 if c.kind == 'child' else 1.0
        c.marker.enabled = True
        c.ring.enabled = True
        self.carrying = None
        self.play('click')
        self.toast(f'Put down {c.name}.', COL_WARN)

    def deliver(self):
        c = self.carrying
        slot_angle = (self.rescued_count / 6) * math.tau + 0.4
        slot = Vec3(math.cos(slot_angle) * 3.1, CAMP_HEIGHT, math.sin(slot_angle) * 3.1)
        c.root.parent = scene
        c.root.position = Vec3(self.player.px, CAMP_HEIGHT, self.player.pz)
        c.root.rotation = Vec3(0, 0, 0)
        c.root.scale = 0.78 if c.kind == 'child' else 1.0
        c.root.animate_position(slot, duration=0.7, curve=curve.out_cubic)
        c.root.rotation_y = math.degrees(math.atan2(-slot.x, -slot.z))
        c.state = 'rescued'
        c.ring.enabled = False
        c.marker.enabled = False
        c.bar_holder.enabled = False
        pts = 100 + int(c.cond * 0.5)
        self.delivery_points += pts
        self.score += pts
        self.rescued_count += 1
        self.carrying = None
        self.pop_score = 1.0
        self.play('deliver')
        self.toast(f'{c.name} is safe!  +{pts} points', COL_GOOD)

    def use_medkit(self):
        """HCI/Decision making: a limited resource with several possible targets."""
        if self.medkits <= 0:
            self.toast('No medkits left!', COL_BAD)
            return
        target = None
        if self.carrying and self.carrying.cond < 90:
            target = self.carrying
        else:
            c = self.nearest_waiting(3.8)
            if c and c.cond < 90:
                target = c
        if target:
            target.cond = min(100, target.cond + 50)
            self.medkits -= 1
            self.stats['medkits_used'] += 1
            self.play('medkit')
            self.toast(f'Medkit used on {target.name}  (+50 condition)', COL_GOOD)
        elif self.health < 70:
            self.health = min(100, self.health + 40)
            self.medkits -= 1
            self.stats['medkits_used'] += 1
            self.play('medkit')
            self.toast('You treated your own injuries  (+40 health)', COL_GOOD)
        else:
            self.toast('Nobody nearby needs a medkit right now.', COL_DIM)

    def use_jacket(self):
        if self.jacket_t > 0:
            self.toast('Life jacket is already active.', COL_DIM)
        elif self.jackets <= 0:
            self.toast('No life jackets left!', COL_BAD)
        else:
            self.jackets -= 1
            self.jacket_t = 15.0
            self.stats['jackets_used'] += 1
            self.play('jacket')
            self.toast('Life jacket on - deep water is safer for 15 seconds.', COL_WARN)

    def board_boat(self):
        b, p = self.boat, self.player
        if b.aboard:
            self.leave_boat()
        elif b.fuel <= 0:
            self.toast('The boat is out of fuel.', COL_BAD)
        elif math.hypot(p.px - b.x, p.pz - b.z) > 3.4:
            self.toast('Walk closer to the rescue boat first.', COL_DIM)
        else:
            b.aboard = True
            p.set_position(b.x, b.z)
            self.play('click')
            self.toast('On the boat! Fast and safe in deep water - slow on dry roads. [B] to get out.', COL_INFO, 5)

    def leave_boat(self, out_of_fuel=False):
        b, p = self.boat, self.player
        b.aboard = False
        b.x, b.z = p.px, p.pz
        self.play('click')
        self.toast('The boat is out of fuel!' if out_of_fuel else 'You left the boat.',
                   COL_BAD if out_of_fuel else COL_DIM)

    def update_tutorial(self):
        f = self.tut_flags
        f['move'] = self.stats['distance'] >= 8
        f['sprint'] = self.sprint_time >= 1.5
        f['camera'] = self.cam_turned >= 40
        f['deliver'] = self.rescued_count >= 1
        f['jacket'] = self.stats['jackets_used'] >= 1
        f['medkit'] = self.stats['medkits_used'] >= 1
        f['deliver2'] = self.rescued_count >= 2
        while self.tut_step < len(TUT_STEPS) and f.get(TUT_STEPS[self.tut_step][1]):
            self.tut_step += 1
            self.play('pickup')
            self.toast('Well done!' if self.tut_step < len(TUT_STEPS) else 'Tutorial complete!', COL_GOOD, 2.5)

    def spawn_ripple(self, x, z, depth):
        r = self.rings[self.ring_i % len(self.rings)]
        self.ring_i += 1
        r.position = Vec3(x, depth + 0.04, z)
        r.age = 0.0

    def update_play(self, dt):
        p = self.player
        self.play_t += dt
        self.flood_t += dt * self.diff['flood']
        self.bump_cool -= dt
        self.hazard_cool -= dt
        time_left = self.game_time - self.play_t
        self.cam_turned += abs(angle_diff(self.cam_yaw, self.prev_yaw))
        self.prev_yaw = self.cam_yaw

        # ---- input -> world-space movement (camera relative)
        mx = held_keys['d'] - held_keys['a']
        mz = held_keys['w'] - held_keys['s']
        yaw = math.radians(self.cam_yaw)
        fwd = Vec2(math.sin(yaw), math.cos(yaw))
        right = Vec2(math.cos(yaw), -math.sin(yaw))
        move = fwd * mz + right * mx
        moving = move.length() > 0.01
        sprint = bool(held_keys['left shift'] or held_keys['right shift'] or held_keys['shift'])

        depth, zone = self.zone_depth(p.px, p.pz)
        jacket_on = self.jacket_t > 0
        deep = depth >= DEEP_WATER
        shallow = 0.15 < depth < DEEP_WATER
        env_mult = 1.0
        if deep:
            env_mult = 0.8 if jacket_on else 0.48
        elif shallow:
            env_mult = 0.85 if jacket_on else 0.7

        boat_on = self.boat.aboard
        if boat_on:
            env_mult = 1.45 if depth > 0.25 else 0.45
        sprinting = moving and sprint and self.stamina > 4 and not boat_on
        if sprinting:
            self.sprint_time += dt
        speed = WALK_SPEED * env_mult * (SPRINT_MULT if sprinting else 1.0) * (0.82 if self.carrying else 1.0)
        if sprinting:
            self.stamina -= (24 + (14 if deep else 0)) * dt
        else:
            self.stamina += (11 if moving else 20) * dt
        self.stamina = clamp(self.stamina, 0, 100)

        if moving:
            move = move.normalized()
            before = (p.px, p.pz)
            self.move_player(move.x * speed * dt, move.y * speed * dt, 0.95 if boat_on else PLAYER_RADIUS)
            self.stats['distance'] += math.hypot(p.px - before[0], p.pz - before[1])
            p.turn_towards(move.x, move.y, dt)
            if depth > 0.1:
                self.ring_timer -= dt
                if self.ring_timer <= 0:
                    self.spawn_ripple(p.px, p.pz, depth)
                    self.ring_timer = 0.16
        # standing on the elevated camp platform
        target_y = CAMP_HEIGHT if self.in_camp(p.px, p.pz) else 0.0
        p.root.y = lerp(p.root.y, target_y, min(1, dt * 12))
        if boat_on:
            p.sit(dt)
            if moving:
                self.stats['boat_time'] += dt
                self.boat.fuel -= dt
                if self.boat.fuel <= 0:
                    self.boat.fuel = 0
                    self.leave_boat(out_of_fuel=True)
        else:
            p.animate(dt, (speed / WALK_SPEED) if moving else 0, 1 if sprinting else 0,
                      self.carrying is not None, jacket_on)

        # ---- water effects
        if deep and not boat_on:
            self.stats['deep_time'] += dt
            if not jacket_on:
                self.hurt(7 * dt, 0.05)
                self.hazard_msg = 'DEEP WATER! Put on a life jacket [F] or turn back'
        if self.jacket_t > 0:
            self.jacket_t = max(0, self.jacket_t - dt)
            if self.jacket_t == 0:
                self.toast('Life jacket expired.', COL_DIM)

        # ---- live wires (trigger volumes)
        warn = ''
        for w in self.wires:
            d = math.hypot(p.px - w.x, p.pz - w.z)
            inside = d < w.r
            if inside:
                self.hurt(22 * self.diff['wire'] * dt, 0.3)
                warn = 'ELECTRIC SHOCK!  Get out of the red zone!'
                if not w.inside:
                    self.stats['wire_hits'] += 1
                    self.play('zap')
                    self.toast('Electric shock! Avoid fallen power lines.', COL_BAD)
            elif d < w.r + 4.5:
                warn = warn or 'DANGER: live wire ahead - go around'
            w.inside = inside
        if deep and not jacket_on and not boat_on and not warn:
            warn = 'DEEP WATER!  Press F for a life jacket or turn back'
        self.warn_text = warn
        self.warn_timer -= dt
        if warn and self.warn_timer <= 0:
            self.play('warn')
            self.warn_timer = 1.0
        # footsteps / splashes
        if moving:
            self.step_timer -= dt
            if self.step_timer <= 0:
                self.play('splash' if depth > 0.1 else 'step', 0.5)
                self.step_timer = 0.38 / max(0.5, speed / WALK_SPEED)

        # ---- crates (trigger volumes)
        for i, c in enumerate(self.crates):
            if not c.taken and math.hypot(p.px - c.x, p.pz - c.z) < 1.4:
                c.taken = True
                c.root.enabled = False
                self.mm_crates[i].enabled = False
                if c.kind == 'jacket':
                    self.jackets += 1
                    self.play('pickup')
                    self.toast('Picked up a life jacket.', COL_WARN)
                else:
                    self.medkits += 1
                    self.play('pickup')
                    self.toast('Picked up a medkit.', COL_GOOD)

        # ---- survivors
        for c in self.civilians:
            if c.state in ('waiting', 'carried'):
                cd, _ = self.zone_depth(c.root.world_x if c.state == 'carried' else c.root.x,
                                        c.root.world_z if c.state == 'carried' else c.root.z)
                mult = 1.0 if cd < 0.3 else (1.4 if cd < DEEP_WATER else 2.2)
                if c.state == 'carried':
                    mult = 0.75
                    if deep and not jacket_on and not boat_on:
                        mult += 2.5
                c.cond -= c.base_decay * self.diff['decay'] * mult * dt
                if c.cond <= 0 and c.state != 'lost':
                    c.cond = 0
                    if c.state == 'carried':
                        self.carrying = None
                        c.root.parent = scene
                        c.root.position = Vec3(p.px, 0.3, p.pz)
                    c.state = 'lost'
                    self.lost_count += 1
                    c.root.rotation = Vec3(0, c.root.rotation_y, 0)
                    c.root.rotation_x = 85
                    c.root.y = 0.25
                    c.marker.enabled = c.ring.enabled = c.bar_holder.enabled = False
                    self.shake = max(self.shake, 0.3)
                    self.play('lost')
                    self.toast(f'{c.name} could not be saved...', COL_BAD, 5)
                elif c.state == 'waiting' and c.cond < 25 and not getattr(c, 'warned', False):
                    c.warned = True
                    self.toast(f'{c.name} is in critical condition!', COL_BAD)
                if c.cond > 40:
                    c.warned = False

        # ---- delivery to the camp
        if self.carrying and self.in_camp(p.px, p.pz, -0.5):
            self.deliver()

        # ---- flood announcements (HCI: system status)
        for z in self.zones:
            if z.stage < 1 and z.depth > 0.2:
                z.stage = 1
                self.play('siren', 0.35)
                self.toast(f'Flood warning: water is rising on {z.name}!', COL_INFO)
            if z.stage < 2 and z.depth > DEEP_WATER:
                z.stage = 2
                self.toast(f'{z.name} is now DEEP - avoid it or use a life jacket.', COL_WARN)

        # ---- guided onboarding hints
        hints = [(1.5, 'Orange markers show survivors. Walk close and press E to pick one up.', COL_INFO),
                 (7.0, 'Carry them to the green Relief Camp in the middle of the city.', COL_INFO),
                 (13.0, 'Deep water hurts - press F for a life jacket. Press R for a medkit.', COL_INFO),
                 (19.0, 'C = camera, M = map, F1 = CG & HCI concept monitor.', COL_INFO)]
        if not self.tutorial and self.hint_stage < len(hints) and self.play_t > hints[self.hint_stage][0] and self.show_hints:
            self.toast(hints[self.hint_stage][1], hints[self.hint_stage][2], 5.5)
            self.hint_stage += 1

        # ---- end conditions
        done = (self.rescued_count + self.lost_count) == len(self.civilians)
        if self.tutorial:
            if self.health <= 0:
                self.health = 60.0
                self.toast('Careful! Health restored - this is only practice.', COL_WARN)
            self.update_tutorial()
        if self.health <= 0:
            self.health = 0
            self.end_game('down')
        elif done:
            if self.end_timer is None:
                self.end_timer = 1.6
        elif time_left <= 0 and not self.tutorial:
            self.end_game('timeup')
        if self.end_timer is not None:
            self.end_timer -= dt
            if self.end_timer <= 0:
                self.end_game('complete')

    # -------------------------------------------------------------- animation
    def update_environment(self, dt):
        self.clock += dt
        c = self.clock
        if self.state == 'playing' and self.auto_light and not self.tutorial:
            self.auto_light_update()
        for z in self.zones:
            z.refresh(self.flood_t, c)
        for crate in self.crates:
            if not crate.taken:
                crate.animate(c)
        for civ in self.civilians:
            civ.animate(c)
        b = self.boat
        bd, _ = self.zone_depth(b.x, b.z)
        ground = CAMP_HEIGHT if self.in_camp(b.x, b.z) else 0.0
        b.refresh(c, bd, self.player.px, self.player.pz, self.player.heading, ground)
        near = self.player.root.position
        for w in self.wires:
            w.animate(c, dt, math.hypot(near.x - w.x, near.z - w.z) < w.r + 4.5)
        # CG: rotation / scaling animation of camp props
        self.flag.rotation_y = math.sin(c * 3) * 12
        self.beacon.rotation_y += 40 * dt
        self.beacon.scale_x = self.beacon.scale_z = 0.5 + math.sin(c * 2.5) * 0.12
        self.beacon_ring.scale = 10.5 + math.sin(c * 2.0) * 0.5
        # ripples
        for r in self.rings:
            r.age += dt
            if r.age < 1.0:
                r.scale = 0.3 + r.age * 3.2
                r.color = rgb(255, 255, 255, int(150 * (1 - r.age)))
            else:
                r.color = rgb(255, 255, 255, 0)

        # CG: lighting - lightning flashes modulate the ambient and sun intensity
        self.next_strike -= dt
        if self.next_strike <= 0 and self.light_name != 'Dusk':
            self.lightning_t = 1.0
            self.pending_thunder = 0.5 + random.random()
            self.next_strike = random.uniform(9, 20)
        if self.pending_thunder is not None:
            self.pending_thunder -= dt
            if self.pending_thunder <= 0:
                self.play('thunder', 0.8)
                self.pending_thunder = None
        flash = 0.0
        if self.lightning_t > 0:
            self.lightning_t -= dt * 1.7
            t = self.lightning_t
            flash = max(0.0, math.sin(t * 22)) * clamp(t * 1.6, 0, 1)
        a = self.base_ambient
        s = self.base_sun
        self.ambient.color = rgb(min(255, a[0] + 150 * flash), min(255, a[1] + 150 * flash), min(255, a[2] + 160 * flash))
        self.sun.color = rgb(min(255, s[0] + 70 * flash), min(255, s[1] + 70 * flash), min(255, s[2] + 80 * flash))
        self.flashq.color = rgb(220, 230, 255, int(95 * flash))

        # emissive street lamps (flicker during lightning / at night)
        lvl = self.lamp_level
        for i, (bulb, halo) in enumerate(self.lamps):
            flick = 1.0 if random.random() > 0.004 else 0.2
            v = lvl * flick
            bulb.color = rgb(int(255 * (0.35 + 0.65 * v)), int(235 * (0.35 + 0.65 * v)), int(170 * (0.4 + 0.5 * v)))
            halo.color = rgb(255, 225, 150, int(70 * v))
            halo.scale = 1.4 + 1.8 * v

        # rain around the camera
        cam = camera.world_position
        for d in self.drops:
            d.off.y -= 30 * dt
            d.off.x -= 3 * dt
            if d.off.y < -2:
                d.off = Vec3(random.uniform(-16, 16), random.uniform(10, 16), random.uniform(-16, 16))
            d.position = cam + d.off
        self.dmg.color = rgb(255, 0, 0, int(80 * self.flash))
        self.flash = max(0.0, self.flash - dt * 1.4)

    # ----------------------------------------------------------------- camera
    def update_camera(self, dt):
        p = self.player
        if self.state in ('menu', 'howto'):
            ang = self.clock * 0.12
            eye = Vec3(math.sin(ang) * 62, 30, math.cos(ang) * 62)
            self.aim_camera(eye, Vec3(0, 3, 0))
            return
        if self.state == 'results':
            ang = self.clock * 0.15
            eye = Vec3(math.sin(ang) * 17, 9, math.cos(ang) * 17)
            self.aim_camera(eye, Vec3(0, 1.5, 0))
            return
        if self.state == 'paused':
            return

        # CG: camera control - orbit (RMB drag / arrows), zoom (wheel), smooth follow
        if held_keys['right mouse']:
            self.cam_yaw += mouse.velocity[0] * 140
            self.cam_pitch -= mouse.velocity[1] * 90
        self.cam_yaw += (held_keys['right arrow'] - held_keys['left arrow']) * 90 * dt
        lo, hi = (-60, 60) if self.cam_mode == 2 else (8, 82)
        self.cam_pitch = clamp(self.cam_pitch, lo, hi)
        k = 1 - math.exp(-10 * dt)
        self.cam_dist = lerp(self.cam_dist, self.cam_dist_target, k)

        yaw, pit = math.radians(self.cam_yaw), math.radians(self.cam_pitch)
        direction = Vec3(math.sin(yaw) * math.cos(pit), -math.sin(pit), math.cos(yaw) * math.cos(pit))
        base = Vec3(p.root.x, p.root.y, p.root.z)
        if self.cam_mode == 2:
            eye = base + Vec3(0, 1.75, 0) + Vec3(math.sin(yaw), 0, math.cos(yaw)) * 0.25
            aim = eye + direction * 10
            p.body.enabled = False
        else:
            p.body.enabled = True
            target = base + Vec3(0, 1.5, 0)
            eye = target - direction * self.cam_dist
            eye.y = max(eye.y, 0.8)
            eye = self.camera_collision(target, eye)
            aim = target
        if self.shake > 0:
            eye += Vec3(random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)) * self.shake * 0.35
            self.shake = max(0, self.shake - dt * 1.2)
        if self.cam_mode != 2:
            self.cam_eye = lerp(self.cam_eye, eye, 1 - math.exp(-14 * dt))
            self.cam_aim = lerp(self.cam_aim, aim, 1 - math.exp(-16 * dt))
        else:
            self.cam_eye, self.cam_aim = eye, aim
        self.aim_camera(self.cam_eye, self.cam_aim)

    def aim_camera(self, eye, aim):
        """CG: camera transform - position + yaw/pitch computed from the look direction (never rolls)."""
        d = aim - eye
        horiz = math.hypot(d.x, d.z)
        camera.position = eye
        camera.rotation = Vec3(-math.degrees(math.atan2(d.y, horiz)), math.degrees(math.atan2(d.x, d.z)), 0)

    def camera_collision(self, target, eye):
        """CG: camera collision - march from the player towards the camera and stop before a wall."""
        offset = eye - target
        length = offset.length()
        if length < 0.5:
            return eye
        n = offset / length
        for i in range(1, 17):
            t = length * i / 16
            pt = target + n * t
            for rect, h in self.cam_blockers:
                if pt.y < h and rect[0] - 0.35 < pt.x < rect[1] + 0.35 and rect[2] - 0.35 < pt.z < rect[3] + 0.35:
                    return target + n * max(1.6, t - 0.8)
        return eye

    # -------------------------------------------------------------------- HUD
    def update_hud(self, dt):
        if self.state not in ('playing', 'paused'):
            return
        left = max(0, self.game_time - self.play_t)
        if self.tutorial:
            set_text(self.t_time, 'PRACTICE')
            self.t_time.color = COL_INFO
        else:
            set_text(self.t_time, f'{int(left // 60):02d}:{int(left % 60):02d}')
            self.t_time.color = COL_BAD if left < 30 and int(self.clock * 3) % 2 == 0 else (COL_WARN if left < 60 else COL_TEXT)
        set_text(self.t_score, f'Score {self.score}')
        pop = getattr(self, 'pop_score', 0)
        self.t_score.scale = 1.3 + pop * 0.6
        self.pop_score = max(0, pop - dt * 2.5)
        set_text(self.t_resc, f'Rescued {self.rescued_count}/{len(self.civilians)}   Lost {self.lost_count}')

        hp = self.health / 100
        self.bar_health.set(hp, COL_GOOD if hp > 0.5 else (COL_WARN if hp > 0.25 else COL_BAD))
        self.bar_stam.set(self.stamina / 100, COL_INFO if self.stamina > 20 else COL_WARN)
        if self.carrying:
            self.bar_carry.set(self.carrying.cond / 100, self.carrying.cond_color())
            set_text(self.t_carry_name, self.carrying.name)
        else:
            self.bar_carry.set(0)
            set_text(self.t_carry_name, '-')
        set_text(self.t_items, f'LIFE JACKET x{self.jackets} [F]     MEDKIT x{self.medkits} [R]')
        set_text(self.t_jacket, f'Life jacket: {self.jacket_t:0.0f}s' if self.jacket_t > 0 else '')
        bt = self.boat
        set_text(self.t_boat, (f'BOAT fuel {bt.fuel:0.0f}s' + ('  (aboard)' if bt.aboard else '')) if (bt.aboard or bt.fuel < BOAT_FUEL) else 'BOAT [B] near the south-west')
        self.t_boat.color = COL_BAD if bt.fuel <= 0 else COL_INFO
        self.tut_panel.enabled = self.tutorial
        if self.tutorial:
            if self.tut_step < len(TUT_STEPS):
                set_text(self.t_tut_head, f'TUTORIAL  -  step {self.tut_step + 1} of {len(TUT_STEPS)}')
                set_text(self.t_tut_body, TUT_STEPS[self.tut_step][0])
            else:
                set_text(self.t_tut_head, 'TUTORIAL  -  complete!')
                set_text(self.t_tut_body, 'Great job. Finish delivering the survivors.')

        # objective + flood gauge
        remaining = len(self.civilians) - self.rescued_count - self.lost_count
        if self.carrying:
            obj = f'Deliver {self.carrying.name} to the Relief Camp'
        else:
            obj = f'Find survivors: {remaining} still waiting'
        if self.tutorial:
            obj = 'Practice mission - no time limit, no flood'
        set_text(self.t_obj, obj)
        prog = sum(z.depth for z in self.zones) / sum(z.max_depth for z in self.zones)
        lvl = 1 + int(prog * 3.2)
        self.bar_flood.set(prog, COL_INFO if prog < 0.35 else (COL_WARN if prog < 0.65 else COL_BAD))
        set_text(self.t_flood_lbl, f'FLOOD LEVEL {min(lvl, 4)}/4')

        # compass: nearest target
        p = self.player
        target, tname = None, ''
        if self.carrying:
            target, tname = Vec3(0, 0, 0), 'Relief Camp'
        else:
            best = 1e9
            for c in self.civilians:
                if c.state == 'waiting':
                    d = distance_xz(p.root.position, c.root.position)
                    if d < best:
                        best, target, tname = d, c.root.position, c.name.split(' (')[0]
        if target is not None:
            dx, dz = target.x - p.px, target.z - p.pz
            bearing = math.degrees(math.atan2(dx, dz)) - self.cam_yaw
            self.needle.rotation_z = bearing * ARROW_SIGN
            set_text(self.t_target, tname)
            set_text(self.t_target_d, f'{math.hypot(dx, dz):0.0f} m')
        else:
            set_text(self.t_target, 'No target')
            set_text(self.t_target_d, '')
        set_text(self.t_cam, f'Camera: {CAMERA_MODES[self.cam_mode][0]} [C]')

        # context prompt
        prompt = ''
        if self.carrying:
            prompt = '[E] Put down'
            if self.in_camp(p.px, p.pz, 2):
                prompt = 'Enter the camp area to deliver'
        else:
            c = self.nearest_waiting(2.6)
            if c:
                prompt = f'[E] Pick up {c.name}'
        if bt.aboard:
            prompt = (prompt + '      ' if prompt else '') + '[B] Get out of the boat'
            depth_here, _ = self.zone_depth(p.px, p.pz)
            if depth_here < 0.25:
                prompt += '   (boat is slow on dry road)'
        elif bt.fuel > 0 and math.hypot(p.px - bt.x, p.pz - bt.z) < 3.4:
            prompt = (prompt + '      ' if prompt else '') + f'[B] Board rescue boat (fuel {bt.fuel:0.0f}s)'
        set_text(self.t_prompt, prompt)
        warn = getattr(self, 'warn_text', '')
        set_text(self.t_warn, warn)
        self.t_warn.color = COL_BAD if int(self.clock * 4) % 2 == 0 else COL_WARN

        # toasts
        for i, tt in enumerate(self.toast_texts):
            if i < len(self.toasts):
                t = self.toasts[i]
                t['life'] -= dt if self.state == 'playing' else 0
                set_text(tt, t['msg'])
                col = t['col']
                tt.color = color.rgba(col.r, col.g, col.b, clamp(t['life'] / 0.8, 0, 1))
            else:
                set_text(tt, '')
        self.toasts = [t for t in self.toasts if t['life'] > 0]

        # mini-map
        s = self.mm_scale
        for q, z in zip(self.mm_zones, self.zones):
            q.color = rgb(60, 140, 255, int(190 * clamp(z.depth / z.max_depth, 0, 1)))
        for q, c in zip(self.mm_civs, self.civilians):
            if c.state == 'waiting':
                q.enabled = True
                q.color = c.cond_color()
                q.x, q.y = c.root.x * s, c.root.z * s
            elif c.state == 'lost':
                q.enabled = True
                q.color = rgb(90, 90, 90)
                q.x, q.y = c.root.x * s, c.root.z * s
            else:
                q.enabled = False
        for q in self.mm_civs[len(self.civilians):]:
            q.enabled = False
        self.mm_boat.x, self.mm_boat.y = bt.x * s, bt.z * s
        self.mm_boat.color = rgb(60, 220, 255) if bt.fuel > 0 else rgb(110, 110, 120)
        self.mm_player.x, self.mm_player.y = p.px * s, p.pz * s
        self.mm_player.rotation_z = p.heading * ARROW_SIGN

        # concept monitor (F1)
        if self.show_concepts:
            self.fps = lerp(self.fps, 1 / max(dt, 1e-4), 0.05)
            depth, zone = self.zone_depth(p.px, p.pz)
            lines = [
                'CG / HCI CONCEPT MONITOR   [F1 to close]', '',
                '[3D TRANSFORMATIONS]',
                f'  Translation  pos = ({p.px:5.1f}, {p.root.y:3.1f}, {p.pz:5.1f})',
                f'  Rotation     heading = {p.heading % 360:5.1f} deg  (legs/arms swing)',
                f'  Scaling      water depth scale_y = {depth:4.2f},  pulsing markers',
                '[CAMERA]',
                f'  Mode {CAMERA_MODES[self.cam_mode][0]}  yaw {self.cam_yaw % 360:5.1f}  pitch {self.cam_pitch:4.1f}',
                f'  Distance {self.cam_dist:4.1f}  FOV {camera.fov:.0f}  shake {self.shake:.2f}',
                '[LIGHTING]',
                f'  Preset {self.light_name}  ambient + directional ({"shadows on" if SHADOWS else "shadows off"})',
                f'  Lightning intensity {max(0, self.lightning_t):.2f}',
                '[COLLISION]',
                f'  AABB tests so far {self.collision_tests}   bumps {self.stats["bumps"]}',
                f'  Water zone: {zone.name if zone else "none"}',
                '[ANIMATION]',
                f'  Walk phase {p.phase % 6.28:4.2f}   waving survivors, rain, sparks, ripples',
                '[HCI]',
                f'  Feedback: toasts, shake, flash, warnings | FPS {self.fps:4.0f}',
            ]
            set_text(self.t_concepts, '\n'.join(lines))

    # ------------------------------------------------------------ main loops
    def update(self):
        dt = min(time.dt, 0.05)
        if self.state in ('menu', 'howto', 'playing', 'paused', 'results'):
            if self.state != 'paused':
                self.update_environment(dt)
            if self.state == 'playing':
                self.warn_text = ''
                self.update_play(dt)
            self.update_camera(dt)
            self.update_hud(dt)

    def input(self, key):
        if key == 'f11':
            window.fullscreen = not window.fullscreen
        if key == 'f12':
            try:
                base.screenshot(namePrefix='rescueverse', defaultFilename=True)
                self.toast('Screenshot saved.', COL_DIM)
            except Exception:
                pass
        if self.state in ('menu',) and key == 'enter':
            self.start_game()
        elif self.state == 'results' and key == 'enter':
            self.start_game()
        elif self.state == 'howto' and key in ('escape', 'backspace'):
            self.go_menu()
        elif self.state == 'paused' and key in ('escape', 'p'):
            self.resume_game()
        elif self.state == 'playing':
            if key in ('escape', 'p'):
                self.state = 'paused'
                self.hud.enabled = False
                self.pause.enabled = True
            elif key == 'e':
                if self.carrying:
                    if not self.in_camp(self.player.px, self.player.pz):
                        self.put_down()
                else:
                    c = self.nearest_waiting(2.6)
                    if c:
                        self.pick_up(c)
                    else:
                        self.toast('Nobody close enough - get nearer to a survivor.', COL_DIM)
            elif key == 'r':
                self.use_medkit()
            elif key == 'f':
                self.use_jacket()
            elif key == 'b':
                self.board_boat()
            elif key == 't':
                self.auto_light = not self.auto_light
                self.toast('Auto day-night ON' if self.auto_light else 'Auto day-night OFF', COL_DIM, 2)
            elif key == 'u':
                self.toggle_music()
            elif key == 'c':
                self.tut_flags['cammode'] = True
                self.set_cam_mode(self.cam_mode + 1)
                self.toast(f'Camera: {CAMERA_MODES[self.cam_mode][0]}', COL_DIM, 2)
            elif key == 'm':
                self.map_big = not self.map_big
                self.mm.animate_scale(2.1 if self.map_big else 1.0, duration=0.25, curve=curve.out_cubic)
                self.mm.animate_position(Vec3(0.0, 0.0, 0.1) if self.map_big else Vec3(0.655, -0.255, 0.1),
                                         duration=0.25, curve=curve.out_cubic)
            elif key == 'l':
                nxt = LIGHT_ORDER[(LIGHT_ORDER.index(self.light_name) + 1) % len(LIGHT_ORDER)]
                self.auto_light = False
                self.apply_light(nxt)
                self.toast(f'Lighting: {nxt}  (auto day-night off, T to resume)', COL_DIM, 3)
            elif key == 'f1':
                self.show_concepts = not self.show_concepts
                self.concepts.enabled = self.show_concepts
            elif key == 'n':
                self.toggle_mute()
            elif key == 'h':
                self.show_hints = not self.show_hints
                self.t_hint.enabled = self.show_hints
            elif key == 'v':
                self.cam_yaw = self.player.heading
            elif key == 'scroll up' and self.cam_mode != 2:
                self.cam_dist_target = clamp(self.cam_dist_target - 1.2, 4, 40)
            elif key == 'scroll down' and self.cam_mode != 2:
                self.cam_dist_target = clamp(self.cam_dist_target + 1.2, 4, 40)


def create():
    app = Ursina(title='RESCUEVERSE - 3D Flood Rescue', borderless=False)
    game = RescueVerse()
    return app, game


if __name__ == '__main__':
    app, game = create()
    app.run()
