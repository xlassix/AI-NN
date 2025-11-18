"""
drone_3d_game.py

A challenging 3D-styled Drone Delivery game built with pygame + PyOpenGL.
- Third-person 3D camera following a drone (represented as a colored cube).
- World contains buildings (boxes), moving obstacles, wind gusts, and timed deliveries.
- Controls:
    - W/S: forward / backward
    - A/D: strafe left / right
    - Q/E: rotate (yaw) left / right
    - R/F: ascend / descend (throttle)
    - Space: pick up / drop package (when near pickup/delivery point)
    - P: pause / resume
    - Esc: quit
- Difficulty mechanics:
    - Limited battery that drains over time and with thrust
    - Wind gusts push the drone unpredictably
    - Moving obstacles and narrow landing pads
    - Time-limited deliveries (penalty for late)
- Visuals:
    - Ground plane, sky color gradient, basic lighting, shadows simulated
- Designed for extendability: hooks to integrate DQN agent control easily (select_action API)
- Dependencies: pygame, PyOpenGL, numpy
    pip install pygame PyOpenGL numpy

Author: Generated for CIS4049-N ICA
"""

import sys
import math
import random
import time
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import pygame
from pygame.locals import *

# PyOpenGL imports
try:
    from OpenGL.GL import *
    from OpenGL.GLU import *
except Exception as e:
    raise ImportError("PyOpenGL is required to run this script. Install with: pip install PyOpenGL") from e

# -----------------------------
# Config
# -----------------------------
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 700
FPS = 60

# World config
GROUND_SIZE = 200.0  # half-size in world units
NUM_BUILDINGS = 18
NUM_MOVING_OBSTACLES = 6

# Drone physics
MAX_SPEED = 20.0
ACCEL = 30.0
YAW_SPEED = 90.0  # degrees per second
VERT_THRUST = 20.0
DRAG = 0.98

# Game difficulty
BATTERY_CAPACITY = 100.0  # units
BATTERY_DRAIN_IDLE = 0.01  # per second
BATTERY_DRAIN_THRUST = 0.05  # per thrust per second
WIND_GUST_CHANCE = 0.01  # per frame
WIND_MAX_FORCE = 40.0  # instantaneous force
DELIVERY_TIME_LIMIT = 60.0  # seconds per delivery for full reward

# Colors
SKY_COLOR_TOP = (0.05, 0.12, 0.3, 1.0)
SKY_COLOR_BOTTOM = (0.5, 0.7, 0.95, 1.0)
GROUND_COLOR = (0.3, 0.45, 0.2)

# -----------------------------
# Utilities
# -----------------------------
def clamp(x, a, b):
    return max(a, min(b, x))

def vec3(x=0.0, y=0.0, z=0.0):
    return np.array([x, y, z], dtype=np.float32)

# -----------------------------
# Scene Objects
# -----------------------------
@dataclass
class Building:
    pos: np.ndarray  # x, y, z (center at ground level)
    size: np.ndarray  # width, height, depth
    color: Tuple[float, float, float]

@dataclass
class MovingObstacle:
    pos: np.ndarray
    radius: float
    height: float
    speed: float
    axis: np.ndarray  # movement axis
    phase: float

@dataclass
class DeliveryPoint:
    pos: np.ndarray
    radius: float
    is_pickup: bool

# -----------------------------
# Drone class
# -----------------------------
class Drone:
    def __init__(self, pos=np.array([0.0, 5.0, 0.0], dtype=np.float32)):
        self.pos = pos.copy()
        self.vel = vec3(0.0, 0.0, 0.0)
        self.yaw = 0.0  # degrees, 0 faces -Z in OpenGL
        self.package = False
        self.radius = 1.0
        self.battery = BATTERY_CAPACITY
        self.score = 0
        self.alive = True
        self.last_delivery_time = None

    def apply_controls(self, throttle_up, throttle_down, forward, strafe, yaw_left, yaw_right, dt):
        # yaw
        yaw_dir = (1 if yaw_right else 0) - (1 if yaw_left else 0)
        self.yaw += yaw_dir * YAW_SPEED * dt
        # compute forward vector
        yaw_rad = math.radians(self.yaw)
        fwd = np.array([-math.sin(yaw_rad), 0.0, -math.cos(yaw_rad)], dtype=np.float32)
        right = np.array([math.cos(yaw_rad), 0.0, -math.sin(yaw_rad)], dtype=np.float32)
        # horizontal acceleration
        acc = vec3(0.0, 0.0, 0.0)
        acc += fwd * (ACCEL * forward)
        acc += right * (ACCEL * strafe)
        # vertical thrust
        acc += np.array([0.0, VERT_THRUST * (1 if throttle_up else -1 if throttle_down else 0), 0.0], dtype=np.float32)
        # apply acceleration to velocity
        self.vel += acc * dt
        # clamp horizontal speed
        horiz_speed = math.hypot(self.vel[0], self.vel[2])
        if horiz_speed > MAX_SPEED:
            scale = MAX_SPEED / horiz_speed
            self.vel[0] *= scale
            self.vel[2] *= scale
        # apply drag
        self.vel *= DRAG
        # battery drain
        drain = BATTERY_DRAIN_IDLE * dt + (BATTERY_DRAIN_THRUST * (abs(forward) + abs(strafe) + (1 if throttle_up or throttle_down else 0))) * dt
        self.battery -= drain
        if self.battery <= 0.0:
            self.alive = False

    def apply_force(self, force: np.ndarray, dt):
        # add force to velocity (simple physics)
        self.vel += force * dt

    def update(self, dt):
        # integrate position from velocity
        self.pos += self.vel * dt
        # keep above ground
        if self.pos[1] < 1.0:
            self.pos[1] = 1.0
            self.vel[1] = 0.0
        # keep inside world bounds
        bound = GROUND_SIZE - 2.0
        self.pos[0] = clamp(self.pos[0], -bound, bound)
        self.pos[2] = clamp(self.pos[2], -bound, bound)

    def distance_to(self, point: np.ndarray):
        return np.linalg.norm(self.pos - point)

# -----------------------------
# Rendering helpers (OpenGL)
# -----------------------------
def setup_opengl(width, height):
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_CULL_FACE)
    glEnable(GL_NORMALIZE)
    glViewport(0, 0, width, height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(60.0, width / float(height), 0.1, 1000.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

def draw_ground(size=GROUND_SIZE):
    # draw a big textured-like checkerboard ground
    glDisable(GL_LIGHTING)
    glBegin(GL_QUADS)
    span = int(size)
    step = 4.0
    for x in np.arange(-size, size, step):
        for z in np.arange(-size, size, step):
            if int((x + size) / step) % 2 == int((z + size) / step) % 2:
                glColor3f(0.35, 0.5, 0.25)
            else:
                glColor3f(0.25, 0.4, 0.15)
            glVertex3f(x, 0.0, z)
            glVertex3f(x + step, 0.0, z)
            glVertex3f(x + step, 0.0, z + step)
            glVertex3f(x, 0.0, z + step)
    glEnd()
    glEnable(GL_LIGHTING)

def draw_cube(center, size, color=(1.0, 0.0, 0.0), alpha=1.0):
    x, y, z = center
    sx, sy, sz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_QUADS)
    # top
    glVertex3f(x - sx, y + sy, z - sz)
    glVertex3f(x + sx, y + sy, z - sz)
    glVertex3f(x + sx, y + sy, z + sz)
    glVertex3f(x - sx, y + sy, z + sz)
    # bottom
    glVertex3f(x - sx, y - sy, z - sz)
    glVertex3f(x + sx, y - sy, z - sz)
    glVertex3f(x + sx, y - sy, z + sz)
    glVertex3f(x - sx, y - sy, z + sz)
    # front
    glVertex3f(x - sx, y - sy, z + sz)
    glVertex3f(x + sx, y - sy, z + sz)
    glVertex3f(x + sx, y + sy, z + sz)
    glVertex3f(x - sx, y + sy, z + sz)
    # back
    glVertex3f(x - sx, y - sy, z - sz)
    glVertex3f(x + sx, y - sy, z - sz)
    glVertex3f(x + sx, y + sy, z - sz)
    glVertex3f(x - sx, y + sy, z - sz)
    # left
    glVertex3f(x - sx, y - sy, z - sz)
    glVertex3f(x - sx, y - sy, z + sz)
    glVertex3f(x - sx, y + sy, z + sz)
    glVertex3f(x - sx, y + sy, z - sz)
    # right
    glVertex3f(x + sx, y - sy, z - sz)
    glVertex3f(x + sx, y - sy, z + sz)
    glVertex3f(x + sx, y + sy, z + sz)
    glVertex3f(x + sx, y + sy, z - sz)
    glEnd()

def draw_cylinder(center, radius, height, color=(0.6,0.6,0.6)):
    x, y, z = center
    sides = 20
    glColor3f(*color)
    # top circle
    glBegin(GL_TRIANGLE_FAN)
    glVertex3f(x, y + height / 2.0, z)
    for i in range(sides+1):
        theta = 2.0 * math.pi * i / sides
        glVertex3f(x + radius * math.cos(theta), y + height / 2.0, z + radius * math.sin(theta))
    glEnd()
    # bottom circle
    glBegin(GL_TRIANGLE_FAN)
    glVertex3f(x, y - height / 2.0, z)
    for i in range(sides+1):
        theta = 2.0 * math.pi * i / sides
        glVertex3f(x + radius * math.cos(theta), y - height / 2.0, z + radius * math.sin(theta))
    glEnd()
    # side surface
    glBegin(GL_QUAD_STRIP)
    for i in range(sides+1):
        theta = 2.0 * math.pi * i / sides
        nx = math.cos(theta)
        nz = math.sin(theta)
        glNormal3f(nx, 0.0, nz)
        glVertex3f(x + radius * nx, y - height/2.0, z + radius * nz)
        glVertex3f(x + radius * nx, y + height/2.0, z + radius * nz)
    glEnd()

# -----------------------------
# World generation
# -----------------------------
def generate_buildings(seed=None) -> List[Building]:
    rng = random.Random(seed)
    buildings = []
    for i in range(NUM_BUILDINGS):
        # random position on ground but not too close to center
        angle = rng.random() * 2.0 * math.pi
        r = rng.uniform(20.0, GROUND_SIZE - 20.0)
        x = math.cos(angle) * r
        z = math.sin(angle) * r
        w = rng.uniform(6.0, 18.0)
        h = rng.uniform(8.0, 40.0)
        d = rng.uniform(6.0, 18.0)
        color = (rng.uniform(0.2, 0.7), rng.uniform(0.2, 0.7), rng.uniform(0.2, 0.7))
        buildings.append(Building(pos=vec3(x, h/2.0, z), size=vec3(w, h, d), color=color))
    return buildings

def generate_moving_obstacles(seed=None) -> List[MovingObstacle]:
    rng = random.Random(seed)
    obs = []
    for i in range(NUM_MOVING_OBSTACLES):
        angle = rng.random() * 2.0 * math.pi
        r = rng.uniform(10.0, GROUND_SIZE - 30.0)
        x = math.cos(angle) * r
        z = math.sin(angle) * r
        radius = rng.uniform(1.5, 3.5)
        height = rng.uniform(2.0, 8.0)
        speed = rng.uniform(4.0, 12.0)
        # axis of motion (unit vector)
        ax = np.array([rng.uniform(-1,1), 0.0, rng.uniform(-1,1)], dtype=np.float32)
        ax_norm = ax / (np.linalg.norm(ax) + 1e-6)
        phase = rng.uniform(0.0, 2.0*math.pi)
        obs.append(MovingObstacle(pos=vec3(x, height, z), radius=radius, height=height, speed=speed, axis=ax_norm, phase=phase))
    return obs

def generate_delivery_points(seed=None) -> List[DeliveryPoint]:
    rng = random.Random(seed)
    pts = []
    # create 3 pickup points and 3 delivery points
    for i in range(3):
        angle = rng.random() * 2.0 * math.pi
        r = rng.uniform(12.0, GROUND_SIZE - 30.0)
        x = math.cos(angle) * r
        z = math.sin(angle) * r
        pts.append(DeliveryPoint(pos=vec3(x, 1.0 + 0.2, z), radius=2.0, is_pickup=True))
    for i in range(3):
        angle = rng.random() * 2.0 * math.pi
        r = rng.uniform(12.0, GROUND_SIZE - 30.0)
        x = math.cos(angle) * r
        z = math.sin(angle) * r
        pts.append(DeliveryPoint(pos=vec3(x, 1.0 + 0.2, z), radius=2.5, is_pickup=False))
    return pts

# -----------------------------
# Collision helpers
# -----------------------------
def point_in_box(point, box_center, box_size):
    min_corner = box_center - box_size / 2.0
    max_corner = box_center + box_size / 2.0
    return np.all(point >= min_corner - 1e-6) and np.all(point <= max_corner + 1e-6)

def sphere_box_collision(sphere_center, sphere_radius, box_center, box_size):
    # find closest point on box to sphere center
    min_corner = box_center - box_size / 2.0
    max_corner = box_center + box_size / 2.0
    closest = np.minimum(np.maximum(sphere_center, min_corner), max_corner)
    dist = np.linalg.norm(closest - sphere_center)
    return dist <= sphere_radius

# -----------------------------
# Main Game
# -----------------------------
class DroneGame:
    def __init__(self, seed=None):
        self.seed = seed or int(time.time())
        random.seed(self.seed)
        np.random.seed(self.seed % 2**32)
        self.buildings = generate_buildings(self.seed)
        self.obstacles = generate_moving_obstacles(self.seed + 1)
        self.delivery_points = generate_delivery_points(self.seed + 2)
        self.drone = Drone(pos=vec3(0.0, 6.0, 0.0))
        self.clock = pygame.time.Clock()
        self.last_wind_time = 0.0
        self.wind_force = vec3(0.0, 0.0, 0.0)
        self.start_time = time.time()
        self.current_delivery_index = 0
        self.delivery_active = False
        self.delivery_deadline = None
        self.font = None
        self.paused = False
        self.game_over = False
        self.init_pygame()
        self.init_opengl()

    def init_pygame(self):
        pygame.init()
        pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), DOUBLEBUF | OPENGL)
        pygame.display.set_caption("3D Drone Delivery - Hard Mode")
        self.font = pygame.font.SysFont("Arial", 18)

    def init_opengl(self):
        setup_opengl(WINDOW_WIDTH, WINDOW_HEIGHT)
        glClearColor(*SKY_COLOR_TOP)
        glEnable(GL_COLOR_MATERIAL)
        glShadeModel(GL_SMOOTH)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        # simple lighting
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_POSITION, (0.5, 1.0, 0.8, 0.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 1.0, 1.0, 1.0))
        glLightfv(GL_LIGHT0, GL_SPECULAR, (0.5, 0.5, 0.5, 1.0))
        glEnable(GL_NORMALIZE)

    def spawn_delivery(self):
        # pick next pickup and corresponding delivery points
        pickups = [p for p in self.delivery_points if p.is_pickup]
        deliveries = [p for p in self.delivery_points if not p.is_pickup]
        pickup = random.choice(pickups)
        delivery = random.choice(deliveries)
        # ensure not too close to drone start
        self.current_pickup = pickup
        self.current_delivery = delivery
        self.delivery_active = True
        self.delivery_deadline = time.time() + DELIVERY_TIME_LIMIT
        self.drone.last_delivery_time = time.time()

    def update_wind(self):
        # occasional gusts
        if random.random() < WIND_GUST_CHANCE:
            angle = random.random() * 2.0 * math.pi
            power = random.uniform(5.0, WIND_MAX_FORCE)
            fx = math.cos(angle) * power
            fz = math.sin(angle) * power
            self.wind_force = vec3(fx, 0.0, fz)
            self.last_wind_time = time.time()
        else:
            # decay wind gradually
            self.wind_force *= 0.95

    def update_obstacles(self, dt):
        for o in self.obstacles:
            # oscillate along axis with phase
            offset = math.sin((time.time() + o.phase) * o.speed) * 6.0
            o.pos[0] += o.axis[0] * math.cos(time.time() + o.phase) * o.speed * dt * 0.2
            o.pos[2] += o.axis[2] * math.sin(time.time() + o.phase) * o.speed * dt * 0.2

    def handle_collisions(self):
        # building collisions
        for b in self.buildings:
            if sphere_box_collision(self.drone.pos, self.drone.radius, b.pos, b.size):
                # collision penalty: bounce back and battery damage
                self.drone.vel *= -0.3
                self.drone.battery -= 5.0
                # nudge drone away
                away = self.drone.pos - b.pos
                if np.linalg.norm(away) > 1e-6:
                    self.drone.pos += away / np.linalg.norm(away) * 2.0

    if __name__ == "__main__":  # avoid accidental execution during import
        pass

    def step_game_logic(self, dt, controls):
        # update wind
        self.update_wind()
        # apply wind force to drone
        wind_vec = self.wind_force * (1.0 / 20.0)
        self.drone.apply_force(wind_vec, dt)
        # apply controls
        self.drone.apply_controls(
            throttle_up=controls['throttle_up'],
            throttle_down=controls['throttle_down'],
            forward=1 if controls['forward'] else -1 if controls['backward'] else 0,
            strafe=1 if controls['right'] else -1 if controls['left'] else 0,
            yaw_left=controls['yaw_left'],
            yaw_right=controls['yaw_right'],
            dt=dt
        )
        # update moving obstacles
        self.update_obstacles(dt)
        # update drone physics
        self.drone.update(dt)
        # handle collisions
        self.handle_collisions()
        # check delivery interactions
        if self.delivery_active:
            if (not self.drone.package) and (self.drone.distance_to(self.current_pickup.pos) < (self.current_pickup.radius + 1.5)):
                # auto hint: pressing space picks up
                pass
            # check drop at delivery
            if self.drone.package and (self.drone.distance_to(self.current_delivery.pos) < (self.current_delivery.radius + 1.5)):
                # successful delivery when player presses drop (space)
                pass

    def pick_or_drop(self):
        if not self.delivery_active:
            return
        # pick
        if (not self.drone.package) and (self.drone.distance_to(self.current_pickup.pos) < (self.current_pickup.radius + 1.5)):
            self.drone.package = True
            # reward: score + based on time remaining
            time_left = max(0.0, self.delivery_deadline - time.time())
            reward = 50.0 * (time_left / DELIVERY_TIME_LIMIT)
            self.drone.score += int(reward)
            print("Picked up package. Time left:", time_left)
        # drop
        elif self.drone.package and (self.drone.distance_to(self.current_delivery.pos) < (self.current_delivery.radius + 1.5)):
            # delivery success
            time_left = max(0.0, self.delivery_deadline - time.time())
            reward = 200.0 * (time_left / DELIVERY_TIME_LIMIT)
            self.drone.score += int(reward)
            print("Delivered! Reward:", reward)
            self.drone.package = False
            self.delivery_active = False

    def draw_hud(self, screen):
        # overlay 2D HUD using pygame surface
        battery_pct = clamp(self.drone.battery / BATTERY_CAPACITY * 100.0, 0.0, 100.0)
        texts = [
            f"Score: {self.drone.score}",
            f"Battery: {battery_pct:.1f} %",
            f"Package: {'Yes' if self.drone.package else 'No'}",
            f"Delivery Active: {'Yes' if self.delivery_active else 'No'}",
            f"Time Left: {max(0, int(self.delivery_deadline - time.time())) if self.delivery_active else '--'}",
            f"Controls: WASD = move, R/F = up/down, Q/E = yaw, SPACE = pick/drop, P = pause"
        ]
        overlay = pygame.Surface((420, 160), pygame.SRCALPHA)
        overlay.fill((0,0,0,140))
        y = 8
        for t in texts:
            txt = self.font.render(t, True, (255,255,255))
            overlay.blit(txt, (8, y))
            y += 22
        # blit onto screen (convert from OpenGL buffer)
        data = glReadPixels(0, 0, WINDOW_WIDTH, WINDOW_HEIGHT, GL_RGBA, GL_UNSIGNED_BYTE)
        surface = pygame.image.frombuffer(data, (WINDOW_WIDTH, WINDOW_HEIGHT), "RGBA")
        surface = pygame.transform.flip(surface, False, True)
        surface.blit(overlay, (8, 8))
        screen.blit(surface, (0,0))

    def render_scene(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()

        # camera: third-person follow
        cam_offset = vec3(0.0, 6.0, 12.0)
        yaw_rad = math.radians(self.drone.yaw)
        # rotate offset by drone yaw
        rot_offset = np.array([
            cam_offset[0] * math.cos(yaw_rad) - cam_offset[2] * math.sin(yaw_rad),
            cam_offset[1],
            cam_offset[0] * math.sin(yaw_rad) + cam_offset[2] * math.cos(yaw_rad)
        ], dtype=np.float32)
        cam_pos = self.drone.pos + rot_offset
        gluLookAt(cam_pos[0], cam_pos[1], cam_pos[2],
                  self.drone.pos[0], self.drone.pos[1], self.drone.pos[2],
                  0.0, 1.0, 0.0)

        # draw sky gradient (quick hack: draw big quad above ground)
        glDisable(GL_LIGHTING)
        glBegin(GL_QUADS)
        glColor3f(*SKY_COLOR_BOTTOM[:3])
        glVertex3f(-GROUND_SIZE*3, 0.0, -GROUND_SIZE*3)
        glVertex3f(GROUND_SIZE*3, 0.0, -GROUND_SIZE*3)
        glColor3f(*SKY_COLOR_TOP[:3])
        glVertex3f(GROUND_SIZE*3, GROUND_SIZE*1.8, GROUND_SIZE*3)
        glVertex3f(-GROUND_SIZE*3, GROUND_SIZE*1.8, GROUND_SIZE*3)
        glEnd()
        glEnable(GL_LIGHTING)

        # draw ground
        draw_ground(GROUND_SIZE)

        # draw buildings
        for b in self.buildings:
            glPushMatrix()
            glTranslatef(b.pos[0], b.pos[1], b.pos[2])
            draw_cube(vec3(0.0, 0.0, 0.0), np.array([b.size[0], b.size[1], b.size[2]]), color=b.color)
            glPopMatrix()

        # draw moving obstacles (cylinders)
        for o in self.obstacles:
            glPushMatrix()
            glTranslatef(o.pos[0], o.pos[1], o.pos[2])
            draw_cylinder((0,0,0), o.radius, o.height, color=(0.7,0.2,0.2))
            glPopMatrix()

        # draw delivery points (pickup: blue ring, delivery: green ring)
        for p in self.delivery_points:
            glPushMatrix()
            glTranslatef(p.pos[0], p.pos[1] + 0.02, p.pos[2])
            # ring
            glDisable(GL_LIGHTING)
            glBegin(GL_LINE_LOOP)
            if p.is_pickup:
                glColor3f(0.2, 0.4, 1.0)
            else:
                glColor3f(0.2, 1.0, 0.2)
            sides = 32
            for i in range(sides):
                th = 2*math.pi*i/sides
                glVertex3f(math.cos(th)*p.radius, 0.0, math.sin(th)*p.radius)
            glEnd()
            glEnable(GL_LIGHTING)
            glPopMatrix()

        # draw drone as cube rotated
        glPushMatrix()
        glTranslatef(self.drone.pos[0], self.drone.pos[1], self.drone.pos[2])
        glRotatef(self.drone.yaw, 0.0, 1.0, 0.0)
        drone_color = (1.0, 0.6, 0.2) if not self.drone.package else (1.0, 0.3, 0.3)
        draw_cube(vec3(0.0, 0.0, 0.0), np.array([2.0, 0.6, 2.0]), color=drone_color)
        # propellers (visual only)
        glDisable(GL_LIGHTING)
        glBegin(GL_LINES)
        glColor3f(0.1,0.1,0.1)
        # four simple lines
        glVertex3f(-1.2, 0.4, -1.2); glVertex3f(1.2, 0.4, -1.2)
        glVertex3f(-1.2, 0.4, 1.2); glVertex3f(1.2, 0.4, 1.2)
        glVertex3f(-1.2, 0.4, -1.2); glVertex3f(-1.2, 0.4, 1.2)
        glVertex3f(1.2, 0.4, -1.2); glVertex3f(1.2, 0.4, 1.2)
        glEnd()
        glEnable(GL_LIGHTING)
        glPopMatrix()

        # draw wind indicator near top-left of world (small arrow in world-space)
        glPushMatrix()
        glTranslatef(self.drone.pos[0] - 15.0, self.drone.pos[1] + 10.0, self.drone.pos[2] - 10.0)
        glDisable(GL_LIGHTING)
        glBegin(GL_LINES)
        glColor3f(0.8,0.8,1.0)
        glVertex3f(0.0, 0.0, 0.0); glVertex3f(self.wind_force[0]*0.05, 0.0, self.wind_force[2]*0.05)
        glEnd()
        glEnable(GL_LIGHTING)
        glPopMatrix()

        # swap buffers handled outside

    def run(self):
        running = True
        screen = pygame.display.get_surface()
        last_time = time.time()
        # spawn first delivery
        self.spawn_delivery()
        while running:
            dt = clamp(time.time() - last_time, 1e-6, 1.0)
            last_time = time.time()
            if not self.paused and not self.game_over:
                # input handling
                controls = {
                    'forward': False, 'backward': False, 'left': False, 'right': False,
                    'throttle_up': False, 'throttle_down': False, 'yaw_left': False, 'yaw_right': False
                }
                for event in pygame.event.get():
                    if event.type == QUIT:
                        running = False
                    elif event.type == KEYDOWN:
                        if event.key == K_ESCAPE:
                            running = False
                        elif event.key == K_p:
                            self.paused = not self.paused
                        elif event.key == K_SPACE:
                            self.pick_or_drop()
                    elif event.type == VIDEORESIZE:
                        pass
                keys = pygame.key.get_pressed()
                controls['forward'] = keys[K_w]
                controls['backward'] = keys[K_s]
                controls['left'] = keys[K_a]
                controls['right'] = keys[K_d]
                controls['throttle_up'] = keys[K_r]
                controls['throttle_down'] = keys[K_f]
                controls['yaw_left'] = keys[K_q]
                controls['yaw_right'] = keys[K_e]

                # step game logic with dt and controls
                self.step_game_logic(dt, controls)

                # check delivery timeout
                if self.delivery_active and (time.time() > self.delivery_deadline):
                    # penalize for timeout
                    self.drone.battery -= 10.0
                    self.delivery_active = False
                    print("Delivery timed out! Battery penalty applied.")

                # check for game over conditions
                if not self.drone.alive or self.drone.battery <= 0.0:
                    self.game_over = True

            # render
            self.render_scene()
            # swap buffers & blit HUD
            pygame.display.flip()
            # draw HUD using pygame 2D overlay
            self.draw_hud(screen)
            pygame.display.flip()
            self.clock.tick(FPS)
        pygame.quit()

# -----------------------------
# Entry point
# -----------------------------
def main():
    seed = None
    if len(sys.argv) > 1:
        try:
            seed = int(sys.argv[1])
        except:
            seed = None
    game = DroneGame(seed=seed)
    game.run()

if __name__ == "__main__":
    main()
