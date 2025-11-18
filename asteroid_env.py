import pygame
import random
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import cv2

# --- Environment Constants ---
WIDTH, HEIGHT = 512, 512
SIDE_SPEED = 4
ASTEROID_COUNT = 7
ASTEROID_SPEED = 2.5
LIDAR_RAYS = 18
LIDAR_RANGE = 250
FPS = 60
OBS_SHAPE = (96, 96)

ACTIONS = ["noop", "left", "right"]


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class AsteroidEnv(gym.Env):
    metadata = {"render_modes": ["human", "none"], "render_fps": FPS}

    def __init__(self, render_mode="none", use_lidar=True):
        super().__init__()
        assert render_mode in self.metadata["render_modes"]

        self.render_mode = render_mode
        self.use_lidar = use_lidar

        # Action space
        self.action_space = spaces.Discrete(len(ACTIONS))

        # Observation space
        if use_lidar:
            self.observation_space = spaces.Box(0.0, 1.0, shape=(LIDAR_RAYS + 2,), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(
                0.0, 1.0, shape=(OBS_SHAPE[0] * OBS_SHAPE[1],), dtype=np.float32
            )

        # RNG
        self.np_random, _ = gym.utils.seeding.np_random(None)

        # Pygame initialization
        if render_mode == "human":
            pygame.init()
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Asteroid Avoidance — RL Edition")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont(None, 24)

        self.reset()

    # ------------------------------------------------------------
    # ASTEROID CREATION
    # ------------------------------------------------------------
    def _new_asteroid(self):
        return {
            "x": self.np_random.integers(0, WIDTH),
            "y": self.np_random.integers(-HEIGHT, 0),
            "radius": self.np_random.integers(15, 30),
            "speed": ASTEROID_SPEED,
            "dx": 0.0,
        }

    def _side_asteroid(self, direction):
        y_start = self.np_random.integers(int(HEIGHT * 0.25), int(HEIGHT * 0.6))
        radius = self.np_random.integers(15, 30)
        dx = self.np_random.uniform(-2.5, 2.5)

        if direction == "left":
            x = -radius
        else:
            x = WIDTH + radius
            dx = -dx

        return {"x": x, "y": y_start, "radius": radius, "speed": ASTEROID_SPEED * 0.2, "dx": dx}

    def _front_asteroid(self):
        return {
            "x": int(self.x + self.np_random.normal(0, 15)),
            "y": int(self.y - LIDAR_RANGE * 0.8),
            "radius": self.np_random.integers(15, 30),
            "speed": ASTEROID_SPEED,
            "dx": 0.0,
        }

    # ------------------------------------------------------------
    # RESET
    # ------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
            random.seed(seed)
            np.random.seed(seed)

        self.x = WIDTH // 2
        self.y = int(HEIGHT * 0.75)
        self.radius = 15
        self.score = 0
        self.steps = 0
        self.last_actions = [0, 0, 0]

        # Asteroids
        self.asteroids = [self._new_asteroid() for _ in range(ASTEROID_COUNT)]
        self.asteroids.append(self._front_asteroid())

        if random.random() > 0.5:
            self.asteroids.append(self._side_asteroid("left"))
        else:
            self.asteroids.append(self._side_asteroid("right"))

        return self._get_observation(), {}

    # ------------------------------------------------------------
    # MOVEMENT
    # ------------------------------------------------------------
    def _move_asteroids(self):
        for a in self.asteroids:
            a["y"] += a["speed"]
            a["x"] += a["dx"]

        # Respawn correctly
        for i, a in enumerate(self.asteroids):
            if a["y"] - a["radius"] > HEIGHT:
                if a["dx"] == 0:
                    self.asteroids[i] = self._new_asteroid()
                else:
                    direction = "left" if a["dx"] > 0 else "right"
                    self.asteroids[i] = self._side_asteroid(direction)

    def _move_player(self, action):
        """
        EXACT SAME LOGIC AS ORIGINAL CODE:
        keyboard overrides only when in HUMAN + no lidar mode
        """

        if self.render_mode == "human" and not self.use_lidar:
            keys = pygame.key.get_pressed()
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                action = 1
            elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                action = 2

        # Apply movement
        if action == 1:
            self.x -= SIDE_SPEED
        elif action == 2:
            self.x += SIDE_SPEED

        self.x = np.clip(self.x, self.radius, WIDTH - self.radius)

    def _check_collisions(self):
        return any(
            distance((self.x, self.y), (a["x"], a["y"]))
            <= self.radius + a["radius"]
            for a in self.asteroids
        )

    # ------------------------------------------------------------
    # LIDAR
    # ------------------------------------------------------------
    def _get_lidar(self):
        lidar = []
        angles = np.linspace(-105, 105, LIDAR_RAYS)

        for angle in angles:
            ang = math.radians(angle - 90)
            dx = math.cos(ang)
            dy = math.sin(ang)

            hit = LIDAR_RANGE
            for r in range(0, LIDAR_RANGE, 5):
                rx = self.x + dx * r
                ry = self.y + dy * r

                # Out of bounds
                if not (0 <= rx < WIDTH and 0 <= ry < HEIGHT):
                    hit = r
                    break

                # Hit asteroid
                if any(distance((rx, ry), (a["x"], a["y"])) <= a["radius"] for a in self.asteroids):
                    hit = r
                    break

            lidar.append(hit / LIDAR_RANGE)

        # Include ship coordinates normalized to [0,1]
        ship_coords = [self.x / WIDTH, self.y / HEIGHT]

        return np.array(lidar + ship_coords, dtype=np.float32)

    # ------------------------------------------------------------
    # CAMERA OBS
    # ------------------------------------------------------------
    def _get_image_obs(self):
        frame = np.zeros((OBS_SHAPE[0], OBS_SHAPE[1], 3), dtype=np.uint8)

        scale_x = OBS_SHAPE[1] / WIDTH
        scale_y = OBS_SHAPE[0] / HEIGHT

        def to_px(p):
            return int(p[0] * scale_x), int(p[1] * scale_y)

        # Asteroids
        for a in self.asteroids:
            x, y = to_px((a["x"], a["y"]))
            r = max(int(a["radius"] * (scale_x + scale_y) / 2), 1)
            cv2.circle(frame, (x, y), r, (150, 150, 150), -1)

        # Ship
        pts = np.array([
            to_px((self.x, self.y - 10)),
            to_px((self.x - 5, self.y + 5)),
            to_px((self.x + 5, self.y + 5)),
        ], dtype=np.int32)
        cv2.fillPoly(frame, [pts], (0, 200, 255))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return gray.astype(np.float32).flatten() / 255.0

    def _get_observation(self):
        return self._get_lidar() if self.use_lidar else self._get_image_obs()

    # ------------------------------------------------------------
    # STEP
    # ------------------------------------------------------------
    def step(self, action):
        if self.render_mode == "human":
            pygame.event.pump()
            for event in pygame.event.get(pygame.QUIT):
                self.close()
                return self._get_observation(), 0.0, True, False, {}

        self._move_player(action)
        self._move_asteroids()

        self.last_actions.pop(0)
        self.last_actions.append(action)

        terminated = self._check_collisions()
        self.steps += 1
        truncated = self.steps >= 2000

        # Base reward for staying alive
        reward = 0.1

        # Penalize distance from center
        reward -= abs(self.x - WIDTH/2) / (WIDTH/2) * 0.15

        # Penalize zig-zag pattern 1-2-1 or 2-1-2
        if self.last_actions[-3:] == [1, 2, 1] or self.last_actions[-3:] == [2, 1, 2]:
            reward -= 0.05

        # Collision penalty
        if terminated:
            reward -= 10

        self.score += reward

        return self._get_observation(), reward, terminated, truncated, {"score": self.score}

    # ------------------------------------------------------------
    # RENDER
    # ------------------------------------------------------------
    def render(self):
        if self.render_mode != "human":
            return

        self.screen.fill((10, 10, 20))

        # Asteroids
        for a in self.asteroids:
            pygame.draw.circle(
                self.screen, (150, 150, 150),
                (int(a["x"]), int(a["y"])), a["radius"]
            )

        # ----- LIDAR VISUALIZATION -----
        if self.use_lidar:
            lidar = self._get_lidar()
            angles = np.linspace(-105, 105, LIDAR_RAYS)

            for i, dist in enumerate(lidar[:LIDAR_RAYS]):
                angle = -90 + angles[i]
                dx = math.cos(math.radians(angle))
                dy = math.sin(math.radians(angle))

                end_x = self.x + dx * dist * LIDAR_RANGE
                end_y = self.y + dy * dist * LIDAR_RANGE

                pygame.draw.line(
                    self.screen,
                    (80, 80, 100),
                    (int(self.x), int(self.y)),
                    (int(end_x), int(end_y)),
                    1
                )

        # Ship
        pygame.draw.polygon(
            self.screen, (0, 200, 255),
            [(self.x, self.y - 20),
             (self.x - 10, self.y + 15),
             (self.x + 10, self.y + 15)]
        )

        pygame.draw.line(self.screen, (255, 0, 0),
                         (WIDTH//2, 0), (WIDTH//2, HEIGHT), 1)

        txt = self.font.render(f"Score: {int(self.score)}", True, (255, 255, 255))
        self.screen.blit(txt, (10, 10))

        pygame.display.flip()
        self.clock.tick(FPS)

    # ------------------------------------------------------------
    # CLOSE
    # ------------------------------------------------------------
    def close(self):
        if self.render_mode == "human":
            pygame.quit()
