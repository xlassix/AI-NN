from asteroid_env import AsteroidEnv

if __name__ == "__main__":
    # use_lidar=False is required for keyboard control in your environment
    env = AsteroidEnv(render_mode="human", use_lidar=False)

    obs, info = env.reset()
    terminated = False
    truncated = False

    while not (terminated or truncated):

        # Always pass NOOP when playing manually.
        # The environment reads keyboard inputs inside step() automatically.
        action = 0

        obs, reward, terminated, truncated, info = env.step(action)
        env.render()

        print(f"Reward: {reward:.3f} | Score: {info['score']:.2f}")

    env.close()
