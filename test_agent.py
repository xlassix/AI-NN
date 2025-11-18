import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
import asteroid_env   # ← make sure asteroid_env.py contains the Gymnasium version I gave you

# ---- Replay Buffer ----
class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ---- Neural Network (DQN) ----
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, dueling=False):
        super().__init__()
        self.dueling = dueling

        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )

        if dueling:
            self.value_stream = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            self.advantage_stream = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim)
            )
        else:
            self.q_stream = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim)
            )

    def forward(self, x):
        x = self.feature(x)
        if self.dueling:
            value = self.value_stream(x)
            advantage = self.advantage_stream(x)
            q = value + (advantage - advantage.mean(dim=1, keepdim=True))
            return q
        else:
            return self.q_stream(x)


# ---- Agent ----
class Agent:
    def __init__(self,
                 env_id='AsteroidEnv-v0',
                 learning_rate=1e-3,
                 gamma=0.99,
                 epsilon_start=1.0,
                 epsilon_end=0.05,
                 epsilon_decay=0.995,
                 buffer_size=100_000,
                 batch_size=64,
                 target_sync=500,
                 dueling=True):

        self.env = gym.make('AsteroidEnv', render_mode=False)
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_sync = target_sync

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DQN(self.state_dim, self.action_dim, dueling=dueling).to(self.device)
        self.target_net = DQN(self.state_dim, self.action_dim, dueling=dueling).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.memory = ReplayBuffer(buffer_size)
        self.step_counter = 0

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.policy_net(state)
            return int(q_values.argmax().item())

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = (
            states.to(self.device),
            actions.to(self.device),
            rewards.to(self.device),
            next_states.to(self.device),
            dones.to(self.device),
        )

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q

        loss = nn.functional.mse_loss(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def train(self, episodes=500):
        rewards_history = []
        for episode in range(episodes):
            state, _ = self.env.reset()
            total_reward = 0.0
            done = False
            truncated = False

            while not (done or truncated):
                action = self.select_action(state)
                next_state, reward, done, truncated, _ = self.env.step(action)
                self.memory.push(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

                self.optimize()

                # decay epsilon
                self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

                # sync target network
                self.step_counter += 1
                if self.step_counter % self.target_sync == 0:
                    self.target_net.load_state_dict(self.policy_net.state_dict())

            rewards_history.append(total_reward)
            print(f"Episode {episode+1}/{episodes} | Reward: {total_reward:.2f} | Epsilon: {self.epsilon:.3f}")

        plt.plot(rewards_history)
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("Training Progress")
        plt.savefig("training_curve.png")
        print("Training complete, saved to training_curve.png")

    def test(self, episodes=5, render=True):
        env = gym.make('AsteroidEnv', render_mode=render)
        for episode in range(episodes):
            state, _ = env.reset()
            total_reward = 0
            done = False
            truncated = False
            while not (done or truncated):
                action = self.select_action(state)
                state, reward, done, truncated, _ = env.step(action)
                total_reward += reward
                if render:
                    env.render()
            print(f"Test Episode {episode+1}: Reward {total_reward:.2f}")
        env.close()


if __name__ == "__main__":
    agent = Agent()
    agent.train(episodes=300)   # train agent
    # agent.test(render=True)   # uncomment to visualize
