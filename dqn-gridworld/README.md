### Step 1: Set Up the Environment

```python
import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from matplotlib.animation import FuncAnimation

class GridWorldEnv:
    def __init__(self):
        self.grid_size = 5
        self.agent_pos = [0, 0]
        self.goal_pos = [4, 4]
        self.action_space = [0, 1, 2, 3]  # 0=up, 1=down, 2=left, 3=right
        self.reset()

    def reset(self):
        self.agent_pos = [0, 0]
        return self.agent_pos

    def step(self, action):
        if action == 0 and self.agent_pos[0] > 0:  # up
            self.agent_pos[0] -= 1
        elif action == 1 and self.agent_pos[0] < self.grid_size - 1:  # down
            self.agent_pos[0] += 1
        elif action == 2 and self.agent_pos[1] > 0:  # left
            self.agent_pos[1] -= 1
        elif action == 3 and self.agent_pos[1] < self.grid_size - 1:  # right
            self.agent_pos[1] += 1

        reward = -1
        done = False
        if self.agent_pos == self.goal_pos:
            reward = 10
            done = True

        return self.agent_pos, reward, done, {}

    def render(self):
        grid = np.zeros((self.grid_size, self.grid_size))
        grid[self.agent_pos[0], self.agent_pos[1]] = 1
        grid[self.goal_pos[0], self.goal_pos[1]] = 2
        plt.imshow(grid, cmap='viridis')
        plt.xticks(range(self.grid_size))
        plt.yticks(range(self.grid_size))
        plt.grid(True)
        plt.show()
```

### Step 2: Implement the DQN Agent

```python
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 24)
        self.fc2 = nn.Linear(24, 24)
        self.fc3 = nn.Linear(24, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(self, env):
        self.env = env
        self.state_size = 2  # [x, y] position
        self.action_size = len(env.action_space)
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95  # discount rate
        self.epsilon = 1.0  # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.model = DQN(self.state_size, self.action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.choice(self.env.action_space)
        state = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.model(state)
        return np.argmax(q_values.detach().numpy())

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                next_state = torch.FloatTensor(next_state).unsqueeze(0)
                target += self.gamma * np.amax(self.model(next_state).detach().numpy())
            target_f = self.model(torch.FloatTensor(state).unsqueeze(0))
            target_f[0][action] = target
            self.optimizer.zero_grad()
            loss = self.criterion(target_f, target_f.detach())
            loss.backward()
            self.optimizer.step()

    def train(self, episodes, batch_size):
        for e in range(episodes):
            state = self.env.reset()
            state = np.array(state)
            for time in range(500):
                action = self.act(state)
                next_state, reward, done, _ = self.env.step(action)
                next_state = np.array(next_state)
                self.remember(state, action, reward, next_state, done)
                state = next_state
                if done:
                    print(f"Episode: {e}/{episodes}, Score: {time}, Epsilon: {self.epsilon:.2}")
                    break
                self.replay(batch_size)
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
```

### Step 3: Integrate Plotting Functions

```python
def run_animated_episode(env, agent, max_steps=30, delay=0.5):
    env.reset()
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))

    total_reward = 0
    path = [env.agent_pos.copy()]

    for step in range(max_steps):
        action = agent.act(env.agent_pos)
        obs, reward, done, info = env.step(action)
        total_reward += reward
        path.append(obs.copy())

        ax.clear()
        grid = np.zeros((env.grid_size, env.grid_size))

        for pos in path[:-1]:
            grid[pos[0], pos[1]] = 0.3

        grid[obs[0], obs[1]] = 1  # Agent
        grid[env.goal_pos[0], env.goal_pos[1]] = 2  # Goal

        ax.imshow(grid, cmap='viridis', vmin=0, vmax=2)
        ax.set_title(f'Step: {step + 1}/{max_steps} | Total Reward: {total_reward} | Action: {action}')
        ax.set_xticks(range(env.grid_size))
        ax.set_yticks(range(env.grid_size))
        ax.grid(True)

        plt.pause(delay)

        if done:
            ax.set_title(f'TERMINATED! Steps: {step + 1} | Total Reward: {total_reward}')
            plt.pause(2)
            break

    plt.ioff()
    plt.show()
    return path, total_reward
```

### Step 4: Run Training and Evaluation

```python
# Initialize environment and agent
env = GridWorldEnv()
agent = DQNAgent(env)

# Train the agent
agent.train(episodes=1000, batch_size=32)

# Run an animated episode to visualize the agent's performance
print("Running animated episode...")
run_animated_episode(env, agent, max_steps=50, delay=0.3)
```

### Summary

This code sets up a GridWorld environment, implements a DQN agent, and integrates the plotting functionalities to visualize the agent's performance. You can adjust the number of episodes and batch size for training as needed. The DQN agent learns to navigate the grid and reach the goal while maximizing its reward.