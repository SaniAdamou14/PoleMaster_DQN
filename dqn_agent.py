import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append(
            (state, action, reward, next_state, done)
        )

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.network(x)


class DQNAgent:
    def __init__(self, state_dim, action_dim):

        self.action_dim = action_dim

        self.gamma = 0.99
        self.batch_size = 64

        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995

        self.device = torch.device("cpu")

        self.policy_net = DQN(
            state_dim,
            action_dim
        ).to(self.device)

        self.target_net = DQN(
            state_dim,
            action_dim
        ).to(self.device)

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=0.001
        )

        self.memory = ReplayBuffer(100000)

    def act(self, state):

        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        state_tensor = torch.FloatTensor(
            state
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.policy_net(state_tensor)

        return torch.argmax(
            q_values
        ).item()

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done,
    ):
        self.memory.add(
            state,
            action,
            reward,
            next_state,
            done,
        )

    def train_step(self):

        if len(self.memory) < self.batch_size:
            return

        (
            states,
            actions,
            rewards,
            next_states,
            dones,
        ) = self.memory.sample(self.batch_size)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)

        current_q = self.policy_net(states)

        current_q = current_q.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze()

        with torch.no_grad():

            next_q = self.target_net(
                next_states
            ).max(1)[0]

            target_q = rewards + (
                (1 - dones)
                * self.gamma
                * next_q
            )

        loss = nn.MSELoss()(
            current_q,
            target_q
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_network(self):
        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

    def decay_epsilon(self):

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path):

        torch.save(
            self.policy_net.state_dict(),
            path
        )

    def load(self, path):

        self.policy_net.load_state_dict(
            torch.load(path)
        )

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )