"""
Reinforcement Learning for Hybrid System
Implements the RL training pipeline described in the paper
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import pandas as pd
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
from collections import deque
import random

from pgmpy.estimators import BIC
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.sampling import BayesianModelSampling


@dataclass
class RLConfig:
    """Configuration for RL training"""
    learning_rate: float = 1e-4
    gamma: float = 0.99
    epsilon: float = 0.1
    epsilon_decay: float = 0.995
    batch_size: int = 32
    buffer_size: int = 10000
    episodes: int = 1000
    max_steps_per_episode: int = 50
    reward_shaping_lambda: float = 0.01  # Edge penalty weight


class BayesianNetworkEnvironment:
    """
    RL Environment for Bayesian Network structure learning
    Implements the BN-Gym mentioned in the paper
    """

    def __init__(self, data: pd.DataFrame, true_dag: nx.DiGraph = None):
        self.data = data
        self.true_dag = true_dag
        self.variables = list(data.columns)
        self.n_vars = len(self.variables)

        # Scoring function
        self.scorer = BIC(data)

        # State representation: adjacency matrix
        self.reset()

    def reset(self) -> np.ndarray:
        """Reset to empty DAG"""
        self.adjacency = np.zeros((self.n_vars, self.n_vars), dtype=int)
        self.current_graph = nx.DiGraph()
        self.current_graph.add_nodes_from(self.variables)
        self.steps = 0
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """Get current state representation"""
        # Flatten adjacency matrix + add node features
        flat_adj = self.adjacency.flatten()

        # Add graph-level features
        features = [
            len(self.current_graph.edges()) / (self.n_vars * (self.n_vars - 1)),  # Edge density
            1.0 if nx.is_directed_acyclic_graph(self.current_graph) else 0.0,  # Is DAG
            self.steps / 50.0  # Normalized step count
        ]

        state = np.concatenate([flat_adj, features])
        return state.astype(np.float32)

    def step(self, action: Tuple[int, int, int]) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take action in environment

        Args:
            action: (operation, node1, node2) where operation is 0=add, 1=remove, 2=reverse

        Returns:
            next_state, reward, done, info
        """
        op, i, j = action
        self.steps += 1

        # Previous score
        prev_score = self._compute_score()

        # Execute action
        success = False
        if op == 0:  # Add edge
            if i != j and not self.adjacency[i, j]:
                self.adjacency[i, j] = 1
                self.current_graph.add_edge(self.variables[i], self.variables[j])

                # Check if still DAG
                if not nx.is_directed_acyclic_graph(self.current_graph):
                    # Revert
                    self.adjacency[i, j] = 0
                    self.current_graph.remove_edge(self.variables[i], self.variables[j])
                else:
                    success = True

        elif op == 1:  # Remove edge
            if self.adjacency[i, j]:
                self.adjacency[i, j] = 0
                self.current_graph.remove_edge(self.variables[i], self.variables[j])
                success = True

        elif op == 2:  # Reverse edge
            if self.adjacency[i, j]:
                self.adjacency[i, j] = 0
                self.adjacency[j, i] = 1
                self.current_graph.remove_edge(self.variables[i], self.variables[j])
                self.current_graph.add_edge(self.variables[j], self.variables[i])

                # Check if still DAG
                if not nx.is_directed_acyclic_graph(self.current_graph):
                    # Revert
                    self.adjacency[j, i] = 0
                    self.adjacency[i, j] = 1
                    self.current_graph.remove_edge(self.variables[j], self.variables[i])
                    self.current_graph.add_edge(self.variables[i], self.variables[j])
                else:
                    success = True

        # Compute reward
        new_score = self._compute_score()
        score_improvement = new_score - prev_score

        # Reward shaping (Equation 1 from paper)
        n_edges = len(self.current_graph.edges())
        reward = score_improvement - RLConfig.reward_shaping_lambda * n_edges

        # Bonus for successful actions
        if success:
            reward += 0.1

        # Check if done
        done = (self.steps >= 50) or (n_edges == 0 and self.steps > 10)

        # If we have true DAG, add supervision signal
        if self.true_dag and done:
            f1 = self._compute_f1_score()
            reward += f1 * 10  # Large bonus for matching true structure

        next_state = self._get_state()
        info = {
            'score': new_score,
            'n_edges': n_edges,
            'is_dag': nx.is_directed_acyclic_graph(self.current_graph),
            'success': success
        }

        return next_state, reward, done, info

    def _compute_score(self) -> float:
        """Compute BIC score of current structure"""
        if len(self.current_graph.edges()) == 0:
            return -1e6  # Very bad score for empty graph

        try:
            model = DiscreteBayesianNetwork(self.current_graph.edges())
            score = self.scorer.score(model)
            return score
        except:
            return -1e6

    def _compute_f1_score(self) -> float:
        """Compute F1 score against true DAG"""
        if not self.true_dag:
            return 0.0

        true_edges = set(self.true_dag.edges())
        learned_edges = set(self.current_graph.edges())

        if len(learned_edges) == 0:
            return 0.0

        tp = len(true_edges & learned_edges)
        fp = len(learned_edges - true_edges)
        fn = len(true_edges - learned_edges)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return f1

    def render(self):
        """Visualize current graph"""
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 6))
        pos = nx.spring_layout(self.current_graph)
        nx.draw(self.current_graph, pos, with_labels=True,
               node_color='lightblue', node_size=1500,
               font_size=10, font_weight='bold',
               arrows=True, arrowsize=20)
        plt.title(f"Current DAG ({len(self.current_graph.edges())} edges)")
        plt.show()


class PolicyNetwork(nn.Module):
    """
    Neural network policy for structure learning actions
    """

    def __init__(self, state_dim: int, n_vars: int):
        super().__init__()

        self.n_vars = n_vars
        hidden_dim = 256

        # State encoder
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU()
        )

        # Action heads
        self.operation_head = nn.Linear(128, 3)  # add/remove/reverse
        self.node1_head = nn.Linear(128, n_vars)
        self.node2_head = nn.Linear(128, n_vars)

        # Value head for actor-critic
        self.value_head = nn.Linear(128, 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass

        Returns:
            operation_logits, node1_logits, node2_logits, value
        """
        features = self.encoder(state)

        op_logits = self.operation_head(features)
        n1_logits = self.node1_head(features)
        n2_logits = self.node2_head(features)
        value = self.value_head(features)

        return op_logits, n1_logits, n2_logits, value


class PPOTrainer:
    """
    PPO trainer for structure learning
    Implements the RL training mentioned in the paper
    """

    def __init__(self, env: BayesianNetworkEnvironment, config: RLConfig = None):
        self.env = env
        self.config = config or RLConfig()

        # State dimension
        state_dim = env.n_vars * env.n_vars + 3

        # Policy network
        self.policy = PolicyNetwork(state_dim, env.n_vars)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.config.learning_rate)

        # Experience buffer
        self.buffer = deque(maxlen=self.config.buffer_size)

        # Metrics
        self.episode_rewards = []
        self.episode_scores = []

    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> Tuple[Tuple[int, int, int], Dict]:
        """
        Select action using policy network

        Returns:
            action, info (log_probs, value)
        """
        # Epsilon-greedy exploration
        if random.random() < epsilon:
            op = random.randint(0, 2)
            n1 = random.randint(0, self.env.n_vars - 1)
            n2 = random.randint(0, self.env.n_vars - 1)
            return (op, n1, n2), {'random': True}

        # Use policy network
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            op_logits, n1_logits, n2_logits, value = self.policy(state_tensor)

        # Sample actions
        op_dist = Categorical(logits=op_logits)
        n1_dist = Categorical(logits=n1_logits)
        n2_dist = Categorical(logits=n2_logits)

        op = op_dist.sample().item()
        n1 = n1_dist.sample().item()
        n2 = n2_dist.sample().item()

        # Compute log probabilities
        log_prob = (op_dist.log_prob(torch.tensor(op)) +
                   n1_dist.log_prob(torch.tensor(n1)) +
                   n2_dist.log_prob(torch.tensor(n2)))

        return (op, n1, n2), {
            'log_prob': log_prob.item(),
            'value': value.item(),
            'random': False
        }

    def train_episode(self, epsilon: float = 0.1) -> Dict[str, float]:
        """
        Train one episode

        Returns:
            Episode metrics
        """
        state = self.env.reset()
        episode_reward = 0
        episode_data = []

        for step in range(self.config.max_steps_per_episode):
            # Select action
            action, action_info = self.select_action(state, epsilon)

            # Take step
            next_state, reward, done, step_info = self.env.step(action)

            # Store transition
            episode_data.append({
                'state': state,
                'action': action,
                'reward': reward,
                'next_state': next_state,
                'done': done,
                **action_info
            })

            episode_reward += reward
            state = next_state

            if done:
                break

        # Compute returns and advantages
        self._compute_returns(episode_data)

        # Store in buffer
        self.buffer.extend(episode_data)

        # Train if buffer is large enough
        if len(self.buffer) >= self.config.batch_size:
            self._update_policy()

        return {
            'reward': episode_reward,
            'steps': len(episode_data),
            'final_score': step_info['score'],
            'final_edges': step_info['n_edges']
        }

    def _compute_returns(self, episode_data: List[Dict]) -> None:
        """
        Compute discounted returns for episode
        """
        returns = []
        advantages = []
        G = 0

        for t in reversed(range(len(episode_data))):
            if episode_data[t]['done']:
                G = episode_data[t]['reward']
            else:
                G = episode_data[t]['reward'] + self.config.gamma * G

            returns.insert(0, G)

            # Compute advantage if value available
            if 'value' in episode_data[t]:
                if t < len(episode_data) - 1:
                    next_value = episode_data[t + 1].get('value', 0)
                else:
                    next_value = 0
                td_error = (episode_data[t]['reward'] +
                          self.config.gamma * next_value -
                          episode_data[t]['value'])
                advantages.insert(0, td_error)
            else:
                advantages.insert(0, G)

        # Add to episode data
        for t, (ret, adv) in enumerate(zip(returns, advantages)):
            episode_data[t]['return'] = ret
            episode_data[t]['advantage'] = adv

    def _update_policy(self) -> None:
        """
        Update policy using PPO
        """
        # Sample batch from buffer
        batch = random.sample(self.buffer, self.config.batch_size)

        # Prepare batch tensors
        states = torch.FloatTensor([t['state'] for t in batch])
        actions = [(t['action'][0], t['action'][1], t['action'][2]) for t in batch]
        returns = torch.FloatTensor([t['return'] for t in batch])
        advantages = torch.FloatTensor([t['advantage'] for t in batch])
        old_log_probs = torch.FloatTensor([t.get('log_prob', 0) for t in batch])

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Forward pass
        op_logits, n1_logits, n2_logits, values = self.policy(states)

        # Compute new log probabilities
        op_dist = Categorical(logits=op_logits)
        n1_dist = Categorical(logits=n1_logits)
        n2_dist = Categorical(logits=n2_logits)

        new_log_probs = []
        for i, (op, n1, n2) in enumerate(actions):
            log_prob = (op_dist.log_prob(torch.tensor(op)) +
                       n1_dist.log_prob(torch.tensor(n1)) +
                       n2_dist.log_prob(torch.tensor(n2)))
            new_log_probs.append(log_prob)

        new_log_probs = torch.stack(new_log_probs)

        # PPO loss
        ratio = torch.exp(new_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 0.8, 1.2)  # PPO clip range

        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        # Value loss
        value_loss = nn.MSELoss()(values.squeeze(), returns)

        # Total loss
        loss = policy_loss + 0.5 * value_loss

        # Update
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def train(self, episodes: int = None) -> Dict[str, List]:
        """
        Main training loop
        """
        episodes = episodes or self.config.episodes
        epsilon = self.config.epsilon

        print(f"Starting PPO training for {episodes} episodes...")

        for episode in range(episodes):
            # Train episode
            metrics = self.train_episode(epsilon)

            # Decay epsilon
            epsilon *= self.config.epsilon_decay
            epsilon = max(epsilon, 0.01)

            # Store metrics
            self.episode_rewards.append(metrics['reward'])
            self.episode_scores.append(metrics['final_score'])

            # Log progress
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                avg_score = np.mean(self.episode_scores[-100:])
                print(f"Episode {episode + 1}/{episodes}")
                print(f"  Avg Reward: {avg_reward:.2f}")
                print(f"  Avg Score: {avg_score:.2f}")
                print(f"  Epsilon: {epsilon:.3f}")

        print("Training complete!")

        return {
            'episode_rewards': self.episode_rewards,
            'episode_scores': self.episode_scores
        }

    def get_learned_structure(self) -> nx.DiGraph:
        """
        Get best structure found during training
        """
        # Run one episode with no exploration
        state = self.env.reset()
        best_graph = None
        best_score = -float('inf')

        for _ in range(self.config.max_steps_per_episode):
            action, _ = self.select_action(state, epsilon=0.0)
            next_state, _, done, info = self.env.step(action)

            if info['score'] > best_score:
                best_score = info['score']
                best_graph = self.env.current_graph.copy()

            state = next_state
            if done:
                break

        return best_graph or self.env.current_graph