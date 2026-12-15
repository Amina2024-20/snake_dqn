import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from model import DQN

class Agent:
    def __init__(self, input_size=11, output_size=3, learning_rate=0.001):
        self.input_size = input_size
        self.output_size = output_size
        self.lr = learning_rate
        self.gamma = 0.95  # Facteur d'actualisation
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.memory = deque(maxlen=10000)  # Plus grande mémoire
        self.batch_size = 64  # Batch size plus grand
        
        self.model = DQN(input_size, 256, output_size)
        self.target_model = DQN(input_size, 256, output_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()
        
        self.update_target_model()
        
    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        # Exploration
        if np.random.rand() <= self.epsilon:
            return random.randint(0, self.output_size - 1)
        
        # Exploitation
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return torch.argmax(q_values).item()
    
    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        
        batch = random.sample(self.memory, self.batch_size)
        
        states = torch.FloatTensor(np.array([exp[0] for exp in batch]))
        actions = torch.LongTensor(np.array([exp[1] for exp in batch]))
        rewards = torch.FloatTensor(np.array([exp[2] for exp in batch]))
        next_states = torch.FloatTensor(np.array([exp[3] for exp in batch]))
        dones = torch.BoolTensor(np.array([exp[4] for exp in batch]))
        
        # Q-values actuelles
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))
        
        # Q-values cibles
        with torch.no_grad():
            next_q_values = self.target_model(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Loss et optimisation
        loss = self.criterion(current_q_values.squeeze(), target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Décrémenter epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save(self, filename="snake_model.pth"):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, filename)
        print(f"Modèle sauvegardé: {filename}")
    
    def load(self, filename="snake_model.pth"):
        checkpoint = torch.load(filename)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.update_target_model()
        print(f"Modèle chargé: {filename}")