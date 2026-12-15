import pygame
import random
import numpy as np
from enum import Enum

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y

class SnakeGame:
    def __init__(self, width=640, height=480, block_size=20):
        pygame.init()
        self.width = width
        self.height = height
        self.block_size = block_size
        self.display = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption('Snake DQN - Training')
        self.clock = pygame.time.Clock()
        self.reset()
    
    def reset(self):
        self.direction = Direction.RIGHT
        self.head = Point(self.width // 2, self.height // 2)
        self.snake = [
            self.head,
            Point(self.head.x - self.block_size, self.head.y),
            Point(self.head.x - 2 * self.block_size, self.head.y)
        ]
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0
        
    def _place_food(self):
        x = random.randint(0, (self.width - self.block_size) // self.block_size) * self.block_size
        y = random.randint(0, (self.height - self.block_size) // self.block_size) * self.block_size
        self.food = Point(x, y)
        # S'assurer que la nourriture n'apparaît pas sur le serpent
        if self.food in self.snake:
            self._place_food()
    
    def play_step(self, action):
        self.frame_iteration += 1
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
        
        # Sauvegarder l'ancienne tête
        old_head = self.head
        
        # Déplacer
        self._move(action)
        
        # Vérifier collision AVANT d'ajouter la nouvelle tête
        collision = self._is_collision(self.head)
        
        # Ajouter la nouvelle tête
        self.snake.insert(0, self.head)
        
        # Vérifier si le serpent mange
        reward = 0
        game_over = False
        
        if self.head.x == self.food.x and self.head.y == self.food.y:
            self.score += 1
            reward = 100
            self._place_food()
        else:
            # Enlever la queue seulement si pas mangé
            self.snake.pop()
        
        # Vérifier collision APRÈS avoir ajouté la tête
        if collision:
            game_over = True
            reward = -100
            return reward, game_over, self.score
        
        # Pénalité si trop de frames sans manger
        if self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -50
            return reward, game_over, self.score
        
        # Petite récompense pour rester en vie
        reward += 0.1
        
        self._update_ui()
        self.clock.tick(60)
        
        return reward, game_over, self.score
    
    def _move(self, action):
        # [STRAIGHT, RIGHT, LEFT]
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)
        
        if np.array_equal(action, [1, 0, 0]):  # STRAIGHT
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]):  # RIGHT TURN
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]
        else:  # LEFT TURN [0, 0, 1]
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]
        
        self.direction = new_dir
        
        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += self.block_size
        elif self.direction == Direction.LEFT:
            x -= self.block_size
        elif self.direction == Direction.DOWN:
            y += self.block_size
        elif self.direction == Direction.UP:
            y -= self.block_size
        
        self.head = Point(x, y)
    
    def _is_collision(self, point=None):
        """Vérifie la collision - CORRIGÉ"""
        if point is None:
            point = self.head
        
        # Collision avec les murs
        if (point.x >= self.width or point.x < 0 or 
            point.y >= self.height or point.y < 0):
            return True
        
        # Collision avec le corps (sauf la tête)
        # On vérifie si le point est dans le serpent en ignorant la tête
        for segment in self.snake:
            if segment.x == point.x and segment.y == point.y:
                return True
        
        return False
    
    def _update_ui(self):
        self.display.fill((0, 0, 0))
        
        # Dessiner la nourriture
        pygame.draw.rect(self.display, (255, 0, 0), 
                        (self.food.x, self.food.y, self.block_size, self.block_size))
        
        # Dessiner le serpent avec une couleur spéciale pour la tête
        for i, point in enumerate(self.snake):
            if i == 0:
                # Tête - couleur différente pour mieux voir
                pygame.draw.rect(self.display, (0, 255, 0),
                               (point.x, point.y, self.block_size, self.block_size))
                pygame.draw.rect(self.display, (0, 200, 0),
                               (point.x + 4, point.y + 4, self.block_size - 8, self.block_size - 8))
            else:
                # Corps
                pygame.draw.rect(self.display, (0, 150, 0),
                               (point.x, point.y, self.block_size, self.block_size))
                pygame.draw.rect(self.display, (0, 100, 0),
                               (point.x + 2, point.y + 2, self.block_size - 4, self.block_size - 4))
        
        # Afficher le score
        font = pygame.font.Font(None, 36)
        score_text = font.render(f'Score: {self.score}', True, (255, 255, 255))
        self.display.blit(score_text, (10, 10))
        
        # Afficher un message si collision imminente (optionnel)
        if self._check_danger():
            danger_text = font.render('⚠️ DANGER!', True, (255, 255, 0))
            self.display.blit(danger_text, (10, 50))
        
        pygame.display.flip()
    
    def _check_danger(self):
        """Vérifie s'il y a un danger immédiat (pour debogage)"""
        head = self.head
        if self.direction == Direction.RIGHT:
            next_point = Point(head.x + self.block_size, head.y)
        elif self.direction == Direction.LEFT:
            next_point = Point(head.x - self.block_size, head.y)
        elif self.direction == Direction.UP:
            next_point = Point(head.x, head.y - self.block_size)
        else:  # DOWN
            next_point = Point(head.x, head.y + self.block_size)
        
        return self._is_collision(next_point)
    
    def get_state(self):
        head = self.head
        
        # Points autour de la tête
        point_l = Point(head.x - self.block_size, head.y)
        point_r = Point(head.x + self.block_size, head.y)
        point_u = Point(head.x, head.y - self.block_size)
        point_d = Point(head.x, head.y + self.block_size)
        
        # Direction
        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN
        
        state = [
            # Danger straight
            (dir_r and self._is_collision(point_r)) or
            (dir_l and self._is_collision(point_l)) or
            (dir_u and self._is_collision(point_u)) or
            (dir_d and self._is_collision(point_d)),
            
            # Danger right
            (dir_r and self._is_collision(point_d)) or
            (dir_l and self._is_collision(point_u)) or
            (dir_u and self._is_collision(point_r)) or
            (dir_d and self._is_collision(point_l)),
            
            # Danger left
            (dir_r and self._is_collision(point_u)) or
            (dir_l and self._is_collision(point_d)) or
            (dir_u and self._is_collision(point_l)) or
            (dir_d and self._is_collision(point_r)),
            
            # Move direction
            dir_l, dir_r, dir_u, dir_d,
            
            # Food location
            self.food.x < self.head.x,  # food left
            self.food.x > self.head.x,  # food right
            self.food.y < self.head.y,  # food up
            self.food.y > self.head.y   # food down
        ]
        
        return np.array(state, dtype=int)