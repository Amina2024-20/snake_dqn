import pygame
import sys
from game import SnakeGame

def test_collision():
    """Test simple pour vérifier que le serpent ne se traverse pas"""
    print("Test de détection de collision...")
    
    game = SnakeGame()
    
    # Simuler quelques mouvements
    actions = [
        [1, 0, 0],  # STRAIGHT
        [1, 0, 0],  # STRAIGHT
        [0, 1, 0],  # RIGHT
        [1, 0, 0],  # STRAIGHT
        [0, 0, 1],  # LEFT
        [1, 0, 0],  # STRAIGHT
    ]
    
    print("Le serpent va essayer de se traverser...")
    print("Regardez s'il meurt quand il touche son corps!")
    
    running = True
    action_index = 0
    
    while running and action_index < len(actions):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        
        action = actions[action_index]
        reward, done, score = game.play_step(action)
        
        if done:
            print(f"\n💀 SERPENT MORT!")
            print(f"   Score final: {score}")
            print(f"   Cause: collision détectée!")
            print(f"\n✅ La détection de collision fonctionne correctement!")
            running = False
        
        pygame.time.delay(200)  # Ralentir pour voir
        action_index += 1
    
    if action_index >= len(actions):
        print("\n⚠️ Le serpent n'est pas mort - vérifiez la détection")
    
    # Attendre que l'utilisateur ferme
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

if __name__ == "__main__":
    test_collision()