import torch
import pygame
import sys
from game import SnakeGame
from agent import Agent
import time

def test_model(model_path="snake_final.pth", num_games=5):
    """
    Teste un modèle entraîné
    """
    agent = Agent()
    
    try:
        agent.load(model_path)
        print(f"✅ Modèle chargé: {model_path}")
    except:
        print(f"❌ Impossible de charger {model_path}")
        print("   Utilisation du modèle par défaut...")
    
    game = SnakeGame()
    
    print("\n🎮 DÉMONSTRATION DU MODÈLE ENTRAÎNÉ")
    print("=" * 50)
    print(f"L'agent va jouer {num_games} parties")
    print("Observez son comportement...\n")
    
    total_score = 0
    best_score = 0
    
    for game_num in range(num_games):
        game.reset()
        done = False
        steps = 0
        
        while not done:
            # Mettre à jour l'affichage
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
            
            # L'agent joue (pas d'exploration)
            state = game.get_state()
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            
            with torch.no_grad():
                q_values = agent.model(state_tensor)
                action_idx = torch.argmax(q_values).item()
            
            # Convertir en action
            action_onehot = [0, 0, 0]
            action_onehot[action_idx] = 1
            
            # Exécuter l'action
            reward, done, score = game.play_step(action_onehot)
            steps += 1
        
        total_score += score
        best_score = max(best_score, score)
        
        print(f"Partie {game_num + 1}: Score = {score} (en {steps} pas)")
        time.sleep(1)
    
    print("\n" + "=" * 50)
    print("📊 RÉSULTATS DU TEST")
    print(f"Score moyen: {total_score/num_games:.2f}")
    print(f"Meilleur score: {best_score}")
    print(f"Total des parties: {num_games}")
    print("=" * 50)
    
    # Attendre que l'utilisateur ferme
    print("\nAppuyez sur 'Fermer' pour quitter...")
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

if __name__ == "__main__":
    # Tester avec 5 parties
    test_model("snake_final.pth", num_games=5)