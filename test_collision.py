import torch
import numpy as np
from game import SnakeGame
from agent import Agent
import time

def train():
    total_score = 0
    record = 0
    agent = Agent()
    game = SnakeGame()
    
    print("=" * 60)
    print("🐍 ENTRAÎNEMENT SNAKE DQN")
    print("=" * 60)
    print("L'agent va apprendre à jouer à Snake!")
    print("Ceci peut prendre plusieurs centaines de parties...")
    print("Fermez la fenêtre Pygame pour arrêter.\n")
    
    n_games = 0
    scores = []
    
    try:
        while True:
            # Initialiser l'état
            state_old = game.get_state()
            
            # Obtenir l'action
            action_idx = agent.act(state_old)
            
            # Convertir en one-hot (3 actions: STRAIGHT, RIGHT, LEFT)
            action_onehot = [0, 0, 0]
            action_onehot[action_idx] = 1
            
            # Exécuter l'action
            reward, done, score = game.play_step(action_onehot)
            
            # Obtenir le nouvel état
            state_new = game.get_state()
            
            # Mémoriser l'expérience
            agent.remember(state_old, action_idx, reward, state_new, done)
            
            # Apprendre
            agent.replay()
            
            # Mettre à jour le target network périodiquement
            if n_games % 10 == 0 and n_games > 0:
                agent.update_target_model()
            
            # Fin de la partie
            if done:
                game.reset()
                n_games += 1
                scores.append(score)
                total_score += score
                mean_score = total_score / n_games
                
                # Nouveau record
                if score > record:
                    record = score
                    agent.save(f"snake_best_{record}.pth")
                    print(f"🏆 NOUVEAU RECORD: {record}!")
                
                # Afficher les stats
                if n_games % 10 == 0:
                    # Calculer moyenne des 10 derniers
                    avg_last_10 = np.mean(scores[-10:]) if len(scores) >= 10 else mean_score
                    
                    print(f"\n📊 Partie #{n_games}")
                    print(f"   Score: {score}")
                    print(f"   Score moyen: {mean_score:.2f}")
                    print(f"   Moyenne (10 derniers): {avg_last_10:.2f}")
                    print(f"   Record: {record}")
                    print(f"   Exploration (ε): {agent.epsilon:.3f}")
                    print(f"   Mémoire: {len(agent.memory)}/{agent.memory.maxlen}")
                    print("-" * 40)
                
                # Sauvegarde périodique
                if n_games % 100 == 0 and n_games > 0:
                    agent.save(f"snake_checkpoint_{n_games}.pth")
                    
    except KeyboardInterrupt:
        print("\n\n" + "=" * 60)
        print("📊 STATISTIQUES FINALES")
        print("=" * 60)
        print(f"Parties jouées: {n_games}")
        print(f"Meilleur score: {record}")
        print(f"Score moyen: {total_score/n_games if n_games > 0 else 0:.2f}")
        if len(scores) >= 10:
            print(f"Moyenne des 10 derniers: {np.mean(scores[-10:]):.2f}")
        print(f"Exploration finale (ε): {agent.epsilon:.3f}")
        
        # Sauvegarder le modèle final
        agent.save("snake_final.pth")
        print("\n✅ Modèle final sauvegardé!")

if __name__ == "__main__":
    train()