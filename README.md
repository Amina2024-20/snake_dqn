# Snake DQN - Apprentissage par Renforcement

## Description
Ce projet implémente un agent intelligent qui apprend à jouer à Snake en utilisant le **Deep Q-Learning (DQN)**. Le serpent apprend par essais-erreurs à manger la nourriture tout en évitant les collisions.

## Comment ça marche ?

### Concepts clés du Reinforcement Learning:

1. **État (State)**: 
   - 11 variables booléennes décrivant l'environnement
   - Dangers autour de la tête (avant, droite, gauche)
   - Direction actuelle du serpent
   - Position relative de la nourriture

2. **Action (Action)**:
   - 4 actions possibles: DROITE, GAUCHE, HAUT, BAS
   - L'agent choisit une action à chaque frame

3. **Récompense (Reward)**:
   - +10: Manger une pomme (très positif)
   - -10: Mourir (très négatif)
   - +0.1: Rester en vie (petite récompense continue)

4. **Réseau de Neurones**:
   - Entrée: 11 neurones (l'état)
   - Couches cachées: 2 couches de 256 neurones
   - Sortie: 4 neurones (Q-valeurs des actions)
   - Activation: ReLU pour les couches cachées

5. **Boucle d'entraînement**:
   - L'agent observe l'état → choisit une action → reçoit récompense
   - Mémorise l'expérience dans la Replay Memory
   - Apprend par mini-batchs aléatoires
   - Utilise ε-greedy pour exploration/exploitation

## Installation

### 1. Cloner ou créer le projet
```bash
mkdir snake_dqn
cd snake_dqn