import matplotlib.pyplot as plt
from IPython import display
import numpy as np

plt.ion()  # Mode interactif

def plot_scores(scores, mean_scores):
    """
    Visualise l'évolution des scores pendant l'entraînement
    """
    display.clear_output(wait=True)
    plt.clf()
    plt.title('Progression de l\'entraînement Snake DQN')
    plt.xlabel('Nombre de parties')
    plt.ylabel('Score')
    
    plt.plot(scores, label='Scores')
    plt.plot(mean_scores, label='Moyenne des scores')
    plt.ylim(ymin=0)
    plt.text(len(scores)-1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores)-1, mean_scores[-1], str(round(mean_scores[-1], 2)))
    plt.legend()
    plt.show(block=False)
    plt.pause(0.1)

def moving_average(data, window_size=100):
    """Calcule la moyenne mobile d'une liste"""
    if len(data) < window_size:
        return np.mean(data)
    return np.mean(data[-window_size:])