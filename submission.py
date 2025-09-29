"""
Implement your AI here
Do not change the API signatures for __init__ or __call__
__call__ must return a valid action
"""

import numpy as np
from tensorflow.keras.models import load_model
import gomoku as gm
import random

# Load trained AI model once globally
_ai_model = load_model('gomati_ai.keras')


def evaluate_move(game_state):
    """Processes board state and returns the model's best move, or fallback if invalid."""
    valid_moves = game_state.valid_actions()

    # Convert internal game board state to model input format
    board_matrix = np.zeros((15, 15), dtype=int)
    board_matrix = np.where(game_state.board[gm.MIN] == 1, -1, board_matrix)
    board_matrix = np.where(game_state.board[gm.MAX] == 1, 1, board_matrix)

    board_input = np.expand_dims(board_matrix, axis=(0, -1))

    predicted_move = _predict_action(board_input)

    # Ensure the move is valid; otherwise, fallback to random legal move
    return predicted_move if predicted_move in valid_moves else random.choice(valid_moves)


def _predict_action(board_tensor):
    """Runs inference using the AI model and returns highest-score position."""
    logits = _ai_model.predict(board_tensor, verbose=0).reshape((15, 15))
    return tuple(np.unravel_index(np.argmax(logits), logits.shape))


class Submission:
    def __init__(self, board_size, win_size):
        self.board_dim = board_size
        self.streak_to_win = win_size

    def __call__(self, state):
        """Returns a valid action for the current game state."""
        return evaluate_move(state)