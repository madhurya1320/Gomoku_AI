import numpy as np
import os
from glob import glob
from tqdm import tqdm

# Parses board size from the first line of the .psq file
def parse_board_dimensions(header_line):
    size_str = header_line.split(' ')[1].strip(',')  # Expected format: "size 15x15,"
    width, height = map(int, size_str.split('x'))
    return width, height

# Converts the board state into a normalized representation for the current player
def normalize_input(board_state, current_player):
    transformed = board_state.copy().astype(np.int8)
    # Mark opponent pieces as -1, current player's pieces as 1, and empty cells as 0
    transformed[(transformed != current_player) & (transformed != 0)] = -1
    transformed[(transformed == current_player) & (transformed != 0)] = 1
    return transformed

# Generates 12 augmentations: 4 rotations × 3 flip variants (identity, horizontal, vertical)
def generate_augmented_data(input_matrix, target_matrix):
    augmented_inputs = []
    augmented_outputs = []
    for rotation in range(4):  # 0, 90, 180, 270 degrees
        rotated_input = np.rot90(input_matrix, k=rotation)
        rotated_output = np.rot90(target_matrix, k=rotation)

        for flip_func in (lambda x: x, np.fliplr, np.flipud):
            augmented_inputs.append(flip_func(rotated_input))
            augmented_outputs.append(flip_func(rotated_output))
    return augmented_inputs, augmented_outputs

# Reads all moves from a .psq file and generates training samples
def extract_moves_from_file(filepath):
    with open(filepath, 'r') as f:
        lines = f.read().splitlines()

    board_w, board_h = parse_board_dimensions(lines[0])
    board = np.zeros((board_h, board_w), dtype=np.int8)  # Initialize empty game board

    move_lines = lines[1:]  # Skip header
    sample_inputs, sample_outputs = [], []

    for move_index, move in enumerate(move_lines):
        if ',' not in move:
            break  # End of moves

        x, y, turn = map(int, move.split(','))
        player_id = 1 if move_index % 2 == 0 else 2  # Alternate turns

        state_input = normalize_input(board, player_id)  # Convert board to input format

        label_output = np.zeros((board_h, board_w), dtype=np.int8)
        label_output[y - 1, x - 1] = 1  # Mark the move position as output label

        # Generate rotated and flipped variants for data augmentation
        aug_inputs, aug_outputs = generate_augmented_data(state_input, label_output)
        sample_inputs.extend(aug_inputs)
        sample_outputs.extend(aug_outputs)

        board[y - 1, x - 1] = player_id  # Update board with current move

    return sample_inputs, sample_outputs

# Processes all files in a folder and stores the dataset as compressed .npz files
def process_dataset_folder(input_dir, game_rule, save_to):
    os.makedirs(save_to, exist_ok=True)  # Create output folder if it doesn't exist
    file_paths = glob(os.path.join(input_dir, f'{game_rule}*', '*.psq'))

    for idx, file_path in enumerate(tqdm(file_paths)):
        input_samples, output_samples = extract_moves_from_file(file_path)
        output_file = os.path.join(save_to, f"{str(idx).zfill(5)}.npz")
        np.savez_compressed(output_file, inputs=input_samples, outputs=output_samples)

# Entry point for dataset generation
if __name__ == "__main__":
    rule = 'Standard'
    raw_data_dir = '/Users/manoharguvvu/Documents/Manohar AI assignments/AI PROJECT/gomocup2024results'
    destination_dir = os.path.join('dataset1', os.path.basename(raw_data_dir))
    process_dataset_folder(raw_data_dir, rule, destination_dir)
