# DQN GridWorld

A Python implementation of Deep Q-Network (DQN) applied to a simple GridWorld environment. This project demonstrates both vanilla DQN and DQN with experience replay, comparing their performance.

## Features

- Simple GridWorld environment implementation
- Two DQN variants:
  - Online DQN (no replay buffer)
  - DQN with experience replay and target network
- Comprehensive visualization tools:
  - Value function visualization
  - Action probability plots
  - Episode trajectory analysis
  - Training metrics visualization
  - Policy visualization through GIFs

## Requirements

- Python 3.6+
- PyTorch
- NumPy
- Matplotlib
- Imageio

## Usage

The main implementation is in `DQN_gridworld.ipynb`. You can run the notebook to:
1. Train both DQN variants
2. Compare their performance
3. Visualize the learned policies
4. Generate analysis plots and GIFs

## License

MIT License