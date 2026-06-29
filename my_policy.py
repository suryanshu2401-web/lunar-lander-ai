import numpy as np

INPUT = 8
HIDDEN = 12
OUTPUT = 4

def policy_action(params, obs):
    W1 = params[:INPUT*HIDDEN].reshape(INPUT, HIDDEN)
    b1 = params[INPUT*HIDDEN:INPUT*HIDDEN+HIDDEN]

    W2 = params[INPUT*HIDDEN+HIDDEN:INPUT*HIDDEN+HIDDEN+HIDDEN*OUTPUT].reshape(HIDDEN, OUTPUT)
    b2 = params[-OUTPUT:]

    obs = np.clip(obs, -2, 2)

    h = np.tanh(obs @ W1 + b1)
    logits = h @ W2 + b2

    return np.argmax(logits)