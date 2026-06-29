import gymnasium as gym
import numpy as np
import argparse
import os

INPUT  = 8
HIDDEN = 12
OUTPUT = 4
GENE_SIZE = INPUT*HIDDEN + HIDDEN + HIDDEN*OUTPUT + OUTPUT

# ================= POLICY =================
def policy_action(params, obs):
    W1 = params[:INPUT*HIDDEN].reshape(INPUT, HIDDEN)
    b1 = params[INPUT*HIDDEN:INPUT*HIDDEN+HIDDEN]
    W2 = params[INPUT*HIDDEN+HIDDEN:INPUT*HIDDEN+HIDDEN+HIDDEN*OUTPUT].reshape(HIDDEN, OUTPUT)
    b2 = params[-OUTPUT:]
    obs = np.clip(obs, -2, 2)
    h  = np.tanh(obs @ W1 + b1)
    logits = h @ W2 + b2
    return np.argmax(logits)

# ================= EVALUATION =================
def evaluate(params, episodes=20):         # ✅ increased from 16 → 20
    scores = []
    for _ in range(episodes):
        env = gym.make("LunarLander-v3")
        obs, _ = env.reset()
        done  = False
        score = 0
        while not done:
            action = policy_action(params, obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            score += reward
            done = terminated or truncated
        env.close()
        scores.append(score)
    scores = np.array(scores)
    # ✅ relaxed variance penalty from 0.5 → 0.3
    # at 278-283 range, tight variance penalty was blocking score improvement
    return np.mean(scores) - 0.3 * np.std(scores)

# ================= WARM-START POPULATION =================
def build_initial_population(pop_size, seed_file=None):
    pop = np.random.randn(pop_size, GENE_SIZE)

    if seed_file and os.path.exists(seed_file):
        best = np.load(seed_file)
        print(f"✅  Warm-starting from '{seed_file}'")
        pop[0] = best
        for i in range(1, pop_size):
            noise_scale = np.random.choice([0.05, 0.15, 0.40, 1.0],
                                           p=[0.30, 0.35, 0.25, 0.10])
            pop[i] = best + np.random.randn(GENE_SIZE) * noise_scale
    else:
        print("ℹ️  No seed file found – starting from scratch.")

    return pop

# ================= ADAPTIVE MUTATION SCHEDULE =================
def mutation_params(gen, total_gens):
    progress = gen / total_gens

    # Cosine decay: starts at 0.5, ends at 0.05
    base_scale = 0.05 + 0.45 * 0.5 * (1 + np.cos(np.pi * progress))

    # ✅ Mid-training kick at 60% through training (gen ~87-97 out of 150)
    # Briefly boosts mutation scale to shake population out of the 278-283 plateau
    if 0.58 < progress < 0.65:
        base_scale += 0.15

    if progress < 0.25:
        mut_rate = 0.50
    elif progress < 0.55:
        mut_rate = 0.25
    elif progress < 0.80:
        mut_rate = 0.12
    else:
        mut_rate = 0.06

    return mut_rate, base_scale

# ================= DIRECTIONAL PERTURBATION =================
def directional_mutate(child, elites, scale):
    direction = elites[np.random.randint(len(elites))] - child
    child += direction * np.random.uniform(0.0, 0.15)
    mask = np.random.rand(GENE_SIZE) < 0.15
    child[mask] += np.random.randn(np.sum(mask)) * scale * 0.5
    return child

# ================= GA =================
def genetic_algorithm(seed_file=None, save_file="best_policy.npy"):
    pop_size    = 150
    generations = 150
    elite_frac  = 0.20

    population  = build_initial_population(pop_size, seed_file)
    elites_n    = max(4, int(pop_size * elite_frac))

    best        = None
    best_score  = -1e9
    stagnation  = 0
    history     = []

    for gen in range(generations):
        scores = np.array([evaluate(ind) for ind in population])
        idx    = scores.argsort()[::-1]
        elites = population[idx[:elites_n]].copy()

        gen_best = scores[idx[0]]
        if gen_best > best_score:
            best_score = gen_best
            best = population[idx[0]].copy()
            np.save(save_file, best)          # 💾 checkpoint every improvement
            stagnation = 0
            marker = "🏆"
        else:
            stagnation += 1
            marker = ""

        history.append(best_score)
        print(f"Gen {gen+1:>3}/{generations} | "
              f"Gen-best: {gen_best:>7.2f} | "
              f"All-time: {best_score:>7.2f} | "
              f"Stag: {stagnation:>2} {marker}")

        mut_rate, scale = mutation_params(gen, generations)

        # -------- BUILD NEXT GENERATION --------
        new_pop = list(elites)

        while len(new_pop) < pop_size:
            t_size = 4
            t_idx  = np.random.choice(elites_n, t_size, replace=False)
            p1, p2 = elites[t_idx[0]], elites[t_idx[1]]

            # Blend crossover
            alpha = np.random.rand()
            child = alpha * p1 + (1 - alpha) * p2

            # Gaussian mutation
            mask = np.random.rand(GENE_SIZE) < mut_rate
            child[mask] += np.random.randn(np.sum(mask)) * scale

            # 30% chance: directional nudge toward an elite
            if np.random.rand() < 0.30:
                child = directional_mutate(child, elites, scale)

            new_pop.append(child)

        new_pop = np.array(new_pop)

        # -------- DIVERSITY INJECTION (every 8 gens) --------
        if gen % 8 == 0 and gen > 0:
            n_inject = 6
            for i in range(n_inject):
                noise_scale = np.random.choice([0.3, 1.0])
                new_pop[-(i+1)] = best + np.random.randn(GENE_SIZE) * noise_scale

        # -------- STAGNATION ESCAPE --------
        if stagnation >= 12:
            print("⚠️  Stagnation escape: perturbing bottom 40% of population")
            bottom_n = int(pop_size * 0.40)
            for i in range(1, bottom_n + 1):
                new_pop[-i] = best + np.random.randn(GENE_SIZE) * 0.5
            stagnation = 0

        population = new_pop

    print(f"\n✅  Training done. Best score: {best_score:.2f}")
    print(f"💾  Best policy saved to '{save_file}'")
    return best

# ================= MAIN =================
def train(seed_file, save_file):
    genetic_algorithm(seed_file=seed_file, save_file=save_file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",    action="store_true",
                        help="Run training")
    parser.add_argument("--seed",     default="best_policy.npy",
                        help="Path to existing .npy weights to warm-start from")
    parser.add_argument("--filename", default="best_policy.npy",
                        help="Where to save the best policy")
    args = parser.parse_args()

    if args.train:
        train(seed_file=args.seed, save_file=args.filename)