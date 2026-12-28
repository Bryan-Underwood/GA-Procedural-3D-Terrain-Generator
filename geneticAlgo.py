import numpy as np
from generator import genHeightMap, GENE_RANGES
from fitness import fitness, TARGETS


#Genetic Algorithm Controls
POP_SIZE = 30
GENERATIONS = 40
TOURNAMENT_SIZE = 3
ELITE_COUNT = 2
MUTATION_RATE = 0.2
MUTATION_STRENGTH = 0.1
NOISE_SEED = 1

#generate a single genome with each gene picked uniformly within its range
def random_genome(rng):
    genome = {}

    for name, (low, high) in GENE_RANGES.items():
        genome[name] = rng.uniform(low, high)

    return genome

#generate the height map using the genome and return its fitness
def evaluate(genome, noise_seed=NOISE_SEED, targets=TARGETS):
    height = genHeightMap(genome, noise_seed)
    return fitness(height, genome, targets=targets)

#stop mutations from going over/under the allowed ranges
def clamp_genome(genome):
    for name, (low, high) in GENE_RANGES.items():
        genome[name] = max(low, min(high, genome[name]))
    return genome

#use tournament selection to find the lowest fitness score
def tournament_select(population, scores, rng, tournament_size=TOURNAMENT_SIZE):
    k = min(tournament_size, len(population))               #cap tournament size to population length
    positions = rng.integers(0, len(population), size=k)    #randomly select k size group from population
    winner = positions[np.argmin(scores[positions])]        #select the best out of this group as the parent
    return population[winner]   #return winner as the parent

#blend the two parents into one new child genome
def crossover(parent_a, parent_b, rng):
    child = {}
    for name in GENE_RANGES:
        mix = rng.random()
        #because the genome is a dictionary I used a mix number to take percentages of each parent
        #each value in the parent is taken and added to the child using a weighted average
        child[name] = mix * parent_a[name] + (1 - mix) * parent_b[name]
    return child

#mutations will randomly nudge a value uniformly 
def mutate(genome, rng, mutation_rate=MUTATION_RATE, mutation_strength=MUTATION_STRENGTH):
    new_genome = dict(genome)                                  #make changes on a new copy
    for name, (low, high) in GENE_RANGES.items():
        if rng.random() < mutation_rate:                       #mutation chance for each value in the genome
            step = mutation_strength * (high - low)            #scale each genes steps to their given range
            new_genome[name] += rng.uniform(-step, step)       # nudge gene up or down
    return clamp_genome(new_genome)                            # keep mutated values inside valid bounds


def run_ga(
    seed=1,
    noise_seed=NOISE_SEED,
    pop_size=POP_SIZE,
    generations=GENERATIONS,
    tournament_size=TOURNAMENT_SIZE,
    elite_count=ELITE_COUNT,
    mutation_rate=MUTATION_RATE,
    mutation_strength=MUTATION_STRENGTH,
    targets=TARGETS
):
    rng = np.random.default_rng(seed)                                   #generate a numpy rng object
    population = [random_genome(rng) for _ in range(pop_size)]          #generate initial population

    history = {"best": [], "mean": []}                                  #track best and average score
    best_genome, best_score = None, float("inf")                        #keep track of the best genome and its score
    elites = min(elite_count, pop_size)                                 #generate elites that persist through generations

    for generation in range(generations):
        scores = np.array([evaluate(g, noise_seed, targets) for g in population])       #numpy array containing fitness scores of the population
        order = np.argsort(scores)                                                      #get indices that sort the scores in ascending order

        history["best"].append(scores[order[0]])                                
        history["mean"].append(scores.mean())

        if scores[order[0]] < best_score:             #update best if a new best is found
            best_score = float(scores[order[0]])
            best_genome = dict(population[order[0]])

        new_population = [dict(population[i]) for i in order[:elites]]  #add elites into the generation first

        #fill remaining slots with children
        while len(new_population) < pop_size:
            parent_a = tournament_select(population, scores, rng, tournament_size)
            parent_b = tournament_select(population, scores, rng, tournament_size)
            child = crossover(parent_a, parent_b, rng)
            child = mutate(child, rng, mutation_rate, mutation_strength)
            new_population.append(child)

        #replace population
        population = new_population

    return best_genome, best_score, history