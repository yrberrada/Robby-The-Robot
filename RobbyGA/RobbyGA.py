import robby
import random
from multiprocessing import Pool

# Define the parameters
POPULATION_SIZE = 350
GENES_PER_INDIVIDUAL = 243
MUTATION_RATE = 0.015
GENERATIONS = 500
CLEANING_SESSIONS = 200
NUMBER_OF_ACTION_PER_CLEANING_SESSION = 300
ACTIONS = ["MoveNorth", "MoveSouth", "Moveast", "MoveWest", "StayPut", "PickUpCan", "MoveRandom"]

# Initialize the world
rw = robby.World(10, 10)

# Define the fitness function
def fitness_function(individual):
    fitness_value = 0
    for _ in range(CLEANING_SESSIONS):
        rw.goto(0, 0)
        rw.distributeCans(density=0.50)
        rw.graphicsOff(message="Running")

        for _ in range(NUMBER_OF_ACTION_PER_CLEANING_SESSION):
            s = rw.getPercept()
            percept_code = rw.getPerceptCode()

            # Check if the percept code is within the valid range
            if 0 <= percept_code < len(individual):
                action = individual[percept_code]
                if action == 5 and s[4] == 'C':
                    fitness_value += 10
                elif action == 5 and s[4] != 'C':
                    fitness_value -= 1
                elif action == 0 and s[0] == 'W':
                    fitness_value -= 5
                elif action == 1 and s[1] == 'W':
                    fitness_value -= 5
                elif action == 2 and s[2] == 'W':
                    fitness_value -= 5
                elif action == 3 and s[3] == 'W':
                    fitness_value -= 5
                rw.performAction(ACTIONS[action])
            else:
                print(f"Warning: percept_code {percept_code} is out of range for individual of length {len(individual)}.")

    return (fitness_value / CLEANING_SESSIONS) + 1000

# Parallelize the fitness evaluation
def parallel_fitness_evaluation(population):
    with Pool() as pool:
        fitness_values = pool.map(fitness_function, population)
    return fitness_values

def sortByFitness(genomes):
    fitness_values = parallel_fitness_evaluation(genomes)
    tuples = [(fitness, genome) for fitness, genome in zip(fitness_values, genomes)]
    tuples.sort()
    sortedFitnessValues = [f for (f, g) in tuples]
    sortedGenomes = [g for (f, g) in tuples]
    return sortedGenomes, sortedFitnessValues

# Create the initial population
def create_population(size):
    return [[random.randint(0, 6) for _ in range(GENES_PER_INDIVIDUAL)] for _ in range(size)]

# Select parents based on fitness
def select_parents(Best_strategy_with_fitness):
    weights = Best_strategy_with_fitness[1]
    return random.choices(Best_strategy_with_fitness[0], weights=weights, k=2)

# Perform crossover
def crossover(parent1, parent2):
    crossover_point = random.randint(1, GENES_PER_INDIVIDUAL - 1)
    child1 = parent1[:crossover_point] + parent2[crossover_point:]
    child2 = parent2[:crossover_point] + parent1[crossover_point:]
    return child1, child2

# Mutate an individual
def mutate(individual):
    for i in range(GENES_PER_INDIVIDUAL):
        if random.random() < MUTATION_RATE:
            individual[i] = random.randint(0, 6)

# Main Genetic Algorithm loop
def genetic_algorithm():
    best_fitness_overall = -999999
    population = create_population(POPULATION_SIZE)
    Best_strategy_with_fitness = sortByFitness(population)

    with open('GAoutput.txt', 'w') as file:
        file.write('=== Genetic Algorithm Progress Report ===\n')
        file.write('Best strategy and fitness values every 10 generations:\n\n')

    for generation in range(GENERATIONS):
        new_population = []
        for _ in range(POPULATION_SIZE // 2):
            parent1, parent2 = select_parents(Best_strategy_with_fitness)
            child1, child2 = crossover(parent1, parent2)
            mutate(child1)
            mutate(child2)
            new_population.extend([child1, child2])

        population = new_population
        Best_strategy_with_fitness = sortByFitness(population)

        if (generation % 10 == 0):
            with open('GAoutput.txt', 'a') as file:
                avg_fitness = sum(Best_strategy_with_fitness[1]) / POPULATION_SIZE
                best_fitness = Best_strategy_with_fitness[1][-1]
                best_individual = Best_strategy_with_fitness[0][-1]
                file.write(f'--- Generation {generation} ---\n')
                file.write(f'Average Fitness: {avg_fitness:.2f}\n')
                file.write(f'Best Fitness: {best_fitness}\n')
                file.write(f'Best Strategy (Genome): {best_individual}\n\n')

            best_strategy_str = ''.join(map(str, best_individual))
            rw.demo(best_strategy_str, steps=200, init=0.5)

            if best_fitness_overall < best_fitness:
                best_fitness_overall = best_fitness
                best_individual_overall = best_individual

    return best_individual_overall, best_fitness_overall

if __name__ == '__main__':
    # Run the Genetic Algorithm
    Best_strategy_with_fitness = genetic_algorithm()
    with open('bestStrategy.txt', 'w') as file:
        best_fitness = Best_strategy_with_fitness[1]
        best_individual = Best_strategy_with_fitness[0]
        file.write('=== Best Strategy Found ===\n\n')
        file.write(f'Best Fitness: {best_fitness}\n')
        file.write(f'Best Strategy (Genome): {best_individual}\n\n')

    print('Genetic Algorithm completed successfully!')
