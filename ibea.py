import numpy as np
import random

def generate_population(num_solutions, num_requirements):
    return [np.random.permutation(num_requirements) for _ in range(num_solutions)]

def crossover(parent1, parent2, crossover_rate=0.9):
    if random.random() <= crossover_rate:
        # Perform crossover
        # This is a placeholder for the actual crossover logic
        # For example, a single-point crossover
        point = random.randint(1, len(parent1)-1)
        offspring1 = list(parent1[:point])+list(parent2[point:])
        offspring2 = list(parent2[:point])+list(parent1[point:])
        return np.asarray(offspring1), np.asarray(offspring2)
    else:
        # No crossover, just return parents as they are
        return parent1, parent2


def ordered_crossover(parent1, parent2):
    size = len(parent1)
    child1, child2 = np.empty(size, dtype=parent1.dtype), np.empty(size, dtype=parent2.dtype)

    # Generate two random crossover points
    cx1, cx2 = sorted(np.random.choice(range(size), 2, replace=False))

    # Copy the subsequences to the children
    child1[cx1:cx2], child2[cx1:cx2] = parent1[cx1:cx2], parent2[cx1:cx2]

    # Fill the remaining spots with the elements from the other parent
    fill_child(child1, parent2, cx1, cx2)
    fill_child(child2, parent1, cx1, cx2)

    return child1, child2

def fill_child(child, parent, cx1, cx2):
    remaining = [item for item in parent if item not in child[cx1:cx2]]
    child[:cx1], child[cx2:] = remaining[:cx1], remaining[cx1:]

def swap_mutation(individual):
    idx1, idx2 = np.random.choice(range(len(individual)), 2, replace=False)
    individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
    return individual


def tournament_selection(objective_function, population, tournament_size):
    best = None
    for i in range(tournament_size):
        individual = random.choice(population)
        if best is None or objective_function(individual) > objective_function(best):
            best = individual
    return best

def select_parents(objective_function, population, num_parents):
    parents = []
    for _ in range(num_parents):
        parents.append(tournament_selection(objective_function, population, tournament_size=3))
    return parents

def environmental_selection(objective_function, population, population_size):
    # Sort the population based on fitness in descending order
    sorted_population = sorted(population, key=objective_function, reverse=True)
    # Keep the best individuals
    return sorted_population[:population_size]

'''
def ibea_algorithm(objective_function, population_size, num_requirements, max_generations):
    population = generate_population(population_size, num_requirements)
    for generation in range(max_generations):
        parents = select_parents(objective_function, population, num_parents=population_size)
        offspring = []
        for i in range(0, len(parents), 2):
            offspring1, offspring2 = ordered_crossover(parents[i], parents[i+1])
            offspring.extend([swap_mutation(offspring1), swap_mutation(offspring2)])
        population = environmental_selection(objective_function, population + offspring, population_size)
    return population
'''
def ibea_algorithm(objective_function, population_size, num_requirements, max_generations):
    population = generate_population(population_size, num_requirements)
    best_fitness_scores = []  # List to store the best fitness scores over generations

    for generation in range(max_generations):
        parents = select_parents(objective_function, population, num_parents=population_size)
        offspring = []
        for i in range(0, len(parents), 2):
            offspring1, offspring2 = ordered_crossover(parents[i], parents[i+1])
            offspring.extend([swap_mutation(offspring1), swap_mutation(offspring2)])
        
        population = environmental_selection(objective_function, population + offspring, population_size)

        # Calculate the best fitness score in the current population
        best_fitness = max(objective_function(individual) for individual in population)
        best_fitness_scores.append(best_fitness)  # Store the best fitness score

    return population, sorted(best_fitness_scores)  # Return both the final population and the best fitness scores
