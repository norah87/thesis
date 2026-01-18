import numpy as np

def initialize_pheromones(num_requirements):
    return np.ones((num_requirements, num_requirements))  # Initial pheromone levels


def update_pheromones(pheromones, paths, decay=0.95):
    pheromones *= decay
    for path in paths:
        for i in range(len(path) - 1):
            pheromones[path[i], path[i + 1]] += 1.0  # Add pheromone

def dynamic_pheromone_update(pheromones, paths, fitness_function, decay=0.95):
    pheromones *= decay
    for path in paths:
        for i in range(len(path) - 1):
            pheromones[path[i], path[i + 1]] += 1.0 / fitness_function(path)  # Add pheromone inversely proportional to path length

def ant_colony_optimization(fitness_function, num_requirements, num_solutions, max_iterations):
    pheromones = initialize_pheromones(num_requirements)
    best_fitness_values = []

    for _ in range(max_iterations):
        paths = []
        for _ in range(num_solutions):
            path = np.random.permutation(num_requirements)  # Random path
            paths.append(path)
        
        dynamic_pheromone_update(pheromones, paths, fitness_function)
        
        best_path = min(paths, key=fitness_function)
        best_fitness = fitness_function(best_path)
        best_fitness_values.append(best_fitness)

    return best_path,  sorted(best_fitness_values)

'''
# Example usage
num_requirements = 50
num_solutions = 100  # This will represent the number of ants
max_iterations = 50

best_solution, fitness_values_aco = ant_colony_optimization(fitness_function=fitness_function, num_nodes=num_requirements, num_ants=num_solutions, max_iterations =max_iterations)
print("Best solution (ACO):", best_solution)
print("Best fitness values (ACO):", fitness_values_aco)
'''

