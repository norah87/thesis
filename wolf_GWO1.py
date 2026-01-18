#!/usr/bin/env python
# coding: utf-8

import numpy as np


def initialize_population(num_requirements, num_solutions):
    """
    Initialize a population of random solutions (wolves).
    Each solution is a permutation of the requirement indices.
    """
    return [np.random.permutation(num_requirements) for _ in range(num_solutions)]


def calculate_fitness(wolves, objective_function):
    """Calculate fitness for each solution in the wolves."""
    # Ensure that the fitness values are returned as a 1D array
    return np.array([objective_function(solution) for solution in wolves])

def update_position(wolf, alpha, beta, delta, a):
    """
    Update the position of a wolf based on the positions of the alpha, beta, and delta wolves.
    """
    r1 = np.random.random(len(wolf))
    r2 = np.random.random(len(wolf))
    
    A1 = 2 * a * r1 - a
    C1 = 2 * r2
    
    D_alpha = np.abs(C1 * alpha - wolf)
    X1 = alpha - A1 * D_alpha

    r1 = np.random.random(len(wolf))
    r2 = np.random.random(len(wolf))
    
    A2 = 2 * a * r1 - a
    C2 = 2 * r2
    
    D_beta = np.abs(C2 * beta - wolf)
    X2 = beta - A2 * D_beta

    r1 = np.random.random(len(wolf))
    r2 = np.random.random(len(wolf))
    
    A3 = 2 * a * r1 - a
    C3 = 2 * r2
    
    D_delta = np.abs(C3 * delta - wolf)
    X3 = delta - A3 * D_delta

    # Update position as the average of the three positions
    new_position = (X1 + X2 + X3) / 3
    new_position = np.round(new_position).astype(int)
    new_position = np.clip(new_position, 0, len(wolf) - 1)  # Ensure values are within valid range

    # Ensure the new position is a valid permutation
    unique, counts = np.unique(new_position, return_counts=True)
    duplicates = unique[counts > 1]

    for dup in duplicates:
        indices = np.where(new_position == dup)[0]
        for i in indices[1:]:  # Keep one, replace others
            replacement = np.random.choice(list(set(range(len(wolf))) - set(new_position)))
            new_position[i] = replacement

    return new_position


def grey_wolf_optimization(objective_function, num_requirements, num_solutions, max_iterations):
    """
    The Grey Wolf Optimization Algorithm for requirements prioritization.
    """
    # Initialize population
    wolves = initialize_population(num_requirements, num_solutions)
    
    # List to store the best fitness value over iterations
    best_fitness_over_iterations = []

    for iteration in range(max_iterations):
        # Evaluate fitness of the population
        #fitness = np.array([fitness_function(w, objective_function) for w in wolves])
        fitness = calculate_fitness(wolves, objective_function)
        
        # Store the best fitness value for this iteration
        best_fitness = np.max(fitness)
        best_fitness_over_iterations.append(best_fitness)

        # Sort wolves by fitness
        sorted_indices = np.argsort(fitness)
        alpha = wolves[sorted_indices[0]]  # Best solution
        beta = wolves[sorted_indices[1]]    # Second best solution
        delta = wolves[sorted_indices[2]]    # Third best solution

        # Update the coefficient a
        a = 2 - iteration * (2 / max_iterations)

        # Update positions of all wolves
        for i in range(num_solutions):
            if i > 2:  # Only update wolves that are not alpha, beta, or delta
                wolves[i] = update_position(wolves[i], alpha, beta, delta, a)

    # Return the best solution found and the best fitness values over iterations
    best_index = np.argmax(fitness)
    return wolves[best_index], sorted(best_fitness_over_iterations)
