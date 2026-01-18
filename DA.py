#!/usr/bin/env python
# coding: utf-8

import numpy as np


def initialize_solutions(num_requirements, num_solutions):
    """
    Initialize random solutions (prioritizations).
    Each solution is a permutation of the requirement indices.
    """
    return [np.random.permutation(num_requirements) for _ in range(num_solutions)]


def update_position_towards_best(solution, best_solution):
    """
    Update the position of a solution by moving it closer to the best solution.
    """
    update_ratio = np.random.random()
    # Calculate a weighted average between the solution and the best solution
    new_position = update_ratio * best_solution + (1 - update_ratio) * solution
    new_position = np.round(new_position).astype(int)
    new_position = np.clip(new_position, 0, len(solution) - 1)  # Ensure values are within valid range

    # Making sure the new position is a valid permutation
    unique, counts = np.unique(new_position, return_counts=True)
    duplicates = unique[counts > 1]

    for dup in duplicates:
        indices = np.where(new_position == dup)[0]
        for i in indices[1:]:  # Keep one, replace others
            replacement = np.random.choice(list(set(range(len(solution))) - set(new_position)))
            new_position[i] = replacement

    return new_position


def dragonfly_optimization(objective_function, num_requirements, num_solutions, max_iterations):
    """
    The DragonFly Optimization Algorithm for requirements prioritization.
    """
    # Initialize solutions
    solutions = initialize_solutions(num_requirements, num_solutions)
    
    # List to store the best fitness value over iterations
    best_fitness_over_iterations = []

    for iteration in range(max_iterations):
        # Evaluate solutions
        fitness = np.array([objective_function(s) for s in solutions])
        
        # Store the best fitness value for this iteration
        best_fitness = np.max(fitness)
        best_fitness_over_iterations.append(best_fitness)

        # Find the best solution (leader)
        best_index = np.argmax(fitness)
        best_solution = solutions[best_index]

        for i in range(num_solutions):
            if i != best_index:
                solutions[i] = update_position_towards_best(solutions[i], best_solution)

        # Evaluate solutions again
        fitness = np.array([objective_function(s) for s in solutions])
        if best_index != np.argmax(fitness):
            best_index = np.argmax(fitness)
            best_solution = solutions[best_index]

        # Introduce a random exploration factor
        for i in range(num_solutions):
            if i != best_index:
                if np.random.random() < 0.1:  # 10% chance to explore
                    solutions[i] = np.random.permutation(num_requirements)

    # Return the best solution found and the best fitness values over iterations
    return best_solution, sorted(best_fitness_over_iterations)
