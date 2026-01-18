#!/usr/bin/env python
# coding: utf-8

import numpy as np


def initialize_population(num_requirements, num_solutions):
    """
    Initialize a population of random solutions (whales).
    Each solution is a permutation of the requirement indices.
    """
    return [np.random.permutation(num_requirements) for _ in range(num_solutions)]


def calculate_fitness(whales, objective_function):
    """Calculate fitness for each solution in the whales."""
    # Ensure that the fitness values are returned as a 1D array
    return np.array([objective_function(solution) for solution in whales])


def update_position(whale, best_solution, a):
    """
    Update the position of a whale based on the best solution found.
    """
    r = np.random.random(len(whale))
    A = 2 * a * r - a  # Varies from -a to a
    C = 2 * np.random.random(len(whale))  # Varies from 0 to 2

    # Update position using the best solution
    new_position = best_solution - A * np.abs(C * best_solution - whale)

    # Ensure the new position is a valid permutation
    new_position = np.round(new_position).astype(int)
    new_position = np.clip(new_position, 0, len(whale) - 1)  # Ensure values are within valid range

    # Making sure the new position is a valid permutation
    unique, counts = np.unique(new_position, return_counts=True)
    duplicates = unique[counts > 1]

    for dup in duplicates:
        indices = np.where(new_position == dup)[0]
        for i in indices[1:]:  # Keep one, replace others
            replacement = np.random.choice(list(set(range(len(whale))) - set(new_position)))
            new_position[i] = replacement

    return new_position


def whale_optimization(objective_function, num_requirements, num_solutions, max_iterations):
    """
    The Whale Optimization Algorithm for requirements prioritization.
    """
    # Initialize population
    whales = initialize_population(num_requirements, num_solutions)
    
    # List to store the best fitness value over iterations
    best_fitness_over_iterations = []

    for iteration in range(max_iterations):
        # Evaluate fitness of the population
        #fitness = np.array([fitness_function(w, objective_function) for w in whales])
        fitness = calculate_fitness(whales, objective_function)
        
        # Store the best fitness value for this iteration
        best_fitness = np.max(fitness)
        best_fitness_over_iterations.append(best_fitness)

        # Find the best solution (the best whale)
        best_index = np.argmax(fitness)
        best_solution = whales[best_index]

        # Update the coefficient a
        a = 2 - iteration * (2 / max_iterations)

        # Update positions of all whales
        for i in range(num_solutions):
            whales[i] = update_position(whales[i], best_solution, a)

    # Return the best solution found and the best fitness values over iterations
    best_index = np.argmax(fitness)
    return whales[best_index], sorted(best_fitness_over_iterations)
