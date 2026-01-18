#!/usr/bin/env python
# coding: utf-8

import numpy as np


def initialize_population(num_requirements, num_solutions):
    """
    Initialize a population of random solutions (chromosomes).
    Each solution is a permutation of the requirement indices.
    """
    return [np.random.permutation(num_requirements) for _ in range(num_solutions)]

def calculate_fitness(population, objective_function):
    """Calculate fitness for each solution in the population."""
    # Ensure that the fitness values are returned as a 1D array
    return np.array([objective_function(solution) for solution in population])


def select_parents(population, fitness):
    """
    Select parents for crossover using roulette wheel selection.
    """
    total_fitness = np.sum(fitness)
    selection_probabilities = fitness / total_fitness
    parents_indices = np.random.choice(len(population), size=len(population), p=selection_probabilities)
    return [population[i] for i in parents_indices]


def crossover(parent1, parent2):
    """
    Perform crossover between two parents to create a child.
    """
    size = len(parent1)
    crossover_point = np.random.randint(1, size - 1)
    child = np.concatenate((parent1[:crossover_point], parent2[crossover_point:]))
    
    # Ensure the child is a valid permutation
    unique, counts = np.unique(child, return_counts=True)
    duplicates = unique[counts > 1]
    
    for dup in duplicates:
        indices = np.where(child == dup)[0]
        for i in indices[1:]:  # Keep one, replace others
            replacement = np.random.choice(list(set(range(size)) - set(child)))
            child[i] = replacement

    return child


def mutate(solution, mutation_rate):
    """
    Mutate a solution by swapping two indices with a given mutation rate.
    """
    for i in range(len(solution)):
        if np.random.random() < mutation_rate:
            swap_index = np.random.randint(len(solution))
            solution[i], solution[swap_index] = solution[swap_index], solution[i]
    return solution


def genetic_algorithm(objective_function, num_requirements, num_solutions, max_iterations, mutation_rate=0.1):
    """
    The Genetic Algorithm for requirements prioritization.
    """
    # Initialize population
    population = initialize_population(num_requirements, num_solutions)
    
    # List to store the best fitness value over iterations
    best_fitness_over_iterations = []

    for iteration in range(max_iterations):
        # Evaluate fitness of the population
        #fitness = np.array([fitness_function(s, objective_function) for s in population])
        fitness = calculate_fitness(population, objective_function)
        
        # Store the best fitness value for this iteration
        best_fitness = np.max(fitness)
        best_fitness_over_iterations.append(best_fitness)

        # Select parents for the next generation
        parents = select_parents(population, fitness)

        # Create the next generation through crossover and mutation
        next_generation = []
        for i in range(0, len(parents), 2):
            if i + 1 < len(parents):
                child1 = crossover(parents[i], parents[i + 1])
                child2 = crossover(parents[i + 1], parents[i])
                next_generation.append(mutate(child1, mutation_rate))
                next_generation.append(mutate(child2, mutation_rate))

        # Replace the old population with the new generation
        population = next_generation

    # Return the best solution found and the best fitness values over iterations
    best_index = np.argmax(fitness)
    return population[best_index], sorted(best_fitness_over_iterations)
