#!/usr/bin/env python
# coding: utf-8

import random
import numpy as np


class Particle:
    def __init__(self, num_requirements):
        self.position = np.random.permutation(num_requirements)  # Current position
        self.velocity = np.random.randn(num_requirements)        # Current velocity
        self.best_position = self.position.copy()                # Best known position
        self.best_fitness = float('inf')                         # Best fitness value


def evaluate_fitness(solution):
    """
    A mock fitness function for evaluating a solution (prioritization).
    For demonstration, it returns a random value as the 'fitness' of the solution.
    """
    return np.random.random()


def update_velocity(particle, global_best_position, w, c1, c2):
    """
    Update the velocity of a particle.
    """
    inertia = w * particle.velocity
    cognitive = c1 * random.random() * (particle.best_position - particle.position)
    social = c2 * random.random() * (global_best_position - particle.position)
    particle.velocity = inertia + cognitive + social


def update_position(particle, num_requirements):
    """
    Update the position of a particle ensuring it remains a valid permutation.
    """
    new_position = particle.position + particle.velocity
    new_position = np.mod(new_position, num_requirements)  # Ensure values are within valid range
    new_position = np.round(new_position).astype(int)      # Round to nearest integer
    new_position = np.clip(new_position, 0, num_requirements - 1)  # Clip to valid indices

    # Ensure new_position is a valid permutation
    unique, counts = np.unique(new_position, return_counts=True)
    duplicates = unique[counts > 1]

    for dup in duplicates:
        indices = np.where(new_position == dup)[0]
        for i in indices[1:]:  # Keep one, replace others
            replacement = np.random.choice(list(set(range(num_requirements)) - set(new_position)))
            new_position[i] = replacement

    particle.position = new_position


def particle_swarm_optimization(objective_function, num_requirements, num_particles, max_iterations, w, c1, c2):
    """
    Particle Swarm Optimization algorithm for requirements prioritization.
    """
    # Initialize particles
    particles = [Particle(num_requirements) for _ in range(num_particles)]
    global_best_fitness = float('inf')
    global_best_position = None

    # List to store the best fitness value for each iteration
    best_fitness_over_iterations = []

    for iteration in range(max_iterations):
        for particle in particles:
            # Evaluate fitness
            fitness = -objective_function(particle.position)

            # Update individual best
            if fitness < particle.best_fitness:
                particle.best_fitness = fitness
                particle.best_position = particle.position.copy()

            # Update global best
            if fitness < global_best_fitness:
                global_best_fitness = fitness
                global_best_position = particle.position.copy()

        # Store the best fitness value for this iteration
        best_fitness_over_iterations.append(global_best_fitness)

        # Update velocity and position of each particle
        for particle in particles:
            update_velocity(particle, global_best_position, w, c1, c2)
            update_position(particle, num_requirements)

    # Return the global best position and sorted list of best fitness values
    return global_best_position, sorted(best_fitness_over_iterations)
