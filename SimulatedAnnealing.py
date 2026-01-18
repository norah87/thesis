import random
import numpy as np
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool, Manager
from multiprocessing.managers import DictProxy

def initialize_solutions(num_requirements, num_solutions):
    """
    Initialize random solutions (prioritizations).
    Each solution is a permutation of the requirement indices.
    """
    return [np.random.permutation(num_requirements) for _ in range(num_solutions)]

# Simulated annealing algorithm
def simulated_annealing(args):
    objective_function, num_requirements, pool_size, max_iterations, temperature, shared_data, process_id, exchange_interval = args
    pool = initialize_solutions(num_requirements, pool_size)
    current_solution = max(pool, key=objective_function)
    current_value = objective_function(current_solution)
   
    values = []
    solutions = []
    max_value = current_value
    max_solution = current_solution.copy()
    for i in range(max_iterations):
        # Cooling schedule: reduce temperature
        temp = temperature * (1 - i / max_iterations)
        
        # Generate a new solution by swapping two elements
        new_solution = current_solution.copy()
        a, b = random.sample(range(len(new_solution)), 2)
        new_solution[a], new_solution[b] = new_solution[b], new_solution[a]
        
        new_value = objective_function(new_solution)
        # Calculate acceptance probability (for maximization)
        if new_value > current_value:
            acceptance_probability = 1
        else:
            acceptance_probability = math.exp((new_value - current_value) / temp)
        
        # Accept new solution with a certain probability
        ii = random.random()
        if acceptance_probability > ii:
            current_solution, current_value = new_solution, new_value
            if current_value > max_value:
                max_value = current_value
                max_solution = current_solution.copy()
                solutions.append(current_solution)

        values.append(current_value)

        # Periodically share the best solution with others
        if i % exchange_interval == 0 and i>0:
            shared_data[process_id] = (max_solution, max_value)
            for key, (other_solution, other_value) in shared_data.items()[:2]:
                if other_value > max_value:
                    current_solution, current_value = other_solution, other_value
                    max_solution, max_value = other_solution, other_value

    return max_solution, max_value, values, solutions


# Parallel execution
def cooperative_parallel_simulated_annealing(
    objective_function, pool_size, num_requirements, max_iterations, temperature, num_threads, exchange_interval=500
):
    with Manager() as manager:
        shared_data = manager.dict()  # Shared dictionary to hold best solutions
        pool_inputs = [(objective_function, num_requirements, pool_size//num_threads, max_iterations, temperature, shared_data, i, exchange_interval) for i in range(num_threads)]
        with Pool(processes=num_threads) as pool:
            results = pool.map(simulated_annealing, pool_inputs)

    best_solution, best_value = max(results, key=lambda x: x[1])[:2]
    return best_solution, best_value, results

# Parallel execution
def parallel_simulated_annealing(objective_function, pool_size, num_requirements, max_iterations, temperature, num_threads):
    pool_inputs = [(objective_function, num_requirements, pool_size//num_threads, max_iterations, temperature) for _ in range(num_threads)]
    with Pool(processes=num_threads) as pool:
        results = pool.map(simulated_annealing, pool_inputs)


    best_solution, best_value = max(results, key=lambda x: x[1])[:2]
    return best_solution, best_value,  results

# Parallel execution
def parallel_simulated_annealing(objective_function, pool_size, num_requirements, max_iterations, temperature, num_threads):
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [
            executor.submit(simulated_annealing, objective_function, num_requirements, pool_size//num_threads, max_iterations, temperature)
            for _ in range(num_threads)
        ]
        results = []
        for future in as_completed(futures):
            results.append(future.result())

    best_solution, best_value = max(results, key=lambda x: x[1])[:2]
    return best_solution, best_value, results


#optimized_solution = parallel_simulated_annealing(pool_size, solution_length, max_iterations, initial_temperature, num_threads)
#print("Optimized solution:", optimized_solution)

