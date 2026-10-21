## This scripts checks maximum biomass growth on discrete points of the cross_feeding metabolite flux scale given by an fva for a specific fraction of the optimal growth rate

# Get transfer reactions involved in crossfeeding
# Get its max / lower bounds from fva
# Test max biomass when constraining those reactions at e.g. 100 regularly spaced fluxes between max and min.

import os
import re
import numpy as np
import pandas as pd
import cobra
import pycomo
import datetime
import time

import itertools
import multiprocessing

# Script setup
import logging
import argparse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    # handlers=[
    #     logging.FileHandler("results/log/exchange_knockout.log"),
    #     logging.StreamHandler()
    # ]
)
logger = logging.getLogger(__name__)

def run_constrain_and_optimize(model_path: str, reaction_id: str, bounds: tuple[float, float], stepsize:int):
    """Iteratively constrains a reaction in com_model_obj and maximizes community growth rate for given flux on reaction
    Reads the model from path in order to not overwrite reaction bounds on 
    """
    # Load the model from file
    com_model_obj = pycomo.CommunityModel.load(model_path)
    logger.info(f"Loaded model for {reaction_id} constraint scanning")
    
    reaction_of_interest = com_model_obj.model.reactions.get_by_id(reaction_id)

    results = []
    tested_fluxes = np.append(np.linspace(bounds[0], bounds[1], stepsize), 0.0) # Also try 0 flux
    for flux in tested_fluxes:
        # Force reaction at flux under study
        com_model_obj.change_reaction_bounds(reaction_of_interest,
                                         lower_bound=flux,
                                         upper_bound=flux)
        
        objective_value = com_model_obj.model.slim_optimize()
        results.append({
            "reaction": reaction_id,
            "flux": flux,
            "growth": objective_value
        })

    logger.info(f"Processed all optimization steps for {reaction_id}")

    return results

    

def pre_process_data(com_model_obj: pycomo.CommunityModel, fva_fraction_of_optimum: float):
    """Extracts fva bounds for transfer metabolites"""
    com_model = com_model_obj.model

    # Get bounds for analysis - performing the pycomo fva for crossfeeding metabolites
    logger.info(f"Performing initial fva at {fva_fraction_of_optimum} of optimum growth rate")
    cross_feed_fva = com_model_obj.cross_feeding_metabolites_from_fva(
        fraction_of_optimum=fva_fraction_of_optimum,
        loopless=True,
        composition_agnostic=True
    )
    cross_feeding_metabolites = cross_feed_fva[cross_feed_fva['cross_feeding']] # Evaluate only metabolites which crossfeed
    cross_feeding_metabolites.loc[:,'reactions'] = cross_feeding_metabolites['metabolite_id'].map( # Map transfer reactions for every relevant medium metabolite
        lambda met:
        [rxn.id for rxn in com_model.metabolites.get_by_id(met).reactions if rxn in com_model_obj.transfer_reactions]
    )

    # Join min and max fluxes into a tuple
    cross_feeding_df_clean = cross_feeding_metabolites[['metabolite_id', 'metabolite_name', 'reactions']]
    cross_feeding_df_clean.loc[:, 'sp1_bounds'] = list(zip( # Low and upper bounds for species 1
        cross_feeding_metabolites.iloc[:, 3],
        cross_feeding_metabolites.iloc[:, 4]))
    cross_feeding_df_clean.loc[:, 'sp2_bounds'] = list(zip( # Lower and upper bounds for species 2
        cross_feeding_metabolites.iloc[:, 5],
        cross_feeding_metabolites.iloc[:, 6]))
    
    return cross_feeding_df_clean

    

def main(model_path:str, fva_fraction_of_optimum: float, stepsize: int):
    # Load model
    logger.info("Loading model for data preprocessing")
    com_model_obj = pycomo.CommunityModel.load(model_path)
    
    cross_feeding_metabolites = pre_process_data(com_model_obj, fva_fraction_of_optimum)
    logger.info(f"Data prepared for scanning exchange bound on {cross_feeding_metabolites.shape[0]} metabolite transfer reactions")

    # Extract function arguments from dataframe into an iterable of tuples for paralell execution
    function_arguments_sp1 = zip(
        itertools.repeat(model_path),
        cross_feeding_metabolites['reactions'].map(lambda x: x[0]), # Reactions in species 1
        cross_feeding_metabolites['sp1_bounds'],
        itertools.repeat(stepsize)
    )
    function_arguments_sp2 = zip(
        itertools.repeat(model_path),
        cross_feeding_metabolites['reactions'].map(lambda x: x[1]), # Reactions in species 2
        cross_feeding_metabolites['sp2_bounds'],
        itertools.repeat(stepsize)
    )

    function_arguments = itertools.chain(function_arguments_sp1, function_arguments_sp2)
    # One independent worker for every metabolite
    with multiprocessing.Pool() as pool:
        results = list(pool.starmap(run_constrain_and_optimize, function_arguments))

    # Results are returned as a pandas dataframe
    return pd.DataFrame(list(itertools.chain.from_iterable(results)))
   

if __name__=="__main__":
    #start_cpu = time.process_time()
    start_wall = time.perf_counter()
    
    parser = argparse.ArgumentParser()

    _ = parser.add_argument(
        "--model",
        type=str,
        required=True
    )
    _ = parser.add_argument(
        "--fva-fraction-of-optimum",
        type=float,
        required=False,
        default=0.
    )
    _ = parser.add_argument(
        "--stepsize",
        type=int,
        required=False,
        default=200
    )

    args = parser.parse_args()
    result = main(args.model, args.fva_fraction_of_optimum, args.stepsize)

    #end_cpu = time.process_time()
    end_wall = time.perf_counter()
    
    logger.info(f"Wall Time: {round((end_wall - start_wall)/60, 4)} minutes")

    os.makedirs("./results/exchange_scanning", exist_ok=True)
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    model_name = re.match(re.compile(r'.*?\/([a-zA-z0-9]+)(?:.sbml)$'), args.model).group(1)
    result.to_csv(f"./results/exchange_scanning/{date_str}_{model_name}.csv")
