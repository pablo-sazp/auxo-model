## Sample the model given in the arguments under specific growth constraints
import os

import pandas as pd
import cobra
from cobra.sampling import sample
import pycomo

import logging
import argparse
import time
import datetime

## Configure logger and logging file
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s")

logger = logging.getLogger(__name__)
date_str = datetime.datetime.now().strftime("%Y-%m-%d")
fh = logging.FileHandler(f'results/sampling-{date_str}.log')
fh.setLevel(logging.DEBUG)
logger.addHandler(fh)

def main(model_path:str, sample_number:int, processes:int):
    # Load model
    com_model_obj = pycomo.CommunityModel.load(model_path)
    model = com_model_obj.model

    # Removing blocked reactions to reduce the model
    # blocked_rxns = cobra.flux_analysis.find_blocked_reactions(model,
    #                                                           open_exchanges=True)
    # model.remove_reactions(blocked_rxns)
    # logger.info(f"Removed {len(blocked_rxns)} blocked reactions when reducing the model")
    # blocked_rxns_list = {"blocked_reactions":[rxn.id for rxn in blocked_rxns]}
    
    # Check that the model can still grow before sampling
    objective_value = model.slim_optimize()
    if objective_value == 0.0 or np.isnan(objective_value):
        raise ValueError("Model does not grow after removing blocked reactions")
    # else:
    #     logger.info(f"Max growth rate after model reduction: {objective_value} h^-1")
    
    # Sample
    logger.info(f"Starting sampling process for n={sample_number}")
    sample_results = sample(model=model,
           n=sample_number,
           method='chrr',
           processes=processes)

    return sample_results

if __name__=="__main__":
    start_cpu = time.process_time()
    start_wall = time.perf_counter()

    parser = argparse.ArgumentParser()
    
    _ = parser.add_argument(
        "--model",
        type=str,
        required=False,
        default="./models/community-models/cyano-auxo_aaconstr.sbml"
    )
    _ = parser.add_argument(
        "--sample-number",
        type=int,
        required=False,
        default=10000
    )
    _ = parser.add_argument(
        "--processes",
        type=int,
        required=False,
        default=15
    )
    
    args = parser.parse_args()
    results = main(model_path=args.model,
                   sample_number=args.sample_number,
                   processes=args.processes)

    os.makedirs("./results/flux_sampling", exist_ok=True)
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    results.to_csv(f"./results/flux_sampling/sampling_{date_str}.csv")

    end_cpu = time.process_time()
    end_wall = time.perf_counter()
    logger.info(f"CPU Time: {round((end_cpu - start_cpu)/3600, 4)} hours")
    logger.info(f"Wall Time: {round((end_wall - start_wall)/3600, 4)} hours")
