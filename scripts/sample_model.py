## Sample the model given in the arguments under specific growth constraints
import os
import re
import numpy as np
import pandas as pd
import cobra
from cobra.sampling import HopsySampler
import pycomo

import logging
import argparse
import time
import datetime
from pathlib import Path

## Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
    

def main(model_path:str, chain_number:int, samples_per_chain:int, thinning:int):
    # Load model
    com_model_obj = pycomo.CommunityModel.load(model_path)
    model = com_model_obj.model
    logger.info(f"Loaded model at {model_path} for sampling")

    # Free the community composition space
    com_model_obj.convert_to_fixed_growth_rate()
    com_biomass_reaction = model.reactions.get_by_id('community_biomass')
    com_biomass_reaction.bounds = (0.0, 100.0)
    
    # Initialize sampler
    logger.info("Initializing sampler")
    sampler = HopsySampler(
        model=model,
        thinning=thinning,
        processes=chain_number,
        rounding=True
    )

    # Sample n samples_per_chain for each chain
    total_sample_number = chain_number*samples_per_chain
    logger.info(f"Starting sampling process for {chain_number} chains with n={samples_per_chain} each (thinning: {thinning})")
    
    
    sample_results = sampler.sample(n = total_sample_number)
    sample_results_with_chain_id = sample_results.assign(chain_id=np.repeat(np.arange(sampler.processes), samples_per_chain))

    # Validate feasibility of results
    sample_valid = sample_results_with_chain_id[sampler.validate(sample_results) == "v"] #Count how many samples are valid
    if len(sample_valid) < total_sample_number:
        logger.warning(f"Not all samples are numerically valid, valid datapoints can be found in valid_results.csv")
        return sample_results_with_chain_id, sample_valid

    return sample_results_with_chain_id, None

if __name__=="__main__":
    start_cpu = time.process_time()
    start_wall = time.perf_counter()

    parser = argparse.ArgumentParser()
    
    _ = parser.add_argument(
        "--model",
        type=str,
        required=True
    )
    _ = parser.add_argument(
        "--chain-number",
        type=int,
        required=False,
        default=5
    )
    _ = parser.add_argument(
        "--samples-per-chain",
        type=int,
        required=False,
        default=5000
    )
    _ = parser.add_argument(
        "--thinning",
        type=int,
        required=False,
        default=100
    )
    
    args = parser.parse_args()
    
    # Initialize directories and logger
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    model_name = Path(args.model).stem
    # model_name = re.match(re.compile(r'.*?\/([a-zA-Z0-9]+)(?:.sbml)$'), args.model).group(1)
    
    os.makedirs("./results/flux_sampling", exist_ok=True)
    output_dir = f"./results/flux_sampling/{date_str}_{model_name}"
    os.makedirs(output_dir)

    # Logger file handler
    fh = logging.FileHandler(os.path.join(output_dir, "sampling.log"))
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)

    # Run sampling
    results, results_valid = main(model_path=args.model,
                                  chain_number=args.chain_number,
                                  samples_per_chain=args.samples_per_chain,
                                  thinning=args.thinning)
    

    # Write results
    logger.info(f"Writing results to {output_dir}")
    results.to_csv(os.path.join(output_dir, "results.csv"))
    if results_valid is not None:
        results_valid.to_csv(os.path.join(output_dir, "valid_results.csv"))
    

    end_cpu = time.process_time()
    end_wall = time.perf_counter()
    logger.info(f"CPU Time: {round((end_cpu - start_cpu)/3600, 4)} hours")
    logger.info(f"Wall Time: {round((end_wall - start_wall)/3600, 4)} hours")
