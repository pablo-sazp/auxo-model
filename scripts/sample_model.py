## Sample the model given in the arguments under specific growth constraints
import os
import re
import numpy as np
import pandas as pd
import cobra
from cobra.sampling import OptGPSampler
import pycomo

import logging
import argparse
import time
import datetime
from pathlib import Path
import json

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
    
    total_sample_number = chain_number*samples_per_chain
    logger.info(f"Starting sampling process for {chain_number} chains with n={samples_per_chain} each (thinning: {thinning})")
    
    all_chain_results = []
    all_valid_results = []

    # One independent run for each chain
    for chain_id in range(chain_number):
        # Initialize sampler
        logger.info(f"Initializing sampler for chain {chain_id}")
        sampler = OptGPSampler(
            model=model,
            thinning=thinning,
            processes=15,       # Uses almost all CPU cores, should be changed in a different computer
        )                       # Default seed settings use init timestamp at seed, ensuring different seeds for different chains

        # Draw samples for this specific chain
        logger.info(f"Sampling chain {chain_id}")
        chain_samples = sampler.sample(n=samples_per_chain)
        # Validate feasibility before adding metadata columns (so reaction IDs match)
        is_valid = sampler.validate(chain_samples) == "v"
        valid_chain_samples = chain_samples[is_valid].copy()
        # Assign chain id
        chain_samples = chain_samples.assign(chain_id=chain_id)
        valid_chain_samples = valid_chain_samples.assign(chain_id=chain_id)

        all_chain_results.append(chain_samples)
        all_valid_results.append(valid_chain_samples)

    # Convert results into a dataframe
    results_df = pd.concat(all_chain_results, ignore_index=True)
    valid_df = pd.concat(all_valid_results, ignore_index=True)
    
    # Validate feasibility of results
    invalid_count = len(results_df) - len(valid_df)
    
    if invalid_count > 0:
        logger.warning(f"Not all samples are numerically valid, valid datapoints can be found in valid_results.csv")
        return all_chain_results, all_valid_results

    return all_chain_results, None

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
        default=4
    )
    _ = parser.add_argument(
        "--samples-per-chain",
        type=int,
        required=False,
        default=3000            # 200 samples per CPU core used
    )
    _ = parser.add_argument(
        "--thinning",
        type=int,
        required=False,
        default=1e5
    )
    
    args = parser.parse_args()
    
    # Initialize directories and logger
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    model_name = Path(args.model).stem
    # model_name = re.match(re.compile(r'.*?\/([a-zA-Z0-9]+)(?:.sbml)$'), args.model).group(1)
    
    os.makedirs("./results/flux_sampling", exist_ok=True)
    output_dir = f"./results/flux_sampling/{date_str}_{model_name}_t{args.thinning}"
    os.makedirs(output_dir, exist_ok=True)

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
    logger.info(f"All samples done. Writing results to {output_dir}")
    results.to_csv(os.path.join(output_dir, "results.csv.gz"), compression="gzip") # Compressed, they are pretty large (> 5 GB)
    if results_valid is not None:
        results_valid.to_csv(os.path.join(output_dir, "valid_results.csv.gz"), compression="gzip")
    

    end_cpu = time.process_time()
    end_wall = time.perf_counter()
    logger.info(f"CPU Time: {round((end_cpu - start_cpu)/3600, 4)} hours")
    logger.info(f"Wall Time: {round((end_wall - start_wall)/3600, 4)} hours")

    # Write run metadata to JSON
    valid_count = len(results_valid) if results_valid is not None else len(results)
    metadata = {
        "model_name": model_name,
        "model_file": str(args.model),
        "run_date": date_str,
        "parameters": {
            "chain_number": args.chain_number,
            "samples_per_chain": args.samples_per_chain,
            "thinning": args.thinning,
            "total_samples_requested_per_chain": args.samples_per_chain * args.thinning
        },
        "results": {
            "total_samples_generated": len(results),
            "valid_samples": valid_count,
            "fraction_valid": round(valid_count / len(results), 4)
        },
        "performance": {
            "cpu_time_hours": round((end_cpu - start_cpu)/3600, 4),
            "wall_time_hours": round((end_wall - start_wall)/3600, 4)
        }
    }
    with open(f"{output_dir}/run_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Run metadata written to {output_dir}/run_metadata.json")
