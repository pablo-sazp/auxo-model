## Sample the model given in the arguments under specific growth constraints
import os
import numpy as np
import pandas as pd
from cobra.sampling import HopsySampler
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

# Scientific notation parser for argument call
def str_to_int(val: str) -> int:
    """Parse integer strings including scientific notation (e.g. '1e6')."""
    return int(float(val))

def main(model_path:str, chain_number:int, samples_per_chain:int, thinning:int, mu_c: float):
    # Load model
    com_model_obj = pycomo.CommunityModel.load(model_path)
    model = com_model_obj.model
    logger.info(f"Loaded model at {model_path} for sampling")

    # Free the community composition space
    com_model_obj.convert_to_fixed_growth_rate()
    com_model_obj.apply_fixed_growth_rate(mu_c)

    # Initialize sampler
    logger.info("Initializing sampler")
    sampler = HopsySampler(
        model=model,
        thinning=thinning,
        processes=chain_number,
        rounding=True          # Rounding consumes a very large amount of memory on community models
    )

    # Sample n samples_per_chain for each chain
    total_sample_number = chain_number*samples_per_chain
    logger.info(f"Starting sampling process for {chain_number} chains with n={samples_per_chain} each (thinning: {thinning})")
    
    sample_results = sampler.sample(n = total_sample_number)
    sample_results_with_chain_id = sample_results.assign(chain_id=np.repeat(np.arange(sampler.processes), samples_per_chain))

    # Validate feasibility of results
    validation_mask = sampler.validate(sample_results) == "v"
    sample_valid = sample_results_with_chain_id[validation_mask]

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
        default=4
    )
    _ = parser.add_argument(
        "--samples-per-chain",
        type=int,
        required=False,
        default=3000
    )
    _ = parser.add_argument(
        "--thinning",
        type=str_to_int,
        required=False,
        default=int(1e3)
    )
    _ = parser.add_argument(
        "--growth-rate",
        type=float,
        required=True
    )
    
    args = parser.parse_args()
    
    # Initialize directories and logger
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    model_name = Path(args.model).stem
    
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
                                  thinning=args.thinning,
                                  mu_c=args.growth_rate)
    
    # Write results
    logger.info(f"All samples done. Writing results to {output_dir}")
    results.to_csv(os.path.join(output_dir, "results.csv.gz"), compression="gzip", index=False) # Compressed, they are pretty large (> 5 GB)
    if results_valid is not None:
        results_valid.to_csv(os.path.join(output_dir, "valid_results.csv.gz"), compression="gzip", index=False)
    
    # Finalize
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
