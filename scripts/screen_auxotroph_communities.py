# What is the cyanobacterial auxotrophy that, when supplemented with a yeast strain, allows for the highest possible yeast ratio?
# Is the optimal community composition limited by the auxotrophy metabolite secretion/uptake rate?

# --------------------------------- Procedure ------------------------------------
# 1. Get metabolite to try auxotrophy complementation on
## From pd.DataFrame
# 2. Knock out pathway in cyanobacteria
# 3. Allow secretion in yeast
# 4. Build community model (Saved in models/community-models/auxo-communities/)
# 5. Scan the community composition - max. community growth rate + lipid composition in saccharomyces
# 6. Get max growth rate
# 7. Save results as csv
# --------------------------------------------------------------------------------

import os
import re
import time
import datetime
import math
import pandas as pd
import logging
import json
from concurrent.futures import ProcessPoolExecutor

import cobra
from cobra.core.model import Model, Reaction
from cobra.io import read_sbml_model
import pycomo

from auxomodel.build_community_model import make_c_y_community # Community model builder function
from auxomodel.analyze_community_model import map_composition_growth_space, get_lipid_abundances # Analysis pipeline is here

# Init logger
logger = logging.getLogger("SCREENING")

def test_model_growth(model: Model, comparison_growth_rate: float|None = None) -> bool:
    """Checks if a single species model can grow.
    If comparison_growth_rate is provided, checks that the model grows at least at the provided growth rate within model tolerance."""

    growth_rate = model.slim_optimize(error_value=float("nan"))
    if math.isnan(growth_rate):
        return False

    # Check if growth rate is equal or higher to that provided
    # Intended for checking that knockouts grow at least as much as WT
    tolerance = model.tolerance
    if comparison_growth_rate is not None:
        difference = abs(growth_rate  - comparison_growth_rate)
        return difference <= tolerance or growth_rate > comparison_growth_rate

    # Check that growth rate is not 0
    else:
        return growth_rate > tolerance

    
def find_cyano_knockout_reaction(metabolite_id: str, model: Model) -> list[Reaction]:
    """Given a specific metabolite, find reactions that can be knocked out to create an auxotroph.
    Metabolite id given should be for the cytosolic species"""
    metabolite = model.metabolites.get_by_id(metabolite_id)
    wt_growth_rate = model.slim_optimize()

    ## Find the metabolite exchange reaction in the extracellular compartment
    metabolite_e_id = metabolite.id[:-1] + "e"
    metabolite_e = model.metabolites.get_by_id(metabolite_e_id)
    
    exchange_reaction = next(rxn for rxn in metabolite_e.reactions if rxn.compartments == {'e'})

    target_rxns = {rxn for rxn in metabolite.reactions if len(rxn.compartments)==1} # No transport reactions
    # Also try reactions one metabolite away - but not the metabolites in blacklist_met
    blacklist_met = ['atp', 'adp', 'nad', 'nadh', 'h_', 'h2o', 'co2']
    extended_rxns = set()
    for rxn in target_rxns:
        for met in rxn.metabolites:
            if not any(x in met.id for x in blacklist_met): # Metabolite not in blacklist_met
                extended_rxns.update(
                    r for r in met.reactions if len(r.compartments) == 1
                )
    target_rxns.update(extended_rxns)
  
    # Find potential KOs
    potential_ko_rxn = []
    for rxn in target_rxns:
        with model:
            # Block reaction
            rxn.knock_out()
            # Model should not grow under default constraints with the KO
            if test_model_growth(model):
                continue
            # Model should be able to grow when supplemented (at least at 75% of WT)
            exchange_reaction.lower_bound = -1000.0
            if test_model_growth(model, wt_growth_rate):
                # It has passed both checks, the reaction is good for a KO
                potential_ko_rxn.append(rxn)

    return potential_ko_rxn


def create_auxo_community(cyano_model_path: str, yeast_model_path: str, auxo_metabolite: str) -> tuple[pycomo.CommunityModel | None, dict[str, str]]:
    """
    Builds an auxo-model for the metabolite provided.
    """
    # Load initial models (with limited secretion)
    logger.info(f"Loading single-species models for building {auxo_metabolite} auxo-community")
    cyano_model = read_sbml_model(cyano_model_path)
    yeast_model = read_sbml_model(yeast_model_path)

    # Get the correct id for the metabolite in cyanobacteria
    auxo_metabolite_id = auxo_metabolite + '_c'
    try:
        cyano_met = cyano_model.metabolites.get_by_id(auxo_metabolite_id)
    except KeyError:
        logger.error(f"No cyano metabolite found for {auxo_metabolite}")
        return None, None
    
    # Get the KO reaction to make the cyanobacteria auxotrophic
    ko_rxn = find_cyano_knockout_reaction(auxo_metabolite_id, cyano_model)
    if len(ko_rxn) == 0:
        logger.warning(f"No cyanobacterial mutation possible for {auxo_metabolite} auxotrophy. Skipping")
        return None, None
    ##  Knock it out, only one is needed (first one provided)
    ko_rxn[0].knock_out()

    # Make the yeast model able to secrete that metabolite
    ## Find equivalent yeast metabolite from formula CHEBI ID in cyano
    chebi_id = cyano_met.annotation.get('chebi')
    target_chebi = set(chebi_id) if isinstance(chebi_id, list) else {chebi_id} # Transform into set

    def chebi_matches(met):
        chebi_annotation = met.annotation.get('chebi')
        if isinstance(chebi_annotation, list):
            return not target_chebi.isdisjoint(chebi_annotation) # At least one chebi id matches
        if isinstance(chebi_annotation, str):
            return chebi_annotation in target_chebi
        return False
    
    yeast_met = next(
        (met for met in yeast_model.metabolites if met.compartment == 'c' and chebi_matches(met)),
        None
    )
    ## Test that it exists
    if yeast_met is None:
        logger.error(f"No equivalent yeast metabolite found for {auxo_metabolite}")
        return None, None
    
    ## Get transfer reaction
    yeast_rxn = next((rxn for rxn in yeast_met.reactions if rxn.compartments == {'c', 'e'}), None)
    ## Test that it exists
    if yeast_rxn is None:
        logger.error(f"No equivalent yeast transfer reaction found for {auxo_metabolite}")
        return None, None

    ## Allow the yeast model to secrete yeast_met
    yeast_met_coefficient = yeast_rxn.metabolites.get(yeast_met)
    if yeast_met_coefficient > 0: # Cytosolic species is on the right hand side
        yeast_rxn.lower_bound = -1000.0
    else:
        yeast_rxn.upper_bound = 1000.0
        
    
    # Build community model
    logger.info(f"Mutations needed for {auxo_metabolite} auxotrophy succesful. Building community model")
    auxo_community = make_c_y_community(cyano_model, yeast_model,
                                        model_name=f"Auxotrophic_community_for_{auxo_metabolite}")
    # Save it
    yeast_tax_id = yeast_model.annotation.get('taxonomy')

    model_dir = f"./models/community-models/auxo-communities/yeast-{yeast_tax_id}/" # Depending on the yeast used, it will be saved on a different dir
    os.makedirs(model_dir, exist_ok=True)
    auxo_community.save(os.path.join(model_dir, f"{auxo_metabolite}_auxocommunity.sbml"))
    logger.info(f"{auxo_metabolite} auxo-community built, saved in {model_dir}.")

    build_data = {
        "cyano_ko_reaction": ko_rxn[0].id,
        "yeast_oe_reaction": yeast_rxn.id,
        "cyano_metabolite_id": cyano_met.id,
        "yeast_metabolite_id": yeast_met.id
    }

    return auxo_community, build_data

    
def analyze_auxo_community(auxo_community: pycomo.CommunityModel) -> None | dict[str, pd.DataFrame | float]:
    """
    Tests growth rates and composition on an auxo-community
    """
    # Test that it has a feasible solution under very lenient constraints
    auxo_model = auxo_community.model
    sol = auxo_model.slim_optimize(error_value=float("nan"))
    if math.isnan(sol):
        logger.warning(f"Auxo-model has infeasible solution at 0 growth rate")
        return None

    # Find maximum community growth rate
    opt_growth = auxo_community.max_growth_rate(return_abundances=True)
    max_growth_rate = opt_growth.loc[opt_growth['reaction_id'] == 'community_biomass', 'max_flux'].item()
    
    logger.info(f"Maximum community growth rate: {max_growth_rate}")

    # Map species ratios - max growth
    composition_results = map_composition_growth_space(auxo_community, num_datapoints=100)

    # Return all data
    logger.info("Growth analysis done")
    results = {
        "max_growth_rate": max_growth_rate,
        "optimal_growth": opt_growth.to_dict(orient='records'), # Will be saved in the metadata JSON
        "composition_growth_scanning": composition_results
    }
    return results


def main(auxo_metabolite: str):
    """
    Wrapper, calls necessary functions in sequence for a single auxotrophy metabolite.
    Returns tuple with three elements -> metadata, growth_data, lipid_data
    """

    # Configure logger
    ## Delete prior handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    ## Add new handler for this process
    logger.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    formatter = logging.Formatter(f"%(asctime)s - %(levelname)s - [{auxo_metabolite}] - %(message)s")
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logger.propagate = False

    ## File handler
    log_dir = "./logs/screening"
    os.makedirs(log_dir, exist_ok=True)

    file_handler = logging.FileHandler(
        filename=os.path.join(log_dir, f"{auxo_metabolite}.log"),
        mode="w",  # Use 'w' to overwrite on re-run, or 'a' to append
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
        
    # Models to be used as a base for doing knockouts / overexpression
    default_cyano_model = "./models/iJN678/iJN678_SUCR-LimitedSecretion.sbml"
    default_yeast_model = "./models/yeast-models/sucrose_uptake-LimitedSecretion.sbml"

    # Fallback results for error
    default_results = {
        "auxotrophy_metabolite": auxo_metabolite,
        "community_model_data": {},
        "max_model_growth_rate": None,
        "status": "failed"
    }

    # Try the whole block. In case an error happens, just stop the analysis for this metabolite
    try:
        # Build community model
        auxo_community, build_data = create_auxo_community(cyano_model_path=default_cyano_model,
                                                           yeast_model_path=default_yeast_model,
                                                           auxo_metabolite=auxo_metabolite)

        if auxo_community is None:
            # Community model could not be built from some reason (in log)
            default_results["status"] = "community_build_failed"
            return default_results, None, None
        
        # Analyze it
        growth_results = analyze_auxo_community(auxo_community)
        growth_data = growth_results or {} # Empty if no growth, used to return None with .get()
        
        # Wrap all returns
        results = {
            "auxotrophy_metabolite": auxo_metabolite,
            "community_model_data": build_data,
            "max_model_growth_rate": growth_data.get('max_growth_rate'), # None if no growth
            "optimal_growth": growth_data.get("optimal_growth") # Same
        }
        
        # Get also lipid composition if there is growth
        growth_rate = results.get('max_model_growth_rate')
        if growth_rate is not None and growth_rate > 1e-7:
            logger.info("Calculating lipid composition in yeast species")
            try:
                # Set community to max growth rate
                auxo_community.apply_fixed_growth_rate(growth_rate)

                # Get lipid composition at optimum
                lipid_results = get_lipid_abundances(auxo_community, processes = 5) # processes should be limited as several are running in parallel
                logger.info("Lipid analysis done")
            
                return results, growth_data.get('composition_growth_scanning'), lipid_results
            except Exception as e:
                # Sometimes lipid analysis fails in community models
                logger.error(f"Error during lipid analysis: {e}", exc_info=True)
                results['status'] = "Lipid analysis failed"
                return results, growth_data.get('composition_growth_scanning'), None

        return results, growth_data.get('composition_growth_scanning'), None

    except Exception as e:
        # Any kind of uncatched error during model building / growth scanning
        logger.error(f"Error in worker process for {auxo_metabolite}: {e}", exc_info=True)
        default_results["status"] = f"error: {str(e)}"
        return default_results, None, None
    

if __name__ == "__main__":
    start_cpu = time.process_time()
    start_wall = time.perf_counter()

    # Build output directory
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    os.makedirs("./results/screening_auxo_communities", exist_ok=True)
    output_dir = f"./results/screening_auxo_communities/{date_str}"
    os.makedirs(os.path.join(output_dir, "growth_scanning"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "lipid_composition"), exist_ok=True)

    # Read list of metabolites to scan
    metabolites = pd.read_csv("./data/cross_feeding_metabolites_in_community_curated.csv")['metabolite_id'].to_list()

    # Run parallel process for each metabolite to scan
    with ProcessPoolExecutor(max_workers=6) as executor:
        raw_results = list(executor.map(main, metabolites))

    # Unpack results into a nicer data format
    model_data, growth_scanning, lipid_composition = zip(*raw_results)
    model_data = list(model_data)
    growth_scanning = list(growth_scanning)
    lipid_composition = list(lipid_composition)

    # Write model data 
    with open(f"{output_dir}/model_data.json", "w",encoding='utf-8') as f:
        json.dump(model_data, f, indent=4)

    # Write growth scanning
    for data_frame, metadata in zip(growth_scanning, model_data):
        if isinstance(data_frame, pd.DataFrame):
            data_frame.to_csv(os.path.join(output_dir, "growth_scanning",
                                           f"{metadata.get('auxotrophy_metabolite')}.csv"),
                              index=False)
        else:                   # No growth
            continue

    # Write lipid composition
    for data_frame, metadata in zip(lipid_composition, model_data):
        if isinstance(data_frame, pd.DataFrame):
            data_frame.to_csv(os.path.join(output_dir, "lipid_composition",
                                           f"{metadata.get('auxotrophy_metabolite')}.csv"),
                              index=False)
        else:                   # No growth -> Lipids not analyzed
            continue
    
    # Time
    end_cpu = time.process_time()
    end_wall = time.perf_counter()
    print(f"CPU Time: {round((end_cpu - start_cpu)/3600, 4)} hours")
    print(f"Wall Time: {round((end_wall - start_wall)/3600, 4)} hours")
    
