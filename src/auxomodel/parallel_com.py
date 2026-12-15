# Just some functions for a one-off parallel analysis of communities
import itertools
import pycomo
import cobra
import pandas as pd
import numpy as np
import re


BG11_medium = {
        "EX_co2_medium"              : 1000.0, ## Not constrained for now
        "EX___iJN678__photon_medium" : 100.0,  ## Photon exchange (corresponds to maximum irradiation of 24 to 39 µE m-2.s-1 | photosynthesis yields of 6% or 4.6% respectively)
        "EX_o2_medium"               : 1000.0, ## Culture is not anaerobic
        "EX_h2o_medium"              : 1000.0,
        "EX_h_medium"                : 1000.0,
        # The rest of the exchanges are from the BG-11 media composition
        "EX_na1_medium"              : 1000.0,
        "EX_no3_medium"              : 1000.0,
        "EX_k_medium"                : 1000.0,
        "EX_so4_medium"              : 1000.0,
        "EX_ca2_medium"              : 1000.0,
        #"EX_cit_medium"             : 1000.0, ## If citrate is present, it is the only form of carbon used
        #"EX_h2co3_medium"           : 1000.0, ## Same for carbonate
        "EX_fe3_medium"              : 1000.0,
        "EX_nh4_medium"              : 1000.0,
        "EX_zn2_medium"              : 1000.0,
        "EX_cobalt2_medium"          : 1000.0,
        "EX_mn2_medium"              : 1000.0,
        "EX_cu2_medium"              : 1000.0,
        "EX_mobd_medium"             : 1000.0,
        "EX_pi_medium"               : 1000.0,
        # Not explicitly stated but needed for auxotrophy
        "EX_mg2_medium"              : 1000.0,
        "EX_zn2_medium"              : 1000.0,
        "EX_fe2_medium"              : 1000.0,
        "dtrp_EX_rdmbzi_dtrp_c"      : 1000.0,
        "dleu_EX_rdmbzi_dleu_c"      : 1000.0,
  }

def adapt_medium_prefixes(
        medium: dict[str, float],
        trp_prefix: str,
        leu_prefix: str) -> dict[str, float]:
    replacements = {
        "dtrp": trp_prefix,
        "dleu": leu_prefix,
    }
    pattern = re.compile("|".join(map(re.escape, replacements)))
    return {
        pattern.sub(lambda match: replacements[match.group(0)], key): value
        for key, value in medium.items()
    }

def make_community(Model1: cobra.Model, Model2: cobra.Model, names: list[str], community_name: str) -> pycomo.CommunityModel:
    if len(names)!=2: raise ValueError
    community = pycomo.CommunityModel(
                    [
                        pycomo.SingleOrganismModel(Model1, names[0]),
                        pycomo.SingleOrganismModel(Model2, names[1])
                    ],
                    community_name
)
    ## Apply medium and other constraints
    community.medium = adapt_medium_prefixes(BG11_medium, names[0], names[1])
    community.apply_medium()
    community.model.reactions.EX_pyr_medium.upper_bound = 0.00
    community.model.reactions.EX_cit_medium.upper_bound = 0.00
    community.model.reactions.EX_ac_medium.upper_bound = 0.00
    community.model.reactions.EX_succ_medium.upper_bound = 0.00
    community.model.reactions.EX_fum_medium.upper_bound = 0.00
    community.model.reactions.EX_akg_medium.upper_bound = 0.00
    community.model.reactions.EX_mal__L_medium.upper_bound = 0.00

    return(community)

from auxomodel.analyze_community_model import run_subset_pfba



# At every community compostion, perform an pfba on exchanged compounds (minimum exchanged flux)
def composition_exchange_pfba(model: pycomo.CommunityModel, names: list[str], n_points = 20):
    
    exchanges = [f'{names[0]}_TF_ala__L_{names[0]}_e', f'{names[1]}_TF_ala__L_{names[1]}_e',
                 f'{names[0]}_TF_leu__L_{names[0]}_e', f'{names[1]}_TF_leu__L_{names[1]}_e',
                 f'{names[0]}_TF_val__L_{names[0]}_e', f'{names[1]}_TF_val__L_{names[1]}_e',
                 f'{names[0]}_TF_trp__L_{names[0]}_e', f'{names[1]}_TF_trp__L_{names[1]}_e',
                 f'{names[0]}_TF_phe__L_{names[0]}_e', f'{names[1]}_TF_phe__L_{names[1]}_e',
                 f'{names[0]}_TF_tyr__L_{names[0]}_e', f'{names[1]}_TF_tyr__L_{names[1]}_e'] 
    
    rows = []
    model.convert_to_fixed_abundance()
    #exchanges = [r.id for r in model.transfer_reactions]
    for f in np.linspace(0.001, 0.999, n_points): # Avoids single species community (no exchange)
        model.apply_fixed_abundance({names[0]: f, names[1]: 1-f})
        # Run analysis
        # fva_sol = model.run_fva(fraction_of_optimum = 1.0,
        #                         loopless = True,
        #                         only_exchange_reactions=True)
        exch_pfba_sol = run_subset_pfba(model,
                                        reaction_ids = exchanges) # Minimizes total flux across exchanges
        rows.append({
            "species1_abundance" : f,
            "species2_abundance" : 1-f,
            "max_growth"     : model.model.slim_optimize(),
            #"fva"            : fva_sol,
            "exchange_pfba"  : exch_pfba_sol,
        })
        # Also test exactly 0.989% TrpF
    f = 0.989
    model.apply_fixed_abundance({names[0]: f, names[1]: 1-f})
    exch_pfba_sol = run_subset_pfba(model,
                                    reaction_ids = exchanges) # Minimizes total flux across 
    rows.append({
        "species1_abundance" : f,
        "species2_abundance" : 1-f,
        "max_growth"     : model.model.slim_optimize(),
        #"fva"            : fva_sol,
        "exchange_pfba"  : exch_pfba_sol,
    })

    relevant_metabolites = ['trp', 'leu',
                            'ala', 'val',
                            'phe', 'tyr']

    # Filter dataframe
    joint_results = pd.DataFrame()
    for point in rows:
        # Adjust pfba results
        pfba_results = point['exchange_pfba'].to_frame()

        pfba_fluxes = pfba_results.reset_index(names = "reaction_id")
        pfba_fluxes = pfba_fluxes[pfba_fluxes.reaction_id.str.match(r'([a-z]+)_TF_.*')]
        pfba_fluxes['species'] = pfba_fluxes.reaction_id.str.extract(r'(d[a-z]{3})')
        pfba_fluxes['metabolite'] = pfba_fluxes.reaction_id.str.extract(r'TF_([a-zA-Z\d_]+)(?:__L)_(?:d[a-z]{3})')
        # Get only relevant mets
        pfba_fluxes = pfba_fluxes[pfba_fluxes['metabolite'].isin(relevant_metabolites)]
        pfba_fluxes['metabolite'] = pfba_fluxes['metabolite'].str.capitalize()
        # Add metadata
        pfba_fluxes['species1_abundance'] = point['species1_abundance']
        pfba_fluxes['species2_abundance'] = point['species2_abundance']
        pfba_fluxes['max_growth'] = point['max_growth']
        pfba_fluxes['objective_value'] = point['exchange_pfba'].objective_value # Sum of all fluxes

        # Scale fluxes to per strain
        pfba_fluxes['scaled_fluxes'] = np.where(pfba_fluxes.species == names[0],
                                                pfba_fluxes.fluxes / pfba_fluxes['species1_abundance'],
                                                pfba_fluxes.fluxes / pfba_fluxes['species2_abundance'])
        # Join all data
        joint_results = pd.concat([joint_results, pfba_fluxes])
        
    return joint_results



## Actual parallel execution functions
from auxomodel.modify_model import find_cyano_knockout_reaction
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

_worker_model = None
_worker_pattern = None

def _init_worker(model_path, pattern):
    """Load shared read-only objects once per worker process."""
    global _worker_model, _worker_pattern
    _worker_model = cobra.io.read_sbml_model(model_path)
    _worker_pattern = pattern


def _analyze_pair(pair):
    member1, member2 = pair

    # Find auxotrophy mutations
    ko1 = find_cyano_knockout_reaction(member1, _worker_model)
    ko2 = find_cyano_knockout_reaction(member2, _worker_model)

    # Make single-organism models
    model1 = _worker_model.copy()
    model1.reactions.get_by_id(ko1[0].id).knock_out()
    model2 = _worker_model.copy()
    model2.reactions.get_by_id(ko2[0].id).knock_out()

    # Make community
    names = [
        f"d{_worker_pattern.match(member1).group(1)}",
        f"d{_worker_pattern.match(member2).group(1)}",
    ]
    community_name = f"Δ{names[0][1:].capitalize()}_Δ{names[1][1:].capitalize()}"
    community = make_community(model1, model2, names, community_name)

    # Run pFBA
    pfba = composition_exchange_pfba(community, names, n_points=124)
    pfba["community"] = community_name
    return pfba
