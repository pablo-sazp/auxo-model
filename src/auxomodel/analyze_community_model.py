import cobra
from cobra.core import Model
import pycomo
import pandas as pd
import numpy as np
import re
from yeastgem import read_yeast_model

def map_composition_growth_space(community_model: pycomo.CommunityModel, num_datapoints: int = 100) -> pd.DataFrame:
    """Maps the composition-growth rate relationship in a two species community model"""
    community_model.convert_to_fixed_abundance()

    community_members = community_model.get_member_names()
    
    # Iterate over the fractions in steps
    rows = []
    for i in np.linspace(0,100,num_datapoints):  # fraction of species 1
        j = 100-i                    # fraction of species 2
      
        abundances = {community_members[0]: i/100., community_members[1]: j/100.}

        # Apply the abundances
        community_model.apply_fixed_abundance(abundances)
      
        # Calculate the optimal growth rate
        solution = community_model.model.optimize()
        growth = 0. if str(solution.status) == "infeasible" or abs(solution.objective_value) < community_model.model.tolerance else solution.objective_value
        rows.append({community_members[0]: i/100., community_members[1]: j/100., "growth": growth})

    growth_df = pd.DataFrame(rows)
    # Returns model to initial state
    community_model.convert_to_fixed_growth_rate()
    community_model.apply_fixed_growth_rate(0.08) # Just to set it at a reasonable number
    
    return growth_df

def find_and_block_zero_flux_reactions(community_model: pycomo.CommunityModel):
    """
    Find reactions that carry zero flux in all possible conditions and set their bounds to 0
    """
    pycomo_rxn_ids = [rxn.id for rxn in community_model.f_reactions] # Dummy pycomo reactions (ub, lb)
    pycomo_rxn_ids.extend(['cyano_fraction_reaction', 'yeast_fraction_reaction', 'community_biomass', 'abundance_reaction', 'f_final'])
    
    all_rxn = {rxn.id for rxn in community_model.model.reactions}
    #exchanges = {rxn.id for rxn in community_model.model.exchanges} # Exchanges are also not to be removed
    metabolic_reactions = list(all_rxn - set(pycomo_rxn_ids))

    community_model.apply_fixed_growth_rate(0.0)
    
    print("Running fva")
    fva_results = community_model.run_fva(
        composition_agnostic=True,
        fraction_of_optimum=0.0,
        loopless=False,
        only_exchange_reactions=False,
        reactions = metabolic_reactions # All "real" reactions
    )

    # Filter reactions for which max and min are under tolerance
    tolerance = community_model.model.tolerance
    zero_cutoff = 1e-12         # Lower than tolerance, but some reactions might really need a flux under tolerance
    
    zero_flux_rxns = fva_results[
        (fva_results["min_flux"].abs() <= zero_cutoff) & 
        (fva_results["max_flux"].abs() <= zero_cutoff)
    ].index.tolist()

    print(f"Found {len(zero_flux_rxns)} blocked reactions for given medium.")

    for rxn_id in zero_flux_rxns:
        community_model.change_reaction_bounds(rxn_id, lower_bound=0., upper_bound=0.)
    
    print("Changed bounds for blocked reactions")
    community_model.model.repair()

    return zero_flux_rxns

def _extract_slime_rxn_data(model: Model, reaction_id: str) -> tuple[str, str, list[str]]:
    slime_rxn = model.reactions.get_by_id(reaction_id)

    # Classify metabolites involved
    lipid_species = []
    backbone = []
    chains = []
    
    for met, stoich in slime_rxn.metabolites.items():
        met_name_lower = met.name.lower()
        if stoich > 0:          # Lipid components
            if "backbone" in met_name_lower:
                backbone.append(met.name)
            if "chain" in met_name_lower:
                # This only detects the chain, counts are done later from the lipid_species name
                chains.append(met.name)
        else:
            # Stoichiometry < 0 is usually the full lipid
            # Extra conditions to match only the lipid name
            blacklist = ['upper bound', 'H+']
            if not any(met.name in item for item in blacklist):
                lipid_species.append(met.name)

    # Count chains for those species which might have repeated chains (specified in the lipid species name)
    ## From the lipid_species name
    lipid_name = lipid_species[0]
    chain_pattern = re.compile(
        r"^[a-zA-Z0-9-' ]+ ?\(?" # Match molecule name and optional opening paren
        r"(?:C\d+)?"     # Optional single ceramide chain (e.g. C24)
        r"(?:1-(?P<chain1>\d+:\d+))?"    # Optional chain 1
        r"(?:,\s*2-(?P<chain2>\d+:\d+))?" # Optional chain 2
        r"(?:,\s*3-(?P<chain3>\d+:\d+))?" # Optional chain 3
        r"(?:,\s*4-(?P<chain4>\d+:\d+))?" # Optional chain 4
        r"\)?"                  # Optional closing paren,
    )

    match = chain_pattern.search(lipid_name)
    if match:
        # Get hits on named groups (acyl chains)
        matched_groups= {k: v for k, v in match.groupdict().items() if v is not None}
        if matched_groups:
            # Rewrite chain counts based on the lipid_species name
            chains = []
            for k, v in matched_groups.items():
                chains.append('C' + v + ' chain')
                
    # Return all values obtained as a tuple
    return (
        lipid_name,
        backbone[0],
        chains,
    )
                    
            

def get_lipid_abundances(model: pycomo.CommunityModel | Model) -> pd.DataFrame:
    """
    Get potential fluxes for SLIME lipid reactions in yeast-GEM
    Uses pFBA and FVA at 0.99 of optimum.
    """
    if isinstance(model, pycomo.CommunityModel):
        # Community model does not maintain subsystem annotation, fetch SLIME reactions from yeast, but keep fva and pfba solutions from community
        # Load yeast-GEM
        yeast_model = read_yeast_model()
        
        # Fetch yeast lipid reactions
        slime_rxns = [rxn for rxn in yeast_model.reactions if rxn.subsystem == 'SLIME reaction' and
                      # Remove biomass pseudoreactions
                      rxn.id not in ['r_4063', 'r_4065']]
        ## Transform them into community counterpart
        community_rxns = []
        for rxn in slime_rxns:
            potential_community_id = 'yeast_' + rxn.id # yeast_prefix, normal id
            try:
                community_rxn = model.model.reactions.get_by_id(potential_community_id)
            except KeyError:
                potential_community_id = 'yeast_' + rxn.id + '_yeast_c'
                community_rxn = model.model.reactions.get_by_id(potential_community_id)
            community_rxns.append(community_rxn.id)

        # Get pfba and fva solutions
        ## Fluxes can be low in community models, increase tolerance
        model.model.tolerance = 1e-9
        
        pfba_sol = cobra.flux_analysis.pfba(model.model).to_frame().drop('reduced_costs', axis = 1).reset_index(names = 'reaction_id')
        fva_sol = model.run_fva(fraction_of_optimum = 0.99,
                                loopless = True,
                                only_exchange_reactions = False,
                                reactions = community_rxns)
        
        # Join results
        results = pd.merge(fva_sol, pfba_sol, on = 'reaction_id')
        
        # Use the COBRA model object for the rest of the analysis
        model = model.model
    else:
        # Model is a single-species COBRA model
        # Yeast-gem reactions are annotated by subsystem
        slime_rxns = [rxn for rxn in model.reactions if rxn.subsystem == 'SLIME reaction' and
                      # Remove biomass pseudoreactions
                      rxn.id not in ['r_4063', 'r_4065']]
        slime_rxn_ids = [rxn.id for rxn in slime_rxns]

        # Optimize the model to initialize it
        _ = model.optimize()

        # Get pfba and fva fluxes for each slime reaction
        pfba_sol = cobra.flux_analysis.pfba(model).to_frame().drop('reduced_costs', axis = 1)

        fva_sol = cobra.flux_analysis.flux_variability_analysis(model,
                                                                reaction_list=slime_rxn_ids,
                                                                fraction_of_optimum = 0.99)

        results = fva_sol.join(pfba_sol).reset_index(names = 'reaction_id')
    #results['reaction_name'] = results.reaction_id.apply(lambda x: model.reactions.get_by_id(x).name)

    # Map backbone and chains per reaction
    results[['lipid_species', 'backbone', 'chains']] = pd.DataFrame(
        [_extract_slime_rxn_data(model, x) for x in results['reaction_id']],
        index=results.index
    )
    results = results.explode('chains')
    
    return results
