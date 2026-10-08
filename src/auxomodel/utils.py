import pandas as pd
import re
from cobra.core.model import Model as CobraModel
from cobra.flux_analysis import flux_variability_analysis, pfba

def get_bounds(model: CobraModel):
    """Iterates over all reactions to find those with non-default upper or lower bounds.
    Default bounds are treated as either 0 or +- 1000"""
    print("Reactions that do not have default constraints:")
    for r in model.reactions:
        if r.lower_bound not in (-1000, 0) or r.upper_bound not in (0, 1000):
            print(f"\033[34mConstrained\033[0m -> {r.name} ({r.id}): [{r.lower_bound}, {r.upper_bound}]")
    print("\nReactions that have been blocked:")
    for r in model.reactions:
        if r.lower_bound == 0 and r.upper_bound == 0:
            print(f"\033[31mBlocked\033[0m -> {r.name} ({r.id}): [{r.lower_bound}, {r.upper_bound}]")

            
def get_exchanges(model: CobraModel, filter_fluxes=False):
    """Pretty print parsimonious flux of exchange reactions (and flux variability) for an optimized model"""
    # TODO: use solver tolerance instead of 0 to check if a flux is off
    fva_solution = flux_variability_analysis(model, model.exchanges, fraction_of_optimum = 0.99).reset_index(names='id')
    fva_solution['id'] = fva_solution['id'].astype(str)

    pfba_solution = pd.DataFrame(pfba(model, reactions=model.exchanges).fluxes).reset_index(names='id'
)
    
    results = []
    for r in pfba_solution.itertuples():
        results.append({
            'id': r.id,
            'name': model.reactions.get_by_id(r.id).name,
            'flux': r.fluxes
        })
        
    results = pd.DataFrame(results).merge(fva_solution, on='id', how='left', validate='1:1').sort_values('flux', axis=0)

    if(filter_fluxes):
        results = results[(results['flux'] > 0.01) | (results['flux'] < -0.01) | (results['flux'] == 0)]
        filtered = results[(results['flux'] >= 0.01) | (results['flux'] <= -0.01)].shape[0]
    
    inactive_counter = 0
    for r in results.itertuples():
        if(r.flux > 0):    
            print(f"\033[35mSecretion\033[0m -> {r.name} ({r.id}): {round(r.flux, 3)}. \033[34mFVA:\033[0m [{round(r.minimum, 2)}, {round(r.maximum, 2)}]")
        elif(r.flux < 0):
            print(f"\033[33mUptake\033[0m -> {r.name} ({r.id}): {round(r.flux, 3)}. \033[34mFVA:\033[0m [{round(r.minimum, 2)}, {round(r.maximum, 2)}]")
        elif(r.flux == 0):
            if(r.minimum == 0 and r.maximum == 0):
                inactive_counter += 1
            else:
                print(f"\033[31mPossibly Inactive\033[0m -> {r.name} ({r.id}): {round(r.flux, 3)}. \033[34mFVA:\033[0m [{round(r.minimum, 2)}, {round(r.maximum, 2)}]")
    print(f"\n{inactive_counter} additional \033[31mInactive\033[0m exchange reactions")

    if(filter_fluxes):
        print(f"\nAn additional {filtered} low flux reactions (flux <0.01)")


from pycomo.pycomo_models import CommunityModel
import re

def get_community_exchanges(model: CommunityModel, fva_results: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Check exchange reactions between a two-member community
    Model should be a PyCoMo community model
    """

    transfer_reactions = []
    if fva_results is None:   
        for rxn in model.transfer_reactions:
            transfer_reactions.append({
                "species": rxn.id[:4],
                "reaction_id": rxn.id,
                #"name": rxn.name,
                "flux": rxn.flux,
            })
    else:
        # TODO
        raise ChildProcessError("This part of the script is unfinished")
        for rxn in model.transfer_reactions:
            transfer_reactions.append({
                "species": rxn.id[:4],
                "reaction_id": rxn.id,
                #"name": rxn.name,
                "flux": f"{rxn.flux}. FVA[{fvamin}, {fvamax}]",
            })

    reaction_pattern = r'([a-z]+)_(TF_.*?)_\1_e'

    transfer_df = pd.DataFrame(transfer_reactions)
    transfer_df['name'] = transfer_df['reaction_id'].str.extract(reaction_pattern)[1]

    transfer_pivot = transfer_df.pivot_table(index='name', columns='species', values='flux')
    transfer_pivot['combined'] = transfer_pivot.iloc[:,0] + transfer_pivot.iloc[:,1]

    # Filter out zero fluxes
    solver_tolerance = model.model.tolerance
    transfer_pivot = transfer_pivot[(abs(transfer_pivot.iloc[:, 0]) > solver_tolerance) &
                                    (abs(transfer_pivot.iloc[:, 1]) > solver_tolerance)]
    
    transfer_pivot.sort_values('combined', inplace=True)
            
    return transfer_pivot

def search_met(model: CobraModel, query, compartment:str|None = None, ignore_case:bool = True):
    if ignore_case:        
        rexp = re.compile(query, re.IGNORECASE)
    else:
        rexp = re.compile(query)
    
    match_met = model.metabolites.query(rexp, attribute="name")
    if compartment:
        match_met = [met for met in match_met if met.compartment == compartment]

    for met in match_met:
        print(f"ID: {met.id}, Name: {met.name}, Compartment: {met.compartment}")

def search_rxn(model: CobraModel, query, compartment:str|list[str]|None = None, ignore_case:bool = True):
    if ignore_case:        
        rexp = re.compile(query, re.IGNORECASE)
    else:
        rexp = re.compile(query)

    match_rxn = model.reactions.query(rexp, attribute="name")
    if compartment:
        match_rxn = [rxn for rxn in match_rxn if set(compartment).issubset(list(rxn.compartments))]

    
    for rxn in match_rxn:
        print(f"ID: {rxn.id}, Name: {rxn.name}, Compartment: {rxn.compartments}")
