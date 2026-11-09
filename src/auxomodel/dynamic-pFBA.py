"""
------------------------------------------------------------------
Based on the approach described by Gatti D. (2025, arXiv):
------------------------------------------------------------------
Our method involves 6 steps:
1. k species in the community are represented as separate compartments with the same  identical initial extracellular concentrations of metabolites at time t/. 
2. Given a time interval from t/ to t0, divided in n time steps, dFBA is carried out separately  for each of the k compartments for only 1 time step. 
3. At the end of each time step biomass and external metabolites are updated separately in  each of the k compartments.  
4. Then, the concentration of external metabolites that are shared by different species are  updated in each of the k compartment by adding to their values at the beginning of the iteration the changes produced in all the k compartments at the end of the iteration. 
5. The next iteration of 1 time step is carried out with updated biomasses and external  metabolites. 
6. Iterations continue until t0 is reached or the FBA solution for all the k species becomes  infeasible.
"""
import cobra
from cobra.core import Model
from cobra.flux_analysis import pfba

import math

# Metabolites that are exchanged and their corresponding reaction
community_data = [
    {# Species 0 - cyanobacteria
        "name": "cyanobacteria",
        "model": cyano_model,
        "shared_fluxes":        # List of reaction ids that matter for the exchange
        [
            {"metabolite_id": 'sucr_e', "reaction_id": 'EX_sucr_e'},
            #{"metabolite_id": 'co2_e', "reaction_id": 'EX_co2_e'},
            {"metabolite_id": 'trp__L_e', "reaction_id": 'EX_trp__L_e'}
        ]
    },
    {# Species 1 - yeast
        "name": "yeast",
        "model": yeast_model,
        "shared_fluxes":        # List of reaction ids that matter for the exchange
        [
            {"metabolite_id": 'sucr_e', "reaction_id": 'r_2058'},
            #{"metabolite_id": 'co2_e', "reaction_id": 'r_1672'},
            {"metabolite_id": 'trp__L_e', "reaction_id": 'r_1912'}
        ]    
    }
]

# Initial biomass and metabolites
Biomass = {
    "cyanobacteria": 1,
    "yeast": 1
}

Metabolites = {
    "sucr_e": 0.00001,
    "trp__L_e": 0.001
}

# Solve fba for one species
def solve_fba_for_species(model: Model, shared_fluxes: list) -> tuple[float, dict]:
    """
    Performs pFBA for a model and returns its growth rate and the fluxes specified in the 'shared_fluxes' key of species data.
    """
    growth = model.slim_optimize()
    # Check feasibility
    if math.isnan(growth):
        growth = 0
    sol = pfba(model).to_frame()

    tolerance_digits = -round(int(math.log10(model.tolerance)))

    growth = round(growth, tolerance_digits)

    # Get extracellular metabolite fluxes
    met_fluxes = []
    for reaction in shared_fluxes:
        reaction_id = reaction['reaction_id']
        metabolite = reaction['metabolite_id']
        
        met_fluxes.append({
            "metabolite": metabolite,
            # Rounded flux to model tolerance
            "flux": round(sol.loc[reaction_id, 'fluxes'].item(), ndigits = tolerance_digits)
        })
        
    return growth, met_fluxes


time = 0                        # Initial time
tf = 48                         # Final time (h)
n = 20                         # Number of steps
Dt = (tf - time) / n            # Time step size

results = []
while time < tf:
    # Step 2: Carry out dFBA for each species independently
    Dbiomass = 0
    Dmet = {}
    Delta = {}
    for species in community_data:
        # Solve FBA for species
        growth, met_fluxes = solve_fba_for_species(species['model'], species['shared_fluxes'])
        # Compute growth and metabolite changes over time window
        current_species_biomass = Biomass[species['name']]
        Dbiomass = current_species_biomass * growth * Dt

        for met in met_fluxes:
            Dmet[met['metabolite']] = met['flux'] * current_species_biomass * Dt

        # Store results
        Delta[species['name']] = (Dbiomass, Dmet)
        
    # Step 3: Update biomass in each compartment
    for species in community_data:
        Dbiomass, met_fluxes = Delta[species['name']]
        Biomass[species['name']] += Dbiomass
    
    # Step 4: Update shared extracellular metabolites
    for metabolite in Metabolites:
        # Calculate total metabolite flux (sum over flux in all species)
        total_met_change = 0
        for species in Delta:
            Dbiomass, Dmet = Delta[species]
            total_met_change += Dmet[metabolite]

        # Update extracellular pool
        Metabolites[metabolite] += total_met_change

    # Step 5: Advance to next time step
    time = time + Dt
    print(time, Biomass['yeast'])

    results.append({"biomass": Biomass, "metabolites": Metabolites})
    # Step 6: Check feasibility
