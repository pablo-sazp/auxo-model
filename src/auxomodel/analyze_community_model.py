import cobra
from cobra.core import Model
import pycomo
import pandas as pd
import numpy as np

def map_composition_growth_space(community_model: pycomo.CommunityModel, num_datapoints: int = 100) -> pd.DataFrame:
    """Maps the composition-growth rate relationship in a two species community model"""
    initial_growth = community_model.mu_c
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
    community_model.apply_fixed_growth_rate(initial_growth)
    
    return growth_df

