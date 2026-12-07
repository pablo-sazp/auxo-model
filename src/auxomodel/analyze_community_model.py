import cobra
from cobra.core import Model
import pycomo
import pandas as pd
import numpy as np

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

def find_fixed_reactions(community_model: pycomo.CommunityModel, growth_rate: float | None = None) -> pd.DataFrame:
    """Gets reactions with non-zero flux which are constant across an FVA with fraction_of_optimum = 1"""
    # List of metabolic reactions
    # fraction_reactions = {rxn.id for rxn in community_model.f_reactions}
    # all_reactions = {rxn.id for rxn in community_model.model.reactions}
    transfer_reactions = {rxn.id for rxn in community_model.transfer_reactions}
    exchanges = {rxn.id for rxn in community_model.model.exchanges}

    exchange_and_transfer_reactions = list(
        (transfer_reactions | exchanges) - {'community_biomass', 'f_final'}
    )

    if growth_rate is None:
        growth_rate = community_model.max_growth_rate()
        
    # Runs FVA at optimum
    fva_results = community_model.run_fva(
        fraction_of_optimum=1.0,
        composition_agnostic=False,
        loopless = True,
        fva_mu_c=growth_rate,
        only_exchange_reactions=False,
        reactions = exchange_and_transfer_reactions
    )

    # Filter reactions which have identical maximum and minimum bounds over tolerance
    tolerance = community_model.model.tolerance

    fva_results['difference'] = (fva_results['max_flux'] - fva_results['min_flux']).abs()

    fixed_fluxes = fva_results[fva_results['difference'] < tolerance] # Identical min and max flux
    fixed_fluxes = fixed_fluxes[(fixed_fluxes['min_flux'].abs() > tolerance) &
                                (fixed_fluxes['max_flux'].abs() > tolerance)] # Nonzero

    return fixed_fluxes
    

def map_fixed_reactions_at_composition(community_model: pycomo.CommunityModel, num_datapoints: int = 100) -> pd.DataFrame:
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

        if growth > 0:
            limiting_exchanges = find_fixed_reactions(community_model, growth_rate = growth)['reaction_id'].to_list()
        else:
            limiting_exchanges = np.nan

        rows.append({community_members[0]: i/100.,
                     community_members[1]: j/100.,
                     "growth": growth,
                     "limiting_exchanges": limiting_exchanges})

    growth_df = pd.DataFrame(rows)
    # Returns model to initial state
    community_model.convert_to_fixed_growth_rate()
    community_model.apply_fixed_growth_rate(0.08) # Just to set it at a reasonable number
    
    return growth_df


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def plot_growth_curves(models, n_points=21):
    """Plots max. growth-composition on a list of community models"""
    names = [getattr(cm, "name", None) or f"Model {i}" for i, cm in enumerate(models)]
    if len(set(names)) < len(names):
        names = [f"{i}: {n}" for i, n in enumerate(names)]

    rows = []
    sp1_names = set()
    for cm, label in zip(models, names):
        # Sets the model to fixed abundance
        cm.convert_to_fixed_abundance()
        sp1, sp2 = cm.get_member_names()[:2]
        sp1_names.add(sp1)
        orig = cm.abundance_dict.copy() if getattr(cm, "abundance_dict", None) else None
        for f in np.linspace(0, 1, n_points):
            cm.apply_fixed_abundance({sp1: float(f), sp2: float(1.0 - f)})
            sol = cm.model.optimize()
            growth = 0.0 if str(sol.status) != "optimal" else sol.objective_value
            rows.append({"model": label, "Species 1 (%)": f * 100, "growth": growth})
        if orig:
            cm.apply_fixed_abundance(orig)

    sns.set_theme(style="white", context="paper", palette="deep", font_scale=1.2)
    ax = sns.lineplot(
        pd.DataFrame(rows),
        x="Species 1 (%)",
        y="growth",
        hue="model",
        style="model",
        markers=True,
    )
    for line in ax.lines:
        x, y = line.get_xdata(), line.get_ydata()
        if len(x) > 0:
            ax.fill_between(x, y, alpha=0.2, color=line.get_color())

    ax.set_ylim(bottom=0)
    if len(sp1_names) == 1:
        ax.set_xlabel(f"{sp1_names.pop()} (%)")
    # Remove index
    #ax.legend(handles[1:], labels[1:])
    return ax

from typing import Sequence, Union
import cobra
from optlang.symbolics import add

def run_subset_pfba(
    community_model: Union["pycomo.CommunityModel", cobra.Model],
    reaction_ids: Sequence[str],
    fraction_of_optimum: float = 1.0 - 1e-6,
    objective: Union[str, cobra.Reaction, dict, None] = None,
) -> cobra.Solution:
    """
    Run pFBA minimizing total absolute flux over a specific subset of reactions.

    Parameters
    ----------
    community_model : pycomo.CommunityModel or cobra.Model
        A PyCoMo CommunityModel (from which `.model` is extracted) or a COBRApy Model
        in PyCoMo's bound-free formulation.
    reaction_ids : Sequence[str]
        Reaction IDs whose sum of absolute fluxes will be minimized in the second step
        (e.g., member-level or community-level metabolite exchange reactions).
    fraction_of_optimum : float, optional
        Fraction of the primary objective value to enforce during flux minimization.
        Defaults to `1.0 - 1e-6` to prevent solver infeasibility from numerical tolerances.
    objective : str, cobra.Reaction, dict, or None, optional
        Optional primary objective to override `model.objective` during optimization.

    Returns
    -------
    cobra.Solution
        Optimal flux distribution with minimized total flux across `reaction_ids`.
    """
    model = community_model.model if hasattr(community_model, "model") else community_model

    if not reaction_ids:
        raise ValueError("`reaction_ids` must contain at least one reaction ID.")

    missing = [rxn_id for rxn_id in reaction_ids if rxn_id not in model.reactions]
    if missing:
        raise ValueError(f"Reaction IDs not found in model: {missing[:10]}")

    # Deduplicate while preserving order so reactions are not double-weighted
    target_reactions = [model.reactions.get_by_id(rxn_id) for rxn_id in dict.fromkeys(reaction_ids)]

    with model:
        if objective is not None:
            model.objective = objective

        # Step 1: Optimize the primary community objective (e.g., community growth rate)
        primary_sol = model.optimize()
        if primary_sol.status != "optimal":
            raise RuntimeError(
                f"Primary optimization failed with status '{primary_sol.status}'."
            )

        opt_val = primary_sol.objective_value
        tol_margin = abs(opt_val) * (1.0 - fraction_of_optimum)

        # Constrain primary objective value without altering reaction bounds
        obj_expr = model.objective.expression
        if model.objective.direction == "max":
            opt_constraint = model.problem.Constraint(
                obj_expr,
                lb=opt_val - tol_margin,
                name="subset_pfba_primary_opt",
            )
        else:
            opt_constraint = model.problem.Constraint(
                obj_expr,
                ub=opt_val + tol_margin,
                name="subset_pfba_primary_opt",
            )
        model.add_cons_vars([opt_constraint])

        # Step 2: Minimize sum of |v_i| = v_i_forward + v_i_reverse for target reactions.
        # Works both for reversible reactions and reactions already split into irreversible pairs
        # (where reverse_variable is fixed at 0).
        flux_terms = [
            rxn.forward_variable + rxn.reverse_variable for rxn in target_reactions
        ]
        model.objective = model.problem.Objective(add(flux_terms), direction="min")

        pfba_sol = model.optimize()
        if pfba_sol.status != "optimal":
            raise RuntimeError(
                f"Secondary flux minimization failed with status '{pfba_sol.status}'. "
                "Try lowering `fraction_of_optimum` slightly (e.g., 0.99999)."
            )

        return pfba_sol
