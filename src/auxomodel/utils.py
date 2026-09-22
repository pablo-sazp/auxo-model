import pandas as pd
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
