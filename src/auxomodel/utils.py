import pandas as pd
from cobra.core.model import Model as CobraModel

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

def get_exchanges(model: CobraModel):
    """Pretty print exchanges for an optimized model"""
    results = []
    for r in model.exchanges:
        results.append({
            'id': r.id,
            'name': r.name,
            'flux': r.flux
        })
        
    results = pd.DataFrame(results).sort_values('flux', ascending=True)
    inactive_counter = 0
    for r in results.itertuples():
        if(r.flux > 0):    
            print(f"\033[35mSecretion\033[0m -> {r.name} ({r.id}): {round(r.flux, 3)}")
        elif(r.flux < 0):
            print(f"\033[33mUptake\033[0m -> {r.name} ({r.id}): {round(r.flux, 3)}")
        elif(r.flux == 0):
            inactive_counter += 1
    print(f"\n{inactive_counter} additional \033[31mInactive\033[0m exchange reactions")
