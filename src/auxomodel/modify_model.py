import numpy as np
import pandas as pd
import cobra
from cobra import Model, Reaction, Metabolite
import logging

logging.basicConfig(force=True)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def __retrieve_or_create_metabolite(metabolite_id: str, model: Model) -> tuple[Metabolite, bool]:
    """
    Checks if the provided metabolite id is present in the model, if not creates it by copying its cytosolic counterpart to the relevant compartment.
    Returns a tuple with the metabolite and a boolean indicating whether it was created (True) or retrieved (False)
    """
    try:
        metabolite = model.metabolites.get_by_id(metabolite_id)
        return metabolite, False
    except KeyError:
        # metabolite_id does not exist, try to copy it from the cytosolic species
        logger.warning(f"Model is missing metabolite {metabolite_id}, copying {metabolite_id[:-1]}c")
        compartment = metabolite_id[-1:]
        try:
            metabolite_c = model.metabolites.get_by_id(f"{metabolite_id[:-1]}c")
        except KeyError:        # metabolite_c does not exist
            raise KeyError(f"A cytosolic species of {metabolite_id} could not be found. Ensure that {metabolite_id[:-1]}_c exists")
        
        # Metabolite does not exist in the target compartment but a cytosolic species exists for copying metadata
        metabolite = metabolite_c.copy()
        metabolite.id = metabolite_id
        metabolite.compartment = compartment

        model.add_metabolites([metabolite])
        
        return metabolite, True

def get_transport_reactions(periplasm_metabolite_id: str, model: Model) -> list[Reaction]:
    """
    Finds transport reactions (periplasm to cytosol) associated to a periplasm metabolite by checking the compartments of its associated reactions
    """
    metabolite_p = model.metabolites.get_by_id(periplasm_metabolite_id)
    metabolite_c = model.metabolites.get_by_id(periplasm_metabolite_id[:-1] + 'c')

    transport_reactions = []
    for rxn in metabolite_p.reactions:
        compartments = rxn.compartments
        if 'p' in compartments and 'c' in compartments:
            if metabolite_c in rxn.metabolites:
                # Transport reactions have both the periplasmic and cytosolic species of the same metabolite
                transport_reactions.append(rxn)
    return transport_reactions


from pathlib import Path
import math

def add_aa_transport(model: Model, aminoacid_data: pd.DataFrame, constrain_uptake: bool = False) -> None:
    """
    Modifies aminoacid transport on the iJN678 model based on the data from Labarre et al. (1987) and Quintanas et al. (2011)
    If constrain_uptake is set to True, upper bound of aminoacid uptake will be set according to the data of Labarre et al. (1987)
    WARNING: Modifies model in-place.
    
    Assumptions:
    - There is an uncharacterized bidirectional hydrogen symporter for aminoacids with both capacity for uptake and secretion.
    - Already assigned aminoacid transporters are correct and they exist parallel to the bidirectional transporter 
    """    
    local_aa_data = aminoacid_data.copy()
    local_aa_data['assigned_uptake'] = (
        (local_aa_data['Uptake']>0) &
        (local_aa_data[['Nat', 'Bgt', 'Gtls', 'Gtr']].eq('+').any(axis=1))
    )
    # Aminoacids that need a transporter not present in the model - hydrogen symporter will be assumed
    local_aa_data['needs_putative_transporter'] = (
        ~local_aa_data['assigned_uptake']
    )
    #local_aa_data['exchanged'] = (local_aa_data['Uptake']>0 | local_aa_data['Excretion'].eq('+') )
    local_aa_data['secretion_evidence'] = local_aa_data['Excretion'].eq('+')
    #local_aa_data['bidirectional_flux'] = ((local_aa_data['Uptake']>0) & local_aa_data['Excretion'].eq('+'))

    # Iterate over aminoacids to change their associated transport reactions
    for row in local_aa_data.itertuples():
        # 1. Create an extracellular and periplasmic metabolite for all aminoacids + Retrieve the cytoplasmic species
        match row.Aminoacid:
            case 'gly':
                met_extracellular, created_e_met = __retrieve_or_create_metabolite(f"{row.Aminoacid}_e", model)
                met_periplasm, _ = __retrieve_or_create_metabolite(f"{row.Aminoacid}_p", model)
                met_cytoplasm = model.metabolites.get_by_id(row.Aminoacid + '_c')
            case 'glu':
                # Glutamate already has its own transporters in the model, It will be handled individually
                # There is no evidence for glutamate secretion
                model.reactions.get_by_id('GLUt2rpp').bounds = (0.0, 1000.0) # Proton import
                model.reactions.get_by_id('GLUt4pp').bounds = (0.0, 1000.0) # Sodium import
                logger.info(f"Updated directionality of glutamate Na+ and H+ symports")

                # Constrain glutamate uptake if needed
                if constrain_uptake:
                    max_uptake = row.Uptake
                    # Unit conversion
                    max_uptake *= 1e-6 * 60 # nnmol/min to mmol/h
                    max_uptake *= 3.2 * 1e2 # Divided by the dry weight of 1e10 cells, using a DW of 32 mg/1e10 cells as indicated in the original publication
                    periplasm_diffussion_reaction = model.reactions.get_by_id(f"GLUtex")
                                    
                    periplasm_diffussion_reaction.upper_bound = max_uptake
                # Skip all other steps
                continue
            case _:             # For every other aminoacid
                met_extracellular, created_e_met = __retrieve_or_create_metabolite(f"{row.Aminoacid}__L_e", model)
                met_periplasm, _ = __retrieve_or_create_metabolite(f"{row.Aminoacid}__L_p", model)
                met_cytoplasm = model.metabolites.get_by_id(row.Aminoacid + '__L_c')
                
        # 2. Remove existing transport reactions for all aminoacids (between periplasm and cytoplasm)
        transport_reactions = get_transport_reactions(met_periplasm.id, model)
        for rxn in transport_reactions:
            rxn.remove_from_model()
            logger.info(f"Removed previous {row.Aminoacid} transport reaction: {rxn.id}")

        # 3. Add an exchange reaction and periplasm diffussion if needed (extracellular metabolite did not exist previously in the model)
        if created_e_met:
            exchange_reaction = Reaction(id=f"EX_{met_extracellular.id}",
                                         name=f"Exchange of {met_extracellular.name}",
                                         lower_bound=0.0,
                                         upper_bound=1000.0)
            exchange_reaction.add_metabolites({
                met_extracellular: -1.0
            })
            periplasm_diffussion_reaction = Reaction(id=f"{row.Aminoacid.upper()}tex",
                                                     name=f"{met_periplasm.name} transport via diffussion (extracellular to periplasm)",
                                                     lower_bound=-1000.0,
                                                     upper_bound=1000.0)
            periplasm_diffussion_reaction.add_metabolites({
                met_extracellular: -1.0,
                met_periplasm: 1.0
            })
            # Add to model
            model.add_reactions([exchange_reaction, periplasm_diffussion_reaction])
            logger.info(f"Exchange reactions for {row.Aminoacid} added ({exchange_reaction.id, periplasm_diffussion_reaction.id})")

        # 4. Add an ATP binding casette transporter to aminoacids with evidence for it
        if row.Nat=='+' or row.Bgt=='+':
            abcpp = Reaction(id=f"{row.Aminoacid.upper()}abcpp",
                             name=f"{met_cytoplasm.name} transport via ABC system (Nat or Bgt)",
                             lower_bound=0.0,
                             upper_bound=1000.0)
            abcpp.add_metabolites({
                model.metabolites.get_by_id('atp_c'): -1.0,
                model.metabolites.get_by_id('h2o_c'): -1.0,
                met_periplasm: -1.0,
                model.metabolites.get_by_id('adp_c'): 1.0,
                model.metabolites.get_by_id('h_c'): 1.0,
                model.metabolites.get_by_id('pi_c'): 1.0,
                met_cytoplasm: 1.0
            })
            model.add_reactions([abcpp])
            logger.info(f"Added ABC transporter for {row.Aminoacid} ({abcpp.id})")
    
        # 5. Add a bidirectional permease to aminoacids whith evidence for both uptake and secretion
        if row.needs_putative_transporter or row.secretion_evidence:
            # Assuming a bidirectional proton symporter
            permease = Reaction(id=f"{row.Aminoacid.upper()}perm",
                                name=f"Hypothetical {met_cytoplasm.name} bidirectional transporter",
                                lower_bound=0.0, # By default no secretion
                                upper_bound=1000.0)
            permease.add_metabolites({
                model.metabolites.get_by_id('h_p'): -1.0,
                met_periplasm: -1.0,
                model.metabolites.get_by_id('h_c'): 1.0,
                met_cytoplasm: 1.0
            })
            model.add_reactions([permease])
            if row.secretion_evidence:
                # If there is evidence for excretion, assume this transporter can act in both directions
                permease.lower_bound = -1000.0
            logger.info(f"Added hypothetical proton symport for {row.Aminoacid} ({permease.id})")

        #6. If aminoacid uptake needs to be bounded, use the data of Labarre et al.,
        if constrain_uptake:
            max_uptake = row.Uptake
            if math.isnan(max_uptake): # If no data is present, skip
                continue
            
            # Unit conversion
            max_uptake *= 1e-6 * 60 # nnmol/min to mmol/h
            max_uptake *= 3.2 * 1e2 # Divided by the dry weight of 1e10 cells, using a DW of 32 mg/1e10 cells as indicated in the original publication
            
            # Constraining is done at the level of periplasm diffussion so that it propagates to the community model
            # The periplasm_diffussion_reaction has been assigned already when it is newly created
            if not created_e_met:
                periplasm_diffussion_reaction = model.reactions.get_by_id(f"{row.Aminoacid.upper()}tex")

            periplasm_diffussion_reaction.upper_bound = max_uptake
            
            

def make_sucrose_secreter(model: Model, constrain_secretion: bool = True) -> Model:
    """
    Adds the mutations present in the X48 strain needed to make a strain sucrose-secreting.
    Returns a new model based on the one provided with the relevant mutations.
    If constrain_scretion is True, limit maximum sucrose secretion based on experimental data

    Mutations:
    - ΔggpS: deletion of Glucosylglycerol-phosphate synthase -> eliminates glucosylglycerol sink
    - +sps: Overexpression of sucrose phosphate synthase (not modeled)
    - +cscB: Heterologous E. coli sucrose permease
    """

    new_model = model.copy() # avoid modifying the original model and return a copy
    
    # Knock-out of ggpS
    GGPS = new_model.reactions.get_by_id('GGPS')
    new_model.remove_reactions([GGPS]) # Fully removed from the model to simplify sampling

    # Adds cscB - a proton symporter for glucose
    # Sucrose is already present in the iJN678 model as an exchanged metabolite, only adding the permease is needed
    SUCRcscb = Reaction(
        id="SUCRcscb",
        name="Heterologous cscB sucrose permease",
        lower_bound=-1000.0,
        upper_bound=1000.0
    )
    SUCRcscb.add_metabolites({
        new_model.metabolites.get_by_id('h_p'): -1.0,
        new_model.metabolites.get_by_id('sucr_p'): -1.0,
        new_model.metabolites.get_by_id('h_c'): 1.0,
        new_model.metabolites.get_by_id('sucr_c'): 1.0,
    })
    if constrain_secretion:
        SUCRcscb.lower_bound = -0.13 # Adds maximum observed sucrose production as a limit on permease secretion
    new_model.add_reactions([SUCRcscb])
    return new_model


# Reducing single organism models
from cobra.flux_analysis import fastcc
from cobra.util.solver import linear_reaction_coefficients

def port_constraints(original_model, reduced_model, strict=False):
    """Transfer reaction bounds and the linear objective to a reduced model."""

    original_ids = {r.id for r in original_model.reactions}
    reduced_ids = {r.id for r in reduced_model.reactions}

    report = {
        "bounds_transferred": [],
        "missing_reactions": sorted(original_ids - reduced_ids),
        "objective_transferred": [],
        "missing_objective_reactions": [],
    }

    # Transfer bounds for reactions that remain
    for rxn_id in original_ids & reduced_ids:
        original_rxn = original_model.reactions.get_by_id(rxn_id)
        reduced_rxn = reduced_model.reactions.get_by_id(rxn_id)

        reduced_rxn.bounds = original_rxn.bounds
        report["bounds_transferred"].append(rxn_id)

    # Transfer the original linear objective
    original_objective = linear_reaction_coefficients(original_model)
    objective_expression = 0

    for original_rxn, coefficient in original_objective.items():
        rxn_id = original_rxn.id

        if rxn_id in reduced_ids:
            reduced_rxn = reduced_model.reactions.get_by_id(rxn_id)
            objective_expression += coefficient * reduced_rxn.flux_expression
            report["objective_transferred"].append(rxn_id)
        else:
            report["missing_objective_reactions"].append(rxn_id)

    if strict and report["missing_objective_reactions"]:
        raise ValueError(
            "Objective reactions removed from reduced model: "
            + ", ".join(report["missing_objective_reactions"])
        )

    # Assign the objective expression and preserve its direction
    reduced_model.objective = objective_expression
    reduced_model.objective_direction = original_model.objective_direction

    return reduced_model, report

def reduce_model(model: Model):
    """Removes redundant (blocked) reactions the provided model using fastcc."""
    
    # Create a working copy
    working_model = model.copy()
    # Open all exchanges
    exchanges = working_model.exchanges
    for rxn in exchanges:
        rxn_id = rxn.id
        working_model.reactions.get_by_id(rxn_id).bounds = (-1000.0, 1000.0)

    # Allow all transport reactions to work both ways so that fastcc does not prune metabolite production pathways
    for rxn in working_model.reactions:
        compartments = {met.compartment for met in rxn.metabolites}
        if len(compartments) > 1:  # Transport reaction
            rxn.lower_bound = -1000.0
            rxn.upper_bound = 1000.0

    # Run Fastcc
    working_model.tolerance = 1e-8 # Increase model tolerance just in case - for low flux reactions
    reduced_model = fastcc(working_model)
    reduced_clean, _ = port_constraints(model, reduced_model)
    
    return reduced_clean

def limit_carbon_secretion(model: Model) -> list[tuple[str, str]]:
    """Forbids secretion of all metabolites with > 1 C"""
    blocked_secretion = []
    for rxn in model.exchanges:
        # Get metabolites in the reaction if they have > 1 carbon
        c_metabolites = [
            met for met in rxn.metabolites 
            if met.elements.get('C', 0) > 1
        ]

        if c_metabolites:
            c_metabolite = c_metabolites[0]
            # Find upstream transfer reactions (not the exchange reaction and involving 2 compartments)
            transport_rxns = [met_rxn for met_rxn in c_metabolite.reactions if met_rxn.id != rxn.id and len(met_rxn.compartments) == 2]
            
            # Block secretion of carbon compounds in the transfer reaction
            for transport_rxn in transport_rxns:
                blocked_secretion.append((transport_rxn.id, transport_rxn.name))
                # Check the position of the extracellular metabolite
                metabolites = transport_rxn.metabolites
                e_metabolite_coeff = metabolites[c_metabolite]
                if e_metabolite_coeff > 0:
                    #print(f"This reaction is inverted (c <=> e) ({(transport_rxn.id, c_metabolite.name)})")
                    transport_rxn.upper_bound = 0.0
                else:
                    transport_rxn.lower_bound = 0.0
    return blocked_secretion

def limit_carbon_uptake(model: Model) -> list[tuple[str, str]]:
    """Forbids uptake of all metabolites with > 1 C"""
    blocked_secretion = []
    for rxn in model.exchanges:
        # Get metabolites in the reaction if they have > 1 carbon
        c_metabolites = [
            met for met in rxn.metabolites 
            if met.elements.get('C', 0) > 1
        ]

        if c_metabolites:
            c_metabolite = c_metabolites[0]
            # Find upstream transfer reactions (not the exchange reaction and involving 2 compartments)
            transport_rxns = [met_rxn for met_rxn in c_metabolite.reactions if met_rxn.id != rxn.id and len(met_rxn.compartments) == 2]
            
            # Block secretion of carbon compounds in the transfer reaction
            for transport_rxn in transport_rxns:
                blocked_secretion.append((transport_rxn.id, transport_rxn.name))
                # Check the position of the extracellular metabolite
                metabolites = transport_rxn.metabolites
                e_metabolite_coeff = metabolites[c_metabolite]
                if e_metabolite_coeff > 0:
                    #print(f"This reaction is inverted (c <=> e) ({(transport_rxn.id, c_metabolite.name)})")
                    transport_rxn.lower_bound = 0.0
                else:
                    transport_rxn.upper_bound = 0.0
    return blocked_secretion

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
    # Reactions one degree away are disabled for now
    # Also try reactions one metabolite away - but not the metabolites in blacklist_met
    # blacklist_met = ['atp', 'adp', 'nad', 'nadh', 'h_', 'h2o', 'co2']
    # extended_rxns = set()
    # for rxn in target_rxns:
    #     for met in rxn.metabolites:
    #         if not any(x in met.id for x in blacklist_met): # Metabolite not in blacklist_met
    #             extended_rxns.update(
    #                 r for r in met.reactions if len(r.compartments) == 1
    #             )
    # target_rxns.update(extended_rxns)
  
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
