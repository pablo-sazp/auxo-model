import pycomo
import cobra
from cobra.core import Metabolite, Reaction, Model
from cobra.util.solver import linear_reaction_coefficients

CoY_BG11_medium = {
      "EX_co2_medium": 1000.0,  # Not constrained for now
      "EX___iJN678__photon_medium": 100.0, # Photon exchange (corresponds to maximum irradiation of 24 to 39 µE m-2.s-1 | photosynthesis yields of 6% or 4.6% respectively)
      "EX_o2_medium": 1000.0,                # Culture is not anaerobic
      "EX_h2o_medium": 1000.0,
      "EX_h_medium": 1000.0,
      # The rest of the exchanges are from the BG-11 media composition
      "EX_na1_medium": 1000.0,
      #"EX_no3_medium": 1000.0,
      #"EX_nh4_medium": 1000.0,
      "EX_urea_medium": 1000.0,  # Urea as a nitrogen source
      "EX_k_medium": 1000.0,
      "EX_so4_medium": 1000.0,
      "EX_ca2_medium": 1000.0,
      #"EX_cit_medium": 1000.0, # If citrate is present, it is the only form of carbon used
      #"EX_h2co3_medium": 1000.0, # Same for carbonate
      "EX_fe3_medium": 1000.0,
      "EX_zn2_medium": 1000.0,
      "EX_cobalt2_medium": 1000.0,
      "EX_mn2_medium": 1000.0,
      "EX_cu2_medium": 1000.0,
      "EX_mobd_medium": 1000.0,
      "EX_pi_medium": 1000.0,
      "EX_s_4200_medium": 1000.0, # Chloride (only in the yeast model)
      # Not explicitly stated but needed for auxotrophy
      "EX_mg2_medium": 1000.0,
      "EX_fe2_medium": 1000.0,
      "cyano_EX_rdmbzi_cyano_c": 1000.0,
      # Yeast model metabolites that do not get matched by CHEBI ID (salt ions)
      "EX_s_1438_medium": 1000.0, # Sodium exchange
      "EX_s_1374_medium": 1000.0, # Potassium
      "EX_s_3936_medium": 1000.0  # Iron (3+)
}

def harmonize_chebi_annotations(cyano_model: Model, yeast_model: Model):
    """
    Made for matching CHEBI annotations between the Yeast9 and iJN678 models
    iJN678 has lists whereas Yeast9 only has one id per metabolite.
    Assigns the cyano metabolite id to the exchange metabolite if both are in the extracellular compartment.
     """
    for met_cyano in cyano_model.metabolites:
        chebi1 = met_cyano.annotation.get("chebi")
        if not chebi1:
            continue

        # Transform to set
        cyano_chebi = set(chebi1) if isinstance(chebi1, list) else {chebi1}
            
        for met_yeast in yeast_model.metabolites:
            chebi2 = met_yeast.annotation.get("chebi")
            if not chebi2:
                continue
                
            # Transform to set
            yeast_chebi = set(chebi2) if isinstance(chebi2, list) else {chebi2}
            
            # Match if at least one CHEBI ID overlaps and they are in the same compartment
            if not cyano_chebi.isdisjoint(yeast_chebi) and met_cyano.compartment == met_yeast.compartment:
                # Merge ids
                merged_chebi = list(cyano_chebi.union(yeast_chebi))
                #print(f"Common_metabolite: {met_cyano.id, met_yeast.id}. Shared ID: {merged_chebi}")
                
                met_cyano.annotation["chebi"] = merged_chebi
                met_yeast.annotation["chebi"] = merged_chebi

                # Set the yeast metabolite formula to that in the cyano model (disabled for now)
                # met_yeast.formula = met_cyano.formula
                # met_yeast.charge = met_cyano.charge

                # If both metabolites are in the extracellular compartment, assign the cyano id to both
                if met_cyano.compartment == 'e' and met_yeast.compartment == 'e':
                    met_yeast.id = met_cyano.id
    # Repair both models
    cyano_model.repair()
    yeast_model.repair()

def make_c_y_community(cyano_model: Model, yeast_model: Model, model_name:str, medium: dict = CoY_BG11_medium) -> pycomo.CommunityModel:
    # Use context manager to avoid modifying the original models
    with cyano_model:
        with yeast_model:
            # Normalize extracellular metabolite ids and match them by CHEBI annotation
            harmonize_chebi_annotations(cyano_model, yeast_model)
            # Saccharomyces requires adding a new biomass metabolite due to the complex biomass reaction
            if yeast_model.annotation.get('taxonomy') == '559292':
                # Adding a dummy biomass metabolite for PyCoMO to the yeast biomass reaction
                pycomo_biomass = Metabolite(
                    "pycomo_biomass_c", 
                    name="PyCoMo Biomass Linker", 
                    compartment="c" # In the cytosol alongside s_0450
                )
                yeast_model.reactions.r_2111.add_metabolites({pycomo_biomass: 1.0}) # End product of the biomass reaction
                yeast_model.objective = "r_2111"
                print("Added biomass metabolite to the yeast model to prevent PyCoMo from changing reaction compartments")

            # Create organism list
            single_org_models = [
                pycomo.SingleOrganismModel(cyano_model, "cyano"),
                pycomo.SingleOrganismModel(yeast_model, "yeast"),
            ]
            
            # Models are merged by id, harmonize_chebi_annotations overwrites extracellular yeast metabolite ids to their more readable counterpart in cyano_model
            #(this is better than having CHEBI IDs as metabolite names)
            community_model = pycomo.CommunityModel(single_org_models, model_name)
            community_model.model       # Forces the model to be created
            
            # Applies media (CoY_BG11 by default)
            community_model.medium = medium
            community_model.apply_medium()

            community_model.apply_fixed_growth_rate(0.0) # Starts at no growth rate
    
            return community_model
