from __future__ import annotations
from systemds.scuro.representations.representation import Representation
from systemds.scuro.representations.alignment import Match
from systemds.scuro.drsearch.alignment_graph import MatchingPlan
import copy

class AlignedRepresentation(Representation):
    def __init__(self, matching_sequence: list[Match] | MatchingPlan = None, description=None, params=None):
        if params is not None:
            matching_sequence = params["matching_sequence"]
            description = params["description"]
        
        super().__init__("AlignedRepresentation", params)
        if isinstance(matching_sequence, MatchingPlan):
            self.matching = self.reduce_matching_plan(matching_sequence)
        else:
            self.matching = matching_sequence

        self.description = description
    
    def transform(self, source_modality):
        aligned_modality = copy.deepcopy(source_modality)
        aligned_modality.data = [None] * len(self.matching)
        aligned_modality.metadata = [None] * len(self.matching)

        for match in self.matching:
            aligned_modality.data[match.primary] = source_modality.data[
                match.secondary
            ]
            aligned_modality.metadata[match.primary] = {
                **source_modality.metadata[
                match.secondary
            ], "matching_idx": match.primary} 

        return aligned_modality

    # TODO: Implement reverse transform, with aggregation
      
    def reduce_matching_plan(self, matching_plan):
        final_matching = matching_plan.alignment_sequence.pop(0).matching
        
        for alignmentEdge in matching_plan.alignment_sequence:
            temp = copy.deepcopy(final_matching)
            final_matching = alignmentEdge.matching
            
            for match in final_matching:
                match.secondary = temp[match.secondary].secondary
                match.distance += temp[match.secondary].distance
        
        return final_matching