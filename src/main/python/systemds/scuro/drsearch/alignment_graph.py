from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from itertools import product
from systemds.scuro.representations.alignment import Match
from systemds.scuro.modality.modality import Modality
from systemds.scuro.drsearch.operator_registry import Registry
import copy

@dataclass
class AlignmentNode:
    group_id: int
    edges: list["AlignmentEdge"]
    
    def __hash__(self):
        return hash(self.group_id)
    
    def __eq__(self, other):
        return isinstance(other, AlignmentNode) and self.group_id == other.group_id

@dataclass
class AlignmentEdge:
    start: AlignmentNode
    to: AlignmentNode
    alignment_type: str
    matching: list[Match]
    # Not relevant for logic, but might be nice for debugging
    aligned_representation_id: int
    fixated_representation_id: int

@dataclass
class MatchingPlan:
    source_representation_id: int
    alignment_sequence: list[AlignmentEdge]
    
    def __str__(self):
        start = str(self.source_representation_id)
        stringified_edges = "".join(f"|{e.alignment_type} -> {str(e.fixated_representation_id)}" for e in self.alignment_sequence)
        return f"{start}{stringified_edges}"
    
@dataclass
class RepresentationWrapper:
    representation: any
    group_id: int
    rep_id: int

class AlignmentGraph:
    def __init__(self, modality_groups):
        self.representations = []
        self.nodes = []
        self._create_graph_abstraction_from_mod_groups(modality_groups)
        self.registry = Registry() 
    
    def explore_and_execute_possible_alignments(self):
        # has to match all representations instead of nodes
        for rep_a in self.representations:
            for rep_b in self.representations: # replace with itertools.product
                # Check if they 1) aren't the same rep 2) don't belong to the same group node
                node_a = self.get_node(rep_a.rep_id)
                node_b = self.get_node(rep_b.rep_id)
                
                if node_a.group_id == node_b.group_id:
                    continue
                
                suitable_alignments = self.registry.get_alignment_operator([rep_a.representation.modality_type, rep_b.representation.modality_type])
                
                for alignment in suitable_alignments:
                    a = alignment()
                    #matching = a.execute(rep_a.representation, rep_b.representation)
                    matching = [
                        Match(0, 0, 0.5),
                        Match(1, 0, 0.5),
                        Match(2, 1, 0.5),
                        Match(3, 3, 0.5),
                    ]
                    # Add a edge between the alignment nodes between which the alignment was calculated
                    node_b.edges.append(
                        AlignmentEdge(
                            node_b,
                            node_a,
                            a.name,
                            matching,
                            rep_b.rep_id,
                            rep_a.rep_id
                        )
                    )
                
    def find_representation_subset_alignments(self, representation_subset_ids):
        # convert rep subset into (deduped) node subset 
        node_subset = {self.get_node(idx) for idx in representation_subset_ids}
        
        def matching_path_search(start_node, end_node):
            print(f"Searching path from {start_node.group_id} to {end_node.group_id}...")      
            queue = deque([[e] for e in start_node.edges])
            visited = {id(e): 1 for e in start_node.edges}  # track depth, not just presence
            min_path_len = None
            shortest_paths = []
            
            while queue:
                path = queue.popleft()
                
                if min_path_len is not None and len(path) > min_path_len:
                    break
                
                edge = path[-1]
                
                if edge.to == end_node:
                    min_path_len = len(path)
                    shortest_paths.append(path)
                    continue
                
                for neighbour in edge.to.edges:
                    neighbour_id = id(neighbour)
                    # allow visiting if not seen, or seen at the same depth
                    if neighbour_id not in visited or visited[neighbour_id] >= len(path) + 1:
                        visited[neighbour_id] = len(path) + 1
                        queue.append(path + [neighbour])
            
            if not shortest_paths:
                return None
            
            print(f"Found n={len(shortest_paths)} paths!")
            return shortest_paths
        
        variations = []
        for alignment_target_modality in node_subset:
            alignment_path_options = []
            for flexible_modality in node_subset:
                if alignment_target_modality == flexible_modality:
                    continue
                
                shortest_alignment_paths = matching_path_search(start_node=flexible_modality, end_node=alignment_target_modality)
                
                if shortest_alignment_paths == None:
                    raise ValueError(f"Missing alignment: Modalities {alignment_target_modality.group_id} and {flexible_modality.group_id} couldn't be aligned.")

                # Make all posible combinations of alignment combinations and add to alignment variations
                alignment_path_options.append(shortest_alignment_paths)
            
            alignment_combinations = [list(t) for t in list(product(*alignment_path_options))]
            

            for combo in alignment_combinations:
                matching_plan_collection = []
                for rep_id in representation_subset_ids:
                    matching_path = next((p for p in combo if p[0].start.group_id == rep_id), None)
                    
                    if matching_path == None:
                        continue
                    
                    matching_plan_collection.append(
                        MatchingPlan(
                            rep_id,
                            matching_path
                        )
                    )
                variations.append(matching_plan_collection)
        
        def format_variations(variations):
            inner = []
            for v in variations:
                plans = ",\n".join(f"    {str(p)}" for p in v)
                inner.append(f"  [\n{plans}\n  ]")
            return "[\n" + "\n\n".join(inner) + "\n]"

        print(format_variations(variations))

        return variations
    
    def execute_matching_plan(self, modality_subset, matching_plans):
        #TODO: Think about how modalities are copied first to avoid overwriting and side effects
        for plan in matching_plans:
            matchings = [a.matching for a in plan.alignment_application_sequence if not a.alignment_type == "implicit"]
            
            for matching in matchings:
                Alignment.apply_matching(plan.source_representation, matching)         
    
    def _create_graph_abstraction_from_mod_groups(self, modality_groups):
        for group in modality_groups:
            implicit_group_id = group[0].modality_id
            
            # Save new node
            self.nodes.append(
                AlignmentNode(
                    implicit_group_id,
                    []
                )
            )
            
            for rep_a in group:
                self.representations.append(
                    RepresentationWrapper(
                        rep_a,
                        implicit_group_id,
                        rep_a.modality_id
                    )
                )
    
    def register_new_representation(existing_id, new_id):
        # Search existing representation
        existing_rep = next((r for r in self.representations if r.modality_id == existing_id), None)
        
        # Save new wrapper with same implicit group_id
        self.representations.append(
            RepresentationWrapper(
                None,
                existing_rep.implicit_group_id,
                new_id
            )
        )
        
    
    def get_node(self, representation_id: int):
        rep = next(r for r in self.representations if r.rep_id == representation_id)
        
        return next((n for n in self.nodes if n.group_id == rep.group_id), None)
                    
    
    
