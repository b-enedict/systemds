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
    representation_id: int
    implicit_group_id: int
    edges: list["AlignmentEdge"]
    
    def add_edge(self, node, alignment_type, matching):
        a = AlignmentEdge(
            node,
            alignment_type,
            matching
        )
        
        self.edges.append(a)
    
    def add_implicit_edge(self, node):
        self.add_edge(node, "implicit", None)
    
    def is_implicitly_aligned_with(self, node):
        return any(e.to == node and e.alignment_type == "implicit" for e in self.edges)

@dataclass
class AlignmentEdge:
    to: AlignmentNode
    alignment_type: str
    matching: list[Match]

@dataclass
class MatchingPlan:
    source_representation: AlignmentNode
    alignment_sequence: list[AlignmentEdge]

class AlignmentGraph:
    def __init__(self, modality_groups):
        self.modalities = [m for group in modality_groups for m in group]
        self.nodes = []
        self._create_graph_abstraction_from_mod_groups(modality_groups)
        self.registry = Registry() 
    
    def explore_and_execute_possible_alignments(self):
        for node_a in self.nodes:
            for node_b in self.nodes: # replace with itertools.product
                if node_a == node_b or node_a.is_implicitly_aligned_with(node_b):
                    continue
                
                mod_a = self.convert_node_to_modality(node_a)
                mod_b = self.convert_node_to_modality(node_b)
                
                suitable_alignments = self.registry.get_alignment_operator([mod_a.modality_type, mod_b.modality_type])
                
                for alignment in suitable_alignments:
                    a = alignment()
                    #matching = a.execute(mod_a, mod_b)
                    matching = [
                        Match(0, 1, 0.5),
                        Match(1, 1, 0.5),
                        Match(2, 8, 0.5),
                        Match(3, 20, 0.5),
                    ]
                    node_b.add_edge(node_a, a.name, matching)
                
    def find_representation_subset_alignments(self, representation_subset_ids):
        node_subset = [self.get_node(idx) for idx in representation_subset_ids ]
        
        variations = []
        
        def matching_path_search(start_node, end_node):
            print(f"Searching path from {start_node.representation_id} to {end_node.representation_id}...")      
            queue = deque([[e] for e in start_node.edges])
            visited ={id(e) for e in start_node.edges}
            result_found = False
            
            while queue and not result_found:
                path = queue.popleft()
                edge = path[-1]
                
                if edge.to == end_node:
                    result_found = True
                    queue.append(path)
                    break
                
                for neighbour in edge.to.edges:
                    if id(neighbour) not in visited:
                        visited.add(id(neighbour))
                        queue.append(path + [neighbour])
            
            if not result_found:
                return None
            
            shortest_paths = []
            for path in queue:
                edge = path[-1]
                
                if not edge.to == end_node:
                    continue
                
                shortest_paths.append(path)
            
            print(f"Found n={len(shortest_paths)} paths!")
            return shortest_paths
        
        for alignment_target_modality in node_subset:
            matching_plans = []
            for flexible_modality in node_subset:
                if alignment_target_modality == flexible_modality or alignment_target_modality.is_implicitly_aligned_with(flexible_modality):
                    continue
                
                shortest_matching_paths = matching_path_search(start_node=flexible_modality, end_node=alignment_target_modality)
                
                if shortest_matching_paths == None:
                    raise ValueError(f"Missing alignment: Modalities {alignment_target_modality.name} and {flexible_modality.name} couldn't be aligned.")
                
                matching_plans.append([MatchingPlan(flexible_modality, path) for path in shortest_matching_paths])

            new_variations = [list(t) for t in list(product(*matching_plans))]
            
            variations.extend(new_variations)
                
        # deduplicate matching plans
        def canonical_representation(variation):
            if variation == []:
                return "None"
            sorted_variation = sorted(variation, key=lambda v: v.source_representation.representation_id)
            
            representation_string = []
            
            for plan in sorted_variation:
                path_without_implicit = [e for e in plan.alignment_sequence if e.alignment_type != "implicit"]

                stringified_edges = "".join([f"|{e.alignment_type}->{e.to.implicit_group_id}" for e in path_without_implicit])
                
                representation_string.append(f"{plan.source_representation.implicit_group_id}{stringified_edges},")

            return "".join(representation_string)
                    
        seen = set()
        deduped_variations = [v for v in variations if not (canonical_representation(v) in seen or seen.add(canonical_representation(v)))]
        
        return deduped_variations
    
    def execute_matching_plans(self, modality_subset, matching_plans):
        #TODO: Think about how modalities are copied first to avoid overwriting and side effects
        for plan in matching_plans:
            matchings = [a.matching for a in plan.alignment_application_sequence if not a.alignment_type == "implicit"]
            
            for matching in matchings:
                Alignment.apply_matching(plan.source_representation, matching)         
    
    def _create_graph_abstraction_from_mod_groups(self, modality_groups):
        for group in modality_groups:
            if len(group) == 1:
                single_mod = group[0]
                self.get_node(single_mod, single_mod.modality_id)
                continue
            
            implicit_group_id = None
            for mod_a in group:
                if implicit_group_id == None:
                    implicit_group_id = mod_a.modality_id
                
                node_a = self.get_node(mod_a, implicit_group_id)
                for mod_b in group: # replace with itertools.product
                    if mod_a == mod_b:
                        continue
                    
                    node_b = self.get_node(mod_b, implicit_group_id)
                    
                    node_a.add_implicit_edge(node_b)
        
    def convert_node_to_modality(self, node):
        return next(m for m in self.modalities if m.modality_id == node.representation_id)
    
    def register_new_representation(existing_id, new_id):
        existing_node = next((n for n in self.nodes if n.representation_id == existing_id), None)
        
        if existing_id == None:
            raise ValueError(f"Representation ID {existing_id} couldn't be found in alignment graph nodes")
        
        new_node = self.get_node(new_id, existing_id.implicit_group_id)
        
        existing_node.add_implicit_edge(new_node)
        new_node.add_implicit_edge(existing_node)
    
    def get_node(self, modality: Modality | int, implicit_group_id = None):
        mod_id = modality if isinstance(modality, int) else modality.modality_id
        node = next((n for n in self.nodes if n.representation_id == mod_id), None)
        
        if node != None:
            return node
        
        if implicit_group_id == None:
            raise("When a new node is created, a implicit_group_id needs to be provided")
        
        node = AlignmentNode(
            mod_id,
            implicit_group_id,
            []
        )
        
        self.nodes.append(node)
        return node
                    
    
    
