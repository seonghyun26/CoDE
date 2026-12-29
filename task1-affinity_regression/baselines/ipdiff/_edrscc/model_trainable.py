"""
Pipeline (b): trainable IPNet regressor (BAPNet architecture, random init).

Copies BAPNet.extract_features into a TRAINABLE forward (no @torch.no_grad, no
.detach()), then mean-pool(lig) + mean-pool(poc) -> 256 -> fresh 256->128->1 head
-> scalar affinity. Random init (does NOT load the pretrained ckpt).

Supports mask-based batching: lig_mask / pocket_mask are per-atom graph ids
(0..B-1). get_edges builds block-diagonal edges so graphs don't interact.
"""
import os
import sys
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torch_scatter import scatter_add

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch_geometric.nn import GATConv
from graphbap.bapnet import (
    ligand_atom_add_aromatic_types, pocket_atom_types, residue_types,
    get_edges, remove_pocket_mean_batch_ligand, EquivariantBlock,
    SinusoidsEmbeddingNew, coord2diff,
)


class TrainableIPNet(nn.Module):
    def __init__(self, hidden_nf=128, act_fn=nn.SiLU(), GAT_head=2, graph_layers=1,
                 attention=False, norm_diff=True, tanh=False, coords_range=15,
                 norm_constant=1, inv_sublayers=1, sin_embedding=False,
                 normalization_factor=100, aggregation_method='sum', head_drop=0.2,
                 grad_checkpoint=False, edge_cutoff=8.0):
        super().__init__()
        graph_dim = hidden_nf
        self.graph_dim = graph_dim
        self.hidden_nf = hidden_nf
        self.graph_layers = graph_layers
        self.grad_checkpoint = grad_checkpoint
        self.edge_cutoff = edge_cutoff

        self.ligand_atom_type_embed = nn.Embedding(len(ligand_atom_add_aromatic_types) + 1, graph_dim)
        self.pocket_atom_type_embed = nn.Embedding(len(pocket_atom_types) + 1, graph_dim)
        self.pocket_residue_type_embed = nn.Embedding(len(residue_types) + 1, graph_dim)
        self.pocket_type_fusion = nn.Linear(graph_dim * 2, graph_dim)
        self.id_embed = nn.Embedding(2, 4)
        self.embed_fusion = nn.Linear(graph_dim + 4, graph_dim)

        self.coords_range_layer = float(coords_range / 1)
        self.norm_diff = norm_diff
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

        if sin_embedding:
            self.sin_embedding = SinusoidsEmbeddingNew()
            edge_feat_nf = self.sin_embedding.dim * 2
        else:
            self.sin_embedding = None
            edge_feat_nf = 2

        def block():
            return EquivariantBlock(hidden_nf, edge_feat_nf=edge_feat_nf, act_fn=act_fn,
                                    n_layers=inv_sublayers, attention=attention,
                                    norm_diff=norm_diff, tanh=tanh, coords_range=coords_range,
                                    norm_constant=norm_constant, sin_embedding=self.sin_embedding,
                                    normalization_factor=self.normalization_factor,
                                    aggregation_method=self.aggregation_method)

        self.ComplexesGraph = nn.ModuleList([block()])
        self.LigandGraph = nn.ModuleList([block()])
        self.PocketGraph = nn.ModuleList([block()])
        for _ in range(graph_layers - 1):
            self.ComplexesGraph.append(block())
            self.LigandGraph.append(block())
            self.PocketGraph.append(block())

        self.FusionGraph = nn.ModuleList([GATConv(graph_dim * 2, graph_dim * 1, GAT_head, concat=False)])

        # fresh regression head: (256) -> 128 -> 1 with input LayerNorm.
        # LayerNorm (not BatchNorm) so single-complex micro-batches are valid and
        # it tames the sum-pool magnitude scale in a batch-size-independent way.
        self.head = nn.Sequential(
            nn.LayerNorm(graph_dim * 2),
            nn.Linear(graph_dim * 2, graph_dim), nn.ReLU(), nn.Dropout(head_drop),
            nn.Linear(graph_dim, 1),
        )

    def _fused_reprs(self, lig_coords, pocket_coords, lig_a_hidx, pocket_a_hidx,
                     pocket_r_hidx, lig_mask, pocket_mask):
        """Trainable copy of BAPNet.extract_features (no no_grad / no detach)."""
        lig_coords, pocket_coords = remove_pocket_mean_batch_ligand(
            lig_coords, pocket_coords, lig_mask, pocket_mask)

        device = lig_coords.device
        num_lig = lig_coords.shape[0]

        complexes_mask = torch.cat([lig_mask, pocket_mask], dim=0)
        complexes_coords = torch.cat([lig_coords, pocket_coords], dim=0).to(torch.float32)
        complexes_id = torch.LongTensor([0] * lig_coords.shape[0] + [1] * pocket_coords.shape[0]).to(device)

        complexes_id_emb = self.id_embed(complexes_id)
        lig_atom_type_emb = self.ligand_atom_type_embed(lig_a_hidx)
        pocket_atom_type_emb = self.pocket_atom_type_embed(pocket_a_hidx)
        pocket_residue_type_emb = self.pocket_residue_type_embed(pocket_r_hidx)
        pocket_type_emb = torch.cat([pocket_atom_type_emb, pocket_residue_type_emb], dim=1)
        pocket_type_emb = self.pocket_type_fusion(pocket_type_emb)

        complexes_type_emb = torch.cat([lig_atom_type_emb, pocket_type_emb], dim=0)
        complexes_emb = torch.cat([complexes_type_emb, complexes_id_emb], dim=-1)
        complexes_emb = self.embed_fusion(complexes_emb)

        # distance-cutoff graphs (edge_cutoff) -- a from-scratch design choice that
        # bounds the N^2 fully-connected edge count on big pockets (IPDiff's own main
        # net uses knn=32; a spatial cutoff is in the same family). ligand stays
        # fully-connected (small); complex + pocket use the cutoff when set.
        cut = self.edge_cutoff
        complexes_edge_index = get_edges(mask=complexes_mask, x=complexes_coords,
                                         edge_cutoff=cut).to(device)
        ligand_edge_index = get_edges(mask=lig_mask).to(device)
        pocket_edge_index = get_edges(mask=pocket_mask, x=pocket_coords,
                                      edge_cutoff=cut).to(device)

        lig_emb, pocket_emb = complexes_emb[:num_lig], complexes_emb[num_lig:]

        complexes_distances, _ = coord2diff(complexes_coords, complexes_edge_index)
        pocket_distances, _ = coord2diff(pocket_coords, pocket_edge_index)
        lig_distances, _ = coord2diff(lig_coords, ligand_edge_index)
        if self.sin_embedding is not None:
            complexes_distances = self.sin_embedding(complexes_distances)
            pocket_distances = self.sin_embedding(pocket_distances)
            lig_distances = self.sin_embedding(lig_distances)

        O_C, O_L, O_P = complexes_emb, lig_emb, pocket_emb
        use_ckpt = self.grad_checkpoint and self.training

        def run(block, h, x, ei, attr):
            if use_ckpt:
                # checkpoint re-runs the block in backward -> big activation savings
                # on the fully-connected N^2-edge graphs. edge_index/attr are
                # non-differentiable inputs; wrap in a closure over them.
                def fn(h_, x_):
                    return block(h_, x_, ei, node_mask=None, edge_mask=None,
                                 edge_attr=attr, update_coords_mask=None)
                return checkpoint(fn, h, x, use_reentrant=False)
            return block(h, x, ei, node_mask=None, edge_mask=None,
                         edge_attr=attr, update_coords_mask=None)

        for i in range(self.graph_layers):
            O_C, complexes_coords = run(self.ComplexesGraph[i], O_C, complexes_coords,
                                        complexes_edge_index, complexes_distances)
            O_L, lig_coords = run(self.LigandGraph[i], O_L, lig_coords,
                                  ligand_edge_index, lig_distances)
            O_P, pocket_coords = run(self.PocketGraph[i], O_P, pocket_coords,
                                     pocket_edge_index, pocket_distances)

        O_LP = torch.cat([O_L, O_P], dim=0)
        O_C = self.FusionGraph[0](torch.cat([O_C, O_LP], dim=1), complexes_edge_index)
        return O_C[:num_lig], O_C[num_lig:]  # (Nlig,128), (Npoc,128) -- NO detach

    def forward(self, lig_coords, pocket_coords, lig_a_hidx, pocket_a_hidx,
                pocket_r_hidx, lig_mask, pocket_mask):
        lig_r, poc_r = self._fused_reprs(
            lig_coords, pocket_coords, lig_a_hidx, pocket_a_hidx,
            pocket_r_hidx, lig_mask, pocket_mask)
        # per-graph SUM pool (matches the frozen-probe readout; interaction count
        # scales with binding). BatchNorm in the head handles the magnitude scale.
        lig_g = scatter_add(lig_r, lig_mask, dim=0)       # (B,128)
        poc_g = scatter_add(poc_r, pocket_mask, dim=0)    # (B,128)
        feat = torch.cat([lig_g, poc_g], dim=1)           # (B,256)
        return self.head(feat).squeeze(-1)                # (B,)
