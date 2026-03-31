from torch_geometric.utils import train_test_split_edges, add_self_loops, negative_sampling
import numpy as np
import torch_geometric
import torch.nn.functional as F
import torch
import numpy as np
import torch
import ot
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, subgraph as pyg_subgraph, to_networkx
import networkx as nx

def merge_disjoint_graphs(dataset):
    """
    Takes a list of PyG graphs and merges them into a single disjoint graph.
    """
    x_all = []
    edge_index_all = []
    y_all = []

    offset = 0
    for data in dataset:
        num_nodes = data.x.size(0)

        x_all.append(data.x)
        y_all.append(data.y)

        # Shift edge indices to avoid overlap
        edge_index_shifted = data.edge_index + offset
        edge_index_all.append(edge_index_shifted)

        offset += num_nodes

    # Concatenate all
    x = torch.cat(x_all, dim=0)
    y = torch.cat(y_all, dim=0)
    edge_index = torch.cat(edge_index_all, dim=1)

    return Data(x=x, edge_index=edge_index, y=y)

def get_neighbors(g):
    '''
    get neighbor indices for each node

    Parameters
    ----------
    g : input torch_geometric graph

    Returns
    ----------
    adj: a dictionary that store the neighbor indexes

    '''
    adj = {}
    for i in range(len(g.edge_index[0])):
        node1 = g.edge_index[0][i].item()
        node2 = g.edge_index[1][i].item()
        if node1 in adj.keys():
            adj[node1].append(node2)
        else:
            adj[node1] = [node2]
    return adj

def drnl_labeling(G_nx, idx_map, x, y):
    '''
    Computes drnl for all nodes in a subgraph.

    Inputs:
        G_nx    : a graph representing the k-hop subgraph (networkx format).
        idx_map : A dict mapping indiced from k-hop subgraph to nodes on the original graph.
        x, y    : Original node IDs of the target link.

    Returns:
        A torch tensor of shape [num_nodes] with integer DRNL labels.
    '''
    inv_map = {v: k for k, v in idx_map.items()}  # original -> local
    
    try:
        dist_x = dict(nx.single_source_shortest_path_length(G_nx, inv_map[x]))
        dist_y = dict(nx.single_source_shortest_path_length(G_nx, inv_map[y]))
    except:
        return torch.zeros(len(idx_map), dtype=torch.long)

    labels = []
    for i in range(len(idx_map)):
        dx = dist_x.get(i, 1e6)
        dy = dist_y.get(i, 1e6)

        if i == inv_map[x] or i == inv_map[y]:
            labels.append(1)
        elif dx == 1e6 or dy == 1e6:
            labels.append(0)
        else:
            d = dx + dy
            dr = min(dx, dy)
            label = 1 + dr + (d // 2) * ((d // 2) + (d % 2) - 1)
            labels.append(label)

    return torch.tensor(labels, dtype=torch.long)

def build_node_to_component_map(graph):
    G_nx = to_networkx(graph, to_undirected=True)
    components = list(nx.connected_components(G_nx))
    
    node_to_component = {}
    for i, comp in enumerate(components):
        for node in comp:
            node_to_component[node] = i

    return node_to_component, components

def extract_component_subgraph(full_graph, node_list, node_to_component, components):
    # Get the union of component nodes that contain any of node_list
    component_ids = {node_to_component[node] for node in node_list}
    all_nodes = set().union(*(components[i] for i in component_ids))
    node_mask = torch.tensor(sorted(all_nodes), dtype=torch.long)

    # Extract subgraph with PyG utilities
    edge_index_sub, edge_mask, mapping = pyg_subgraph(
        subset=node_mask,
        edge_index=full_graph.edge_index,
        relabel_nodes=True,
        num_nodes=full_graph.num_nodes,
        return_edge_mask=True
    )

    data_sub = Data(
        x=full_graph.x[node_mask],
        edge_index=edge_index_sub,
        index_0=full_graph.index_0[node_mask],
        index_1=full_graph.index_1[node_mask]
    )

    # Map node_list to new subgraph indices
    # node_id_map = {orig.item(): new.item() for new, orig in enumerate(node_mask)}
    node_id_map = {orig.item(): new for new, orig in enumerate(node_mask)}

    mapped_node_list = [node_id_map[n] for n in node_list]

    return data_sub, mapped_node_list


def SEAL_transform(G, target_link, data_y, hop_size=1):
    '''
    Extracts an k-hop enclosing subgraph around a target link and applies 
    DRNL as described in the SEAL paper.
    Args:
        G (Data): Full input graph (pyG format)
        target_link (tuple): Node pair (x, y)
        hop_size (int): Hop distance for the enclosing subgraph

    Returns:
        Data: A new PyG subgraph ready for link prediction
    '''
    x, y = target_link
    #print(target_link)
    # Drop the target link from G.edge_index
    original_edge_index = G.edge_index
    #print(edge_index)
    #print(x)
    #print(y)
    nodes_x = k_hop_subgraph(x, hop_size, G.edge_index, relabel_nodes=False)[0]
    nodes_y = k_hop_subgraph(y, hop_size, G.edge_index, relabel_nodes=False)[0]
    all_nodes = torch.unique(torch.cat([nodes_x, nodes_y]))

    # subgraph extraction
    sub_edge_index = pyg_subgraph(all_nodes, G.edge_index, relabel_nodes=True)[0]
    mask = ~(((sub_edge_index[0] == x) & (sub_edge_index[1] == y)) |
             ((sub_edge_index[0] == y) & (sub_edge_index[1] == x)))
    sub_edge_index = sub_edge_index[:, mask].clone()
    idx_map = {i: int(n.item()) for i, n in enumerate(all_nodes)} # keep track of original node indices
    sub_nx = to_networkx(Data(edge_index=sub_edge_index, num_nodes=all_nodes.size(0)), to_undirected=True)

    labels = drnl_labeling(sub_nx, idx_map, x, y)

    # Concatenate original features and DRNL scalar label
    if hasattr(G, 'x') and G.x is not None:
        orig_feat = G.x[all_nodes]
        drnl_feat = labels.unsqueeze(1).to(torch.float)  # keep as scalar column
        features = torch.cat([orig_feat, drnl_feat], dim=1)
        drnl_feat = labels.unsqueeze(1).to(torch.long)
    else:
        features = labels.unsqueeze(1).to(torch.float)
        drnl_feat = labels.unsqueeze(1).to(torch.long)

    return Data(
        # x=orig_feat,
        x=features,
        drnl=drnl_feat,
        y=data_y,
        edge_index=sub_edge_index,
        node_label=labels,
        target_link=torch.tensor([x, y]),
        original_nodes=all_nodes.clone(),
        num_nodes=features.size(0)
    )

def get_pos_neg_edges(split_edge, split, edge_index, num_nodes, percent):
    #provide both positive and negative samples for a given train/test split graph
    if 'edge' in split_edge['train']:
        pos_edge = split_edge[split]['edge'].t()
        #print(pos_edge.size(0))
        #print(pos_edge.size(1))
        if 'edge_neg' in split_edge[split]:
            # use presampled  negative training edges for ogbl-vessel
            neg_edge = split_edge[split]['edge_neg'].t()

        else:
            new_edge_index, _ = add_self_loops(edge_index)
            neg_edge = negative_sampling(
                new_edge_index, num_nodes=num_nodes,
                num_neg_samples=pos_edge.size(1))

        # subsample for pos_edge
        #np.random.seed(123)
        num_pos = pos_edge.size(1)
        perm = np.random.permutation(num_pos)
        perm = perm[:int(percent / 100 * num_pos)]
        pos_edge = pos_edge[:, perm]
        # subsample for neg_edge
        #np.random.seed(123)
        num_neg = neg_edge.size(1)
        perm = np.random.permutation(num_neg)
        perm = perm[:int(percent / 100 * num_neg)]
        neg_edge = neg_edge[:, perm]

    return pos_edge, neg_edge


def get_edge_split(dataset,val_ratio=0.1, test_ratio=0.1):
    #split the actual edges of a dataset and return the induced subgraph
    data = dataset[0]
    edge_index_orig = data.edge_index
    #print(data)
    #simply doing a fast split
    #pre_transform = torch_geometric.transforms.RemoveDuplicatedEdges()
    #transform = torch_geometric.transforms.RandomLinkSplit(val_ratio,test_ratio,True, split_labels=True, key='edge')
    data = train_test_split_edges(data, val_ratio, test_ratio)
    #data = pre_transform(data)
    #train_data, val_data, test_data = transform(data)
    #print(train_data)
    #print(val_data)
    #print(test_data)
    edge_index, _ = add_self_loops(data.train_pos_edge_index)
    data.train_neg_edge_index = negative_sampling(
            edge_index, num_nodes=data.num_nodes,
            num_neg_samples=data.train_pos_edge_index.size(1))


    #have to consider whether this is useful and necessary
    split_edge = {'train': {}, 'valid': {}, 'test': {}}
    split_edge['train']['edge'] = data.train_pos_edge_index.t()
    split_edge['train']['edge_neg'] = data.train_neg_edge_index.t()
    split_edge['valid']['edge'] = data.val_pos_edge_index.t()
    split_edge['valid']['edge_neg'] = data.val_neg_edge_index.t()
    split_edge['test']['edge'] = data.test_pos_edge_index.t()
    split_edge['test']['edge_neg'] = data.test_neg_edge_index.t()
    data.edge_index = edge_index_orig
    return split_edge




# class SEAL(torch.nn.Module):

#     def __init__(self, hidden_channels, num_layers, max_z, train_dataset, dropout,
#                  use_feature=False, node_embedding=None, #so far 0.3 best
#                  jk=False, train_eps=False, node_features=0):
#         super(SEAL, self).__init__()
#         self.use_feature = use_feature
#         self.node_embedding = node_embedding
#         self.max_z = max_z
#         self.z_embedding = torch.nn.Embedding(self.max_z, hidden_channels)
#         self.jk = jk
#         #self.dropout = dropout

#         initial_channels = hidden_channels
#         if self.use_feature:
#             initial_channels += node_features#train_dataset.num_features
#         #if self.node_embedding is not None:
#         #    initial_channels += node_embedding.embedding_dim
#         self.conv1 = torch_geometric.nn.conv.GINConv(
#             torch.nn.Sequential(
#                 torch.nn.Linear(initial_channels, hidden_channels),
#                 torch.nn.ReLU(),
#                 #torch.nn.Linear(hidden_channels, hidden_channels),
#                 #torch.nn.ReLU(),
#                 torch.nn.BatchNorm1d(hidden_channels),
#             ),
#             train_eps=train_eps)
#         self.convs = torch.nn.ModuleList()
#         for i in range(num_layers - 1):
#             self.convs.append(
#                 torch_geometric.nn.conv.GINConv(
#                     torch.nn.Sequential(
#                         torch.nn.Linear(hidden_channels, hidden_channels),
#                         torch.nn.ReLU(),
#                         #torch.nn.Linear(hidden_channels, hidden_channels),
#                         #torch.nn.ReLU(),
#                         torch.nn.BatchNorm1d(hidden_channels),
#                     ),
#                     train_eps=train_eps))

#         self.dropout = dropout
#         if self.jk:
#             self.lin1 = torch.nn.Linear(num_layers * hidden_channels, hidden_channels)
#         else:
#             self.lin1 = torch.nn.Linear(hidden_channels, hidden_channels)
#         self.lin2 = torch.nn.Linear(hidden_channels, 1)

#     def forward(self, drnl_feature, edge_index, batch, x=None, edge_weight=None, node_id=None):
#         z_emb = self.z_embedding(drnl_feature)
#         #print(z_emb.shape)
#         if z_emb.ndim == 3:  # in case z has multiple integer labels
#             z_emb = z_emb.sum(dim=1)
#         if self.use_feature and x is not None:
#             x = torch.cat([z_emb, x.to(torch.float)], 1)
#         else:
#             x = z_emb
#         #if self.node_embedding is not None and node_id is not None:
#         #    n_emb = self.node_embedding(node_id)
#         #    x = torch.cat([x, n_emb], 1)
#         #print(x.shape)
#         x = self.conv1(x, edge_index)
#         xs = [x]
#         for conv in self.convs:
#             #print(x.shape)
#             x = conv(x, edge_index)
#             x = F.relu(x)
#             x = F.dropout(x, p=self.dropout, training=self.training)
#             #print(x.shape)
#             xs += [x]
#         if self.jk:
#             x = torch_geometric.nn.pool.global_add_pool(torch.cat(xs, dim=1), batch)
#         else:
#             x = torch_geometric.nn.pool.global_add_pool(xs[-1], batch)
#         x = F.relu(self.lin1(x))
#         x = F.dropout(x, p=self.dropout, training=self.training)
#         x = self.lin2(x)

#         return x


class SEAL(torch.nn.Module):

    def __init__(self, input_channel, hidden_channels, num_layers, dropout, use_feature, embedding, embed_size=1000, train_eps=True):
        super().__init__()
        self.dropout = dropout
        if embedding:
            self.embedding = torch.nn.Embedding(embed_size, hidden_channels)
            self.set_embedding = True
        else:
            self.set_embedding = False
        self.hidden_channels = hidden_channels
        if use_feature:
            self.input_channel = input_channel + 1
        else: 
            self.input_channel = input_channel
        self.use_feature = use_feature
        self.convs = torch.nn.ModuleList()
        self.conv1 = torch_geometric.nn.conv.GINConv(
                     torch.nn.Sequential(
                         torch.nn.Linear(self.input_channel, self.hidden_channels),
                         torch.nn.ReLU(),
                         torch.nn.BatchNorm1d(hidden_channels),
                     ),
                     train_eps=train_eps)
        self.lin = torch.nn.Linear(self.hidden_channels, 1)
        for i in range(num_layers - 1):
             self.convs.append(
                 torch_geometric.nn.conv.GINConv(
                     torch.nn.Sequential(
                         torch.nn.Linear(self.hidden_channels, self.hidden_channels),
                         torch.nn.ReLU(),
                         torch.nn.BatchNorm1d(self.hidden_channels),
                     ),
                     train_eps=train_eps))
        
        return 

    def forward(self,data):
        if self.set_embedding:
            x = self.embedding(data.x)
        else:
            x = data.x
        #if self.use_feature:
        #    x = torch.cat([data.x, data.drnl], dim=-1)
        #else:
        #    x = data.x
        x = self.conv1(x, data.edge_index)
        for conv in self.convs:
            x = conv(x, data.edge_index)
            #x = F.dropout(x, self.dropout)
            x = F.relu(x)

        x = torch_geometric.nn.pool.global_add_pool(x, data.batch)

        x = self.lin(x)
        return x
    
    def reset_parameters(self):
        if self.set_embedding:
            self.embedding.reset_parameters()
        self.conv1.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()


def node_tmd(g1, u1, g2, u2, w=1, L=3):
    '''
    Computes Tree Distance between computation trees rooted at u1 (in g1) and u2 (in g2) of depth L and weights w.

    Parameters
    g1, g2 : torch_geometric graph objects
    u1, u2 : int
        Root nodes in g1 and g2 respectively, whose L-depth computation trees are compared.
    w : list or scalar
        weighting factors
    L : int
        Depth of computation trees - 1 (for 2 unrollings L=3)

    Returns
    node_tmd : float
    
    Reference
    ----------
    Modified version from:
    Chuang et al., Tree Mover's Distance: Bridging Graph Metrics and
    Stability of Graph Neural Networks, NeurIPS 2022
    '''

    if isinstance(w, list):
        assert(len(w) == L-1)
    else:
        w = [w] * (L-1)

    feat1, feat2 = g1.x, g2.x
    adj1 = get_neighbors(g1)
    adj2 = get_neighbors(g2)

    blank = torch.zeros_like(feat1[0])

    # Cache for subtree distances (dictionary keyed by node pair and depth)
    cache = {}

    def compute_td(v1, v2, depth):
        '''
        Recursively compute tree distance between nodes v1 and v2 up to depth

        Returns:
            TD_w(T_{v1}^d, T_{v2}^d)
        '''
        if (v1, v2, depth) in cache:
            return cache[(v1, v2, depth)]

        # Base case: depth 1 → only compare root node features
        d_feat = torch.norm(feat1[v1] - feat2[v2]).item()
        if depth == 1:
            cache[(v1, v2, depth)] = d_feat
            return d_feat

        children1 = adj1.get(v1, [])
        children2 = adj2.get(v2, [])

        deg1, deg2 = len(children1), len(children2)

        if deg1 == 0 and deg2 == 0:
            td = d_feat
        elif deg1 == 0:
            cost = [compute_td_blank(c2, depth-1, side='right') for c2 in children2]
            td = d_feat + w[depth-2] * sum(cost)
        elif deg2 == 0:
            cost = [compute_td_blank(c1, depth-1, side='left') for c1 in children1]
            td = d_feat + w[depth-2] * sum(cost)
        else:
            max_deg = max(deg1, deg2)
            if deg1 < max_deg:
                cost = np.zeros((deg1 + 1, deg2))
                for j in range(deg2):
                    cost[deg1, j] = compute_td_blank(children2[j], depth-1, side='right')
                dist1 = np.ones(deg1 + 1)
                dist2 = np.ones(deg2)
                dist1[deg1] = max_deg - deg1
            else:
                cost = np.zeros((deg1, deg2 + 1))
                for i in range(deg1):
                    cost[i, deg2] = compute_td_blank(children1[i], depth-1, side='left')
                dist1 = np.ones(deg1)
                dist2 = np.ones(deg2 + 1)
                dist2[deg2] = max_deg - deg2
            for i in range(deg1):
                for j in range(deg2):
                    cost[i, j] = compute_td(children1[i], children2[j], depth-1)
            td = d_feat + w[depth-2] * ot.emd2(dist1, dist2, cost)

        cache[(v1, v2, depth)] = td
        return td

    def compute_td_blank(v, depth, side='left'):
        '''
        Compute distance between a real subtree and a blank one
        '''
        feat = feat1 if side == 'left' else feat2
        adj = adj1 if side == 'left' else adj2
        blank_norm = torch.norm(feat[v]).item()
        children = adj.get(v, [])
        if not children or depth == 1:
            return blank_norm
        cost = sum(compute_td_blank(c, depth-1, side) for c in children)
        return blank_norm + w[depth-2] * cost

    return compute_td(u1, u2, L)

# It computes the L-1 depth.
def subset_tmd(g1, S1, g2, S2, w=1, L=3):
    '''
    Computes unrolling distance given \cV. Inputs g1, g2 should be the transformed graphs.
    Only nodes in S1 (from g1) and S2 (from g2) are used as computation tree roots.

    Parameters
    g1, g2 : torch_geometric graph objects
    S1, S2 : list of int
        Subsets of node indices specifying which computation trees to compare.
    w : scalar or list of floats
        Weight per tree level. If scalar, applied to all levels.
    L : int
        Tree depth for computation trees

    Returns
    wass : float
        Tree Mover's Distance between the selected multisets of computation trees
    '''
    if isinstance(w, list):
        assert len(w) == L - 1
    else:
        w = [w] * (L - 1)

    feat1, feat2 = g1.x, g2.x
    adj1 = get_neighbors(g1)
    adj2 = get_neighbors(g2)

    cache = {}

    def compute_td(v1, v2, depth):
        if (v1, v2, depth) in cache:
            return cache[(v1, v2, depth)]

        d_feat = torch.norm(feat1[v1] - feat2[v2]).item()
        if depth == 1:
            cache[(v1, v2, depth)] = d_feat
            return d_feat

        children1 = adj1.get(v1, [])
        children2 = adj2.get(v2, [])
        deg1, deg2 = len(children1), len(children2)

        if deg1 == 0 and deg2 == 0:
            td = d_feat
        elif deg1 == 0:
            cost = [compute_td_blank(c2, depth - 1, 'right') for c2 in children2]
            td = d_feat + w[depth - 2] * sum(cost)
        elif deg2 == 0:
            cost = [compute_td_blank(c1, depth - 1, 'left') for c1 in children1]
            td = d_feat + w[depth - 2] * sum(cost)
        else:
            max_deg = max(deg1, deg2)
            if deg1 < max_deg:
                cost = np.zeros((deg1 + 1, deg2))
                for j in range(deg2):
                    cost[deg1, j] = compute_td_blank(children2[j], depth - 1, 'right')
                dist1 = np.ones(deg1 + 1)
                dist2 = np.ones(deg2)
                dist1[deg1] = max_deg - deg1
            else:
                cost = np.zeros((deg1, deg2 + 1))
                for i in range(deg1):
                    cost[i, deg2] = compute_td_blank(children1[i], depth - 1, 'left')
                dist1 = np.ones(deg1)
                dist2 = np.ones(deg2 + 1)
                dist2[deg2] = max_deg - deg2

            for i in range(deg1):
                for j in range(deg2):
                    cost[i, j] = compute_td(children1[i], children2[j], depth - 1)

            td = d_feat + w[depth - 2] * ot.emd2(dist1, dist2, cost)

        cache[(v1, v2, depth)] = td
        return td

    def compute_td_blank(v, depth, side):
        feat = feat1 if side == 'left' else feat2
        adj = adj1 if side == 'left' else adj2
        blank_norm = torch.norm(feat[v]).item()
        children = adj.get(v, [])
        if not children or depth == 1:
            return blank_norm
        cost = sum(compute_td_blank(c, depth - 1, side) for c in children)
        return blank_norm + w[depth - 2] * cost

    # Compute pairwise tree distances between roots in S1 and S2
    D = np.zeros((len(S1), len(S2)))
    M = np.zeros((len(S1) + 1, len(S2) + 1))

    for i, u1 in enumerate(S1):
        for j, u2 in enumerate(S2):
            td = compute_td(u1, u2, L)
            D[i, j] = td
            M[i, j] = td

    # Distances to blank node (padding)
    for i, u1 in enumerate(S1):
        M[i, len(S2)] = compute_td_blank(u1, L, 'left')

    for j, u2 in enumerate(S2):
        M[len(S1), j] = compute_td_blank(u2, L, 'right')

    # Final OT setup and solve
    max_n = max(len(S1), len(S2))
    dist_1 = np.ones(len(S1) + 1)
    dist_2 = np.ones(len(S2) + 1)
    if len(S1) < max_n:
        dist_1[-1] = max_n - len(S1)
        dist_2[-1] = 0.
    else:
        dist_1[-1] = 0.
        dist_2[-1] = max_n - len(S2)

    wass = ot.emd2(dist_1, dist_2, M)
    return wass

def SEAL_distance(g1,link1,g2,link2,hop_size=2,w=1,L=2):
    '''
    Computes the SEAL distance between two links in two graphs.
    '''
    g1_sub = SEAL_transform(g1, link1, hop_size)
    g2_sub = SEAL_transform(g2, link2, hop_size)
    return subset_tmd(g1_sub, list(range(g1_sub.x.shape[0])), g2_sub, list(range(g2_sub.x.shape[0])), w=w, L=L)

