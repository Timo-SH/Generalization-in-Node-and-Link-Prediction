from tqdm import tqdm
import numpy as np
from joblib import Parallel, delayed
from utils import node_tmd, subset_tmd, SEAL_transform



def compute_distance_matrix_node_tmd(G, L):
    """
    Computes the pairwise distance matrix for selected nodes in a (torch_geometric) graph.

    Parameters:
        G : The input graph.
        L : Depth of the computation trees.

    Returns:
        A symmetric matrix of pairwise TMD distances.
    """
    nodes = list(range(G.num_nodes))

    n = len(nodes)
    distance_matrix = np.zeros((n, n))
    distance_cache = {}

    def compute_tmd_cached(i, j):
        """Compute distance between nodes i and j."""
        u, v = nodes[i], nodes[j]
        if (u, v) in distance_cache:
            return distance_cache[(u, v)]
        if (v, u) in distance_cache:
            return distance_cache[(v, u)]
        dist = node_tmd(G, u, G, v, w=1, L=L)
        distance_cache[(u, v)] = dist
        distance_cache[(v, u)] = dist
        return dist

    total_pairs = n * (n + 1) // 2

    with tqdm(total=total_pairs, desc="Computing pairwise distances") as pbar:
        for i in range(n):
            for j in range(i, n):
                dist = compute_tmd_cached(i, j)
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist
                pbar.update(1)

    return distance_matrix

def compute_distance_matrix_SEAL(G, link_list, hop_size=2, w=1, L=2):
    '''
    Computes pairwise distances between SEAL subgraphs generated from a list of target links.

    Args:
        G         : PyG Data object (the full graph)
        link_list : list of tuples (node pairs)
        hop_size  : number of hops for SEAL subgraph extraction
        L         : depth parameter for tmd
        w         : weight parameter for tmd

    Returns:
        A symmetric matrix of pairwise distances.
    '''
    # Extract SEAL subgraphs for each target link (data_y argument is not used so we set it to 1)
    subgraphs = [
        SEAL_transform(G, target_link=link, data_y=1, hop_size=hop_size)
        for link in link_list
    ]

    n = len(subgraphs)
    distance_matrix = np.zeros((n, n))
    distance_cache = {}

    def compute_tmd_cached(i, j):
        if (i, j) in distance_cache:
            return distance_cache[(i, j)]
        if (j, i) in distance_cache:
            return distance_cache[(j, i)]

        g1, g2 = subgraphs[i], subgraphs[j]
        dist = subset_tmd(g1, list(range(g1.x.shape[0])), g2, list(range(g2.x.shape[0])), w=w, L=L)

        distance_cache[(i, j)] = dist
        distance_cache[(j, i)] = dist
        return dist

    total_pairs = n * (n + 1) // 2
    with tqdm(total=total_pairs, desc="Computing pairwise distances") as pbar:
        for i in range(n):
            for j in range(i, n):
                dist = compute_tmd_cached(i, j)
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist
                pbar.update(1)

    return distance_matrix


def compute_distance_matrix_node_tmd_parallel(G, L, num_jobs=-1):
    """
    Computes the pairwise node_tmd distance matrix in parallel.

    Parameters:
        G: The input graph.
        L: Depth of the computation trees.
    Returns:
        A symmetric matrix of pairwise TMD distances.
    """
    nodes = list(range(G.num_nodes))
    n = len(nodes)
    distance_matrix = np.zeros((n, n))
    distance_cache = {}

    def compute_tmd_pair(i, j):
        u, v = nodes[i], nodes[j]
        if (u, v) in distance_cache:
            return (i, j, distance_cache[(u, v)])
        if (v, u) in distance_cache:
            return (i, j, distance_cache[(v, u)])
        dist = node_tmd(G, u, G, v, w=1, L=L)
        distance_cache[(u, v)] = dist
        distance_cache[(v, u)] = dist
        return (i, j, dist)

    indices = [(i, j) for i in range(n) for j in range(i, n)]

    results = Parallel(n_jobs=num_jobs)(
        delayed(compute_tmd_pair)(i, j) for i, j in tqdm(indices, desc="Parallel TMD")
    )

    for i, j, dist in results:
        distance_matrix[i, j] = dist
        distance_matrix[j, i] = dist

    return distance_matrix

