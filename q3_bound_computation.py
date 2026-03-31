
from torch_geometric.datasets import Planetoid, WebKB
import networkx as nx
import random
from torch_geometric.seed import seed_everything
import torch.nn.functional as F
import torch
import numpy as np 
from utils import get_edge_split, get_pos_neg_edges, SEAL, SEAL_transform, node_tmd, SEAL_distance
from loguru import logger
import argparse
from torch_geometric.nn.conv import GINConv
import time
import torch_geometric
from torch_geometric.utils import degree
import itertools
from utils_bounds import compute_distance_matrix_SEAL, compute_distance_matrix_node_tmd_parallel
from joblib import Parallel, delayed

N = 1 # Number of training graphs
#input_dim = 1 # Dimension of node features (all ones)
#torch.manual_seed(42)

import numpy as np
import cvxpy as cp

def greedy_covering_number(dist_mat: np.ndarray, radius: float):
    n = dist_mat.shape[0]
    cover_mat = (dist_mat <= radius)

    not_covered_indices = np.ones(shape=(n,), dtype=np.bool_)
    partitions = []
    covering_number = 0
    while not_covered_indices.sum() > 0:
        # Find the element that covers the most uncovered elements
        max_covered = 0
        best_partition = None
        for i in range(n):
            if not_covered_indices[i]:
                partition = np.where(np.logical_and(cover_mat[i], not_covered_indices))[0].tolist()
                if len(partition) > max_covered:
                    max_covered = len(partition)
                    best_partition = partition

        not_covered_indices[np.array(best_partition)] = False
        covering_number += 1
        partitions.append(best_partition)
    return covering_number, partitions

def solve_set_cover(dist_mat: np.ndarray, radius: float) -> int:
    cover_mat = (dist_mat <= radius).astype(float)

    # Number of sets
    num_sets = cover_mat.shape[1]

    # Binary variables indicating if a set is selected
    x = cp.Variable(num_sets, boolean=True)

    objective = cp.Minimize(cp.sum(x))

    # Constraints: Every element in the universe must be covered by at least one set
    constraints = [cover_mat @ x >= 1]

    # Define the problem
    problem = cp.Problem(objective, constraints)

    # Solve the problem
    problem.solve()
    return problem.value

def generate_sbm(n, k, P, pi, seed):
    rng = np.random.default_rng(seed)

    pi = np.asarray(pi, dtype=float) #should be a probability vector
    z = rng.choice(k, size=n, p=pi)  

    G = nx.Graph()
    G.add_nodes_from(range(n))

    P = np.asarray(P, dtype=float) #should be symmetric
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < P[z[i], z[j]]:
                G.add_edge(i, j)

    return G, z


def calculate_bound_parallel(lips, n_tr, n_test, loss_bound, radius, distance_matrix, delta=0.05):
    K = greedy_covering_number(distance_matrix, radius)[0]
    print(K)
    return 2*lips*radius + loss_bound*(K)*(1/np.sqrt(n_tr)+1/np.sqrt(n_test))*np.sqrt(2*((K)+1)*np.log(2) - 2*np.log(delta))
    #return 2*lips*radius + loss_bound*(K)*(1/n_tr+1/n_test)*np.sqrt(2*((K)+1)*np.log(2) - 2*np.log(delta))

def find_upper_bound_slope(xaxis, yaxis):
    ratios = [y / x for x, y in zip(xaxis, yaxis) if x > 1e-8]  # avoid division by zero
    return sorted(ratios)[-1]
#get dataset statistics 
def get_statistics(dataset):
    deg = degree(dataset.edge_index[0], dataset.num_nodes)
    node_count = dataset.num_nodes
    edge_count = dataset.num_edges 
    y_class_label_count = [dataset.y.sum(-1), dataset.num_nodes - dataset.y.sum(-1)]

    return deg, node_count, edge_count, y_class_label_count

def plot_graph(dataset):
    pass 
#generate graph with different options 

def generate_graph(num_nodes, num_connect=1, p=0.1):
    graph = nx.stochastic_block_model([num_nodes // 2, num_nodes // 2], [[0.005, 0.01], [0.01, 0.005]])
    #graph = nx.erdos_renyi_graph(num_nodes, p=p)
    cc = list(nx.connected_components(graph))
    if len(cc) >= 2:
        for i in range(len(cc)):
            for _ in range(num_connect):
                j = random.choice([j for j in range(len(cc)) if j != i])
                a = random.choice(list(cc[i]))
                b = random.choice(list(cc[j]))
                graph.add_edge(a, b)
    return graph

def sp_graph(num_nodes, num_connect, p):
    while True:
        graph = generate_graph(num_nodes, num_connect, p)
        if len(graph.edges) < 1:
            continue

        max_len = 0
        selected_path = None
        for _, sp_dict in nx.all_pairs_all_shortest_paths(graph):
            for paths in sp_dict.values():
                if len(paths) == 1:
                    if len(paths[0]) > max_len:
                        selected_path = paths[0]
                        max_len = len(paths[0])
        if selected_path is not None:
            return graph, selected_path


# Generate a single ER graph with degree labels
def generate_er_graph(n, p, num_connect, input_dim):
    #G = generate_graph(n,num_connect,p)
    G, path = sp_graph(num_nodes=n, num_connect=num_connect, p=p)

    edge_index = torch.tensor(list(G.edges), dtype=torch.long).t().contiguous()
    if edge_index.numel() == 0:
        return None  # skip empty graphs
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # undirected


    # 
    x = torch.full((n, input_dim), 0.1)
    #x[path[0]] = 2
    #x[path[-1]] = 2

    y = torch.zeros(n)
    y[path[1:-1]] = 1
    return torch_geometric.data.Data(x=x, edge_index=edge_index, y=y)
# Generate datasets
def generate_dataset(N, n, p, num_connect, input_dim, type):
    dataset = []
    while len(dataset) < N:
        if type=="ER":
            g = generate_er_graph(n, p, num_connect, input_dim)
        elif type=="SBM":
            g = generate_sbm(n, k=2, P=[[0.1, 0.01], [0.01, 0.1]], pi=[0.5, 0.5], seed=42)
        if g is not None:
            dataset.append(g)
    return dataset


class NodeFeatTransform(torch_geometric.transforms.BaseTransform):
    def __init__(self):
        super().__init__()
        return 

    def forward(self, data):
        data.x = torch.ones(data.x.size(0), 16)
        return data 

class RuntimeMemProfile():

    def __init__(self):
        self.start_time = 0
        self.end_time = 0
        self.runs = 0
        self.max_mem = 0
        self.avg_mem = 0
    def activate(self):
        torch.cuda.synchronize()
        self.start_time = time.time()
        torch.cuda.reset_peak_memory_stats(device=None)
    def stop(self, total_steps):
        torch.cuda.synchronize()
        self.end_time = time.time()
        print('total time:' + str(self.end_time - self.start_time))
        self.avg_time = (self.end_time - self.start_time)/total_steps
        print('avg time' + str(self.avg_time))
        self.max_mem = torch.cuda.max_memory_allocated(device=None)
        print('mem allocation in MB:' + str(self.max_mem/ (1024 **2)))


class GINModel(torch.nn.Module):

    def __init__(self, in_dim, hidden_channels, out_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.node_emb_easy = torch.nn.Linear(in_dim, hidden_channels)
        self.node_emb = torch.nn.Linear(in_dim, hidden_channels*2)
        self.node_emb_2 = torch.nn.Linear(hidden_channels*2, hidden_channels)
        self.conv1 = GINConv(nn=torch.nn.Linear(hidden_channels, hidden_channels), train_eps=True )
        self.conv_one_layer = GINConv(torch.nn.Linear(hidden_channels, out_dim), train_eps=True)
        self.conv2 = GINConv(nn=torch.nn.Linear(hidden_channels, hidden_channels), train_eps=True )# TODO
        self.conv3 = GINConv(nn=torch.nn.Linear(hidden_channels, out_dim), train_eps=True ) # TODO

    def forward(self, x, edge_index):
        x = self.node_emb(x)
        x = self.node_emb_2(x)
        #x = self.node_emb_easy(x)
        if self.num_layers == 1:
            x = F.dropout(x, 0.1)
            x = self.conv_one_layer(x, edge_index)
            x = F.relu(x)
        elif self.num_layers ==2:
            x = F.dropout(x, 0.1)
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, 0.1)
            x = self.conv3(x, edge_index)

        elif self.num_layers == 3:
            #x = F.dropout(x, 0.1)
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            #x = F.dropout(x, 0.1)
            x = self.conv2(x, edge_index)
            x = F.relu(x)
            #x = F.dropout(x, 0.1)
            x = self.conv3(x, edge_index)
            
        return x


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--out_channels", type=int, default=128)
    parser.add_argument("--layers", type=int, nargs="+", default=3)
    parser.add_argument("--runtime_eval", action="store_true")
    parser.add_argument("--load_model", action="store_true")
    parser.add_argument("--load_path", type=str, default=".")
    parser.add_argument("--tasks", type=str, default="SEAL")
    parser.add_argument("--seed",type=int, default=42)
    parser.add_argument("--percent_SEAL", type=int, default=25)
    parser.add_argument("--sample_size", type=int, default=100)
    parser.add_argument("--use_feature", action="store_true")
    parser.add_argument("--dataset", type=str, default="CLUSTER")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--p", type=float, default=0.1)
    parser.add_argument("--num_connect", type=int, default=1)
    parser.add_argument("--input_dim", type=int, default=1)
    parser.add_argument("--loss_bound", type=float, default=0.9)
    parser.add_argument("--type", type=str, default="ER", choices=["ER", "SBM"], help="Type of graph to generate: ER (Erdos-Renyi) or SBM (Stochastic Block Model)")
    args = parser.parse_args()

    logger.info(vars(args))

    name = args.dataset
    seed = args.seed
    seed_everything(seed)
    load_model =args.load_model

    
    dataset = generate_dataset(N, args.n, args.p,args.num_connect, args.input_dim, type=args.type)

    #graph = train_dataset[0]
    graph = dataset[0]
    degree, node_count, edge_count, target_count = get_statistics(graph)
    print(f"degrees of nodes:{degree}, node count: {node_count}, edge_count: {edge_count}, target count: {target_count[0]}")
    



    num_node_features = graph.x.size(1)
    #print(graph.x[0])
    
    task = args.tasks
    sample_size = args.sample_size
    if args.runtime_eval:
        runtime_manager = RuntimeMemProfile()
        runtime_manager.activate()
    if task == 'node':
        D = compute_distance_matrix_node_tmd_parallel(graph, args.layers[0]+1)
        num_pos = graph.x.size(0)
        perm = np.random.permutation(num_pos)
        perm = perm[:int(sample_size / 100 * num_pos)]
        samples = [graph.x[i] for i in perm]
        model = GINModel(in_dim=num_node_features, hidden_channels=args.hidden_channels, out_dim=args.out_channels, num_layers=args.layers[0])
        output = model(graph.x, graph.edge_index)
        print(output)
        listaxy = [[D[i,j], torch.norm(output[i] - output[j]).item()] for i,j in itertools.combinations(range(graph.x.shape[0]), 2)]
        xaxis = [listaxy[i][0] for i in range(len(listaxy))]
        yaxis = [listaxy[i][1] for i in range(len(listaxy))]

    # if you return the second maximum element then you have allowed for one outlier and so on

        slope = find_upper_bound_slope(xaxis, yaxis)
        lips = slope
        n_tr = 0.8 * int(sample_size / 100 * num_pos)#training samples
        n_test = 0.2 * int(sample_size / 100 * num_pos)#test samples
        loss_bound = args.loss_bound # Example loss bound
        distance_matrix = D

        d_min = np.min(D)
        d_max = np.max(D)
        radii = list(np.linspace(d_min, d_max, num=200))
        bounds_parallel = Parallel(n_jobs=-1)(delayed(calculate_bound_parallel)(lips, n_tr, n_test, loss_bound, radius, distance_matrix) for radius in radii)
        print(f"lipschitz constant: {lips}, n_tr: {n_tr}, n_test: {n_test}")
        print(min(bounds_parallel))
        print(f"min radius: {bounds_parallel.index(min(bounds_parallel))} +1")


    elif task == 'SEAL':
       
        percent = args.percent_SEAL
        sample_size = args.sample_size
        split_edge = get_edge_split(dataset,val_ratio=0.1, test_ratio=0.1)
        pos_edge_train, neg_edge_train = get_pos_neg_edges(split_edge, split = 'train', edge_index=dataset[0].edge_index, num_nodes=dataset[0].num_nodes, percent=percent)
        pos_edge_test, neg_edge_test = get_pos_neg_edges(split_edge, split = 'test', edge_index=dataset[0].edge_index, num_nodes=dataset[0].num_nodes, percent=percent)
        neg_edge_train_list = [tuple(edge) for edge in neg_edge_train.t().tolist()]
        neg_edge_test_list = [tuple(edge) for edge in neg_edge_test.t().tolist()]
        pos_edge_train_list = [tuple(edge) for edge in pos_edge_train.t().tolist()]
        pos_edge_test_list = [tuple(edge) for edge in pos_edge_test.t().tolist()] 
        pairs_sample =  pos_edge_train_list + pos_edge_test_list + neg_edge_train_list + neg_edge_test_list
        

       



        num_pos = len(pairs_sample)
        perm = np.random.permutation(num_pos)
        perm = perm[:int(sample_size / 100 * num_pos)]

        pairs_sample = [pairs_sample[i] for i in perm]
        D = compute_distance_matrix_SEAL(graph, pairs_sample, hop_size=2)

        model = SEAL(input_channel=num_node_features+1, hidden_channels=args.hidden_channels, num_layers=args.layers[0], dropout=args.dropout, use_feature=args.use_feature, embedding=False)

        #output = model(graph.x, graph.edge_index)
        output = []
        for i in range(len(pairs_sample)):
            link = SEAL_transform(graph, pairs_sample[i], data_y=1, hop_size=2)
            output.append(model(link))
        listaxy = [[D[i,j], torch.norm(output[i] - output[j]).item()] for i,j in itertools.combinations(range(graph.x.shape[0]), 2)]
        xaxis = [listaxy[i][0] for i in range(len(listaxy))]
        yaxis = [listaxy[i][1] for i in range(len(listaxy))]

        slope = find_upper_bound_slope(xaxis, yaxis)
        lips = slope
        n_tr = 0.8 * int(sample_size / 100 * num_pos)#training samples
        n_test = 0.2 * int(sample_size / 100 * num_pos)#test samples
        print(f"lipschitz constant: {lips}, n_tr: {n_tr}, n_test: {n_test}")
        loss_bound = args.loss_bound
        distance_matrix = D

        radii = list(np.arange(1, int(distance_matrix.max()), 1))
        bounds_parallel = Parallel(n_jobs=-1)(delayed(calculate_bound_parallel)(lips, n_tr, n_test, loss_bound, radius, distance_matrix) for radius in radii)
        print(min(bounds_parallel))
        #Invoke SEAL model for all samples. 
        

    if args.runtime_eval:
        runtime_manager.stop(1)


if __name__ == "__main__":
    main()


