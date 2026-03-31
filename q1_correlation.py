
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

N = 1 # Number of training graphs
input_dim = 8 # Dimension of node features (all ones)
#torch.manual_seed(42)


#get dataset statistics 
def get_statistics(dataset):
    deg = degree(dataset.edge_index[0], dataset.num_nodes)
    node_count = dataset.num_nodes
    edge_count = dataset.num_edges 
    y_class_label_count = [dataset.y.sum(-1), dataset.num_nodes - dataset.y.sum(-1)]

    return deg, node_count, edge_count, y_class_label_count


#generate graph with different options 

def generate_graph(num_nodes, num_connect=1, p=0.1):
    graph = nx.erdos_renyi_graph(num_nodes, p=p)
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
    x = torch.ones(n, input_dim)  # all-ones node features of size input_dim

    y = torch.zeros(n)
    y[path[1:-1]] = 1
    return torch_geometric.data.Data(x=x, edge_index=edge_index, y=y)
# Generate datasets
def generate_dataset(N, n, p, num_connect, input_dim):
    dataset = []
    while len(dataset) < N:
        g = generate_er_graph(n, p, num_connect, input_dim)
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
        self.node_emb = torch.nn.Linear(in_dim, hidden_channels*2)
        self.node_emb_2 = torch.nn.Linear(hidden_channels*2, hidden_channels)
        self.conv1 = GINConv(nn=torch.nn.Linear(hidden_channels, hidden_channels), train_eps=True )
        self.conv_one_layer = GINConv(torch.nn.Linear(hidden_channels, out_dim), train_eps=True)
        self.conv2 = GINConv(nn=torch.nn.Linear(hidden_channels, hidden_channels), train_eps=True )# TODO
        self.conv3 = GINConv(nn=torch.nn.Linear(hidden_channels, out_dim), train_eps=True ) # TODO

    def forward(self, x, edge_index):
        x = self.node_emb(x)
        x = self.node_emb_2(x)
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

            x = self.conv1(x, edge_index)
            x = F.relu(x)

            x = self.conv2(x, edge_index)
            x = F.relu(x)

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
    parser.add_argument("--dataset", type=str, default="Cora")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--p", type=float, default=0.1)
    parser.add_argument("--num_connect", type=int, default=1)
    args = parser.parse_args()

    logger.info(vars(args))

    name = args.dataset
    seed = args.seed
    seed_everything(seed)
    load_model =args.load_model

    #dataset = generate_dataset(N, args.n, args.p,args.num_connect, input_dim)
    #dataset = WebKB(root=args.root, name=args.dataset)
    dataset = Planetoid(root=args.root, name=args.dataset)
    graph = dataset[0]
    degree, node_count, edge_count, target_count = get_statistics(graph)
    print(f"degrees of nodes:{degree}, node count: {node_count}, edge_count: {edge_count}, target count: {target_count[0]}")

    num_node_features = graph.x.size(1)

    task = args.tasks
    sample_size = args.sample_size
    layers = args.layers
    complete_distance = [[],[],[]] #x
    complete_model_results = [[],[],[]]
    if args.runtime_eval:
        runtime_manager = RuntimeMemProfile()
        runtime_manager.activate()
    if task == 'node':
        num_pos = graph.x.size(0)
        perm = np.random.permutation(num_pos)
        perm = perm[:int(sample_size / 100 * num_pos)]
        samples = [graph.x[i] for i in perm]
        for l in layers:
            num_selected_nodes = 0
            for i in range(0,1000000):
                if num_selected_nodes >= 5*len(samples):
                    break
                a = random.randint(0,len(samples)-1)
                b = random.randint(0,len(samples)-1)
                if not a == b:
                    if load_model:
                        model = GINModel(num_node_features,args.hidden_channels, args.out_channels, l)
                        path = args.load_path
                        model.load_state_dict(torch.load(path, weights_only=True))
                    else:
                        model = GINModel(num_node_features,args.hidden_channels, args.out_channels, l)
                    model_forward = model(graph.x,graph.edge_index)
                    node1_res = model_forward[a]
                    node2_res = model_forward[b]
                    model_res = torch.norm(node1_res.float() - node2_res.float(), p=2).item()

                        
                    distance = node_tmd(graph, a,graph,b)
                    complete_distance[l-1].append(distance)
                    complete_model_results[l-1].append(model_res)
                    num_selected_nodes += 1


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
        
        for l in layers:
            num_selected_nodes = 0
            for i in range(0, 100000):
                if num_selected_nodes >= len(pairs_sample):
                    break
                a = random.randint(0,len(pairs_sample)-1)
                b = random.randint(0,len(pairs_sample)-1)

                if not a == b:
                    link_1 = pairs_sample[a]
                    link_2 = pairs_sample[b]
                    if task == 'SEAL':
                        #print(graph)
                        seal_subgraph_1 = SEAL_transform(graph,link_1,data_y=1,hop_size=2)
                        seal_subgraph_2 = SEAL_transform(graph,link_2,data_y=1,hop_size=2)

                        if load_model:
                            #model = SEAL(hidden_channels=args.hidden_channels, num_layers=l, max_z=1000, train_dataset=[seal_subgraph_1, seal_subgraph_2],dropout=args.dropout,use_feature=args.use_feature, node_features=graph.x.size(1))
                            path = args.path
                            model.load_state_dict(torch.load(path, weights_only=True))
                        else:
                            model = SEAL(input_channel=seal_subgraph_1.x.size(-1), hidden_channels=args.hidden_channels, num_layers=l, dropout=args.dropout, use_feature=args.use_feature, embedding=False)
                            model.reset_parameters()
                            #model = SEAL(hidden_channels=args.hidden_channels, num_layers=l, max_z=1000, train_dataset=[seal_subgraph_1, seal_subgraph_2],dropout=args.dropout,use_feature=args.use_feature, node_features=graph.x.size(1))
                        link_1_res = model(seal_subgraph_1)
                        link_2_res = model(seal_subgraph_2)
                    else:
                        model = None
                    model_res = torch.norm(link_1_res.float() - link_2_res.float()).item()
                    if task == 'SEAL':
                        distance = SEAL_distance(g1=graph,link1=link_1,g2=graph,link2=link_2,hop_size=layers,w=1,L=l)
                    
                    complete_distance[l-1].append(distance)
                    complete_model_results[l-1].append(model_res)
                    num_selected_nodes += 1

    if args.runtime_eval:
        runtime_manager.stop(1)
    
    complete_dist  = np.asarray(complete_distance, dtype=np.float32)
    filename_res = f"matrices/{name}_{seed}_{task}_{args.n}_{args.p}_{args.num_connect}_{args.hidden_channels}_result"
    filename_dist = f"matrices/{name}_{seed}_{task}_{args.n}_{args.p}_{args.num_connect}_{args.hidden_channels}_dist"
    np.save(filename_res, complete_model_results)
    np.save(filename_dist, complete_dist)
if __name__ == "__main__":
    main()



