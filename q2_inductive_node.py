

from torch_geometric.loader import DataLoader
from torch_geometric.nn.conv import GINConv
import torch 
import torch.nn.functional as F
from torch_geometric.datasets import GNNBenchmarkDataset
from torchmetrics import Accuracy
from torch_geometric.transforms import BaseTransform
from torch_geometric.seed import seed_everything
import argparse
from loguru import logger
import time
import random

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
        #self.runs = self.runs + 1
        torch.cuda.synchronize()
        self.end_time = time.time()
        print('total time:' + str(self.end_time - self.start_time))
        self.avg_time = (self.end_time - self.start_time)/total_steps
        print('avg time' + str(self.avg_time))
        self.max_mem = torch.cuda.max_memory_allocated(device=None)
        print('mem allocation in MB:' + str(self.max_mem/ (1024 **2)))
        #self.avg_mem = self.avg_mem + (self.max_mem)/self.runs

class Sampling(BaseTransform):

    def __init__(self, sample_type, sample_number, total_samples, total_graphs, num_graphs=1, submode='uniform'):
        self.sample_type = sample_type
        self.sample_number = sample_number
        self.index = 0
        self.total_samples = total_samples
        self.total_graphs = total_graphs
        self.num_graphs = num_graphs
        self.submode = submode
        self.max_samples_of_graph = 0
        self.visited_graphs = 0


    def mixed_sampling_selector(self,num_graphs, total_graphs):
        #select number of graphs to sample from 
        
        #provide masking for graphs -> such that only correct graphs are sampled
        graph_mask = torch.zeros(total_graphs, dtype=torch.bool).to(device="cuda")

        graph_mask[:num_graphs] = True
        index = torch.randperm(total_graphs).to(device="cuda")
        graph_mask.gather(0, index)


        return graph_mask

    def forward(self, data):
        data.node_mask = torch.zeros(data.x.size(0), dtype=torch.bool).to(device="cuda")
        
        if self.sample_type == "first":
            if self.index >= self.sample_number:
                return data
            num_nodes_graph = data.x.size(0)
            #print('num nodes graph:' + str(num_nodes_graph))
            self.index = self.index + num_nodes_graph
            if self.index >= self.sample_number:
                if self.max_samples_of_graph < num_nodes_graph:
                    self.max_samples_of_graph = self.index-self.sample_number
                data.node_mask[:self.index-self.sample_number] = True
                self.visited_graphs = self.visited_graphs + 1
            else:
                if self.max_samples_of_graph < num_nodes_graph:
                    self.max_samples_of_graph = num_nodes_graph
                data.node_mask[:] = True
                self.visited_graphs = self.visited_graphs + 1

        elif self.sample_type == "uniform":
            sample_per_graph = int(self.sample_number / self.total_samples)
            self.max_samples_of_graph = sample_per_graph
            true_mask = torch.randperm(data.x.size(0))[:sample_per_graph]
            data.node_mask[true_mask] = True
            self.visited_graphs = self.visited_graphs + 1


        elif self.sample_type == "mixed":
            graph_mask = self.mixed_sampling_selector(self.num_graphs, self.total_graphs).to(device="cuda")

            if self.submode == 'uniform':
                sample_per_graph = int(self.sample_number / self.total_samples)
                true_mask = torch.randperm(data.x.size(0))[:sample_per_graph]
                self.max_samples_of_graph = sample_per_graph
                if graph_mask[self.visited_graphs]:
                    data.node_mask[true_mask] = True
                    self.visited_graphs = self.visited_graphs + 1
                else: 
                    self.visited_graphs = self.visited_graphs + 1

            elif self.submode == 'random':
                sample_per_graph = random.randint(1,data.x.size(0))
                if sample_per_graph > self.max_samples_of_graph:
                    self.max_samples_of_graph = sample_per_graph
                self.index = self.index + sample_per_graph
                true_mask = torch.randperm(data.x.size(0))[:sample_per_graph]
                if graph_mask[self.visited_graphs] and self.index <= self.sample_number:
                    data.node_mask[true_mask] = True
                    self.visited_graphs = self.visited_graphs + 1
                else:
                    self.visited_graphs = self.visited_graphs + 1

        print('max samples of graph' + str(self.max_samples_of_graph))
        return data

class GINModel(torch.nn.Module):

    def __init__(self, in_dim, hidden_channels, out_dim, dropout):
       super().__init__()
       self.conv1 = GINConv(nn=torch.nn.Linear(in_dim, hidden_channels), train_eps=True )
       self.conv2 = GINConv(nn=torch.nn.Linear(hidden_channels, hidden_channels), train_eps=True )# TODO
       self.conv3 = GINConv(nn=torch.nn.Linear(hidden_channels, out_dim), train_eps=True ) # TODO
       self.dropout = dropout

    def forward(self, x, edge_index, batch):
       x = F.dropout(x, p=self.dropout, training=self.training)
       x = self.conv1(x, edge_index)
       x = F.relu(x)
       x = F.dropout(x, p=self.dropout, training=self.training)
       x = self.conv2(x, edge_index)
       x = F.dropout(x, p=self.dropout, training=self.training)
       x = self.conv3(x, edge_index)
       return x


def accuracy(pred, true, num_classes):
    acc = Accuracy("multiclass", num_classes=num_classes)
    valid_acc = acc(pred, true)
    return valid_acc

def train(optimizer, model, train_loader,total_graphs, device, sampling, sampling_number, gradient_norm, num_graphs, submode):
    model.train()
    sampling = Sampling(sampling, sampling_number, total_graphs, total_graphs, num_graphs, submode)
    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        data = sampling(data)
        optimizer.zero_grad()
        
        out = model(data.x, data.edge_index, data.batch)[data.node_mask]
        if data.node_mask.sum() == 0:
            continue
        else:
            loss = F.cross_entropy(out, data.y[data.node_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_norm)
            optimizer.step()
            total_loss += float(loss) * data.num_graphs
    return total_loss / len(train_loader.dataset)


@torch.no_grad()
def test(loader, model, device):
    model.eval()
    pred = []
    true = []
    num_classes = 0
    total_loss = 0
    for data in loader:
        num_classes = data.y.size(0)
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y)
        pred.append(out.argmax(dim=-1).detach().cpu())
        true.append(data.y.detach().cpu())
        total_loss += float(loss) * data.num_graphs

    return accuracy(torch.cat(pred), torch.cat(true), num_classes), total_loss / len(loader.dataset)





if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--sampling", type=str, default="uniform") #select type of sampling
    parser.add_argument("--sampling_number", type=int, default=1000)
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--batch_sizes",type=int, default=32)
    parser.add_argument("--seed",type=int, default=42)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay",type=float, default=0.1)
    parser.add_argument("--epochs",type=int, default=50)
    parser.add_argument("--gradient_norm", type=float, default=5)
    parser.add_argument("--dataset", type=str, default="CLUSTER")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--evaluate_runtime", action="store_true")
    parser.add_argument("--submode", type=str, default="uniform", choices=["uniform", "random"], help="Submode for mixed sampling")
    parser.add_argument("--num_graphs", type=int, default=1, help="Number of graphs to sample in mixed sampling mode")
    args = parser.parse_args()

    logger.info(vars(args))

    seed_everything(args.seed)
    dataset = GNNBenchmarkDataset(root=args.root, name=args.dataset)

    data = dataset[torch.randperm(len(dataset))]
    split_point1 = (len(dataset) // 10)
    split_point2 = 2 * (len(dataset) // 10)

    test_dataset = dataset[:split_point1]
    val_dataset = dataset[split_point1:split_point2]
    train_dataset = dataset[split_point2:]


    train_loader = DataLoader(train_dataset, batch_size=args.batch_sizes, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_sizes, shuffle=False)
    test_loader =DataLoader(test_dataset, batch_size=args.batch_sizes, shuffle=False)
    total_graphs = len(train_dataset)
    num_nodes_test = 0
    for i in range(len(test_dataset)):
        num_nodes_test = num_nodes_test + test_dataset[i].x.size(0)
    num_nodes_test_set = num_nodes_test


    in_dim = dataset[0].x.shape[1]
    out_dim = dataset.num_classes #six for Cluster, 2 for Pattern
    model = GINModel(hidden_channels=args.hidden_channels, in_dim=in_dim, out_dim=out_dim, dropout=args.dropout).to(device='cuda')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss() 
    if args.evaluate_runtime:
        runtime_manager = RuntimeMemProfile()
        runtime_manager.activate()
    for epoch in range(1, args.epochs):
        loss = train(optimizer, model, train_loader, total_graphs, device='cuda', sampling=args.sampling, sampling_number=args.sampling_number, gradient_norm=args.gradient_norm, num_graphs=args.num_graphs, submode=args.submode)
        
        val_acc, val_loss = test(val_loader, model, device='cuda')
        test_acc, test_loss = test(test_loader, model, device='cuda')
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val: {val_acc:.4f}, Loss: {val_loss:.4f}, Test: {test_acc:.4f}, Loss: {test_loss:.4f}')
    if args.evaluate_runtime:
        runtime_manager.stop(args.epochs)